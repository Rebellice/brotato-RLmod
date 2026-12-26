"""Unit tests for Brotato/Hextech wave profiles, matchup features, and CombatWorldModel."""

from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brotato_ml.catalog import load_catalog
from brotato_ml.models.world_model import (
    CombatWorldModel,
    compute_max_reliable_wave,
    compute_world_model_loss,
    load_combat_wave_samples,
    roc_auc_score,
    split_wave_samples_kfold,
    split_wave_samples_train_val_test,
    stack_wave_samples_to_device,
)
from brotato_ml.wave_data import (
    WAVE_MATCHUP_DIM,
    encode_wave_matchup_features,
    load_wave_profiles,
)


def _sample_state(wave: int = 5, danger: int = 6, dps_scale: float = 1.0, hp: float = 30.0, spd: float = 0.0) -> dict:
    return {
        "character_id": "character_well_rounded",
        "wave": wave,
        "danger": danger,
        "gold": 60,
        "hp_cur": hp,
        "hp_max": hp,
        "stats": {
            "stat_max_hp": hp - 10.0,
            "stat_hp_regen": 2.0,
            "stat_lifesteal": 2.0,
            "stat_damage": 10.0,
            "stat_melee_damage": 0.0,
            "stat_ranged_damage": 4.0 * dps_scale,
            "stat_attack_speed": 20.0 * dps_scale,
            "stat_crit_chance": 10.0,
            "stat_armor": 4.0,
            "stat_dodge": 10.0,
            "stat_speed": spd,
            "stat_harvesting": 8.0,
        },
        "weapons": [
            {
                "my_id": "weapon_smg_1",
                "weapon_id": "weapon_smg",
                "tier": 0,
                "type": "ranged",
                "sets": ["set_gun"],
                "base_damage": 4.0 * dps_scale,
                "cooldown": 0.08,
                "range": 400.0,
                "scaling": [["stat_ranged_damage", 0.5]],
            }
        ],
        "items": {"item_coffee": 1},
        "hextech": [],
        "next_wave": {"wave": wave, "is_elite": False, "is_boss": False, "is_horde": False},
    }


class TestWaveProfilesAndWorldModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()
        cls.profiles = load_wave_profiles()

    def test_1_wave_profiles_monotonic_and_complete(self):
        self.assertGreaterEqual(len(self.profiles.profiles), 9)
        for d in (0, 5, 6, 7, 8, 9):
            p1 = self.profiles.get(d, 1)
            p20 = self.profiles.get(d, 20)
            self.assertGreater(p20["total_wave_hp"], p1["total_wave_hp"])
            self.assertGreater(p20["max_enemy_dmg"], p1["max_enemy_dmg"])
        for w in (1, 5, 9, 11, 14, 18, 20):
            p5 = self.profiles.get(5, w)
            p6 = self.profiles.get(6, w)
            p8 = self.profiles.get(8, w)
            self.assertGreater(p6["total_wave_hp"], p5["total_wave_hp"])
            self.assertGreaterEqual(p8["total_wave_hp"], p6["total_wave_hp"])
        self.assertAlmostEqual(self.profiles.get(8, 10)["danger_hp_mult"], 3.20, places=2)
        self.assertAlmostEqual(self.profiles.get(6, 10)["danger_hp_mult"], 1.60, places=2)

    def test_2_matchup_features_finite_and_monotonic(self):
        base = encode_wave_matchup_features(_sample_state(wave=10, dps_scale=1.0, hp=30.0, spd=0.0), self.profiles, target_wave=10, target_danger=6)
        hi_dps = encode_wave_matchup_features(_sample_state(wave=10, dps_scale=3.0, hp=30.0, spd=0.0), self.profiles, target_wave=10, target_danger=6)
        hi_hp = encode_wave_matchup_features(_sample_state(wave=10, dps_scale=1.0, hp=80.0, spd=0.0), self.profiles, target_wave=10, target_danger=6)
        hi_spd = encode_wave_matchup_features(_sample_state(wave=10, dps_scale=1.0, hp=30.0, spd=30.0), self.profiles, target_wave=10, target_danger=6)

        self.assertEqual(base.shape, (WAVE_MATCHUP_DIM,))
        self.assertTrue(np.all(np.isfinite(base)))
        self.assertGreater(hi_dps[12], base[12])  # clear_ratio
        self.assertGreater(hi_hp[14], base[14])   # hits_to_die_max
        self.assertGreater(hi_spd[16], base[16])  # speed_margin

    def test_3_pre_combat_loader_no_post_wave_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "run1.jsonl"
            pre_state = _sample_state(wave=2, danger=6, dps_scale=1.0, hp=25.0)
            pre_state["gold"] = 42
            post_state = copy.deepcopy(pre_state)
            post_state["gold"] = 999  # sentinel value that MUST NOT leak into wave 2 input!
            recs = [
                {"type": "run_start", "run_id": "run-leak-check", "character_id": "character_well_rounded", "danger": 6},
                {"type": "decide_shop", "run_id": "run-leak-check", "build_state": pre_state, "request": {"offers": []}, "response": {"action": "go", "index": -1}},
                {"type": "wave_end", "run_id": "run-leak-check", "wave": 2, "result": "ok", "gold_earned": 55, "damage_taken": 3, "hits_taken": 1, "build_state": post_state},
                {"type": "run_end", "run_id": "run-leak-check", "final_wave": 2, "won": False},
            ]
            p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            samples, stats = load_combat_wave_samples([tmp], self.catalog, self.profiles, target_danger=6)
            self.assertEqual(stats["total_waves"], 1)
            # context_vec[2] is log1p(gold) / log1p(1000) -> must reflect pre_state (42), NOT post_state (999)!
            self.assertAlmostEqual(
                float(samples[0]["build_feats"]["context_vec"][2]),
                math.log1p(42.0) / math.log1p(1000.0),
                places=3,
            )
            self.assertAlmostEqual(float(samples[0]["survived"]), 1.0)
            self.assertAlmostEqual(float(samples[0]["gold_earned"]), 55.0)

    def test_4_world_model_forward_backward_and_auc(self):
        self.assertAlmostEqual(roc_auc_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0, places=6)
        self.assertAlmostEqual(roc_auc_score([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0, places=6)
        self.assertAlmostEqual(roc_auc_score([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "synth.jsonl"
            recs = []
            for w in range(1, 5):
                st = _sample_state(wave=w, danger=6, dps_scale=0.5 + 0.3 * w, hp=20.0 + 4.0 * w)
                recs.append({"type": "decide_shop", "run_id": f"r-0", "build_state": st, "request": {"offers": []}, "response": {"action": "go"}})
                recs.append({"type": "wave_end", "run_id": f"r-0", "wave": w, "result": "ok" if w < 4 else "lost", "gold_earned": 20 + 10 * w, "damage_taken": w, "hits_taken": 1, "build_state": st})
            recs.append({"type": "run_start", "run_id": "r-0", "character_id": "character_well_rounded", "danger": 6})
            recs.append({"type": "run_end", "run_id": "r-0", "final_wave": 4, "won": False})
            p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            samples, _ = load_combat_wave_samples([tmp], self.catalog, self.profiles, target_danger=6)

        batch = stack_wave_samples_to_device(samples, torch.device("cpu"))
        for use_phys in (False, True):
            m = CombatWorldModel(self.catalog.num_augments, feat_dim=self.catalog.feat_dim, d_model=32, n_layers=1, use_wave_physics=use_phys)
            loss, metrics = compute_world_model_loss(m, batch)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(torch.isfinite(v) for v in metrics.values()))
            self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in m.parameters()))

        # Split helpers deterministic & disjoint
        tr, va, te = split_wave_samples_train_val_test([{"run_id": f"id-{i}"} for i in range(100)])
        self.assertEqual(len(tr) + len(va) + len(te), 100)
        ftr, fva = split_wave_samples_kfold([{"run_id": f"id-{i}"} for i in range(50)], 0, 5)
        self.assertEqual({x["run_id"] for x in ftr} & {x["run_id"] for x in fva}, set())

    def test_5_compute_max_reliable_wave(self):
        synth = []
        for w in range(1, 21):
            tot = 150 if w <= 11 else (90 if w == 12 else 50)
            died = 30 if w <= 11 else (22 if w == 12 else 5)
            for i in range(tot):
                synth.append({"wave": w, "survived": 0.0 if i < died else 1.0})
        cutoff, counts = compute_max_reliable_wave(synth, min_samples=100, min_deaths=20, min_wave=8, max_wave=20)
        self.assertEqual(cutoff, 11)
        self.assertEqual(counts["11"]["total"], 150)
        self.assertEqual(counts["11"]["died"], 30)

    def test_6_wave_emb_hist_causal_dedup_and_nan_auc(self):
        # NaN scores must be filtered cleanly without hanging.
        self.assertAlmostEqual(
            roc_auc_score([0, 1, 0, 1], [0.1, 0.9, float("nan"), 0.8]), 1.0, places=6
        )

        # Duplicate (run_id, wave) across dirs must deduplicate (earlier dir wins) and hist_vec must be strictly causal.
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            def _write_run(d: str, gold_w1: int, dmg_w2: float) -> None:
                recs = [{"type": "run_start", "run_id": "dup-run", "character_id": "character_well_rounded", "danger": 6}]
                for w in (1, 2, 3):
                    st = _sample_state(wave=w, danger=6, hp=30.0)
                    st["gold"] = gold_w1 if w == 1 else 20
                    recs.append({"type": "decide_shop", "run_id": "dup-run", "build_state": st, "request": {"offers": []}, "response": {"action": "go"}})
                    recs.append({
                        "type": "wave_end",
                        "run_id": "dup-run",
                        "wave": w,
                        "result": "ok",
                        "gold_earned": 30,
                        "damage_taken": dmg_w2 if w == 2 else 0.0,
                        "hits_taken": 3 if (w == 2 and dmg_w2 > 0) else 0,
                        "build_state": st,
                    })
                recs.append({"type": "run_end", "run_id": "dup-run", "final_wave": 3, "won": False})
                (Path(d) / "dup.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

            _write_run(tmp1, gold_w1=11, dmg_w2=0.0)
            _write_run(tmp2, gold_w1=99, dmg_w2=15.0)
            samples, stats = load_combat_wave_samples([tmp1, tmp2], self.catalog, self.profiles, target_danger=6)
            self.assertEqual(stats["total_waves"], 3)
            self.assertEqual(stats["duplicates_dropped"], 3)
            # First dir (gold=11, dmg_w2=0) won over second dir (gold=99, dmg_w2=15).
            self.assertAlmostEqual(
                float(samples[0]["build_feats"]["context_vec"][2]),
                math.log1p(11.0) / math.log1p(1000.0),
                places=3,
            )
            # Wave 1 has no prior history; Wave 2 saw Wave 1 (dmg=0).
            self.assertEqual(float(samples[0]["hist_vec"][0]), 0.0)
            self.assertEqual(float(samples[1]["hist_vec"][0]), 1.0)
            self.assertEqual(float(samples[1]["hist_vec"][1]), 0.0)

            # Mutating wave 2 outcome must NOT change wave 2's own hist_vec, only wave 3's.
            _write_run(tmp1, gold_w1=11, dmg_w2=24.0)
            samples_b, _ = load_combat_wave_samples([tmp1], self.catalog, self.profiles, target_danger=6)
            self.assertTrue(np.allclose(samples[1]["hist_vec"], samples_b[1]["hist_vec"]))
            self.assertGreater(float(samples_b[2]["hist_vec"][1]), float(samples[2]["hist_vec"][1]))
            self.assertGreater(float(samples_b[2]["hist_vec"][7]), float(samples[2]["hist_vec"][7]))

        batch = stack_wave_samples_to_device(samples_b, torch.device("cpu"))
        m = CombatWorldModel(
            self.catalog.num_augments,
            feat_dim=self.catalog.feat_dim,
            d_model=32,
            n_layers=1,
            use_wave_physics=True,
            use_wave_emb=True,
            wave_emb_dim=8,
            use_hist=True,
        )
        loss, metrics = compute_world_model_loss(m, batch, wave_reg=0.5)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(torch.isfinite(v) for v in metrics.values()))
        self.assertIsNotNone(m.wave_embedding.weight.grad)
        self.assertIsNotNone(m.wave_bias_res.weight.grad)
        self.assertGreater(float(m.wave_bias_res.weight.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
