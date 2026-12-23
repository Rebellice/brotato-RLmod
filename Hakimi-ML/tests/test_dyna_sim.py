"""Unit tests for EconomyDB, BrotatoSimEnv, Dyna rollouts, and weighted Real+Sim IQL."""

from __future__ import annotations

import json
import math
import random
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
from brotato_ml.models.rl_agent_net import BuildRLNet, compute_iql_loss
from brotato_ml.rl_dataset import load_rl_transitions
from brotato_ml.sim import BrotatoSimEnv, load_economy_db, rollout_simulated_episodes
from brotato_ml.sim.brotato_sim import _recycle_value, _reroll_price, _sample_tier, _shop_price
from brotato_ml.wave_data import load_wave_profiles
from scripts import train_rl


class _DummyPolicy:
    """Fast deterministic policy exercising buy, lock, reroll, upgrade, crate, hextech."""

    def decide_menu(self, req):
        return {"action": "pick", "index": 0}

    def decide_hextech(self, req):
        if int(req.get("rerolls_left", 0)) == 9:
            return {"action": "reroll", "index": 0}
        return {"action": "pick", "index": 0}

    def decide_upgrade(self, req):
        return {"action": "pick", "index": 0}

    def decide_crate(self, req):
        return {"action": "take"}

    def decide_shop(self, req):
        offers = req.get("offers", [])
        for o in offers:
            if o.get("can_buy"):
                return {"action": "buy", "index": int(o["index"])}
        for o in offers:
            if not o.get("locked") and o.get("kind") == "weapon":
                return {"action": "lock", "index": int(o["index"])}
        if req.get("can_reroll") and int(req.get("rerolls_used", 0)) < 1:
            return {"action": "reroll", "index": -1}
        return {"action": "go", "index": -1}


class _DummyOracle:
    def predict_batch(self, pre_states, waves, danger, catalog, profiles):
        n = len(pre_states)
        p_surv = np.asarray([0.99 if w < 4 else 0.0 for w in waves], dtype=np.float32)
        return {
            "p_mean": p_surv,
            "p_std": np.full((n,), 0.04, dtype=np.float32),
            "gold_mean": np.asarray([30.0 + 18.0 * w for w in waves], dtype=np.float32),
            "dmg_mean": np.asarray([2.0 * w for w in waves], dtype=np.float32),
            "hits_mean": np.full((n,), 1.0, dtype=np.float32),
        }


class TestDynaSim(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.db = load_economy_db()
        cls.catalog = load_catalog()
        cls.profiles = load_wave_profiles()

    def test_1_economy_db_integrity(self):
        self.assertGreaterEqual(len(self.db.weapons), 250)
        self.assertGreaterEqual(len(self.db.items), 180)
        self.assertGreaterEqual(len(self.db.upgrades), 70)
        self.assertGreaterEqual(len(self.db.characters), 50)
        self.assertGreaterEqual(len(self.db.sets), 15)
        self.assertEqual(self.db.weapons["weapon_smg_1"]["upgrades_into"], "weapon_smg_2")
        self.assertIn("stat_attack_speed", [e[0] for e in self.db.items["item_coffee"]["effects"]])
        self.assertIn("set_gun", self.db.sets)
        for cid in ("character_well_rounded", "character_brawler", "character_mage"):
            self.assertIn(cid, self.db.characters)

    def test_2_sim_env_weapon_combine_and_rollout_jsonl(self):
        env = BrotatoSimEnv(
            run_id="sim-combine-test",
            character_id="character_well_rounded",
            danger=6,
            db=self.db,
            catalog=self.catalog,
            profiles=self.profiles,
            rng=random.Random(1),
        )
        for _ in range(env.weapon_slots):
            self.assertTrue(env._add_weapon_or_combine("weapon_smg_1"))
        self.assertTrue(env._would_combine("weapon_smg_1"))
        self.assertTrue(env._add_weapon_or_combine("weapon_smg_1"))
        self.assertTrue(any(w["my_id"] == "weapon_smg_2" for w in env.weapons))

        # Check wave index alignment (no off-by-1) and base/level-up HP tracking.
        env2 = BrotatoSimEnv(
            run_id="sim-align-test",
            character_id="character_well_rounded",
            danger=6,
            db=self.db,
            catalog=self.catalog,
            profiles=self.profiles,
            rng=random.Random(2),
        )
        bs1 = env2.prepare_for_wave(_DummyPolicy())
        self.assertEqual(bs1["wave"], 1)
        self.assertEqual(bs1["next_wave"]["wave"], 1)
        self.assertEqual(bs1["hp_max"], int(round(bs1["stats"]["stat_max_hp"])))
        hp_before = bs1["stats"]["stat_max_hp"]
        env2.settle_wave(survived=True, gold_earned=25, damage_taken=1, hits_taken=1)
        self.assertEqual(env2.wave, 2)
        bs2 = env2.prepare_for_wave(_DummyPolicy())
        self.assertEqual(bs2["wave"], 1)
        self.assertEqual(bs2["next_wave"]["wave"], 2)
        self.assertGreaterEqual(env2.base_stats["stat_max_hp"], hp_before)
        self.assertEqual(bs2["hp_max"], int(round(bs2["stats"]["stat_max_hp"])))

        with tempfile.TemporaryDirectory() as tmp:
            stats = rollout_simulated_episodes(
                num_runs=6,
                out_dir=tmp,
                policy=_DummyPolicy(),
                oracle=_DummyOracle(),
                danger=6,
                pessimism_beta=0.5,
                seed=7,
                batch_size=3,
                db=self.db,
                catalog=self.catalog,
                profiles=self.profiles,
            )
            self.assertEqual(stats["runs"], 6)
            self.assertGreaterEqual(stats["avg_wave"], 3.0)
            transitions, tstats = load_rl_transitions([tmp], self.catalog, target_danger=6)
            self.assertEqual(tstats["runs"], 6)
            self.assertGreater(len(transitions), 20)

    def test_3_weighted_real_plus_sim_train_keeps_val_real(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            real_dir = tmp_p / "real"
            sim_dir = tmp_p / "sim"
            out_dir = tmp_p / "out"
            rollout_simulated_episodes(
                num_runs=5,
                out_dir=real_dir,
                policy=_DummyPolicy(),
                oracle=_DummyOracle(),
                danger=6,
                seed=11,
                batch_size=5,
                db=self.db,
                catalog=self.catalog,
                profiles=self.profiles,
            )
            rollout_simulated_episodes(
                num_runs=8,
                out_dir=sim_dir,
                policy=_DummyPolicy(),
                oracle=_DummyOracle(),
                danger=6,
                seed=99,
                batch_size=8,
                db=self.db,
                catalog=self.catalog,
                profiles=self.profiles,
            )
            real_tr, _ = load_rl_transitions([real_dir], self.catalog, target_danger=6)
            sim_tr, _ = load_rl_transitions([sim_dir], self.catalog, target_danger=6)
            args = train_rl.build_arg_parser().parse_args(
                [
                    "--episodes-dirs", str(real_dir),
                    "--sim-dirs", str(sim_dir),
                    "--sim-weight", "0.35",
                    "--out-dir", str(out_dir),
                    "--target-danger", "6",
                    "--epochs", "2",
                    "--d-model", "32",
                    "--n-layers", "1",
                    "--n-heads", "4",
                    "--ensemble-size", "2",
                    "--batch-size", "16",
                    "--device", "cpu",
                    "--no-gpu-resident",
                ]
            )
            summary = train_rl.run_training(args)
            self.assertEqual(summary["num_sim_samples"], len(sim_tr))
            self.assertAlmostEqual(summary["sim_weight"], 0.35, places=6)
            # Validation set must be strictly smaller than real_tr (never inflated by sim_tr!).
            self.assertLess(summary["num_val_samples"], len(real_tr))
            self.assertGreater(summary["num_train_samples"], len(sim_tr))
            self.assertTrue(math.isfinite(float(summary["best_val_loss"])))

            # Verify legacy 8D checkpoint triggers fresh 6D training cleanly.
            self.assertEqual(summary["meta_feat_dim"], 6)
            ckpt = torch.load(out_dir / "rl_agent_best.pt", map_location="cpu", weights_only=False)
            self.assertEqual(ckpt["model_kwargs"]["meta_feat_dim"], 6)
            legacy_ckpt = dict(ckpt)
            legacy_kw = dict(ckpt["model_kwargs"])
            legacy_kw.pop("meta_feat_dim", None)
            legacy_ckpt["model_kwargs"] = legacy_kw
            self.assertFalse(train_rl._arch_matches(legacy_kw, ckpt["model_kwargs"]))

    def test_4_original_pck_formulas_and_truncation_bootstrap(self):
        # Exact ItemService.get_reroll_price(wave, count)
        self.assertEqual(_reroll_price(1, 0), 1)   # int(0.75)+1 = 1
        self.assertEqual(_reroll_price(2, 0), 2)   # int(1.5)+1 = 2
        self.assertEqual(_reroll_price(3, 0), 3)   # int(2.25)+1 = 3
        self.assertEqual(_reroll_price(5, 0), 5)   # int(3.75)+2 = 5
        self.assertEqual(_reroll_price(8, 0), 9)   # int(6)+3 = 9
        self.assertEqual(_reroll_price(8, 1), 12)  # 9 + 3 = 12

        # Exact ItemService.get_value inflation (0.11 vs *1.10)
        self.assertEqual(_shop_price(20, 5, 10.0, 0.0), int(20 + 5 + 20 * 5 * 0.11))
        self.assertEqual(_recycle_value(1, 5, 10.0, 0.0), 1)
        self.assertEqual(_recycle_value(20, 5, 10.0, 0.0), int(_shop_price(20, 5, 10.0, 0.0) * 0.25))

        # Exact stat key aliases & no stat_all player leak (blowgun debuff)
        env = BrotatoSimEnv(
            run_id="sim-pck-audit",
            character_id="character_well_rounded",
            danger=6,
            db=self.db,
            catalog=self.catalog,
            profiles=self.profiles,
            rng=random.Random(3),
            max_wave=3,
        )
        hp0 = env.base_stats["stat_max_hp"]
        env._apply_effects([["stat_percent_damage", 10.0], ["stat_hp_regeneration", 3.0], ["stat_all", 20.0]])
        self.assertEqual(env.base_stats["stat_damage"], 10.0)
        self.assertEqual(env.base_stats["stat_hp_regen"], 3.0)
        self.assertEqual(env.base_stats["stat_max_hp"], hp0)  # stat_all must NOT inflate player HP

        # Exact level-0 start, no harvesting double-count, +5% ceil harvesting growth, 1.0x XP
        self.assertEqual(env.level, 0)
        g0 = env.gold
        h0 = env.base_stats["stat_harvesting"]  # 8.0 for well_rounded
        env.settle_wave(survived=True, gold_earned=25, damage_taken=0, hits_taken=0)
        self.assertEqual(env.gold, g0 + 25)  # NO +8 double-count!
        self.assertEqual(env.base_stats["stat_harvesting"], h0 + math.ceil(h0 * 0.05))  # 9.0
        # 25 XP -> level 0->1 needs (0+4)^2=16, leaves 9 XP and +1 HP
        self.assertEqual(env.level, 1)
        self.assertAlmostEqual(env.xp, 9.0, places=5)
        self.assertEqual(env.pending_level_ups, [1])
        self.assertEqual(env.base_stats["stat_max_hp"], hp0 + 1.0)

        # W1-W2 shop guarantees EXACTLY 2 weapons + 2 items (no advisor_score field)
        w1_offers = env._roll_shop_offers(4, shop_wave=1)
        self.assertEqual(sum(1 for o in w1_offers if o["kind"] == "weapon"), 2)
        self.assertEqual(sum(1 for o in w1_offers if o["kind"] == "item"), 2)
        for o in w1_offers:
            self.assertNotIn("advisor_score", o)

        # Truncated rollout keeps done=False and truncated=True for TD bootstrapping!
        class _AlwaysSurviveOracle:
            def predict_batch(self, pre_states, waves, danger, catalog, profiles):
                n = len(pre_states)
                return {
                    "p_mean": np.full((n,), 1.0, dtype=np.float32),
                    "p_std": np.zeros((n,), dtype=np.float32),
                    "gold_mean": np.full((n,), 30.0, dtype=np.float32),
                    "dmg_mean": np.zeros((n,), dtype=np.float32),
                    "hits_mean": np.zeros((n,), dtype=np.float32),
                }

        with tempfile.TemporaryDirectory() as tmp:
            stats = rollout_simulated_episodes(
                num_runs=4,
                out_dir=tmp,
                policy=_DummyPolicy(),
                oracle=_AlwaysSurviveOracle(),
                danger=6,
                max_wave=3,
                pessimism_beta=0.0,
                seed=5,
                batch_size=4,
                db=self.db,
                catalog=self.catalog,
                profiles=self.profiles,
            )
            self.assertEqual(stats["truncated_runs"], 4)
            self.assertEqual(stats["wins"], 0)
            self.assertEqual(stats["max_wave_cap"], 3)
            tr, _ = load_rl_transitions([tmp], self.catalog, target_danger=6)
            self.assertTrue(all(t["truncated"] for t in tr))
            self.assertTrue(all(not t["done"] for t in tr))

    def test_5_epoch0_regression_guard_preserves_better_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            data_dir = tmp_p / "real"
            out_dir = tmp_p / "out"
            rollout_simulated_episodes(
                num_runs=6,
                out_dir=data_dir,
                policy=_DummyPolicy(),
                oracle=_DummyOracle(),
                danger=6,
                seed=21,
                batch_size=6,
                db=self.db,
                catalog=self.catalog,
                profiles=self.profiles,
            )
            # Train a tiny 1-member checkpoint first.
            a1 = train_rl.build_arg_parser().parse_args(
                [
                    "--episodes-dirs", str(data_dir),
                    "--out-dir", str(out_dir),
                    "--target-danger", "6",
                    "--epochs", "4",
                    "--d-model", "32",
                    "--n-layers", "1",
                    "--n-heads", "4",
                    "--ensemble-size", "1",
                    "--batch-size", "16",
                    "--lr", "1e-3",
                    "--device", "cpu",
                    "--no-gpu-resident",
                ]
            )
            s1 = train_rl.run_training(a1)
            ckpt1 = out_dir / "rl_agent_best.pt"
            sd1 = {
                k: v.clone()
                for k, v in torch.load(ckpt1, map_location="cpu", weights_only=False)["model_state_dict"].items()
            }
            # Now warm-start with an absurd LR that degrades val_loss; Epoch-0 guard MUST preserve exact ckpt1 weights!
            a2 = train_rl.build_arg_parser().parse_args(
                [
                    "--episodes-dirs", str(data_dir),
                    "--init-checkpoint", str(ckpt1),
                    "--out-dir", str(out_dir),
                    "--target-danger", "6",
                    "--epochs", "3",
                    "--patience", "2",
                    "--d-model", "32",
                    "--n-layers", "1",
                    "--n-heads", "4",
                    "--ensemble-size", "1",
                    "--batch-size", "16",
                    "--lr", "0.5",
                    "--warmstart-lr-scale", "1.0",
                    "--device", "cpu",
                    "--no-gpu-resident",
                ]
            )
            s2 = train_rl.run_training(a2)
            self.assertEqual(int(s2["best_epoch"]), 0)
            self.assertLess(float(s2["best_val_loss"]), float(s2["history"][0]["val_loss"]))
            sd2 = torch.load(ckpt1, map_location="cpu", weights_only=False)["model_state_dict"]
            for k in sd1:
                self.assertTrue(torch.equal(sd1[k], sd2[k]), f"weight {k} mutated despite epoch-0 guard")

    def test_6_compact_rl_tensor_store_matches_collate(self):
        from brotato_ml.rl_dataset import RLTransitionDataset, collate_rl_batch
        with tempfile.TemporaryDirectory() as tmp:
            rollout_simulated_episodes(
                num_runs=3,
                out_dir=tmp,
                policy=_DummyPolicy(),
                oracle=_DummyOracle(),
                danger=6,
                seed=33,
                batch_size=3,
                db=self.db,
                catalog=self.catalog,
                profiles=self.profiles,
            )
            tr, _ = load_rl_transitions([tmp], self.catalog, target_danger=6)
            tr = tr[:12]
            ref = collate_rl_batch([RLTransitionDataset(tr)[i] for i in range(len(tr))])
            store = train_rl.CompactRLTensorStore.from_samples(list(tr), device=torch.device("cpu"))
            self.assertEqual(store.data["state_before"]["hextech_feats"].dtype, torch.float16)
            self.assertEqual(store.data["state_before"]["weapon_mask"].dtype, torch.uint8)
            self.assertEqual(store.data["state_before"]["hextech_ids"].dtype, torch.int16)
            idx = torch.arange(len(tr), dtype=torch.long)
            view = train_rl.IndexedBatchView(store, idx)
            got = next(iter(view.iter_batches(len(tr), shuffle=False)))
            self.assertEqual(got["state_before"]["hextech_feats"].dtype, torch.float32)
            self.assertEqual(got["state_before"]["weapon_mask"].dtype, torch.float32)
            self.assertEqual(got["state_before"]["hextech_ids"].dtype, torch.long)
            torch.testing.assert_close(
                got["state_before"]["stats_vec"], ref["state_before"]["stats_vec"], atol=1e-2, rtol=1e-2
            )
            torch.testing.assert_close(got["meta_feats"], ref["meta_feats"], atol=1e-6, rtol=1e-6)
            self.assertTrue(torch.equal(got["done"], ref["done"]))
            self.assertTrue(torch.equal(got["truncated"], ref["truncated"]))
            self.assertTrue(torch.equal(got["cand_mask"], ref["cand_mask"]))
            self.assertTrue(torch.equal(got["action_type"], ref["action_type"]))


if __name__ == "__main__":
    unittest.main()
