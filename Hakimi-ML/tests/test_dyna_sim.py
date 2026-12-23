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


if __name__ == "__main__":
    unittest.main()
