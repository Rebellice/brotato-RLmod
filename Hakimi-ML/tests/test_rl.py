"""Tests for the true reward-driven offline-to-online RL system."""

from __future__ import annotations

import asyncio
import copy
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brotato_ml import rewards
from brotato_ml.catalog import load_catalog
from brotato_ml.features import apply_hypothetical_starting_weapon, encode_build_state
from brotato_ml.models.rl_agent_net import BuildRLNet, compute_iql_loss, expectile_loss
from brotato_ml.policies.collector_policy import AVOID_HEXTECH_IDS, CollectorPolicy
from brotato_ml.policies.rl_policy import PureRLPolicy
from brotato_ml.rl_dataset import (
    LOCK_FEAT_DIM,
    RLTransitionDataset,
    collate_rl_batch,
    extract_lock_feats,
    extract_meta_feats,
    load_rl_transitions,
    split_rl_transitions_by_run,
    split_rl_transitions_by_run_kfold,
)
from brotato_ml.server import HakimiMLServer
from scripts import rl_loop, train_rl

_STATE: dict = {}


def make_state(catalog, character_id: str, wave: int = 1, gold: int = 80, danger: int = 6) -> dict:
    aug_id = str(catalog.augments[0]["id"])
    return {
        "character_id": character_id,
        "wave": wave,
        "danger": danger,
        "gold": gold,
        "hp_cur": 32,
        "hp_max": 32,
        "stats": {
            "stat_max_hp": 14,
            "stat_hp_regen": 2,
            "stat_lifesteal": 1,
            "stat_damage": 5,
            "stat_melee_damage": 6,
            "stat_ranged_damage": 0,
            "stat_elemental_damage": 0,
            "stat_attack_speed": 20,
            "stat_crit_chance": 8,
            "stat_engineering": 0,
            "stat_range": -10,
            "stat_armor": 3,
            "stat_dodge": 10,
            "stat_speed": 10,
            "stat_luck": 5,
            "stat_harvesting": 8,
            "stat_xp_gain": 0,
            "stat_pickup_range": 0,
            "stat_items_price": 0,
            "stat_curse": 0,
        },
        "weapons": [
            {
                "my_id": "weapon_smg_1",
                "weapon_id": "weapon_smg",
                "tier": 0,
                "type": "ranged",
                "sets": ["set_gun"],
                "base_damage": 3.0,
                "cooldown": 0.07,
                "range": 400.0,
                "scaling": [["stat_ranged_damage", 0.5]],
            }
        ],
        "weapon_slots": 6,
        "items": {"item_coffee": 1},
        "hextech": [{"id": aug_id, "tier": "gold", "stacks": 1}],
        "next_wave": {"wave": wave + 1, "is_elite": False, "is_boss": False, "is_horde": False},
        "last_wave": {"damage_taken": 2.0, "hits_taken": 1, "gold_earned": 30.0},
    }


def write_synthetic_rl_episodes(episodes_dir: Path, catalog) -> None:
    episodes_dir.mkdir(parents=True, exist_ok=True)
    aug_ids = [str(a["id"]) for a in catalog.augments[:10]]
    configs = [
        ("rl-run-1", "character_well_rounded", 3, True, 6),
        ("rl-run-2", "character_brawler", 2, False, 6),
        ("rl-run-3", "character_mage", 2, False, 6),
        ("rl-run-4", "character_well_rounded", 1, False, 6),
        ("rl-run-danger1", "character_mage", 2, False, 1),
    ]
    menu_weapons = [
        "weapon_torch_1",
        "weapon_smg_1",
        "weapon_fist_1",
        "weapon_wand_1",
        "weapon_lightning_shiv_1",
        "weapon_claw_1",
    ]
    for run_idx, (run_id, char_id, n_waves, won, danger) in enumerate(configs):
        state = make_state(catalog, char_id, wave=1, gold=70, danger=danger)
        records: list[dict] = []
        # Starting weapon menu decision before run_start (as in live logs).
        options = [
            {"index": i, "id": menu_weapons[(run_idx + i) % len(menu_weapons)]}
            for i in range(4)
        ]
        records.append(
            {
                "type": "decide_menu",
                "event": "decide_menu",
                "req_id": 1,
                "run_id": run_id,
                "kind": "weapon",
                "build_state": None,
                "request": {
                    "type": "decide_menu",
                    "kind": "weapon",
                    "options": options,
                    "run_id": run_id,
                },
                "response": {"action": "pick", "index": options[run_idx % len(options)]["index"]},
                "action": "pick",
                "index": options[run_idx % len(options)]["index"],
            }
        )
        records.append(
            {
                "type": "run_start",
                "event": "run_start",
                "req_id": 2,
                "run_id": run_id,
                "character_id": char_id,
                "danger": danger,
                "starting_weapon": menu_weapons[run_idx % len(menu_weapons)],
                "hextech_installed": True,
                "time_scale": 4.0,
            }
        )
        for wave in range(1, n_waves + 1):
            state = copy.deepcopy(state)
            state["wave"] = wave
            state["gold"] = 70
            build_state = copy.deepcopy(state)
            hex_offers = [
                {
                    "index": i,
                    "id": aug_ids[(run_idx + wave + i) % len(aug_ids)],
                    "tier": "gold",
                    "can_pick": True,
                    "can_reroll": True,
                }
                for i in range(3)
            ]
            hex_action = "pick" if (run_idx + wave) % 3 != 0 else "reroll"
            hex_req = {
                "type": "decide_hextech",
                "req_id": 10 + wave * 20 + 1,
                "run_id": run_id,
                "build_state": copy.deepcopy(build_state),
                "tier": "gold",
                "rerolls_left": 3,
                "offers": hex_offers,
            }
            records.append(
                {
                    "type": "decide_hextech",
                    "event": "decide_hextech",
                    "req_id": hex_req["req_id"],
                    "run_id": run_id,
                    "build_state": copy.deepcopy(build_state),
                    "request": hex_req,
                    "response": {"action": hex_action, "index": 0, "explore": False, "score": 0.1},
                    "action": hex_action,
                    "index": 0,
                }
            )

            shop_offers = [
                {
                    "index": 0,
                    "kind": "item",
                    "id": "item_coffee",
                    "tier": 0,
                    "price": 10,
                    "locked": False,
                    "can_buy": True,
                    "would_combine": False,
                    "advisor_score": 12.0,
                    "effects": [["stat_attack_speed", 5.0]],
                },
                {
                    "index": 1,
                    "kind": "weapon",
                    "id": "weapon_fist_2",
                    "weapon_id": "weapon_fist",
                    "tier": 1,
                    "type": "melee",
                    "sets": ["set_unarmed"],
                    "base_damage": 8.0,
                    "cooldown": 0.65,
                    "range": 125.0,
                    "scaling": [["stat_melee_damage", 1.0]],
                    "price": 35,
                    "locked": False,
                    "can_buy": False,
                    "would_combine": False,
                    "advisor_score": 9.0,
                    "effects": [["stat_melee_damage", 1.0]],
                },
            ]
            shop_cycle = (run_idx + wave) % 3
            shop_action = ["buy", "reroll", "go"][shop_cycle]
            shop_req = {
                "type": "decide_shop",
                "req_id": 10 + wave * 20 + 2,
                "run_id": run_id,
                "build_state": copy.deepcopy(build_state),
                "reroll_price": 6,
                "rerolls_used": 0,
                "can_reroll": True,
                "offers": shop_offers,
            }
            records.append(
                {
                    "type": "decide_shop",
                    "event": "decide_shop",
                    "req_id": shop_req["req_id"],
                    "run_id": run_id,
                    "build_state": copy.deepcopy(build_state),
                    "request": shop_req,
                    "response": {
                        "action": shop_action,
                        "index": 0 if shop_action == "buy" else -1,
                        "explore": False,
                        "score": 0.2,
                    },
                    "action": shop_action,
                    "index": 0 if shop_action == "buy" else -1,
                }
            )

            up_offers = [
                {
                    "index": 0,
                    "id": "upgrade_armor_1",
                    "tier": 1,
                    "advisor_score": 6.0,
                    "can_pick": True,
                    "effects": [["stat_armor", 2.0]],
                },
                {
                    "index": 1,
                    "id": "upgrade_damage_1",
                    "tier": 1,
                    "advisor_score": 7.0,
                    "can_pick": True,
                    "effects": [["stat_damage", 5.0]],
                },
            ]
            up_action = "pick" if (run_idx + wave) % 4 != 0 else "reroll"
            up_req = {
                "type": "decide_upgrade",
                "req_id": 10 + wave * 20 + 3,
                "run_id": run_id,
                "build_state": copy.deepcopy(build_state),
                "reroll_price": 3,
                "can_reroll": True,
                "offers": up_offers,
            }
            records.append(
                {
                    "type": "decide_upgrade",
                    "event": "decide_upgrade",
                    "req_id": up_req["req_id"],
                    "run_id": run_id,
                    "build_state": copy.deepcopy(build_state),
                    "request": up_req,
                    "response": {"action": up_action, "index": 0 if up_action == "pick" else -1, "explore": False, "score": 0.1},
                    "action": up_action,
                    "index": 0 if up_action == "pick" else -1,
                }
            )

            crate_action = "take" if (run_idx + wave) % 2 == 0 else "recycle"
            crate_req = {
                "type": "decide_crate",
                "req_id": 10 + wave * 20 + 4,
                "run_id": run_id,
                "build_state": copy.deepcopy(build_state),
                "item": {
                    "kind": "item",
                    "id": "item_lumberjack_shirt",
                    "tier": 0,
                    "recycle_gold": 6,
                    "advisor_score": 4.0,
                    "effects": [["stat_max_hp", 2.0]],
                },
            }
            records.append(
                {
                    "type": "decide_crate",
                    "event": "decide_crate",
                    "req_id": crate_req["req_id"],
                    "run_id": run_id,
                    "build_state": copy.deepcopy(build_state),
                    "request": crate_req,
                    "response": {"action": crate_action, "explore": False, "score": 0.1},
                    "action": crate_action,
                }
            )

            if wave == n_waves:
                result = "won" if won else "lost"
            else:
                result = "ok"
            records.append(
                {
                    "type": "wave_end",
                    "event": "wave_end",
                    "req_id": 10 + wave * 20 + 5,
                    "run_id": run_id,
                    "wave": wave,
                    "result": result,
                    "damage_taken": float(wave * 2 + run_idx),
                    "hits_taken": 1,
                    "gold_earned": float(30 + wave * 5),
                    "build_state": copy.deepcopy(state),
                }
            )

        final_state = copy.deepcopy(state)
        final_state["wave"] = n_waves
        records.append(
            {
                "type": "run_end",
                "event": "run_end",
                "req_id": 9999,
                "run_id": run_id,
                "won": bool(won),
                "final_wave": n_waves,
                "character_id": char_id,
                "danger": danger,
                "final_build_state": final_state,
            }
        )
        with (episodes_dir / f"{run_id}.jsonl").open("w", encoding="utf-8") as handle:
            for rec in records:
                handle.write(json.dumps(rec) + "\n")


def write_lock_episode(episodes_dir: Path, catalog) -> dict:
    episodes_dir.mkdir(parents=True, exist_ok=True)
    run_id = "rl-lock-run"
    state = make_state(catalog, "character_well_rounded", wave=1, gold=50, danger=6)
    shop_offers = [
        {
            "index": 0,
            "kind": "item",
            "id": "item_coffee",
            "tier": 0,
            "price": 10,
            "locked": False,
            "can_buy": True,
            "would_combine": False,
            "advisor_score": 12.0,
            "effects": [["stat_attack_speed", 5.0]],
        },
        {
            "index": 1,
            "kind": "weapon",
            "id": "weapon_fist_2",
            "weapon_id": "weapon_fist",
            "tier": 1,
            "type": "melee",
            "sets": ["set_unarmed"],
            "base_damage": 8.0,
            "cooldown": 0.65,
            "range": 125.0,
            "scaling": [["stat_melee_damage", 1.0]],
            "price": 100,
            "locked": False,
            "can_buy": False,
            "would_combine": False,
            "advisor_score": 9.0,
            "effects": [],
        },
    ]
    shop_req = {
        "type": "decide_shop",
        "req_id": 12,
        "run_id": run_id,
        "build_state": copy.deepcopy(state),
        "reroll_price": 6,
        "rerolls_used": 0,
        "can_reroll": True,
        "offers": shop_offers,
    }
    records = [
        {
            "type": "run_start",
            "event": "run_start",
            "req_id": 1,
            "run_id": run_id,
            "character_id": "character_well_rounded",
            "danger": 6,
            "starting_weapon": "weapon_smg_1",
        },
        {
            "type": "decide_shop",
            "event": "decide_shop",
            "req_id": shop_req["req_id"],
            "run_id": run_id,
            "build_state": copy.deepcopy(state),
            "request": shop_req,
            "response": {"action": "lock", "index": 1, "explore": False, "score": 0.0},
            "action": "lock",
            "index": 1,
        },
        {
            "type": "wave_end",
            "event": "wave_end",
            "req_id": 20,
            "run_id": run_id,
            "wave": 1,
            "result": "ok",
            "damage_taken": 2.0,
            "hits_taken": 1,
            "gold_earned": 30.0,
            "build_state": copy.deepcopy(state),
        },
        {
            "type": "run_end",
            "event": "run_end",
            "req_id": 99,
            "run_id": run_id,
            "won": False,
            "final_wave": 1,
            "character_id": "character_well_rounded",
            "danger": 6,
            "final_build_state": copy.deepcopy(state),
        },
    ]
    with (episodes_dir / f"{run_id}.jsonl").open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec) + "\n")
    return state


def setUpModule() -> None:
    tmp = tempfile.TemporaryDirectory()
    episodes_dir = Path(tmp.name) / "episodes_rl"
    out_dir = Path(tmp.name) / "checkpoints_rl"
    catalog = load_catalog()
    write_synthetic_rl_episodes(episodes_dir, catalog)
    train_rl.main(
        [
            "--episodes-dirs",
            str(episodes_dir),
            "--out-dir",
            str(out_dir),
            "--target-danger",
            "6",
            "--epochs",
            "3",
            "--batch-size",
            "16",
            "--d-model",
            "64",
            "--dropout",
            "0.20",
            "--seed",
            "42",
            "--device",
            "auto",
        ]
    )
    _STATE.update(
        {
            "tmpdir": tmp,
            "episodes_dir": episodes_dir,
            "out_dir": out_dir,
            "catalog": catalog,
            "checkpoint_path": out_dir / "rl_agent_best.pt",
            "latest_path": out_dir / "rl_agent_latest.pt",
            "summary_path": out_dir / "rl_train_summary.json",
            "checkpoint": torch.load(
                out_dir / "rl_agent_best.pt", map_location="cpu", weights_only=False
            ),
        }
    )


def tearDownModule() -> None:
    tmp = _STATE.get("tmpdir")
    if tmp is not None:
        tmp.cleanup()


class TestRewards(unittest.TestCase):
    def test_1_wave_reward_monotonic_and_win_jackpot(self):
        self.assertEqual(rewards.WAVE_REWARD_GAMMA, 0.96)
        self.assertEqual(rewards.RETURN_SCALE, 40.0)
        r1 = rewards.compute_wave_reward(1, True, False, 38.0, 0.0, 20.0)
        r5 = rewards.compute_wave_reward(5, True, False, 110.0, 0.0, 20.0)
        r10 = rewards.compute_wave_reward(10, True, False, 200.0, 0.0, 20.0)
        r15 = rewards.compute_wave_reward(15, True, False, 290.0, 0.0, 20.0)
        self.assertGreater(r15, r10)
        self.assertGreater(r10, r5)
        self.assertGreater(r5, r1)
        self.assertLess(
            rewards.compute_wave_reward(3, False, False, 0.0, 0.0, 20.0), -1.0
        )
        win_extra = rewards.compute_wave_reward(20, True, True, 400.0, 0.0, 20.0) - rewards.compute_wave_reward(20, True, False, 400.0, 0.0, 20.0)
        self.assertAlmostEqual(win_extra, 40.0, places=5)

    def test_2_episode_returns_discount_backup_and_jackpot(self):
        events = [
            {
                "wave": 2,
                "result": "won",
                "won": True,
                "gold_earned": 60.0,
                "damage_taken": 5.0,
                "build_state": {"hp_max": 30},
            },
            {
                "wave": 1,
                "result": "ok",
                "gold_earned": 40.0,
                "damage_taken": 3.0,
                "build_state": {"hp_max": 30},
            },
        ]
        returns = rewards.compute_episode_returns(events)
        self.assertEqual(list(returns.keys()), [1, 2])
        self.assertEqual(returns[1]["next_wave"], 2)
        self.assertFalse(returns[1]["done"])
        self.assertTrue(returns[2]["done"])
        self.assertAlmostEqual(
            returns[1]["mc_return"],
            returns[1]["reward"] + 0.96 * returns[2]["mc_return"],
            places=6,
        )
        # Win jackpot propagates into wave 1's discounted MC return.
        self.assertGreater(returns[2]["reward"], 41.5)
        total = rewards.episode_total_return(events)
        self.assertAlmostEqual(
            total, returns[1]["reward"] + returns[2]["reward"], places=6
        )


class TestBuildRLNetAndLoss(unittest.TestCase):
    def test_1_forward_score_meta_and_iql_backward_finite(self):
        catalog = _STATE["catalog"]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        samples, _ = load_rl_transitions(
            [_STATE["episodes_dir"]], catalog, target_danger=6
        )
        self.assertGreater(len(samples), 0)
        batch = collate_rl_batch(
            [RLTransitionDataset(samples)[i] for i in range(min(8, len(samples)))]
        )
        batch = {
            key: (
                {k: v.to(device) for k, v in val.items()}
                if isinstance(val, dict) and val and isinstance(next(iter(val.values())), torch.Tensor)
                else val
            )
            for key, val in batch.items()
        }
        # Move remaining tensors.
        for key in (
            "meta_feats",
            "action_type",
            "wave_reward",
            "mc_return",
            "done",
            "next_survive",
            "rem_waves",
            "cand_mask",
            "cand_pos",
        ):
            batch[key] = batch[key].to(device)

        model = BuildRLNet(catalog.num_augments, d_model=64, dropout=0.20).to(device)
        target = BuildRLNet(catalog.num_augments, d_model=64, dropout=0.20).to(device)
        target.load_state_dict(model.state_dict())
        outputs = model(batch["state_before"])
        self.assertEqual(outputs["state_h"].shape, (len(batch["meta"]), 64))
        for key in ("v", "q1", "q2", "q_min", "next_survive_logit", "rem_waves"):
            self.assertEqual(outputs[key].shape, (len(batch["meta"]),), key)
            self.assertTrue(torch.all(torch.isfinite(outputs[key])), key)
        meta_q = model.score_meta_action(outputs["state_h"], batch["meta_feats"])
        self.assertEqual(meta_q.shape, (len(batch["meta"]), 4))
        self.assertTrue(torch.all(torch.isfinite(meta_q)))

        loss, metrics = compute_iql_loss(model, target, batch)
        self.assertTrue(torch.isfinite(loss))
        for value in metrics.values():
            self.assertTrue(math.isfinite(float(value)))
        model.zero_grad()
        loss.backward()
        grad_count = 0
        for param in model.parameters():
            if param.grad is not None:
                grad_count += 1
                self.assertTrue(torch.all(torch.isfinite(param.grad)))
        self.assertGreater(grad_count, 0)
        self.assertIsNotNone(model.v_head.weight.grad)
        self.assertIsNotNone(model.q1_head[0].weight.grad)
        self.assertIsNotNone(model.q2_head[0].weight.grad)
        self.assertIsNotNone(model.meta_mlp[0].weight.grad)
        self.assertEqual(float(expectile_loss(torch.tensor([0.0])).item()), 0.0)


class TestRLDataset(unittest.TestCase):
    def test_1_strict_danger_filter_and_transition_extraction(self):
        catalog = _STATE["catalog"]
        samples, summary = load_rl_transitions(
            [_STATE["episodes_dir"]], catalog, target_danger=6
        )
        self.assertEqual(summary["runs"], 4)
        self.assertEqual(summary["wins"], 1)
        self.assertGreaterEqual(summary["skipped_wrong_danger"], 1)
        self.assertGreater(summary["transitions"], 0)
        self.assertEqual(len(samples), summary["transitions"])
        self.assertGreaterEqual(summary["unique_starting_weapons"], 2)
        for key in (
            "runs",
            "wins",
            "avg_wave",
            "median_wave",
            "max_wave",
            "avg_total_return",
            "per_char",
            "skipped_wrong_danger",
            "unique_starting_weapons",
            "transitions",
        ):
            self.assertIn(key, summary)
        self.assertNotIn("rl-run-danger1", {s["run_id"] for s in samples})

        # cand_states preserved for pick decisions.
        with_cands = [s for s in samples if len(s["cand_states"]) >= 2]
        self.assertGreater(len(with_cands), 0)
        for sample in samples[:10]:
            self.assertEqual(sample["meta_feats"].shape, (9,))
            self.assertTrue(np.all(np.isfinite(sample["meta_feats"])))
            self.assertIsInstance(sample["action_type"], int)
            self.assertIsInstance(sample["done"], bool)

        meta = extract_meta_feats(
            {"reroll_price": 0, "rerolls_left": 4, "rerolls_used": 2, "offers": [{"advisor_score": 2.0}]},
            {"gold": 100, "wave": 10},
        )
        meta_no_adv = extract_meta_feats(
            {"reroll_price": 0, "rerolls_left": 4, "rerolls_used": 2, "offers": [{"advisor_score": -999.0}]},
            {"gold": 100, "wave": 10},
        )
        self.assertEqual(meta.shape, (9,))
        self.assertTrue(np.all(np.isfinite(meta)))
        np.testing.assert_allclose(meta, meta_no_adv, atol=1e-7)
        self.assertAlmostEqual(float(meta[0]), 0.5, places=5)
        self.assertAlmostEqual(float(meta[4]), 0.5, places=5)
        self.assertAlmostEqual(float(meta[5]), 1.0, places=5)

        train, val = split_rl_transitions_by_run(samples, val_frac=0.25, seed=42)
        train_ids = {s["run_id"] for s in train}
        val_ids = {s["run_id"] for s in val}
        self.assertEqual(train_ids & val_ids, set())
        self.assertGreater(len(train), 0)
        self.assertGreater(len(val), 0)

        item = RLTransitionDataset(samples)[0]
        batch = collate_rl_batch(
            [RLTransitionDataset(samples)[i] for i in range(min(4, len(samples)))]
        )
        self.assertEqual(batch["action_type"].shape, (min(4, len(samples)),))
        self.assertIn("cand_mask", batch)
        self.assertIn("cand_states", batch)

    def test_2_passive_go_and_exploratory_go_filtered(self):
        catalog = _STATE["catalog"]
        with tempfile.TemporaryDirectory() as tmp:
            ep = Path(tmp) / "ep.jsonl"
            bs_low = make_state(catalog, "character_mage", wave=3, gold=5)
            bs_hi = make_state(catalog, "character_mage", wave=3, gold=120)
            recs = [
                {"event": "run_start", "run_id": "g-test", "character_id": "character_mage", "danger": 6},
                # 1) Passive go (empty offers, cannot reroll) -> MUST be skipped.
                {"event": "decide_shop", "run_id": "g-test", "build_state": bs_low, "action": "go", "index": -1, "explore": False,
                 "request": {"can_reroll": False, "reroll_price": 10, "offers": []}},
                # 2) Exploratory active go -> MUST be skipped.
                {"event": "decide_shop", "run_id": "g-test", "build_state": bs_hi, "action": "go", "index": -1, "explore": True,
                 "request": {"can_reroll": True, "reroll_price": 5, "offers": [{"index": 0, "id": "item_tree", "price": 20, "can_buy": True, "locked": False}]}},
                # 3) Active go (buyable exists) -> MUST be kept.
                {"event": "decide_shop", "run_id": "g-test", "build_state": bs_hi, "action": "go", "index": -1, "explore": False,
                 "request": {"can_reroll": False, "reroll_price": 5, "offers": [{"index": 0, "id": "item_tree", "price": 20, "can_buy": True, "locked": False}]}},
                # 4) Active go (lockable exists even without buy/reroll) -> MUST be kept.
                {"event": "decide_shop", "run_id": "g-test", "build_state": bs_low, "action": "go", "index": -1, "explore": False,
                 "request": {"can_reroll": False, "reroll_price": 10, "offers": [{"index": 0, "id": "item_tree", "price": 20, "can_buy": False, "locked": False}]}},
                {"event": "wave_end", "run_id": "g-test", "wave": 3, "result": "ok", "gold_earned": 50, "damage_taken": 0, "hits_taken": 0, "build_state": bs_hi},
                {"event": "run_end", "run_id": "g-test", "character_id": "character_mage", "danger": 6, "final_wave": 3, "won": False},
            ]
            ep.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            samples, _ = load_rl_transitions([tmp], catalog, target_danger=6)
        go_samples = [s for s in samples if s["action_type"] == 2]
        self.assertEqual(len(go_samples), 2)


class TestPureRLPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = _STATE["catalog"]
        cls.aug_ids = [str(a["id"]) for a in cls.catalog.augments]
        cls.policy = PureRLPolicy(
            cls.catalog,
            _STATE["checkpoint_path"],
            device="auto",
            temperature=0.0,
            epsilon=0.0,
            wean_alpha=0.0,
            target_chars=[
                "character_well_rounded",
                "character_brawler",
                "character_mage",
            ],
            target_danger=6,
        )

    def test_1_menu_weapon_difficulty_character_and_temperature_explore(self):
        options = [
            {"index": 0, "id": "weapon_torch_1", "advisor_score": 0.0},
            {"index": 1, "id": "weapon_smg_2", "advisor_score": -5.0},
            {"index": 2, "id": "weapon_taser_1", "advisor_score": 20.0},
            {"index": 3, "id": "weapon_fist_1", "advisor_score": 0.0},
            {"index": 4, "id": "weapon_wand_1", "advisor_score": 0.0},
        ]
        res = self.policy.decide_menu(
            {
                "type": "decide_menu",
                "kind": "weapon",
                "character_id": "character_mage",
                "options": options,
            }
        )
        self.assertEqual(res["action"], "pick")
        self.assertIn(res["index"], {o["index"] for o in options})
        self.assertTrue(math.isfinite(float(res["score"])))

        explorer = PureRLPolicy(
            self.catalog,
            _STATE["checkpoint_path"],
            device="auto",
            temperature=5.0,
            epsilon=0.0,
            wean_alpha=0.0,
            target_danger=6,
        )
        explorer.rng = random.Random(123)
        picked = set()
        for _ in range(60):
            res = explorer.decide_menu(
                {
                    "type": "decide_menu",
                    "kind": "weapon",
                    "character_id": "character_well_rounded",
                    "options": options,
                }
            )
            picked.add(res["index"])
        self.assertGreaterEqual(len(picked), 2)

        diff = self.policy.decide_menu(
            {
                "type": "decide_menu",
                "kind": "difficulty",
                "options": [
                    {"index": 0, "id": "difficulty_0", "danger": 0},
                    {"index": 1, "id": "difficulty_5", "danger": 5},
                    {"index": 2, "id": "difficulty_6", "danger": 6},
                ],
            }
        )
        self.assertEqual(diff["index"], 2)

        char_opts = [
            {"index": 0, "id": "character_well_rounded"},
            {"index": 1, "id": "character_brawler"},
            {"index": 2, "id": "character_mage"},
        ]
        picks = [
            self.policy.decide_menu(
                {"type": "decide_menu", "kind": "character", "options": char_opts}
            )["index"]
            for _ in range(3)
        ]
        self.assertEqual(sorted(picks), [0, 1, 2])

    def test_2_shop_upgrade_crate_and_hextech_pure_neural_masks(self):
        state = make_state(self.catalog, "character_well_rounded", wave=4, gold=60)
        # Shop: legal masks respected across random offers.
        offers = [
            {
                "index": 0,
                "kind": "item",
                "id": "item_coffee",
                "tier": 0,
                "price": 10,
                "locked": False,
                "can_buy": True,
                "would_combine": False,
                "advisor_score": -100.0,
                "effects": [["stat_attack_speed", 5.0]],
            },
            {
                "index": 1,
                "kind": "weapon",
                "id": "weapon_fist_1",
                "weapon_id": "weapon_fist",
                "tier": 0,
                "type": "melee",
                "sets": [],
                "price": 999,
                "locked": False,
                "can_buy": True,
                "would_combine": False,
                "advisor_score": 99.0,
                "effects": [],
            },
            {
                "index": 2,
                "kind": "weapon",
                "id": "weapon_taser_1",
                "weapon_id": "weapon_taser",
                "tier": 1,
                "type": "elemental",
                "sets": ["set_elemental"],
                "price": 50,
                "locked": True,
                "can_buy": False,
                "would_combine": False,
                "advisor_score": 50.0,
                "effects": [],
            },
            {
                "index": 3,
                "kind": "weapon",
                "id": "weapon_smg_1",
                "weapon_id": "weapon_smg",
                "tier": 0,
                "type": "ranged",
                "sets": ["set_gun"],
                "price": 999,
                "locked": False,
                "can_buy": False,
                "would_combine": False,
                "advisor_score": 30.0,
                "effects": [],
            },
        ]
        for _ in range(10):
            res = self.policy.decide_shop(
                {
                    "type": "decide_shop",
                    "build_state": state,
                    "reroll_price": 6,
                    "rerolls_used": 0,
                    "can_reroll": True,
                    "offers": offers,
                }
            )
            self.assertIn(res["action"], ("buy", "lock", "reroll", "go"))
            by_idx = {o["index"]: o for o in offers}
            if res["action"] == "buy":
                chosen = by_idx[res["index"]]
                self.assertTrue(chosen["can_buy"])
                self.assertLessEqual(chosen["price"], state["gold"])
            elif res["action"] == "lock":
                chosen = by_idx[res["index"]]
                self.assertFalse(chosen["locked"])
                self.assertFalse(chosen["can_buy"])
                self.assertNotEqual(res["index"], 1)
            elif res["action"] == "reroll":
                self.assertTrue(state["gold"] >= 6)
            else:
                self.assertEqual(res["index"], -1)

        # Upgrade legal masks.
        up_offers = [
            {"index": 0, "id": "upgrade_a", "tier": 1, "can_pick": True, "advisor_score": -20.0, "effects": [["stat_armor", 2.0]]},
            {"index": 1, "id": "upgrade_b", "tier": 1, "can_pick": False, "advisor_score": 50.0, "effects": [["stat_damage", 4.0]]},
            {"index": 2, "id": "upgrade_c", "tier": 1, "can_pick": True, "advisor_score": 0.0, "effects": [["stat_max_hp", 3.0]]},
        ]
        for can_reroll, reroll_price in ((True, 3), (False, 3), (True, 500)):
            res = self.policy.decide_upgrade(
                {
                    "type": "decide_upgrade",
                    "build_state": state,
                    "can_reroll": can_reroll,
                    "reroll_price": reroll_price,
                    "offers": up_offers,
                }
            )
            self.assertIn(res["action"], ("pick", "reroll"))
            if res["action"] == "reroll":
                self.assertTrue(can_reroll and state["gold"] >= reroll_price)
                self.assertEqual(res["index"], -1)
            else:
                self.assertIn(res["index"], {0, 2})

        crate = self.policy.decide_crate(
            {
                "type": "decide_crate",
                "build_state": state,
                "item": {
                    "kind": "item",
                    "id": "item_lumberjack_shirt",
                    "tier": 0,
                    "recycle_gold": 100,
                    "advisor_score": 50.0,
                    "effects": [["stat_max_hp", 2.0]],
                },
            }
        )
        self.assertIn(crate["action"], ("take", "recycle"))
        self.assertTrue(math.isfinite(float(crate["score"])))

        # Hextech: never pick AVOID_HEXTECH_IDS, respect pick/reroll masks.
        avoid = sorted(AVOID_HEXTECH_IDS)
        offers_hex = [
            {"index": 0, "id": avoid[0], "tier": "prismatic", "can_pick": True, "can_reroll": True},
            {"index": 1, "id": avoid[1], "tier": "prismatic", "can_pick": True, "can_reroll": True},
            {"index": 2, "id": "gold_crystal_heart", "tier": "prismatic", "can_pick": True, "can_reroll": True},
        ]
        for rerolls_left in (0, 4):
            for _ in range(5):
                res = self.policy.decide_hextech(
                    {
                        "type": "decide_hextech",
                        "build_state": state,
                        "tier": "prismatic",
                        "rerolls_left": rerolls_left,
                        "offers": offers_hex,
                    }
                )
                self.assertIn(res["action"], ("pick", "reroll"))
                if res["action"] == "pick":
                    self.assertEqual(res["index"], 2)
                else:
                    self.assertGreater(rerolls_left, 0)
                    self.assertIn(res["index"], (0, 1))

        blocked = [
            {"index": 0, "id": "gold_crystal_heart", "tier": "gold", "can_pick": True, "can_reroll": True},
            {"index": 1, "id": "gold_mark_of_the_weak", "tier": "gold", "can_pick": False, "can_reroll": True},
        ]
        res = self.policy.decide_hextech(
            {
                "type": "decide_hextech",
                "build_state": state,
                "tier": "gold",
                "rerolls_left": 2,
                "offers": blocked,
            }
        )
        self.assertEqual(res["action"], "reroll")
        self.assertEqual(res["index"], 1)

        all_avoid = [
            {"index": 0, "id": avoid[0], "tier": "prismatic", "can_pick": True, "can_reroll": True},
            {"index": 1, "id": avoid[2], "tier": "prismatic", "can_pick": True, "can_reroll": True},
        ]
        res = self.policy.decide_hextech(
            {
                "type": "decide_hextech",
                "build_state": state,
                "tier": "prismatic",
                "rerolls_left": 3,
                "offers": all_avoid,
            }
        )
        self.assertEqual(res["action"], "reroll")

    def test_3_zero_wean_alpha_ignores_pasha_advisor_rules(self):
        state = make_state(self.catalog, "character_brawler", wave=5, gold=80)
        # Force neural Q-values so buying the negative-advisor offer has highest Q.
        fake_outputs = {"state_h": torch.zeros((2, self.policy.model.d_model)), "q_min": torch.tensor([0.9, 0.1])}
        fake_meta = torch.tensor([[0.0, 0.0, 0.0, 0.0]])
        offer = {
            "index": 0,
            "kind": "weapon",
            "id": "weapon_smg_1",
            "weapon_id": "weapon_smg",
            "tier": 0,
            "type": "ranged",
            "sets": [],
            "price": 10,
            "locked": False,
            "can_buy": True,
            "would_combine": False,
            "advisor_score": -50.0,
            "effects": [],
        }
        with mock.patch.object(self.policy, "_forward_states", return_value=fake_outputs), mock.patch.object(
            self.policy.model, "score_meta_action", return_value=fake_meta
        ):
            res = self.policy.decide_shop(
                {
                    "type": "decide_shop",
                    "build_state": state,
                    "can_reroll": False,
                    "reroll_price": 0,
                    "offers": [offer],
                }
            )
        self.assertEqual(res["action"], "buy")
        self.assertEqual(res["index"], 0)


    def test_4_lock_action_type_feats_and_lock_mlp_gradients(self):
        catalog = _STATE["catalog"]
        self.assertEqual(LOCK_FEAT_DIM, 6)
        with tempfile.TemporaryDirectory() as tmp:
            episodes_dir = Path(tmp) / "lock_episodes"
            write_lock_episode(episodes_dir, catalog)
            samples, _ = load_rl_transitions(
                [episodes_dir], catalog, target_danger=6
            )
            lock_samples = [
                s
                for s in samples
                if s.get("event") == "decide_shop" and s.get("action") == "lock"
            ]
            self.assertEqual(len(lock_samples), 1)
            lock_sample = lock_samples[0]
            self.assertEqual(lock_sample["action_type"], 5)
            self.assertEqual(lock_sample["lock_feats"].shape, (LOCK_FEAT_DIM,))
            self.assertTrue(np.all(np.isfinite(lock_sample["lock_feats"])))
            self.assertGreater(
                float(np.max(np.abs(lock_sample["lock_feats"]))), 0.0
            )
            # Lock afterstate must encode the locked item (price=0 hypothetical).
            self.assertNotEqual(
                lock_sample["afterstate"]["weapon_feats"].tobytes(),
                lock_sample["state_before"]["weapon_feats"].tobytes(),
            )
            feats = extract_lock_feats(
                {"price": 100, "kind": "weapon", "would_combine": True},
                {"offers": [{"locked": True}, {"locked": False}]},
                {"gold": 50, "wave": 4},
            )
            self.assertEqual(feats.shape, (LOCK_FEAT_DIM,))
            self.assertAlmostEqual(float(feats[0]), 1.0, places=5)
            self.assertAlmostEqual(float(feats[1]), 0.5, places=5)
            self.assertAlmostEqual(float(feats[2]), 0.25, places=5)
            self.assertAlmostEqual(float(feats[3]), 0.2, places=5)
            self.assertAlmostEqual(float(feats[4]), 1.0, places=5)
            self.assertAlmostEqual(float(feats[5]), 1.0, places=5)

            dataset = RLTransitionDataset(samples)
            batch = collate_rl_batch([dataset[i] for i in range(len(samples))])
            self.assertEqual(
                batch["lock_feats"].shape, (len(samples), LOCK_FEAT_DIM)
            )
            self.assertEqual(batch["lock_feats"].dtype, torch.float32)

            model = BuildRLNet(catalog.num_augments, d_model=32, dropout=0.0)
            target = BuildRLNet(catalog.num_augments, d_model=32, dropout=0.0)
            target.load_state_dict(model.state_dict())
            loss, metrics = compute_iql_loss(model, target, batch)
            self.assertTrue(torch.isfinite(loss))
            for value in metrics.values():
                self.assertTrue(math.isfinite(float(value)))
            model.zero_grad()
            loss.backward()
            lock_params = list(model.lock_mlp.parameters())
            self.assertTrue(
                any(
                    p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
                    for p in lock_params
                )
            )
            for p in lock_params:
                if p.grad is not None:
                    self.assertTrue(torch.all(torch.isfinite(p.grad)))

    def test_5_existing_lock_policy_uses_score_lock_action_not_free_qmin(self):
        policy = PureRLPolicy(
            _STATE["catalog"],
            _STATE["checkpoint_path"],
            device="auto",
            temperature=0.0,
            epsilon=0.0,
            wean_alpha=0.0,
            target_danger=6,
        )
        state = make_state(
            _STATE["catalog"], "character_well_rounded", wave=5, gold=60
        )
        offer = {
            "index": 0,
            "kind": "weapon",
            "id": "weapon_fist_2",
            "weapon_id": "weapon_fist",
            "tier": 1,
            "type": "melee",
            "sets": ["set_unarmed"],
            "price": 999,
            "locked": False,
            "can_buy": False,
            "would_combine": False,
            "advisor_score": 50.0,
            "effects": [],
        }
        d_model = policy.model.d_model
        # Free-item Q is very high, but learned lock head says locking is bad.
        fake_outputs = {
            "state_h": torch.zeros((2, d_model)),
            "q_min": torch.tensor([0.9, 5.0]),
        }
        fake_meta = torch.tensor([[0.0, 0.5, 0.0, 0.0]])  # shop_go_q = 0.5
        fake_lock_q = torch.tensor([-1.0])
        with mock.patch.object(
            policy, "_forward_states", return_value=fake_outputs
        ), mock.patch.object(
            policy.model, "score_meta_action", return_value=fake_meta
        ), mock.patch.object(
            policy.model, "score_lock_action", return_value=fake_lock_q
        ) as lock_mock:
            res = policy.decide_shop(
                {
                    "type": "decide_shop",
                    "build_state": state,
                    "can_reroll": False,
                    "reroll_price": 0,
                    "offers": [offer],
                }
            )
        self.assertGreaterEqual(lock_mock.call_count, 1)
        self.assertIn(res["action"], ("go", "buy"))
        self.assertNotEqual(res["action"], "lock")

    def test_6_absorbing_go_excluded_from_shop_exploration(self):
        policy = PureRLPolicy(
            _STATE["catalog"],
            _STATE["checkpoint_path"],
            device="auto",
            temperature=10.0,
            epsilon=1.0,
            wean_alpha=0.0,
            target_danger=6,
        )
        # Non-go candidate beats go -> random exploration MUST stay within non-go (including lock-only!).
        for cands in (
            [{"action": "buy", "index": 0, "score": 0.5}, {"action": "go", "index": -1, "score": 0.1}],
            [{"action": "lock", "index": 0, "score": 0.5}, {"action": "go", "index": -1, "score": 0.1}],
            [{"action": "reroll", "index": -1, "score": 0.5}, {"action": "go", "index": -1, "score": 0.1}],
        ):
            for _ in range(40):
                res = policy._select_shop_candidate(cands)
                self.assertNotEqual(res["action"], "go")

        # When greedy IS go, return go with explore=False immediately.
        go_best = [
            {"action": "buy", "index": 0, "score": 0.1},
            {"action": "lock", "index": 1, "score": 0.2},
            {"action": "go", "index": -1, "score": 0.9},
        ]
        res_go = policy._select_shop_candidate(go_best)
        self.assertEqual(res_go["action"], "go")
        self.assertFalse(res_go["explore"])

        # When go is the ONLY candidate, return go with explore=False.
        res_only = policy._select_shop_candidate([{"action": "go", "index": -1, "score": 0.1}])
        self.assertEqual(res_only["action"], "go")
        self.assertFalse(res_only["explore"])


class TestCollectorExploreWeapons(unittest.TestCase):
    def test_1_explore_weapons_samples_multiple_non_trap_weapons(self):
        catalog = _STATE["catalog"]
        options = [
            {"index": 0, "id": "weapon_torch_1", "advisor_score": 1.0},
            {"index": 1, "id": "weapon_smg_1", "advisor_score": 2.0},
            {"index": 2, "id": "weapon_fist_1", "advisor_score": 1.5},
            {"index": 3, "id": "weapon_taser_1", "advisor_score": 0.5},
            {"index": 4, "id": "weapon_wand_1", "advisor_score": 2.5},
            {"index": 5, "id": "weapon_trap_1", "advisor_score": -5.0},
        ]
        for char_id in ("character_mage", "character_well_rounded"):
            policy = CollectorPolicy(
                catalog,
                epsilon=0.0,
                temperature=0.0,
                target_chars=["character_mage", "character_well_rounded"],
                target_danger=6,
                rng=random.Random(20261215),
                explore_weapons=True,
            )
            picked = set()
            for _ in range(80):
                res = policy.decide_menu(
                    {
                        "type": "decide_menu",
                        "kind": "weapon",
                        "character_id": char_id,
                        "options": options,
                    }
                )
                self.assertEqual(res["action"], "pick")
                self.assertNotEqual(res["index"], 5)
                picked.add(res["index"])
            self.assertGreaterEqual(len(picked), 3, char_id)

        # Default explore_weapons=False keeps legacy behavior intact.
        default_policy = CollectorPolicy(
            catalog,
            epsilon=0.0,
            temperature=0.0,
            rng=random.Random(0),
        )
        self.assertFalse(default_policy.explore_weapons)
        res = default_policy.decide_menu(
            {
                "type": "decide_menu",
                "kind": "weapon",
                "character_id": "character_mage",
                "options": options,
            }
        )
        self.assertIn(res["index"], (2, 3, 4))


class TestTrainRLSmoke(unittest.TestCase):
    def test_1_checkpoint_summary_and_finite_metrics(self):
        best = _STATE["checkpoint_path"]
        latest = _STATE["latest_path"]
        summary_path = _STATE["summary_path"]
        self.assertTrue(best.exists())
        self.assertTrue(latest.exists())
        self.assertTrue(summary_path.exists())

        ckpt = _STATE["checkpoint"]
        for key in (
            "model_state_dict",
            "model_kwargs",
            "epoch",
            "val_loss",
            "val_metrics",
            "dataset_stats",
        ):
            self.assertIn(key, ckpt)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertIn(ckpt["epoch"], range(1, 4))
        self.assertEqual(ckpt["epoch"], summary["best_epoch"])
        self.assertEqual(summary["epochs"], 3)
        self.assertTrue(1 <= summary["best_epoch"] <= 3)
        self.assertEqual(ckpt["model_kwargs"]["d_model"], 64)
        self.assertEqual(ckpt["model_kwargs"]["n_layers"], 1)
        self.assertAlmostEqual(float(ckpt["model_kwargs"]["dropout"]), 0.20)
        self.assertTrue(math.isfinite(float(ckpt["val_loss"])))
        for value in ckpt["model_state_dict"].values():
            self.assertTrue(torch.all(torch.isfinite(value)))
        self.assertEqual(ckpt["dataset_stats"]["runs"], 4)

        self.assertEqual(len(summary["history"]), 3)
        self.assertTrue(math.isfinite(float(summary["best_val_loss"])))
        self.assertGreater(summary["num_train_samples"], 0)
        self.assertGreater(summary["num_val_samples"], 0)
        for entry in summary["history"]:
            self.assertTrue(math.isfinite(float(entry["train_loss"])))
            self.assertTrue(math.isfinite(float(entry["val_loss"])))
            for metric in entry["val_metrics"].values():
                self.assertTrue(math.isfinite(float(metric)))
        if torch.cuda.is_available():
            self.assertEqual(summary["device"], "cuda")


class TestDrainBestAndEarlyStop(unittest.TestCase):
    def test_1_server_drains_deep_active_run_before_stopping(self):
        async def _run():
            with tempfile.TemporaryDirectory() as tmp:
                srv = HakimiMLServer(
                    mode="collect",
                    target_danger=6,
                    max_runs=1,
                    drain_active=True,
                    drain_min_wave=3,
                    drain_timeout_sec=10.0,
                    data_dir=Path(tmp),
                    catalog=_STATE["catalog"],
                )
                srv._stop_event = asyncio.Event()
                try:
                    srv._dispatch({"type": "run_start", "run_id": "run-deep", "character_id": "character_mage", "danger": 6})
                    srv._dispatch({"type": "wave_end", "run_id": "run-deep", "wave": 3, "result": "ok"})
                    srv._dispatch({"type": "run_start", "run_id": "run-fast", "character_id": "character_brawler", "danger": 6})
                    srv._dispatch({"type": "wave_end", "run_id": "run-fast", "wave": 1, "result": "lost"})
                    srv._dispatch({"type": "run_end", "run_id": "run-fast", "final_wave": 1, "won": False})

                    await asyncio.sleep(0.08)
                    self.assertTrue(srv._draining)
                    self.assertEqual(srv._drain_run_ids, {"run-deep"})
                    self.assertFalse(srv._stop_event.is_set())

                    srv._dispatch({"type": "wave_end", "run_id": "run-deep", "wave": 5, "result": "lost"})
                    srv._dispatch({"type": "run_end", "run_id": "run-deep", "final_wave": 5, "won": False})
                    await asyncio.sleep(0.1)
                    self.assertTrue(srv._stop_event.is_set())
                    self.assertEqual(srv._runs_completed, 2)
                finally:
                    await srv.stop()

        asyncio.run(_run())

    def test_2_train_rl_patience_stops_early(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ckpt_early"
            args = train_rl.build_arg_parser().parse_args(
                [
                    "--episodes-dirs",
                    str(_STATE["episodes_dir"]),
                    "--out-dir",
                    str(out_dir),
                    "--target-danger",
                    "6",
                    "--epochs",
                    "10",
                    "--patience",
                    "2",
                    "--batch-size",
                    "16",
                    "--device",
                    "cpu",
                ]
            )
            losses = iter([1.0, 2.0, 2.5, 3.0])

            def fake_eval(*_a, **_kw):
                v = next(losses, 3.0)
                return {
                    "loss": v,
                    "v_loss": v * 0.2,
                    "q_loss": v * 0.3,
                    "meta_loss": v * 0.2,
                    "rank_loss": v * 0.2,
                    "aux_loss": v * 0.1,
                }

            with mock.patch.object(train_rl, "_evaluate", side_effect=fake_eval):
                summary = train_rl.run_training(args)
            self.assertEqual(summary["best_epoch"], 1)
            self.assertEqual(summary["epochs"], 3)

    def test_3_rl_loop_uses_best_checkpoint_instead_of_latest(self):
        with tempfile.TemporaryDirectory() as tmp:
            replay_dir = Path(tmp) / "replay"
            out_dir = Path(tmp) / "checkpoints_rl"
            replay_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            best_p = out_dir / "rl_agent_best.pt"
            latest_p = out_dir / "rl_agent_latest.pt"
            best_p.write_bytes(b"best")
            latest_p.write_bytes(b"latest")

            seen_collect = []
            seen_train_init = []

            def fake_collect(**kwargs):
                seen_collect.append(kwargs.get("checkpoint"))

            def fake_train(_args, _rdir, _odir, _epochs, init_ckpt):
                seen_train_init.append(init_ckpt)
                return {
                    "dataset_stats": {"runs": 2, "wins": 0, "avg_wave": 5.0, "median_wave": 5.0, "max_wave": 5, "avg_total_return": 8.0, "unique_starting_weapons": 2, "starting_weapons": [], "per_char": {}, "transitions": 10},
                    "best_val_loss": 1.0,
                    "best_val_v_loss": 0.1,
                    "best_val_q_loss": 0.2,
                    "best_epoch": 1,
                    "epochs": 1,
                }

            args = rl_loop.build_arg_parser().parse_args(
                [
                    "--replay-dir",
                    str(replay_dir),
                    "--out-dir",
                    str(out_dir),
                    "--warmstart-target",
                    "0",
                    "--rounds",
                    "1",
                    "--runs-per-round",
                    "2",
                ]
            )
            with mock.patch.object(rl_loop, "_run_collect", side_effect=fake_collect), mock.patch.object(
                rl_loop, "_train_once", side_effect=fake_train
            ):
                rl_loop.run_loop(args)

            self.assertEqual(seen_collect, [str(best_p)])
            self.assertEqual(seen_train_init, [None, str(best_p)])


class TestAsyncPipelineAndEnsemble(unittest.TestCase):
    def test_1_branchless_iql_loss_and_tensor_metrics(self):
        catalog = _STATE["catalog"]
        samples, _ = load_rl_transitions([_STATE["episodes_dir"]], catalog, target_danger=6)
        ds = RLTransitionDataset(samples)
        batch = collate_rl_batch([ds[i] for i in range(min(8, len(ds)))])
        model = BuildRLNet(catalog.num_augments, feat_dim=catalog.feat_dim, d_model=32, n_layers=1, dropout=0.0)
        target = BuildRLNet(catalog.num_augments, feat_dim=catalog.feat_dim, d_model=32, n_layers=1, dropout=0.0)
        target.load_state_dict(model.state_dict())
        model.eval()
        target.eval()

        loss_f, m_float = compute_iql_loss(model, target, batch, return_tensor_metrics=False)
        loss_t, m_tensor = compute_iql_loss(model, target, batch, return_tensor_metrics=True)
        self.assertAlmostEqual(float(loss_f.item()), float(loss_t.item()), places=5)
        for key in ("loss", "v_loss", "q_loss", "meta_loss", "rank_loss", "aux_loss"):
            self.assertIsInstance(m_tensor[key], torch.Tensor)
            self.assertAlmostEqual(float(m_float[key]), float(m_tensor[key].item()), places=5)

        # Edge batch where all action_type values are 0 (all meta/hex/lock masks empty).
        zero_meta = copy.deepcopy(batch)
        zero_meta["action_type"] = torch.zeros_like(batch["action_type"])
        zero_meta["cand_pos"] = torch.full_like(batch["cand_pos"], -1)
        z_loss, z_m = compute_iql_loss(model, target, zero_meta, return_tensor_metrics=True)
        self.assertTrue(torch.isfinite(z_loss))
        self.assertAlmostEqual(float(z_m["meta_loss"].item()), 0.0, places=6)
        self.assertAlmostEqual(float(z_m["rank_loss"].item()), 0.0, places=6)

    def test_2_ensemble_training_checkpoint_and_ucb_policy(self):
        catalog = _STATE["catalog"]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ens_ckpt"
            args = train_rl.build_arg_parser().parse_args(
                [
                    "--episodes-dirs",
                    str(_STATE["episodes_dir"]),
                    "--out-dir",
                    str(out_dir),
                    "--target-danger",
                    "6",
                    "--epochs",
                    "2",
                    "--d-model",
                    "64",
                    "--n-layers",
                    "2",
                    "--n-heads",
                    "4",
                    "--ensemble-size",
                    "3",
                    "--batch-size",
                    "16",
                    "--device",
                    "cpu",
                    "--no-gpu-resident",
                ]
            )
            summary = train_rl.run_training(args)
            self.assertEqual(summary["ensemble_size"], 3)
            self.assertEqual(summary["n_layers"], 2)
            self.assertEqual(len(summary["member_val_losses"]), 3)

            best_path = out_dir / "rl_agent_best.pt"
            ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt["checkpoint_version"], 2)
            self.assertEqual(ckpt["ensemble_size"], 3)
            self.assertEqual(len(ckpt["ensemble_state_dicts"]), 3)
            self.assertIn("model_state_dict", ckpt)

            policy_ucb = PureRLPolicy(catalog, best_path, device="cpu", ucb_beta=0.30, target_danger=6)
            policy_lcb = PureRLPolicy(catalog, best_path, device="cpu", ucb_beta=-0.30, target_danger=6)
            self.assertEqual(policy_ucb.ensemble_size, 3)

            state = make_state(catalog, "character_well_rounded", wave=4, gold=80)
            states = [
                state,
                apply_hypothetical_starting_weapon("character_well_rounded", {"id": "weapon_smg_1"}, 6),
            ]
            out_ucb = policy_ucb._forward_states(states)
            out_lcb = policy_lcb._forward_states(states)
            self.assertIn("q_std", out_ucb)
            self.assertGreater(float(out_ucb["q_std"].sum().item()), 0.0)
            self.assertTrue(
                torch.all(out_ucb["q_min"] >= out_lcb["q_min"] - 1e-6).item()
            )

            shop_res = policy_ucb.decide_shop(
                {
                    "type": "decide_shop",
                    "build_state": state,
                    "can_reroll": True,
                    "reroll_price": 6,
                    "offers": [
                        {
                            "index": 0,
                            "kind": "item",
                            "id": "item_coffee",
                            "price": 10,
                            "can_buy": True,
                            "locked": False,
                            "effects": [["stat_attack_speed", 5.0]],
                        },
                        {
                            "index": 1,
                            "kind": "weapon",
                            "id": "weapon_fist_2",
                            "weapon_id": "weapon_fist",
                            "price": 200,
                            "can_buy": False,
                            "locked": False,
                            "effects": [["stat_melee_damage", 1.0]],
                        },
                    ],
                }
            )
            self.assertIn(shop_res["action"], ("buy", "lock", "reroll", "go"))
            self.assertTrue(math.isfinite(float(shop_res["score"])))

            hex_res = policy_ucb.decide_hextech(
                {
                    "type": "decide_hextech",
                    "build_state": state,
                    "tier": "gold",
                    "rerolls_left": 2,
                    "offers": [
                        {"index": i, "id": str(catalog.augments[i]["id"]), "tier": "gold", "can_pick": True, "can_reroll": True}
                        for i in range(3)
                    ],
                }
            )
            self.assertIn(hex_res["action"], ("pick", "reroll"))

    def test_3_hot_reload_policy_and_arch_upgrade(self):
        from brotato_ml.models.rl_agent_net import META_FEAT_DIM
        catalog = _STATE["catalog"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            v1_path = tmp_p / "v1.pt"
            net1 = BuildRLNet(catalog.num_augments, feat_dim=catalog.feat_dim, d_model=32, n_layers=1)
            torch.save(
                {"model_state_dict": net1.state_dict(), "model_kwargs": {"num_augments": catalog.num_augments, "feat_dim": catalog.feat_dim, "d_model": 32, "n_layers": 1, "n_heads": 4}},
                v1_path,
            )
            v2_path = tmp_p / "v2.pt"
            nets = [BuildRLNet(catalog.num_augments, feat_dim=catalog.feat_dim, d_model=64, n_layers=2) for _ in range(3)]
            torch.save(
                {
                    "checkpoint_version": 2,
                    "ensemble_size": 3,
                    "model_state_dict": nets[0].state_dict(),
                    "ensemble_state_dicts": [n.state_dict() for n in nets],
                    "model_kwargs": {
                        "num_augments": catalog.num_augments,
                        "feat_dim": catalog.feat_dim,
                        "d_model": 64,
                        "n_layers": 2,
                        "n_heads": 4,
                        "meta_feat_dim": META_FEAT_DIM,
                    },
                    "val_loss": 1.11,
                },
                v2_path,
            )
            srv = HakimiMLServer(
                mode="rl_collect",
                target_danger=6,
                checkpoint=str(v1_path),
                policy_device="cpu",
                ucb_beta=0.0,
                data_dir=tmp_p / "ep",
                catalog=catalog,
            )
            self.assertEqual(srv.policy.ensemble_size, 1)
            info = srv.hot_reload_policy(v2_path, temperature=0.12, epsilon=0.03, ucb_beta=0.22)
            self.assertEqual(info["ensemble_size"], 3)
            self.assertEqual(srv.policy.ensemble_size, 3)
            self.assertAlmostEqual(srv.policy.ucb_beta, 0.22)
            resp = srv._dispatch(
                {
                    "type": "decide_shop",
                    "req_id": 9,
                    "run_id": "hot-reload-test",
                    "build_state": make_state(catalog, "character_mage", wave=2, gold=40),
                    "can_reroll": True,
                    "reroll_price": 6,
                    "offers": [
                        {"index": 0, "kind": "item", "id": "item_coffee", "price": 10, "can_buy": True, "locked": False, "effects": [["stat_attack_speed", 5.0]]}
                    ],
                }
            )
            self.assertEqual(resp["type"], "decision")
            self.assertIn(resp["action"], ("buy", "reroll", "go"))
            srv._close_episode_file("hot-reload-test")

    def test_4_async_loop_pipelining_and_hot_reload(self):
        catalog = _STATE["catalog"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            replay_dir = tmp_p / "replay"
            out_dir = tmp_p / "out"
            replay_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            # Seed initial v2 checkpoint so actors start immediately.
            from brotato_ml.models.rl_agent_net import META_FEAT_DIM
            init_ckpt = out_dir / "rl_agent_best.pt"
            nets = [BuildRLNet(catalog.num_augments, feat_dim=catalog.feat_dim, d_model=64, n_layers=2) for _ in range(2)]
            torch.save(
                {
                    "checkpoint_version": 2,
                    "upgrade_reroll_mode": "adv_paid",
                    "ensemble_size": 2,
                    "model_state_dict": nets[0].state_dict(),
                    "ensemble_state_dicts": [n.state_dict() for n in nets],
                    "model_kwargs": {
                        "num_augments": catalog.num_augments,
                        "feat_dim": catalog.feat_dim,
                        "d_model": 64,
                        "n_layers": 2,
                        "n_heads": 4,
                        "meta_feat_dim": META_FEAT_DIM,
                    },
                    "val_loss": 1.5,
                },
                init_ckpt,
            )

            train_calls = []

            async def fake_spawn(argv, label, proc_holder=None, **_kw):
                train_calls.append((label, list(argv)))
                await asyncio.sleep(0.05)
                summary = {
                    "dataset_stats": {"runs": 4 + len(train_calls), "wins": 0, "avg_wave": 6.0, "median_wave": 6.0, "max_wave": 10, "avg_total_return": 10.0, "unique_starting_weapons": 2, "starting_weapons": [], "per_char": {}, "transitions": 40},
                    "best_val_loss": 1.2 - 0.1 * len(train_calls),
                    "best_val_v_loss": 0.1,
                    "best_val_q_loss": 0.2,
                    "best_epoch": 2,
                    "epochs": 2,
                }
                (out_dir / "rl_train_summary.json").write_text(json.dumps(summary), encoding="utf-8")
                return 0, 0.05

            args = rl_loop.build_arg_parser().parse_args(
                [
                    "--async-pipeline",
                    "--replay-dir",
                    str(replay_dir),
                    "--out-dir",
                    str(out_dir),
                    "--warmstart-target",
                    "0",
                    "--rounds",
                    "2",
                    "--runs-per-round",
                    "2",
                    "--d-model",
                    "64",
                    "--n-layers",
                    "2",
                    "--ensemble-size",
                    "2",
                    "--ucb-beta",
                    "0.25",
                    "--policy-device",
                    "cpu",
                    "--port",
                    "0",
                ]
            )

            created_servers: list[HakimiMLServer] = []
            orig_cls = HakimiMLServer

            def capture_server(*a, **kw):
                srv = orig_cls(*a, **kw)
                created_servers.append(srv)
                return srv

            async def feed_runs_and_run():
                async def _feeder():
                    while not created_servers:
                        await asyncio.sleep(0.01)
                    srv = created_servers[0]
                    for idx in range(6):
                        await asyncio.sleep(0.03)
                        if srv._stop_event is not None and srv._stop_event.is_set():
                            break
                        rid = f"async-run-{idx}"
                        srv._dispatch({"type": "run_start", "run_id": rid, "character_id": "character_mage", "danger": 6})
                        srv._dispatch({"type": "run_end", "run_id": rid, "final_wave": 6, "won": False})

                with mock.patch("brotato_ml.server.HakimiMLServer", side_effect=capture_server), mock.patch.object(
                    rl_loop, "_spawn_train_subprocess", side_effect=fake_spawn
                ):
                    feeder_task = asyncio.create_task(_feeder())
                    hist = await rl_loop._run_async_pipeline(args)
                    feeder_task.cancel()
                    await asyncio.gather(feeder_task, return_exceptions=True)
                    return hist

            history = asyncio.run(feed_runs_and_run())
            self.assertEqual(len(train_calls), 2)
            self.assertEqual(len(history), 2)
            self.assertEqual([h["mode"] for h in history], ["pure_rl_async", "pure_rl_async"])
            hist_disk = json.loads((out_dir / "rl_history.json").read_text(encoding="utf-8"))
            self.assertEqual(len(hist_disk), 2)

    def test_5_spawn_train_subprocess_terminates_child_on_cancel(self):
        class FakeStdout:
            async def readline(self):
                await asyncio.sleep(10.0)
                return b""

        class FakeProc:
            def __init__(self):
                self.stdout = FakeStdout()
                self.returncode = None
                self.terminated = False
                self.killed = False

            def terminate(self):
                self.terminated = True
                self.returncode = -15

            def kill(self):
                self.killed = True
                self.returncode = -9

            async def wait(self):
                return self.returncode if self.returncode is not None else 0

        fake_proc = FakeProc()
        holder = []

        async def _run():
            async def _fake_exec(*_a, **_kw):
                return fake_proc

            with mock.patch("asyncio.create_subprocess_exec", side_effect=_fake_exec):
                task = asyncio.create_task(
                    rl_loop._spawn_train_subprocess(["--epochs", "1"], "gpu test", holder)
                )
                await asyncio.sleep(0.03)
                self.assertEqual(holder, [fake_proc])
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

        asyncio.run(_run())
        self.assertTrue(fake_proc.terminated)
        self.assertEqual(holder, [])

    def test_6_deterministic_kfold_no_leakage_and_warmstart_lr_scale(self):
        runs_20 = [{"run_id": f"run-{i}", "step": j} for i in range(20) for j in range(2)]
        fold_vals: list[set[str]] = []
        for m in range(5):
            tr, va = split_rl_transitions_by_run_kfold(runs_20, fold_idx=m, num_folds=5)
            tr_ids = {s["run_id"] for s in tr}
            va_ids = {s["run_id"] for s in va}
            self.assertEqual(tr_ids & va_ids, set())
            self.assertEqual(tr_ids | va_ids, {f"run-{i}" for i in range(20)})
            fold_vals.append(va_ids)

        # Each of the 20 runs sits in the validation fold of exactly 1 ensemble member.
        all_val = set().union(*fold_vals)
        self.assertEqual(all_val, {f"run-{i}" for i in range(20)})
        for i in range(20):
            rid = f"run-{i}"
            self.assertEqual(sum(1 for vs in fold_vals if rid in vs), 1)

        # Adding 5 new runs and shuffling input order never moves old runs across folds.
        runs_25 = list(runs_20) + [{"run_id": f"run-{i}", "step": 0} for i in range(20, 25)]
        random.Random(7).shuffle(runs_25)
        old_set = {f"run-{i}" for i in range(20)}
        for m in range(5):
            _, va2 = split_rl_transitions_by_run_kfold(runs_25, fold_idx=m, num_folds=5)
            va2_old = {s["run_id"] for s in va2} & old_set
            self.assertEqual(va2_old, fold_vals[m])

        # Fresh ensemble uses base lr; warm-started ensemble scales lr by warmstart_lr_scale.
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ckpt"
            base_args = [
                "--episodes-dirs",
                str(_STATE["episodes_dir"]),
                "--out-dir",
                str(out_dir),
                "--target-danger",
                "6",
                "--epochs",
                "1",
                "--d-model",
                "32",
                "--n-layers",
                "1",
                "--n-heads",
                "4",
                "--ensemble-size",
                "2",
                "--lr",
                "2e-4",
                "--warmstart-lr-scale",
                "0.35",
                "--batch-size",
                "16",
                "--device",
                "cpu",
                "--no-gpu-resident",
            ]
            s1 = train_rl.run_training(train_rl.build_arg_parser().parse_args(base_args))
            self.assertAlmostEqual(s1["effective_lr"], 2e-4, places=8)

            warm_args = base_args + ["--init-checkpoint", s1["checkpoint_path"]]
            s2 = train_rl.run_training(train_rl.build_arg_parser().parse_args(warm_args))
            self.assertAlmostEqual(s2["effective_lr"], 2e-4 * 0.35, places=8)
            self.assertTrue(math.isfinite(float(s2["best_val_loss"])))

    def test_7_upgrade_meta_9d_sticky_fingers_ban_and_snapshots(self):
        from brotato_ml.policies.collector_policy import (
            AVOID_HEXTECH_IDS,
            STICKY_FINGERS_ID,
            effective_avoid_hextech_ids,
        )
        from brotato_ml.rl_dataset import load_rl_transitions
        from scripts import rl_loop

        catalog = _STATE["catalog"]
        # 1) 9D meta_feats: upgrade offer tier summary + cost ratio + rerolls_used reconstruction.
        with tempfile.TemporaryDirectory() as tmp:
            ep = Path(tmp) / "up.jsonl"
            bs = make_state(catalog, "character_brawler", wave=2, gold=50)
            recs = [
                {"event": "run_start", "run_id": "up-1", "character_id": "character_brawler", "danger": 6},
                {"event": "decide_upgrade", "run_id": "up-1", "build_state": bs, "action": "reroll", "index": -1,
                 "request": {"type": "decide_upgrade", "reroll_price": 5, "can_reroll": True,
                             "offers": [{"index": 0, "tier": 0, "advisor_score": 1.0, "effects": [["stat_armor", 1]]},
                                        {"index": 1, "tier": 1, "advisor_score": 9.0, "effects": [["stat_max_hp", 3]]}]}},
                {"event": "decide_upgrade", "run_id": "up-1", "build_state": {**bs, "gold": 45}, "action": "reroll", "index": -1,
                 "request": {"type": "decide_upgrade", "reroll_price": 10, "can_reroll": True,
                             "offers": [{"index": 0, "tier": 0, "advisor_score": -9.0, "effects": [["stat_armor", 1]]},
                                        {"index": 1, "tier": 0, "advisor_score": 0.0, "effects": [["stat_speed", 3]]}]}},
                {"event": "decide_upgrade", "run_id": "up-1", "build_state": {**bs, "gold": 35}, "action": "pick", "index": 0,
                 "request": {"type": "decide_upgrade", "reroll_price": 15, "can_reroll": True,
                             "offers": [{"index": 0, "tier": 3, "advisor_score": 5.0, "effects": [["stat_melee_damage", 4]]},
                                        {"index": 1, "tier": 1, "advisor_score": 1.0, "effects": [["stat_armor", 1]]}]}},
                {"event": "wave_end", "run_id": "up-1", "wave": 2, "survived": True, "build_state": bs},
                {"event": "run_end", "run_id": "up-1", "wave": 2, "final_wave": 2, "won": False, "danger": 6},
            ]
            ep.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            samples, _stats = load_rl_transitions([tmp], catalog, target_danger=6)
            self.assertEqual(len(samples), 3)
            # Reconstructed rerolls_used: 0, 1, 2
            self.assertAlmostEqual(float(samples[0]["meta_feats"][2]), 0.0 / 15.0, places=5)
            self.assertAlmostEqual(float(samples[1]["meta_feats"][2]), 1.0 / 15.0, places=5)
            self.assertAlmostEqual(float(samples[2]["meta_feats"][2]), 2.0 / 15.0, places=5)
            # Cost ratio = price / gold
            self.assertAlmostEqual(float(samples[0]["meta_feats"][6]), 5.0 / 50.0, places=5)
            self.assertAlmostEqual(float(samples[1]["meta_feats"][6]), 10.0 / 45.0, places=5)
            # Upgrade tier summaries (max/3, mean/3)
            self.assertAlmostEqual(float(samples[0]["meta_feats"][7]), 1.0 / 3.0, places=5)
            self.assertAlmostEqual(float(samples[0]["meta_feats"][8]), 0.5 / 3.0, places=5)
            self.assertAlmostEqual(float(samples[2]["meta_feats"][7]), 3.0 / 3.0, places=5)
            self.assertAlmostEqual(float(samples[2]["meta_feats"][8]), 2.0 / 3.0, places=5)

        # 2) Lossless 6D -> 9D warm-start zero-padding in train_rl.
        old_model = BuildRLNet(catalog.num_augments, feat_dim=catalog.feat_dim, d_model=32, n_layers=1, n_heads=4, meta_feat_dim=6)
        new_model = BuildRLNet(catalog.num_augments, feat_dim=catalog.feat_dim, d_model=32, n_layers=1, n_heads=4, meta_feat_dim=9)
        old_kwargs = {"num_augments": catalog.num_augments, "feat_dim": catalog.feat_dim, "d_model": 32, "n_layers": 1, "n_heads": 4, "meta_feat_dim": 6}
        new_kwargs = {**old_kwargs, "meta_feat_dim": 9}
        self.assertFalse(train_rl._arch_matches(old_kwargs, new_kwargs))
        self.assertTrue(train_rl._arch_matches(old_kwargs, new_kwargs, allow_meta_expand=True))
        ok = train_rl._load_init_state({"model_kwargs": old_kwargs, "model_state_dict": old_model.state_dict()}, new_model, new_kwargs, 0)
        self.assertTrue(ok)
        torch.testing.assert_close(new_model.meta_mlp[0].weight[:, :38], old_model.meta_mlp[0].weight)
        torch.testing.assert_close(new_model.meta_mlp[0].weight[:, 38:], torch.zeros(32, 3))

        # 3) Sticky Fingers linked ban when paired with a hard-banned augment.
        safe_table = [{"id": STICKY_FINGERS_ID}, {"id": "gold_cut_down"}, {"id": "gold_omnistone"}]
        banned_table = [{"id": STICKY_FINGERS_ID}, {"id": "gold_quick_thinking"}, {"id": "gold_five_bone_harvest"}]
        self.assertNotIn(STICKY_FINGERS_ID, effective_avoid_hextech_ids(safe_table))
        eff = effective_avoid_hextech_ids(banned_table)
        self.assertIn(STICKY_FINGERS_ID, eff)
        self.assertTrue(AVOID_HEXTECH_IDS.issubset(eff))

        # rl_policy must reroll a direct banned card instead of picking Sticky Fingers.
        import threading
        bs_hex = make_state(catalog, "character_mage", wave=1, gold=30)
        policy = PureRLPolicy.__new__(PureRLPolicy)
        policy.catalog = catalog
        policy.device = torch.device("cpu")
        policy.temperature = 0.0
        policy.epsilon = 0.0
        policy.wean_alpha = 0.0
        policy.ucb_beta = 0.0
        policy.target_chars = ["character_mage"]
        policy.target_danger = 6
        policy.rng = random.Random(0)
        policy._model_lock = threading.RLock()
        policy.models = [new_model]
        policy.model = new_model
        policy.ensemble_size = 1
        fake_outs = {
            "state_h": torch.zeros(20, 32),
            "q_min": torch.tensor([0.0, 5.0, 0.1, 0.2] + [0.0] * 16),
        }
        hex_req = {
            "type": "decide_hextech",
            "build_state": bs_hex,
            "tier": "gold",
            "rerolls_left": 2,
            "offers": [
                {"index": 0, "id": STICKY_FINGERS_ID, "tier": "gold", "can_pick": True, "can_reroll": True},
                {"index": 1, "id": "gold_quick_thinking", "tier": "gold", "can_pick": True, "can_reroll": True},
                {"index": 2, "id": "gold_five_bone_harvest", "tier": "gold", "can_pick": True, "can_reroll": True},
            ],
        }
        with mock.patch.object(policy, "_forward_states", return_value=fake_outs):
            r_single = policy.decide_hextech(hex_req)
        fake_batch_outs = {
            "state_h": torch.zeros(40, 32),
            "q_min": torch.tensor(([0.0, 5.0, 0.1, 0.2] + [0.0] * 16) * 2),
        }
        with mock.patch.object(policy, "_forward_states", return_value=fake_batch_outs):
            r_batch = policy.decide_hextech_batch([hex_req, hex_req])[0]
        self.assertEqual(r_single["action"], "reroll")
        self.assertIn(r_single["index"], (1, 2))
        self.assertEqual(r_batch["action"], "reroll")
        self.assertIn(r_batch["index"], (1, 2))

        # 4) Snapshot retention & pruning.
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            src = out_dir / "rl_agent_best.pt"
            src.write_bytes(b"ckpt")
            for r in range(5):
                rl_loop._save_round_snapshot(src, out_dir, "20261227_test", r, keep_snapshots=3)
            snaps = sorted((out_dir / "snapshots").glob("rl_agent_*.pt"))
            self.assertEqual(len(snaps), 3)
            self.assertEqual([p.name for p in snaps], [
                "rl_agent_20261227_test_r002.pt",
                "rl_agent_20261227_test_r003.pt",
                "rl_agent_20261227_test_r004.pt",
            ])

    def test_8_symmetric_upgrade_scoring_and_v_loss_excludes_up_rr(self):
        import threading
        catalog = _STATE["catalog"]
        m1 = BuildRLNet(catalog.num_augments, feat_dim=catalog.feat_dim, d_model=32, n_layers=1, n_heads=4, meta_feat_dim=9)
        m2 = BuildRLNet(catalog.num_augments, feat_dim=catalog.feat_dim, d_model=32, n_layers=1, n_heads=4, meta_feat_dim=9)
        policy = PureRLPolicy.__new__(PureRLPolicy)
        policy.catalog = catalog
        policy.device = torch.device("cpu")
        policy.temperature = 0.0
        policy.epsilon = 0.0
        policy.wean_alpha = 0.0
        policy.ucb_beta = 0.50
        policy.target_chars = ["character_brawler"]
        policy.target_danger = 6
        policy.rng = random.Random(0)
        policy._model_lock = threading.RLock()
        policy.models = [m1, m2]
        policy.model = m1
        policy.ensemble_size = 2

        bs = make_state(catalog, "character_brawler", wave=3, gold=80)
        req = {
            "type": "decide_upgrade",
            "build_state": bs,
            "can_reroll": True,
            "reroll_price": 5,
            "rerolls_used": 0,
            "offers": [{"index": 0, "id": "upgrade_armor_1", "tier": 0, "can_pick": True, "effects": [["stat_armor", 1]]}],
        }
        # Member meta_q values diverge widely (0.0 vs 2.0 -> mean=1.0, std=1.0, mean+ucb=1.5).
        # q_min is depressed to 0.9, while symmetric q_twin_mean is 1.1.
        # Symmetric scoring must compare meta_mean(1.0) vs q_twin_mean(1.1) -> PICK (not reroll!).
        fake_outs = {
            "state_h": torch.zeros(3, 32),
            "q_min": torch.tensor([0.9, 0.85, 0.9]),
            "q_twin_mean": torch.tensor([1.0, 0.95, 1.1]),
            "member_state_h": [torch.zeros(3, 32), torch.zeros(3, 32)],
            "_models": [m1, m2],
            "_ucb_beta": 0.50,
        }
        meta_calls = [
            torch.tensor([[0.0, 0.0, 0.0, 0.0]]),
            torch.tensor([[0.0, 0.0, 2.0, 0.0]]),
        ]
        with mock.patch.object(policy, "_forward_states", return_value=fake_outs), \
             mock.patch.object(m1, "score_meta_action", return_value=meta_calls[0]), \
             mock.patch.object(m2, "score_meta_action", return_value=meta_calls[1]):
            r_single = policy.decide_upgrade(req)
        fake_batch_outs = {
            "state_h": torch.zeros(6, 32),
            "q_min": torch.tensor([0.9, 0.85, 0.9, 0.9, 0.85, 0.9]),
            "q_twin_mean": torch.tensor([1.0, 0.95, 1.1, 1.0, 0.95, 1.1]),
            "member_state_h": [torch.zeros(6, 32), torch.zeros(6, 32)],
            "_models": [m1, m2],
            "_ucb_beta": 0.50,
        }
        with mock.patch.object(policy, "_forward_states", return_value=fake_batch_outs), \
             mock.patch.object(m1, "score_meta_action", return_value=torch.cat([meta_calls[0], meta_calls[0]], dim=0)), \
             mock.patch.object(m2, "score_meta_action", return_value=torch.cat([meta_calls[1], meta_calls[1]], dim=0)):
            r_batch = policy.decide_upgrade_batch([req, req])[0]
        self.assertEqual(r_single["action"], "pick")
        self.assertAlmostEqual(r_single["score"], 1.1, places=5)
        self.assertEqual(r_batch["action"], "pick")
        self.assertAlmostEqual(r_batch["score"], 1.1, places=5)

        # Verify v_loss ignores action_type == 3 (upgrade_reroll) rows completely.
        raw_samples = load_rl_transitions([str(_STATE["episodes_dir"])], catalog, target_danger=6)[0][:8]
        ds = RLTransitionDataset(raw_samples)
        batch = collate_rl_batch([ds[i] for i in range(len(ds))])
        batch["action_type"] = torch.tensor([0, 0, 1, 2, 3, 3, 0, 1], dtype=torch.long)
        target_net = BuildRLNet(catalog.num_augments, feat_dim=catalog.feat_dim, d_model=32, n_layers=1, n_heads=4, meta_feat_dim=9)
        m1.eval()
        target_net.eval()
        with torch.no_grad():
            _, metrics_a = compute_iql_loss(m1, target_net, batch, tau=0.70)
            target_net.meta_mlp[-1].bias.data[2] += 10.0  # explode upgrade_reroll head only
            _, metrics_b = compute_iql_loss(m1, target_net, batch, tau=0.70)
        self.assertAlmostEqual(metrics_a["v_loss"], metrics_b["v_loss"], places=6)

    def test_9_rl_cache_incremental_and_allow_upgrade_reroll_flag(self):
        import threading
        from brotato_ml.rl_cache import concat_store_dicts, load_or_update_cached_store

        catalog = _STATE["catalog"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ep_dir = tmp_p / "eps"
            cache_dir = tmp_p / "cache"
            ep_dir.mkdir(parents=True, exist_ok=True)
            bs = make_state(catalog, "character_brawler", wave=2, gold=50)

            def _write_ep(name: str, rid: str) -> Path:
                fp = ep_dir / name
                recs = [
                    {"event": "run_start", "run_id": rid, "character_id": "character_brawler", "danger": 6},
                    {"event": "decide_upgrade", "run_id": rid, "build_state": bs, "action": "pick", "index": 0,
                     "request": {"type": "decide_upgrade", "reroll_price": 5, "can_reroll": True,
                                 "offers": [{"index": 0, "tier": 1, "effects": [["stat_armor", 1]]},
                                            {"index": 1, "tier": 0, "effects": [["stat_max_hp", 3]]}]}},
                    {"event": "wave_end", "run_id": rid, "wave": 2, "survived": True, "build_state": bs},
                    {"event": "run_end", "run_id": rid, "wave": 2, "final_wave": 2, "won": False, "danger": 6},
                ]
                fp.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
                return fp

            _write_ep("ep1.jsonl", "c-1")
            _d1, n1, rids1, st1, _dev1, _fb1 = load_or_update_cached_store(
                episodes_dirs=[ep_dir], cache_dir=cache_dir, catalog=catalog,
                target_danger=6, gamma=0.96, pack_fn=train_rl.CompactRLTensorStore.from_samples,
                prefer_gpu_store=False,
            )
            self.assertEqual(n1, 1)
            self.assertEqual(st1["runs"], 1)

            # Second call with no new files must reuse cached chunk without re-parsing.
            with mock.patch("brotato_ml.rl_cache.load_rl_transitions", side_effect=AssertionError("should not re-parse")):
                _d2, n2, rids2, st2, _dev2, _fb2 = load_or_update_cached_store(
                    episodes_dirs=[ep_dir], cache_dir=cache_dir, catalog=catalog,
                    target_danger=6, gamma=0.96, pack_fn=train_rl.CompactRLTensorStore.from_samples,
                    prefer_gpu_store=False,
                )
            self.assertEqual(n2, n1)
            self.assertEqual(rids2, rids1)

            # Adding one new episode parses ONLY the new file and merges cleanly.
            _write_ep("ep2.jsonl", "c-2")
            _d3, n3, rids3, st3, _dev3, _fb3 = load_or_update_cached_store(
                episodes_dirs=[ep_dir], cache_dir=cache_dir, catalog=catalog,
                target_danger=6, gamma=0.96, pack_fn=train_rl.CompactRLTensorStore.from_samples,
                prefer_gpu_store=False,
            )
            self.assertEqual(n3, 2)
            self.assertEqual(st3["runs"], 2)
            self.assertEqual(set(rids3), {"c-1", "c-2"})

            # concat_store_dicts unifies different cand_mask widths.
            a = {"cand_mask": torch.ones((2, 3), dtype=torch.uint8), "cand_states": {"x": torch.ones((2, 3, 4))}}
            b = {"cand_mask": torch.ones((1, 5), dtype=torch.uint8), "cand_states": {"x": torch.ones((1, 5, 4))}}
            merged, tot = concat_store_dicts([(a, 2), (b, 1)], torch.device("cpu"))
            self.assertEqual(tot, 3)
            self.assertEqual(tuple(merged["cand_mask"].shape), (3, 5))
            self.assertEqual(tuple(merged["cand_states"]["x"].shape), (3, 5, 4))

        # allow_upgrade_reroll=False must suppress reroll even when meta_q >> pick_q.
        net = BuildRLNet(catalog.num_augments, feat_dim=catalog.feat_dim, d_model=32, n_layers=1, n_heads=4, meta_feat_dim=9)
        policy = PureRLPolicy.__new__(PureRLPolicy)
        policy.catalog = catalog
        policy.device = torch.device("cpu")
        policy.temperature = 0.0
        policy.epsilon = 0.0
        policy.wean_alpha = 0.0
        policy.ucb_beta = 0.0
        policy.target_chars = ["character_brawler"]
        policy.target_danger = 6
        policy.allow_upgrade_reroll = False
        policy.rng = random.Random(0)
        policy._model_lock = threading.RLock()
        policy.models = [net]
        policy.model = net
        policy.ensemble_size = 1
        req = {
            "type": "decide_upgrade", "build_state": bs, "can_reroll": True,
            "reroll_price": 1, "rerolls_used": 0,
            "offers": [{"index": 0, "id": "upgrade_armor_1", "tier": 0, "can_pick": True, "effects": [["stat_armor", 1]]}],
        }
        fake_outs = {"state_h": torch.zeros(3, 32), "q_min": torch.tensor([0.0, 0.0, 0.1])}
        with mock.patch.object(policy, "_forward_states", return_value=fake_outs), \
             mock.patch.object(net, "score_meta_action", return_value=torch.tensor([[0.0, 0.0, 99.0, 0.0]])):
            r_no_rr = policy.decide_upgrade(req)
        self.assertEqual(r_no_rr["action"], "pick")

        # Verify adv_paid upgrade_reroll scoring (Q_sym(paid) + A_up_rr) and row-2 migration reset.
        policy.allow_upgrade_reroll = True
        policy.checkpoint_info = {"upgrade_reroll_mode": "adv_paid"}
        fake_adv_outs = {
            "state_h": torch.zeros(3, 32),
            "q_min": torch.tensor([1.0, 0.80, 0.90]),
            "q_twin_mean": torch.tensor([1.0, 0.80, 0.90]),
        }
        # paid_q=0.80, adv=+0.05 -> reroll=0.85 < pick=0.90 -> MUST pick
        with mock.patch.object(policy, "_forward_states", return_value=fake_adv_outs), \
             mock.patch.object(net, "score_meta_action", return_value=torch.tensor([[0.0, 0.0, 0.05, 0.0]])):
            self.assertEqual(policy.decide_upgrade(req)["action"], "pick")
        # paid_q=0.80, adv=+0.15 -> reroll=0.95 > pick=0.90 -> MUST reroll
        with mock.patch.object(policy, "_forward_states", return_value=fake_adv_outs), \
             mock.patch.object(net, "score_meta_action", return_value=torch.tensor([[0.0, 0.0, 0.15, 0.0]])):
            r_adv = policy.decide_upgrade(req)
            self.assertEqual(r_adv["action"], "reroll")
            self.assertAlmostEqual(r_adv["score"], 0.95, places=5)

        # Verify row-2 zero reset preserves rows 0, 1, 3 identically.
        old_net = BuildRLNet(catalog.num_augments, feat_dim=catalog.feat_dim, d_model=32, n_layers=1, n_heads=4, meta_feat_dim=9)
        with torch.no_grad():
            old_net.meta_mlp[-1].weight.fill_(0.5)
            old_net.meta_mlp[-1].bias.fill_(0.25)
        new_net = BuildRLNet(catalog.num_augments, feat_dim=catalog.feat_dim, d_model=32, n_layers=1, n_heads=4, meta_feat_dim=9)
        kw = {"num_augments": catalog.num_augments, "feat_dim": catalog.feat_dim, "d_model": 32, "n_layers": 1, "n_heads": 4, "meta_feat_dim": 9}
        ok = train_rl._load_init_state({"model_kwargs": kw, "model_state_dict": old_net.state_dict(), "upgrade_reroll_mode": "abs_q"}, new_net, kw, 0)
        self.assertTrue(ok)
        self.assertAlmostEqual(float(new_net.meta_mlp[-1].bias[2].item()), 0.0, places=6)
        self.assertAlmostEqual(float(new_net.meta_mlp[-1].weight[2].abs().sum().item()), 0.0, places=6)
        for keep_row in (0, 1, 3):
            self.assertAlmostEqual(float(new_net.meta_mlp[-1].bias[keep_row].item()), 0.25, places=6)


if __name__ == "__main__":
    unittest.main()
