"""Phase 1 tests: dataset alignment, training loop, and neural afterstate policy."""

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

from brotato_ml.catalog import load_catalog
from brotato_ml.dataset import (
    EpisodeDataset,
    collate_episode_batch,
    extract_run_samples,
    load_episodes_by_run,
    load_samples_from_dir,
    split_runs,
    summarize_episodes,
)
from brotato_ml.features import apply_hypothetical_hextech, encode_build_state
from brotato_ml.policies.collector_policy import AVOID_HEXTECH_IDS, CollectorPolicy
from brotato_ml.policies.neural_policy import NeuralAfterstatePolicy
from brotato_ml.server import HakimiMLServer
from scripts import train_joint_value

_STATE: dict = {
    "tmpdir": None,
    "episodes_dir": None,
    "checkpoint_dir": None,
    "checkpoint_path": None,
    "catalog": None,
}


def make_build_state(
    catalog,
    character_id: str,
    wave: int,
    gold: int = 120,
    aug_id: str | None = None,
    armor: float = 3.0,
    max_hp_bonus: int = 0,
) -> dict:
    if aug_id is None:
        aug_id = str(catalog.augments[0]["id"])
    state = {
        "character_id": character_id,
        "wave": wave,
        "danger": 5,
        "gold": gold,
        "hp_cur": 34 + max_hp_bonus,
        "hp_max": 34 + max_hp_bonus,
        "stats": {
            "stat_max_hp": 14 + max_hp_bonus,
            "stat_hp_regen": 2,
            "stat_lifesteal": 3,
            "stat_damage": 5,
            "stat_melee_damage": 6,
            "stat_ranged_damage": 0,
            "stat_elemental_damage": 0,
            "stat_attack_speed": 25,
            "stat_crit_chance": 8,
            "stat_engineering": 0,
            "stat_range": -20,
            "stat_armor": armor,
            "stat_dodge": 20,
            "stat_speed": 10,
            "stat_luck": 5,
            "stat_harvesting": 12,
            "stat_xp_gain": 0,
            "stat_pickup_range": 0,
            "stat_items_price": 0,
            "stat_curse": 0,
        },
        "weapons": [
            {
                "my_id": "weapon_fist_1",
                "weapon_id": "weapon_fist",
                "tier": 0,
                "type": "melee",
                "sets": ["set_unarmed"],
                "base_damage": 8.0,
                "cooldown": 0.65,
                "range": 125.0,
                "scaling": [["stat_melee_damage", 1.0]],
            }
        ],
        "weapon_slots": 6,
        "items": {"item_fertilizer": 1, "item_coffee": 2},
        "hextech": [{"id": aug_id, "tier": "gold", "stacks": 1}],
        "next_wave": {
            "wave": wave + 1,
            "is_elite": wave in (5, 10, 15),
            "is_boss": wave == 20,
            "is_horde": wave == 7,
        },
        "last_wave": {"damage_taken": 4.0, "hits_taken": 1, "gold_earned": 50.0},
    }
    return state


def write_synthetic_episodes(episodes_dir: Path, catalog) -> dict[str, dict]:
    episodes_dir.mkdir(parents=True, exist_ok=True)
    aug_ids = [str(aug["id"]) for aug in catalog.augments[:8]]
    configs = [
        ("run-well-1", "character_well_rounded", 4, True),
        ("run-brawl-1", "character_brawler", 3, False),
        ("run-mage-1", "character_mage", 2, False),
        ("run-well-2", "character_well_rounded", 3, False),
    ]
    metadata: dict[str, dict] = {}
    for run_idx, (run_id, character_id, n_waves, won) in enumerate(configs):
        aug_id = aug_ids[run_idx % len(aug_ids)]
        state = make_build_state(catalog, character_id, wave=1, gold=120, aug_id=aug_id)
        records: list[dict] = [
            {
                "type": "run_start",
                "event": "run_start",
                "run_id": run_id,
                "character_id": character_id,
                "danger": 5,
                "starting_weapon": "weapon_fist_1",
                "hextech_installed": True,
                "time_scale": 4.0,
            }
        ]
        wave_outcomes: dict[int, dict] = {}
        for wave in range(1, n_waves + 1):
            state = copy.deepcopy(state)
            state["wave"] = wave
            state["gold"] = 60 + 10 * wave
            state["next_wave"] = {
                "wave": wave + 1,
                "is_elite": wave in (5, 10),
                "is_boss": False,
                "is_horde": False,
            }
            state["last_wave"] = {
                "damage_taken": max(0.0, 9.0 - wave),
                "hits_taken": 1,
                "gold_earned": 40.0 + wave,
            }

            # ---- decision events (all before this wave's wave_end) ----
            hex_offer_id = aug_ids[(run_idx + wave) % len(aug_ids)]
            hex_req = {
                "type": "decide_hextech",
                "req_id": 100 + wave * 10 + 1,
                "run_id": run_id,
                "player_index": 0,
                "build_state": copy.deepcopy(state),
                "tier": "gold",
                "rerolls_left": 1,
                "rebuild_pick": False,
                "offers": [
                    {
                        "index": i,
                        "id": aug_ids[(run_idx + wave + i) % len(aug_ids)],
                        "tier": "gold",
                        "can_reroll": True,
                        "can_pick": True,
                    }
                    for i in range(3)
                ],
            }
            records.append(
                {
                    "type": "decide_hextech",
                    "event": "decide_hextech",
                    "req_id": hex_req["req_id"],
                    "run_id": run_id,
                    "build_state": copy.deepcopy(state),
                    "request": hex_req,
                    "response": {"action": "pick", "index": 0, "explore": False, "score": 1.0},
                    "action": "pick",
                    "index": 0,
                }
            )
            state_after_hex = apply_hypothetical_hextech(state, hex_req["offers"][0]["id"])

            shop_req = {
                "type": "decide_shop",
                "req_id": 100 + wave * 10 + 2,
                "run_id": run_id,
                "player_index": 0,
                "build_state": copy.deepcopy(state_after_hex),
                "reroll_price": 6,
                "rerolls_used": 0,
                "can_reroll": True,
                "offers": [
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
                        "kind": "item",
                        "id": "item_armor",
                        "tier": 1,
                        "price": 999,
                        "locked": False,
                        "can_buy": False,
                        "would_combine": False,
                        "advisor_score": 30.0,
                        "effects": [["stat_armor", 2.0]],
                    },
                ],
            }
            records.append(
                {
                    "type": "decide_shop",
                    "event": "decide_shop",
                    "req_id": shop_req["req_id"],
                    "run_id": run_id,
                    "build_state": copy.deepcopy(state_after_hex),
                    "request": shop_req,
                    "response": {"action": "buy", "index": 0, "explore": False, "score": 12.0},
                    "action": "buy",
                    "index": 0,
                }
            )

            upgrade_req = {
                "type": "decide_upgrade",
                "req_id": 100 + wave * 10 + 3,
                "run_id": run_id,
                "player_index": 0,
                "build_state": copy.deepcopy(state_after_hex),
                "reroll_price": 3,
                "can_reroll": True,
                "offers": [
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
                ],
            }
            records.append(
                {
                    "type": "decide_upgrade",
                    "event": "decide_upgrade",
                    "req_id": upgrade_req["req_id"],
                    "run_id": run_id,
                    "build_state": copy.deepcopy(state_after_hex),
                    "request": upgrade_req,
                    "response": {"action": "pick", "index": 0, "explore": False, "score": 6.0},
                    "action": "pick",
                    "index": 0,
                }
            )

            crate_req = {
                "type": "decide_crate",
                "req_id": 100 + wave * 10 + 4,
                "run_id": run_id,
                "player_index": 0,
                "build_state": copy.deepcopy(state_after_hex),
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
                    "build_state": copy.deepcopy(state_after_hex),
                    "request": crate_req,
                    "response": {"action": "take", "explore": False, "score": 4.0},
                    "action": "take",
                }
            )

            # ---- wave outcome ----
            if wave == n_waves:
                result = "won" if won else "lost"
            else:
                result = "ok"
            damage_taken = float(wave * 3 + run_idx)
            gold_earned = float(wave * 10 + 5)
            wave_outcomes[wave] = {
                "result": result,
                "damage_taken": damage_taken,
                "gold_earned": gold_earned,
            }
            records.append(
                {
                    "type": "wave_end",
                    "event": "wave_end",
                    "req_id": 100 + wave * 10 + 5,
                    "run_id": run_id,
                    "wave": wave,
                    "result": result,
                    "damage_taken": damage_taken,
                    "hits_taken": 2,
                    "death_time": -1.0 if result != "lost" else 12.0,
                    "gold_before": 10,
                    "gold_after": 10 + gold_earned,
                    "gold_earned": gold_earned,
                    "wall_sec": 6.0,
                    "sim_sec": 24.0,
                    "phys_ticks": 1440,
                    "effective_speedup": 4.0,
                    "phys_fps": 60.0,
                    "build_state": copy.deepcopy(state),
                }
            )
            # Advance state for next wave.
            state = state_after_hex
            state["gold"] = max(0, state["gold"] - 10) + int(gold_earned)
            state["stats"]["stat_armor"] = state["stats"].get("stat_armor", 0.0) + 2.0

        final_state = copy.deepcopy(state)
        final_state["wave"] = n_waves
        records.append(
            {
                "type": "run_end",
                "event": "run_end",
                "req_id": 9000 + run_idx,
                "run_id": run_id,
                "won": bool(won),
                "final_wave": n_waves,
                "character_id": character_id,
                "danger": 5,
                "total_wall_sec": 24.0,
                "total_sim_sec": 96.0,
                "avg_speedup": 4.0,
                "final_build_state": final_state,
            }
        )
        path = episodes_dir / f"{run_id}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
        metadata[run_id] = {
            "character_id": character_id,
            "n_waves": n_waves,
            "won": won,
            "wave_outcomes": wave_outcomes,
        }
    return metadata


def setUpModule() -> None:
    tmpdir = tempfile.TemporaryDirectory()
    episodes_dir = Path(tmpdir.name) / "episodes"
    checkpoint_dir = Path(tmpdir.name) / "checkpoints"
    catalog = load_catalog()
    _STATE["tmpdir"] = tmpdir
    _STATE["episodes_dir"] = episodes_dir
    _STATE["checkpoint_dir"] = checkpoint_dir
    _STATE["catalog"] = catalog
    _STATE["metadata"] = write_synthetic_episodes(episodes_dir, catalog)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_joint_value.main(
        [
            "--episodes-dir",
            str(episodes_dir),
            "--out-dir",
            str(checkpoint_dir),
            "--epochs",
            "3",
            "--batch-size",
            "8",
            "--d-model",
            "64",
            "--seed",
            "42",
            "--device",
            device,
        ]
    )
    _STATE["device"] = device
    _STATE["checkpoint_path"] = checkpoint_dir / "joint_value_best.pt"


def tearDownModule() -> None:
    tmpdir = _STATE.get("tmpdir")
    if tmpdir is not None:
        tmpdir.cleanup()


class TestPhase1Dataset(unittest.TestCase):
    def test_1_summarize_episodes_per_character(self):
        summary = summarize_episodes(_STATE["episodes_dir"])
        self.assertEqual(set(summary.keys()), {
            "character_well_rounded",
            "character_brawler",
            "character_mage",
        })
        well = summary["character_well_rounded"]
        self.assertEqual(well["runs"], 2)
        self.assertEqual(well["wins"], 1)
        self.assertAlmostEqual(well["avg_final_wave"], 3.5)
        self.assertEqual(well["max_final_wave"], 4)
        self.assertEqual(well["total_waves"], 7)
        self.assertGreaterEqual(well["unique_hextech_seen"], 1)
        brawler = summary["character_brawler"]
        self.assertEqual(brawler["runs"], 1)
        self.assertEqual(brawler["wins"], 0)
        self.assertAlmostEqual(brawler["avg_final_wave"], 3.0)
        self.assertEqual(brawler["total_waves"], 3)
        mage = summary["character_mage"]
        self.assertEqual(mage["runs"], 1)
        self.assertEqual(mage["total_waves"], 2)

    def test_2_sample_alignment_targets_and_masks(self):
        catalog = _STATE["catalog"]
        grouped = load_episodes_by_run(_STATE["episodes_dir"], catalog=catalog)
        self.assertEqual(set(grouped.keys()), set(_STATE["metadata"].keys()))
        samples = load_samples_from_dir(_STATE["episodes_dir"], catalog=catalog)
        total_waves = sum(m["n_waves"] for m in _STATE["metadata"].values())
        self.assertEqual(len(samples), total_waves * 5)

        meta = _STATE["metadata"]["run-well-1"]
        run_samples = grouped["run-well-1"]
        self.assertEqual(len(run_samples), meta["n_waves"] * 5)

        # Post-wave wave=1 sample: targets must come from wave 2 + full-run outcome.
        wave1_post = [
            s for s in run_samples
            if s["meta"]["source"] == "wave_end" and s["meta"]["wave"] == 1
        ]
        self.assertEqual(len(wave1_post), 1)
        sample = wave1_post[0]
        self.assertEqual(sample["masks"]["win"], 1.0)
        self.assertEqual(sample["targets"]["win"], 1.0)
        self.assertEqual(sample["targets"]["rem_waves"], 3.0)
        self.assertEqual(sample["targets"]["next_survive"], 1.0)
        self.assertEqual(sample["targets"]["next_dmg"], meta["wave_outcomes"][2]["damage_taken"])
        self.assertEqual(sample["targets"]["next_gold"], meta["wave_outcomes"][2]["gold_earned"])
        self.assertEqual(sample["masks"]["next_dmg"], 1.0)
        self.assertGreater(float(sample["ehp"]), 1.0)
        for key in sample["features"]:
            self.assertTrue(np.all(np.isfinite(sample["features"][key])), key)

        # Final wave_end has no next wave: next_* masks zero, win/rem valid.
        final_post = [
            s for s in run_samples
            if s["meta"]["source"] == "wave_end" and s["meta"]["wave"] == 4
        ]
        self.assertEqual(len(final_post), 1)
        self.assertEqual(final_post[0]["masks"]["next_survive"], 0.0)
        self.assertEqual(final_post[0]["masks"]["next_dmg"], 0.0)
        self.assertEqual(final_post[0]["targets"]["rem_waves"], 0.0)
        self.assertEqual(final_post[0]["targets"]["win"], 1.0)

        # Decision samples before wave 1 align to wave_end wave 1 chronologically.
        run_b = grouped["run-brawl-1"]
        meta_b = _STATE["metadata"]["run-brawl-1"]
        decision_wave1 = [
            s for s in run_b
            if s["meta"]["source"].startswith("decide_") and s["meta"]["wave"] == 1
        ]
        self.assertEqual(len(decision_wave1), 4)
        for s in decision_wave1:
            self.assertEqual(s["masks"]["win"], 1.0)
            self.assertEqual(s["targets"]["win"], 0.0)
            self.assertEqual(s["targets"]["rem_waves"], 3.0)
            self.assertEqual(s["targets"]["next_survive"], 1.0)
            self.assertEqual(
                s["targets"]["next_dmg"],
                meta_b["wave_outcomes"][1]["damage_taken"],
            )
            self.assertEqual(
                s["targets"]["next_gold"],
                meta_b["wave_outcomes"][1]["gold_earned"],
            )

        # Decisions before the final wave align to that wave_end with rem=1.
        final_decisions = [
            s for s in run_b
            if s["meta"]["source"].startswith("decide_") and s["meta"]["wave"] == 3
        ]
        self.assertEqual(len(final_decisions), 4)
        for s in final_decisions:
            self.assertEqual(s["targets"]["rem_waves"], 1.0)
            self.assertEqual(s["targets"]["next_survive"], 0.0)
            self.assertEqual(
                s["targets"]["next_dmg"],
                meta_b["wave_outcomes"][3]["damage_taken"],
            )

    def test_3_afterstate_transition_applied_for_actions(self):
        catalog = _STATE["catalog"]
        state = make_build_state(catalog, "character_brawler", wave=2, gold=100)
        records = [
            {
                "type": "decide_shop",
                "event": "decide_shop",
                "run_id": "unit-shop",
                "build_state": state,
                "request": {
                    "type": "decide_shop",
                    "run_id": "unit-shop",
                    "build_state": state,
                    "offers": [
                        {
                            "index": 0,
                            "kind": "item",
                            "id": "item_coffee",
                            "price": 25,
                            "effects": [["stat_attack_speed", 10.0]],
                        }
                    ],
                },
                "response": {"action": "buy", "index": 0, "explore": False, "score": 1.0},
                "action": "buy",
                "index": 0,
            },
            {
                "type": "wave_end",
                "event": "wave_end",
                "run_id": "unit-shop",
                "wave": 2,
                "result": "ok",
                "damage_taken": 5.0,
                "gold_earned": 30,
                "build_state": state,
            },
            {
                "type": "run_end",
                "event": "run_end",
                "run_id": "unit-shop",
                "won": False,
                "final_wave": 2,
                "character_id": "character_brawler",
            },
        ]
        samples = extract_run_samples(records, run_id="unit-shop", catalog=catalog)
        decision = [s for s in samples if s["meta"]["source"] == "decide_shop"]
        self.assertEqual(len(decision), 1)
        base_context = encode_build_state(state, catalog).context_vec
        after_context = decision[0]["features"]["context_vec"]
        # gold 100 -> 75 after buying; context gold channel is log1p normalized.
        self.assertLess(float(after_context[2]), float(base_context[2]))
        base_stats = encode_build_state(state, catalog).stats_vec
        after_stats = decision[0]["features"]["stats_vec"]
        # stat_attack_speed is core index 7 scaled by 100.
        self.assertGreater(float(after_stats[7]), float(base_stats[7]))
        self.assertEqual(decision[0]["targets"]["rem_waves"], 1.0)

    def test_4_split_runs_strict_by_run_id_and_collate(self):
        catalog = _STATE["catalog"]
        grouped = load_episodes_by_run(_STATE["episodes_dir"], catalog=catalog)
        train, val = split_runs(grouped, val_ratio=0.15, seed=42)
        self.assertGreater(len(train), 0)
        self.assertGreater(len(val), 0)
        self.assertEqual(set(train.keys()) | set(val.keys()), set(grouped.keys()))
        self.assertEqual(set(train.keys()) & set(val.keys()), set())

        # Single-run fallback shares the run so both splits stay non-empty.
        single_key = next(iter(grouped.keys()))
        single = {single_key: grouped[single_key]}
        train_single, val_single = split_runs(single, val_ratio=0.15, seed=42)
        self.assertEqual(set(train_single.keys()), {single_key})
        self.assertEqual(set(val_single.keys()), {single_key})

        # Sequence input variant also splits by run_id.
        samples = load_samples_from_dir(_STATE["episodes_dir"], catalog=catalog)
        train_list, val_list = split_runs(samples, val_ratio=0.25, seed=7)
        train_ids = {s["meta"]["run_id"] for s in train_list}
        val_ids = {s["meta"]["run_id"] for s in val_list}
        self.assertEqual(train_ids & val_ids, set())
        self.assertEqual(train_ids | val_ids, set(grouped.keys()))

        dataset = EpisodeDataset(samples[:3])
        self.assertEqual(len(dataset), 3)
        item = dataset[0]
        self.assertIsInstance(item["features"]["char_idx"], torch.Tensor)
        self.assertEqual(item["features"]["char_idx"].dtype, torch.long)
        self.assertEqual(item["features"]["hextech_ids"].dtype, torch.long)
        batch = collate_episode_batch([dataset[0], dataset[1]])
        self.assertEqual(batch["features"]["stats_vec"].shape[0], 2)
        self.assertEqual(batch["targets"]["win"].shape, (2,))
        self.assertEqual(batch["masks"]["next_gold"].shape, (2,))
        self.assertEqual(batch["ehp"].shape, (2,))
        self.assertEqual(len(batch["meta"]), 2)


class TestPhase1Training(unittest.TestCase):
    def test_1_checkpoint_and_summary_saved_on_rocm_gpu(self):
        checkpoint_path = _STATE["checkpoint_path"]
        summary_path = _STATE["checkpoint_dir"] / "train_summary.json"
        self.assertTrue(checkpoint_path.exists())
        self.assertTrue(summary_path.exists())

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        for key in (
            "model_state_dict",
            "model_kwargs",
            "epoch",
            "val_loss",
            "val_metrics",
            "dataset_stats",
        ):
            self.assertIn(key, checkpoint)
        self.assertEqual(checkpoint["epoch"], 3)
        self.assertTrue(math.isfinite(float(checkpoint["val_loss"])))
        self.assertEqual(checkpoint["model_kwargs"]["d_model"], 64)
        self.assertEqual(checkpoint["model_kwargs"]["num_augments"], 183)
        for key in ("next_survive_acc", "dmg_mae", "gold_mae", "rem_waves_mae"):
            self.assertIn(key, checkpoint["val_metrics"])
            self.assertTrue(math.isfinite(float(checkpoint["val_metrics"][key])))
        self.assertIn("character_brawler", checkpoint["dataset_stats"])

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(summary["epochs"], 3)
        self.assertEqual(summary["best_epoch"], 3)
        self.assertTrue(math.isfinite(float(summary["best_val_loss"])))
        self.assertEqual(len(summary["history"]), 3)
        self.assertGreater(summary["num_train_samples"], 0)
        self.assertGreater(summary["num_val_samples"], 0)
        self.assertIn("dataset_stats", summary)
        if torch.cuda.is_available():
            self.assertEqual(summary["device"], "cuda")

    def test_2_imbalanced_zero_win_mask_loss_no_nan(self):
        outputs = {
            "win_logit": torch.zeros(4, requires_grad=True),
            "rem_waves": torch.full((4,), 5.0, requires_grad=True),
            "next_survive_logit": torch.zeros(4, requires_grad=True),
            "next_dmg": torch.full((4,), 3.0, requires_grad=True),
            "next_gold": torch.full((4,), 10.0, requires_grad=True),
        }
        targets = {
            "win": torch.zeros(4),
            "rem_waves": torch.full((4,), 4.0),
            "next_survive": torch.ones(4),
            "next_dmg": torch.full((4,), 2.0),
            "next_gold": torch.full((4,), 12.0),
        }
        masks = {
            "win": torch.zeros(4),
            "rem_waves": torch.ones(4),
            "next_survive": torch.ones(4),
            "next_dmg": torch.ones(4),
            "next_gold": torch.zeros(4),
        }
        loss = train_joint_value.masked_multitask_loss(outputs, targets, masks)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for head in (
            outputs["win_logit"],
            outputs["rem_waves"],
            outputs["next_survive_logit"],
            outputs["next_dmg"],
            outputs["next_gold"],
        ):
            self.assertTrue(torch.all(torch.isfinite(head.grad)))


class TestPhase1NeuralPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = _STATE["catalog"]
        cls.policy = NeuralAfterstatePolicy(
            cls.catalog,
            _STATE["checkpoint_path"],
            device="auto",
            temperature=0.0,
            epsilon=0.0,
            prior_blend=0.20,
            target_chars=[
                "character_well_rounded",
                "character_brawler",
                "character_mage",
            ],
            target_danger=5,
        )
        cls.aug_ids = [str(aug["id"]) for aug in cls.catalog.augments]

    def test_1_score_states_single_batch_forward(self):
        state_a = make_build_state(self.catalog, "character_well_rounded", wave=2)
        state_b = make_build_state(
            self.catalog,
            "character_brawler",
            wave=3,
            aug_id=self.aug_ids[3],
        )
        state_c = apply_hypothetical_hextech(state_a, self.aug_ids[5])
        scores = self.policy.score_states([state_a, state_b, state_c])
        self.assertEqual(scores.shape, (3,))
        self.assertTrue(np.all(np.isfinite(scores)))
        self.assertEqual(scores.dtype, np.float32)
        empty = self.policy.score_states([])
        self.assertEqual(empty.shape, (0,))
        self.assertEqual(self.policy.device.type, "cuda" if torch.cuda.is_available() else "cpu")

    def test_2_all_five_decision_methods_and_masks(self):
        rng = random.Random(20261215)
        policy = self.policy
        for _ in range(40):
            state = make_build_state(
                self.catalog,
                rng.choice([
                    "character_well_rounded",
                    "character_brawler",
                    "character_mage",
                ]),
                wave=rng.randint(1, 15),
                gold=rng.randint(0, 200),
                aug_id=rng.choice(self.aug_ids),
            )
            state["weapons"] = state["weapons"][: rng.randint(0, 1)]

            # ---- decide_hextech ----
            n_offers = rng.randint(0, 4)
            offers = []
            for i in range(n_offers):
                offers.append(
                    {
                        "index": i,
                        "id": rng.choice(self.aug_ids),
                        "tier": rng.choice(["silver", "gold", "prismatic"]),
                        "can_reroll": rng.random() < 0.6,
                        "can_pick": rng.random() < 0.8,
                    }
                )
            rerolls_left = rng.randint(0, 2)
            res = policy.decide_hextech(
                {
                    "type": "decide_hextech",
                    "run_id": "neural-test",
                    "build_state": state,
                    "rerolls_left": rerolls_left,
                    "offers": offers,
                }
            )
            self.assertIn(res["action"], ("pick", "reroll"))
            self.assertIsInstance(res["index"], int)
            self.assertIsInstance(res["explore"], bool)
            self.assertTrue(math.isfinite(float(res["score"])))
            pickable = {o["index"] for o in offers if o["can_pick"]}
            rerollable = {o["index"] for o in offers if o["can_reroll"]}
            if offers:
                if res["action"] == "pick":
                    if pickable:
                        self.assertIn(res["index"], pickable)
                    else:
                        self.assertEqual(res["index"], -1)
                else:
                    self.assertGreater(rerolls_left, 0)
                    self.assertIn(res["index"], rerollable)

            # ---- decide_shop ----
            shop_offers = []
            for i in range(rng.randint(0, 4)):
                is_weapon = rng.random() < 0.4
                offer = {
                    "index": i,
                    "kind": "weapon" if is_weapon else "item",
                    "id": f"weapon_test_{i}_1" if is_weapon else f"item_test_{i}",
                    "tier": rng.randint(0, 3),
                    "price": rng.randint(0, 120),
                    "locked": rng.random() < 0.2,
                    "can_buy": rng.random() < 0.6,
                    "would_combine": rng.random() < 0.25,
                    "advisor_score": round(rng.uniform(-5, 120), 1),
                    "effects": [["stat_armor" if rng.random() < 0.5 else "stat_damage", float(rng.randint(-4, 8))]],
                }
                if is_weapon:
                    offer["weapon_id"] = f"weapon_test_{i}"
                    offer["type"] = rng.choice(["melee", "ranged", "elemental"])
                    offer["sets"] = ["set_test"]
                    offer["scaling"] = [["stat_melee_damage", 1.0]]
                shop_offers.append(offer)
            can_reroll = rng.random() < 0.6
            reroll_price = rng.randint(0, 20)
            shop_res = policy.decide_shop(
                {
                    "type": "decide_shop",
                    "run_id": "neural-test",
                    "build_state": state,
                    "reroll_price": reroll_price,
                    "rerolls_used": rng.randint(0, 3),
                    "can_reroll": can_reroll,
                    "offers": shop_offers,
                }
            )
            self.assertIn(shop_res["action"], ("buy", "lock", "reroll", "go"))
            self.assertIsInstance(shop_res["index"], int)
            self.assertIsInstance(shop_res["explore"], bool)
            by_index = {o["index"]: o for o in shop_offers}
            if shop_res["action"] == "buy":
                chosen = by_index[shop_res["index"]]
                self.assertTrue(chosen["can_buy"])
                self.assertLessEqual(chosen["price"], state["gold"])
            elif shop_res["action"] == "lock":
                chosen = by_index[shop_res["index"]]
                self.assertFalse(chosen["can_buy"])
                self.assertFalse(chosen["locked"])
            elif shop_res["action"] == "reroll":
                self.assertTrue(can_reroll)
                self.assertGreaterEqual(state["gold"], reroll_price)
            else:
                self.assertEqual(shop_res["index"], -1)

            # ---- decide_upgrade ----
            upgrade_offers = []
            for i in range(rng.randint(0, 4)):
                upgrade_offers.append(
                    {
                        "index": i,
                        "id": f"upgrade_test_{i}",
                        "tier": rng.randint(0, 3),
                        "advisor_score": round(rng.uniform(-2, 15), 1),
                        "can_pick": rng.random() < 0.85,
                        "effects": [["stat_max_hp" if rng.random() < 0.5 else "stat_armor", float(rng.randint(1, 10))]],
                    }
                )
            up_can_reroll = rng.random() < 0.6
            up_price = rng.randint(0, 10)
            up_res = policy.decide_upgrade(
                {
                    "type": "decide_upgrade",
                    "run_id": "neural-test",
                    "build_state": state,
                    "reroll_price": up_price,
                    "can_reroll": up_can_reroll,
                    "offers": upgrade_offers,
                }
            )
            self.assertIn(up_res["action"], ("pick", "reroll"))
            self.assertTrue(math.isfinite(float(up_res["score"])))
            if up_res["action"] == "reroll":
                self.assertTrue(up_can_reroll)
                self.assertGreaterEqual(state["gold"], up_price)
                self.assertEqual(up_res["index"], -1)
            else:
                pickable_up = {o["index"] for o in upgrade_offers if o.get("can_pick", True)}
                if pickable_up:
                    self.assertIn(up_res["index"], pickable_up)

            # ---- decide_crate ----
            crate_res = policy.decide_crate(
                {
                    "type": "decide_crate",
                    "run_id": "neural-test",
                    "build_state": state,
                    "item": {
                        "kind": "item",
                        "id": "item_test",
                        "tier": rng.randint(0, 3),
                        "recycle_gold": rng.randint(0, 30),
                        "advisor_score": round(rng.uniform(-2, 10), 1),
                        "effects": [["stat_max_hp", float(rng.randint(-3, 8))]],
                    },
                }
            )
            self.assertIn(crate_res["action"], ("take", "recycle"))
            self.assertTrue(math.isfinite(float(crate_res["score"])))

        # ---- decide_menu ----
        char_options = [
            {"index": 0, "id": "character_well_rounded"},
            {"index": 1, "id": "character_brawler"},
            {"index": 2, "id": "character_mage"},
        ]
        menu_policy = NeuralAfterstatePolicy(
            self.catalog,
            _STATE["checkpoint_path"],
            device="auto",
            temperature=0.0,
            epsilon=0.0,
            target_chars=[
                "character_well_rounded",
                "character_brawler",
                "character_mage",
            ],
            target_danger=5,
        )
        picks = [
            menu_policy.decide_menu(
                {"type": "decide_menu", "kind": "character", "options": char_options}
            )["index"]
            for _ in range(3)
        ]
        self.assertEqual(picks, [0, 1, 2])
        weapon_res = menu_policy.decide_menu(
            {
                "type": "decide_menu",
                "kind": "weapon",
                "options": [
                    {"index": 0, "id": "weapon_rock"},
                    {"index": 1, "id": "weapon_smg"},
                ],
            }
        )
        self.assertEqual(weapon_res, {"action": "pick", "index": 1})
        diff_res = menu_policy.decide_menu(
            {
                "type": "decide_menu",
                "kind": "difficulty",
                "options": [
                    {"index": 0, "id": "difficulty_0", "danger": 0},
                    {"index": 1, "id": "difficulty_3", "danger": 3},
                    {"index": 2, "id": "difficulty_5", "danger": 5},
                ],
            }
        )
        self.assertEqual(diff_res, {"action": "pick", "index": 2})


class TestPhase1HextechRerollDecision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = _STATE["catalog"]
        cls.collector = CollectorPolicy(
            cls.catalog,
            epsilon=0.0,
            temperature=0.0,
            target_chars=[
                "character_well_rounded",
                "character_brawler",
                "character_mage",
            ],
            target_danger=5,
            rng=random.Random(11),
        )
        cls.neural = NeuralAfterstatePolicy(
            cls.catalog,
            _STATE["checkpoint_path"],
            device="auto",
            temperature=0.0,
            epsilon=0.0,
            prior_blend=0.20,
            target_chars=[
                "character_well_rounded",
                "character_brawler",
                "character_mage",
            ],
            target_danger=5,
        )
        gold_ids = [
            str(aug["id"])
            for aug in cls.catalog.augments
            if str(aug.get("tier", "")).lower() == "gold"
        ]
        cls.gold_ids = gold_ids

    def _state(self):
        return make_build_state(
            self.catalog,
            "character_well_rounded",
            wave=5,
            gold=100,
            aug_id=self.gold_ids[0],
        )

    def _offer(self, index, aug_id, can_pick=True, can_reroll=True, advisor=None, tier="gold"):
        offer = {
            "index": index,
            "id": aug_id,
            "tier": tier,
            "can_pick": can_pick,
            "can_reroll": can_reroll,
        }
        if advisor is not None:
            offer["advisor_score"] = advisor
        return offer

    def _policies(self):
        return (self.collector, self.neural)

    def test_1_blocked_rerollable_card_is_rerolled_immediately(self):
        state = self._state()
        # Pick a few ids not held so offers are valid gold augments.
        ids = self.gold_ids[1:5]
        req = {
            "type": "decide_hextech",
            "run_id": "hex-reroll-test",
            "tier": "gold",
            "build_state": state,
            "rerolls_left": 5,
            "offers": [
                self._offer(0, ids[0], can_pick=True, can_reroll=True, advisor=5.0),
                self._offer(1, ids[1], can_pick=False, can_reroll=True),
                self._offer(2, ids[2], can_pick=True, can_reroll=True, advisor=1.0),
            ],
        }
        for policy in self._policies():
            res = policy.decide_hextech(req)
            self.assertEqual(res["action"], "reroll", type(policy).__name__)
            self.assertEqual(res["index"], 1, type(policy).__name__)

    def test_2_weak_offers_reroll_weakest_card_not_best(self):
        state = self._state()
        # Same weak augment so model values match and ordering is driven by prior.
        weak_id = self.gold_ids[5]
        best_idx, weakest_idx = 0, 1
        req = {
            "type": "decide_hextech",
            "run_id": "hex-reroll-test",
            "tier": "gold",
            "build_state": state,
            "rerolls_left": 9,
            "offers": [
                self._offer(best_idx, weak_id, advisor=-4.0),
                self._offer(weakest_idx, weak_id, advisor=-10.0),
                self._offer(2, weak_id, advisor=-7.0),
            ],
        }
        for policy in self._policies():
            res = policy.decide_hextech(req)
            self.assertEqual(res["action"], "reroll", type(policy).__name__)
            self.assertEqual(res["index"], weakest_idx, type(policy).__name__)
            self.assertNotEqual(res["index"], best_idx, type(policy).__name__)
            if isinstance(policy, NeuralAfterstatePolicy):
                self.assertIn("expected_reroll_gain", res)

    def test_3_top_offer_outperforming_pool_is_picked(self):
        state = self._state()
        ids = self.gold_ids[9:12]
        best_idx = 1
        req = {
            "type": "decide_hextech",
            "run_id": "hex-reroll-test",
            "tier": "gold",
            "build_state": state,
            "rerolls_left": 9,
            "offers": [
                self._offer(0, ids[0], advisor=0.0),
                self._offer(best_idx, ids[1], advisor=25.0),
                self._offer(2, ids[2], advisor=5.0),
            ],
        }
        for policy in self._policies():
            res = policy.decide_hextech(req)
            self.assertEqual(res["action"], "pick", type(policy).__name__)
            self.assertEqual(res["index"], best_idx, type(policy).__name__)
            if isinstance(policy, NeuralAfterstatePolicy):
                self.assertIn("expected_reroll_gain", res)

    def test_4_collector_never_picks_avoided_with_full_epsilon(self):
        policy = CollectorPolicy(
            self.catalog,
            epsilon=1.0,
            temperature=0.0,
            rng=random.Random(42),
        )
        state = self._state()
        offers = [
            self._offer(0, "prismatic_skilled_sniper", tier="prismatic"),
            self._offer(1, "prismatic_infinite_loop", tier="prismatic"),
            self._offer(2, "gold_crystal_heart", tier="prismatic"),
        ]
        req = {
            "type": "decide_hextech",
            "run_id": "avoid-hextech-test",
            "tier": "prismatic",
            "build_state": state,
            "rerolls_left": 0,
            "offers": offers,
        }
        for _ in range(30):
            res = policy.decide_hextech(req)
            self.assertEqual(res["action"], "pick")
            self.assertEqual(res["index"], 2)
            self.assertNotIn(res["index"], (0, 1))

    def test_5_collector_rerolls_all_avoided_hand(self):
        state = self._state()
        offers = [
            self._offer(0, "prismatic_skilled_sniper", tier="prismatic"),
            self._offer(1, "prismatic_infinite_loop", tier="prismatic"),
            self._offer(2, "gold_five_bone_harvest", tier="gold"),
        ]
        res = self.collector.decide_hextech(
            {
                "type": "decide_hextech",
                "run_id": "avoid-hextech-test",
                "tier": "prismatic",
                "build_state": state,
                "rerolls_left": 5,
                "offers": offers,
            }
        )
        self.assertEqual(res["action"], "reroll")

    def test_6_neural_excludes_avoided_from_pool_and_picks(self):
        state = self._state()
        for tier in ("silver", "gold", "prismatic"):
            pool = self.neural._hextech_pool(tier, state, set(), 500)
            pool_ids = {str(entry.get("id", "") or "") for entry in pool}
            self.assertEqual(pool_ids & set(AVOID_HEXTECH_IDS), set())

        offers = [
            self._offer(0, "prismatic_skilled_sniper", tier="prismatic"),
            self._offer(1, "gold_upgrade_zhonyas", tier="gold"),
            self._offer(2, "gold_crystal_heart", tier="gold"),
        ]
        for rerolls_left in (0, 5):
            req = {
                "type": "decide_hextech",
                "run_id": "avoid-hextech-test",
                "tier": "prismatic",
                "build_state": state,
                "rerolls_left": rerolls_left,
                "offers": offers,
            }
            for _ in range(5):
                res = self.neural.decide_hextech(req)
                self.assertIn(res["action"], ("pick", "reroll"))
                if res["action"] == "pick":
                    self.assertNotEqual(res["index"], 0)

    def test_7_neural_rerolls_when_all_pickable_avoided(self):
        state = self._state()
        offers = [
            self._offer(0, "prismatic_skilled_sniper", tier="prismatic"),
            self._offer(1, "prismatic_infinite_loop", tier="prismatic"),
            self._offer(2, "gold_five_bone_harvest", tier="gold"),
        ]
        res = self.neural.decide_hextech(
            {
                "type": "decide_hextech",
                "run_id": "avoid-hextech-test",
                "tier": "prismatic",
                "build_state": state,
                "rerolls_left": 3,
                "offers": offers,
            }
        )
        self.assertEqual(res["action"], "reroll")


class TestPhase1MultiClientConcurrency(unittest.IsolatedAsyncioTestCase):
    async def test_1_two_concurrent_clients_isolated_run_ids_and_episodes(self):
        catalog = _STATE["catalog"]
        aug_ids = [str(aug["id"]) for aug in catalog.augments[:3]]
        run_ids = ("run-worker-1", "run-worker-2")
        chars = ("character_brawler", "character_mage")
        with tempfile.TemporaryDirectory() as tmp:
            server = HakimiMLServer(
                host="127.0.0.1",
                port=0,
                mode="collect",
                time_scale=4.0,
                target_chars=[
                    "character_well_rounded",
                    "character_brawler",
                    "character_mage",
                ],
                target_danger=5,
                epsilon=0.0,
                temperature=0.0,
                data_dir=tmp,
                catalog=catalog,
            )
            await server.start()
            streams = [
                await asyncio.open_connection("127.0.0.1", server.port)
                for _ in range(2)
            ]
            try:
                await asyncio.sleep(0.05)
                self.assertEqual(server.active_connections, 2)

                async def send_recv(reader, writer, payload):
                    writer.write((json.dumps(payload) + "\n").encode("utf-8"))
                    await writer.drain()
                    line = await asyncio.wait_for(reader.readline(), timeout=5.0)
                    self.assertTrue(line)
                    return json.loads(line.decode("utf-8"))

                async def worker_client(worker_idx, reader, writer):
                    run_id = run_ids[worker_idx]
                    character_id = chars[worker_idx]
                    state = make_build_state(catalog, character_id, wave=2)
                    base_req = 1000 * (worker_idx + 1)

                    r = await send_recv(
                        reader,
                        writer,
                        {
                            "type": "run_start",
                            "req_id": base_req,
                            "run_id": run_id,
                            "character_id": character_id,
                            "danger": 5,
                            "starting_weapon": "weapon_fist_1",
                            "hextech_installed": True,
                            "time_scale": 4.0,
                        },
                    )
                    self.assertEqual(r["type"], "ack")
                    self.assertEqual(r["req_id"], base_req)
                    self.assertEqual(r["run_id"], run_id)

                    await asyncio.sleep(0.01)
                    r = await send_recv(
                        reader,
                        writer,
                        {
                            "type": "decide_hextech",
                            "req_id": base_req + 1,
                            "run_id": run_id,
                            "player_index": 0,
                            "build_state": state,
                            "tier": "gold",
                            "rerolls_left": 1,
                            "rebuild_pick": False,
                            "offers": [
                                {
                                    "index": i,
                                    "id": aug_ids[i],
                                    "tier": "gold",
                                    "can_reroll": True,
                                    "can_pick": True,
                                }
                                for i in range(3)
                            ],
                        },
                    )
                    self.assertEqual(r["type"], "decision")
                    self.assertEqual(r["req_id"], base_req + 1)
                    self.assertIn(r["action"], ("pick", "reroll"))

                    await asyncio.sleep(0.01)
                    r = await send_recv(
                        reader,
                        writer,
                        {
                            "type": "decide_shop",
                            "req_id": base_req + 2,
                            "run_id": run_id,
                            "player_index": 0,
                            "build_state": state,
                            "reroll_price": 6,
                            "rerolls_used": 0,
                            "can_reroll": False,
                            "offers": [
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
                                }
                            ],
                        },
                    )
                    self.assertEqual(r["type"], "decision")
                    self.assertEqual(r["req_id"], base_req + 2)
                    self.assertIn(r["action"], ("buy", "lock", "reroll", "go"))

                    await asyncio.sleep(0.01)
                    r = await send_recv(
                        reader,
                        writer,
                        {
                            "type": "wave_end",
                            "req_id": base_req + 3,
                            "run_id": run_id,
                            "wave": 2 + worker_idx,
                            "result": "ok",
                            "damage_taken": float(3 + worker_idx),
                            "gold_earned": float(40 + worker_idx),
                            "effective_speedup": 4.0,
                            "phys_fps": 60.0,
                            "build_state": state,
                        },
                    )
                    self.assertEqual(r["type"], "ack")
                    self.assertEqual(r["req_id"], base_req + 3)
                    self.assertEqual(r["run_id"], run_id)

                    await asyncio.sleep(0.01)
                    r = await send_recv(
                        reader,
                        writer,
                        {
                            "type": "run_end",
                            "req_id": base_req + 4,
                            "run_id": run_id,
                            "won": False,
                            "final_wave": 2 + worker_idx,
                            "character_id": character_id,
                            "danger": 5,
                            "avg_speedup": 4.0,
                            "final_build_state": state,
                        },
                    )
                    self.assertEqual(r["type"], "ack")
                    self.assertEqual(r["req_id"], base_req + 4)
                    self.assertEqual(r["run_id"], run_id)

                await asyncio.gather(
                    *[
                        worker_client(idx, *streams[idx])
                        for idx in range(2)
                    ]
                )
            finally:
                for _, writer in streams:
                    writer.close()
                    try:
                        await writer.wait_closed()
                    except Exception:
                        pass
                await server.stop()

            for idx, run_id in enumerate(run_ids):
                episode_path = Path(tmp) / "episodes" / f"{run_id}.jsonl"
                self.assertTrue(episode_path.exists(), f"missing episode {episode_path}")
                records = [
                    json.loads(line)
                    for line in episode_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertEqual(
                    [rec.get("type") for rec in records],
                    ["run_start", "decide_hextech", "decide_shop", "wave_end", "run_end"],
                )
                for rec in records:
                    self.assertEqual(rec.get("run_id"), run_id)
                self.assertEqual(records[0].get("character_id"), chars[idx])
                self.assertEqual(records[3].get("wave"), 2 + idx)
                self.assertEqual(records[4].get("final_wave"), 2 + idx)
                decide_records = [
                    rec for rec in records if str(rec.get("type", "")).startswith("decide_")
                ]
                self.assertEqual(len(decide_records), 2)
                for rec in decide_records:
                    self.assertEqual(rec["run_id"], run_id)
                    self.assertIn("build_state", rec)
                    self.assertIn("response", rec)


class TestPashaShopPriors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = _STATE["catalog"]
        target_chars = [
            "character_well_rounded",
            "character_brawler",
            "character_mage",
        ]
        cls.collector = CollectorPolicy(
            cls.catalog,
            epsilon=0.0,
            temperature=0.0,
            target_chars=target_chars,
            target_danger=5,
            rng=random.Random(0),
        )
        cls.neural = NeuralAfterstatePolicy(
            cls.catalog,
            _STATE["checkpoint_path"],
            device="auto",
            temperature=0.0,
            epsilon=0.0,
            prior_blend=0.20,
            target_chars=target_chars,
            target_danger=5,
        )
        cls.neural.rng = random.Random(0)

    def _state(self, character_id: str = "character_brawler", gold: int = 100) -> dict:
        return make_build_state(
            self.catalog,
            character_id,
            wave=5,
            gold=gold,
            aug_id=str(self.catalog.augments[0]["id"]),
        )

    def test_1_per_character_starting_weapon_preferences(self):
        options = [
            {"index": 0, "id": "weapon_smg", "advisor_score": 0.0},
            {"index": 1, "id": "weapon_pistol", "advisor_score": 0.0},
            {"index": 2, "id": "weapon_fist", "advisor_score": 0.0},
            {"index": 3, "id": "weapon_taser", "advisor_score": 0.0},
            {"index": 4, "id": "weapon_wand", "advisor_score": 0.0},
        ]
        by_index = {option["index"]: option["id"] for option in options}
        expectations = {
            "character_mage": {"weapon_taser", "weapon_wand"},
            "character_brawler": {"weapon_fist"},
            "character_well_rounded": {"weapon_smg"},
        }
        for policy in (self.collector, self.neural):
            for char_id, allowed in expectations.items():
                res = policy.decide_menu(
                    {
                        "type": "decide_menu",
                        "kind": "weapon",
                        "character_id": char_id,
                        "options": options,
                    }
                )
                self.assertEqual(res["action"], "pick")
                chosen_id = by_index[res["index"]]
                self.assertIn(chosen_id, allowed, type(policy).__name__)
                if char_id == "character_mage":
                    self.assertNotEqual(chosen_id, "weapon_smg")

        # Positive advisor score fallback when no character preference matches.
        fallback_options = [
            {"index": 0, "id": "weapon_rock", "advisor_score": 1.0},
            {"index": 1, "id": "weapon_club", "advisor_score": 9.0},
        ]
        for policy in (self.collector, self.neural):
            res = policy.decide_menu(
                {
                    "type": "decide_menu",
                    "kind": "weapon",
                    "character_id": "character_unknown",
                    "options": fallback_options,
                }
            )
            self.assertEqual(res, {"action": "pick", "index": 1})

    def test_2_neural_shop_pasha_buy_reroll_and_lock_rules(self):
        # Locked affordable item is bought even with a slightly pessimistic model.
        state = self._state(gold=60)
        locked_offer = {
            "index": 0,
            "kind": "item",
            "id": "item_coffee",
            "tier": 0,
            "price": 20,
            "locked": True,
            "can_buy": True,
            "would_combine": False,
            "advisor_score": 0.0,
            "effects": [["stat_attack_speed", 5.0]],
        }
        req = {
            "type": "decide_shop",
            "run_id": "pasha-shop-test",
            "build_state": state,
            "can_reroll": False,
            "reroll_price": 0,
            "offers": [locked_offer],
        }
        with mock.patch.object(
            self.neural,
            "_scan_states",
            return_value=torch.tensor([0.0, -0.02], dtype=torch.float32),
        ):
            res = self.neural.decide_shop(req)
        self.assertEqual(res["action"], "buy")
        self.assertEqual(res["index"], 0)

        # Advisor 22 on-plan weapon is bought despite slightly negative delta.
        weapon_offer = {
            "index": 0,
            "kind": "weapon",
            "id": "weapon_taser_1",
            "weapon_id": "weapon_taser",
            "tier": 1,
            "type": "elemental",
            "sets": ["set_elemental"],
            "base_damage": 8.0,
            "cooldown": 0.5,
            "range": 150.0,
            "scaling": [["stat_elemental_damage", 1.0]],
            "price": 25,
            "locked": False,
            "can_buy": True,
            "would_combine": False,
            "advisor_score": 22.0,
            "effects": [],
        }
        req["offers"] = [weapon_offer]
        with mock.patch.object(
            self.neural,
            "_scan_states",
            return_value=torch.tensor([0.0, -0.02], dtype=torch.float32),
        ):
            res = self.neural.decide_shop(req)
        self.assertEqual(res["action"], "buy")
        self.assertEqual(res["index"], 0)

        # Off-plan negative-advisor weapon is refused even if neural delta > 0.
        off_plan_offer = {
            "index": 0,
            "kind": "weapon",
            "id": "weapon_smg_1",
            "weapon_id": "weapon_smg",
            "tier": 1,
            "type": "ranged",
            "sets": ["set_gun"],
            "price": 10,
            "locked": False,
            "can_buy": True,
            "would_combine": False,
            "advisor_score": -1.0,
            "effects": [],
        }
        req["offers"] = [off_plan_offer]
        with mock.patch.object(
            self.neural,
            "_scan_states",
            return_value=torch.tensor([0.0, 0.5], dtype=torch.float32),
        ):
            res = self.neural.decide_shop(req)
        self.assertEqual(res["action"], "go")

        # Reroll is stopped when gold - reroll_price < 10 or price > 0.45 * gold.
        unbuyable_locked = {
            "index": 0,
            "kind": "item",
            "id": "item_placeholder",
            "tier": 0,
            "price": 10,
            "locked": True,
            "can_buy": False,
            "would_combine": False,
            "advisor_score": 0.0,
            "effects": [],
        }
        for gold, reroll_price, expected in (
            (14, 6, "go"),
            (100, 50, "go"),
            (80, 5, "reroll"),
        ):
            reroll_req = {
                "type": "decide_shop",
                "run_id": "pasha-shop-reroll-test",
                "build_state": self._state(gold=gold),
                "can_reroll": True,
                "reroll_price": reroll_price,
                "rerolls_used": 0,
                "max_rerolls": 15,
                "reroll_keep": 5.0,
                "offers": [unbuyable_locked],
            }
            with mock.patch.object(
                self.neural,
                "_scan_states",
                return_value=torch.tensor([0.0], dtype=torch.float32),
            ):
                res = self.neural.decide_shop(reroll_req)
            self.assertEqual(res["action"], expected, (gold, reroll_price))

        # Locks are strictly limited to Pasha's _weapon_to_save_for rule.
        lock_cases = [
            # kind, advisor, would_combine, price, expected_action
            ("weapon", 28.0, False, 150, "lock"),
            ("weapon", 20.0, False, 150, "go"),
            ("weapon", 30.0, False, 180, "go"),
            ("item", 0.0, True, 150, "go"),
            ("weapon", 0.0, True, 160, "lock"),
        ]
        lock_state = self._state(gold=100)
        for kind, advisor, would_combine, price, expected in lock_cases:
            offer = {
                "index": 0,
                "kind": kind,
                "id": "weapon_taser_1" if kind == "weapon" else "item_coffee",
                "weapon_id": "weapon_taser" if kind == "weapon" else None,
                "tier": 1,
                "type": "elemental",
                "sets": ["set_elemental"],
                "price": price,
                "locked": False,
                "can_buy": False,
                "would_combine": would_combine,
                "advisor_score": advisor,
                "effects": [],
            }
            lock_req = {
                "type": "decide_shop",
                "run_id": "pasha-lock-test",
                "build_state": lock_state,
                "can_reroll": False,
                "reroll_price": 0,
                "offers": [offer],
            }
            with mock.patch.object(
                self.neural,
                "_scan_states",
                return_value=torch.tensor([0.0, 0.0], dtype=torch.float32),
            ):
                res = self.neural.decide_shop(lock_req)
            self.assertEqual(
                res["action"],
                expected,
                (kind, advisor, would_combine, price),
            )

    def test_3_neural_upgrade_pasha_reroll_rules(self):
        state = self._state(gold=80)
        good_offer = {
            "index": 0,
            "id": "upgrade_good",
            "tier": 1,
            "advisor_score": 8.0,
            "can_pick": True,
            "effects": [],
        }
        req = {
            "type": "decide_upgrade",
            "run_id": "pasha-upgrade-test",
            "build_state": state,
            "can_reroll": True,
            "reroll_price": 5,
            "offers": [good_offer],
        }
        with mock.patch.object(
            self.neural,
            "_scan_states",
            return_value=torch.tensor([0.0, -0.05], dtype=torch.float32),
        ):
            res = self.neural.decide_upgrade(req)
        self.assertEqual(res["action"], "pick")
        self.assertEqual(res["index"], 0)

        weak_offers = [
            {
                "index": 0,
                "id": "upgrade_weak_0",
                "tier": 0,
                "advisor_score": 0.0,
                "can_pick": True,
                "effects": [],
            },
            {
                "index": 1,
                "id": "upgrade_weak_1",
                "tier": 0,
                "advisor_score": -1.0,
                "can_pick": True,
                "effects": [],
            },
        ]
        req["offers"] = weak_offers
        with mock.patch.object(
            self.neural,
            "_scan_states",
            return_value=torch.tensor([0.0, -0.02, -0.03], dtype=torch.float32),
        ):
            res = self.neural.decide_upgrade(req)
        self.assertEqual(res["action"], "reroll")
        self.assertEqual(res["index"], -1)

    def test_4_neural_crate_recycles_off_plan_weapon(self):
        item = {
            "kind": "weapon",
            "id": "weapon_smg_1",
            "weapon_id": "weapon_smg",
            "tier": 0,
            "type": "ranged",
            "sets": ["set_gun"],
            "base_damage": 6.0,
            "cooldown": 0.4,
            "range": 180.0,
            "scaling": [["stat_ranged_damage", 1.0]],
            "effects": [],
            "advisor_score": -1.0,
            "recycle_gold": 5,
        }
        req = {
            "type": "decide_crate",
            "run_id": "pasha-crate-test",
            "build_state": self._state(gold=50),
            "item": item,
        }
        with mock.patch.object(
            self.neural,
            "_scan_states",
            return_value=torch.tensor([0.05, 0.0], dtype=torch.float32),
        ):
            res = self.neural.decide_crate(req)
        self.assertEqual(res["action"], "recycle")


if __name__ == "__main__":
    unittest.main()
