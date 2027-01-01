"""Phase 0 unit tests for Hakimi-ML: catalog, features, model, policy, server."""

from __future__ import annotations

import asyncio
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brotato_ml.catalog import DEFAULT_CATALOG_PATH, load_catalog
from brotato_ml.features import (
    CHAR_MECH_DIM,
    CONTEXT_DIM,
    HEXTECH_FEAT_DIM,
    ITEM_TAG_DIM,
    MAX_HEXTECH,
    MAX_MECH_ITEMS,
    MAX_WEAPONS,
    STATS_FEAT_DIM,
    WEAPON_FEAT_DIM,
    apply_hypothetical_hextech,
    apply_hypothetical_shop_offer,
    encode_build_state,
    stack_encoded,
)
from brotato_ml.models.joint_value_net import JointBuildValueNet
from brotato_ml.policies import CollectorPolicy
from brotato_ml.server import HakimiMLServer


def make_build_state(catalog=None, **overrides):
    catalog = catalog or load_catalog()
    first_aug = str(catalog.augments[0]["id"])
    state = {
        "character_id": "character_brawler",
        "wave": 4,
        "danger": 5,
        "gold": 145,
        "hp_cur": 34,
        "hp_max": 34,
        "stats": {
            "stat_max_hp": 14,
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
            "stat_armor": 3,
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
        "hextech": [{"id": first_aug, "tier": "gold", "stacks": 1}],
        "next_wave": {
            "wave": 5,
            "is_elite": False,
            "is_boss": False,
            "is_horde": False,
        },
        "last_wave": {"damage_taken": 6.0, "hits_taken": 1, "gold_earned": 78},
    }
    state.update(overrides)
    return state


class TestCatalogAndFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()

    def test_1_catalog_loads_183_augments_with_32d_features(self):
        self.assertTrue(DEFAULT_CATALOG_PATH.exists())
        self.assertEqual(self.catalog.num_augments, 183)
        self.assertEqual(self.catalog.feat_dim, 32)
        self.assertEqual(len(self.catalog.feature_names), 32)
        self.assertEqual(len(self.catalog.id_to_idx), 183)
        for aug in self.catalog.augments:
            aug_id = str(aug["id"])
            feat = self.catalog.get_feat(aug_id)
            self.assertEqual(feat.shape, (32,))
            self.assertEqual(feat.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(feat)), f"non-finite feat for {aug_id}")
            idx = self.catalog.get_idx(aug_id)
            self.assertEqual(str(self.catalog.get_entry_by_idx(idx)["id"]), aug_id)

    def test_2_encode_build_state_and_afterstates(self):
        state = make_build_state(self.catalog)
        encoded = encode_build_state(state, self.catalog)
        expected_shapes = {
            "char_idx": (),
            "char_mech": (CHAR_MECH_DIM,),
            "context_vec": (CONTEXT_DIM,),
            "stats_vec": (STATS_FEAT_DIM,),
            "weapon_feats": (MAX_WEAPONS, WEAPON_FEAT_DIM),
            "weapon_mask": (MAX_WEAPONS,),
            "hextech_ids": (MAX_HEXTECH,),
            "hextech_feats": (MAX_HEXTECH, HEXTECH_FEAT_DIM),
            "hextech_mask": (MAX_HEXTECH,),
            "item_tags": (ITEM_TAG_DIM,),
            "item_mech_ids": (MAX_MECH_ITEMS,),
            "item_mech_counts": (MAX_MECH_ITEMS,),
        }
        for name, shape in expected_shapes.items():
            arr = encoded[name]
            self.assertEqual(arr.shape, shape, name)
            self.assertTrue(np.all(np.isfinite(arr)), f"non-finite {name}")
        self.assertEqual(float(encoded.weapon_mask.sum()), 1.0)
        self.assertEqual(float(encoded.hextech_mask.sum()), 1.0)

        # apply_hypothetical_hextech should not mutate original and should stack.
        held_id = state["hextech"][0]["id"]
        stacked = apply_hypothetical_hextech(state, held_id)
        self.assertEqual(state["hextech"][0]["stacks"], 1)
        self.assertEqual(stacked["hextech"][0]["stacks"], 2)
        self.assertEqual(float(encode_build_state(stacked, self.catalog).hextech_mask.sum()), 1.0)

        other_id = str(self.catalog.augments[1]["id"])
        added = apply_hypothetical_hextech(state, other_id)
        self.assertEqual(len(state["hextech"]), 1)
        self.assertEqual(len(added["hextech"]), 2)
        added_enc = encode_build_state(added, self.catalog)
        self.assertEqual(float(added_enc.hextech_mask.sum()), 2.0)
        self.assertTrue(np.all(np.isfinite(added_enc.hextech_feats)))
        # New augment token should carry the catalog feature vector.
        np.testing.assert_allclose(
            added_enc.hextech_feats[1], self.catalog.get_feat(other_id), rtol=1e-6, atol=1e-6
        )

        # Shop offer: Brotato combines 2 matching weapons -> 1 tier+1 weapon when slots full / would_combine=True.
        state2 = make_build_state(self.catalog)
        fist = {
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
        state2["weapons"] = [dict(fist), dict(fist)]
        offer = {
            "index": 0,
            "kind": "weapon",
            "id": "weapon_fist_1",
            "weapon_id": "weapon_fist",
            "tier": 0,
            "type": "melee",
            "sets": ["set_unarmed"],
            "price": 24,
            "can_buy": True,
            "would_combine": True,
            "effects": [["stat_melee_damage", 1.0]],
            "base_damage": 8.0,
            "cooldown": 0.65,
            "range": 125.0,
            "scaling": [["stat_melee_damage", 1.0]],
        }
        after = apply_hypothetical_shop_offer(state2, offer)
        self.assertEqual(len(state2["weapons"]), 2)
        self.assertEqual(state2["gold"], 145)
        self.assertEqual(len(after["weapons"]), 2)
        self.assertTrue(any(w["tier"] == 1 and w["weapon_id"] == "weapon_fist" for w in after["weapons"]))
        self.assertEqual(after["gold"], 121)
        self.assertEqual(after["stats"]["stat_melee_damage"], 7.0)
        after_enc = encode_build_state(after, self.catalog)
        self.assertEqual(float(after_enc.weapon_mask.sum()), 2.0)
        self.assertEqual(float(after_enc.weapon_feats[0][5]), 1.0)  # tier_1 one-hot
        self.assertTrue(np.all(np.isfinite(after_enc.stats_vec)))

        # Non-full slots without would_combine append directly (no 3-to-1 combine).
        state_nf = make_build_state(self.catalog)
        state_nf["weapons"] = [dict(fist), dict(fist)]
        offer_nc = dict(offer, would_combine=False)
        after_nf = apply_hypothetical_shop_offer(state_nf, offer_nc)
        self.assertEqual(len(after_nf["weapons"]), 3)
        self.assertTrue(all(w["tier"] == 0 for w in after_nf["weapons"]))

        # Shop offer: item purchase increments inventory and applies effects.
        item_offer = {
            "index": 1,
            "kind": "item",
            "id": "item_weird_food",
            "tier": 0,
            "price": 15,
            "can_buy": True,
            "effects": [["stat_consumable_heal", 2.0], ["stat_dodge", -2.0]],
        }
        after_item = apply_hypothetical_shop_offer(state2, item_offer)
        self.assertEqual(after_item["items"]["item_weird_food"], 1)
        self.assertEqual(after_item["items"]["item_coffee"], 2)
        self.assertEqual(after_item["stats"]["stat_dodge"], 18.0)
        self.assertEqual(after_item["gold"], 130)
        self.assertNotIn("item_weird_food", state2["items"])


class TestJointBuildValueNet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.catalog = load_catalog()

    def test_3_forward_backward_on_device_all_five_heads(self):
        torch = self.torch
        device = self.device
        state_a = make_build_state(self.catalog, character_id="character_brawler")
        state_b = make_build_state(self.catalog, character_id="character_mage", gold=40)
        stacked = stack_encoded(
            [
                encode_build_state(state_a, self.catalog),
                encode_build_state(state_b, self.catalog),
            ]
        )
        batch = {}
        int_keys = {"char_idx", "hextech_ids"}
        for name, arr in stacked.items():
            tensor = torch.from_numpy(np.ascontiguousarray(arr))
            if name in int_keys:
                tensor = tensor.to(device=device, dtype=torch.long)
            else:
                tensor = tensor.to(device=device, dtype=torch.float32)
            batch[name] = tensor

        model = JointBuildValueNet(
            self.catalog.num_augments,
            d_model=64,
            n_heads=4,
            n_layers=2,
        ).to(device)
        model.zero_grad()
        outputs = model(batch)
        expected_heads = {
            "win_logit",
            "rem_waves",
            "next_survive_logit",
            "next_dmg",
            "next_gold",
        }
        self.assertEqual(set(outputs.keys()), expected_heads)
        for name in expected_heads:
            self.assertEqual(outputs[name].shape, (2,), name)
            self.assertTrue(torch.all(torch.isfinite(outputs[name])), f"non-finite {name}")

        composite = model.composite_value(outputs, 150.0)
        self.assertTrue(torch.all(torch.isfinite(composite)))
        loss = (
            outputs["win_logit"].mean()
            + outputs["rem_waves"].mean() / 20.0
            + outputs["next_survive_logit"].mean()
            + outputs["next_dmg"].mean()
            + outputs["next_gold"].mean() * 0.1
            + composite.mean()
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        grad_count = 0
        for param in model.parameters():
            if param.grad is not None:
                grad_count += 1
                self.assertTrue(
                    torch.all(torch.isfinite(param.grad)), "non-finite gradient detected"
                )
        self.assertGreater(grad_count, 0)
        # Each head must receive a gradient through the shared trunk.
        for head in (
            model.win_head,
            model.rem_waves_head,
            model.next_survive_head,
            model.next_dmg_head,
            model.next_gold_head,
        ):
            self.assertIsNotNone(head.weight.grad)
            self.assertTrue(torch.all(torch.isfinite(head.weight.grad)))


class TestCollectorPolicyMasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()

    def _random_state(self, rng: random.Random):
        char_ids = [
            "character_well_rounded",
            "character_brawler",
            "character_mage",
        ]
        stat_names = [
            "stat_max_hp",
            "stat_armor",
            "stat_dodge",
            "stat_speed",
            "stat_melee_damage",
            "stat_ranged_damage",
            "stat_elemental_damage",
            "stat_attack_speed",
            "stat_crit_chance",
            "stat_engineering",
            "stat_luck",
            "stat_harvesting",
            "stat_curse",
            "stat_lifesteal",
            "stat_hp_regen",
        ]
        stats = {name: rng.randint(-10, 80) for name in stat_names}
        weapons = []
        for i in range(rng.randint(0, 3)):
            wtype = rng.choice(["melee", "ranged", "elemental"])
            weapons.append(
                {
                    "my_id": f"weapon_test_{i + 1}",
                    "weapon_id": f"weapon_test_{i % 2}",
                    "tier": rng.randint(0, 3),
                    "type": wtype,
                    "sets": ["set_test"] if rng.random() < 0.5 else [],
                    "base_damage": float(rng.randint(5, 30)),
                    "cooldown": round(rng.uniform(0.3, 1.5), 2),
                    "range": float(rng.randint(60, 250)),
                    "scaling": [
                        [
                            rng.choice(
                                [
                                    "stat_melee_damage",
                                    "stat_ranged_damage",
                                    "stat_elemental_damage",
                                    "stat_engineering",
                                ]
                            ),
                            1.0,
                        ]
                    ],
                }
            )
        hextech = []
        for _ in range(rng.randint(0, 3)):
            aug = rng.choice(self.catalog.augments)
            hextech.append(
                {
                    "id": str(aug["id"]),
                    "tier": str(aug.get("tier", "gold")),
                    "stacks": rng.randint(1, 3),
                }
            )
        return {
            "character_id": rng.choice(char_ids),
            "wave": rng.randint(1, 20),
            "danger": rng.randint(0, 5),
            "gold": rng.randint(0, 200),
            "hp_cur": 30,
            "hp_max": 40,
            "stats": stats,
            "weapons": weapons,
            "weapon_slots": 6,
            "items": {},
            "hextech": hextech,
            "next_wave": {"wave": rng.randint(2, 20), "is_elite": False},
            "last_wave": {"damage_taken": 0.0, "hits_taken": 0, "gold_earned": 50},
        }

    def test_4_collector_policy_respects_masks(self):
        rng = random.Random(20261215)
        policy = CollectorPolicy(
            self.catalog,
            epsilon=0.35,
            temperature=1.0,
            target_chars=["character_well_rounded", "character_brawler", "character_mage"],
            target_danger=5,
            rng=random.Random(77),
        )
        aug_ids = [str(aug["id"]) for aug in self.catalog.augments]

        for _ in range(150):
            state = self._random_state(rng)

            # ---- decide_hextech masks ----
            n_offers = rng.randint(0, 4)
            offers = []
            for i in range(n_offers):
                offers.append(
                    {
                        "index": i,
                        "id": rng.choice(aug_ids),
                        "tier": rng.choice(["silver", "gold", "prismatic"]),
                        "can_reroll": rng.random() < 0.6,
                        "can_pick": rng.random() < 0.8,
                    }
                )
            rerolls_left = rng.randint(0, 3)
            res = policy.decide_hextech(
                {
                    "type": "decide_hextech",
                    "run_id": "stress",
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

            # ---- decide_shop masks ----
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
                    "effects": [
                        [rng.choice(list(STATS_KEYS_FOR_TEST)), float(rng.randint(-4, 8))]
                    ],
                }
                if is_weapon:
                    offer["weapon_id"] = f"weapon_test_{i}"
                    offer["type"] = rng.choice(["melee", "ranged", "elemental"])
                    offer["sets"] = ["set_test"]
                    offer["scaling"] = [[rng.choice(
                        ["stat_melee_damage", "stat_ranged_damage", "stat_elemental_damage", "stat_engineering"]
                    ), 1.0]]
                shop_offers.append(offer)
            can_reroll = rng.random() < 0.6
            reroll_price = rng.randint(0, 20)
            shop_req = {
                "type": "decide_shop",
                "run_id": "stress",
                "build_state": state,
                "reroll_price": reroll_price,
                "rerolls_used": rng.randint(0, 3),
                "can_reroll": can_reroll,
                "offers": shop_offers,
            }
            shop_res = policy.decide_shop(shop_req)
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

            # ---- decide_upgrade masks ----
            upgrade_offers = []
            for i in range(rng.randint(0, 4)):
                upgrade_offers.append(
                    {
                        "index": i,
                        "id": f"upgrade_test_{i}",
                        "tier": rng.randint(0, 3),
                        "advisor_score": round(rng.uniform(-2, 15), 1),
                        "can_pick": rng.random() < 0.85,
                        "effects": [
                            [rng.choice(list(STATS_KEYS_FOR_TEST)), float(rng.randint(1, 10))]
                        ],
                    }
                )
            up_can_reroll = rng.random() < 0.6
            up_price = rng.randint(0, 10)
            up_res = policy.decide_upgrade(
                {
                    "type": "decide_upgrade",
                    "run_id": "stress",
                    "build_state": state,
                    "reroll_price": up_price,
                    "can_reroll": up_can_reroll,
                    "offers": upgrade_offers,
                }
            )
            self.assertIn(up_res["action"], ("pick", "reroll"))
            if up_res["action"] == "reroll":
                self.assertTrue(up_can_reroll)
                self.assertGreaterEqual(state["gold"], up_price)
            else:
                pickable_up = {o["index"] for o in upgrade_offers if o.get("can_pick", True)}
                if pickable_up:
                    self.assertIn(up_res["index"], pickable_up)

            # ---- decide_crate ----
            crate_res = policy.decide_crate(
                {
                    "type": "decide_crate",
                    "run_id": "stress",
                    "build_state": state,
                    "item": {
                        "kind": "item",
                        "id": "item_test",
                        "tier": rng.randint(0, 3),
                        "recycle_gold": rng.randint(0, 30),
                        "advisor_score": round(rng.uniform(-2, 10), 1),
                        "effects": [
                            [rng.choice(list(STATS_KEYS_FOR_TEST)), float(rng.randint(-3, 8))]
                        ],
                    },
                }
            )
            self.assertIn(crate_res["action"], ("take", "recycle"))

            # ---- decide_menu sanity ----
            char_options = [
                {"index": 0, "id": "character_well_rounded"},
                {"index": 1, "id": "character_brawler"},
                {"index": 2, "id": "character_mage"},
            ]
            menu_res = policy.decide_menu({"type": "decide_menu", "kind": "character", "options": char_options})
            self.assertEqual(menu_res["action"], "pick")
            self.assertIn(menu_res["index"], {0, 1, 2})
            weapon_res = policy.decide_menu(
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
            diff_res = policy.decide_menu(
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


STATS_KEYS_FOR_TEST = (
    "stat_max_hp",
    "stat_hp_regen",
    "stat_lifesteal",
    "stat_damage",
    "stat_melee_damage",
    "stat_ranged_damage",
    "stat_elemental_damage",
    "stat_attack_speed",
    "stat_crit_chance",
    "stat_engineering",
    "stat_range",
    "stat_armor",
    "stat_dodge",
    "stat_speed",
    "stat_luck",
    "stat_harvesting",
    "stat_curse",
)


class TestHakimiMLServer(unittest.IsolatedAsyncioTestCase):
    async def test_5_async_tcp_roundtrip_and_episode_persistence(self):
        catalog = load_catalog()
        state = make_build_state(catalog)
        run_id = "phase0-test-run"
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
                epsilon=0.15,
                temperature=1.0,
                collect_combat=True,
                autoloop=True,
                data_dir=tmp,
                catalog=catalog,
            )
            await server.start()
            self.assertGreater(server.port, 0)
            reader, writer = await asyncio.open_connection("127.0.0.1", server.port)

            async def roundtrip(payload):
                writer.write((json.dumps(payload) + "\n").encode("utf-8"))
                await writer.drain()
                line = await asyncio.wait_for(reader.readline(), timeout=5.0)
                self.assertTrue(line)
                return json.loads(line.decode("utf-8"))

            try:
                r = await roundtrip(
                    {
                        "type": "hello",
                        "req_id": 1,
                        "protocol_version": 1,
                        "mod_version": "4.0.0",
                        "hextech_installed": True,
                    }
                )
                self.assertEqual(r["type"], "config")
                self.assertEqual(r["req_id"], 1)
                self.assertEqual(r["mode"], "collect")
                self.assertEqual(r["target_danger"], 5)
                self.assertTrue(r["collect_combat"])

                r = await roundtrip(
                    {
                        "type": "run_start",
                        "req_id": 2,
                        "run_id": run_id,
                        "character_id": "character_brawler",
                        "danger": 5,
                        "starting_weapon": "weapon_fist_1",
                        "hextech_installed": True,
                        "time_scale": 4.0,
                    }
                )
                self.assertEqual(r["type"], "ack")
                self.assertEqual(r["req_id"], 2)

                r = await roundtrip(
                    {
                        "type": "decide_menu",
                        "req_id": 3,
                        "kind": "character",
                        "options": [
                            {"index": 0, "id": "character_well_rounded"},
                            {"index": 1, "id": "character_brawler"},
                            {"index": 2, "id": "character_mage"},
                        ],
                    }
                )
                self.assertEqual(r["type"], "decision")
                self.assertEqual(r["req_id"], 3)
                self.assertEqual(r["action"], "pick")
                self.assertIn(r["index"], (0, 1, 2))

                aug_ids = [str(aug["id"]) for aug in catalog.augments[:3]]
                r = await roundtrip(
                    {
                        "type": "decide_hextech",
                        "req_id": 4,
                        "run_id": run_id,
                        "player_index": 0,
                        "build_state": state,
                        "tier": "gold",
                        "rerolls_left": 2,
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
                    }
                )
                self.assertEqual(r["type"], "decision")
                self.assertEqual(r["req_id"], 4)
                self.assertIn(r["action"], ("pick", "reroll"))
                self.assertIsInstance(r["index"], int)
                self.assertIsInstance(r["explore"], bool)
                self.assertTrue(math.isfinite(float(r["score"])))

                r = await roundtrip(
                    {
                        "type": "decide_shop",
                        "req_id": 5,
                        "run_id": run_id,
                        "player_index": 0,
                        "build_state": state,
                        "reroll_price": 6,
                        "rerolls_used": 1,
                        "can_reroll": True,
                        "offers": [
                            {
                                "index": 0,
                                "kind": "weapon",
                                "id": "weapon_fist_2",
                                "weapon_id": "weapon_fist",
                                "tier": 1,
                                "type": "melee",
                                "sets": ["set_unarmed"],
                                "price": 24,
                                "locked": False,
                                "can_buy": True,
                                "would_combine": True,
                                "advisor_score": 105.0,
                                "effects": [["stat_melee_damage", 1.0]],
                            },
                            {
                                "index": 1,
                                "kind": "item",
                                "id": "item_weird_food",
                                "tier": 0,
                                "price": 15,
                                "locked": False,
                                "can_buy": True,
                                "would_combine": False,
                                "advisor_score": 4.2,
                                "effects": [
                                    ["stat_consumable_heal", 2.0],
                                    ["stat_dodge", -2.0],
                                ],
                            },
                        ],
                    }
                )
                self.assertEqual(r["type"], "decision")
                self.assertEqual(r["req_id"], 5)
                self.assertIn(r["action"], ("buy", "lock", "reroll", "go"))
                self.assertIsInstance(r["index"], int)

                r = await roundtrip(
                    {
                        "type": "decide_upgrade",
                        "req_id": 6,
                        "run_id": run_id,
                        "player_index": 0,
                        "build_state": state,
                        "reroll_price": 3,
                        "can_reroll": True,
                        "offers": [
                            {
                                "index": 0,
                                "id": "upgrade_max_hp_2",
                                "tier": 1,
                                "advisor_score": 8.5,
                                "effects": [["stat_max_hp", 6.0]],
                            }
                        ],
                    }
                )
                self.assertEqual(r["type"], "decision")
                self.assertEqual(r["req_id"], 6)
                self.assertIn(r["action"], ("pick", "reroll"))
                self.assertIsInstance(r["index"], int)

                r = await roundtrip(
                    {
                        "type": "decide_crate",
                        "req_id": 7,
                        "run_id": run_id,
                        "player_index": 0,
                        "build_state": state,
                        "item": {
                            "kind": "item",
                            "id": "item_lumberjack_shirt",
                            "tier": 0,
                            "recycle_gold": 12,
                            "advisor_score": 5.0,
                            "effects": [],
                        },
                    }
                )
                self.assertEqual(r["type"], "decision")
                self.assertEqual(r["req_id"], 7)
                self.assertIn(r["action"], ("take", "recycle"))

                # Optional combat sampling buffer should flush on wave_end.
                r = await roundtrip(
                    {
                        "type": "combat_step",
                        "req_id": 8,
                        "run_id": run_id,
                        "wave": 3,
                        "sim_time": 1.25,
                        "global_ctx": [0.5] * 32,
                        "cand_feats": [[0.1] * 22 for _ in range(25)],
                        "arbiter_costs": [0.2] * 25,
                        "chosen_idx": 4,
                        "hp_cur": 30.0,
                        "hp_max": 34.0,
                    }
                )
                self.assertEqual(r["type"], "ack")
                self.assertEqual(r["req_id"], 8)

                r = await roundtrip(
                    {
                        "type": "wave_end",
                        "req_id": 9,
                        "run_id": run_id,
                        "wave": 3,
                        "result": "ok",
                        "damage_taken": 12.0,
                        "hits_taken": 2,
                        "death_time": -1.0,
                        "gold_before": 15,
                        "gold_after": 118,
                        "gold_earned": 103,
                        "wall_sec": 7.6,
                        "sim_sec": 30.0,
                        "phys_ticks": 1800,
                        "effective_speedup": 3.95,
                        "phys_fps": 60.0,
                        "build_state": state,
                    }
                )
                self.assertEqual(r["type"], "ack")
                self.assertEqual(r["req_id"], 9)

                r = await roundtrip(
                    {
                        "type": "run_end",
                        "req_id": 10,
                        "run_id": run_id,
                        "won": False,
                        "final_wave": 14,
                        "character_id": "character_brawler",
                        "danger": 5,
                        "total_wall_sec": 142.3,
                        "total_sim_sec": 560.0,
                        "avg_speedup": 3.94,
                        "final_build_state": state,
                    }
                )
                self.assertEqual(r["type"], "ack")
                self.assertEqual(r["req_id"], 10)
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass
                await server.stop()

            # Verify episode trajectory persistence.
            episode_path = Path(tmp) / "episodes" / f"{run_id}.jsonl"
            self.assertTrue(episode_path.exists(), f"missing episode log {episode_path}")
            records = [
                json.loads(line)
                for line in episode_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            event_types = [rec.get("type") for rec in records]
            for needed in (
                "run_start",
                "decide_hextech",
                "decide_shop",
                "decide_upgrade",
                "decide_crate",
                "wave_end",
                "run_end",
            ):
                self.assertIn(needed, event_types)
            decide_records = [rec for rec in records if str(rec.get("type", "")).startswith("decide_")]
            self.assertGreaterEqual(len(decide_records), 4)
            for rec in decide_records:
                self.assertIn("build_state", rec)
                self.assertIn("response", rec)
            wave_records = [rec for rec in records if rec.get("type") == "wave_end"]
            self.assertEqual(len(wave_records), 1)
            self.assertEqual(wave_records[0]["wave"], 3)
            self.assertIn("build_state", wave_records[0])

            # Combat buffer flushed to npz.
            npz_path = Path(tmp) / "combat" / f"{run_id}_w3.npz"
            self.assertTrue(npz_path.exists(), f"missing combat npz {npz_path}")
            with np.load(npz_path, allow_pickle=True) as data:
                self.assertIn("global_ctx", data.files)
                self.assertIn("chosen_idx", data.files)
                self.assertEqual(data["chosen_idx"].tolist(), [4])
                self.assertEqual(data["sim_time"].shape, (1,))


if __name__ == "__main__":
    unittest.main()
