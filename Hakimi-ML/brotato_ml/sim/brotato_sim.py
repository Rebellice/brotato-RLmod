"""Fast in-memory Brotato + Hextech economy simulator paired with CombatWorldModel.

Emits canonical Hakimi-ML JSONL trajectories so ``load_rl_transitions`` and
``train_rl.py`` consume simulated Dyna runs identically to real game runs.
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from ..catalog import HextechCatalog, load_catalog
from ..features import encode_build_state
from ..models.world_model import CombatWorldModel, stack_wave_samples_to_device
from ..wave_data import (
    WaveProfileTable,
    encode_wave_matchup_features,
    expected_wave_gold_ceiling,
    load_wave_profiles,
)

DEFAULT_ECONOMY_DB = Path(__file__).resolve().parent.parent.parent / "data" / "economy_db.json"
DEFAULT_CHARS = ("character_well_rounded", "character_brawler", "character_mage")
HEXTECH_SHOP_WAVES = (5, 10, 15)

# Exact ItemService._tiers_data from Brotato.pck:
# (min_wave, base_chance, wave_bonus_chance, max_chance) for Tier 0..3.
_TIERS_DATA: tuple[tuple[int, float, float, float], ...] = (
    (0, 1.0, 0.0, 1.0),
    (0, 0.0, 0.06, 0.60),
    (2, 0.0, 0.02, 0.25),
    (6, 0.0, 0.0023, 0.08),
)

# ItemService shop/affinity constants from Brotato.pck.
_CHANCE_WEAPON = 0.35
_CHANCE_SAME_WEAPON = 0.23
_CHANCE_SAME_WEAPON_SET = 0.35
_MAX_WAVE_TWO_WEAPONS_GUARANTEED = 2
_MAX_WAVE_ONE_WEAPON_GUARANTEED = 5
_BONUS_CHANCE_SAME_WEAPON_SET = 0.20
_BONUS_CHANCE_SAME_WEAPON = 0.07
_CHANCE_SAME_WEAPON_PER_UNIQUE = 0.02
_CHANCE_SAME_WEAPON_SET_PER_UNIQUE = 0.01
_MAX_UNIQUE_WEAPONS_FOR_BONUS = 6

# Mapping from economy_db.json effect keys to canonical build_state stat keys.
# Note: weapon_blowgun's "stat_all" is enemy_percent_damage_taken (debuff), NOT player stats.
_STAT_KEY_ALIASES: dict[str, str] = {
    "stat_percent_damage": "stat_damage",
    "stat_hp_regeneration": "stat_hp_regen",
}

# Empirically calibrated ratio converting wave_profiles total consumables -> item crates.
_CRATE_DROP_FACTOR = 0.09


class EconomyDB:
    """In-memory lookup for Brotato weapons, items, upgrades, characters, and sets."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.sets: dict[str, dict[str, Any]] = dict(payload.get("sets", {}))
        self.weapons: dict[str, dict[str, Any]] = dict(payload.get("weapons", {}))
        self.items: dict[str, dict[str, Any]] = dict(payload.get("items", {}))
        self.upgrades: dict[str, dict[str, Any]] = dict(payload.get("upgrades", {}))
        self.characters: dict[str, dict[str, Any]] = dict(payload.get("characters", {}))

        # Index shop-eligible non-cursed pools by tier (0..3).
        self.weapons_by_tier: dict[int, list[dict[str, Any]]] = {t: [] for t in range(4)}
        for w in self.weapons.values():
            if w.get("is_cursed") or w.get("is_meca") or w.get("is_mutant"):
                continue
            t = int(w.get("tier", 0))
            if 0 <= t <= 3:
                self.weapons_by_tier[t].append(w)

        self.items_by_tier: dict[int, list[dict[str, Any]]] = {t: [] for t in range(4)}
        for it in self.items.values():
            if it.get("is_cursed"):
                continue
            t = int(it.get("tier", 0))
            if 0 <= t <= 3:
                self.items_by_tier[t].append(it)

        self.upgrades_by_tier: dict[int, list[dict[str, Any]]] = {t: [] for t in range(4)}
        for up in self.upgrades.values():
            t = int(up.get("tier", 0))
            if 0 <= t <= 3:
                self.upgrades_by_tier[t].append(up)


@lru_cache(maxsize=4)
def load_economy_db(path: str | Path | None = None) -> EconomyDB:
    target = Path(path) if path is not None else DEFAULT_ECONOMY_DB
    if not target.exists():
        raise FileNotFoundError(f"Economy DB not found at {target}; run scripts/build_economy_db.py")
    return EconomyDB(json.loads(target.read_text(encoding="utf-8")))


class WorldModelCombatOracle:
    """Batched 5-ensemble physics-informed CombatWorldModel combat resolver."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str = "auto",
    ) -> None:
        if str(device).lower() == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(device)
            self.device = torch.device("cpu") if (dev.type == "cuda" and not torch.cuda.is_available()) else dev

        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        kw = dict(ckpt["model_kwargs"])
        state_dicts = ckpt.get("ensemble_state_dicts")
        if not state_dicts:
            state_dicts = [ckpt["model_state_dict"]]
        self.models: list[CombatWorldModel] = []
        for sd in state_dicts:
            m = CombatWorldModel(**kw)
            m.load_state_dict(sd)
            m.to(self.device)
            m.eval()
            self.models.append(m)

    def predict_batch(
        self,
        pre_states: Sequence[Mapping[str, Any]],
        waves: Sequence[int],
        danger: int,
        catalog: HextechCatalog,
        profiles: WaveProfileTable,
    ) -> dict[str, np.ndarray]:
        n = len(pre_states)
        if n == 0:
            empty = np.zeros((0,), dtype=np.float32)
            return {"p_mean": empty, "p_std": empty, "gold_mean": empty, "dmg_mean": empty, "hits_mean": empty}
        packed = []
        for st, w in zip(pre_states, waves):
            packed.append(
                {
                    "build_feats": encode_build_state(st, catalog),
                    "wave_physics": encode_wave_matchup_features(
                        st, profiles, target_wave=int(w), target_danger=int(danger)
                    ),
                    "gold_ceiling": np.float32(
                        expected_wave_gold_ceiling(
                            st, profiles, target_wave=int(w), target_danger=int(danger)
                        )
                    ),
                    "survived": np.float32(1.0),
                    "gold_earned": np.float32(0.0),
                    "damage_taken": np.float32(0.0),
                    "hits_taken": np.float32(0.0),
                }
            )
        batch = stack_wave_samples_to_device(packed, self.device)
        ps, gs, ds, hs = [], [], [], []
        with torch.no_grad():
            for m in self.models:
                out = m(batch)
                ps.append(out["survive_prob"].detach().cpu().numpy())
                gs.append(out["gold_pred"].detach().cpu().numpy())
                ds.append(out["dmg_pred"].detach().cpu().numpy())
                hs.append(np.expm1(np.clip(out["hits_log_pred"].detach().cpu().numpy(), 0.0, 6.0)))
        p_st = np.stack(ps, axis=0)
        return {
            "p_mean": p_st.mean(axis=0).astype(np.float32),
            "p_std": p_st.std(axis=0).astype(np.float32),
            "gold_mean": np.stack(gs, axis=0).mean(axis=0).astype(np.float32),
            "dmg_mean": np.stack(ds, axis=0).mean(axis=0).astype(np.float32),
            "hits_mean": np.stack(hs, axis=0).mean(axis=0).astype(np.float32),
        }


def _sample_tier(rng: random.Random, wave: int, luck: float, min_tier: int = 0) -> int:
    """Exact ItemService.get_tier_from_wave(wave, luck) from Brotato.pck."""
    rand = rng.random()
    luck_f = float(luck) / 100.0
    tier = 0
    for i in range(len(_TIERS_DATA) - 1, -1, -1):
        min_wave, base_chance, wave_bonus, max_chance = _TIERS_DATA[i]
        wave_base_chance = max(0.0, ((float(wave) - 1.0) - float(min_wave)) * float(wave_bonus))
        if luck_f >= 0.0:
            wave_chance = wave_base_chance * (1.0 + luck_f)
        else:
            wave_chance = wave_base_chance / (1.0 + abs(luck_f))
        chance = float(base_chance) + wave_chance
        if rand <= min(chance, float(max_chance)):
            tier = i
            break
    return max(int(min_tier), min(3, tier))


def _shop_price(base_value: int, wave: int, inflation_pct: float, price_stat: float) -> int:
    """Exact ItemService.get_value(wave, base_value, ...) from Brotato.pck."""
    base_inflation = (1.0 + float(inflation_pct) / 100.0) / 10.0
    price_factor = max(0.25, 1.0 + float(price_stat) / 100.0)
    raw = (float(base_value) + float(wave) + float(base_value) * float(wave) * base_inflation) * price_factor
    return max(1, int(raw))


def _reroll_price(wave: int, reroll_count: int) -> int:
    """Exact ItemService.get_reroll_price(wave, reroll_count) from Brotato.pck."""
    delta = max(1, int(0.4 * float(wave)))
    normal_price = int(float(wave) * 0.75) + delta + delta * int(reroll_count)
    return max(1, normal_price)


def _recycle_value(base_value: int, wave: int, inflation_pct: float, price_stat: float) -> int:
    """Exact ItemService.get_recycling_value(wave, from_value, ...) from Brotato.pck."""
    if int(base_value) == 1:
        return 1
    shop_val = _shop_price(base_value, wave, inflation_pct, price_stat)
    return min(shop_val, max(1, int(shop_val * 0.25)))


def _sample_poisson(rng: random.Random, lam: float, max_val: int = 3) -> int:
    """Exact Knuth Poisson sampler capped at ``max_val``."""
    if lam <= 0.0:
        return 0
    l_thresh = math.exp(-lam)
    k = 0
    p = 1.0
    while p > l_thresh and k < max_val:
        k += 1
        p *= rng.random()
    return k - 1 if p <= l_thresh else max_val


class BrotatoSimEnv:
    """Single-run exact Brotato + Hextech economy state machine."""

    def __init__(
        self,
        *,
        run_id: str,
        character_id: str,
        danger: int,
        db: EconomyDB,
        catalog: HextechCatalog,
        profiles: WaveProfileTable,
        rng: random.Random,
        max_wave: int = 20,
    ) -> None:
        self.run_id = str(run_id)
        self.character_id = str(character_id)
        self.danger = int(danger)
        self.db = db
        self.catalog = catalog
        self.profiles = profiles
        self.rng = rng
        self.max_wave = max(1, min(20, int(max_wave)))

        char_info = db.characters.get(character_id, {})
        self.weapon_slots = int(char_info.get("weapon_slots", 6))
        self.banned_items = set(char_info.get("banned_items", []))
        self.inflation_pct = 10.0 if danger >= 6 else 0.0

        self.wave = 1
        self.gold = 30
        self.level = 0
        self.xp = 0.0
        self.pending_level_ups: list[int] = []
        self.pending_crates = 0
        self.done = False
        self.won = False
        self.truncated = False
        self.req_id = 0

        self.base_stats: dict[str, float] = {
            "stat_max_hp": 10.0,
            "stat_hp_regen": 0.0,
            "stat_lifesteal": 0.0,
            "stat_damage": 0.0,
            "stat_melee_damage": 0.0,
            "stat_ranged_damage": 0.0,
            "stat_elemental_damage": 0.0,
            "stat_attack_speed": 0.0,
            "stat_crit_chance": 0.0,
            "stat_engineering": 0.0,
            "stat_range": 0.0,
            "stat_armor": 0.0,
            "stat_dodge": 0.0,
            "stat_speed": 0.0,
            "stat_luck": 0.0,
            "stat_harvesting": 0.0,
            "stat_xp_gain": 0.0,
            "stat_pickup_range": 0.0,
            "stat_items_price": 0.0,
            "stat_curse": 0.0,
        }
        for k, v in char_info.get("effects", []):
            if k in self.base_stats:
                self.base_stats[k] += float(v)

        self.weapons: list[dict[str, Any]] = []
        self.items: Counter[str] = Counter()
        self.hextech: list[dict[str, Any]] = []
        self.locked_offers: list[dict[str, Any]] = []
        self.last_wave_info: dict[str, float] = {"damage_taken": 0.0, "hits_taken": 0.0, "gold_earned": 0.0}
        self.records: list[dict[str, Any]] = []
        self.pre_wave_state: dict[str, Any] = {}
        self.starting_weapon: str = ""

    def _next_req(self) -> int:
        self.req_id += 1
        return self.req_id

    def _apply_effects(self, effects: Sequence[Sequence[Any]]) -> None:
        for pair in effects:
            if len(pair) >= 2:
                raw_k, v = str(pair[0]), float(pair[1])
                if raw_k == "stat_all":
                    # weapon_blowgun's stat_all is enemy_percent_damage_taken (debuff).
                    continue
                k = _STAT_KEY_ALIASES.get(raw_k, raw_k)
                if k in self.base_stats:
                    self.base_stats[k] += v

    def _effective_stats(self) -> dict[str, float]:
        eff = dict(self.base_stats)
        set_counts: Counter[str] = Counter()
        for w in self.weapons:
            for s in w.get("sets", []):
                set_counts[s] += 1
        for sid, cnt in set_counts.items():
            if cnt < 2:
                continue
            s_info = self.db.sets.get(sid)
            if not s_info:
                continue
            bmap = s_info.get("bonuses", {})
            key = str(min(6, cnt))
            for k, v in bmap.get(key, []):
                if k in eff:
                    eff[k] += float(v)
        return eff

    def build_state(self, *, state_wave: int | None = None, next_wave: int | None = None) -> dict[str, Any]:
        stats = self._effective_stats()
        sw = int(state_wave if state_wave is not None else self.wave)
        nw = int(next_wave if next_wave is not None else self.wave)
        prof = self.profiles.get(self.danger, nw)
        hp_max = max(1, int(round(stats.get("stat_max_hp", 10.0))))
        return {
            "character_id": self.character_id,
            "wave": sw,
            "danger": int(self.danger),
            "gold": int(self.gold),
            "hp_cur": hp_max,
            "hp_max": hp_max,
            "stats": {k: round(v, 2) for k, v in stats.items()},
            "weapons": [copy.deepcopy(w) for w in self.weapons],
            "weapon_slots": int(self.weapon_slots),
            "items": dict(self.items),
            "hextech": [copy.deepcopy(h) for h in self.hextech],
            "next_wave": {
                "wave": nw,
                "is_boss": bool(prof.get("has_boss", False)),
                "is_elite": nw in (11, 12, 14, 15, 17, 18),
                "is_horde": float(prof.get("expected_enemy_count", 0.0)) >= 180.0,
            },
            "last_wave": dict(self.last_wave_info),
        }

    def _make_weapon_instance(self, my_id: str) -> dict[str, Any]:
        w = self.db.weapons[my_id]
        return {
            "my_id": w["id"],
            "weapon_id": w["weapon_id"],
            "tier": int(w["tier"]),
            "type": w["type"],
            "sets": list(w.get("sets", [])),
            "base_damage": float(w["base_damage"]),
            "cooldown": float(w["cooldown"]),
            "range": float(w["range"]),
            "scaling": copy.deepcopy(w.get("scaling", [])),
            "effects": copy.deepcopy(w.get("effects", [])),
        }

    def _add_weapon_or_combine(self, my_id: str) -> bool:
        wdef = self.db.weapons.get(my_id)
        if not wdef:
            return False
        upg = str(wdef.get("upgrades_into", "") or "")
        if len(self.weapons) < self.weapon_slots:
            self.weapons.append(self._make_weapon_instance(my_id))
            self._apply_effects(wdef.get("effects", []))
            return True
        if upg:
            for idx, held in enumerate(self.weapons):
                if held["my_id"] == my_id:
                    self.weapons[idx] = self._make_weapon_instance(upg)
                    self._apply_effects(self.db.weapons[upg].get("effects", []))
                    return True
        return False

    def _would_combine(self, my_id: str) -> bool:
        wdef = self.db.weapons.get(my_id)
        if not wdef or not wdef.get("upgrades_into"):
            return False
        return any(h["my_id"] == my_id for h in self.weapons)

    def _can_buy_weapon(self, my_id: str) -> bool:
        if len(self.weapons) < self.weapon_slots:
            return True
        return self._would_combine(my_id)

    def choose_starting_weapon(self, policy: Any) -> None:
        cinfo = self.db.characters.get(self.character_id, {})
        sw_ids = [wid for wid in cinfo.get("starting_weapons", []) if wid in self.db.weapons]
        if not sw_ids:
            sw_ids = [w["id"] for w in self.db.weapons_by_tier[0][:8]]
        options = []
        for idx, wid in enumerate(sw_ids[:8]):
            wd = self.db.weapons[wid]
            options.append(
                {
                    "index": idx,
                    "id": wid,
                    "weapon_id": wd["weapon_id"],
                    "tier": int(wd["tier"]),
                    "type": wd["type"],
                    "sets": list(wd.get("sets", [])),
                    "base_damage": float(wd["base_damage"]),
                    "cooldown": float(wd["cooldown"]),
                    "range": float(wd["range"]),
                    "scaling": copy.deepcopy(wd.get("scaling", [])),
                }
            )
        req = {
            "type": "decide_menu",
            "kind": "weapon",
            "character_id": self.character_id,
            "options": options,
            "run_id": self.run_id,
        }
        resp = policy.decide_menu(req)
        picked = int(resp.get("index", 0))
        picked = max(0, min(len(options) - 1, picked))
        chosen_id = options[picked]["id"]
        self.starting_weapon = chosen_id
        self._add_weapon_or_combine(chosen_id)
        self.records.append(
            {
                "type": "decide_menu",
                "event": "decide_menu",
                "req_id": self._next_req(),
                "run_id": self.run_id,
                "kind": "weapon",
                "build_state": None,
                "request": req,
                "response": resp,
            }
        )
        self.records.append(
            {
                "type": "run_start",
                "event": "run_start",
                "req_id": self._next_req(),
                "run_id": self.run_id,
                "character_id": self.character_id,
                "danger": self.danger,
                "starting_weapon": chosen_id,
                "hextech_installed": True,
                "simulated": True,
                "time_scale": 0.0,
            }
        )

    def _run_hextech(self, policy: Any, *, state_wave: int | None = None, next_wave: int | None = None) -> None:
        held_ids = {h["id"] for h in self.hextech}
        tier = "gold" if self.wave in (5, 15) else "prismatic"
        pool = [
            a for a in self.catalog.augments
            if str(a.get("tier", "gold")).lower() == tier and str(a.get("id", "")) not in held_ids
        ]
        if len(pool) < 3:
            pool = [a for a in self.catalog.augments if str(a.get("id", "")) not in held_ids]
        if not pool:
            return
        drawn = self.rng.sample(pool, k=min(3, len(pool)))
        discarded: set[str] = set()
        rerolls_left = 9
        for _step in range(12):
            bs = self.build_state(state_wave=state_wave, next_wave=next_wave if next_wave is not None else self.wave)
            offers = [
                {
                    "index": i,
                    "id": str(a.get("id", "")),
                    "tier": str(a.get("tier", tier)).lower(),
                    "can_pick": True,
                    "can_reroll": rerolls_left > 0,
                }
                for i, a in enumerate(drawn)
            ]
            req = {
                "type": "decide_hextech",
                "req_id": self._next_req(),
                "run_id": self.run_id,
                "build_state": bs,
                "tier": tier,
                "rerolls_left": rerolls_left,
                "offers": offers,
            }
            resp = policy.decide_hextech(req)
            self.records.append(
                {
                    "type": "decide_hextech",
                    "event": "decide_hextech",
                    "req_id": req["req_id"],
                    "run_id": self.run_id,
                    "build_state": bs,
                    "request": req,
                    "response": resp,
                    "action": resp.get("action"),
                    "index": resp.get("index"),
                }
            )
            act = str(resp.get("action", "pick"))
            idx = int(resp.get("index", 0))
            if act == "reroll" and rerolls_left > 0 and 0 <= idx < len(drawn):
                rerolls_left -= 1
                discarded.add(str(drawn[idx].get("id", "")))
                cur_ids = {str(x.get("id", "")) for x in drawn}
                repl_pool = [a for a in pool if str(a.get("id", "")) not in cur_ids and str(a.get("id", "")) not in discarded]
                if repl_pool:
                    drawn[idx] = self.rng.choice(repl_pool)
                continue
            pick_idx = max(0, min(len(drawn) - 1, idx if idx >= 0 else 0))
            chosen_aug = drawn[pick_idx]
            self.hextech.append(
                {"id": str(chosen_aug.get("id", "")), "tier": str(chosen_aug.get("tier", tier)).lower(), "stacks": 1}
            )
            return

    def _run_upgrades(self, policy: Any, *, shop_wave: int) -> None:
        while self.pending_level_ups:
            lvl = self.pending_level_ups.pop(0)
            stats = self._effective_stats()
            luck = stats.get("stat_luck", 0.0)
            rerolls_used = 0
            old_ids: set[str] = set()
            for _step in range(4):
                # Exact ItemService.get_upgrade_data(level) tier milestones.
                chosen_ups: list[dict[str, Any]] = []
                used_families: set[str] = set()
                for _slot in range(4):
                    if lvl == 5:
                        tier = 1
                    elif lvl in (10, 15, 20):
                        tier = 2
                    elif lvl > 0 and lvl % 5 == 0:
                        tier = 3
                    else:
                        tier = _sample_tier(self.rng, lvl, luck)
                    pool = self.db.upgrades_by_tier[tier] or self.db.upgrades_by_tier[0]
                    if not pool:
                        continue
                    picked_u = self.rng.choice(pool)
                    for _try in range(50):
                        uid = str(picked_u["id"])
                        ufam = str(picked_u.get("upgrade_id") or uid.rsplit("_", 1)[0])
                        if ufam not in used_families and uid not in old_ids:
                            break
                        picked_u = self.rng.choice(pool)
                    uid = str(picked_u["id"])
                    ufam = str(picked_u.get("upgrade_id") or uid.rsplit("_", 1)[0])
                    used_families.add(ufam)
                    chosen_ups.append(picked_u)
                if not chosen_ups:
                    break
                offers = [
                    {
                        "index": i,
                        "id": u["id"],
                        "tier": int(u["tier"]),
                        "can_pick": True,
                        "effects": copy.deepcopy(u.get("effects", [])),
                    }
                    for i, u in enumerate(chosen_ups)
                ]
                reroll_price = _reroll_price(shop_wave, rerolls_used)
                bs = self.build_state(state_wave=shop_wave, next_wave=self.wave)
                req = {
                    "type": "decide_upgrade",
                    "req_id": self._next_req(),
                    "run_id": self.run_id,
                    "build_state": bs,
                    "reroll_price": reroll_price,
                    "can_reroll": self.gold >= reroll_price and rerolls_used < 3,
                    "offers": offers,
                }
                resp = policy.decide_upgrade(req)
                self.records.append(
                    {
                        "type": "decide_upgrade",
                        "event": "decide_upgrade",
                        "req_id": req["req_id"],
                        "run_id": self.run_id,
                        "build_state": bs,
                        "request": req,
                        "response": resp,
                        "action": resp.get("action"),
                        "index": resp.get("index"),
                    }
                )
                act = str(resp.get("action", "pick"))
                if act == "reroll" and req["can_reroll"]:
                    self.gold -= reroll_price
                    rerolls_used += 1
                    old_ids.update(str(u["id"]) for u in chosen_ups)
                    continue
                idx = max(0, min(len(offers) - 1, int(resp.get("index", 0))))
                self._apply_effects(offers[idx]["effects"])
                break

    def _run_crates(self, policy: Any, *, shop_wave: int) -> None:
        stats = self._effective_stats()
        luck = stats.get("stat_luck", 0.0)
        price_stat = stats.get("stat_items_price", 0.0)
        while self.pending_crates > 0:
            self.pending_crates -= 1
            tier = _sample_tier(self.rng, shop_wave, luck)
            pool = [
                it for it in (self.db.items_by_tier[tier] or self.db.items_by_tier[0])
                if it["id"] not in self.banned_items
                and (it["max_nb"] < 0 or self.items[it["id"]] < it["max_nb"])
            ]
            if not pool:
                continue
            it = self.rng.choice(pool)
            recycle_gold = _recycle_value(it["price"], shop_wave, self.inflation_pct, price_stat)
            bs = self.build_state(state_wave=shop_wave, next_wave=self.wave)
            item_dict = {
                "kind": "item",
                "id": it["id"],
                "tier": int(it["tier"]),
                "recycle_gold": recycle_gold,
                "effects": copy.deepcopy(it.get("effects", [])),
            }
            req = {
                "type": "decide_crate",
                "req_id": self._next_req(),
                "run_id": self.run_id,
                "build_state": bs,
                "item": item_dict,
            }
            resp = policy.decide_crate(req)
            self.records.append(
                {
                    "type": "decide_crate",
                    "event": "decide_crate",
                    "req_id": req["req_id"],
                    "run_id": self.run_id,
                    "build_state": bs,
                    "request": req,
                    "response": resp,
                    "action": resp.get("action"),
                }
            )
            if str(resp.get("action", "take")) == "take":
                self.items[it["id"]] += 1
                self._apply_effects(it.get("effects", []))
            else:
                self.gold += recycle_gold

    def _roll_shop_offers(
        self,
        count: int,
        *,
        shop_wave: int,
        locked_weapon_count: int = 0,
    ) -> list[dict[str, Any]]:
        """Exact ItemService.get_player_shop_items & affinity rules from Brotato.pck."""
        stats = self._effective_stats()
        luck = stats.get("stat_luck", 0.0)
        price_stat = stats.get("stat_items_price", 0.0)
        held_wids = {w["weapon_id"] for w in self.weapons}
        held_sets = {s for w in self.weapons for s in w.get("sets", [])}
        nb_unique = min(len(held_wids), _MAX_UNIQUE_WEAPONS_FOR_BONUS)
        bonus_set = max(0.0, (_MAX_WAVE_ONE_WEAPON_GUARANTEED + 1 - shop_wave) * (_BONUS_CHANCE_SAME_WEAPON_SET / _MAX_WAVE_ONE_WEAPON_GUARANTEED))
        chance_same_set = _CHANCE_SAME_WEAPON_SET + bonus_set + nb_unique * _CHANCE_SAME_WEAPON_SET_PER_UNIQUE
        bonus_wep = max(0.0, (_MAX_WAVE_ONE_WEAPON_GUARANTEED + 1 - shop_wave) * (_BONUS_CHANCE_SAME_WEAPON / _MAX_WAVE_ONE_WEAPON_GUARANTEED))
        chance_same_wep = _CHANCE_SAME_WEAPON + bonus_wep + nb_unique * _CHANCE_SAME_WEAPON_PER_UNIQUE

        if shop_wave <= _MAX_WAVE_TWO_WEAPONS_GUARANTEED:
            nb_guaranteed = 2
        elif shop_wave <= _MAX_WAVE_ONE_WEAPON_GUARANTEED:
            nb_guaranteed = 1
        else:
            nb_guaranteed = 0

        offers: list[dict[str, Any]] = []
        used_ids: set[str] = set()
        nb_weapons_added = 0

        for _slot in range(count):
            if self.weapon_slots <= 0:
                is_weapon = False
            elif shop_wave <= _MAX_WAVE_TWO_WEAPONS_GUARANTEED:
                is_weapon = (nb_weapons_added + int(locked_weapon_count)) < nb_guaranteed
            else:
                is_weapon = (
                    (self.rng.random() < _CHANCE_WEAPON)
                    or ((nb_weapons_added + int(locked_weapon_count)) < nb_guaranteed)
                )

            tier = _sample_tier(self.rng, shop_wave, luck)
            if is_weapon:
                pool = self.db.weapons_by_tier[tier] or self.db.weapons_by_tier[0]
                if not pool:
                    is_weapon = False
                else:
                    nb_weapons_added += 1
                    rand_wanted = self.rng.random()
                    if held_wids and rand_wanted < chance_same_wep:
                        fam = [w for w in pool if w["weapon_id"] in held_wids]
                        if fam:
                            pool = fam
                    elif held_sets and rand_wanted < chance_same_set:
                        set_m = [
                            w for w in pool
                            if w["weapon_id"] not in held_wids and any(s in held_sets for s in w.get("sets", []))
                        ]
                        if set_m:
                            pool = set_m
                    w = self.rng.choice(pool)
                    price = _shop_price(w["price"], shop_wave, self.inflation_pct, price_stat)
                    offers.append(
                        {
                            "kind": "weapon",
                            "id": w["id"],
                            "weapon_id": w["weapon_id"],
                            "tier": int(w["tier"]),
                            "type": w["type"],
                            "sets": list(w.get("sets", [])),
                            "base_damage": float(w["base_damage"]),
                            "cooldown": float(w["cooldown"]),
                            "range": float(w["range"]),
                            "scaling": copy.deepcopy(w.get("scaling", [])),
                            "effects": copy.deepcopy(w.get("effects", [])),
                            "price": price,
                            "locked": False,
                        }
                    )
                    continue
            pool_it = [
                it for it in (self.db.items_by_tier[tier] or self.db.items_by_tier[0])
                if it["id"] not in self.banned_items
                and it["id"] not in used_ids
                and (it["max_nb"] < 0 or self.items[it["id"]] < it["max_nb"])
            ]
            if not pool_it:
                continue
            it = self.rng.choice(pool_it)
            used_ids.add(it["id"])
            price = _shop_price(it["price"], shop_wave, self.inflation_pct, price_stat)
            offers.append(
                {
                    "kind": "item",
                    "id": it["id"],
                    "tier": int(it["tier"]),
                    "price": price,
                    "locked": False,
                    "effects": copy.deepcopy(it.get("effects", [])),
                }
            )
        return offers

    def _run_shop(self, policy: Any, *, shop_wave: int) -> None:
        # Preserve locked offers from previous wave, roll remaining slots up to 4.
        offers = [copy.deepcopy(o) for o in self.locked_offers[:4]]
        self.locked_offers = []
        if len(offers) < 4:
            locked_weps = sum(1 for o in offers if o.get("kind") == "weapon")
            offers.extend(
                self._roll_shop_offers(
                    4 - len(offers), shop_wave=shop_wave, locked_weapon_count=locked_weps
                )
            )
        rerolls_used = 0

        for _step in range(24):
            reroll_price = _reroll_price(shop_wave, rerolls_used)
            locked_cnt = sum(1 for o in offers if o.get("locked"))
            formatted: list[dict[str, Any]] = []
            for idx, o in enumerate(offers):
                od = copy.deepcopy(o)
                od["index"] = idx
                if od["kind"] == "weapon":
                    od["would_combine"] = self._would_combine(od["id"])
                    od["can_buy"] = self.gold >= od["price"] and self._can_buy_weapon(od["id"])
                else:
                    od["would_combine"] = False
                    od["can_buy"] = self.gold >= od["price"]
                formatted.append(od)
            bs = self.build_state(state_wave=shop_wave, next_wave=self.wave)
            req = {
                "type": "decide_shop",
                "req_id": self._next_req(),
                "run_id": self.run_id,
                "build_state": bs,
                "reroll_price": reroll_price,
                "rerolls_used": rerolls_used,
                "can_reroll": (self.gold >= reroll_price) and (locked_cnt < 4),
                "offers": formatted,
            }
            resp = policy.decide_shop(req)
            self.records.append(
                {
                    "type": "decide_shop",
                    "event": "decide_shop",
                    "req_id": req["req_id"],
                    "run_id": self.run_id,
                    "build_state": bs,
                    "request": req,
                    "response": resp,
                    "action": resp.get("action"),
                    "index": resp.get("index"),
                }
            )
            act = str(resp.get("action", "go"))
            idx = int(resp.get("index", -1))
            if act == "go":
                break
            if act == "buy" and 0 <= idx < len(offers):
                o = offers[idx]
                if self.gold >= o["price"]:
                    if o["kind"] == "weapon":
                        if self._add_weapon_or_combine(o["id"]):
                            self.gold -= int(o["price"])
                            offers.pop(idx)
                            continue
                    else:
                        self.gold -= int(o["price"])
                        self.items[o["id"]] += 1
                        self._apply_effects(o.get("effects", []))
                        offers.pop(idx)
                        continue
                break
            if act == "lock" and 0 <= idx < len(offers):
                if not offers[idx].get("locked"):
                    offers[idx]["locked"] = True
                    continue
                break
            if act == "reroll" and self.gold >= reroll_price and locked_cnt < 4:
                self.gold -= reroll_price
                rerolls_used += 1
                kept = [o for o in offers if o.get("locked")]
                locked_weps = sum(1 for o in kept if o.get("kind") == "weapon")
                needed = max(0, 4 - len(kept))
                offers = kept + self._roll_shop_offers(
                    needed, shop_wave=shop_wave, locked_weapon_count=locked_weps
                )
                continue
            break

        self.locked_offers = [o for o in offers if o.get("locked")]
        self.pre_wave_state = self.build_state(state_wave=shop_wave, next_wave=self.wave)

    def prepare_for_wave(self, policy: Any) -> dict[str, Any]:
        if self.wave == 1 and not self.starting_weapon:
            self.choose_starting_weapon(policy)
        if self.wave == 1:
            self._run_hextech(policy, state_wave=1, next_wave=1)
            self.pre_wave_state = self.build_state(state_wave=1, next_wave=1)
        else:
            shop_wave = self.wave - 1
            self._run_crates(policy, shop_wave=shop_wave)
            self._run_upgrades(policy, shop_wave=shop_wave)
            if shop_wave in HEXTECH_SHOP_WAVES:
                self._run_hextech(policy, state_wave=shop_wave, next_wave=self.wave)
            self._run_shop(policy, shop_wave=shop_wave)
        return self.pre_wave_state

    def settle_wave(
        self,
        *,
        survived: bool,
        gold_earned: float,
        damage_taken: float,
        hits_taken: float,
    ) -> None:
        w = int(self.wave)
        gold_int = max(0, int(round(gold_earned)))
        # Real wave_end.gold_earned already includes harvesting payout; do NOT double-count.
        self.gold += gold_int
        self.last_wave_info = {
            "damage_taken": round(max(0.0, damage_taken), 2),
            "hits_taken": round(max(0.0, hits_taken), 2),
            "gold_earned": float(gold_int),
        }
        stats = self._effective_stats()
        if survived:
            if w < 20:
                harv = self.base_stats.get("stat_harvesting", 0.0)
                if harv > 0.0:
                    self.base_stats["stat_harvesting"] = harv + float(math.ceil(harv * 0.05))
            # Exact RunData.add_xp & get_xp_needed(level+1) = (3 + level + 1)^2 from Brotato.pck.
            xp_gain_mult = max(0.5, 1.0 + stats.get("stat_xp_gain", 0.0) / 100.0)
            self.xp += float(gold_int) * xp_gain_mult
            while self.xp >= float((self.level + 4) ** 2):
                self.xp -= float((self.level + 4) ** 2)
                self.level += 1
                self.base_stats["stat_max_hp"] += 1.0
                self.pending_level_ups.append(self.level)
            prof = self.profiles.get(self.danger, w)
            luck_mult = max(0.5, 1.0 + stats.get("stat_luck", 0.0) / 100.0)
            mean_crates = min(0.95, float(prof.get("expected_crates", 0.5)) * _CRATE_DROP_FACTOR) * luck_mult
            self.pending_crates += _sample_poisson(self.rng, mean_crates, max_val=3)

        if survived and w >= self.max_wave:
            if self.max_wave >= 20:
                result = "won"
                self.done = True
                self.won = True
                self.truncated = False
            else:
                result = "ok"
                self.done = True
                self.won = False
                self.truncated = True
        elif survived:
            result = "ok"
        else:
            result = "lost"
            self.done = True
            self.won = False
            self.truncated = False

        post_state = self.build_state(next_wave=min(20, w + 1))
        self.records.append(
            {
                "type": "wave_end",
                "event": "wave_end",
                "req_id": self._next_req(),
                "run_id": self.run_id,
                "wave": w,
                "result": result,
                "damage_taken": round(max(0.0, damage_taken), 2),
                "hits_taken": round(max(0.0, hits_taken), 2),
                "gold_earned": gold_int,
                "build_state": post_state,
            }
        )
        if self.done:
            self.records.append(
                {
                    "type": "run_end",
                    "event": "run_end",
                    "req_id": self._next_req(),
                    "run_id": self.run_id,
                    "character_id": self.character_id,
                    "danger": self.danger,
                    "final_wave": w,
                    "won": self.won,
                    "truncated": bool(self.truncated),
                    "simulated": True,
                    "final_build_state": post_state,
                }
            )
        else:
            self.wave += 1


def rollout_simulated_episodes(
    *,
    num_runs: int,
    out_dir: str | Path,
    policy: Any,
    oracle: WorldModelCombatOracle,
    danger: int = 6,
    pessimism_beta: float = 0.50,
    max_wave: int = 20,
    target_chars: Sequence[str] = DEFAULT_CHARS,
    seed: int = 42,
    batch_size: int = 64,
    db: EconomyDB | None = None,
    catalog: HextechCatalog | None = None,
    profiles: WaveProfileTable | None = None,
    clear_out_dir: bool = True,
) -> dict[str, Any]:
    """Batch-simulate ``num_runs`` Dyna episodes and persist JSONL trajectories."""
    t0 = time.perf_counter()
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    if clear_out_dir:
        for old in target_dir.glob("*.jsonl"):
            try:
                old.unlink()
            except OSError:
                pass

    eco_db = db if db is not None else load_economy_db()
    cat = catalog if catalog is not None else load_catalog()
    prof = profiles if profiles is not None else load_wave_profiles()
    rng = random.Random(seed)
    chars = list(target_chars) if target_chars else list(DEFAULT_CHARS)

    completed_waves: list[int] = []
    wins = 0
    truncated_runs = 0
    std_vals: list[float] = []
    per_char: dict[str, list[int]] = {}
    run_counter = 0
    wave_cap = max(1, min(20, int(max_wave)))

    remaining = max(0, int(num_runs))
    while remaining > 0:
        cur_b = min(batch_size, remaining)
        remaining -= cur_b
        envs: list[BrotatoSimEnv] = []
        for i in range(cur_b):
            cid = chars[(run_counter + i) % len(chars)]
            rid = f"dyna-{int(seed)}-{run_counter + i}"
            envs.append(
                BrotatoSimEnv(
                    run_id=rid,
                    character_id=cid,
                    danger=int(danger),
                    db=eco_db,
                    catalog=cat,
                    profiles=prof,
                    rng=random.Random(rng.randint(0, 2**31 - 1)),
                    max_wave=wave_cap,
                )
            )
        run_counter += cur_b

        active = envs
        while active:
            pre_states = [env.prepare_for_wave(policy) for env in active]
            waves = [env.wave for env in active]
            preds = oracle.predict_batch(pre_states, waves, int(danger), cat, prof)
            next_active: list[BrotatoSimEnv] = []
            for idx, env in enumerate(active):
                pm = float(preds["p_mean"][idx])
                ps = float(preds["p_std"][idx])
                std_vals.append(ps)
                p_safe = max(0.01, min(0.995, pm - float(pessimism_beta) * ps))
                survived = env.rng.random() < p_safe
                gold_est = max(5.0, float(preds["gold_mean"][idx]) * math.exp(env.rng.gauss(0.0, 0.10)))
                dmg_est = max(0.0, float(preds["dmg_mean"][idx]) * math.exp(env.rng.gauss(0.0, 0.18)))
                hits_est = max(0.0, float(preds["hits_mean"][idx]))
                env.settle_wave(
                    survived=survived,
                    gold_earned=gold_est,
                    damage_taken=dmg_est,
                    hits_taken=hits_est,
                )
                if env.done:
                    ep_path = target_dir / f"{env.run_id}.jsonl"
                    ep_path.write_text(
                        "\n".join(json.dumps(r, ensure_ascii=False) for r in env.records) + "\n",
                        encoding="utf-8",
                    )
                    env.records.clear()
                    completed_waves.append(env.wave)
                    per_char.setdefault(env.character_id, []).append(env.wave)
                    if env.won:
                        wins += 1
                    elif env.truncated:
                        truncated_runs += 1
                else:
                    next_active.append(env)
            active = next_active

    elapsed = max(1e-4, time.perf_counter() - t0)
    n_done = len(completed_waves)
    return {
        "runs": n_done,
        "wins": wins,
        "truncated_runs": truncated_runs,
        "max_wave_cap": wave_cap,
        "avg_wave": round(sum(completed_waves) / max(1, n_done), 2),
        "median_wave": round(float(np.median(completed_waves)) if completed_waves else 0.0, 1),
        "max_wave": max(completed_waves) if completed_waves else 0,
        "mean_epistemic_std": round(sum(std_vals) / max(1, len(std_vals)), 4),
        "elapsed_sec": round(elapsed, 2),
        "runs_per_min": round(n_done * 60.0 / elapsed, 1),
        "per_char": {
            ch: {"runs": len(ws), "avg_wave": round(sum(ws) / len(ws), 2), "max_wave": max(ws)}
            for ch, ws in sorted(per_char.items())
        },
    }


__all__ = [
    "BrotatoSimEnv",
    "EconomyDB",
    "WorldModelCombatOracle",
    "load_economy_db",
    "rollout_simulated_episodes",
]
