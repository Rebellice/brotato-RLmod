"""Fast in-memory Brotato + Hextech economy simulator paired with CombatWorldModel.

Emits canonical Hakimi-ML JSONL trajectories so ``load_rl_transitions`` and
``train_rl.py`` consume simulated Dyna runs identically to real game runs.
"""

from __future__ import annotations

import copy
import inspect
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
from ..models.world_model import (
    CombatWorldModel,
    DEFAULT_HIST_VEC,
    MAX_WAVE_EMB_IDX,
    history_vector_from_state,
    init_history_state,
    stack_wave_samples_to_device,
    update_history_state,
)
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
    "items_price": "stat_items_price",
    "xp_gain": "stat_xp_gain",
    "pickup_range": "stat_pickup_range",
}

# Non-stat economy modifiers tracked on BrotatoSimEnv.
_ECON_MOD_KEYS: frozenset[str] = frozenset(
    {
        "free_rerolls",
        "reroll_price",
        "recycling_gains",
        "item_box_recycling_gains",
        "harvesting_growth",
        "gain_pct_gold_start_wave",
        "weapons_price",
    }
)

# 5 stats that were 100% null (0.0) in legacy real logs before the state_serializer.gd fix.
_LEGACY_NULL_STATS: tuple[str, ...] = (
    "stat_damage",
    "stat_hp_regen",
    "stat_items_price",
    "stat_pickup_range",
    "stat_xp_gain",
)

# Hextech round constants from Untargetable-Hextech/core/hextech_service.gd.
_HEXTECH_REROLLS_PER_ROUND = 9
_HEXTECH_TIER_EVEN_PCT = 50
_HEXTECH_TIER_STEP_PCT = 10
_HEXTECH_REROLL_UPGRADE_CHANCE = 0.01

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
        self.item_groups: dict[str, list[str]] = {
            str(k): list(v) for k, v in dict(payload.get("item_groups", {})).items()
        }
        self.hextech_static_effects: dict[str, Any] = dict(payload.get("hextech_static_effects", {}))

        # Index shop-eligible non-cursed lootable pools by tier (0..3).
        self.weapons_by_tier: dict[int, list[dict[str, Any]]] = {t: [] for t in range(4)}
        for w in self.weapons.values():
            if w.get("is_cursed") or w.get("is_meca") or w.get("is_mutant"):
                continue
            if not w.get("can_be_looted", True):
                continue
            t = int(w.get("tier", 0))
            if 0 <= t <= 3:
                self.weapons_by_tier[t].append(w)

        self.items_by_tier: dict[int, list[dict[str, Any]]] = {t: [] for t in range(4)}
        for it in self.items.values():
            if it.get("is_cursed") or it.get("is_meca") or it.get("is_mutant"):
                continue
            if not it.get("can_be_looted", True) or int(it.get("max_nb", -1)) == 0:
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
        self.has_fixed_5_stats = bool(ckpt.get("has_fixed_5_stats", False))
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
        hist_vecs: Sequence[np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        n = len(pre_states)
        if n == 0:
            empty = np.zeros((0,), dtype=np.float32)
            return {"p_mean": empty, "p_std": empty, "gold_mean": empty, "dmg_mean": empty, "hits_mean": empty}
        packed = []
        for idx, (st, w) in enumerate(zip(pre_states, waves)):
            q_state = st
            if not self.has_fixed_5_stats and isinstance(st.get("stats"), Mapping):
                # Align inputs with legacy real logs where these 5 keys were always null/0.0.
                q_state = dict(st)
                st_stats = dict(st["stats"])
                for lk in _LEGACY_NULL_STATS:
                    st_stats[lk] = 0.0
                q_state["stats"] = st_stats
            hv = hist_vecs[idx] if (hist_vecs is not None and idx < len(hist_vecs)) else DEFAULT_HIST_VEC
            packed.append(
                {
                    "build_feats": encode_build_state(q_state, catalog),
                    "wave_physics": encode_wave_matchup_features(
                        q_state, profiles, target_wave=int(w), target_danger=int(danger)
                    ),
                    "wave_idx": int(max(0, min(MAX_WAVE_EMB_IDX, int(w)))),
                    "hist_vec": np.asarray(hv, dtype=np.float32),
                    "gold_ceiling": np.float32(
                        expected_wave_gold_ceiling(
                            q_state, profiles, target_wave=int(w), target_danger=int(danger)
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


def _shop_price(
    base_value: int,
    wave: int,
    inflation_pct: float,
    price_stat: float,
    *,
    is_weapon: bool = False,
    weapons_price: float = 0.0,
) -> int:
    """Exact ItemService.get_value(wave, base_value, ...) from Brotato.pck."""
    base_inflation = (1.0 + float(inflation_pct) / 100.0) / 10.0
    val_after_wep = float(base_value) * (1.0 + float(weapons_price) / 100.0) if is_weapon else float(base_value)
    price_factor = max(0.25, 1.0 + float(price_stat) / 100.0)
    raw = (val_after_wep + float(wave) + val_after_wep * float(wave) * base_inflation) * price_factor
    return max(1, int(raw))


def _reroll_price(wave: int, reroll_count: int, reroll_price_mod: float = 0.0) -> int:
    """Exact ItemService.get_reroll_price(wave, reroll_count) from Brotato.pck."""
    delta = max(1, int(0.4 * float(wave)))
    normal_price = int(float(wave) * 0.75) + delta + delta * int(reroll_count)
    if abs(float(reroll_price_mod)) > 1e-9:
        factor = max(0.1, 1.0 + float(reroll_price_mod) / 100.0)
        return max(1, int(math.ceil(normal_price * factor)))
    return max(1, normal_price)


def _recycle_value(
    base_value: int,
    wave: int,
    inflation_pct: float,
    price_stat: float,
    *,
    recycling_gains: float = 0.0,
    item_box_bonus: float = 0.0,
    is_weapon: bool = False,
    weapons_price: float = 0.0,
) -> int:
    """Exact ItemService.get_item_box_recycling_value / get_recycling_value from Brotato.pck."""
    if int(base_value) == 1:
        return 1
    shop_val = _shop_price(
        base_value, wave, inflation_pct, price_stat, is_weapon=is_weapon, weapons_price=weapons_price
    )
    pct = max(0.01, min(1.0, 0.25 + float(recycling_gains) / 100.0))
    val = min(shop_val, max(1, int(shop_val * pct)))
    if abs(float(item_box_bonus)) > 1e-9:
        val = max(1, int(val * (1.0 + float(item_box_bonus) / 100.0)))
    return val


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
        self.extra_starting_weapons = int(char_info.get("extra_starting_weapon_choices", 0))
        self.wanted_tags: set[str] = set(char_info.get("wanted_tags", []))
        self.banned_upgrades: set[str] = set(char_info.get("banned_upgrades", []))
        self.banned_items: set[str] = set(char_info.get("banned_items", []))
        for grp in char_info.get("banned_item_groups", []):
            self.banned_items.update(db.item_groups.get(grp, []))
        self.stat_gain_mods: dict[str, float] = {
            _STAT_KEY_ALIASES.get(str(k), str(k)): float(v)
            for k, v in dict(char_info.get("stat_gain_mods", {})).items()
        }
        self.inflation_pct = 10.0 if danger >= 6 else 0.0

        # Exact RunData.init_elites_spawn sampling on D4+.
        self.elite_waves: set[int] = set()
        self.horde_waves: set[int] = set()
        if self.danger >= 4:
            horde_chance = 0.40
            if character_id in ("character_jack", "character_gangster"):
                horde_chance = 0.0
            elif character_id == "character_ogre":
                horde_chance = 1.0
            w1 = rng.choice((11, 12))
            (self.horde_waves if rng.random() < horde_chance else self.elite_waves).add(w1)
            w2 = rng.choice((14, 15))
            (self.horde_waves if rng.random() < horde_chance else self.elite_waves).add(w2)
            w3 = rng.choice((17, 18))
            self.elite_waves.add(w3)

        self.wave = 1
        self.gold = 30
        self.level = 0
        self.xp = 0.0
        self.pending_level_ups: list[int] = []
        self.pending_crates: list[int | None] = []
        self.done = False
        self.won = False
        self.truncated = False
        self.req_id = 0

        # Cumulative Hextech state per Untargetable-Hextech/core/hextech_service.gd.
        self.hextech_rerolls = 0
        self.hextech_prismatic_bias = 0

        self.econ_mods: dict[str, float] = {k: 0.0 for k in _ECON_MOD_KEYS}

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

        self.weapons: list[dict[str, Any]] = []
        self.items: Counter[str] = Counter()
        self.items[self.character_id] = 1
        self.hextech: list[dict[str, Any]] = []
        self.locked_offers: list[dict[str, Any]] = []
        self.last_wave_info: dict[str, float] = {"damage_taken": 0.0, "hits_taken": 0.0, "gold_earned": 0.0}
        self.records: list[dict[str, Any]] = []
        self.pre_wave_state: dict[str, Any] = {}
        self.starting_weapon: str = ""

        # Apply character starting effects (using aliases!) & starting_items (e.g., Mage snake+sausage).
        self._apply_effects(char_info.get("effects", []))
        for si_id in char_info.get("starting_items", []):
            it_def = db.items.get(si_id)
            self.items[si_id] += 1
            if it_def:
                self._apply_effects(it_def.get("effects", []))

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
                if raw_k in self.econ_mods:
                    self.econ_mods[raw_k] += v
                    continue
                k = _STAT_KEY_ALIASES.get(raw_k, raw_k)
                if k in self.base_stats:
                    self.base_stats[k] += v

    def _effective_stats(self) -> dict[str, float]:
        eff = dict(self.base_stats)
        # Apply weapon effects dynamically (prevents combine duplication!).
        set_counts: Counter[str] = Counter()
        for w in self.weapons:
            wdef = self.db.weapons.get(w["my_id"])
            if wdef:
                for pair in wdef.get("effects", []):
                    if len(pair) >= 2:
                        raw_k, v = str(pair[0]), float(pair[1])
                        if raw_k == "stat_all":
                            continue
                        k = _STAT_KEY_ALIASES.get(raw_k, raw_k)
                        if k in eff:
                            eff[k] += v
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
            for pair in bmap.get(key, []):
                if len(pair) >= 2:
                    raw_k, v = str(pair[0]), float(pair[1])
                    k = _STAT_KEY_ALIASES.get(raw_k, raw_k)
                    if k in eff:
                        eff[k] += v
        # Apply character stat_gains_modification_effect unconditionally (matches run_data.gdc:2000-2009).
        for stat_k, mod_pct in self.stat_gain_mods.items():
            if stat_k in eff:
                eff[stat_k] = eff[stat_k] * max(0.0, 1.0 + float(mod_pct) / 100.0)
        return eff

    def build_state(self, *, state_wave: int | None = None, next_wave: int | None = None) -> dict[str, Any]:
        stats = self._effective_stats()
        sw = int(state_wave if state_wave is not None else self.wave)
        nw = int(next_wave if next_wave is not None else self.wave)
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
                "is_boss": bool(nw > 0 and nw % 20 == 0),
                "is_elite": bool(nw in self.elite_waves),
                "is_horde": bool(nw in self.horde_waves),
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
        }

    def _add_weapon_or_combine(self, my_id: str) -> bool:
        wdef = self.db.weapons.get(my_id)
        if not wdef:
            return False
        upg = str(wdef.get("upgrades_into", "") or "")
        if len(self.weapons) < self.weapon_slots:
            self.weapons.append(self._make_weapon_instance(my_id))
            return True
        if upg:
            for idx, held in enumerate(self.weapons):
                if held["my_id"] == my_id:
                    self.weapons[idx] = self._make_weapon_instance(upg)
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
        for idx, wid in enumerate(sw_ids):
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
        for _ in range(1 + max(0, self.extra_starting_weapons)):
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
        # Exact Untargetable-Hextech/core/hextech_service.gd roll_tier_for_round + cumulative rerolls.
        self.hextech_rerolls += _HEXTECH_REROLLS_PER_ROUND
        p_chance = max(0, min(100, _HEXTECH_TIER_EVEN_PCT + self.hextech_prismatic_bias))
        tier = "prismatic" if (self.rng.random() * 100.0 < float(p_chance)) else "gold"
        gold_pool = [
            a for a in self.catalog.augments
            if str(a.get("tier", "gold")).lower() == "gold" and str(a.get("id", "")) not in held_ids
        ]
        pris_pool = [
            a for a in self.catalog.augments
            if str(a.get("tier", "gold")).lower() == "prismatic" and str(a.get("id", "")) not in held_ids
        ]
        pool = pris_pool if tier == "prismatic" else gold_pool
        if len(pool) < 3:
            pool = [a for a in self.catalog.augments if str(a.get("id", "")) not in held_ids]
        if not pool:
            return
        drawn = self.rng.sample(pool, k=min(3, len(pool)))
        discarded: set[str] = set()
        max_steps = self.hextech_rerolls + 3
        for _step in range(max_steps):
            bs = self.build_state(state_wave=state_wave, next_wave=next_wave if next_wave is not None else self.wave)
            offers = [
                {
                    "index": i,
                    "id": str(a.get("id", "")),
                    "tier": str(a.get("tier", tier)).lower(),
                    "can_pick": True,
                    "can_reroll": self.hextech_rerolls > 0,
                }
                for i, a in enumerate(drawn)
            ]
            req = {
                "type": "decide_hextech",
                "req_id": self._next_req(),
                "run_id": self.run_id,
                "build_state": bs,
                "tier": tier,
                "rerolls_left": self.hextech_rerolls,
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
            if act == "reroll" and self.hextech_rerolls > 0 and 0 <= idx < len(drawn):
                self.hextech_rerolls -= 1
                old_card = drawn[idx]
                old_tier = str(old_card.get("tier", tier)).lower()
                discarded.add(str(old_card.get("id", "")))
                cur_ids = {str(x.get("id", "")) for x in drawn}
                # Exact 1% gold -> prismatic reroll upgrade chance.
                target_pool = pool
                if old_tier == "gold" and self.rng.random() < _HEXTECH_REROLL_UPGRADE_CHANCE and pris_pool:
                    target_pool = pris_pool
                repl_pool = [
                    a for a in target_pool
                    if str(a.get("id", "")) not in cur_ids and str(a.get("id", "")) not in discarded
                ]
                if not repl_pool and target_pool is not pool:
                    repl_pool = [
                        a for a in pool
                        if str(a.get("id", "")) not in cur_ids and str(a.get("id", "")) not in discarded
                    ]
                if repl_pool:
                    drawn[idx] = self.rng.choice(repl_pool)
                continue
            pick_idx = max(0, min(len(drawn) - 1, idx if idx >= 0 else 0))
            chosen_aug = drawn[pick_idx]
            chosen_id = str(chosen_aug.get("id", ""))
            chosen_tier = str(chosen_aug.get("tier", tier)).lower()
            self.hextech.append({"id": chosen_id, "tier": chosen_tier, "stacks": 1})
            # Exact _note_picked_tier bias update from hextech_service.gd:2966-2975.
            if chosen_tier == "gold":
                self.hextech_prismatic_bias = (
                    self.hextech_prismatic_bias + _HEXTECH_TIER_STEP_PCT
                    if self.hextech_prismatic_bias > 0
                    else _HEXTECH_TIER_STEP_PCT
                )
            elif chosen_tier == "prismatic":
                self.hextech_prismatic_bias = (
                    self.hextech_prismatic_bias - _HEXTECH_TIER_STEP_PCT
                    if self.hextech_prismatic_bias < 0
                    else -_HEXTECH_TIER_STEP_PCT
                )
            self.hextech_prismatic_bias = max(
                -_HEXTECH_TIER_EVEN_PCT, min(_HEXTECH_TIER_EVEN_PCT, self.hextech_prismatic_bias)
            )
            static_eff = self.db.hextech_static_effects.get(chosen_id)
            if isinstance(static_eff, Mapping):
                if static_eff.get("gold"):
                    self.gold += int(static_eff["gold"])
                if static_eff.get("stats"):
                    self._apply_effects(static_eff["stats"])
            return

    def _run_upgrades(self, policy: Any, *, shop_wave: int) -> None:
        # Exact UpgradesUIPlayerContainer: _reroll_count and _old_upgrades persist across all level-ups in a wave!
        rerolls_used = 0
        old_families: set[str] = set()
        reroll_price_mod = self.econ_mods.get("reroll_price", 0.0)
        while self.pending_level_ups:
            lvl = self.pending_level_ups.pop(0)
            stats = self._effective_stats()
            luck = stats.get("stat_luck", 0.0)
            for _step in range(24):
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
                    pool = [
                        u for u in (self.db.upgrades_by_tier[tier] or self.db.upgrades_by_tier[0])
                        if str(u.get("upgrade_id") or u["id"].rsplit("_", 1)[0]) not in self.banned_upgrades
                    ]
                    if not pool:
                        pool = self.db.upgrades_by_tier[tier] or self.db.upgrades_by_tier[0]
                    if not pool:
                        continue
                    picked_u = self.rng.choice(pool)
                    for _try in range(50):
                        ufam = str(picked_u.get("upgrade_id") or picked_u["id"].rsplit("_", 1)[0])
                        if ufam not in used_families and ufam not in old_families:
                            break
                        picked_u = self.rng.choice(pool)
                    ufam = str(picked_u.get("upgrade_id") or picked_u["id"].rsplit("_", 1)[0])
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
                reroll_price = _reroll_price(shop_wave, rerolls_used, reroll_price_mod)
                bs = self.build_state(state_wave=shop_wave, next_wave=self.wave)
                req = {
                    "type": "decide_upgrade",
                    "req_id": self._next_req(),
                    "run_id": self.run_id,
                    "build_state": bs,
                    "reroll_price": reroll_price,
                    "can_reroll": self.gold >= reroll_price,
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
                old_families = set(used_families)
                if act == "reroll" and req["can_reroll"]:
                    self.gold -= reroll_price
                    rerolls_used += 1
                    continue
                idx = max(0, min(len(offers) - 1, int(resp.get("index", 0))))
                self._apply_effects(offers[idx]["effects"])
                break

    def _run_crates(self, policy: Any, *, shop_wave: int) -> None:
        stats = self._effective_stats()
        luck = stats.get("stat_luck", 0.0)
        price_stat = stats.get("stat_items_price", 0.0)
        rec_gains = self.econ_mods.get("recycling_gains", 0.0)
        box_bonus = self.econ_mods.get("item_box_recycling_gains", 0.0)
        locked_item_counts: Counter[str] = Counter(
            o["id"] for o in self.locked_offers if o.get("kind") == "item"
        )
        while self.pending_crates:
            fixed_tier = self.pending_crates.pop(0)
            tier = int(fixed_tier) if fixed_tier is not None else _sample_tier(self.rng, shop_wave, luck)
            pool = [
                it for it in (self.db.items_by_tier[tier] or self.db.items_by_tier[0])
                if it["id"] not in self.banned_items
                and (it["max_nb"] < 0 or (self.items[it["id"]] + locked_item_counts[it["id"]]) < it["max_nb"])
            ]
            if not pool:
                continue
            it = self.rng.choice(pool)
            recycle_gold = _recycle_value(
                it["price"],
                shop_wave,
                self.inflation_pct,
                price_stat,
                recycling_gains=rec_gains,
                item_box_bonus=box_bonus,
            )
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
        excluded_ids: set[str] | None = None,
        locked_item_counts: Counter[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Exact ItemService.get_player_shop_items & affinity rules from Brotato.pck."""
        stats = self._effective_stats()
        luck = stats.get("stat_luck", 0.0)
        price_stat = stats.get("stat_items_price", 0.0)
        weapons_price = self.econ_mods.get("weapons_price", 0.0)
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
        used_ids: set[str] = set(excluded_ids) if excluded_ids else set()
        locked_cnts = locked_item_counts if locked_item_counts is not None else Counter()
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
                base_pool = self.db.weapons_by_tier[tier] or self.db.weapons_by_tier[0]
                pool = [w for w in base_pool if w["id"] not in used_ids] or list(base_pool)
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
                    elif held_wids:
                        # Exact ItemService._get_rand_item_for_wave else branch: exclude held weapon_ids.
                        other = [w for w in pool if w["weapon_id"] not in held_wids]
                        if other:
                            pool = other
                    w = self.rng.choice(pool)
                    used_ids.add(w["id"])
                    price = _shop_price(
                        w["price"], shop_wave, self.inflation_pct, price_stat,
                        is_weapon=True, weapons_price=weapons_price,
                    )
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
                            "base_value": int(w["price"]),
                            "wave_value": int(shop_wave),
                            "price": price,
                            "locked": False,
                        }
                    )
                    continue
            pool_it = [
                it for it in (self.db.items_by_tier[tier] or self.db.items_by_tier[0])
                if it["id"] not in self.banned_items
                and it["id"] not in used_ids
                and (it["max_nb"] < 0 or (self.items[it["id"]] + locked_cnts[it["id"]]) < it["max_nb"])
            ]
            if not pool_it:
                pool_it = [
                    it for it in self.db.items_by_tier[0]
                    if it["id"] not in self.banned_items
                    and it["id"] not in used_ids
                    and (it["max_nb"] < 0 or (self.items[it["id"]] + locked_cnts[it["id"]]) < it["max_nb"])
                ]
            if not pool_it:
                continue
            if self.wanted_tags and self.rng.random() < 0.05:
                tagged = [it for it in pool_it if any(t in self.wanted_tags for t in it.get("tags", []))]
                if tagged:
                    pool_it = tagged
            it = self.rng.choice(pool_it)
            used_ids.add(it["id"])
            price = _shop_price(it["price"], shop_wave, self.inflation_pct, price_stat)
            offers.append(
                {
                    "kind": "item",
                    "id": it["id"],
                    "tier": int(it["tier"]),
                    "base_value": int(it["price"]),
                    "wave_value": int(shop_wave),
                    "price": price,
                    "locked": False,
                    "effects": copy.deepcopy(it.get("effects", [])),
                }
            )
        return offers

    def _refresh_offer_prices(self, offers: list[dict[str, Any]]) -> None:
        stats = self._effective_stats()
        price_stat = stats.get("stat_items_price", 0.0)
        weapons_price = self.econ_mods.get("weapons_price", 0.0)
        for o in offers:
            bv = int(o.get("base_value", o.get("price", 1)))
            wv = int(o.get("wave_value", self.wave))
            o["price"] = _shop_price(
                bv, wv, self.inflation_pct, price_stat,
                is_weapon=(o.get("kind") == "weapon"),
                weapons_price=weapons_price,
            )

    def _run_shop(self, policy: Any, *, shop_wave: int) -> None:
        # Preserve locked offers from previous wave, roll remaining slots up to 4.
        offers = [copy.deepcopy(o) for o in self.locked_offers[:4]]
        self.locked_offers = []
        if len(offers) < 4:
            locked_weps = sum(1 for o in offers if o.get("kind") == "weapon")
            locked_ids = {o["id"] for o in offers}
            locked_items = Counter(o["id"] for o in offers if o.get("kind") == "item")
            offers.extend(
                self._roll_shop_offers(
                    4 - len(offers),
                    shop_wave=shop_wave,
                    locked_weapon_count=locked_weps,
                    excluded_ids=locked_ids,
                    locked_item_counts=locked_items,
                )
            )
        rerolls_used = 0
        paid_rerolls_used = 0
        initial_free_rerolls = max(0, int(self.econ_mods.get("free_rerolls", 0.0)))
        free_rerolls_left = initial_free_rerolls

        for _step in range(48):
            self._refresh_offer_prices(offers)
            reroll_price_mod = self.econ_mods.get("reroll_price", 0.0)
            bonus_free_reroll = len(offers) == 0
            is_free_rr = bonus_free_reroll or (free_rerolls_left > 0)
            reroll_price = 0 if is_free_rr else _reroll_price(shop_wave, paid_rerolls_used, reroll_price_mod)
            locked_cnt = sum(1 for o in offers if o.get("locked"))
            formatted: list[dict[str, Any]] = []
            for idx, o in enumerate(offers):
                od = copy.deepcopy(o)
                od.pop("base_value", None)
                od.pop("wave_value", None)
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
                        prev_free = max(0, int(self.econ_mods.get("free_rerolls", 0.0)))
                        self._apply_effects(o.get("effects", []))
                        new_free = max(0, int(self.econ_mods.get("free_rerolls", 0.0)))
                        if new_free > prev_free:
                            # Exact base_shop.gdc:680-692: mid-shop free_rerolls grant immediately.
                            free_rerolls_left += new_free - prev_free
                        offers.pop(idx)
                        continue
                break
            if act == "lock" and 0 <= idx < len(offers):
                o = offers[idx]
                can_buy_cur = (
                    (self.gold >= o["price"] and self._can_buy_weapon(o["id"]))
                    if o.get("kind") == "weapon"
                    else (self.gold >= o["price"])
                )
                if (not o.get("locked")) and (not can_buy_cur):
                    o["locked"] = True
                    continue
                break
            if act == "reroll" and self.gold >= reroll_price and locked_cnt < 4:
                self.gold -= reroll_price
                rerolls_used += 1
                if not bonus_free_reroll:
                    if free_rerolls_left > 0:
                        free_rerolls_left -= 1
                    else:
                        paid_rerolls_used += 1
                prev_ids = {o["id"] for o in offers}
                kept = [o for o in offers if o.get("locked")]
                locked_weps = sum(1 for o in kept if o.get("kind") == "weapon")
                locked_items = Counter(o["id"] for o in kept if o.get("kind") == "item")
                needed = max(0, 4 - len(kept))
                offers = kept + self._roll_shop_offers(
                    needed,
                    shop_wave=shop_wave,
                    locked_weapon_count=locked_weps,
                    excluded_ids=prev_ids,
                    locked_item_counts=locked_items,
                )
                continue
            break

        self.locked_offers = [o for o in offers if o.get("locked")]
        self.pre_wave_state = self.build_state(state_wave=shop_wave, next_wave=self.wave)

    def prepare_for_wave(self, policy: Any) -> dict[str, Any]:
        if self.wave == 1 and not self.starting_weapon:
            self.choose_starting_weapon(policy)
        if self.wave == 1:
            # Match state_serializer.gd: on W1 Hextech, next_wave.wave == 2.
            self._run_hextech(policy, state_wave=1, next_wave=2)
            self.pre_wave_state = self.build_state(state_wave=1, next_wave=1)
        else:
            shop_wave = self.wave - 1
            self._run_crates(policy, shop_wave=shop_wave)
            self._run_upgrades(policy, shop_wave=shop_wave)
            if shop_wave in HEXTECH_SHOP_WAVES:
                self._run_hextech(policy, state_wave=shop_wave, next_wave=self.wave)
            self._run_shop(policy, shop_wave=shop_wave)
            # Piggy bank start-of-wave gold interest.
            pct_gold = self.econ_mods.get("gain_pct_gold_start_wave", 0.0)
            if pct_gold > 0.0:
                self.gold += int(self.gold * (pct_gold / 100.0))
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
            if w <= 20:
                # Exact main.gdc: grow based on EFFECTIVE harvesting (includes Hand / set_support / Crown).
                eff_harv = stats.get("stat_harvesting", 0.0)
                if eff_harv > 0.0:
                    growth_pct = 5.0 + self.econ_mods.get("harvesting_growth", 0.0)
                    self.base_stats["stat_harvesting"] += float(math.ceil(eff_harv * (growth_pct / 100.0)))
            # Exact RunData.add_xp & get_xp_needed(level+1) = (3 + level + 1)^2 from Brotato.pck.
            xp_gain_mult = max(0.0, 1.0 + stats.get("stat_xp_gain", 0.0) / 100.0)
            self.xp += float(gold_int) * xp_gain_mult
            while self.xp >= float((self.level + 4) ** 2):
                self.xp -= float((self.level + 4) ** 2)
                self.level += 1
                self.base_stats["stat_max_hp"] += 1.0
                self.pending_level_ups.append(self.level)
            prof = self.profiles.get(self.danger, w)
            luck_mult = max(0.5, 1.0 + stats.get("stat_luck", 0.0) / 100.0)
            mean_crates = min(0.95, float(prof.get("expected_crates", 0.5)) * _CRATE_DROP_FACTOR) * luck_mult
            n_reg = _sample_poisson(self.rng, mean_crates, max_val=3)
            self.pending_crates.extend([None] * n_reg)
            # Elite kill drops a guaranteed Legendary Tier 3 crate.
            if w in self.elite_waves and self.rng.random() < 0.55:
                self.pending_crates.append(3)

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


def _has_batched_policy(policy: Any) -> bool:
    return all(
        callable(getattr(policy, name, None))
        for name in (
            "decide_menu_batch",
            "decide_hextech_batch",
            "decide_upgrade_batch",
            "decide_crate_batch",
            "decide_shop_batch",
        )
    )


def _batched_choose_starting_weapons(envs: Sequence[BrotatoSimEnv], policy: Any) -> None:
    pending: list[tuple[BrotatoSimEnv, list[dict[str, Any]], dict[str, Any]]] = []
    for env in envs:
        if env.wave != 1 or env.starting_weapon:
            continue
        cinfo = env.db.characters.get(env.character_id, {})
        sw_ids = [wid for wid in cinfo.get("starting_weapons", []) if wid in env.db.weapons]
        if not sw_ids:
            sw_ids = [w["id"] for w in env.db.weapons_by_tier[0][:8]]
        options = []
        for idx, wid in enumerate(sw_ids):
            wd = env.db.weapons[wid]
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
            "character_id": env.character_id,
            "options": options,
            "run_id": env.run_id,
        }
        pending.append((env, options, req))
    if not pending:
        return
    resps = policy.decide_menu_batch([item[2] for item in pending])
    for (env, options, req), resp in zip(pending, resps):
        picked = int(resp.get("index", 0))
        picked = max(0, min(len(options) - 1, picked))
        chosen_id = options[picked]["id"]
        env.starting_weapon = chosen_id
        for _ in range(1 + max(0, env.extra_starting_weapons)):
            env._add_weapon_or_combine(chosen_id)
        env.records.append(
            {
                "type": "decide_menu",
                "event": "decide_menu",
                "req_id": env._next_req(),
                "run_id": env.run_id,
                "kind": "weapon",
                "build_state": None,
                "request": req,
                "response": resp,
            }
        )
        env.records.append(
            {
                "type": "run_start",
                "event": "run_start",
                "req_id": env._next_req(),
                "run_id": env.run_id,
                "character_id": env.character_id,
                "danger": env.danger,
                "starting_weapon": chosen_id,
                "hextech_installed": True,
                "simulated": True,
                "time_scale": 0.0,
            }
        )


def _batched_run_hextech(
    items: Sequence[tuple[BrotatoSimEnv, int, int]], policy: Any
) -> None:
    states: list[dict[str, Any]] = []
    for env, state_wave, next_wave in items:
        held_ids = {h["id"] for h in env.hextech}
        env.hextech_rerolls += _HEXTECH_REROLLS_PER_ROUND
        p_chance = max(0, min(100, _HEXTECH_TIER_EVEN_PCT + env.hextech_prismatic_bias))
        tier = "prismatic" if (env.rng.random() * 100.0 < float(p_chance)) else "gold"
        gold_pool = [
            a for a in env.catalog.augments
            if str(a.get("tier", "gold")).lower() == "gold" and str(a.get("id", "")) not in held_ids
        ]
        pris_pool = [
            a for a in env.catalog.augments
            if str(a.get("tier", "gold")).lower() == "prismatic" and str(a.get("id", "")) not in held_ids
        ]
        pool = pris_pool if tier == "prismatic" else gold_pool
        if len(pool) < 3:
            pool = [a for a in env.catalog.augments if str(a.get("id", "")) not in held_ids]
        if not pool:
            continue
        drawn = env.rng.sample(pool, k=min(3, len(pool)))
        states.append(
            {
                "env": env,
                "state_wave": state_wave,
                "next_wave": next_wave,
                "tier": tier,
                "pool": pool,
                "pris_pool": pris_pool,
                "drawn": drawn,
                "discarded": set(),
                "step": 0,
                "max_steps": env.hextech_rerolls + 3,
            }
        )

    while states:
        reqs: list[dict[str, Any]] = []
        bss: list[dict[str, Any]] = []
        for st in states:
            env = st["env"]
            bs = env.build_state(state_wave=st["state_wave"], next_wave=st["next_wave"])
            offers = [
                {
                    "index": i,
                    "id": str(a.get("id", "")),
                    "tier": str(a.get("tier", st["tier"])).lower(),
                    "can_pick": True,
                    "can_reroll": env.hextech_rerolls > 0,
                }
                for i, a in enumerate(st["drawn"])
            ]
            req = {
                "type": "decide_hextech",
                "req_id": env._next_req(),
                "run_id": env.run_id,
                "build_state": bs,
                "tier": st["tier"],
                "rerolls_left": env.hextech_rerolls,
                "offers": offers,
            }
            bss.append(bs)
            reqs.append(req)

        resps = policy.decide_hextech_batch(reqs)
        next_states: list[dict[str, Any]] = []
        for st, bs, req, resp in zip(states, bss, reqs, resps):
            env = st["env"]
            drawn = st["drawn"]
            pool = st["pool"]
            pris_pool = st["pris_pool"]
            discarded = st["discarded"]
            env.records.append(
                {
                    "type": "decide_hextech",
                    "event": "decide_hextech",
                    "req_id": req["req_id"],
                    "run_id": env.run_id,
                    "build_state": bs,
                    "request": req,
                    "response": resp,
                    "action": resp.get("action"),
                    "index": resp.get("index"),
                }
            )
            act = str(resp.get("action", "pick"))
            idx = int(resp.get("index", 0))
            if act == "reroll" and env.hextech_rerolls > 0 and 0 <= idx < len(drawn):
                env.hextech_rerolls -= 1
                old_card = drawn[idx]
                old_tier = str(old_card.get("tier", st["tier"])).lower()
                discarded.add(str(old_card.get("id", "")))
                cur_ids = {str(x.get("id", "")) for x in drawn}
                target_pool = pool
                if old_tier == "gold" and env.rng.random() < _HEXTECH_REROLL_UPGRADE_CHANCE and pris_pool:
                    target_pool = pris_pool
                repl_pool = [
                    a for a in target_pool
                    if str(a.get("id", "")) not in cur_ids and str(a.get("id", "")) not in discarded
                ]
                if not repl_pool and target_pool is not pool:
                    repl_pool = [
                        a for a in pool
                        if str(a.get("id", "")) not in cur_ids and str(a.get("id", "")) not in discarded
                    ]
                if repl_pool:
                    drawn[idx] = env.rng.choice(repl_pool)
                st["step"] += 1
                if st["step"] < st["max_steps"]:
                    next_states.append(st)
                continue
            pick_idx = max(0, min(len(drawn) - 1, idx if idx >= 0 else 0))
            chosen_aug = drawn[pick_idx]
            chosen_id = str(chosen_aug.get("id", ""))
            chosen_tier = str(chosen_aug.get("tier", st["tier"])).lower()
            env.hextech.append({"id": chosen_id, "tier": chosen_tier, "stacks": 1})
            if chosen_tier == "gold":
                env.hextech_prismatic_bias = (
                    env.hextech_prismatic_bias + _HEXTECH_TIER_STEP_PCT
                    if env.hextech_prismatic_bias > 0
                    else _HEXTECH_TIER_STEP_PCT
                )
            elif chosen_tier == "prismatic":
                env.hextech_prismatic_bias = (
                    env.hextech_prismatic_bias - _HEXTECH_TIER_STEP_PCT
                    if env.hextech_prismatic_bias < 0
                    else -_HEXTECH_TIER_STEP_PCT
                )
            env.hextech_prismatic_bias = max(
                -_HEXTECH_TIER_EVEN_PCT, min(_HEXTECH_TIER_EVEN_PCT, env.hextech_prismatic_bias)
            )
            static_eff = env.db.hextech_static_effects.get(chosen_id)
            if isinstance(static_eff, Mapping):
                if static_eff.get("gold"):
                    env.gold += int(static_eff["gold"])
                if static_eff.get("stats"):
                    env._apply_effects(static_eff["stats"])
        states = next_states


def _batched_run_crates(envs: Sequence[BrotatoSimEnv], policy: Any) -> None:
    states: list[dict[str, Any]] = []
    for env in envs:
        if not env.pending_crates:
            continue
        stats = env._effective_stats()
        locked_item_counts: Counter[str] = Counter(
            o["id"] for o in env.locked_offers if o.get("kind") == "item"
        )
        states.append(
            {
                "env": env,
                "shop_wave": env.wave - 1,
                "luck": stats.get("stat_luck", 0.0),
                "price_stat": stats.get("stat_items_price", 0.0),
                "rec_gains": env.econ_mods.get("recycling_gains", 0.0),
                "box_bonus": env.econ_mods.get("item_box_recycling_gains", 0.0),
                "locked_item_counts": locked_item_counts,
            }
        )
    while states:
        ready: list[tuple[dict[str, Any], dict[str, Any], int, dict[str, Any], dict[str, Any]]] = []
        next_states: list[dict[str, Any]] = []
        for st in states:
            env = st["env"]
            picked = None
            while env.pending_crates:
                fixed_tier = env.pending_crates.pop(0)
                tier = int(fixed_tier) if fixed_tier is not None else _sample_tier(env.rng, st["shop_wave"], st["luck"])
                pool = [
                    it for it in (env.db.items_by_tier[tier] or env.db.items_by_tier[0])
                    if it["id"] not in env.banned_items
                    and (it["max_nb"] < 0 or (env.items[it["id"]] + st["locked_item_counts"][it["id"]]) < it["max_nb"])
                ]
                if pool:
                    picked = env.rng.choice(pool)
                    break
            if picked is None:
                continue
            recycle_gold = _recycle_value(
                picked["price"],
                st["shop_wave"],
                env.inflation_pct,
                st["price_stat"],
                recycling_gains=st["rec_gains"],
                item_box_bonus=st["box_bonus"],
            )
            bs = env.build_state(state_wave=st["shop_wave"], next_wave=env.wave)
            item_dict = {
                "kind": "item",
                "id": picked["id"],
                "tier": int(picked["tier"]),
                "recycle_gold": recycle_gold,
                "effects": copy.deepcopy(picked.get("effects", [])),
            }
            req = {
                "type": "decide_crate",
                "req_id": env._next_req(),
                "run_id": env.run_id,
                "build_state": bs,
                "item": item_dict,
            }
            ready.append((st, picked, recycle_gold, bs, req))

        if not ready:
            break
        resps = policy.decide_crate_batch([r[4] for r in ready])
        for (st, picked, recycle_gold, bs, req), resp in zip(ready, resps):
            env = st["env"]
            env.records.append(
                {
                    "type": "decide_crate",
                    "event": "decide_crate",
                    "req_id": req["req_id"],
                    "run_id": env.run_id,
                    "build_state": bs,
                    "request": req,
                    "response": resp,
                    "action": resp.get("action"),
                }
            )
            if str(resp.get("action", "take")) == "take":
                env.items[picked["id"]] += 1
                env._apply_effects(picked.get("effects", []))
            else:
                env.gold += recycle_gold
            if env.pending_crates:
                next_states.append(st)
        states = next_states


def _batched_run_upgrades(envs: Sequence[BrotatoSimEnv], policy: Any) -> None:
    states: list[dict[str, Any]] = []
    for env in envs:
        if not env.pending_level_ups:
            continue
        states.append(
            {
                "env": env,
                "shop_wave": env.wave - 1,
                "rerolls_used": 0,
                "old_families": set(),
                "reroll_price_mod": env.econ_mods.get("reroll_price", 0.0),
                "cur_lvl": env.pending_level_ups.pop(0),
                "step": 0,
            }
        )
    while states:
        ready: list[tuple[dict[str, Any], list[dict[str, Any]], set[str], int, dict[str, Any], dict[str, Any]]] = []
        next_states: list[dict[str, Any]] = []
        for st in states:
            env = st["env"]
            stats = env._effective_stats()
            luck = stats.get("stat_luck", 0.0)
            lvl = st["cur_lvl"]
            shop_wave = st["shop_wave"]
            old_families = st["old_families"]
            while True:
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
                        tier = _sample_tier(env.rng, lvl, luck)
                    pool = [
                        u for u in (env.db.upgrades_by_tier[tier] or env.db.upgrades_by_tier[0])
                        if str(u.get("upgrade_id") or u["id"].rsplit("_", 1)[0]) not in env.banned_upgrades
                    ]
                    if not pool:
                        pool = env.db.upgrades_by_tier[tier] or env.db.upgrades_by_tier[0]
                    if not pool:
                        continue
                    picked_u = env.rng.choice(pool)
                    for _try in range(50):
                        ufam = str(picked_u.get("upgrade_id") or picked_u["id"].rsplit("_", 1)[0])
                        if ufam not in used_families and ufam not in old_families:
                            break
                        picked_u = env.rng.choice(pool)
                    ufam = str(picked_u.get("upgrade_id") or picked_u["id"].rsplit("_", 1)[0])
                    used_families.add(ufam)
                    chosen_ups.append(picked_u)
                if chosen_ups:
                    break
                if not env.pending_level_ups:
                    chosen_ups = []
                    break
                st["cur_lvl"] = env.pending_level_ups.pop(0)
                lvl = st["cur_lvl"]
                st["step"] = 0
            if not chosen_ups:
                continue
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
            reroll_price = _reroll_price(shop_wave, st["rerolls_used"], st["reroll_price_mod"])
            bs = env.build_state(state_wave=shop_wave, next_wave=env.wave)
            req = {
                "type": "decide_upgrade",
                "req_id": env._next_req(),
                "run_id": env.run_id,
                "build_state": bs,
                "reroll_price": reroll_price,
                "can_reroll": env.gold >= reroll_price,
                "offers": offers,
            }
            ready.append((st, offers, used_families, reroll_price, bs, req))

        if not ready:
            break
        resps = policy.decide_upgrade_batch([r[5] for r in ready])
        for (st, offers, used_families, reroll_price, bs, req), resp in zip(ready, resps):
            env = st["env"]
            env.records.append(
                {
                    "type": "decide_upgrade",
                    "event": "decide_upgrade",
                    "req_id": req["req_id"],
                    "run_id": env.run_id,
                    "build_state": bs,
                    "request": req,
                    "response": resp,
                    "action": resp.get("action"),
                    "index": resp.get("index"),
                }
            )
            act = str(resp.get("action", "pick"))
            st["old_families"] = set(used_families)
            if act == "reroll" and req["can_reroll"] and st["step"] + 1 < 24:
                env.gold -= reroll_price
                st["rerolls_used"] += 1
                st["step"] += 1
                next_states.append(st)
                continue
            idx = max(0, min(len(offers) - 1, int(resp.get("index", 0))))
            env._apply_effects(offers[idx]["effects"])
            if env.pending_level_ups:
                st["cur_lvl"] = env.pending_level_ups.pop(0)
                st["step"] = 0
                next_states.append(st)
        states = next_states


def _batched_run_shops(envs: Sequence[BrotatoSimEnv], policy: Any) -> None:
    states: list[dict[str, Any]] = []
    for env in envs:
        shop_wave = env.wave - 1
        offers = [copy.deepcopy(o) for o in env.locked_offers[:4]]
        env.locked_offers = []
        if len(offers) < 4:
            locked_weps = sum(1 for o in offers if o.get("kind") == "weapon")
            locked_ids = {o["id"] for o in offers}
            locked_items = Counter(o["id"] for o in offers if o.get("kind") == "item")
            offers.extend(
                env._roll_shop_offers(
                    4 - len(offers),
                    shop_wave=shop_wave,
                    locked_weapon_count=locked_weps,
                    excluded_ids=locked_ids,
                    locked_item_counts=locked_items,
                )
            )
        states.append(
            {
                "env": env,
                "shop_wave": shop_wave,
                "offers": offers,
                "rerolls_used": 0,
                "paid_rerolls_used": 0,
                "free_rerolls_left": max(0, int(env.econ_mods.get("free_rerolls", 0.0))),
                "step": 0,
            }
        )

    while states:
        reqs: list[dict[str, Any]] = []
        meta: list[tuple[dict[str, Any], int, bool, int, dict[str, Any]]] = []
        for st in states:
            env = st["env"]
            shop_wave = st["shop_wave"]
            offers = st["offers"]
            env._refresh_offer_prices(offers)
            reroll_price_mod = env.econ_mods.get("reroll_price", 0.0)
            bonus_free_reroll = len(offers) == 0
            is_free_rr = bonus_free_reroll or (st["free_rerolls_left"] > 0)
            reroll_price = 0 if is_free_rr else _reroll_price(shop_wave, st["paid_rerolls_used"], reroll_price_mod)
            locked_cnt = sum(1 for o in offers if o.get("locked"))
            formatted: list[dict[str, Any]] = []
            for idx, o in enumerate(offers):
                od = copy.deepcopy(o)
                od.pop("base_value", None)
                od.pop("wave_value", None)
                od["index"] = idx
                if od["kind"] == "weapon":
                    od["would_combine"] = env._would_combine(od["id"])
                    od["can_buy"] = env.gold >= od["price"] and env._can_buy_weapon(od["id"])
                else:
                    od["would_combine"] = False
                    od["can_buy"] = env.gold >= od["price"]
                formatted.append(od)
            bs = env.build_state(state_wave=shop_wave, next_wave=env.wave)
            req = {
                "type": "decide_shop",
                "req_id": env._next_req(),
                "run_id": env.run_id,
                "build_state": bs,
                "reroll_price": reroll_price,
                "rerolls_used": st["rerolls_used"],
                "can_reroll": (env.gold >= reroll_price) and (locked_cnt < 4),
                "offers": formatted,
            }
            reqs.append(req)
            meta.append((st, reroll_price, bonus_free_reroll, locked_cnt, bs))

        resps = policy.decide_shop_batch(reqs)
        next_states: list[dict[str, Any]] = []
        for (st, reroll_price, bonus_free_reroll, locked_cnt, bs), req, resp in zip(meta, reqs, resps):
            env = st["env"]
            offers = st["offers"]
            shop_wave = st["shop_wave"]
            env.records.append(
                {
                    "type": "decide_shop",
                    "event": "decide_shop",
                    "req_id": req["req_id"],
                    "run_id": env.run_id,
                    "build_state": bs,
                    "request": req,
                    "response": resp,
                    "action": resp.get("action"),
                    "index": resp.get("index"),
                }
            )
            act = str(resp.get("action", "go"))
            idx = int(resp.get("index", -1))
            done = True
            if act == "go":
                done = True
            elif act == "buy" and 0 <= idx < len(offers):
                o = offers[idx]
                if env.gold >= o["price"]:
                    if o["kind"] == "weapon":
                        if env._add_weapon_or_combine(o["id"]):
                            env.gold -= int(o["price"])
                            offers.pop(idx)
                            done = False
                    else:
                        env.gold -= int(o["price"])
                        env.items[o["id"]] += 1
                        prev_free = max(0, int(env.econ_mods.get("free_rerolls", 0.0)))
                        env._apply_effects(o.get("effects", []))
                        new_free = max(0, int(env.econ_mods.get("free_rerolls", 0.0)))
                        if new_free > prev_free:
                            st["free_rerolls_left"] += new_free - prev_free
                        offers.pop(idx)
                        done = False
            elif act == "lock" and 0 <= idx < len(offers):
                o = offers[idx]
                can_buy_cur = (
                    (env.gold >= o["price"] and env._can_buy_weapon(o["id"]))
                    if o.get("kind") == "weapon"
                    else (env.gold >= o["price"])
                )
                if (not o.get("locked")) and (not can_buy_cur):
                    o["locked"] = True
                    done = False
            elif act == "reroll" and env.gold >= reroll_price and locked_cnt < 4:
                env.gold -= reroll_price
                st["rerolls_used"] += 1
                if not bonus_free_reroll:
                    if st["free_rerolls_left"] > 0:
                        st["free_rerolls_left"] -= 1
                    else:
                        st["paid_rerolls_used"] += 1
                prev_ids = {o["id"] for o in offers}
                kept = [o for o in offers if o.get("locked")]
                locked_weps = sum(1 for o in kept if o.get("kind") == "weapon")
                locked_items = Counter(o["id"] for o in kept if o.get("kind") == "item")
                needed = max(0, 4 - len(kept))
                st["offers"] = kept + env._roll_shop_offers(
                    needed,
                    shop_wave=shop_wave,
                    locked_weapon_count=locked_weps,
                    excluded_ids=prev_ids,
                    locked_item_counts=locked_items,
                )
                done = False

            if (not done) and st["step"] + 1 < 48:
                st["step"] += 1
                next_states.append(st)
            else:
                env.locked_offers = [o for o in st["offers"] if o.get("locked")]
                env.pre_wave_state = env.build_state(state_wave=shop_wave, next_wave=env.wave)
        states = next_states


def prepare_wave_batch(envs: Sequence[BrotatoSimEnv], policy: Any) -> list[dict[str, Any]]:
    """Advance a batch of environments to combat using batched policy calls when available."""
    if not envs:
        return []
    if not _has_batched_policy(policy):
        return [env.prepare_for_wave(policy) for env in envs]

    w1_envs = [env for env in envs if env.wave == 1]
    w2_envs = [env for env in envs if env.wave >= 2]
    if w1_envs:
        _batched_choose_starting_weapons(w1_envs, policy)
        _batched_run_hextech([(env, 1, 2) for env in w1_envs], policy)
        for env in w1_envs:
            env.pre_wave_state = env.build_state(state_wave=1, next_wave=1)
    if w2_envs:
        _batched_run_crates(w2_envs, policy)
        _batched_run_upgrades(w2_envs, policy)
        hex_items = [
            (env, env.wave - 1, env.wave)
            for env in w2_envs
            if (env.wave - 1) in HEXTECH_SHOP_WAVES
        ]
        if hex_items:
            _batched_run_hextech(hex_items, policy)
        _batched_run_shops(w2_envs, policy)
        for env in w2_envs:
            pct_gold = env.econ_mods.get("gain_pct_gold_start_wave", 0.0)
            if pct_gold > 0.0:
                env.gold += int(env.gold * (pct_gold / 100.0))
    return [env.pre_wave_state for env in envs]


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
    batch_size: int = 200,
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

        oracle_params = inspect.signature(oracle.predict_batch).parameters
        oracle_accepts_hist = (
            "hist_vecs" in oracle_params
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in oracle_params.values())
        )
        hist_trackers: dict[str, dict[str, float | int]] = {
            env.run_id: init_history_state() for env in envs
        }
        active = envs
        while active:
            pre_states = prepare_wave_batch(active, policy)
            waves = [env.wave for env in active]
            if oracle_accepts_hist:
                hist_vecs = [history_vector_from_state(hist_trackers[env.run_id]) for env in active]
                preds = oracle.predict_batch(pre_states, waves, int(danger), cat, prof, hist_vecs=hist_vecs)
            else:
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
                pre_st = pre_states[idx]
                pre_stats = pre_st.get("stats") if isinstance(pre_st.get("stats"), Mapping) else {}
                pre_max_hp = max(1.0, float(pre_stats.get("stat_max_hp", pre_st.get("hp_max", 10.0)) or 10.0))
                pre_gceil = expected_wave_gold_ceiling(
                    pre_st, prof, target_wave=int(waves[idx]), target_danger=int(danger)
                )
                update_history_state(
                    hist_trackers[env.run_id],
                    damage_taken=dmg_est,
                    hits_taken=hits_est,
                    gold_earned=gold_est,
                    gold_ceiling=pre_gceil,
                    max_hp=pre_max_hp,
                )
                env.settle_wave(
                    survived=survived,
                    gold_earned=gold_est,
                    damage_taken=dmg_est,
                    hits_taken=hits_est,
                )
                if env.done:
                    hist_trackers.pop(env.run_id, None)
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
