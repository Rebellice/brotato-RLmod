"""Deterministic feature encoding and afterstate transitions for BuildState JSON.

The canonical BuildState follows ``PROTOCOL.md``. All encoders in this module
are deterministic and pure: they never mutate the input state.
"""

from __future__ import annotations

import copy
import hashlib
import math
import re
from dataclasses import dataclass, fields
from functools import lru_cache
from typing import Any, Mapping, Sequence

import numpy as np

from .catalog import HextechCatalog, load_catalog

NUM_CHAR_BUCKETS = 128
CHAR_MECH_DIM = 10
CONTEXT_DIM = 10
STATS_FEAT_DIM = 36
MAX_WEAPONS = 24
WEAPON_FEAT_DIM = 20
MAX_HEXTECH = 16
HEXTECH_FEAT_DIM = 32
ITEM_TAG_DIM = 32
MAX_MECH_ITEMS = 48

HEXTECH_PAD_IDX = 0
HEXTECH_UNK_IDX = 1
HEXTECH_ID_OFFSET = 2

LOW_HP_WAVE_THRESHOLD = 20.0
ARMOR_K = 15.0
DODGE_CAP = 0.60

# ---------------------------------------------------------------------------
# Characters
# ---------------------------------------------------------------------------

KNOWN_CHARACTERS: tuple[str, ...] = (
    "character_well_rounded",
    "character_brawler",
    "character_mage",
    "character_ranger",
    "character_crazy",
    "character_chunky",
    "character_old",
    "character_lucky",
    "character_mutants",
    "character_wildling",
    "character_bull",
    "character_soldier",
    "character_masochist",
    "character_lich",
    "character_ghost",
    "character_saver",
    "character_glutton",
    "character_sick",
    "character_demon",
    "character_pacifist",
    "character_farmer",
    "character_hunter",
    "character_golem",
    "character_jack",
    "character_lumberjack",
    "character_cook",
    "character_doctor",
    "character_gladiator",
    "character_streamer",
    "character_cyborg",
    "character_technomage",
    "character_artificer",
    "character_dabbler",
    "character_enterprise",
    "character_explorer",
    "character_speedy",
    "character_vampire",
    "character_druid",
    "character_scavenger",
    "character_cultist",
    "character_king",
    "character_baby",
    "character_plug",
    "character_peaceful",
    "character_robotic",
    "character_wanderer",
    "character_renegade",
    "character_ogre",
    "character_dwarf",
)

CHAR_TO_IDX: dict[str, int] = {char_id: idx for idx, char_id in enumerate(KNOWN_CHARACTERS)}
if len(KNOWN_CHARACTERS) > NUM_CHAR_BUCKETS:
    raise RuntimeError("KNOWN_CHARACTERS exceeds NUM_CHAR_BUCKETS")


def character_index(character_id: str) -> int:
    """Map a character id to a stable bucket in ``[0, NUM_CHAR_BUCKETS)``."""
    char_id = str(character_id or "")
    if char_id in CHAR_TO_IDX:
        return CHAR_TO_IDX[char_id]
    digest = hashlib.sha256(char_id.encode("utf-8")).digest()
    hash_value = int.from_bytes(digest[:4], "big")
    span = NUM_CHAR_BUCKETS - len(KNOWN_CHARACTERS)
    return len(KNOWN_CHARACTERS) + (hash_value % span)


CHAR_MECH_NAMES: tuple[str, ...] = (
    "no_heal",
    "hp_shop",
    "gold_to_hp",
    "armor_scale",
    "dodge_cap",
    "ranged_only",
    "melee_only",
    "elemental_only",
    "stationary_bonus",
    "tree_protect",
)
CHAR_MECH_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(CHAR_MECH_NAMES)}

_CHAR_FLAG_OVERRIDES: dict[str, tuple[str, ...]] = {
    "character_ghost": ("no_heal", "dodge_cap"),
    "character_mutants": ("no_heal",),
    "character_demon": ("hp_shop",),
    "character_lich": ("gold_to_hp",),
    "character_saver": ("gold_to_hp",),
    "character_bull": ("armor_scale",),
    "character_golem": ("armor_scale",),
    "character_chunky": ("armor_scale",),
    "character_ranger": ("ranged_only",),
    "character_soldier": ("ranged_only",),
    "character_hunter": ("ranged_only",),
    "character_cyborg": ("ranged_only",),
    "character_brawler": ("melee_only",),
    "character_gladiator": ("melee_only",),
    "character_dwarf": ("melee_only",),
    "character_lumberjack": ("melee_only",),
    "character_mage": ("elemental_only",),
    "character_technomage": ("elemental_only",),
    "character_old": ("stationary_bonus",),
    "character_artificer": ("stationary_bonus",),
    "character_farmer": ("tree_protect",),
    "character_druid": ("tree_protect",),
}


def character_mechanics(character_id: str) -> np.ndarray:
    """Return the 10D deterministic character mechanics prior vector."""
    vec = np.zeros(CHAR_MECH_DIM, dtype=np.float32)
    for flag in _CHAR_FLAG_OVERRIDES.get(str(character_id or ""), ()):
        vec[CHAR_MECH_INDEX[flag]] = 1.0
    return vec


# ---------------------------------------------------------------------------
# Stats / context / weapons / items / hextech
# ---------------------------------------------------------------------------

CORE_STAT_NAMES: tuple[str, ...] = (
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
    "stat_xp_gain",
    "stat_pickup_range",
    "stat_items_price",
    "stat_curse",
)
_CORE_STAT_SCALES: dict[str, float] = {
    "stat_max_hp": 100.0,
    "stat_hp_regen": 20.0,
    "stat_lifesteal": 20.0,
    "stat_damage": 100.0,
    "stat_melee_damage": 100.0,
    "stat_ranged_damage": 100.0,
    "stat_elemental_damage": 100.0,
    "stat_attack_speed": 100.0,
    "stat_crit_chance": 100.0,
    "stat_engineering": 100.0,
    "stat_range": 100.0,
    "stat_armor": 50.0,
    "stat_dodge": 100.0,
    "stat_speed": 100.0,
    "stat_luck": 100.0,
    "stat_harvesting": 100.0,
    "stat_xp_gain": 100.0,
    "stat_pickup_range": 100.0,
    "stat_items_price": 100.0,
    "stat_curse": 100.0,
}
DERIVED_STAT_FEATURE_NAMES: tuple[str, ...] = (
    "ehp_norm",
    "armor_mitigation",
    "dodge_prob",
    "dodge_headroom",
    "total_weapon_dps_norm",
    "melee_weapon_dps_norm",
    "ranged_weapon_dps_norm",
    "elemental_weapon_dps_norm",
    "engineering_weapon_dps_norm",
    "damage_mult",
    "attack_speed_mult",
    "crit_expected_mult",
    "hp_ratio",
    "economy_ratio",
    "weapon_count_ratio",
    "sustain_index",
)
STATS_FEATURE_NAMES: tuple[str, ...] = CORE_STAT_NAMES + DERIVED_STAT_FEATURE_NAMES

CONTEXT_FEATURE_NAMES: tuple[str, ...] = (
    "wave_norm",
    "danger_norm",
    "gold_norm",
    "next_is_elite",
    "next_is_boss",
    "next_is_horde",
    "next_wave_norm",
    "last_damage_taken_norm",
    "last_hits_taken_norm",
    "last_gold_earned_norm",
)

WEAPON_FEATURE_NAMES: tuple[str, ...] = (
    "type_melee",
    "type_ranged",
    "type_elemental",
    "type_other",
    "tier_0",
    "tier_1",
    "tier_2",
    "tier_3",
    "base_dps_norm",
    "cooldown_norm",
    "range_norm",
    "scale_melee",
    "scale_ranged",
    "scale_elemental",
    "scale_engineering",
    "scale_max_hp",
    "scale_other",
    "copy_count_norm",
    "has_set",
    "set_count_norm",
)

ITEM_TAG_NAMES: tuple[str, ...] = (
    "pierce",
    "bounce",
    "turret",
    "landmine",
    "tree",
    "garden",
    "piggy_bank",
    "explosion_size",
    "consumable",
    "heal",
    "max_hp",
    "hp_regen",
    "lifesteal",
    "damage",
    "melee",
    "ranged",
    "elemental",
    "attack_speed",
    "crit",
    "engineering",
    "range",
    "armor",
    "dodge",
    "speed",
    "luck",
    "harvesting",
    "curse",
    "economy",
    "xp",
    "pickup",
    "reroll",
    "unique_count",
)

_ITEM_TAG_PATTERNS: dict[str, re.Pattern[str]] = {
    "pierce": re.compile(r"pierc", re.IGNORECASE),
    "bounce": re.compile(r"bounc", re.IGNORECASE),
    "turret": re.compile(r"turret|drone|bot|wrench", re.IGNORECASE),
    "landmine": re.compile(r"landmine|\bmine\b", re.IGNORECASE),
    "tree": re.compile(r"\btree\b|\bsap\b|wood", re.IGNORECASE),
    "garden": re.compile(r"garden|fertiliz|sprinkler|plant", re.IGNORECASE),
    "piggy_bank": re.compile(r"piggy", re.IGNORECASE),
    "explosion_size": re.compile(r"explos|bomb|rocket|nuke", re.IGNORECASE),
    "consumable": re.compile(r"consumable|fruit|food|bag", re.IGNORECASE),
    "heal": re.compile(r"heal|medical|regen|tent|vitamin", re.IGNORECASE),
    "max_hp": re.compile(r"\bhp\b|health|heart|body", re.IGNORECASE),
    "hp_regen": re.compile(r"regen|heal", re.IGNORECASE),
    "lifesteal": re.compile(r"lifesteal|leech|vampire|blood", re.IGNORECASE),
    "damage": re.compile(r"damage|power|strength|muscle", re.IGNORECASE),
    "melee": re.compile(r"melee|fist|knife|sword|blade|club|bat", re.IGNORECASE),
    "ranged": re.compile(r"ranged|\bgun\b|\bbow\b|scope|bullet", re.IGNORECASE),
    "elemental": re.compile(r"element|fire|ice|flame|lightning|poison|toxic", re.IGNORECASE),
    "attack_speed": re.compile(r"attack.*speed|speed.*attack|coffee|haste|energ", re.IGNORECASE),
    "crit": re.compile(r"crit|glasses|scope|\beye\b", re.IGNORECASE),
    "engineering": re.compile(r"engineer|tool|wrench|turret|mine", re.IGNORECASE),
    "range": re.compile(r"range|scope|lens", re.IGNORECASE),
    "armor": re.compile(r"armor|armour|plat|helmet|vest|shield", re.IGNORECASE),
    "dodge": re.compile(r"dodge|shoe|agil|cloak|ghost", re.IGNORECASE),
    "speed": re.compile(r"speed|boot|shoe|sneaker|wing", re.IGNORECASE),
    "luck": re.compile(r"luck|clover|dice|rabbit", re.IGNORECASE),
    "harvesting": re.compile(r"harvest|farm|plant", re.IGNORECASE),
    "curse": re.compile(r"curse|skull|dark|demon|evil", re.IGNORECASE),
    "economy": re.compile(
        r"gold|piggy|coin|material|bag|wallet|price|recycl|coupon|discount", re.IGNORECASE
    ),
    "xp": re.compile(r"\bxp\b|book|tome|knowledge|study", re.IGNORECASE),
    "pickup": re.compile(r"pickup|magnet|attract", re.IGNORECASE),
    "reroll": re.compile(r"reroll|dice", re.IGNORECASE),
}

# Authoritative engine -> canonical BuildState["stats"] key mapping
# (mirrors Hakimi-AutoCombat/ml/state_serializer.gd engine_key_map).
CANONICAL_STAT_ALIASES: dict[str, str] = {
    "stat_percent_damage": "stat_damage",
    "stat_hp_regeneration": "stat_hp_regen",
    "items_price": "stat_items_price",
    "pickup_range": "stat_pickup_range",
    "xp_gain": "stat_xp_gain",
}


def canonical_stat_key(stat_name: str) -> str:
    """Normalize raw Brotato engine effect keys to canonical ``BuildState['stats']`` keys."""
    key = str(stat_name or "").strip()
    return CANONICAL_STAT_ALIASES.get(key, key)


_EFFECT_KEY_TO_TAGS: dict[str, tuple[str, ...]] = {
    "stat_max_hp": ("max_hp",),
    "stat_hp_regen": ("hp_regen", "heal"),
    "stat_lifesteal": ("lifesteal", "heal"),
    "stat_damage": ("damage",),
    "stat_melee_damage": ("melee", "damage"),
    "stat_ranged_damage": ("ranged", "damage"),
    "stat_elemental_damage": ("elemental", "damage"),
    "stat_attack_speed": ("attack_speed",),
    "stat_crit_chance": ("crit",),
    "stat_engineering": ("engineering",),
    "stat_range": ("range",),
    "stat_armor": ("armor",),
    "stat_dodge": ("dodge",),
    "stat_speed": ("speed",),
    "stat_luck": ("luck",),
    "stat_harvesting": ("harvesting", "economy"),
    "stat_xp_gain": ("xp",),
    "stat_pickup_range": ("pickup",),
    "stat_items_price": ("economy",),
    "burn_chance": ("elemental",),
    "burning_spread": ("elemental",),
    "burning_cooldown_reduction": ("elemental",),
    "explosion_size": ("explosion_size",),
    "explosion_damage": ("explosion_size", "damage"),
    "piercing": ("pierce",),
    "piercing_damage": ("pierce",),
    "bounce": ("bounce",),
    "bounce_damage": ("bounce",),
    "consumable_heal": ("consumable", "heal"),
    "consumable_heal_over_time": ("consumable", "heal"),
    "heal_when_pickup_gold": ("heal", "economy"),
    "gold_on_crit_kill": ("economy", "crit"),
    "instant_gold_attracting": ("pickup", "economy"),
    "extra_loot_aliens": ("economy",),
    "extra_loot_aliens_next_wave": ("economy",),
    "fossil_count": ("tree",),
    "trees": ("tree",),
    "structure_range": ("turret", "range"),
    "structure_attack_speed": ("turret", "attack_speed"),
    "free_rerolls": ("reroll",),
    "reroll_price": ("reroll", "economy"),
    "recycling_gains": ("economy",),
    "discount": ("economy",),
    "number_of_enemies": ("damage",),
}


@lru_cache(maxsize=1)
def _load_item_effects_db() -> dict[str, dict[str, int]]:
    import json
    from pathlib import Path

    db_path = Path(__file__).resolve().parent.parent / "data" / "item_effects_db.json"
    if not db_path.exists():
        return {}
    try:
        raw = json.loads(db_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}

assert len(CHAR_MECH_NAMES) == CHAR_MECH_DIM
assert len(STATS_FEATURE_NAMES) == STATS_FEAT_DIM
assert len(CONTEXT_FEATURE_NAMES) == CONTEXT_DIM
assert len(WEAPON_FEATURE_NAMES) == WEAPON_FEAT_DIM
assert len(ITEM_TAG_NAMES) == ITEM_TAG_DIM
assert HEXTECH_FEAT_DIM == 32


@lru_cache(maxsize=1)
def load_item_flat_effects_db() -> dict[str, list[list[Any]]]:
    """Load authoritative unconditional flat item effects from economy_db.json.

    Prevents legacy replays (recorded before state_serializer.gd filtered
    storage_method != 0 and stat_scaled != '') from injecting bogus permanent
    stats such as item_riposte (+300 melee) or item_barricade (+8 armor).
    """
    import json
    from pathlib import Path

    db_path = Path(__file__).resolve().parent.parent / "data" / "economy_db.json"
    if not db_path.exists():
        return {}
    try:
        raw = json.loads(db_path.read_text(encoding="utf-8"))
        items = raw.get("items") if isinstance(raw, Mapping) else None
        if not isinstance(items, Mapping):
            return {}
        out: dict[str, list[list[Any]]] = {}
        for iid, meta in items.items():
            if not isinstance(meta, Mapping):
                continue
            effs = meta.get("effects")
            if isinstance(effs, list):
                out[str(iid)] = effs
        return out
    except Exception:
        return {}


@lru_cache(maxsize=1)
def load_item_mech_vocab() -> dict[str, Any]:
    """Load PCK-extracted zero-regex item mechanism vocabulary and matrix."""
    import json
    from pathlib import Path

    vocab_path = Path(__file__).resolve().parent.parent / "data" / "item_mech_vocab.json"
    if not vocab_path.exists():
        return {
            "num_mech_items": 0,
            "num_tokens": 0,
            "mech_tokens": [],
            "mech_items": [],
            "item_to_id": {},
            "matrix": np.zeros((1, 0), dtype=np.float32),
        }
    try:
        raw = json.loads(vocab_path.read_text(encoding="utf-8"))
        num_items = int(raw.get("num_mech_items", 0) or 0)
        num_tokens = int(raw.get("num_tokens", 0) or 0)
        item_to_id = {str(k): int(v) for k, v in (raw.get("item_to_id") or {}).items()}
        mat = np.zeros((num_items + 1, num_tokens), dtype=np.float32)
        for iid, idxs in (raw.get("item_to_token_indices") or {}).items():
            row = item_to_id.get(str(iid), 0)
            if 1 <= row <= num_items:
                for tok_idx in idxs:
                    ti = int(tok_idx)
                    if 0 <= ti < num_tokens:
                        mat[row, ti] = 1.0
        return {
            "num_mech_items": num_items,
            "num_tokens": num_tokens,
            "mech_tokens": list(raw.get("mech_tokens") or []),
            "mech_items": list(raw.get("mech_items") or []),
            "item_to_id": item_to_id,
            "matrix": mat,
        }
    except Exception:
        return {
            "num_mech_items": 0,
            "num_tokens": 0,
            "mech_tokens": [],
            "mech_items": [],
            "item_to_id": {},
            "matrix": np.zeros((1, 0), dtype=np.float32),
        }


def _item_mech_features(state: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Encode held mechanism/script items into fixed-length sparse (ids, counts) slots."""
    ids = np.zeros(MAX_MECH_ITEMS, dtype=np.int64)
    counts = np.zeros(MAX_MECH_ITEMS, dtype=np.uint8)
    vocab = load_item_mech_vocab()
    item_to_id: dict[str, int] = vocab["item_to_id"]
    if not item_to_id:
        return ids, counts
    items = state.get("items") if isinstance(state.get("items"), Mapping) else {}
    matched: list[tuple[int, int, str]] = []
    for raw_item_id, raw_count in items.items():
        item_id = str(raw_item_id or "")
        if not item_id:
            continue
        mid = item_to_id.get(item_id, 0)
        if mid <= 0:
            continue
        cnt = _as_int(raw_count, 0)
        if cnt <= 0:
            continue
        matched.append((cnt, mid, item_id))
    if not matched:
        return ids, counts
    if len(matched) > MAX_MECH_ITEMS:
        matched.sort(key=lambda x: (-x[0], x[2]))
        matched = matched[:MAX_MECH_ITEMS]
    else:
        matched.sort(key=lambda x: x[1])
    for slot, (cnt, mid, _) in enumerate(matched):
        ids[slot] = mid
        counts[slot] = min(255, cnt)
    return ids, counts


@dataclass
class EncodedBuildState:
    """Encoded numpy arrays for one canonical BuildState."""

    char_idx: np.ndarray
    char_mech: np.ndarray
    context_vec: np.ndarray
    stats_vec: np.ndarray
    weapon_feats: np.ndarray
    weapon_mask: np.ndarray
    hextech_ids: np.ndarray
    hextech_feats: np.ndarray
    hextech_mask: np.ndarray
    item_tags: np.ndarray
    item_mech_ids: np.ndarray
    item_mech_counts: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def __getitem__(self, key: str) -> np.ndarray:
        if key not in self.as_dict():
            raise KeyError(key)
        return getattr(self, key)

    def keys(self) -> list[str]:
        return [field.name for field in fields(self)]

    def to_torch(
        self,
        device: Any = None,
        dtype: Any = None,
        add_batch_dim: bool = False,
    ) -> dict[str, Any]:
        """Convert arrays to a Torch batch dict (one item, optionally batched)."""
        import torch

        if dtype is None:
            dtype = torch.float32
        result: dict[str, Any] = {}
        for name, array in self.as_dict().items():
            tensor = torch.from_numpy(np.ascontiguousarray(array))
            if add_batch_dim or tensor.ndim == 0:
                tensor = tensor.reshape(1)
            if tensor.is_floating_point():
                tensor = tensor.to(dtype=dtype)
            if device is not None:
                tensor = tensor.to(device=device)
            result[name] = tensor
        return result


@lru_cache(maxsize=1)
def _default_catalog() -> HextechCatalog:
    return load_catalog()


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _stat(stats: Mapping[str, Any], name: str) -> float:
    return _as_float(stats.get(name, 0.0), 0.0)


def _armor_mitigation(armor: float) -> float:
    armor = max(0.0, armor)
    return min(0.85, armor / (armor + ARMOR_K)) if armor > 0.0 else 0.0


def _effective_dodge(dodge_stat: float) -> float:
    return float(np.clip(max(0.0, dodge_stat) / 100.0, 0.0, DODGE_CAP))


def _weapon_scaling_pairs(weapon: Mapping[str, Any]) -> list[tuple[str, float]]:
    pairs: list[tuple[str, float]] = []
    scaling = weapon.get("scaling") or []
    if not isinstance(scaling, Sequence):
        return pairs
    for entry in scaling:
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            pairs.append((str(entry[0]), _as_float(entry[1], 0.0)))
        elif isinstance(entry, Mapping):
            stat_name = entry.get("stat") or entry.get("name")
            if stat_name is not None:
                pairs.append((str(stat_name), _as_float(entry.get("factor", entry.get("value", 0.0)))))
    return pairs


def estimate_weapon_dps(weapon: Mapping[str, Any], stats: Mapping[str, Any]) -> float:
    """Estimate single-weapon DPS from base damage, cooldown, tier and scaling stats."""
    base_damage = max(0.0, _as_float(weapon.get("base_damage", 0.0), 0.0))
    cooldown = _as_float(weapon.get("cooldown", 1.0), 1.0)
    cooldown = max(0.05, cooldown)
    base_dps = base_damage / cooldown

    tier = max(0, min(3, _as_int(weapon.get("tier", 0), 0)))
    tier_mult = 1.0 + 0.25 * tier

    damage_mult = max(0.05, 1.0 + _stat(stats, "stat_damage") / 100.0)
    scaling_mult = 1.0
    level_val = _as_float(stats.get("stat_levels", 0.0), 0.0)
    for stat_name, factor in _weapon_scaling_pairs(weapon):
        if stat_name == "stat_levels":
            scaling_mult += factor * (level_val / 20.0)
        else:
            scaling_mult += factor * (_stat(stats, stat_name) / 100.0)
    scaling_mult = max(0.05, scaling_mult)

    attack_speed_mult = max(0.2, 1.0 + _stat(stats, "stat_attack_speed") / 100.0)
    crit_prob = float(np.clip(_stat(stats, "stat_crit_chance") / 100.0, 0.0, 1.0))
    crit_mult = 1.0 + crit_prob

    return base_dps * tier_mult * damage_mult * scaling_mult * attack_speed_mult * crit_mult


def _weapon_category_weights(weapon: Mapping[str, Any]) -> dict[str, float]:
    categories = ("melee", "ranged", "elemental", "engineering")
    weights = {category: 0.0 for category in categories}
    stat_to_cat = {
        "stat_melee_damage": "melee",
        "stat_ranged_damage": "ranged",
        "stat_elemental_damage": "elemental",
        "stat_engineering": "engineering",
    }
    for stat_name, factor in _weapon_scaling_pairs(weapon):
        category = stat_to_cat.get(stat_name)
        if category is not None:
            weights[category] += abs(factor)
    total = sum(weights.values())
    if total <= 0.0:
        weapon_type = str(weapon.get("type", "")).strip().lower()
        if "melee" in weapon_type:
            weights["melee"] = 1.0
        elif "ranged" in weapon_type or "gun" in weapon_type:
            weights["ranged"] = 1.0
        elif "elem" in weapon_type or "magic" in weapon_type:
            weights["elemental"] = 1.0
        elif "tool" in weapon_type or "engineer" in weapon_type or "structure" in weapon_type:
            weights["engineering"] = 1.0
        else:
            weights["melee"] = 1.0
        return weights
    return {category: value / total for category, value in weights.items()}


def _context_vector(state: Mapping[str, Any]) -> np.ndarray:
    vec = np.zeros(CONTEXT_DIM, dtype=np.float32)
    wave = _as_float(state.get("wave", 0.0))
    danger = _as_float(state.get("danger", 0.0))
    gold = max(0.0, _as_float(state.get("gold", 0.0)))

    next_wave = state.get("next_wave") if isinstance(state.get("next_wave"), Mapping) else {}
    last_wave = state.get("last_wave") if isinstance(state.get("last_wave"), Mapping) else {}

    vec[0] = float(np.clip(wave / LOW_HP_WAVE_THRESHOLD, 0.0, 2.0))
    vec[1] = float(np.clip(danger / 5.0, 0.0, 2.0))
    vec[2] = float(np.clip(math.log1p(gold) / math.log1p(1000.0), 0.0, 2.0))
    vec[3] = 1.0 if bool(next_wave.get("is_elite", False)) else 0.0
    vec[4] = 1.0 if bool(next_wave.get("is_boss", False)) else 0.0
    vec[5] = 1.0 if bool(next_wave.get("is_horde", False)) else 0.0
    next_wave_number = _as_float(next_wave.get("wave", wave + 1.0))
    vec[6] = float(np.clip(next_wave_number / LOW_HP_WAVE_THRESHOLD, 0.0, 2.0))
    dmg = max(0.0, _as_float(last_wave.get("damage_taken", 0.0)))
    hits = max(0.0, _as_float(last_wave.get("hits_taken", 0.0)))
    last_gold = max(0.0, _as_float(last_wave.get("gold_earned", 0.0)))
    vec[7] = float(np.clip(math.log1p(dmg) / math.log1p(100.0), 0.0, 2.0))
    vec[8] = float(np.clip(hits / 20.0, 0.0, 2.0))
    vec[9] = float(np.clip(math.log1p(last_gold) / math.log1p(500.0), 0.0, 2.0))
    return vec


def _stats_vector(state: Mapping[str, Any]) -> np.ndarray:
    vec = np.zeros(STATS_FEAT_DIM, dtype=np.float32)
    stats = state.get("stats") if isinstance(state.get("stats"), Mapping) else {}

    for idx, stat_name in enumerate(CORE_STAT_NAMES):
        scale = _CORE_STAT_SCALES[stat_name]
        vec[idx] = float(np.clip(_stat(stats, stat_name) / scale, -2.0, 4.0))

    weapons = state.get("weapons") if isinstance(state.get("weapons"), list) else []
    hp_max_state = _as_float(state.get("hp_max", 0.0))
    hp_cur = max(0.0, _as_float(state.get("hp_cur", hp_max_state)))
    if hp_max_state <= 0.0:
        hp_max_state = max(1.0, _stat(stats, "stat_max_hp") + 1.0)
    hp_ratio = float(np.clip(hp_cur / max(hp_max_state, 1e-3), 0.0, 2.0))

    armor_mit = _armor_mitigation(_stat(stats, "stat_armor"))
    dodge_prob = _effective_dodge(_stat(stats, "stat_dodge"))
    dodge_headroom = float(np.clip((DODGE_CAP - dodge_prob) / DODGE_CAP, 0.0, 1.0))
    ehp = hp_max_state / max(1e-3, 1.0 - armor_mit) / max(1e-3, 1.0 - dodge_prob)

    total_dps = 0.0
    category_dps = {"melee": 0.0, "ranged": 0.0, "elemental": 0.0, "engineering": 0.0}
    for weapon in weapons:
        if not isinstance(weapon, Mapping):
            continue
        dps = estimate_weapon_dps(weapon, stats)
        total_dps += dps
        weights = _weapon_category_weights(weapon)
        for category, weight in weights.items():
            category_dps[category] += dps * weight

    damage_mult = max(0.05, 1.0 + _stat(stats, "stat_damage") / 100.0)
    attack_speed_mult = max(0.2, 1.0 + _stat(stats, "stat_attack_speed") / 100.0)
    crit_prob = float(np.clip(_stat(stats, "stat_crit_chance") / 100.0, 0.0, 1.0))
    crit_mult = 1.0 + crit_prob

    gold = max(0.0, _as_float(state.get("gold", 0.0)))
    wave = max(0.0, _as_float(state.get("wave", 0.0)))
    economy_ratio = float(np.clip(gold / max(10.0, 20.0 + 10.0 * wave), 0.0, 5.0))
    weapon_slots = max(1, _as_int(state.get("weapon_slots", 6), 6))
    weapon_count_ratio = float(np.clip(len(weapons) / weapon_slots, 0.0, 2.0))
    sustain_index = float(
        np.clip((_stat(stats, "stat_hp_regen") + _stat(stats, "stat_lifesteal")) / 20.0, 0.0, 4.0)
    )

    derived = (
        float(np.clip(ehp / 300.0, 0.0, 4.0)),
        armor_mit,
        dodge_prob,
        dodge_headroom,
        float(np.clip(total_dps / 200.0, 0.0, 6.0)),
        float(np.clip(category_dps["melee"] / 200.0, 0.0, 6.0)),
        float(np.clip(category_dps["ranged"] / 200.0, 0.0, 6.0)),
        float(np.clip(category_dps["elemental"] / 200.0, 0.0, 6.0)),
        float(np.clip(category_dps["engineering"] / 200.0, 0.0, 6.0)),
        damage_mult,
        attack_speed_mult,
        crit_mult,
        hp_ratio,
        economy_ratio,
        weapon_count_ratio,
        sustain_index,
    )
    vec[len(CORE_STAT_NAMES) :] = np.asarray(derived, dtype=np.float32)
    return vec


def _weapon_features(state: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    feats = np.zeros((MAX_WEAPONS, WEAPON_FEAT_DIM), dtype=np.float32)
    mask = np.zeros(MAX_WEAPONS, dtype=np.float32)
    weapons = state.get("weapons") if isinstance(state.get("weapons"), list) else []

    copy_counts: dict[str, int] = {}
    set_counts: dict[str, int] = {}
    for weapon in weapons:
        if isinstance(weapon, Mapping):
            weapon_id = str(weapon.get("weapon_id") or weapon.get("my_id") or "")
            copy_counts[weapon_id] = copy_counts.get(weapon_id, 0) + 1
            sets_w = weapon.get("sets") if isinstance(weapon.get("sets"), list) else []
            for sname in set(str(s) for s in sets_w if s):
                set_counts[sname] = set_counts.get(sname, 0) + 1

    for idx, weapon in enumerate(weapons[:MAX_WEAPONS]):
        if not isinstance(weapon, Mapping):
            continue
        row = feats[idx]
        weapon_type = str(weapon.get("type", "")).strip().lower()
        if "melee" in weapon_type:
            row[0] = 1.0
        elif "ranged" in weapon_type or "gun" in weapon_type:
            row[1] = 1.0
        elif "elem" in weapon_type or "magic" in weapon_type:
            row[2] = 1.0
        else:
            row[3] = 1.0

        tier = max(0, min(3, _as_int(weapon.get("tier", 0), 0)))
        row[4 + tier] = 1.0

        base_damage = max(0.0, _as_float(weapon.get("base_damage", 0.0)))
        cooldown = max(0.05, _as_float(weapon.get("cooldown", 1.0), 1.0))
        base_dps = base_damage / cooldown
        row[8] = float(np.clip(base_dps / 100.0, 0.0, 4.0))
        row[9] = float(np.clip(cooldown / 2.0, 0.0, 2.0))
        row[10] = float(np.clip(max(0.0, _as_float(weapon.get("range", 0.0))) / 300.0, 0.0, 4.0))

        scaling_totals = {
            "melee": 0.0,
            "ranged": 0.0,
            "elemental": 0.0,
            "engineering": 0.0,
            "max_hp": 0.0,
            "other": 0.0,
        }
        for stat_name, factor in _weapon_scaling_pairs(weapon):
            if stat_name == "stat_melee_damage":
                scaling_totals["melee"] += abs(factor)
            elif stat_name == "stat_ranged_damage":
                scaling_totals["ranged"] += abs(factor)
            elif stat_name == "stat_elemental_damage":
                scaling_totals["elemental"] += abs(factor)
            elif stat_name == "stat_engineering":
                scaling_totals["engineering"] += abs(factor)
            elif stat_name == "stat_max_hp":
                scaling_totals["max_hp"] += abs(factor)
            else:
                scaling_totals["other"] += abs(factor)
        for offset, key in enumerate(("melee", "ranged", "elemental", "engineering", "max_hp", "other")):
            row[11 + offset] = float(np.clip(scaling_totals[key], 0.0, 4.0))

        weapon_id = str(weapon.get("weapon_id") or weapon.get("my_id") or "")
        copy_count = copy_counts.get(weapon_id, 1)
        row[17] = float(np.clip(copy_count / 3.0, 0.0, 1.0))
        sets = weapon.get("sets") if isinstance(weapon.get("sets"), list) else []
        row[18] = 1.0 if sets else 0.0
        team_set_max = max((set_counts.get(str(s), 1) for s in sets if s), default=0)
        row[19] = float(np.clip(team_set_max / 6.0, 0.0, 1.0))
        mask[idx] = 1.0

    return feats, mask


def _hextech_features(
    state: Mapping[str, Any], catalog: HextechCatalog
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = np.zeros(MAX_HEXTECH, dtype=np.int64)
    feats = np.zeros((MAX_HEXTECH, HEXTECH_FEAT_DIM), dtype=np.float32)
    mask = np.zeros(MAX_HEXTECH, dtype=np.float32)
    hextech = state.get("hextech") if isinstance(state.get("hextech"), list) else []

    cursor = 0
    for item in hextech:
        if cursor >= MAX_HEXTECH:
            break
        stacks = 1
        if isinstance(item, Mapping):
            aug_id = str(item.get("id", ""))
            stacks = max(1, _as_int(item.get("stacks", 1), 1))
        elif isinstance(item, str):
            aug_id = item
        else:
            continue
        if not aug_id:
            continue
        idx = catalog.try_get_idx(aug_id)
        if idx is None:
            ids[cursor] = HEXTECH_UNK_IDX
            # Zero feature vector for unknown augment; mask still marks held slot.
        else:
            ids[cursor] = idx + HEXTECH_ID_OFFSET
            feat_vec = catalog.get_feat(aug_id)
            if stacks > 1:
                scale = float(1.0 + 0.25 * math.log1p(stacks - 1))
                feat_vec = np.clip(feat_vec * scale, -4.0, 4.0).astype(np.float32)
            feats[cursor] = feat_vec
        mask[cursor] = 1.0
        cursor += 1
    return ids, feats, mask


def _item_tags(state: Mapping[str, Any]) -> np.ndarray:
    vec = np.zeros(ITEM_TAG_DIM, dtype=np.float32)
    items = state.get("items") if isinstance(state.get("items"), Mapping) else {}
    totals = {name: 0.0 for name in ITEM_TAG_NAMES}

    items_db = _load_item_effects_db()
    for raw_item_id, raw_count in items.items():
        item_id = str(raw_item_id)
        count = max(0.0, _as_float(raw_count, 0.0))
        if count <= 0.0:
            continue
        matched_tags: set[str] = set()
        for tag, pattern in _ITEM_TAG_PATTERNS.items():
            if pattern.search(item_id):
                matched_tags.add(tag)
        eff_map = items_db.get(item_id)
        if isinstance(eff_map, Mapping):
            for raw_ek, raw_sign in eff_map.items():
                if raw_ek == "stat_curse":
                    continue
                if _as_float(raw_sign, 0.0) <= 0.0:
                    continue
                ek = canonical_stat_key(raw_ek)
                for tag in _EFFECT_KEY_TO_TAGS.get(ek, ()):
                    matched_tags.add(tag)
        for tag in matched_tags:
            totals[tag] += count

    for idx, tag in enumerate(ITEM_TAG_NAMES):
        if tag == "unique_count":
            continue
        total = totals[tag]
        if total > 0.0:
            vec[idx] = float(np.clip(math.log1p(total) / math.log1p(10.0), 0.0, 1.5))
    distinct_items = sum(1 for count in items.values() if _as_float(count, 0.0) > 0.0)
    vec[ITEM_TAG_NAMES.index("unique_count")] = float(np.clip(distinct_items / 20.0, 0.0, 2.0))
    return vec


def encode_build_state(
    build_state: Mapping[str, Any], catalog: HextechCatalog | None = None
) -> EncodedBuildState:
    """Encode one canonical BuildState into numpy arrays."""
    if catalog is None:
        catalog = _default_catalog()

    character_id = str(build_state.get("character_id", "") or "")
    char_idx = np.asarray(character_index(character_id), dtype=np.int64)
    char_mech = character_mechanics(character_id)
    context_vec = _context_vector(build_state)
    stats_vec = _stats_vector(build_state)
    weapon_feats, weapon_mask = _weapon_features(build_state)
    hextech_ids, hextech_feats, hextech_mask = _hextech_features(build_state, catalog)
    item_tags = _item_tags(build_state)
    item_mech_ids, item_mech_counts = _item_mech_features(build_state)

    return EncodedBuildState(
        char_idx=char_idx,
        char_mech=char_mech,
        context_vec=context_vec,
        stats_vec=stats_vec,
        weapon_feats=weapon_feats,
        weapon_mask=weapon_mask,
        hextech_ids=hextech_ids,
        hextech_feats=hextech_feats,
        hextech_mask=hextech_mask,
        item_tags=item_tags,
        item_mech_ids=item_mech_ids,
        item_mech_counts=item_mech_counts,
    )


def stack_encoded(encoded: Sequence[EncodedBuildState]) -> dict[str, np.ndarray]:
    """Stack a list of encoded states into numpy batch arrays."""
    if not encoded:
        raise ValueError("Cannot stack an empty sequence of EncodedBuildState")
    names = encoded[0].keys()
    return {
        name: np.stack([np.asarray(getattr(item, name)) for item in encoded], axis=0)
        for name in names
    }


# ---------------------------------------------------------------------------
# Deterministic afterstate transitions
# ---------------------------------------------------------------------------


def _infer_tier_from_id(augment_id: str) -> str:
    lower = augment_id.lower()
    for tier in ("silver", "gold", "prismatic"):
        if lower.startswith(f"{tier}_"):
            return tier
    return "gold"


def apply_hypothetical_hextech(
    build_state: Mapping[str, Any], augment_id: str
) -> dict[str, Any]:
    """Return a deep-copied state with ``augment_id`` added/incremented (1 stack)."""
    state = copy.deepcopy(dict(build_state))
    hextech = state.get("hextech")
    if not isinstance(hextech, list):
        hextech = []
    else:
        hextech = list(hextech)

    for item in hextech:
        if isinstance(item, dict) and item.get("id") == augment_id:
            item["stacks"] = _as_int(item.get("stacks", 1), 1) + 1
            state["hextech"] = hextech
            return state

    hextech.append(
        {
            "id": str(augment_id),
            "tier": _infer_tier_from_id(str(augment_id)),
            "stacks": 1,
        }
    )
    state["hextech"] = hextech
    return state


def _apply_effects(state: dict[str, Any], effects: Any) -> None:
    if not isinstance(effects, (list, tuple)):
        return
    stats = state.get("stats")
    if not isinstance(stats, dict):
        stats = dict(stats) if isinstance(stats, Mapping) else {}
        state["stats"] = stats

    for effect in effects:
        if not isinstance(effect, (list, tuple)) or len(effect) < 2:
            continue
        stat_name = canonical_stat_key(str(effect[0]))
        delta = _as_float(effect[1], 0.0)
        if delta == 0.0:
            continue
        stats[stat_name] = _as_float(stats.get(stat_name, 0.0)) + delta
        if stat_name == "stat_max_hp" and "hp_max" in state:
            old_hp_max = _as_float(state.get("hp_max", 0.0))
            new_hp_max = max(1.0, old_hp_max + delta)
            state["hp_max"] = _coerce_number_like(state.get("hp_max"), new_hp_max)
            if "hp_cur" in state:
                old_hp_cur = _as_float(state.get("hp_cur", 0.0))
                new_hp_cur = min(new_hp_max, old_hp_cur + delta) if delta > 0.0 else min(new_hp_max, old_hp_cur)
                state["hp_cur"] = _coerce_number_like(state.get("hp_cur"), max(1.0, new_hp_cur))


def _coerce_number_like(original: Any, value: float) -> int | float:
    if isinstance(original, int) and not isinstance(original, bool) and float(value).is_integer():
        return int(value)
    return float(value)


def _make_weapon_from_offer(offer: Mapping[str, Any]) -> dict[str, Any]:
    weapon_id = offer.get("weapon_id")
    if not weapon_id:
        raw_id = str(offer.get("id", ""))
        parts = raw_id.rsplit("_", 1)
        weapon_id = parts[0] if len(parts) == 2 and parts[1].isdigit() else raw_id
    scaling = offer.get("scaling")
    if not isinstance(scaling, list):
        scaling = []
    sets = offer.get("sets")
    if not isinstance(sets, list):
        sets = []
    return {
        "my_id": str(offer.get("id", "")),
        "weapon_id": str(weapon_id),
        "tier": max(0, min(3, _as_int(offer.get("tier", 0), 0))),
        "type": str(offer.get("type", "")),
        "sets": list(sets),
        "base_damage": _as_float(offer.get("base_damage", 0.0), 0.0),
        "cooldown": _as_float(offer.get("cooldown", 1.0), 1.0),
        "range": _as_float(offer.get("range", 0.0), 0.0),
        "scaling": [list(pair) for pair in scaling if isinstance(pair, (list, tuple)) and len(pair) >= 2],
    }


def _combine_weapon_on_buy(
    weapons: list[Any],
    new_weapon: dict[str, Any],
    *,
    weapon_slots: int = 6,
    would_combine: bool | None = None,
) -> list[Any]:
    """Apply Brotato's real shop buy combine rule (2-to-1 when slots full or would_combine=True).

    Empirical ground truth across 2,782 real shop weapon buys:
    - full slots + matching (weapon_id, tier) -> 1,211/1,211 combined 2-to-1 (delta count = 0)
    - non-full slots -> 1,571/1,571 appended directly without combining (0 instances of 3-to-1)
    """
    result = list(weapons)
    new_id = str(new_weapon.get("weapon_id") or new_weapon.get("my_id") or "")
    new_tier = max(0, min(3, _as_int(new_weapon.get("tier", 0), 0)))
    should_try = bool(would_combine) if would_combine is not None else (len(result) >= max(1, int(weapon_slots)))
    if should_try and new_tier < 3:
        match_idx = -1
        for idx, weapon in enumerate(result):
            if not isinstance(weapon, Mapping):
                continue
            w_id = str(weapon.get("weapon_id") or weapon.get("my_id") or "")
            w_tier = max(0, min(3, _as_int(weapon.get("tier", 0), 0)))
            if w_id == new_id and w_tier == new_tier:
                match_idx = idx
                break
        if match_idx >= 0:
            upgraded = copy.deepcopy(dict(result[match_idx]))
            new_t = min(3, new_tier + 1)
            upgraded["tier"] = new_t
            upgraded["my_id"] = f"{new_id}_{new_t + 1}"
            result[match_idx] = upgraded
            return result
    result.append(new_weapon)
    return result


def apply_hypothetical_shop_offer(
    build_state: Mapping[str, Any], offer: Mapping[str, Any]
) -> dict[str, Any]:
    """Return a deterministic afterstate for buying a shop offer.

    Handles gold deduction, effect application on ``stats``, item inventory
    increment, and 3-of-a-kind weapon combination into the next tier.
    """
    state = copy.deepcopy(dict(build_state))

    price = _as_float(offer.get("price", 0.0), 0.0)
    gold = state.get("gold", 0)
    new_gold = max(0.0, _as_float(gold, 0.0) - price)
    state["gold"] = _coerce_number_like(gold, new_gold)

    kind = str(offer.get("kind", "")).strip().lower()
    offer_id = str(offer.get("id", ""))
    is_weapon_offer = kind == "weapon" or (
        offer.get("weapon_id") is not None and kind != "item"
    )
    if (not is_weapon_offer) and (kind == "item" or offer_id.startswith("item_")) and offer_id:
        flat_db = load_item_flat_effects_db()
        if offer_id in flat_db:
            _apply_effects(state, flat_db[offer_id])
        else:
            _apply_effects(state, offer.get("effects"))
    else:
        _apply_effects(state, offer.get("effects"))

    if is_weapon_offer:
        weapons = state.get("weapons")
        if not isinstance(weapons, list):
            weapons = []
        else:
            weapons = list(weapons)
        w_slots = max(1, _as_int(state.get("weapon_slots", 6), 6))
        wc_raw = offer.get("would_combine")
        wc_flag = bool(wc_raw) if wc_raw is not None else None
        weapons = _combine_weapon_on_buy(
            weapons,
            _make_weapon_from_offer(offer),
            weapon_slots=w_slots,
            would_combine=wc_flag,
        )
        state["weapons"] = weapons
    elif (kind == "item" or offer_id.startswith("item_")) and offer_id:
        items = state.get("items")
        if not isinstance(items, dict):
            items = dict(items) if isinstance(items, Mapping) else {}
            state["items"] = items
        items[offer_id] = _as_int(items.get(offer_id, 0), 0) + 1

    return state


def apply_hypothetical_starting_weapon(
    character_id: str,
    weapon_offer: Mapping[str, Any],
    danger: int = 6,
) -> dict[str, Any]:
    """Return a canonical Wave-1 BuildState holding one starting weapon.

    Pure helper: the input ``weapon_offer`` is never mutated.
    """
    offer = weapon_offer if isinstance(weapon_offer, Mapping) else {}
    raw_id = str(offer.get("id", "") or "")
    weapon_id = offer.get("weapon_id")
    if not weapon_id:
        parts = raw_id.rsplit("_", 1)
        weapon_id = parts[0] if len(parts) == 2 and parts[1].isdigit() else raw_id
    scaling = offer.get("scaling")
    if not isinstance(scaling, list):
        scaling = []
    sets = offer.get("sets")
    if not isinstance(sets, list):
        sets = []
    weapon_entry = {
        "my_id": raw_id,
        "weapon_id": str(weapon_id),
        "tier": max(0, min(3, _as_int(offer.get("tier", 0), 0))),
        "type": str(offer.get("type", "") or ""),
        "sets": list(sets),
        "base_damage": _as_float(offer.get("base_damage", 0.0), 0.0),
        "cooldown": _as_float(offer.get("cooldown", 1.0), 1.0),
        "range": _as_float(offer.get("range", 0.0), 0.0),
        "scaling": [
            list(pair)
            for pair in scaling
            if isinstance(pair, (list, tuple)) and len(pair) >= 2
        ],
    }
    return {
        "character_id": str(character_id or ""),
        "wave": 1,
        "danger": int(danger),
        "gold": 0,
        "hp_max": 15,
        "hp_cur": 15,
        "weapons": [weapon_entry],
        "items": [],
        "hextech": [],
        "stats": {},
    }


__all__ = [
    "ARMOR_K",
    "CANONICAL_STAT_ALIASES",
    "CHAR_MECH_DIM",
    "CHAR_MECH_NAMES",
    "CHAR_TO_IDX",
    "CONTEXT_DIM",
    "CONTEXT_FEATURE_NAMES",
    "DODGE_CAP",
    "EncodedBuildState",
    "HEXTECH_FEAT_DIM",
    "HEXTECH_ID_OFFSET",
    "HEXTECH_PAD_IDX",
    "HEXTECH_UNK_IDX",
    "ITEM_TAG_DIM",
    "ITEM_TAG_NAMES",
    "KNOWN_CHARACTERS",
    "MAX_HEXTECH",
    "MAX_MECH_ITEMS",
    "MAX_WEAPONS",
    "NUM_CHAR_BUCKETS",
    "STATS_FEAT_DIM",
    "STATS_FEATURE_NAMES",
    "WEAPON_FEAT_DIM",
    "WEAPON_FEATURE_NAMES",
    "apply_hypothetical_hextech",
    "apply_hypothetical_shop_offer",
    "apply_hypothetical_starting_weapon",
    "canonical_stat_key",
    "character_index",
    "character_mechanics",
    "encode_build_state",
    "estimate_weapon_dps",
    "load_item_flat_effects_db",
    "load_item_mech_vocab",
    "stack_encoded",
]
