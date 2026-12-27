"""Phase 0 exploration + prior-guided collector policy.

The policy is deliberately lightweight and deterministic apart from the
controlled exploration noise.  It uses the Hextech catalog prior features
(``scale_*`` and ``mech_*``) together with the current ``BuildState`` to bias
shop / upgrade / crate / augment decisions towards synergies with held Hextech
augments while still respecting every protocol mask.
"""

from __future__ import annotations

import math
import random
import re
import threading
from typing import Any, Mapping, Sequence

import numpy as np

from ..catalog import HextechCatalog, load_catalog
from ..features import (
    CHAR_MECH_INDEX,
    character_mechanics,
)

AVOID_HEXTECH_IDS: frozenset[str] = frozenset({
    "prismatic_skilled_sniper",
    "prismatic_infinite_loop",
    "gold_five_bone_harvest",
    "prismatic_facebreaker",
    "gold_quick_thinking",
})

# Sticky Fingers grants the OTHER 2 augments on the table, so picking it while
# any avoided augment is offered would smuggle the avoided augment in.
STICKY_FINGERS_ID = "gold_quick_hands"


def effective_avoid_hextech_ids(
    offers: Sequence[Mapping[str, Any]],
    base_avoid: frozenset[str] = AVOID_HEXTECH_IDS,
) -> frozenset[str]:
    """Return avoided IDs for this offer table, including Sticky Fingers if paired with one."""
    for item in offers:
        aug_id = str(item.get("id", "") or "")
        if aug_id in base_avoid:
            return base_avoid | frozenset({STICKY_FINGERS_ID})
    return base_avoid

DEFAULT_TARGET_CHARS: tuple[str, ...] = (
    "character_well_rounded",
    "character_brawler",
    "character_mage",
)

DEFAULT_WEAPON_PREFS: tuple[str, ...] = (
    "weapon_smg",
    "weapon_pistol",
    "weapon_fist",
    "weapon_wand",
    "weapon_taser",
)

CHAR_WEAPON_PREFS: dict[str, tuple[str, ...]] = {
    "character_well_rounded": ("weapon_smg", "weapon_pistol", "weapon_shredder", "weapon_double_barrel"),
    "character_brawler": ("weapon_fist", "weapon_claw", "weapon_spiky_shield", "weapon_knife"),
    "character_mage": ("weapon_taser", "weapon_wand", "weapon_lightning_shiv", "weapon_torch"),
}

DEFAULT_FEATURE_NAMES: tuple[str, ...] = (
    "tier_silver",
    "tier_gold",
    "tier_prismatic",
    "scale_max_hp",
    "scale_armor",
    "scale_dodge",
    "scale_speed",
    "scale_melee",
    "scale_ranged",
    "scale_elemental",
    "scale_attack_speed",
    "scale_crit",
    "scale_engineering",
    "scale_luck",
    "scale_harvesting",
    "scale_curse",
    "scale_lifesteal",
    "scale_hp_regen",
    "scale_range",
    "mech_dash",
    "mech_shield",
    "mech_turret",
    "mech_explosion",
    "mech_burn",
    "mech_economy",
    "mech_reroll",
    "mech_on_hit",
    "mech_kill_stack",
    "mech_hp_cost",
    "mech_tree",
    "mech_melee_affinity",
    "mech_ranged_affinity",
)

STAT_TO_CHANNEL: dict[str, str] = {
    "stat_max_hp": "max_hp",
    "stat_armor": "armor",
    "stat_dodge": "dodge",
    "stat_speed": "speed",
    "stat_melee_damage": "melee",
    "stat_ranged_damage": "ranged",
    "stat_elemental_damage": "elemental",
    "stat_attack_speed": "attack_speed",
    "stat_crit_chance": "crit",
    "stat_crit": "crit",
    "stat_engineering": "engineering",
    "stat_luck": "luck",
    "stat_harvesting": "harvesting",
    "stat_curse": "curse",
    "stat_lifesteal": "lifesteal",
    "stat_hp_regen": "hp_regen",
    "stat_range": "range",
}

CHANNEL_TO_STAT: dict[str, str] = {
    "max_hp": "stat_max_hp",
    "armor": "stat_armor",
    "dodge": "stat_dodge",
    "speed": "stat_speed",
    "melee": "stat_melee_damage",
    "ranged": "stat_ranged_damage",
    "elemental": "stat_elemental_damage",
    "attack_speed": "stat_attack_speed",
    "crit": "stat_crit_chance",
    "engineering": "stat_engineering",
    "luck": "stat_luck",
    "harvesting": "stat_harvesting",
    "curse": "stat_curse",
    "lifesteal": "stat_lifesteal",
    "hp_regen": "stat_hp_regen",
    "range": "stat_range",
}

MECH_TAGS: tuple[str, ...] = (
    "dash",
    "shield",
    "turret",
    "explosion",
    "burn",
    "economy",
    "reroll",
    "on_hit",
    "kill_stack",
    "hp_cost",
    "tree",
    "melee_affinity",
    "ranged_affinity",
)

TIER_BONUS: dict[str, float] = {
    "silver": 0.05,
    "gold": 0.20,
    "prismatic": 0.50,
}


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


class CollectorPolicy:
    """Exploration + prior-guided decision policy for all Phase 0 decisions."""

    def __init__(
        self,
        catalog: HextechCatalog | None = None,
        epsilon: float = 0.15,
        temperature: float = 1.0,
        target_chars: Sequence[str] | None = None,
        target_danger: int = 5,
        rng: random.Random | None = None,
        explore_weapons: bool = False,
    ) -> None:
        self.catalog = catalog if catalog is not None else load_catalog()
        self.explore_weapons = bool(explore_weapons)
        self.epsilon = max(0.0, min(1.0, _finite(epsilon, 0.15)))
        self.temperature = max(1e-6, _finite(temperature, 1.0))
        self.target_chars = (
            [str(c) for c in target_chars] if target_chars else list(DEFAULT_TARGET_CHARS)
        )
        self.target_danger = int(target_danger)
        self.rng = rng if rng is not None else random.Random()

        self.hextech_reroll_threshold = 0.45
        self.upgrade_reroll_threshold = 1.0
        self.lock_advisor_threshold = 20.0

        feature_names = list(getattr(self.catalog, "feature_names", []) or [])
        if len(feature_names) != len(DEFAULT_FEATURE_NAMES):
            feature_names = list(DEFAULT_FEATURE_NAMES)
        self._feat_idx: dict[str, int] = {
            str(name): idx for idx, name in enumerate(feature_names)
        }
        self._feat_dim = int(getattr(self.catalog, "feat_dim", len(feature_names)) or 32)
        self._char_cycle = 0
        self._char_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------
    def _zeros_feat(self) -> np.ndarray:
        return np.zeros(self._feat_dim, dtype=np.float32)

    def _feat_for(self, aug_id: str) -> np.ndarray:
        aug_id = str(aug_id or "")
        if not aug_id:
            return self._zeros_feat()
        try:
            feat = np.asarray(self.catalog.get_feat(aug_id), dtype=np.float32)
        except (KeyError, AttributeError, TypeError):
            return self._zeros_feat()
        if feat.shape != (self._feat_dim,):
            return self._zeros_feat()
        return feat

    def _feat_at(self, feat: np.ndarray, name: str) -> float:
        idx = self._feat_idx.get(name)
        if idx is None or idx >= feat.shape[0]:
            return 0.0
        return _finite(feat[idx], 0.0)

    def _augment_tier(self, offer: Mapping[str, Any]) -> str:
        tier = str(offer.get("tier", "") or "").strip().lower()
        if tier in TIER_BONUS:
            return tier
        aug_id = str(offer.get("id", "") or "")
        for candidate in ("silver", "gold", "prismatic"):
            if aug_id.lower().startswith(f"{candidate}_"):
                return candidate
        try:
            entry = self.catalog.get_entry(aug_id)
            tier = str(entry.get("tier", "") or "").strip().lower()
            if tier in TIER_BONUS:
                return tier
        except (KeyError, AttributeError, TypeError):
            pass
        return "gold"

    def _sample_index(self, scores: Sequence[float]) -> tuple[int, bool]:
        """Return (chosen_index, explored) using epsilon + Boltzmann sampling."""
        n = len(scores)
        if n == 0:
            return 0, False
        clean = [_finite(s, 0.0) for s in scores]
        greedy = max(range(n), key=lambda idx: clean[idx])
        if n == 1:
            return 0, False
        if self.epsilon > 0.0 and self.rng.random() < self.epsilon:
            choice = self.rng.randrange(n)
            return choice, choice != greedy
        if self.temperature <= 1e-9:
            return greedy, False
        max_score = max(clean)
        weights = [
            math.exp(max(-60.0, min(60.0, (score - max_score) / self.temperature)))
            for score in clean
        ]
        total = sum(weights)
        if total <= 0.0 or not math.isfinite(total):
            return greedy, False
        r = self.rng.random() * total
        acc = 0.0
        choice = n - 1
        for idx, weight in enumerate(weights):
            acc += weight
            if r <= acc:
                choice = idx
                break
        return choice, choice != greedy

    def _offer_index(self, offer: Mapping[str, Any], position: int) -> int:
        raw = offer.get("index", position)
        try:
            value = int(raw)
        except (TypeError, ValueError):
            value = position
        return value

    def _gold(self, build_state: Mapping[str, Any]) -> float:
        return max(0.0, _finite(build_state.get("gold", 0.0), 0.0))

    def _can_afford(self, build_state: Mapping[str, Any], price: Any) -> bool:
        cost = max(0.0, _finite(price, 0.0))
        return self._gold(build_state) + 1e-9 >= cost

    def _char_flags(self, build_state: Mapping[str, Any]) -> dict[str, float]:
        char_id = str(build_state.get("character_id", "") or "")
        mech_vec = character_mechanics(char_id)
        flags: dict[str, float] = {}
        for name, idx in CHAR_MECH_INDEX.items():
            flags[name] = float(mech_vec[idx]) if idx < len(mech_vec) else 0.0
        return flags

    # ------------------------------------------------------------------
    # Build context / synergy features
    # ------------------------------------------------------------------
    def _build_context(self, build_state: Mapping[str, Any]) -> dict[str, Any]:
        stat_weights: dict[str, float] = {
            stat_name: 0.0 for stat_name in STAT_TO_CHANNEL
        }
        stat_weights["stat_damage"] = 0.0
        mech_weights: dict[str, float] = {tag: 0.0 for tag in MECH_TAGS}
        weapon_type_weights: dict[str, float] = {
            "melee": 0.0,
            "ranged": 0.0,
            "elemental": 0.0,
            "engineering": 0.0,
        }

        hextech = build_state.get("hextech")
        if isinstance(hextech, list):
            for entry in hextech:
                if isinstance(entry, Mapping):
                    aug_id = str(entry.get("id", "") or "")
                    stacks = max(1, int(_finite(entry.get("stacks", 1), 1)))
                elif isinstance(entry, str):
                    aug_id = entry
                    stacks = 1
                else:
                    continue
                if not aug_id:
                    continue
                mult = min(2.5, 1.0 + 0.25 * (stacks - 1))
                feat = self._feat_for(aug_id)
                for stat_name, channel in STAT_TO_CHANNEL.items():
                    value = self._feat_at(feat, f"scale_{channel}")
                    if value > 0.0:
                        stat_weights[stat_name] += value * mult
                for tag in MECH_TAGS:
                    value = self._feat_at(feat, f"mech_{tag}")
                    if value > 0.0:
                        mech_weights[tag] += value * mult

        def add_stat(stat_name: str, amount: float) -> None:
            if amount == 0.0:
                return
            stat_weights[stat_name] = stat_weights.get(stat_name, 0.0) + amount

        def add_weapon_type(category: str, amount: float) -> None:
            if amount != 0.0:
                weapon_type_weights[category] = weapon_type_weights.get(category, 0.0) + amount

        mw = mech_weights
        add_stat("stat_speed", 0.8 * mw["dash"])
        add_stat("stat_armor", 0.9 * mw["shield"])
        add_stat("stat_max_hp", 0.5 * mw["shield"])
        add_stat("stat_dodge", 0.4 * mw["shield"])
        add_stat("stat_engineering", 1.2 * mw["turret"])
        add_stat("stat_attack_speed", 0.3 * mw["turret"])
        add_stat("stat_damage", 0.2 * mw["turret"])
        add_stat("stat_engineering", 0.6 * mw["explosion"])
        add_stat("stat_range", 0.5 * mw["explosion"])
        add_stat("stat_damage", 0.5 * mw["explosion"])
        add_stat("stat_elemental_damage", 0.25 * mw["explosion"])
        add_stat("stat_elemental_damage", 1.0 * mw["burn"])
        add_stat("stat_attack_speed", 0.3 * mw["burn"])
        add_stat("stat_items_price", 0.5 * mw["economy"])
        add_stat("stat_luck", 0.3 * mw["economy"])
        add_stat("stat_harvesting", 0.2 * mw["economy"])
        add_stat("stat_items_price", 0.6 * mw["reroll"])
        add_stat("stat_luck", 0.2 * mw["reroll"])
        add_stat("stat_attack_speed", 0.5 * mw["on_hit"])
        add_stat("stat_damage", 0.3 * mw["on_hit"])
        add_stat("stat_attack_speed", 0.4 * mw["kill_stack"])
        add_stat("stat_damage", 0.4 * mw["kill_stack"])
        add_stat("stat_max_hp", 0.8 * mw["hp_cost"])
        add_stat("stat_hp_regen", 0.6 * mw["hp_cost"])
        add_stat("stat_lifesteal", 0.4 * mw["hp_cost"])
        add_stat("stat_harvesting", 1.0 * mw["tree"])
        add_stat("stat_max_hp", 0.2 * mw["tree"])
        add_stat("stat_melee_damage", 0.7 * mw["melee_affinity"])
        add_stat("stat_ranged_damage", 0.7 * mw["ranged_affinity"])
        add_weapon_type("melee", 1.0 * mw["melee_affinity"])
        add_weapon_type("ranged", 1.0 * mw["ranged_affinity"])

        return {
            "stat_weights": stat_weights,
            "mech_weights": mech_weights,
            "weapon_type_weights": weapon_type_weights,
            "char_flags": self._char_flags(build_state),
        }

    def _offer_synergy(self, offer: Mapping[str, Any], ctx: Mapping[str, Any]) -> float:
        stat_weights: Mapping[str, float] = ctx["stat_weights"]
        mech_weights: Mapping[str, float] = ctx["mech_weights"]
        weapon_type_weights: Mapping[str, float] = ctx["weapon_type_weights"]
        char_flags: Mapping[str, float] = ctx["char_flags"]
        score = 0.0

        effects = offer.get("effects")
        if isinstance(effects, (list, tuple)):
            for effect in effects:
                if not isinstance(effect, (list, tuple)) or len(effect) < 2:
                    continue
                stat_name = str(effect[0])
                delta = _finite(effect[1], 0.0)
                weight = min(3.0, max(0.0, _finite(stat_weights.get(stat_name, 0.0))))
                if weight > 0.0 and delta != 0.0:
                    score += 0.18 * max(-10.0, min(10.0, delta)) * weight

        scaling = offer.get("scaling")
        if isinstance(scaling, (list, tuple)):
            for pair in scaling:
                if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                    stat_name = str(pair[0])
                    factor = _finite(pair[1], 0.0)
                    weight = min(3.0, max(0.0, _finite(stat_weights.get(stat_name, 0.0))))
                    if weight > 0.0 and factor != 0.0:
                        score += 0.18 * max(-10.0, min(10.0, factor)) * weight

        weapon_type = str(offer.get("type", "") or "").lower()
        kind = str(offer.get("kind", "") or "").lower()
        offer_id = str(offer.get("id", "") or "").lower()
        if kind == "weapon" or weapon_type:
            if "melee" in weapon_type or "fist" in offer_id or "knife" in offer_id:
                cat = "melee"
            elif "rang" in weapon_type or "gun" in weapon_type:
                cat = "ranged"
            elif "elem" in weapon_type or "magic" in weapon_type:
                cat = "elemental"
            elif "tool" in weapon_type or "engin" in weapon_type or "turret" in offer_id:
                cat = "engineering"
            else:
                cat = ""
            if cat:
                score += 0.6 * min(3.0, max(0.0, _finite(weapon_type_weights.get(cat, 0.0))))
                if char_flags.get("melee_only", 0.0) > 0.0:
                    score += 0.35 if cat == "melee" else -0.3
                if char_flags.get("ranged_only", 0.0) > 0.0:
                    score += 0.35 if cat == "ranged" else -0.3
                if char_flags.get("elemental_only", 0.0) > 0.0:
                    score += 0.35 if cat == "elemental" else -0.3

        text = offer_id
        tags = offer.get("tags")
        if isinstance(tags, (list, tuple)):
            text = text + " " + " ".join(str(tag).lower() for tag in tags)
        set_names = offer.get("sets")
        if isinstance(set_names, (list, tuple)):
            text = text + " " + " ".join(str(tag).lower() for tag in set_names)

        mech_matches: tuple[tuple[str, str], ...] = (
            ("turret", r"turret|drone|wrench|\bbot\b"),
            ("explosion", r"explos|bomb|rocket|nuke"),
            ("burn", r"burn|fire|flame|ignite|elemental|fire"),
            ("tree", r"tree|\bsap\b|garden|plant"),
            ("economy", r"gold|piggy|coin|wallet|interest|economy"),
            ("reroll", r"reroll|dice"),
            ("shield", r"shield|armor|armour|immune|barrier"),
            ("dash", r"dash|speed|boot|sneaker"),
            ("on_hit", r"on[-_ ]hit|pierce|bounce"),
            ("kill_stack", r"kill|stack|crit"),
            ("hp_cost", r"hp[-_ ]cost|regen|lifesteal|heal|blood"),
        )
        for tag, pattern in mech_matches:
            if re.search(pattern, text):
                score += 0.35 * min(3.0, max(0.0, _finite(mech_weights.get(tag, 0.0))))

        return max(-6.0, min(8.0, score))

    # ------------------------------------------------------------------
    # Hextech scoring
    # ------------------------------------------------------------------
    def _weapon_category_fractions(self, build_state: Mapping[str, Any]) -> dict[str, float]:
        weapons = build_state.get("weapons")
        counts = {"melee": 0.0, "ranged": 0.0, "elemental": 0.0, "engineering": 0.0}
        total = 0.0
        if isinstance(weapons, list):
            for weapon in weapons:
                if not isinstance(weapon, Mapping):
                    continue
                weapon_type = str(weapon.get("type", "") or "").lower()
                scaling = weapon.get("scaling")
                cats: set[str] = set()
                if isinstance(scaling, (list, tuple)):
                    for pair in scaling:
                        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                            stat_name = str(pair[0])
                            if stat_name == "stat_melee_damage":
                                cats.add("melee")
                            elif stat_name == "stat_ranged_damage":
                                cats.add("ranged")
                            elif stat_name == "stat_elemental_damage":
                                cats.add("elemental")
                            elif stat_name == "stat_engineering":
                                cats.add("engineering")
                if not cats:
                    if "melee" in weapon_type:
                        cats.add("melee")
                    elif "rang" in weapon_type or "gun" in weapon_type:
                        cats.add("ranged")
                    elif "elem" in weapon_type or "magic" in weapon_type:
                        cats.add("elemental")
                    elif "tool" in weapon_type or "engin" in weapon_type:
                        cats.add("engineering")
                if not cats:
                    cats.add("melee")
                for cat in cats:
                    counts[cat] += 1.0
                total += 1.0
        if total <= 0.0:
            return {key: 0.0 for key in counts}
        return {key: value / total for key, value in counts.items()}

    def _score_hextech_offer(
        self,
        offer: Mapping[str, Any],
        build_state: Mapping[str, Any],
    ) -> float:
        aug_id = str(offer.get("id", "") or "")
        if aug_id in AVOID_HEXTECH_IDS:
            return -100.0
        feat = self._feat_for(aug_id)
        stats = build_state.get("stats")
        if not isinstance(stats, Mapping):
            stats = {}
        char_flags = self._char_flags(build_state)
        weapon_frac = self._weapon_category_fractions(build_state)
        gold = self._gold(build_state)

        score = 0.0
        scaling_channels = (
            ("max_hp", "stat_max_hp", 50.0),
            ("armor", "stat_armor", 25.0),
            ("dodge", "stat_dodge", 50.0),
            ("speed", "stat_speed", 50.0),
            ("melee", "stat_melee_damage", 50.0),
            ("ranged", "stat_ranged_damage", 50.0),
            ("elemental", "stat_elemental_damage", 50.0),
            ("attack_speed", "stat_attack_speed", 50.0),
            ("crit", "stat_crit_chance", 50.0),
            ("engineering", "stat_engineering", 50.0),
            ("luck", "stat_luck", 50.0),
            ("harvesting", "stat_harvesting", 50.0),
            ("curse", "stat_curse", 50.0),
            ("lifesteal", "stat_lifesteal", 50.0),
            ("hp_regen", "stat_hp_regen", 50.0),
            ("range", "stat_range", 50.0),
        )
        for channel, stat_name, scale in scaling_channels:
            value = self._feat_at(feat, f"scale_{channel}")
            if value <= 0.0:
                continue
            stat_val = _finite(stats.get(stat_name, 0.0), 0.0) / scale
            priority = 0.6 + max(-0.5, min(2.0, stat_val))
            if channel in ("melee", "ranged", "elemental", "engineering"):
                priority += 0.7 * weapon_frac.get(channel, 0.0)
            if channel == "armor" and char_flags.get("armor_scale", 0.0) > 0.0:
                priority += 0.4
            if channel == "dodge" and char_flags.get("dodge_cap", 0.0) > 0.0:
                priority += 0.4
            if channel in ("hp_regen", "lifesteal") and char_flags.get("no_heal", 0.0) > 0.0:
                priority -= 0.4
            score += value * max(0.0, priority)

        stat_attack_speed = _finite(stats.get("stat_attack_speed", 0.0), 0.0) / 100.0
        stat_harvesting = _finite(stats.get("stat_harvesting", 0.0), 0.0) / 100.0
        stat_armor = _finite(stats.get("stat_armor", 0.0), 0.0) / 50.0
        stat_dodge = _finite(stats.get("stat_dodge", 0.0), 0.0) / 100.0
        stat_speed = _finite(stats.get("stat_speed", 0.0), 0.0) / 100.0
        sustain = (
            _finite(stats.get("stat_hp_regen", 0.0), 0.0)
            + _finite(stats.get("stat_lifesteal", 0.0), 0.0)
        ) / 50.0

        mech_ctx: dict[str, float] = {
            "dash": 0.25 + max(-0.2, min(1.0, stat_speed)),
            "shield": 0.25 + max(-0.2, min(1.0, stat_armor + 0.5 * stat_dodge)),
            "turret": 0.2 + 1.0 * weapon_frac.get("engineering", 0.0),
            "explosion": 0.2
            + 0.8 * weapon_frac.get("engineering", 0.0)
            + 0.4 * weapon_frac.get("ranged", 0.0)
            + 0.3 * weapon_frac.get("elemental", 0.0),
            "burn": 0.2 + 1.0 * weapon_frac.get("elemental", 0.0),
            "economy": 0.3 + min(gold, 200.0) / 200.0 * 0.6,
            "reroll": 0.35,
            "on_hit": 0.2 + 0.8 * max(0.0, min(2.0, stat_attack_speed)),
            "kill_stack": 0.2 + 0.6 * max(0.0, min(2.0, stat_attack_speed)),
            "hp_cost": 0.2 + max(0.0, min(2.0, sustain)),
            "tree": 0.2
            + max(0.0, min(2.0, stat_harvesting))
            + 0.8 * char_flags.get("tree_protect", 0.0),
            "melee_affinity": 0.35 + 1.0 * weapon_frac.get("melee", 0.0),
            "ranged_affinity": 0.35 + 1.0 * weapon_frac.get("ranged", 0.0),
        }
        if char_flags.get("melee_only", 0.0) > 0.0:
            mech_ctx["melee_affinity"] += 0.4
            mech_ctx["ranged_affinity"] = max(0.0, mech_ctx["ranged_affinity"] - 0.35)
        if char_flags.get("ranged_only", 0.0) > 0.0:
            mech_ctx["ranged_affinity"] += 0.4
            mech_ctx["melee_affinity"] = max(0.0, mech_ctx["melee_affinity"] - 0.35)
        if char_flags.get("elemental_only", 0.0) > 0.0:
            mech_ctx["burn"] += 0.3

        for tag in MECH_TAGS:
            value = self._feat_at(feat, f"mech_{tag}")
            if value > 0.0:
                score += 0.45 * value * max(0.0, mech_ctx.get(tag, 0.2))

        # Synergy with already-held augments (stacking the same scaling/mechanic).
        held = build_state.get("hextech")
        if isinstance(held, list):
            for entry in held:
                held_id = str(entry.get("id", "")) if isinstance(entry, Mapping) else str(entry)
                if not held_id or held_id == aug_id:
                    continue
                held_feat = self._feat_for(held_id)
                overlap = 0.0
                for name in self._feat_idx:
                    if name.startswith("scale_") or name.startswith("mech_"):
                        overlap += self._feat_at(feat, name) * self._feat_at(held_feat, name)
                score += 0.04 * min(3.0, overlap)

        score += TIER_BONUS.get(self._augment_tier(offer), 0.0)
        if offer.get("advisor_score") is not None:
            score += _finite(offer.get("advisor_score"), 0.0)
        return max(-10.0, min(25.0, score))

    # ------------------------------------------------------------------
    # Decisions
    # ------------------------------------------------------------------
    def _same_tier_pool(
        self,
        tier: str,
        build_state: Mapping[str, Any],
        shown_ids: set[str],
        limit: int,
    ) -> list[dict[str, Any]]:
        held: set[str] = set()
        hextech = build_state.get("hextech")
        if isinstance(hextech, list):
            for entry in hextech:
                if isinstance(entry, Mapping):
                    held_id = str(entry.get("id", "") or "")
                elif isinstance(entry, str):
                    held_id = entry
                else:
                    continue
                if held_id:
                    held.add(held_id)
        pool: list[dict[str, Any]] = []
        for entry in self.catalog.augments:
            aug_id = str(entry.get("id", "") or "")
            if not aug_id or aug_id in held or aug_id in shown_ids:
                continue
            if aug_id in AVOID_HEXTECH_IDS:
                continue
            if self._augment_tier(entry) != tier:
                continue
            pool.append(entry)
            if len(pool) >= limit:
                break
        return pool

    def decide_hextech(self, req: Mapping[str, Any]) -> dict[str, Any]:
        offers = req.get("offers")
        if not isinstance(offers, list):
            offers = []
        build_state = req.get("build_state")
        if not isinstance(build_state, Mapping):
            build_state = {}
        rerolls_left = max(0, int(_finite(req.get("rerolls_left", 0), 0)))

        parsed: list[dict[str, Any]] = []
        for pos, raw in enumerate(offers):
            if not isinstance(raw, Mapping):
                continue
            idx = self._offer_index(raw, pos)
            can_pick = _as_bool(raw.get("can_pick", True))
            can_reroll = _as_bool(raw.get("can_reroll", False))
            score = _finite(self._score_hextech_offer(raw, build_state), 0.0)
            parsed.append(
                {
                    "index": idx,
                    "id": str(raw.get("id", "") or ""),
                    "offer": raw,
                    "tier": self._augment_tier(raw),
                    "can_pick": can_pick,
                    "can_reroll": can_reroll,
                    "score": score,
                }
            )

        if not parsed:
            return {"action": "pick", "index": -1, "explore": False, "score": 0.0}

        pickable = [item for item in parsed if item["can_pick"]]
        rerollable = [item for item in parsed if item["can_reroll"]]
        avoid_ids = effective_avoid_hextech_ids(parsed)
        safe_pickable = [
            item for item in pickable if item["id"] not in avoid_ids
        ]
        candidate_pool = safe_pickable if safe_pickable else pickable

        best_pick = (
            max(candidate_pool, key=lambda item: item["score"])
            if candidate_pool
            else None
        )
        best_index = int(best_pick["index"]) if best_pick is not None else None

        def _weakest_rerollable(prefer_blocked: bool = False) -> dict[str, Any] | None:
            if not rerollable:
                return None
            blocked = [item for item in rerollable if not item["can_pick"]]
            direct_avoid = [
                item for item in rerollable if item["id"] in AVOID_HEXTECH_IDS
            ]
            priority = [
                item
                for item in rerollable
                if (not item["can_pick"]) or item["id"] in avoid_ids
            ]
            if prefer_blocked and blocked:
                candidates = blocked
            elif direct_avoid:
                candidates = direct_avoid
            elif priority:
                candidates = priority
            else:
                candidates = list(rerollable)
            if safe_pickable and best_index is not None and len(candidates) > 1:
                without_best = [
                    item for item in candidates if item["index"] != best_index
                ]
                if without_best:
                    candidates = without_best
            return min(candidates, key=lambda item: item["score"])

        if rerolls_left <= 0 or not rerollable:
            if not candidate_pool:
                return {"action": "pick", "index": -1, "explore": False, "score": 0.0}
            scores = [item["score"] for item in candidate_pool]
            choice_pos, explored = self._sample_index(scores)
            chosen = candidate_pool[choice_pos]
            return {
                "action": "pick",
                "index": int(chosen["index"]),
                "explore": bool(explored),
                "score": float(chosen["score"]),
            }

        # Blocked rerollable cards are rerolled first for free.
        blocked_rerollable = [item for item in rerollable if not item["can_pick"]]
        if blocked_rerollable:
            weakest_blocked = min(blocked_rerollable, key=lambda item: item["score"])
            return {
                "action": "reroll",
                "index": int(weakest_blocked["index"]),
                "explore": False,
                "score": float(best_pick["score"] if best_pick is not None else weakest_blocked["score"]),
            }

        # All-avoided hand: try to escape it immediately (reroll direct bans first).
        direct_avoid_rerollable = [
            item for item in rerollable if item["id"] in AVOID_HEXTECH_IDS
        ]
        avoid_rerollable = direct_avoid_rerollable or [
            item for item in rerollable if item["id"] in avoid_ids
        ]
        if not safe_pickable and avoid_rerollable:
            weakest_avoid = min(avoid_rerollable, key=lambda item: item["score"])
            return {
                "action": "reroll",
                "index": int(weakest_avoid["index"]),
                "explore": False,
                "score": float(best_pick["score"] if best_pick is not None else weakest_avoid["score"]),
            }

        # Compare against same-tier pool quantiles.
        tier = str(req.get("tier", "") or "").strip().lower()
        if tier not in TIER_BONUS:
            tier = parsed[0]["tier"]
        shown_ids = {str(item["offer"].get("id", "") or "") for item in parsed}
        pool_entries = self._same_tier_pool(tier, build_state, shown_ids, 24)
        pool_scores = [
            _finite(self._score_hextech_offer(entry, build_state), 0.0)
            for entry in pool_entries
        ]

        best_score = best_pick["score"] if best_pick is not None else -float("inf")
        should_reroll = False
        if pool_scores:
            if rerolls_left >= 6:
                q = 0.78
            elif rerolls_left >= 3:
                q = 0.65
            else:
                q = 0.50
            pool_quantile = float(np.quantile(np.asarray(pool_scores, dtype=np.float64), q))
            if best_pick is None or best_score < pool_quantile:
                should_reroll = True
            elif rerolls_left >= 4 and self.epsilon > 0.0:
                pool_q90 = float(np.quantile(np.asarray(pool_scores, dtype=np.float64), 0.90))
                if best_score < pool_q90 and self.rng.random() < self.epsilon:
                    should_reroll = True
        elif best_pick is None or best_score < self.hextech_reroll_threshold:
            should_reroll = True

        if should_reroll:
            weakest = _weakest_rerollable(prefer_blocked=True)
            if weakest is not None and weakest["index"] != best_index:
                return {
                    "action": "reroll",
                    "index": int(weakest["index"]),
                    "explore": False,
                    "score": float(best_score if math.isfinite(best_score) else weakest["score"]),
                }

        if not candidate_pool:
            if rerollable:
                weakest = _weakest_rerollable(prefer_blocked=True)
                if weakest is not None:
                    return {
                        "action": "reroll",
                        "index": int(weakest["index"]),
                        "explore": False,
                        "score": float(weakest["score"]),
                    }
            return {"action": "pick", "index": -1, "explore": False, "score": 0.0}

        scores = [item["score"] for item in candidate_pool]
        choice_pos, explored = self._sample_index(scores)
        chosen = candidate_pool[choice_pos]
        return {
            "action": "pick",
            "index": int(chosen["index"]),
            "explore": bool(explored),
            "score": float(chosen["score"]),
        }

    def decide_shop(self, req: Mapping[str, Any]) -> dict[str, Any]:
        offers = req.get("offers")
        if not isinstance(offers, list):
            offers = []
        build_state = req.get("build_state")
        if not isinstance(build_state, Mapping):
            build_state = {}
        ctx = self._build_context(build_state)
        gold = self._gold(build_state)
        min_buy = _finite(req.get("min_buy", 2.0), 2.0)
        reroll_keep = max(0.0, _finite(req.get("reroll_keep", 5.0), 5.0))
        max_rerolls = max(1, int(_finite(req.get("max_rerolls", 15), 15)))
        rerolls_used = max(0, int(_finite(req.get("rerolls_used", 0), 0)))

        candidates: list[dict[str, Any]] = []
        has_worthwhile_buy = False

        for pos, raw in enumerate(offers):
            if not isinstance(raw, Mapping):
                continue
            idx = self._offer_index(raw, pos)
            advisor = _finite(raw.get("advisor_score", 0.0), 0.0)
            synergy = self._offer_synergy(raw, ctx)
            tier = max(0, min(3, int(_finite(raw.get("tier", 0), 0))))
            would_combine = _as_bool(raw.get("would_combine", False))
            kind = str(raw.get("kind", "") or "").lower()
            locked = _as_bool(raw.get("locked", False))
            price = max(0.0, _finite(raw.get("price", 0.0), 0.0))
            can_buy = _as_bool(raw.get("can_buy", False))

            raw_score = advisor + synergy + 0.05 * tier + (1.5 if would_combine else 0.0)
            if locked and advisor >= 0.0:
                raw_score += 1000.0
            off_plan_weapon = kind == "weapon" and advisor < 0.0
            if off_plan_weapon:
                raw_score = min(raw_score, -0.01)
            raw_score = max(-50.0, min(1000.0, raw_score))

            if can_buy and gold + 1e-9 >= price:
                worthwhile = (not off_plan_weapon) and (
                    raw_score >= min_buy or locked
                )
                if worthwhile:
                    has_worthwhile_buy = True
                    buy_score = 3000.0 + raw_score
                else:
                    buy_score = min(raw_score, 0.0) - 10.0
                candidates.append(
                    {"action": "buy", "index": idx, "score": float(buy_score)}
                )

            if not can_buy and not locked:
                eligible_lock = (
                    kind == "weapon"
                    and (
                        advisor >= 28.0
                        or (would_combine and advisor >= 0.0)
                    )
                    and price <= gold + 70.0
                )
                if eligible_lock:
                    lock_score = (
                        2000.0
                        + 0.5 * max(0.0, raw_score)
                        + (0.5 if would_combine else 0.0)
                    )
                    candidates.append(
                        {"action": "lock", "index": idx, "score": float(lock_score)}
                    )

        can_reroll = _as_bool(req.get("can_reroll", False))
        reroll_price = max(0.0, _finite(req.get("reroll_price", 0.0), 0.0))
        if can_reroll and gold + 1e-9 >= reroll_price:
            reroll_allowed = (
                reroll_price <= 0.0
                or (
                    rerolls_used < max_rerolls
                    and gold - reroll_price >= max(reroll_keep, 10.0)
                    and reroll_price <= 0.45 * gold
                )
            )
            reroll_score = 1000.0 if reroll_allowed else -10.0
            candidates.append(
                {"action": "reroll", "index": -1, "score": float(reroll_score)}
            )

        candidates.append({"action": "go", "index": -1, "score": 0.0})

        scores = [candidate["score"] for candidate in candidates]
        choice_pos, explored = self._sample_index(scores)
        chosen = candidates[choice_pos]
        return {
            "action": str(chosen["action"]),
            "index": int(chosen["index"]),
            "explore": bool(explored),
            "score": float(chosen["score"]),
        }

    def decide_upgrade(self, req: Mapping[str, Any]) -> dict[str, Any]:
        offers = req.get("offers")
        if not isinstance(offers, list):
            offers = []
        build_state = req.get("build_state")
        if not isinstance(build_state, Mapping):
            build_state = {}
        ctx = self._build_context(build_state)
        gold = self._gold(build_state)
        can_reroll = _as_bool(req.get("can_reroll", False))
        reroll_price = max(0.0, _finite(req.get("reroll_price", 0.0), 0.0))
        reroll_allowed = can_reroll and gold + 1e-9 >= reroll_price

        parsed: list[dict[str, Any]] = []
        for pos, raw in enumerate(offers):
            if not isinstance(raw, Mapping):
                continue
            if not _as_bool(raw.get("can_pick", True)):
                continue
            idx = self._offer_index(raw, pos)
            advisor = _finite(raw.get("advisor_score", 0.0), 0.0)
            synergy = self._offer_synergy(raw, ctx)
            tier = max(0, min(3, int(_finite(raw.get("tier", 0), 0))))
            score = advisor + synergy + 0.05 * tier
            score = max(-50.0, min(1000.0, score))
            parsed.append({"index": idx, "score": float(score)})

        if not parsed:
            if reroll_allowed:
                return {"action": "reroll", "index": -1, "explore": False, "score": 0.0}
            return {"action": "pick", "index": -1, "explore": False, "score": 0.0}

        best = max(parsed, key=lambda item: item["score"])
        should_reroll = reroll_allowed and (
            (
                reroll_price <= 0.0
                and best["score"] < 4.0
            )
            or (
                best["score"] <= 0.5
                and gold - reroll_price >= 25.0
                and reroll_price <= max(10.0, 0.20 * gold)
            )
        )
        if should_reroll:
            return {
                "action": "reroll",
                "index": -1,
                "explore": False,
                "score": float(best["score"]),
            }

        scores = [item["score"] for item in parsed]
        choice_pos, explored = self._sample_index(scores)
        chosen = parsed[choice_pos]
        return {
            "action": "pick",
            "index": int(chosen["index"]),
            "explore": bool(explored),
            "score": float(chosen["score"]),
        }

    def decide_crate(self, req: Mapping[str, Any]) -> dict[str, Any]:
        item = req.get("item")
        if not isinstance(item, Mapping):
            item = {}
        build_state = req.get("build_state")
        if not isinstance(build_state, Mapping):
            build_state = {}
        ctx = self._build_context(build_state)

        advisor = _finite(item.get("advisor_score", 0.0), 0.0)
        synergy = self._offer_synergy(item, ctx)
        tier = max(0, min(3, int(_finite(item.get("tier", 0), 0))))
        take_score = advisor + synergy + 0.05 * tier
        recycle_gold = max(0.0, _finite(item.get("recycle_gold", 0.0), 0.0))
        # A small amount of gold has modest marginal value relative to advisor points.
        economy_bias = 0.2 * _finite(ctx["mech_weights"].get("economy", 0.0), 0.0)
        recycle_score = 0.12 * recycle_gold + economy_bias

        greedy = "take" if take_score >= recycle_score else "recycle"
        explored = False
        if self.epsilon > 0.0 and self.rng.random() < self.epsilon:
            action = "take" if self.rng.random() < 0.5 else "recycle"
            explored = action != greedy
        else:
            noise = self.rng.gauss(0.0, 0.03 * self.temperature)
            action = "take" if (take_score + noise) >= recycle_score else "recycle"
            explored = action != greedy
        chosen_score = take_score if action == "take" else recycle_score
        return {
            "action": action,
            "explore": bool(explored),
            "score": float(max(-50.0, min(1000.0, chosen_score))),
        }

    def decide_menu(self, req: Mapping[str, Any]) -> dict[str, Any]:
        kind = str(req.get("kind", "") or "").strip().lower()
        options = req.get("options")
        if not isinstance(options, list):
            options = []
        opts = [
            (pos, raw)
            for pos, raw in enumerate(options)
            if isinstance(raw, Mapping)
        ]
        if not opts:
            return {"action": "pick", "index": -1}

        if kind == "character":
            available = [
                (self._offer_index(raw, pos), str(raw.get("id", "") or ""))
                for pos, raw in opts
            ]
            with self._char_lock:
                targets = self.target_chars or list(DEFAULT_TARGET_CHARS)
                for offset in range(len(targets)):
                    target = targets[(self._char_cycle + offset) % len(targets)]
                    for idx, opt_id in available:
                        if opt_id == target:
                            self._char_cycle = (self._char_cycle + offset + 1) % max(1, len(targets))
                            return {"action": "pick", "index": int(idx)}
                idx, _ = available[self._char_cycle % len(available)]
                self._char_cycle = (self._char_cycle + 1) % max(1, len(targets))
                return {"action": "pick", "index": int(idx)}

        if kind == "weapon":
            char_id = str(req.get("character_id", "") or "")
            if self.explore_weapons:
                non_trap = [
                    (pos, raw)
                    for pos, raw in opts
                    if _finite(raw.get("advisor_score", 0.0), 0.0) >= 0.0
                ]
                pool = non_trap if non_trap else opts
                pos, raw = self.rng.choice(pool)
                return {"action": "pick", "index": int(self._offer_index(raw, pos))}

            def _matches_pref(raw: Mapping[str, Any], pref: str) -> bool:
                opt_id = str(raw.get("id", "") or "").lower()
                return opt_id == pref or opt_id.startswith(pref + "_") or opt_id.startswith(pref)

            for pref in CHAR_WEAPON_PREFS.get(char_id, ()):
                for pos, raw in opts:
                    advisor = _finite(raw.get("advisor_score", 0.0), 0.0)
                    if advisor < 0.0:
                        continue
                    if _matches_pref(raw, pref):
                        return {"action": "pick", "index": int(self._offer_index(raw, pos))}
            best_pos: int | None = None
            best_advisor = 0.0
            for pos, raw in opts:
                advisor = _finite(raw.get("advisor_score", 0.0), 0.0)
                if advisor > best_advisor:
                    best_advisor = advisor
                    best_pos = pos
            if best_pos is not None:
                pos, raw = opts[best_pos]
                return {"action": "pick", "index": int(self._offer_index(raw, pos))}
            for pref in DEFAULT_WEAPON_PREFS:
                for pos, raw in opts:
                    if _matches_pref(raw, pref):
                        return {"action": "pick", "index": int(self._offer_index(raw, pos))}
            pos, raw = opts[0]
            return {"action": "pick", "index": int(self._offer_index(raw, pos))}

        if kind == "difficulty":
            scored: list[tuple[int, int]] = []
            for pos, raw in opts:
                idx = self._offer_index(raw, pos)
                danger_val: int | None = None
                for key in ("danger", "difficulty", "level"):
                    if key in raw:
                        try:
                            danger_val = int(float(raw[key]))
                            break
                        except (TypeError, ValueError):
                            pass
                if danger_val is None:
                    opt_id = str(raw.get("id", "") or "")
                    match = re.search(r"(\d+)(?!.*\d)", opt_id)
                    if match:
                        try:
                            danger_val = int(match.group(1))
                        except ValueError:
                            danger_val = None
                if danger_val is None:
                    continue
                scored.append((danger_val, idx))
            if scored:
                exact = [idx for danger, idx in scored if danger == self.target_danger]
                if exact:
                    return {"action": "pick", "index": int(exact[0])}
                below = [(danger, idx) for danger, idx in scored if danger <= self.target_danger]
                if below:
                    below.sort(key=lambda pair: (pair[0], -pair[1]))
                    return {"action": "pick", "index": int(below[-1][1])}
                scored.sort(key=lambda pair: (pair[0], pair[1]))
                return {"action": "pick", "index": int(scored[0][1])}
            pos, raw = opts[0]
            return {"action": "pick", "index": int(self._offer_index(raw, pos))}

        pos, raw = opts[0]
        return {"action": "pick", "index": int(self._offer_index(raw, pos))}


__all__ = [
    "AVOID_HEXTECH_IDS",
    "STICKY_FINGERS_ID",
    "effective_avoid_hextech_ids",
    "CHAR_WEAPON_PREFS",
    "CollectorPolicy",
    "DEFAULT_TARGET_CHARS",
    "DEFAULT_WEAPON_PREFS",
]
