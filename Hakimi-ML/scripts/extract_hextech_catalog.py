"""Extract the Untargetable-Hextech augment catalog into a deterministic JSON file.

The script reads the Untargetable-Hextech Workshop zip, parses every
``mods-unpacked/Untargetable-Hextech/augments/**/augment.json`` entry, builds a
deterministic 32-dimensional prior feature vector per augment, and writes
``data/hextech_catalog.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import zipfile
from pathlib import Path
from typing import Any, Iterable

CATALOG_FEAT_DIM = 32

DEFAULT_ZIP_PATH = Path(
    r"C:\XboxGames\Brotato\steam_settings\mods\3805528237\Untargetable-Hextech.zip"
)
DEFAULT_OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "hextech_catalog.json"

AUGMENTS_PREFIX = "mods-unpacked/Untargetable-Hextech/augments/"
AUGMENT_FILENAME = "augment.json"

TIER_ORDER: tuple[str, ...] = ("silver", "gold", "prismatic")

SCALING_CHANNELS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("max_hp", ("stat_max_hp",)),
    ("armor", ("stat_armor",)),
    ("dodge", ("stat_dodge",)),
    ("speed", ("stat_speed",)),
    ("melee", ("stat_melee_damage",)),
    ("ranged", ("stat_ranged_damage",)),
    ("elemental", ("stat_elemental_damage",)),
    ("attack_speed", ("stat_attack_speed",)),
    ("crit", ("stat_crit_chance", "stat_crit")),
    ("engineering", ("stat_engineering",)),
    ("luck", ("stat_luck",)),
    ("harvesting", ("stat_harvesting",)),
    ("curse", ("stat_curse",)),
    ("lifesteal", ("stat_lifesteal",)),
    ("hp_regen", ("stat_hp_regen", "stat_hp_regeneration")),
    ("range", ("stat_range",)),
)

MECHANIC_TAGS: tuple[str, ...] = (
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

MECHANIC_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "dash": (
        re.compile(r"\bdash(?:es|ed|ing)?\b", re.IGNORECASE),
        re.compile(r"冲刺|突进|闪现"),
    ),
    "shield": (
        re.compile(r"\bshield(?:s|ed|ing)?\b", re.IGNORECASE),
        re.compile(r"\bbarrier\b|\binvincib\w*", re.IGNORECASE),
        re.compile(r"\bimmune\b", re.IGNORECASE),
        re.compile(r"护盾|格挡|免疫|无敌"),
    ),
    "turret": (
        re.compile(r"\bturrets?\b|\blandmines?\b|\bstructures?\b|\btowers?\b", re.IGNORECASE),
        re.compile(r"wandering bots?|\bbots?\b", re.IGNORECASE),
        re.compile(r"炮塔|地雷|建筑|防御塔|无人机"),
    ),
    "explosion": (
        re.compile(r"\bexplos\w*", re.IGNORECASE),
        re.compile(r"inferno bomb", re.IGNORECASE),
        re.compile(r"爆炸|爆破"),
    ),
    "burn": (
        re.compile(r"\bburn(?:s|ed|ing)?\b|\bignite\w*", re.IGNORECASE),
        re.compile(r"\bfire\s+puddles?\b|\bflames?\b|\bfire\b", re.IGNORECASE),
        re.compile(r"灼烧|燃烧|火焰|点燃"),
    ),
    "economy": (
        re.compile(r"\bmaterials?\b|\bgold\b|\bshop(?:s|ping)?\b", re.IGNORECASE),
        re.compile(r"\bcash\s+back\b|\brecycl\w*|\binterest\b", re.IGNORECASE),
        re.compile(r"材料|金币|商店|回收|利息"),
    ),
    "reroll": (
        re.compile(r"\bre-?roll(?:s|ed|ing)?\b", re.IGNORECASE),
        re.compile(r"重随|刷新|重新随机"),
    ),
    "on_hit": (
        re.compile(r"\bon[- ]?hit\b", re.IGNORECASE),
        re.compile(r"\bweapon\s+hits?\b|\bwhen\s+(?:you|your\s+weapons?)\s+hits?\b", re.IGNORECASE),
        re.compile(r"命中|击中|攻击命中"),
    ),
    "kill_stack": (
        re.compile(r"\bkill(?:s|ed|ing)?\b|\bdeaths?\b", re.IGNORECASE),
        re.compile(r"\bwhen\s+an?\s+enem(?:y|ies)\s+die[sd]?\b|\benem(?:y|ies)\s+dies?\b", re.IGNORECASE),
        re.compile(r"击杀|死亡|斩杀"),
    ),
    "hp_cost": (
        re.compile(r"\bcosts?\s+(?:\d+%?\s+)?(?:max\s+)?hp\b", re.IGNORECASE),
        re.compile(r"\b(?:lose|sacrifice|spend|pay)\s+(?:\d+%?\s+)?(?:max\s+)?hp\b", re.IGNORECASE),
        re.compile(r"消耗.*生命|失去.*生命|牺牲.*生命|生命值.*消耗"),
    ),
    "tree": (
        re.compile(r"\btrees?\b|\bforest\b|\bgardens?\b", re.IGNORECASE),
        re.compile(r"树|森林|花园"),
    ),
    "melee_affinity": (
        re.compile(r"\bmelee\b", re.IGNORECASE),
        re.compile(r"近战"),
    ),
    "ranged_affinity": (
        re.compile(r"\branged\b|\bbow\b|\bgun\b|\bshot\b", re.IGNORECASE),
        re.compile(r"远程|枪"),
    ),
}

SCALING_RE = re.compile(r"\{scaling:([A-Za-z0-9_]+):([-+]?(?:\d+(?:\.\d*)?|\.\d+))\}")


def feature_names() -> list[str]:
    """Return the ordered 32 feature names matching catalog prior vectors."""
    names = [f"tier_{tier}" for tier in TIER_ORDER]
    names.extend(f"scale_{channel}" for channel, _ in SCALING_CHANNELS)
    names.extend(f"mech_{tag}" for tag in MECHANIC_TAGS)
    assert len(names) == CATALOG_FEAT_DIM
    return names


FEATURE_NAMES: list[str] = feature_names()


def _parse_scaling_from_text(text: str) -> dict[str, float]:
    scaling: dict[str, float] = {}
    for match in SCALING_RE.finditer(text or ""):
        stat = match.group(1)
        try:
            factor = float(match.group(2))
        except ValueError:
            continue
        scaling[stat] = scaling.get(stat, 0.0) + factor
    return scaling


def extract_scaling(description_en: str, description_zh: str) -> dict[str, float]:
    """Extract ``{scaling:stat:factor}`` entries, preferring English values.

    Both descriptions are parsed so entries only present in one locale are
    preserved, while duplicate keys are not double-counted.
    """
    en_scaling = _parse_scaling_from_text(description_en or "")
    zh_scaling = _parse_scaling_from_text(description_zh or "")
    merged = dict(en_scaling)
    for stat, factor in zh_scaling.items():
        merged.setdefault(stat, factor)
    return dict(sorted(merged.items()))


def _flatten_capabilities(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for key, nested in value.items():
            yield str(key)
            yield from _flatten_capabilities(nested)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _flatten_capabilities(item)
    elif value is not None:
        yield str(value)


def _feature_vector(
    *,
    tier: str,
    scaling: dict[str, float],
    stats: dict[str, Any] | None,
    text: str,
) -> list[float]:
    feat: list[float] = [0.0] * CATALOG_FEAT_DIM
    offset = 0

    # Tier one-hot (3)
    tier_norm = tier.strip().lower() if isinstance(tier, str) else ""
    if tier_norm in TIER_ORDER:
        feat[offset + TIER_ORDER.index(tier_norm)] = 1.0
    offset += len(TIER_ORDER)

    # Stat scaling presence/strength (16)
    stats_dict = stats if isinstance(stats, dict) else {}
    for channel, stat_keys in SCALING_CHANNELS:
        total = 0.0
        for key in stat_keys:
            if key in scaling:
                total += abs(float(scaling[key]))
            stat_value = stats_dict.get(key)
            if isinstance(stat_value, (int, float)):
                total += abs(float(stat_value)) / 100.0
        feat[offset] = math.tanh(total)
        offset += 1

    # Mechanic tags (13)
    for tag in MECHANIC_TAGS:
        matched = any(pattern.search(text) for pattern in MECHANIC_PATTERNS[tag])
        feat[offset] = 1.0 if matched else 0.0
        offset += 1

    assert offset == CATALOG_FEAT_DIM
    return feat


def _build_text(entry: dict[str, Any]) -> str:
    parts: list[str] = [
        str(entry.get("id", "")),
        str(entry.get("name_en", "")),
        str(entry.get("name_zh", "")),
        str(entry.get("description_en", "")),
        str(entry.get("description_zh", "")),
    ]
    parts.extend(_flatten_capabilities(entry.get("capabilities")))
    stats = entry.get("stats")
    if isinstance(stats, dict):
        parts.extend(str(key) for key in stats.keys())
    return "\n".join(part for part in parts if part)


def extract_catalog(zip_path: Path = DEFAULT_ZIP_PATH) -> dict[str, Any]:
    if not zip_path.exists():
        raise FileNotFoundError(f"Hextech zip not found: {zip_path}")

    entries: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "r") as archive:
        names = sorted(
            name
            for name in archive.namelist()
            if name.startswith(AUGMENTS_PREFIX)
            and name.endswith(f"/{AUGMENT_FILENAME}")
            and name.count("/") >= AUGMENTS_PREFIX.count("/") + 2
        )
        for name in names:
            raw = json.loads(archive.read(name).decode("utf-8"))
            aug_id = str(raw["id"])
            tier = str(raw.get("tier", "")).lower()
            name_zh = str(raw.get("name_zh", ""))
            name_en = str(raw.get("name_en", ""))
            description_en = str(raw.get("description_en", "") or "")
            description_zh = str(raw.get("description_zh", "") or "")
            capabilities = raw.get("capabilities")
            if not isinstance(capabilities, dict):
                capabilities = {}
            stats = raw.get("stats")
            if not isinstance(stats, dict):
                stats = {}
            scaling = extract_scaling(description_en, description_zh)
            feat = _feature_vector(
                tier=tier,
                scaling=scaling,
                stats=stats,
                text=_build_text(raw),
            )
            entries.append(
                {
                    "id": aug_id,
                    "tier": tier,
                    "name_zh": name_zh,
                    "name_en": name_en,
                    "capabilities": capabilities,
                    "scaling": scaling,
                    "feat": feat,
                }
            )

    entries.sort(key=lambda entry: entry["id"])
    id_to_idx = {entry["id"]: idx for idx, entry in enumerate(entries)}

    return {
        "augments": entries,
        "id_to_idx": id_to_idx,
        "feat_dim": CATALOG_FEAT_DIM,
        "feature_names": list(FEATURE_NAMES),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", dest="zip_path", type=Path, default=DEFAULT_ZIP_PATH)
    parser.add_argument("--out", dest="out_path", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    catalog = extract_catalog(args.zip_path)
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    with args.out_path.open("w", encoding="utf-8") as handle:
        json.dump(catalog, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    tier_counts: dict[str, int] = {}
    for entry in catalog["augments"]:
        tier_counts[entry["tier"]] = tier_counts.get(entry["tier"], 0) + 1
    print(
        f"Wrote {len(catalog['augments'])} augments "
        f"(feat_dim={catalog['feat_dim']}, tiers={tier_counts}) -> {args.out_path}"
    )


if __name__ == "__main__":
    main()
