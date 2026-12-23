"""Extract exact Brotato weapons, items, upgrades, characters, and weapon sets.

Reads ``C:\\XboxGames\\Brotato\\Brotato.pck`` (read-only) and writes
``Hakimi-ML/data/economy_db.json``.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_wave_profiles import (
    DEFAULT_PCK,
    _as_bool,
    _as_float,
    _as_int,
    _as_str,
    _parse_ext_list,
    _parse_tres,
    _read_text,
    read_pck_entries,
)

OUT_PATH = ROOT / "data" / "economy_db.json"
_EXT_RE = re.compile(r"ExtResource\(\s*(\d+)\s*\)")


def _parse_str_list(val: str | None) -> list[str]:
    if not val:
        return []
    return re.findall(r'"([^"]+)"', val)


def _parse_scaling(val: str | None) -> list[list[Any]]:
    if not val:
        return []
    try:
        parsed = ast.literal_eval(val)
    except Exception:
        return []
    out: list[list[Any]] = []
    if isinstance(parsed, list):
        for pair in parsed:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                out.append([str(pair[0]), float(pair[1])])
    return out


def _parse_effects(f: Any, entries: dict[str, tuple[int, int]], eff_paths: list[str]) -> list[list[Any]]:
    effects: list[list[Any]] = []
    for ep in eff_paths:
        if ep not in entries or not ep.endswith(".tres"):
            continue
        _, props = _parse_tres(_read_text(f, entries, ep))
        key = _as_str(props.get("key"))
        if not key or not key.startswith("stat_"):
            continue
        val = _as_float(props.get("value"), 0.0)
        if abs(val) <= 1e-9:
            continue
        # Only keep standard flat/additive stat effects (storage_method 0 or absent).
        sm = _as_int(props.get("storage_method"), 0)
        if sm == 0:
            effects.append([key, val])
    return effects


def _parse_nested_ext_lists(val: str | None, exts: dict[str, str]) -> list[list[str]]:
    """Parse ``[ [ ExtResource( 1 ) ], [ ExtResource( 2 ) ] ]`` into path lists."""
    if not val:
        return []
    # Match each inner [...] bracket group
    inner_groups = re.findall(r"\[([^\[\]]*)\]", val)
    if inner_groups and val.strip().startswith("[["):
        return [
            [exts[eid] for eid in _EXT_RE.findall(grp) if eid in exts]
            for grp in inner_groups
        ]
    # Also handle spaces: "[ [ ... ], [ ... ] ]"
    stripped = val.strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        body = stripped[1:-1]
        sub_groups = re.findall(r"\[([^\[\]]*)\]", body)
        if sub_groups:
            return [
                [exts[eid] for eid in _EXT_RE.findall(grp) if eid in exts]
                for grp in sub_groups
            ]
    return []


def build_economy_db(pck_path: Path = DEFAULT_PCK) -> dict[str, Any]:
    f, entries = read_pck_entries(pck_path)
    try:
        # 1. Weapon sets
        sets_by_path: dict[str, str] = {}
        sets_out: dict[str, dict[str, Any]] = {}
        for p in sorted(k for k in entries if k.startswith("res://items/sets/") and k.endswith("_data.tres")):
            exts, props = _parse_tres(_read_text(f, entries, p))
            sid = _as_str(props.get("my_id"))
            if not sid:
                continue
            sets_by_path[p] = sid
            bonus_groups = _parse_nested_ext_lists(props.get("set_bonuses"), exts)
            bonuses: dict[str, list[list[Any]]] = {}
            for idx, grp_paths in enumerate(bonus_groups):
                effs = _parse_effects(f, entries, grp_paths)
                if effs:
                    bonuses[str(idx + 2)] = effs
            sets_out[sid] = {"id": sid, "bonuses": bonuses}

        # 2. Weapons (first pass: collect paths -> my_id)
        weapon_paths = sorted(k for k in entries if k.startswith("res://weapons/") and k.endswith("_data.tres"))
        weapon_id_by_path: dict[str, str] = {}
        raw_weapons: list[tuple[str, dict[str, str], dict[str, str]]] = []
        for p in weapon_paths:
            exts, props = _parse_tres(_read_text(f, entries, p))
            wid = _as_str(props.get("my_id"))
            if not wid:
                continue
            weapon_id_by_path[p] = wid
            raw_weapons.append((p, exts, props))

        weapons_out: dict[str, dict[str, Any]] = {}
        for p, exts, props in raw_weapons:
            my_id = _as_str(props.get("my_id"))
            weapon_id = _as_str(props.get("weapon_id"), my_id)
            tier = _as_int(props.get("tier"), 0)
            value = _as_int(props.get("value"), 15)
            wtype_num = _as_int(props.get("type"), 0)
            wtype = "ranged" if wtype_num == 1 or "/ranged/" in p else "melee"
            is_cursed = _as_bool(props.get("is_cursed"), False)
            is_meca = _as_bool(props.get("is_meca"), False)
            is_mutant = _as_bool(props.get("is_mutant"), False)
            unlocked = _as_bool(props.get("unlocked_by_default"), True)
            set_paths = _parse_ext_list(props.get("sets"), exts)
            set_ids = [sets_by_path[sp] for sp in set_paths if sp in sets_by_path]
            upg_paths = _parse_ext_list(props.get("upgrades_into"), exts)
            upgrades_into = weapon_id_by_path.get(upg_paths[0], "") if upg_paths else ""
            effs = _parse_effects(f, entries, _parse_ext_list(props.get("effects"), exts))

            stats_paths = _parse_ext_list(props.get("stats"), exts)
            base_dmg = 5.0
            cd_sec = 0.5
            max_range = 150.0
            scaling: list[list[Any]] = []
            if stats_paths and stats_paths[0] in entries:
                _, sprops = _parse_tres(_read_text(f, entries, stats_paths[0]))
                base_dmg = max(1.0, _as_float(sprops.get("damage"), 5.0))
                cd_raw = _as_float(sprops.get("cooldown"), 30.0)
                # Brotato stores weapon cooldown in 60Hz ticks (e.g., smg=4 -> 0.067s).
                cd_sec = max(0.05, cd_raw / 60.0)
                if wtype == "melee":
                    # Melee weapons also spend attack swing time; approximate realistic cycle.
                    cd_sec = max(cd_sec, cd_sec + 0.25)
                max_range = max(50.0, _as_float(sprops.get("max_range"), 150.0))
                scaling = _parse_scaling(sprops.get("scaling_stats"))

            weapons_out[my_id] = {
                "id": my_id,
                "weapon_id": weapon_id,
                "tier": tier,
                "price": max(1, value),
                "type": wtype,
                "sets": set_ids,
                "upgrades_into": upgrades_into,
                "base_damage": round(base_dmg, 2),
                "cooldown": round(cd_sec, 4),
                "range": round(max_range, 1),
                "scaling": scaling,
                "effects": effs,
                "is_cursed": is_cursed,
                "is_meca": is_meca,
                "is_mutant": is_mutant,
                "unlocked_by_default": unlocked,
            }

        # 3. Items
        items_out: dict[str, dict[str, Any]] = {}
        for p in sorted(k for k in entries if k.startswith("res://items/all/") and k.endswith("_data.tres")):
            exts, props = _parse_tres(_read_text(f, entries, p))
            iid = _as_str(props.get("my_id"))
            if not iid:
                continue
            effs = _parse_effects(f, entries, _parse_ext_list(props.get("effects"), exts))
            items_out[iid] = {
                "id": iid,
                "tier": _as_int(props.get("tier"), 0),
                "price": max(1, _as_int(props.get("value"), 15)),
                "max_nb": _as_int(props.get("max_nb"), -1),
                "tags": _parse_str_list(props.get("tags")),
                "effects": effs,
                "can_be_looted": _as_bool(props.get("can_be_looted"), True),
                "unlocked_by_default": _as_bool(props.get("unlocked_by_default"), True),
                "is_cursed": _as_bool(props.get("is_cursed"), False),
                "min_difficulty": _as_int(props.get("minimum_difficulty"), 0),
            }

        # 4. Upgrades
        upgrades_out: dict[str, dict[str, Any]] = {}
        for p in sorted(k for k in entries if k.startswith("res://items/upgrades/") and k.endswith("_data.tres")):
            exts, props = _parse_tres(_read_text(f, entries, p))
            uid = _as_str(props.get("my_id"))
            if not uid:
                continue
            effs = _parse_effects(f, entries, _parse_ext_list(props.get("effects"), exts))
            upgrades_out[uid] = {
                "id": uid,
                "upgrade_id": _as_str(props.get("upgrade_id"), uid),
                "tier": _as_int(props.get("tier"), 0),
                "effects": effs,
            }

        # 5. Characters
        chars_out: dict[str, dict[str, Any]] = {}
        for p in sorted(k for k in entries if k.startswith("res://items/characters/") and k.endswith("_data.tres")):
            exts, props = _parse_tres(_read_text(f, entries, p))
            cid = _as_str(props.get("my_id"))
            if not cid:
                continue
            effs = _parse_effects(f, entries, _parse_ext_list(props.get("effects"), exts))
            sw_paths = _parse_ext_list(props.get("starting_weapons"), exts)
            sw_ids = [weapon_id_by_path[sp] for sp in sw_paths if sp in weapon_id_by_path]
            weapon_slots = 6
            for ep in _parse_ext_list(props.get("effects"), exts):
                if ep in entries:
                    _, eprops = _parse_tres(_read_text(f, entries, ep))
                    ek = _as_str(eprops.get("key"))
                    if ek == "weapon_slot":
                        weapon_slots = max(0, _as_int(eprops.get("value"), 6))
            chars_out[cid] = {
                "id": cid,
                "effects": effs,
                "starting_weapons": sw_ids,
                "wanted_tags": _parse_str_list(props.get("wanted_tags")),
                "banned_items": _parse_str_list(props.get("banned_items")),
                "weapon_slots": weapon_slots,
            }

        return {
            "source_pck": str(pck_path),
            "counts": {
                "sets": len(sets_out),
                "weapons": len(weapons_out),
                "items": len(items_out),
                "upgrades": len(upgrades_out),
                "characters": len(chars_out),
            },
            "sets": sets_out,
            "weapons": weapons_out,
            "items": items_out,
            "upgrades": upgrades_out,
            "characters": chars_out,
        }
    finally:
        f.close()


def main() -> None:
    db = build_economy_db()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(db, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    print("Counts:", db["counts"])
    print("Sample weapon_smg_1:", db["weapons"].get("weapon_smg_1"))
    print("Sample item_coffee:", db["items"].get("item_coffee"))
    print("Sample set_gun:", db["sets"].get("set_gun"))
    for cid in ("character_well_rounded", "character_brawler", "character_mage"):
        c = db["characters"].get(cid, {})
        print(f"Sample {cid}: slots={c.get('weapon_slots')} sw={len(c.get('starting_weapons', []))} effs={len(c.get('effects', []))}")


if __name__ == "__main__":
    main()
