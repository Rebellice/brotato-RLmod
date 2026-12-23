"""Extract exact Brotato weapons, items, upgrades, characters, and weapon sets.

Reads ``C:\\XboxGames\\Brotato\\Brotato.pck`` (read-only) and writes
``Hakimi-ML/data/economy_db.json``.
"""

from __future__ import annotations

import ast
import json
import re
import struct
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

# Non-"stat_" engine keys that directly govern player stats or shop/economy rules.
_EXTRA_EFFECT_KEYS: frozenset[str] = frozenset(
    {
        "items_price",
        "xp_gain",
        "pickup_range",
        "free_rerolls",
        "reroll_price",
        "recycling_gains",
        "item_box_recycling_gains",
        "harvesting_growth",
        "gain_pct_gold_start_wave",
        "weapons_price",
    }
)


def _decode_gdc_variant(buf: bytes, pos: int) -> tuple[Any, int]:
    vtype, = struct.unpack_from("<I", buf, pos)
    pos += 4
    flags = vtype >> 16
    t = vtype & 0xFFFF
    if t == 0:
        return None, pos
    if t == 1:
        v, = struct.unpack_from("<I", buf, pos)
        return bool(v), pos + 4
    if t == 2:
        if flags & 1:
            v, = struct.unpack_from("<q", buf, pos)
            return int(v), pos + 8
        v, = struct.unpack_from("<i", buf, pos)
        return int(v), pos + 4
    if t == 3:
        if flags & 1:
            v, = struct.unpack_from("<d", buf, pos)
            return float(v), pos + 8
        v, = struct.unpack_from("<f", buf, pos)
        return float(v), pos + 4
    if t == 4:
        slen, = struct.unpack_from("<I", buf, pos)
        pos += 4
        s = buf[pos : pos + slen].decode("utf-8", errors="replace").rstrip("\x00")
        return s, pos + ((slen + 3) & ~3)
    if t == 14:
        return None, pos + 16
    if t == 18:
        cnt, = struct.unpack_from("<I", buf, pos)
        pos += 4
        cnt &= 0x7FFFFFFF
        d: dict[Any, Any] = {}
        for _ in range(cnt):
            k, pos = _decode_gdc_variant(buf, pos)
            v, pos = _decode_gdc_variant(buf, pos)
            d[k] = v
        return d, pos
    if t == 19:
        cnt, = struct.unpack_from("<I", buf, pos)
        pos += 4
        cnt &= 0x7FFFFFFF
        arr = []
        for _ in range(cnt):
            v, pos = _decode_gdc_variant(buf, pos)
            arr.append(v)
        return arr, pos
    raise ValueError(f"Unhandled Godot variant type {t}")


def _extract_item_groups(f: Any, entries: dict[str, tuple[int, int]]) -> dict[str, list[str]]:
    """Extract the exact ItemService.item_groups dict from Brotato.pck."""
    path = "res://singletons/item_service.gdc"
    if path not in entries:
        return {}
    off, sz = entries[path]
    f.seek(off)
    raw = f.read(sz)
    if raw[:4] != b"GDSC":
        return {}
    _, id_cnt, const_cnt, line_cnt, tok_cnt = struct.unpack_from("<IIIII", raw, 4)
    pos = 24
    idents: list[str] = []
    for _ in range(id_cnt):
        n, = struct.unpack_from("<I", raw, pos)
        pos += 4
        idents.append(bytes((b ^ 0xB6) for b in raw[pos : pos + n]).decode("utf-8", errors="replace").rstrip("\x00"))
        pos += n
    consts: list[Any] = []
    for _ in range(const_cnt):
        v, pos = _decode_gdc_variant(raw, pos)
        consts.append(v)
    pos += line_cnt * 8
    # Parse token stream starting at `var item_groups = { ... }`
    toks: list[tuple[int, Any]] = []
    for _ in range(tok_cnt):
        b0 = raw[pos]
        if b0 & 0x80:
            w, = struct.unpack_from("<I", raw, pos)
            pos += 4
            tk, data = w & 0x7F, w >> 8
            if tk == 1:
                toks.append((1, idents[data] if data < len(idents) else ""))
            elif tk == 2:
                toks.append((2, consts[data] if data < len(consts) else None))
            else:
                toks.append((tk, data))
        else:
            pos += 1
            toks.append((b0, None))
            if b0 == 96:
                break
    # Find identifier "item_groups" followed by "{" (78) ... "}" (79)
    groups: dict[str, list[str]] = {}
    i = 0
    while i < len(toks):
        if toks[i] == (1, "item_groups"):
            j = i + 1
            while j < len(toks) and toks[j][0] != 78:
                j += 1
            if j < len(toks):
                j += 1
                depth = 1
                cur_key: str | None = None
                cur_list: list[str] | None = None
                while j < len(toks) and depth > 0:
                    tk, val = toks[j]
                    if tk == 78:
                        depth += 1
                    elif tk == 79:
                        depth -= 1
                    elif tk == 76 and cur_key is not None:
                        cur_list = []
                    elif tk == 77 and cur_key is not None and cur_list is not None:
                        groups[cur_key] = cur_list
                        cur_key = None
                        cur_list = None
                    elif tk == 2 and isinstance(val, str):
                        if cur_list is not None:
                            cur_list.append(val)
                        elif cur_key is None:
                            cur_key = val
                    j += 1
                break
        i += 1
    return groups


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
        if not key or (not key.startswith("stat_") and key not in _EXTRA_EFFECT_KEYS):
            continue
        if key == "stat_all":
            # weapon_blowgun's stat_all is enemy_percent_damage_taken (debuff).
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
        # 0. Classify ALL .tres resources under weapons/items/dlcs by script type.
        # This captures DLC 1 (Abyssal Terrors), Update 03/04 items without "_data.tres",
        # and base-game variants like crossbow_data_2..4.tres.
        set_paths_all: list[str] = []
        weapon_paths: list[str] = []
        item_paths: list[str] = []
        upgrade_paths: list[str] = []
        char_paths: list[str] = []
        for p in sorted(entries):
            if not p.endswith(".tres"):
                continue
            if not (p.startswith("res://weapons/") or p.startswith("res://items/") or p.startswith("res://dlcs/")):
                continue
            txt = _read_text(f, entries, p)
            if 'weapon_data.gd"' in txt:
                weapon_paths.append(p)
            elif 'item_data.gd"' in txt:
                item_paths.append(p)
            elif 'character_data.gd"' in txt:
                char_paths.append(p)
            elif 'upgrade_data.gd"' in txt:
                upgrade_paths.append(p)
            elif 'set_data.gd"' in txt:
                set_paths_all.append(p)

        item_groups = _extract_item_groups(f, entries)

        # 1. Weapon sets
        sets_by_path: dict[str, str] = {}
        sets_out: dict[str, dict[str, Any]] = {}
        for p in set_paths_all:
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
            can_be_looted = _as_bool(props.get("can_be_looted"), True)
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
                # Exact state_serializer.gd conversion: 60Hz ticks -> seconds (no melee offset, keep 2-tick weapons).
                cd_sec = max(1.0 / 60.0, cd_raw / 60.0)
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
                "can_be_looted": can_be_looted,
                "is_cursed": is_cursed,
                "is_meca": is_meca,
                "is_mutant": is_mutant,
                "unlocked_by_default": unlocked,
            }

        # 3. Items
        items_out: dict[str, dict[str, Any]] = {}
        for p in item_paths:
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
                "is_meca": _as_bool(props.get("is_meca"), False),
                "is_mutant": _as_bool(props.get("is_mutant"), False),
                "min_difficulty": _as_int(props.get("minimum_difficulty"), 0),
            }

        # 4. Upgrades
        upgrades_out: dict[str, dict[str, Any]] = {}
        for p in upgrade_paths:
            exts, props = _parse_tres(_read_text(f, entries, p))
            uid = _as_str(props.get("my_id"))
            if not uid or uid in ("upgrade_to_process", "upgrade_weapon_slot"):
                continue
            effs = _parse_effects(f, entries, _parse_ext_list(props.get("effects"), exts))
            if not effs:
                continue
            upgrades_out[uid] = {
                "id": uid,
                "upgrade_id": _as_str(props.get("upgrade_id"), uid),
                "tier": _as_int(props.get("tier"), 0),
                "effects": effs,
            }

        # 5. Characters (including starting_items, extra_starting_weapon_choices,
        #    stat_gain_mods, banned_upgrades, banned_item_groups, exact weapon_slot)
        chars_out: dict[str, dict[str, Any]] = {}
        for p in char_paths:
            exts, props = _parse_tres(_read_text(f, entries, p))
            cid = _as_str(props.get("my_id"))
            if not cid:
                continue
            eff_paths = _parse_ext_list(props.get("effects"), exts)
            effs = _parse_effects(f, entries, eff_paths)
            sw_paths = _parse_ext_list(props.get("starting_weapons"), exts)
            sw_ids = [weapon_id_by_path[sp] for sp in sw_paths if sp in weapon_id_by_path]
            weapon_slots = 6
            extra_sw = 0
            starting_items: list[str] = []
            stat_gain_mods: dict[str, float] = {}
            for ep in eff_paths:
                if ep not in entries:
                    continue
                eexts, eprops = _parse_tres(_read_text(f, entries, ep))
                ek = _as_str(eprops.get("key"))
                ck = _as_str(eprops.get("custom_key"))
                sm = _as_int(eprops.get("storage_method"), 0)
                eval_f = _as_float(eprops.get("value"), 0.0)
                if ek == "weapon_slot":
                    if sm == 2:
                        weapon_slots = max(0, int(round(eval_f)))
                    else:
                        weapon_slots = max(0, weapon_slots + int(round(eval_f)))
                elif ek == "extra_starting_weapon_choices":
                    extra_sw += int(round(eval_f))
                elif ck == "starting_item" and ek:
                    for _ in range(max(1, int(round(eval_f)))):
                        starting_items.append(ek)
                elif any("stat_gains_modification_effect.gd" in sp for sp in eexts.values()):
                    for sm_stat in _parse_str_list(eprops.get("stats_modified")):
                        stat_gain_mods[sm_stat] = stat_gain_mods.get(sm_stat, 0.0) + eval_f

            banned_groups = _parse_str_list(props.get("banned_item_groups"))
            banned_items = _parse_str_list(props.get("banned_items"))
            chars_out[cid] = {
                "id": cid,
                "effects": effs,
                "starting_weapons": sw_ids,
                "starting_items": starting_items,
                "extra_starting_weapon_choices": extra_sw,
                "stat_gain_mods": stat_gain_mods,
                "wanted_tags": _parse_str_list(props.get("wanted_tags")),
                "banned_items": banned_items,
                "banned_item_groups": banned_groups,
                "banned_upgrades": _parse_str_list(props.get("banned_upgrades")),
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
                "item_groups": len(item_groups),
            },
            "item_groups": item_groups,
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
