"""Extract exact Brotato zone_1_crash wave schedules, enemy stats, and difficulty scaling.

Reads directly from ``C:\\XboxGames\\Brotato\\Brotato.pck`` (read-only) and combines
official ``difficulty_0..6`` multipliers with ``Untargetable-Hextech`` scaling
rules (danger 7 = Hextech Nightmare 182%, danger 8 = Hextech Pollution,
danger 9 = Hextech Nightmare) into ``Hakimi-ML/data/wave_profiles.json``.
"""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path
from typing import Any

DEFAULT_PCK = Path(r"C:\XboxGames\Brotato\Brotato.pck")
ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "wave_profiles.json"

_EXT_RE = re.compile(
    r'^\[ext_resource\s+path="([^"]+)"\s+type="[^"]+"\s+id=(\d+)\]', re.M
)
_KV_RE = re.compile(r"^([a-zA-Z0-9_]+)\s*=\s*(.+)$")


def read_pck_entries(pck_path: Path) -> tuple[Any, dict[str, tuple[int, int]]]:
    f = open(pck_path, "rb")
    magic = f.read(4)
    if magic != b"GDPC":
        f.close()
        raise ValueError(f"Unsupported PCK magic {magic!r} in {pck_path}")
    f.seek(20 + 64)
    file_count = struct.unpack("<I", f.read(4))[0]
    entries: dict[str, tuple[int, int]] = {}
    for _ in range(file_count):
        plen = struct.unpack("<I", f.read(4))[0]
        path = f.read(plen).rstrip(b"\x00").decode("utf-8", errors="ignore")
        offset, size = struct.unpack("<QQ", f.read(16))
        f.seek(16, 1)
        entries[path] = (offset, size)
    return f, entries


def _read_text(f: Any, entries: dict[str, tuple[int, int]], path: str) -> str:
    off, sz = entries[path]
    f.seek(off)
    return f.read(sz).decode("utf-8", errors="ignore")


def _parse_tres(text: str) -> tuple[dict[str, str], dict[str, str]]:
    exts: dict[str, str] = {}
    for m in _EXT_RE.finditer(text):
        exts[m.group(2)] = m.group(1)
    props: dict[str, str] = {}
    in_resource = False
    for raw in text.splitlines():
        line = raw.strip()
        if line == "[resource]":
            in_resource = True
            continue
        if line.startswith("[") and in_resource:
            break
        if not in_resource:
            continue
        m = _KV_RE.match(line)
        if m:
            props[m.group(1)] = m.group(2).strip()
    return exts, props


def _as_float(val: str | None, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _as_int(val: str | None, default: int = 0) -> int:
    return int(round(_as_float(val, float(default))))


def _as_bool(val: str | None, default: bool = False) -> bool:
    if val is None:
        return default
    s = val.strip().lower()
    if s == "true":
        return True
    if s == "false":
        return False
    return default


def _as_str(val: str | None, default: str = "") -> str:
    if val is None:
        return default
    return val.strip().strip('"')


def _parse_ext_list(val: str | None, exts: dict[str, str]) -> list[str]:
    if not val:
        return []
    return [exts[eid] for eid in re.findall(r"ExtResource\(\s*(\d+)\s*\)", val) if eid in exts]


def _classify_enemy(scene_path: str, tscn_text: str, enemy_id: str) -> dict[str, bool]:
    low_path = scene_path.lower()
    low_id = enemy_id.lower()
    low_txt = tscn_text.lower()
    is_boss = ("/boss" in low_path) or ("boss" in low_id)
    is_elite = ("/elite" in low_path) or ("elite" in low_id)
    ranged_tokens = (
        "spitter", "shoot", "projectile", "lamprey", "turret", "laser", "bullet",
        "wizard", "healer", "summoner", "loot", "puffer", "squid", "clam",
    )
    charger_tokens = (
        "charger", "bruiser", "bull", "horned", "dash", "charge", "ram", "rhino",
        "anglerfish", "shark", "pursuer", "slasher",
    )
    is_ranged = any(t in low_id or t in low_path for t in ranged_tokens) or (
        "shooting" in low_txt or "projectile" in low_txt or "can_shoot = true" in low_txt
    )
    is_charger = any(t in low_id or t in low_path for t in charger_tokens) or (
        "charging" in low_txt or "charge_speed" in low_txt
    )
    return {
        "is_boss": is_boss,
        "is_elite": is_elite,
        "is_ranged": is_ranged and not is_boss,
        "is_charger": is_charger and not is_boss,
    }


def _parse_difficulties(f: Any, entries: dict[str, tuple[int, int]]) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for d in range(7):
        if d == 6:
            prefix = "res://items/difficulties/6-Nightmare/"
        else:
            prefix = f"res://items/difficulties/{d}/"
        effs = sorted(p for p in entries if p.startswith(prefix) and "effect_" in p and p.endswith(".tres"))
        hp_pct = 0.0
        dmg_pct = 0.0
        spd_pct = 0.0
        double_boss = False
        inflation_pct = 0.0
        for p in effs:
            _, props = _parse_tres(_read_text(f, entries, p))
            key = _as_str(props.get("key"))
            val = _as_float(props.get("value"), 0.0)
            if key == "danger_enemy_health":
                hp_pct = val
            elif key == "danger_enemy_damage":
                dmg_pct = val
            elif key == "danger_enemy_speed":
                spd_pct = val
            elif key == "double_boss" and val > 0:
                double_boss = True
            elif key == "inflation_modifier":
                inflation_pct = val
        result[d] = {
            "hp_pct": hp_pct,
            "dmg_pct": dmg_pct,
            "spd_pct": spd_pct,
            "double_boss": double_boss,
            "inflation_pct": inflation_pct,
        }
    return result


def _danger_multipliers(
    diffs: dict[int, dict[str, Any]], danger: int, wave: int
) -> tuple[float, float, float, bool]:
    if danger <= 6:
        spec = diffs.get(danger, diffs[6])
        return (
            1.0 + spec["hp_pct"] / 100.0,
            1.0 + spec["dmg_pct"] / 100.0,
            1.0 + spec["spd_pct"] / 100.0,
            bool(spec["double_boss"]),
        )
    nm = diffs[6]
    nm_hp = 1.0 + nm["hp_pct"] / 100.0
    nm_dmg = 1.0 + nm["dmg_pct"] / 100.0
    nm_spd = 1.0 + nm["spd_pct"] / 100.0
    if danger == 7:
        # HEXTECH_NIGHTMARE_182: health x2.0, damage x2.0, speed x1.5 on top of Nightmare.
        return nm_hp * 2.0, nm_dmg * 2.0, nm_spd * 1.5, True
    if danger == 8:
        # HEXTECH_POLLUTION: linear ramp 1.0 -> 2.0 from wave 1..10 for health & damage; speed 1.0.
        frac = max(0.0, min(1.0, (wave - 1) / 9.0))
        ramp = 1.0 + frac * 1.0
        return nm_hp * ramp, nm_dmg * ramp, nm_spd, True
    # danger >= 9: HEXTECH_NIGHTMARE (same scaling as native Nightmare).
    return nm_hp, nm_dmg, nm_spd, True


def _expected_group_triggers(props: dict[str, str], wave_duration: float) -> tuple[float, list[float]]:
    spawn_chance = max(0.0, min(1.0, _as_float(props.get("spawn_chance"), 1.0)))
    t = max(0.0, _as_float(props.get("spawn_timing"), 0.0))
    repeating = _as_int(props.get("repeating"), 0)
    interval = _as_float(props.get("repeating_interval"), 0.0)
    reduce_int = _as_float(props.get("reduce_repeating_interval"), 0.0)
    min_int = max(0.25, _as_float(props.get("min_repeating_interval"), 1.0))

    times: list[float] = []
    if t <= wave_duration:
        times.append(t)
        if repeating > 0 and interval > 0.0:
            cur_int = interval
            for _ in range(min(repeating, 500)):
                t += cur_int
                if t > wave_duration:
                    break
                times.append(t)
                if reduce_int > 0.0:
                    cur_int = max(min_int, cur_int - reduce_int)
    return spawn_chance, times


def _weighted_percentile(pairs: list[tuple[float, float]], q: float) -> float:
    if not pairs:
        return 0.0
    sorted_pairs = sorted(pairs, key=lambda x: x[0])
    total_w = sum(w for _, w in sorted_pairs)
    if total_w <= 0.0:
        return sorted_pairs[0][0]
    target = total_w * max(0.0, min(1.0, q))
    acc = 0.0
    for val, w in sorted_pairs:
        acc += w
        if acc >= target:
            return val
    return sorted_pairs[-1][0]


def build_wave_profiles(pck_path: Path = DEFAULT_PCK) -> dict[str, Any]:
    f, entries = read_pck_entries(pck_path)
    try:
        # 1. Player base speed
        player_speed = 450.0
        if "res://entities/units/player/player_stats.tres" in entries:
            _, pprops = _parse_tres(_read_text(f, entries, "res://entities/units/player/player_stats.tres"))
            player_speed = _as_float(pprops.get("speed"), 450.0)

        # 2. Difficulties 0..6
        diffs = _parse_difficulties(f, entries)

        # 3. Map every enemy .tscn -> stats & archetype
        enemy_by_scene: dict[str, dict[str, Any]] = {}
        for p in sorted(entries):
            if not (p.startswith("res://entities/units/enemies/") and p.endswith(".tscn")):
                continue
            tscn_txt = _read_text(f, entries, p)
            exts, _ = _parse_tres(tscn_txt)
            stats_path = None
            m_stats = re.search(r"stats\s*=\s*ExtResource\(\s*(\d+)\s*\)", tscn_txt)
            if m_stats and m_stats.group(1) in exts:
                stats_path = exts[m_stats.group(1)]
            if not stats_path or stats_path not in entries:
                continue
            _, sprops = _parse_tres(_read_text(f, entries, stats_path))
            m_eid = re.search(r'enemy_id\s*=\s*"([^"]+)"', tscn_txt)
            enemy_id = m_eid.group(1) if m_eid else Path(p).stem
            flags = _classify_enemy(p, tscn_txt, enemy_id)
            enemy_by_scene[p] = {
                "enemy_id": enemy_id,
                "scene": p,
                "health": _as_float(sprops.get("health"), 10.0),
                "health_inc": _as_float(sprops.get("health_increase_each_wave"), 0.0),
                "damage": _as_float(sprops.get("damage"), 1.0),
                "damage_inc": _as_float(sprops.get("damage_increase_each_wave"), 0.0),
                "speed": _as_float(sprops.get("speed"), 150.0),
                "speed_rand": _as_float(sprops.get("speed_randomization"), 0.0),
                "value": _as_float(sprops.get("value"), 1.0),
                "kb_resist": _as_float(sprops.get("knockback_resistance"), 0.0),
                "base_drop_chance": _as_float(sprops.get("base_drop_chance"), 0.02),
                "item_drop_chance": _as_float(sprops.get("item_drop_chance"), 0.02),
                **flags,
            }

        # 4. Parse zone_1_crash waves 1..20
        raw_waves: dict[int, dict[str, Any]] = {}
        for w in range(1, 21):
            wpath = f"res://zones/zone_1_crash/{w:03d}/wave_{w}.tres"
            if wpath not in entries:
                continue
            wexts, wprops = _parse_tres(_read_text(f, entries, wpath))
            duration = _as_float(wprops.get("wave_duration"), 30.0)
            max_enemies = _as_int(wprops.get("max_enemies"), 100)
            group_paths = _parse_ext_list(wprops.get("groups_data"), wexts)
            groups: list[dict[str, Any]] = []
            for gp in group_paths:
                if gp not in entries:
                    continue
                gexts, gprops = _parse_tres(_read_text(f, entries, gp))
                if _as_bool(gprops.get("is_neutral"), False) or _as_bool(gprops.get("is_loot"), False):
                    continue
                unit_paths = _parse_ext_list(gprops.get("wave_units_data"), gexts)
                units: list[dict[str, Any]] = []
                for up in unit_paths:
                    if up not in entries:
                        continue
                    uexts, uprops = _parse_tres(_read_text(f, entries, up))
                    scene_paths = _parse_ext_list(uprops.get("unit_scene"), uexts)
                    if not scene_paths:
                        continue
                    sp = scene_paths[0]
                    estats = enemy_by_scene.get(sp)
                    if estats is None:
                        continue
                    units.append(
                        {
                            "scene": sp,
                            "min_n": _as_float(uprops.get("min_number"), 1.0),
                            "max_n": _as_float(uprops.get("max_number"), 1.0),
                            "spawn_chance": _as_float(uprops.get("spawn_chance"), 1.0),
                            "stats": estats,
                        }
                    )
                if not units:
                    continue
                groups.append(
                    {
                        "path": gp,
                        "props": gprops,
                        "is_boss": _as_bool(gprops.get("is_boss"), False),
                        "is_horde": _as_bool(gprops.get("is_horde"), False),
                        "min_diff": _as_int(gprops.get("min_difficulty"), 0),
                        "max_diff": _as_int(gprops.get("max_difficulty"), 9999),
                        "min_wave": _as_int(gprops.get("min_wave"), 0),
                        "max_wave": _as_int(gprops.get("max_wave"), 99999),
                        "units": units,
                    }
                )
            raw_waves[w] = {"duration": duration, "max_enemies": max_enemies, "groups": groups}

        # 4b. Parse Crash Zone dynamic W20 bosses (invoker, predator) from zone_crash_data.tres
        crash_boss_stats: list[dict[str, Any]] = []
        zpath = "res://zones/zone_1_crash/zone_crash_data.tres"
        if zpath in entries:
            zexts, zprops = _parse_tres(_read_text(f, entries, zpath))
            for bp in _parse_ext_list(zprops.get("bosses"), zexts):
                if bp not in entries:
                    continue
                bexts, bprops = _parse_tres(_read_text(f, entries, bp))
                sc_paths = _parse_ext_list(bprops.get("unit_scene"), bexts)
                if sc_paths and sc_paths[0] in enemy_by_scene:
                    crash_boss_stats.append(enemy_by_scene[sc_paths[0]])
        if not crash_boss_stats:
            for sp, est in enemy_by_scene.items():
                if "crash_zone/bosses/" in sp:
                    crash_boss_stats.append(est)

        # 5. Compile per-(danger, wave) profiles for danger 0..9
        profiles: dict[str, dict[str, Any]] = {}
        for danger in range(10):
            eff_danger = min(6, danger)
            d_map: dict[str, Any] = {}
            for w in range(1, 21):
                wspec = raw_waves[w]
                duration = float(wspec["duration"])
                hp_mult, dmg_mult, spd_mult, double_boss = _danger_multipliers(diffs, danger, w)

                per_sec = [0.0] * (int(math.ceil(duration)) + 2)
                total_count = 0.0
                total_hp = 0.0
                gold_pool = 0.0
                consumables = 0.0
                crates = 0.0
                boss_count = 0.0
                ranged_n = 0.0
                charger_n = 0.0
                kb_sum = 0.0
                max_hp = 0.0
                max_dmg = 0.0
                max_spd = 0.0
                dmg_sum = 0.0
                spd_sum = 0.0
                spd_pairs: list[tuple[float, float]] = []
                enemy_totals: dict[str, float] = {}

                for g in wspec["groups"]:
                    if not (g["min_diff"] <= eff_danger <= g["max_diff"]):
                        continue
                    if not (g["min_wave"] <= w <= g["max_wave"]):
                        continue
                    if g["is_horde"]:
                        continue
                    g_chance, trigger_times = _expected_group_triggers(g["props"], duration)
                    if not trigger_times or g_chance <= 0.0:
                        continue
                    n_triggers = len(trigger_times)
                    for u in g["units"]:
                        es = u["stats"]
                        avg_n = 0.5 * (u["min_n"] + u["max_n"]) * max(0.0, min(1.0, u["spawn_chance"]))
                        exp_n = avg_n * g_chance * n_triggers
                        if g["is_boss"] and danger >= 5 and double_boss and avg_n < 1.5:
                            # Official double_boss modifier doubles boss spawn on wave 20.
                            pass
                        if exp_n <= 0.0:
                            continue
                        hp_w = max(1.0, (es["health"] + es["health_inc"] * (w - 1)) * hp_mult)
                        dmg_w = max(1.0, (es["damage"] + es["damage_inc"] * (w - 1)) * dmg_mult)
                        spd_w = max(0.0, es["speed"] * spd_mult)

                        total_count += exp_n
                        total_hp += exp_n * hp_w
                        gold_pool += exp_n * max(0.0, es["value"])
                        consumables += exp_n * es["base_drop_chance"]
                        crates += exp_n * es["item_drop_chance"]
                        dmg_sum += exp_n * dmg_w
                        spd_sum += exp_n * spd_w
                        kb_sum += exp_n * es["kb_resist"]
                        spd_pairs.append((spd_w, exp_n))
                        max_hp = max(max_hp, hp_w)
                        max_dmg = max(max_dmg, dmg_w)
                        max_spd = max(max_spd, spd_w)
                        if es["is_ranged"]:
                            ranged_n += exp_n
                        if es["is_charger"]:
                            charger_n += exp_n
                        if g["is_boss"] or es["is_boss"]:
                            boss_count += exp_n
                        eid = es["enemy_id"]
                        enemy_totals[eid] = enemy_totals.get(eid, 0.0) + exp_n
                        for tt in trigger_times:
                            sec = min(len(per_sec) - 1, max(0, int(tt)))
                            per_sec[sec] += avg_n * g_chance

                # Dynamic W20 boss spawn (double_boss=True spawns 2 bosses on D5/D6+).
                if w == 20 and crash_boss_stats:
                    n_bosses = 2.0 if (danger >= 5 and double_boss) else 1.0
                    n_b = float(len(crash_boss_stats))
                    for bs in crash_boss_stats:
                        w_share = n_bosses / n_b
                        hp_w = max(1.0, (bs["health"] + bs["health_inc"] * (w - 1)) * hp_mult)
                        dmg_w = max(1.0, (bs["damage"] + bs["damage_inc"] * (w - 1)) * dmg_mult)
                        spd_w = max(0.0, bs["speed"] * spd_mult)
                        total_count += w_share
                        total_hp += w_share * hp_w
                        gold_pool += w_share * max(0.0, bs["value"])
                        consumables += w_share * bs["base_drop_chance"]
                        crates += w_share * bs["item_drop_chance"]
                        dmg_sum += w_share * dmg_w
                        spd_sum += w_share * spd_w
                        kb_sum += w_share * bs["kb_resist"]
                        spd_pairs.append((spd_w, w_share))
                        max_hp = max(max_hp, hp_w)
                        max_dmg = max(max_dmg, dmg_w)
                        max_spd = max(max_spd, spd_w)
                        boss_count += w_share
                        eid = bs["enemy_id"]
                        enemy_totals[eid] = enemy_totals.get(eid, 0.0) + w_share

                denom = max(total_count, 1e-6)
                peak_rate = max(per_sec) if per_sec else 0.0
                top_enemies = [
                    {"id": k, "count": round(v, 2)}
                    for k, v in sorted(enemy_totals.items(), key=lambda kv: -kv[1])[:6]
                ]
                d_map[str(w)] = {
                    "wave": w,
                    "wave_duration": round(duration, 2),
                    "max_enemies": int(wspec["max_enemies"]),
                    "expected_enemy_count": round(total_count, 2),
                    "peak_spawn_rate": round(peak_rate, 3),
                    "total_wave_hp": round(total_hp, 2),
                    "mean_enemy_hp": round(total_hp / denom, 2),
                    "max_enemy_hp": round(max_hp, 2),
                    "mean_enemy_dmg": round(dmg_sum / denom, 2),
                    "max_enemy_dmg": round(max_dmg, 2),
                    "mean_enemy_speed": round(spd_sum / denom, 2),
                    "p90_enemy_speed": round(_weighted_percentile(spd_pairs, 0.90), 2),
                    "max_enemy_speed": round(max_spd, 2),
                    "ranged_ratio": round(ranged_n / denom, 4),
                    "charger_ratio": round(charger_n / denom, 4),
                    "mean_kb_resist": round(kb_sum / denom, 4),
                    "expected_gold_pool": round(gold_pool, 2),
                    "expected_consumables": round(consumables, 3),
                    "expected_crates": round(crates, 3),
                    "has_boss": bool(boss_count > 0.0),
                    "boss_count": round(boss_count, 2),
                    "danger_hp_mult": round(hp_mult, 4),
                    "danger_dmg_mult": round(dmg_mult, 4),
                    "danger_speed_mult": round(spd_mult, 4),
                    "top_enemies": top_enemies,
                }
            profiles[str(danger)] = d_map

        return {
            "source_pck": str(pck_path),
            "player_base_speed": player_speed,
            "enemy_count": len(enemy_by_scene),
            "difficulties": {str(k): v for k, v in diffs.items()},
            "profiles": profiles,
        }
    finally:
        f.close()


def main() -> None:
    data = build_wave_profiles()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({data['enemy_count']} enemy scenes, player_base_speed={data['player_base_speed']})")
    print("\n=== Danger Multiplier Summary ===")
    for d in (0, 5, 6, 7, 8, 9):
        p1 = data["profiles"][str(d)]["1"]
        p10 = data["profiles"][str(d)]["10"]
        print(f"  D{d}: W1=({p1['danger_hp_mult']:.2f}x HP, {p1['danger_dmg_mult']:.2f}x DMG, {p1['danger_speed_mult']:.2f}x SPD)  "
              f"W10=({p10['danger_hp_mult']:.2f}x HP, {p10['danger_dmg_mult']:.2f}x DMG, {p10['danger_speed_mult']:.2f}x SPD)")
    print("\n=== Wave Snapshot (D5 vs D6 vs D8) ===")
    for w in (1, 5, 9, 11, 14, 18, 20):
        ws = str(w)
        p5, p6, p8 = data["profiles"]["5"][ws], data["profiles"]["6"][ws], data["profiles"]["8"][ws]
        print(
            f"  W{w:2d} ({p6['wave_duration']:2.0f}s): "
            f"D5[n={p5['expected_enemy_count']:5.1f} hp={p5['total_wave_hp']:8.0f} maxD={p5['max_enemy_dmg']:4.1f} gold={p5['expected_gold_pool']:5.0f}] | "
            f"D6[n={p6['expected_enemy_count']:5.1f} hp={p6['total_wave_hp']:8.0f} maxD={p6['max_enemy_dmg']:4.1f} spd90={p6['p90_enemy_speed']:3.0f} r={p6['ranged_ratio']:.2f} c={p6['charger_ratio']:.2f} gold={p6['expected_gold_pool']:5.0f}] | "
            f"D8[hp={p8['total_wave_hp']:8.0f} maxD={p8['max_enemy_dmg']:4.1f}]"
        )


if __name__ == "__main__":
    main()
