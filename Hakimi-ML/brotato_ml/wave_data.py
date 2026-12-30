"""Exact wave/enemy profile loader and dimensionless Player-vs-Wave matchup features."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np

WAVE_MATCHUP_DIM = 24
DEFAULT_PROFILES_PATH = Path(__file__).resolve().parent.parent / "data" / "wave_profiles.json"

ARMOR_K = 15.0
DODGE_CAP = 0.60


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


class WaveProfileTable:
    """In-memory lookup for per-(danger, wave) Brotato/Hextech threat profiles."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.player_base_speed = max(100.0, _finite(payload.get("player_base_speed", 450.0), 450.0))
        self.profiles: dict[int, dict[int, dict[str, Any]]] = {}
        raw_profiles = payload.get("profiles", {})
        if isinstance(raw_profiles, Mapping):
            for dk, wmap in raw_profiles.items():
                try:
                    d_int = int(dk)
                except (TypeError, ValueError):
                    continue
                if not isinstance(wmap, Mapping):
                    continue
                parsed_w: dict[int, dict[str, Any]] = {}
                for wk, info in wmap.items():
                    try:
                        w_int = int(wk)
                    except (TypeError, ValueError):
                        continue
                    if isinstance(info, Mapping):
                        parsed_w[w_int] = dict(info)
                if parsed_w:
                    self.profiles[d_int] = parsed_w

    def get(self, danger: int, wave: int) -> dict[str, Any]:
        d_int = int(danger)
        if not self.profiles:
            return {
                "wave": max(1, int(wave)),
                "wave_duration": 30.0,
                "expected_enemy_count": 30.0,
                "peak_spawn_rate": 2.0,
                "total_wave_hp": max(100.0, 200.0 * max(1, int(wave))),
                "mean_enemy_hp": max(5.0, 10.0 * max(1, int(wave))),
                "max_enemy_hp": max(10.0, 20.0 * max(1, int(wave))),
                "mean_enemy_dmg": max(1.0, 1.5 * max(1, int(wave))),
                "max_enemy_dmg": max(2.0, 3.0 * max(1, int(wave))),
                "mean_enemy_speed": 220.0,
                "p90_enemy_speed": 280.0,
                "max_enemy_speed": 320.0,
                "ranged_ratio": 0.15,
                "charger_ratio": 0.15,
                "mean_kb_resist": 0.2,
                "expected_gold_pool": max(20.0, 25.0 * max(1, int(wave))),
                "expected_consumables": 1.0,
                "expected_crates": 0.5,
                "has_boss": int(wave) >= 20,
                "boss_count": 1.0 if int(wave) >= 20 else 0.0,
            }
        avail_d = sorted(self.profiles.keys())
        if d_int not in self.profiles:
            d_int = min(avail_d, key=lambda x: abs(x - d_int))
        wmap = self.profiles[d_int]
        w_int = max(1, int(wave))
        if w_int in wmap:
            return wmap[w_int]
        max_w = max(wmap.keys())
        if w_int > max_w:
            base = dict(wmap[max_w])
            scale = 1.0 + 0.18 * (w_int - max_w)
            base["wave"] = w_int
            base["total_wave_hp"] = _finite(base.get("total_wave_hp"), 1.0) * scale
            base["mean_enemy_hp"] = _finite(base.get("mean_enemy_hp"), 1.0) * scale
            base["max_enemy_hp"] = _finite(base.get("max_enemy_hp"), 1.0) * scale
            base["mean_enemy_dmg"] = _finite(base.get("mean_enemy_dmg"), 1.0) * (1.0 + 0.10 * (w_int - max_w))
            base["max_enemy_dmg"] = _finite(base.get("max_enemy_dmg"), 1.0) * (1.0 + 0.10 * (w_int - max_w))
            return base
        return wmap[min(wmap.keys())]


@lru_cache(maxsize=4)
def load_wave_profiles(path: str | Path | None = None) -> WaveProfileTable:
    target = Path(path) if path is not None else DEFAULT_PROFILES_PATH
    if not target.exists():
        return WaveProfileTable({})
    payload = json.loads(target.read_text(encoding="utf-8"))
    return WaveProfileTable(payload)


def compute_player_combat_metrics(
    build_state: Mapping[str, Any],
    base_player_speed: float = 450.0,
) -> dict[str, float]:
    """Compute physical player combat stats aligned with ``features.py``."""
    stats = build_state.get("stats") if isinstance(build_state.get("stats"), Mapping) else {}
    max_hp = max(
        1.0,
        _finite(build_state.get("hp_max", 0.0), 0.0),
        10.0 + _finite(stats.get("stat_max_hp", 0.0), 0.0),
    )
    armor = _finite(stats.get("stat_armor", 0.0), 0.0)
    if armor >= 0.0:
        mitigation = armor / (armor + ARMOR_K)
    else:
        mitigation = -((-armor) / ((-armor) + ARMOR_K))
    dodge_raw = _finite(stats.get("stat_dodge", 0.0), 0.0) / 100.0
    dodge_prob = _clamp(dodge_raw, 0.0, DODGE_CAP)
    ehp = max_hp / max(0.15, (1.0 - mitigation) * (1.0 - dodge_prob))

    pct_dmg = _finite(stats.get("stat_damage", 0.0), 0.0) / 100.0
    dmg_mult = max(0.1, 1.0 + pct_dmg)
    atk_spd_pct = _finite(stats.get("stat_attack_speed", 0.0), 0.0) / 100.0
    atk_spd_mult = max(0.2, 1.0 + atk_spd_pct)
    crit_prob = _clamp(_finite(stats.get("stat_crit_chance", 0.0), 0.0) / 100.0, 0.0, 1.0)
    crit_mult = 1.0 + crit_prob * 1.0

    weapons = build_state.get("weapons") if isinstance(build_state.get("weapons"), list) else []
    total_dps = 0.0
    for w in weapons:
        if not isinstance(w, Mapping):
            continue
        base_dmg = max(0.0, _finite(w.get("base_damage", 0.0), 0.0))
        cd = max(0.05, _finite(w.get("cooldown", 1.0), 1.0))
        scaling_bonus = 0.0
        scaling = w.get("scaling")
        if isinstance(scaling, list):
            for pair in scaling:
                if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                    sname = str(pair[0])
                    ratio = _finite(pair[1], 0.0)
                    scaling_bonus += _finite(stats.get(sname, 0.0), 0.0) * ratio
        eff_dmg = max(1.0, (base_dmg + scaling_bonus) * dmg_mult)
        total_dps += (eff_dmg * crit_mult * atk_spd_mult) / cd
    # Small baseline engineering turret DPS contribution if player has engineering.
    eng = max(0.0, _finite(stats.get("stat_engineering", 0.0), 0.0))
    if eng > 0.0:
        total_dps += eng * 0.8

    speed_stat = _finite(stats.get("stat_speed", 0.0), 0.0)
    move_speed_px = max(100.0, base_player_speed * max(0.2, 1.0 + speed_stat / 100.0))

    hp_regen = max(0.0, _finite(stats.get("stat_hp_regen", 0.0), 0.0))
    lifesteal = max(0.0, _finite(stats.get("stat_lifesteal", 0.0), 0.0)) / 100.0
    # Approximate regen/s (~0.2 + 0.089 * regen) + rough lifesteal hits/s.
    sustain_per_sec = (0.089 * hp_regen) + min(10.0, len(weapons) * 1.5 * atk_spd_mult) * lifesteal
    harvesting = _finite(stats.get("stat_harvesting", 0.0), 0.0)
    luck = _finite(stats.get("stat_luck", 0.0), 0.0)
    return {
        "total_dps": float(total_dps),
        "ehp": float(ehp),
        "max_hp": float(max_hp),
        "move_speed_px": float(move_speed_px),
        "sustain_per_sec": float(sustain_per_sec),
        "harvesting": float(harvesting),
        "luck": float(luck),
    }


def expected_wave_gold_ceiling(
    build_state: Mapping[str, Any],
    profiles: WaveProfileTable | None = None,
    *,
    target_wave: int | None = None,
    target_danger: int | None = None,
) -> float:
    """Return theoretical wave gold ceiling (enemy material pool + harvesting)."""
    table = profiles if profiles is not None else load_wave_profiles()
    danger = int(target_danger if target_danger is not None else _finite(build_state.get("danger", 6), 6))
    wave = int(target_wave if target_wave is not None else _finite(build_state.get("wave", 1), 1))
    prof = table.get(danger, wave)
    stats = build_state.get("stats") if isinstance(build_state.get("stats"), Mapping) else {}
    harvesting = max(0.0, _finite(stats.get("stat_harvesting", 0.0), 0.0))
    return max(10.0, _finite(prof.get("expected_gold_pool", 25.0), 25.0) + harvesting)


def encode_wave_matchup_features(
    build_state: Mapping[str, Any],
    profiles: WaveProfileTable | None = None,
    *,
    target_wave: int | None = None,
    target_danger: int | None = None,
) -> np.ndarray:
    """Encode 24D exact wave threat + dimensionless player-vs-wave matchup vector."""
    table = profiles if profiles is not None else load_wave_profiles()
    danger = int(target_danger if target_danger is not None else _finite(build_state.get("danger", 6), 6))
    if target_wave is not None:
        wave = max(1, int(target_wave))
    else:
        nw = build_state.get("next_wave")
        if isinstance(nw, Mapping) and nw.get("wave") is not None:
            wave = max(1, int(_finite(nw.get("wave"), 1)))
        else:
            wave = max(1, int(_finite(build_state.get("wave", 1), 1)))

    prof = table.get(danger, wave)
    pm = compute_player_combat_metrics(build_state, base_player_speed=table.player_base_speed)

    dur = max(1.0, _finite(prof.get("wave_duration", 30.0), 30.0))
    exp_cnt = max(0.0, _finite(prof.get("expected_enemy_count", 0.0), 0.0))
    peak_rate = max(0.0, _finite(prof.get("peak_spawn_rate", 0.0), 0.0))
    total_hp = max(1.0, _finite(prof.get("total_wave_hp", 100.0), 100.0))
    mean_hp = max(1.0, _finite(prof.get("mean_enemy_hp", 10.0), 10.0))
    max_hp_e = max(1.0, _finite(prof.get("max_enemy_hp", 10.0), 10.0))
    mean_dmg = max(1.0, _finite(prof.get("mean_enemy_dmg", 1.0), 1.0))
    max_dmg = max(1.0, _finite(prof.get("max_enemy_dmg", 1.0), 1.0))
    mean_spd = max(0.0, _finite(prof.get("mean_enemy_speed", 200.0), 200.0))
    p90_spd = max(0.0, _finite(prof.get("p90_enemy_speed", 250.0), 250.0))
    ranged_ratio = _clamp(_finite(prof.get("ranged_ratio", 0.0), 0.0), 0.0, 1.0)
    charger_ratio = _clamp(_finite(prof.get("charger_ratio", 0.0), 0.0), 0.0, 1.0)
    kb_resist = _clamp(_finite(prof.get("mean_kb_resist", 0.0), 0.0), 0.0, 1.0)
    gold_pool = max(1.0, _finite(prof.get("expected_gold_pool", 20.0), 20.0))

    nw = build_state.get("next_wave")
    next_is_elite = bool(nw.get("is_elite", False)) if isinstance(nw, Mapping) else False
    next_is_horde = bool(nw.get("is_horde", False)) if isinstance(nw, Mapping) else False
    if next_is_elite and prof.get("is_elite") is None:
        total_hp *= 1.35
        max_hp_e *= 3.0
        max_dmg *= 1.35
    elif next_is_horde and prof.get("is_horde") is None:
        exp_cnt *= 1.45
        peak_rate *= 1.45
        total_hp *= 1.35

    # 3-wave lookahead (wave .. wave+2)
    lookahead = [table.get(danger, wave + offset) for offset in (0, 1, 2)]
    max_hp_3w = max(total_hp, max(_finite(p.get("total_wave_hp", 0.0), 0.0) for p in lookahead))
    max_dmg_3w = max(max_dmg, max(_finite(p.get("max_enemy_dmg", 0.0), 0.0) for p in lookahead))
    max_cnt_3w = max(exp_cnt, max(_finite(p.get("expected_enemy_count", 0.0), 0.0) for p in lookahead))
    spike_3w = 1.0 if (
        next_is_elite
        or next_is_horde
        or any(
            bool(p.get("has_boss", False)) or _finite(p.get("expected_enemy_count", 0.0)) >= 120.0
            for p in lookahead
        )
    ) else 0.0

    # Dimensionless physics matchup ratios
    clear_ratio = math.log1p(max(0.0, pm["total_dps"] * dur / total_hp))
    kills_per_sec = math.log1p(max(0.0, pm["total_dps"] / mean_hp))
    htd_max = math.log1p(max(0.0, pm["ehp"] / max_dmg))
    htd_mean = math.log1p(max(0.0, pm["ehp"] / mean_dmg))
    spd_margin = _clamp((pm["move_speed_px"] - p90_spd) / 200.0, -3.0, 3.0)
    sustain_ratio = math.log1p(max(0.0, pm["sustain_per_sec"] * dur / max(pm["max_hp"], 1.0)))

    vec = np.asarray(
        [
            dur / 60.0,
            math.log1p(exp_cnt) / 6.0,
            math.log1p(peak_rate) / 3.0,
            math.log1p(total_hp) / 12.0,
            math.log1p(mean_hp) / 8.0,
            math.log1p(max_hp_e) / 10.0,
            math.log1p(mean_dmg) / 5.0,
            math.log1p(max_dmg) / 5.0,
            mean_spd / 400.0,
            p90_spd / 400.0,
            ranged_ratio,
            charger_ratio,
            clear_ratio,
            kills_per_sec,
            htd_max,
            htd_mean,
            spd_margin,
            sustain_ratio,
            math.log1p(gold_pool) / 8.0,
            kb_resist,
            _clamp(max_hp_3w / total_hp - 1.0, 0.0, 5.0) / 5.0,
            _clamp(max_dmg_3w / max_dmg - 1.0, 0.0, 5.0) / 5.0,
            spike_3w,
            math.log1p(max_cnt_3w) / 6.0,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


__all__ = [
    "DEFAULT_PROFILES_PATH",
    "WAVE_MATCHUP_DIM",
    "WaveProfileTable",
    "compute_player_combat_metrics",
    "encode_wave_matchup_features",
    "expected_wave_gold_ceiling",
    "load_wave_profiles",
]
