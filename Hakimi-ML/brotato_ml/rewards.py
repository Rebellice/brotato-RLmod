"""Progressive wave-scaled reward function and trajectory return computation.

The reward shaping is designed for the Nightmare difficulty (``danger=6``)
offline-to-online RL loop.  Deeper waves yield super-linearly richer
cumulative returns and winning the run carries a large jackpot.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

WAVE_REWARD_GAMMA = 0.96
RETURN_SCALE = 10.0


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if result != result or result in (float("inf"), float("-inf")):
        return default
    return result


def compute_wave_reward(
    wave: int,
    survived: bool,
    won: bool,
    gold_earned: float,
    damage_taken: float,
    max_hp: float,
) -> float:
    """Compute progressive wave-scaled reward for one wave outcome."""
    w = max(1, _as_int(wave, 1))
    r_surv = (1.0 + 0.25 * w + 0.03 * w * w) if survived else 0.0
    r_win = 40.0 if won else 0.0
    expected_gold = 20.0 + 18.0 * w
    r_gold = 0.40 * min(3.0, max(0.0, float(gold_earned) / expected_gold))
    r_dmg = -0.60 * min(
        2.0, max(0.0, float(damage_taken) / max(float(max_hp), 15.0))
    )
    r_death = -max(1.5, 4.0 - 0.15 * w) if (not survived and not won) else 0.0
    return float(r_surv + r_win + r_gold + r_dmg + r_death)


def _normalize_wave_events(
    wave_events: Sequence[Mapping[str, Any]],
) -> list[tuple[int, Mapping[str, Any]]]:
    by_wave: dict[int, Mapping[str, Any]] = {}
    for ev in wave_events:
        if not isinstance(ev, Mapping):
            continue
        wave = _as_int(ev.get("wave", 0), 0)
        by_wave[wave] = ev
    return sorted(by_wave.items(), key=lambda item: item[0])


def compute_episode_returns(
    wave_events: Sequence[Mapping[str, Any]],
    gamma: float = WAVE_REWARD_GAMMA,
) -> dict[int, dict[str, Any]]:
    """Compute per-wave rewards and backward discounted Monte-Carlo returns."""
    ordered = _normalize_wave_events(wave_events)
    if not ordered:
        return {}

    final_wave = ordered[-1][0]
    next_wave_by_wave: dict[int, int] = {}
    for idx, (wave, _) in enumerate(ordered):
        if idx + 1 < len(ordered):
            next_wave_by_wave[wave] = ordered[idx + 1][0]
        else:
            next_wave_by_wave[wave] = final_wave + 1

    per_wave: list[dict[str, Any]] = []
    for wave, ev in ordered:
        result = str(ev.get("result", "") or "").lower()
        won = bool(ev.get("won", result == "won"))
        if result in ("ok", "won") or won:
            survived = True
        elif result == "":
            survived = bool(ev.get("survived", False))
        else:
            survived = False
        gold_earned = _as_float(ev.get("gold_earned", ev.get("gold", 0.0)), 0.0)
        damage_taken = _as_float(ev.get("damage_taken", ev.get("dmg", 0.0)), 0.0)
        bs = ev.get("build_state")
        if not isinstance(bs, Mapping):
            bs = {}
        max_hp = _as_float(bs.get("hp_max", 20.0), 20.0)
        if max_hp <= 0.0:
            max_hp = 20.0
        reward = compute_wave_reward(
            wave=wave,
            survived=survived,
            won=won,
            gold_earned=gold_earned,
            damage_taken=damage_taken,
            max_hp=max_hp,
        )
        per_wave.append(
            {
                "wave": wave,
                "reward": reward,
                "survived": survived,
                "won": won,
            }
        )

    returns: dict[int, dict[str, Any]] = {}
    g_next = 0.0
    total = len(per_wave)
    for idx in range(total - 1, -1, -1):
        entry = per_wave[idx]
        wave = int(entry["wave"])
        reward = float(entry["reward"])
        g_val = reward + float(gamma) * g_next
        g_next = g_val
        is_last = idx == total - 1
        next_wave = next_wave_by_wave[wave]
        rem_waves = max(0, final_wave - wave)
        returns[wave] = {
            "reward": reward,
            "mc_return": float(g_val),
            "survived": bool(entry["survived"]),
            "won": bool(entry["won"]),
            "next_wave": int(next_wave),
            "done": bool(is_last),
            "rem_waves": int(rem_waves),
        }
    return {wave: returns[wave] for wave in sorted(returns.keys())}


def episode_total_return(wave_events: Sequence[Mapping[str, Any]]) -> float:
    """Return the undiscounted sum of wave rewards across ``wave_events``."""
    returns = compute_episode_returns(wave_events)
    return float(sum(float(entry["reward"]) for entry in returns.values()))


__all__ = [
    "RETURN_SCALE",
    "WAVE_REWARD_GAMMA",
    "compute_episode_returns",
    "compute_wave_reward",
    "episode_total_return",
]
