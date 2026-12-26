"""Physics-Informed Combat World Model for Brotato + Hextech.

Predicts wave combat outcomes strictly from pre-combat ``BuildState`` (never
post-wave state) optionally fused with exact Brotato/Hextech wave-threat and
player-vs-wave dimensionless matchup ratios (``wave_data.py``).
"""

from __future__ import annotations

import copy
import math
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..catalog import HextechCatalog
from ..dataset import FEATURE_KEYS, INT_FEATURE_KEYS, load_episode_records
from ..features import (
    CHAR_MECH_DIM,
    CONTEXT_DIM,
    HEXTECH_FEAT_DIM,
    ITEM_TAG_DIM,
    NUM_CHAR_BUCKETS,
    STATS_FEAT_DIM,
    WEAPON_FEAT_DIM,
    apply_hypothetical_hextech,
    apply_hypothetical_starting_weapon,
    encode_build_state,
)
from ..rl_dataset import _canonical_starting_base, _resolve_danger
from ..wave_data import (
    WAVE_MATCHUP_DIM,
    WaveProfileTable,
    encode_wave_matchup_features,
    expected_wave_gold_ceiling,
)
from .rl_agent_net import _masked_pool, _mlp

HIST_DIM = 8
MAX_WAVE_EMB_IDX = 24
DEFAULT_HIST_VEC = np.asarray([0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)


def init_history_state() -> dict[str, float | int]:
    """Create an empty strictly causal prior-wave combat history tracker."""
    return {
        "prev_cnt": 0,
        "ema_dmg": 0.0,
        "ema_hits": 0.0,
        "max_dmg_norm": 0.0,
        "zero_cnt": 0,
        "prev_dmg_norm": 0.0,
        "prev2_dmg_norm": 0.0,
        "prev_gold_ratio": 1.0,
        "prev_dmg_hp_ratio": 0.0,
    }


def history_vector_from_state(st: Mapping[str, float | int]) -> np.ndarray:
    """Encode the current causal tracker (strictly prior waves) as an 8D vector."""
    prev_cnt = int(st.get("prev_cnt", 0))
    has_hist = 1.0 if prev_cnt > 0 else 0.0
    zero_frac = (float(st.get("zero_cnt", 0)) / float(prev_cnt)) if prev_cnt > 0 else 0.5
    return np.asarray(
        [
            has_hist,
            float(st.get("ema_dmg", 0.0)),
            float(st.get("max_dmg_norm", 0.0)),
            zero_frac,
            float(st.get("ema_hits", 0.0)),
            float(st.get("prev2_dmg_norm", 0.0)),
            float(st.get("prev_gold_ratio", 1.0)),
            float(st.get("prev_dmg_hp_ratio", 0.0)),
        ],
        dtype=np.float32,
    )


def update_history_state(
    st: dict[str, float | int],
    *,
    damage_taken: float,
    hits_taken: float,
    gold_earned: float,
    gold_ceiling: float,
    max_hp: float,
) -> None:
    """Advance causal history tracker with a finished wave's outcome."""
    dmg = max(0.0, _finite(damage_taken, 0.0))
    hits = max(0.0, _finite(hits_taken, 0.0))
    gold = max(0.0, _finite(gold_earned, 0.0))
    gceil = max(10.0, _finite(gold_ceiling, 10.0))
    hp = max(1.0, _finite(max_hp, 1.0))
    dn = min(2.0, math.log1p(dmg) / math.log1p(100.0))
    hn = min(2.0, hits / 20.0)
    prev_cnt = int(st.get("prev_cnt", 0))
    if prev_cnt == 0:
        st["ema_dmg"] = dn
        st["ema_hits"] = hn
    else:
        st["ema_dmg"] = 0.5 * dn + 0.5 * float(st["ema_dmg"])
        st["ema_hits"] = 0.5 * hn + 0.5 * float(st["ema_hits"])
    st["max_dmg_norm"] = max(float(st["max_dmg_norm"]), dn)
    if dmg < 0.5:
        st["zero_cnt"] = int(st["zero_cnt"]) + 1
    st["prev2_dmg_norm"] = float(st["prev_dmg_norm"])
    st["prev_dmg_norm"] = dn
    st["prev_gold_ratio"] = min(3.0, gold / gceil)
    st["prev_dmg_hp_ratio"] = min(2.0, dmg / hp)
    st["prev_cnt"] = prev_cnt + 1


def attach_history_features(samples: list[dict[str, Any]]) -> None:
    """Attach ``wave_idx`` and strictly causal ``hist_vec`` (``wave < w`` only)."""
    by_run: dict[str, list[dict[str, Any]]] = {}
    for s in samples:
        by_run.setdefault(str(s.get("run_id", "")), []).append(s)
    for rows in by_run.values():
        rows.sort(key=lambda r: int(r.get("wave", 0)))
        tracker = init_history_state()
        for r in rows:
            r["wave_idx"] = int(max(0, min(MAX_WAVE_EMB_IDX, int(r.get("wave", 0)))))
            r["hist_vec"] = history_vector_from_state(tracker)
            bf = r.get("build_feats") or {}
            sv = bf.get("stats_vec")
            max_hp = (float(sv[0]) * 100.0) if (sv is not None and len(sv) > 0) else 10.0
            update_history_state(
                tracker,
                damage_taken=float(r.get("damage_taken", 0.0)),
                hits_taken=float(r.get("hits_taken", 0.0)),
                gold_earned=float(r.get("gold_earned", 0.0)),
                gold_ceiling=float(r.get("gold_ceiling", 10.0)),
                max_hp=max_hp,
            )


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _iter_jsonl(dirs: Sequence[str | Path]) -> list[Path]:
    paths: list[Path] = []
    seen: set[Path] = set()
    for d in dirs:
        p = Path(d)
        if not p.exists():
            continue
        if p.is_file() and p.suffix == ".jsonl":
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                paths.append(p)
        else:
            for item in sorted(p.rglob("*.jsonl")):
                rp = item.resolve()
                if rp not in seen:
                    seen.add(rp)
                    paths.append(item)
    return paths


def _extract_starting_weapon_offer(records: Sequence[Mapping[str, Any]]) -> tuple[str, dict[str, Any] | None]:
    char_id = ""
    weapon_offer: dict[str, Any] | None = None
    for rec in records:
        rtype = str(rec.get("type", "") or rec.get("event", "") or "")
        if rtype == "run_start":
            if rec.get("character_id"):
                char_id = str(rec["character_id"])
            if rec.get("starting_weapon") and weapon_offer is None:
                weapon_offer = {"id": str(rec["starting_weapon"])}
        elif rtype == "decide_menu" and str(rec.get("kind", "")).lower() == "weapon":
            req = rec.get("request") if isinstance(rec.get("request"), Mapping) else {}
            resp = rec.get("response") if isinstance(rec.get("response"), Mapping) else {}
            if not char_id and req.get("character_id"):
                char_id = str(req["character_id"])
            idx = resp.get("index", rec.get("index"))
            opts = req.get("options") if isinstance(req.get("options"), list) else []
            for pos, opt in enumerate(opts):
                if isinstance(opt, Mapping) and int(_finite(opt.get("index", pos), pos)) == int(_finite(idx, -1)):
                    weapon_offer = dict(opt)
                    break
    return char_id, weapon_offer


def load_combat_wave_samples(
    episodes_dirs: Sequence[str | Path],
    catalog: HextechCatalog,
    profiles: WaveProfileTable,
    *,
    target_danger: int = 6,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract strictly pre-combat BuildState -> wave_end outcome samples.

    Zero target leakage: NEVER uses ``wave_end(w)["build_state"]`` (which is
    recorded after combat finishes). Uses the pre-combat shop ``"go"`` state
    or final decision state strictly preceding ``wave_end(w)``.
    """
    samples: list[dict[str, Any]] = []
    runs_used = 0
    runs_skipped_danger = 0
    runs_skipped_incomplete = 0
    wave_counts: dict[int, int] = {}
    survive_count = 0

    for path in _iter_jsonl(episodes_dirs):
        records = load_episode_records(path)
        if not records:
            continue
        has_run_end = any(
            str(r.get("type", "") or r.get("event", "") or "") == "run_end"
            for r in records
        )
        if not has_run_end:
            runs_skipped_incomplete += 1
            continue
        danger = _resolve_danger(records)
        if danger is None or int(danger) != int(target_danger):
            runs_skipped_danger += 1
            continue

        run_id = path.stem
        for r in records:
            if r.get("run_id"):
                run_id = str(r["run_id"])
                break

        char_id, start_w_offer = _extract_starting_weapon_offer(records)
        if start_w_offer is not None:
            current_state: dict[str, Any] = apply_hypothetical_starting_weapon(
                char_id, start_w_offer, int(target_danger)
            )
        else:
            current_state = _canonical_starting_base(char_id, int(target_danger))

        prev_wave_end_state: dict[str, Any] | None = None
        last_pre_state: dict[str, Any] | None = None
        last_shop_go_state: dict[str, Any] | None = None
        seen_wave_start = False

        for rec in records:
            rtype = str(rec.get("type", "") or rec.get("event", "") or "")
            bs = rec.get("build_state")
            if isinstance(bs, Mapping) and bs:
                if rtype in ("decide_shop", "decide_hextech", "decide_upgrade", "decide_crate"):
                    last_pre_state = copy.deepcopy(dict(bs))
                    seen_wave_start = True
                    if rtype == "decide_hextech":
                        resp = rec.get("response") if isinstance(rec.get("response"), Mapping) else {}
                        act = str(resp.get("action", rec.get("action", "")) or "")
                        if act == "pick":
                            idx = int(_finite(resp.get("index", rec.get("index", -1)), -1))
                            req = rec.get("request") if isinstance(rec.get("request"), Mapping) else {}
                            for pos, off in enumerate(req.get("offers") or []):
                                if isinstance(off, Mapping) and int(_finite(off.get("index", pos), pos)) == idx:
                                    aug_id = str(off.get("id", "") or "")
                                    if aug_id:
                                        last_pre_state = apply_hypothetical_hextech(last_pre_state, aug_id)
                                    break
                    if rtype == "decide_shop":
                        resp = rec.get("response") if isinstance(rec.get("response"), Mapping) else {}
                        act = str(resp.get("action", rec.get("action", "")) or "")
                        if act == "go":
                            last_shop_go_state = copy.deepcopy(last_pre_state)
            if rtype == "wave_end":
                wave = int(_finite(rec.get("wave", 0), 0))
                if wave <= 0:
                    continue
                if last_shop_go_state is not None:
                    pre_state = last_shop_go_state
                elif last_pre_state is not None:
                    pre_state = last_pre_state
                elif prev_wave_end_state is not None:
                    pre_state = copy.deepcopy(prev_wave_end_state)
                    pre_state["wave"] = wave
                else:
                    pre_state = copy.deepcopy(current_state)
                    pre_state["wave"] = wave

                # Ensure wave/danger/next_wave flags reflect entering wave `w`.
                pre_state = copy.deepcopy(pre_state)
                pre_state["danger"] = int(target_danger)
                if prev_wave_end_state is not None and isinstance(prev_wave_end_state.get("next_wave"), Mapping):
                    nw = copy.deepcopy(dict(prev_wave_end_state["next_wave"]))
                    nw["wave"] = wave
                    pre_state["next_wave"] = nw
                else:
                    prof = profiles.get(int(target_danger), wave)
                    pre_state["next_wave"] = {
                        "wave": wave,
                        "is_boss": bool(prof.get("has_boss", False)),
                        "is_elite": False,
                        "is_horde": _finite(prof.get("expected_enemy_count", 0.0)) >= 120.0,
                    }

                result = str(rec.get("result", "") or "").strip().lower()
                survived = 1.0 if result in ("ok", "won") else 0.0
                gold_earned = max(0.0, _finite(rec.get("gold_earned", 0.0), 0.0))
                dmg_taken = max(0.0, _finite(rec.get("damage_taken", 0.0), 0.0))
                hits_taken = max(0.0, _finite(rec.get("hits_taken", 0.0), 0.0))

                feats = encode_build_state(pre_state, catalog)
                wave_phys = encode_wave_matchup_features(
                    pre_state, profiles, target_wave=wave, target_danger=int(target_danger)
                )
                gold_ceil = expected_wave_gold_ceiling(
                    pre_state, profiles, target_wave=wave, target_danger=int(target_danger)
                )

                samples.append(
                    {
                        "run_id": run_id,
                        "wave": wave,
                        "character_id": str(pre_state.get("character_id", char_id) or ""),
                        "build_feats": {k: np.asarray(feats[k]) for k in FEATURE_KEYS},
                        "wave_physics": wave_phys,
                        "gold_ceiling": np.float32(gold_ceil),
                        "survived": np.float32(survived),
                        "gold_earned": np.float32(gold_earned),
                        "damage_taken": np.float32(dmg_taken),
                        "hits_taken": np.float32(hits_taken),
                        "has_shop_go": bool(last_shop_go_state is not None or (wave == 1 and seen_wave_start)),
                    }
                )
                wave_counts[wave] = wave_counts.get(wave, 0) + 1
                survive_count += int(survived > 0.5)

                if isinstance(bs, Mapping) and bs:
                    prev_wave_end_state = copy.deepcopy(dict(bs))
                last_pre_state = None
                last_shop_go_state = None

        runs_used += 1

    # Deduplicate (run_id, wave) preserving first occurrence (earlier dirs take precedence).
    deduped: list[dict[str, Any]] = []
    seen_rw: set[tuple[str, int]] = set()
    duplicates_dropped = 0
    for s in samples:
        key = (str(s.get("run_id", "")), int(s.get("wave", 0)))
        if key in seen_rw:
            duplicates_dropped += 1
            continue
        seen_rw.add(key)
        deduped.append(s)
    samples = deduped
    attach_history_features(samples)

    wave_counts = {}
    survive_count = 0
    for s in samples:
        w = int(s["wave"])
        wave_counts[w] = wave_counts.get(w, 0) + 1
        survive_count += int(float(s["survived"]) > 0.5)

    max_reliable_wave, wave_outcome_counts = compute_max_reliable_wave(samples)
    stats = {
        "runs_used": runs_used,
        "runs_skipped_danger": runs_skipped_danger,
        "runs_skipped_incomplete": runs_skipped_incomplete,
        "duplicates_dropped": duplicates_dropped,
        "total_waves": len(samples),
        "survive_rate": survive_count / max(1, len(samples)),
        "wave_counts": {str(k): v for k, v in sorted(wave_counts.items())},
        "wave_outcome_counts": wave_outcome_counts,
        "max_reliable_wave": int(max_reliable_wave),
    }
    return samples, stats


def wilson_ci(k_surv: int, n: int, z: float = 1.959964) -> tuple[float, float, float]:
    """Return ``(lower, upper, half_width)`` of the Wilson score 95% CI."""
    if n <= 0:
        return 0.0, 1.0, 0.5
    p = float(k_surv) / float(n)
    denom = 1.0 + (z * z) / float(n)
    center = (p + (z * z) / (2.0 * float(n))) / denom
    hw = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * float(n))) / float(n)) / denom
    return max(0.0, center - hw), min(1.0, center + hw), hw


def _one_sided_normal_p(diffs: Sequence[float]) -> float:
    """One-sided paired test p-value for H1: mean(diffs) > 0."""
    n = len(diffs)
    if n < 2:
        return 1.0
    mean = float(sum(diffs)) / float(n)
    var = sum((x - mean) ** 2 for x in diffs) / float(max(1, n - 1))
    sd = math.sqrt(max(0.0, var))
    if sd <= 1e-12:
        return 0.0 if mean > 0.0 else 1.0
    t_stat = mean / (sd / math.sqrt(float(n)))
    return 0.5 * math.erfc(t_stat / math.sqrt(2.0))


def compute_statistical_reliable_wave(
    oof_records: Sequence[Mapping[str, Any]],
    *,
    alpha: float = 0.05,
    max_ci_hw: float = 0.12,
    low_mort_ci_lo: float = 0.95,
    low_mort_max_hw: float = 0.05,
    max_wave: int = 20,
    locked_waves: Sequence[int] | set[int] | None = None,
) -> tuple[int, dict[str, dict[str, Any]]]:
    """Determine highest statistically reliable wave from out-of-fold predictions.

    Monotonic latch: any wave already in ``locked_waves`` stays permanently reliable
    (never re-failed / never regresses). Any newly evaluated wave that passes joins
    the locked set immediately.

    A wave ``w`` passes when:
    - Already in ``locked_waves``: ``reliable = True`` (``reason = "locked"``).
    - Near-certain survival wave (Wilson 95% CI lower >= ``low_mort_ci_lo`` and
      half-width <= ``low_mort_max_hw``): model is NOT significantly worse than
      the train-fold wave-mean baseline (one-sided ``p_worse >= alpha``).
    - Non-trivial mortality wave: Wilson 95% CI half-width <= ``max_ci_hw`` AND
      model significantly beats the train-fold wave-mean baseline in survival BCE
      (one-sided paired test ``mean(BCE_base - BCE_wm) > 0`` and ``p < alpha``).
    """
    locked: set[int] = {int(w) for w in (locked_waves or ()) if 1 <= int(w) <= int(max_wave)}
    by_wave: dict[int, list[tuple[float, float, float]]] = {}
    for rec in oof_records:
        w = int(rec.get("wave", 0))
        if 1 <= w <= int(max_wave):
            y = float(rec.get("survived", 0.0))
            pm = max(1e-5, min(1.0 - 1e-5, float(rec.get("p_wm", 0.5))))
            p0 = max(1e-5, min(1.0 - 1e-5, float(rec.get("p_base", 0.5))))
            by_wave.setdefault(w, []).append((y, pm, p0))

    per_wave: dict[str, dict[str, Any]] = {}
    cutoff = 0
    broken = False
    for w in range(1, int(max_wave) + 1):
        if w in locked:
            per_wave[str(w)] = {
                "n": len(by_wave.get(w, [])),
                "died": 0,
                "surv_rate": 1.0,
                "wilson_lo": 1.0,
                "wilson_hi": 1.0,
                "wilson_hw": 0.0,
                "bce_gain": 0.0,
                "p_better": 0.0,
                "p_worse": 1.0,
                "reliable": True,
                "reason": "locked",
            }
            if not broken:
                cutoff = w
            continue
        rows = by_wave.get(w, [])
        n = len(rows)
        if n == 0:
            broken = True
            continue
        k_surv = int(round(sum(y for y, _, _ in rows)))
        died = n - k_surv
        lo, hi, hw = wilson_ci(k_surv, n)
        diffs = [
            (-(y * math.log(p0) + (1.0 - y) * math.log(1.0 - p0)))
            - (-(y * math.log(pm) + (1.0 - y) * math.log(1.0 - pm)))
            for y, pm, p0 in rows
        ]
        bce_gain = float(sum(diffs)) / float(n)
        p_better = _one_sided_normal_p(diffs)
        p_worse = _one_sided_normal_p([-d for d in diffs])
        is_low_mort = (lo >= float(low_mort_ci_lo)) and (hw <= float(low_mort_max_hw))
        if is_low_mort:
            reliable = (died == 0) or (p_worse >= float(alpha))
            reason = "low_mortality_ok" if reliable else "sig_worse"
        else:
            reliable = (hw <= float(max_ci_hw)) and (bce_gain > 0.0) and (p_better < float(alpha))
            if hw > float(max_ci_hw):
                reason = "ci_too_wide"
            elif bce_gain <= 0.0 or p_better >= float(alpha):
                reason = "not_sig_better"
            else:
                reason = "sig_better"
        if reliable:
            locked.add(w)
        per_wave[str(w)] = {
            "n": int(n),
            "died": int(died),
            "surv_rate": round(float(k_surv) / float(n), 4),
            "wilson_lo": round(lo, 4),
            "wilson_hi": round(hi, 4),
            "wilson_hw": round(hw, 4),
            "bce_gain": round(bce_gain, 5),
            "p_better": round(p_better, 5),
            "p_worse": round(p_worse, 5),
            "reliable": bool(reliable),
            "reason": reason,
        }
        if (not broken) and reliable:
            cutoff = w
        else:
            broken = True
    return max(1, cutoff), per_wave


def compute_max_reliable_wave(
    samples: Sequence[Mapping[str, Any]],
    *,
    min_samples: int = 80,
    min_deaths: int = 5,
    min_pair_deaths: int = 20,
    min_wave: int = 8,
    max_wave: int = 20,
) -> tuple[int, dict[str, dict[str, int]]]:
    """Find the highest wave with sufficient total and death observations.

    Uses per-wave ``min_deaths`` OR adjacent-wave ``min_pair_deaths`` so a single
    naturally low-mortality transition wave (e.g. W8) does not deadlock later waves
    that already have ample samples and deaths (e.g. W9/W10).
    """
    counts: dict[int, dict[str, int]] = {}
    for s in samples:
        w = int(s.get("wave", 0))
        if w < 1 or w > max_wave:
            continue
        entry = counts.setdefault(w, {"total": 0, "survived": 0, "died": 0})
        entry["total"] += 1
        if float(s.get("survived", 0.0)) > 0.5:
            entry["survived"] += 1
        else:
            entry["died"] += 1

    cutoff = int(max_wave)
    for w in range(1, int(max_wave) + 1):
        if w < 5:
            continue
        entry = counts.get(w, {"total": 0, "survived": 0, "died": 0})
        prev_died = counts.get(w - 1, {"died": 0})["died"]
        enough_deaths = (entry["died"] >= int(min_deaths)) or (
            entry["died"] + prev_died >= int(min_pair_deaths)
        )
        if entry["total"] < int(min_samples) or not enough_deaths:
            cutoff = w - 1
            break
    cutoff = max(int(min_wave), min(int(max_wave), cutoff))
    return int(cutoff), {str(k): counts[k] for k in sorted(counts)}


def split_wave_samples_train_val_test(
    samples: Sequence[Mapping[str, Any]],
    *,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic CRC32 run-level 3-way split with zero run leakage."""
    test_cut = int(round(max(0.0, min(0.4, test_frac)) * 100))
    val_cut = test_cut + int(round(max(0.0, min(0.4, val_frac)) * 100))
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    for s in samples:
        rid = str(s.get("run_id", "unknown"))
        bucket = (zlib.crc32(rid.encode("utf-8")) & 0xFFFFFFFF) % 100
        if bucket < test_cut:
            test.append(dict(s))
        elif bucket < val_cut:
            val.append(dict(s))
        else:
            train.append(dict(s))
    return train, val, test


def split_wave_samples_kfold(
    samples: Sequence[Mapping[str, Any]],
    fold_idx: int,
    num_folds: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic CRC32 K-fold split for ensemble members."""
    k = max(2, int(num_folds))
    f = int(fold_idx) % k
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for s in samples:
        rid = str(s.get("run_id", "unknown"))
        if (zlib.crc32(rid.encode("utf-8")) & 0xFFFFFFFF) % k == f:
            val.append(dict(s))
        else:
            train.append(dict(s))
    if not val:
        val = train
    if not train:
        train = val
    return train, val


class CombatWorldModel(nn.Module):
    """Joint BuildState (+ optional 24D wave physics matchup) combat outcome predictor."""

    def __init__(
        self,
        num_augments: int,
        *,
        feat_dim: int = HEXTECH_FEAT_DIM,
        wave_physics_dim: int = WAVE_MATCHUP_DIM,
        d_model: int = 128,
        char_emb_dim: int = 16,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.25,
        use_wave_physics: bool = True,
        use_wave_emb: bool = False,
        wave_emb_dim: int = 16,
        use_hist: bool = False,
    ) -> None:
        super().__init__()
        self.num_augments = int(num_augments)
        self.feat_dim = int(feat_dim)
        self.wave_physics_dim = int(wave_physics_dim)
        self.d_model = int(d_model)
        self.use_wave_physics = bool(use_wave_physics)
        self.use_wave_emb = bool(use_wave_emb)
        self.wave_emb_dim = int(wave_emb_dim)
        self.use_hist = bool(use_hist)
        self.vocab_size = self.num_augments + 2

        self.char_embedding = nn.Embedding(NUM_CHAR_BUCKETS, char_emb_dim)
        self.char_context_encoder = _mlp(
            char_emb_dim + CHAR_MECH_DIM + CONTEXT_DIM, d_model, d_model, dropout
        )
        self.stats_encoder = _mlp(STATS_FEAT_DIM, d_model, d_model, dropout)
        self.item_encoder = _mlp(ITEM_TAG_DIM, d_model, d_model, dropout)
        self.weapon_encoder = _mlp(WEAPON_FEAT_DIM, d_model, d_model, dropout)
        self.weapon_pool_proj = _mlp(d_model * 2, d_model, d_model, dropout)

        self.hextech_id_embedding = nn.Embedding(self.vocab_size, d_model)
        self.hextech_feat_proj = nn.Linear(self.feat_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.hextech_transformer = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False
        )

        self.fusion_query_encoder = _mlp(d_model * 3, d_model, d_model, dropout)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(d_model)
        self.fusion_mlp = _mlp(d_model * 4, d_model, d_model, dropout)
        self.trunk = _mlp(d_model, d_model, d_model, dropout)
        self.trunk_norm = nn.LayerNorm(d_model)

        if self.use_wave_physics:
            extra_wp = (self.wave_emb_dim if self.use_wave_emb else 0) + (HIST_DIM if self.use_hist else 0)
            self.wave_physics_encoder = _mlp(wave_physics_dim + extra_wp, d_model, d_model, dropout)
            self.physics_fuse = _mlp(d_model * 3, d_model, d_model, dropout)
            self.physics_norm = nn.LayerNorm(d_model)
            self.gold_ratio_head = _mlp(d_model, d_model, 1, dropout)
        else:
            self.wave_physics_encoder = None
            self.physics_fuse = None
            self.physics_norm = None
            self.gold_direct_head = _mlp(d_model, d_model, 1, dropout)

        if self.use_wave_emb:
            self.wave_embedding = nn.Embedding(MAX_WAVE_EMB_IDX + 1, self.wave_emb_dim)
            self.wave_bias_res = nn.Embedding(MAX_WAVE_EMB_IDX + 1, 1)
        else:
            self.wave_embedding = None
            self.wave_bias_res = None

        self.survive_head = _mlp(d_model, d_model, 1, dropout)
        self.dmg_head = _mlp(d_model, d_model, 1, dropout)
        self.hits_head = _mlp(d_model, d_model, 1, dropout)

        self._init_weights()
        if self.wave_bias_res is not None:
            nn.init.zeros_(self.wave_bias_res.weight)

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _encode_hextech(
        self, ids: torch.Tensor, feats: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        ids = ids.long().clamp(0, self.vocab_size - 1)
        tokens = self.hextech_id_embedding(ids) + self.hextech_feat_proj(feats)
        valid = mask.bool()
        mask_f = valid.to(dtype=tokens.dtype).unsqueeze(-1)
        tokens = tokens * mask_f
        empty_rows = ~valid.any(dim=1)
        key_padding_mask = (~valid) & (~empty_rows).unsqueeze(1)
        tokens = self.hextech_transformer(tokens, src_key_padding_mask=key_padding_mask)
        return tokens * mask_f

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        bf = batch["build_feats"] if "build_feats" in batch else batch
        char_h = self.char_embedding(bf["char_idx"].long().clamp(0, NUM_CHAR_BUCKETS - 1))
        bf = batch["build_feats"]
        ctx_in = bf["context_vec"]
        stats_in = bf["stats_vec"]
        cm = bf["char_mech"]
        keep_gold = ((cm[:, 1] > 0.5) | (cm[:, 2] > 0.5)).to(dtype=ctx_in.dtype)
        ctx_masked = ctx_in.clone()
        ctx_masked[:, 2] = ctx_masked[:, 2] * keep_gold
        stats_masked = stats_in.clone()
        stats_masked[:, 33] = stats_masked[:, 33] * keep_gold

        char_ctx = self.char_context_encoder(
            torch.cat([char_h, cm, ctx_masked], dim=-1)
        )
        stats_h = self.stats_encoder(stats_masked)
        item_tags_masked = bf["item_tags"].clone()
        item_tags_masked[:, 31] = 0.0
        item_h = self.item_encoder(item_tags_masked)

        w_mask = bf["weapon_mask"]
        w_tokens = self.weapon_encoder(bf["weapon_feats"]) * w_mask.to(dtype=bf["weapon_feats"].dtype).unsqueeze(-1)
        w_mean, w_max = _masked_pool(w_tokens, w_mask)
        weapon_sum = self.weapon_pool_proj(torch.cat([w_mean, w_max], dim=-1))

        h_tokens = self._encode_hextech(bf["hextech_ids"], bf["hextech_feats"], bf["hextech_mask"])
        h_mean, _ = _masked_pool(h_tokens, bf["hextech_mask"])

        query = self.fusion_query_encoder(torch.cat([char_ctx, stats_h, weapon_sum], dim=-1)) + item_h
        kv_tokens = torch.cat([w_tokens, h_tokens], dim=1)
        kv_mask = torch.cat([w_mask.bool(), bf["hextech_mask"].bool()], dim=1)
        kv_empty = ~kv_mask.any(dim=1)
        attn_out, _ = self.cross_attn(
            query.unsqueeze(1),
            kv_tokens,
            kv_tokens,
            key_padding_mask=(~kv_mask) & (~kv_empty).unsqueeze(1),
            need_weights=False,
        )
        attn_out = attn_out.squeeze(1) * kv_mask.any(dim=1, keepdim=True).to(dtype=query.dtype)
        attn_out = self.cross_norm(attn_out + query)

        fused = self.fusion_mlp(torch.cat([query, attn_out, weapon_sum, h_mean], dim=-1))
        h = self.trunk_norm(self.trunk(fused) + fused)

        if self.use_wave_physics:
            wp_parts = [batch["wave_physics"].to(dtype=h.dtype)]
            if self.use_wave_emb and self.wave_embedding is not None:
                w_idx = batch["wave_idx"].long().clamp(0, MAX_WAVE_EMB_IDX)
                wp_parts.append(self.wave_embedding(w_idx))
            if self.use_hist:
                wp_parts.append(batch["hist_vec"].to(dtype=h.dtype))
            w_h = self.wave_physics_encoder(torch.cat(wp_parts, dim=-1))
            h = self.physics_norm(self.physics_fuse(torch.cat([h, w_h, h * w_h], dim=-1)) + h)
            # Structured gold prediction: bounded collection/kill multiplier * exact wave gold ceiling.
            gold_ceil = batch["gold_ceiling"].to(dtype=h.dtype).clamp_min(10.0)
            eff = 3.0 * torch.sigmoid(self.gold_ratio_head(h).squeeze(-1))
            gold_pred = eff * gold_ceil
            gold_log_pred = torch.log1p(gold_pred)
        else:
            gold_log_pred = F.softplus(self.gold_direct_head(h).squeeze(-1)) * 2.0
            gold_pred = torch.expm1(gold_log_pred.clamp_max(10.0))

        survive_logit = self.survive_head(h).squeeze(-1)
        if self.use_wave_emb and self.wave_bias_res is not None:
            w_idx = batch["wave_idx"].long().clamp(0, MAX_WAVE_EMB_IDX)
            survive_logit = survive_logit + self.wave_bias_res(w_idx).squeeze(-1)
        dmg_log_pred = F.softplus(self.dmg_head(h).squeeze(-1))
        hits_log_pred = F.softplus(self.hits_head(h).squeeze(-1))
        return {
            "survive_logit": survive_logit,
            "survive_prob": torch.sigmoid(survive_logit),
            "gold_pred": gold_pred,
            "gold_log_pred": gold_log_pred,
            "dmg_log_pred": dmg_log_pred,
            "dmg_pred": torch.expm1(dmg_log_pred.clamp_max(10.0)),
            "hits_log_pred": hits_log_pred,
        }


def compute_world_model_loss(
    model: CombatWorldModel,
    batch: Mapping[str, torch.Tensor],
    *,
    wave_reg: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    out = model(batch)
    y_surv = batch["survived"].to(dtype=out["survive_logit"].dtype).clamp(0.0, 1.0)
    y_gold_log = torch.log1p(batch["gold_earned"].to(dtype=out["gold_log_pred"].dtype).clamp_min(0.0))
    y_dmg_log = torch.log1p(batch["damage_taken"].to(dtype=out["dmg_log_pred"].dtype).clamp_min(0.0))
    y_hits_log = torch.log1p(batch["hits_taken"].to(dtype=out["hits_log_pred"].dtype).clamp_min(0.0))

    bce = F.binary_cross_entropy_with_logits(out["survive_logit"], y_surv)
    gold_loss = F.smooth_l1_loss(out["gold_log_pred"], y_gold_log)
    dmg_loss = F.smooth_l1_loss(out["dmg_log_pred"], y_dmg_log)
    hits_loss = F.smooth_l1_loss(out["hits_log_pred"], y_hits_log)

    reg = torch.zeros((), dtype=bce.dtype, device=bce.device)
    if wave_reg > 0.0 and getattr(model, "use_wave_emb", False):
        if model.wave_bias_res is not None:
            reg = reg + float(wave_reg) * model.wave_bias_res.weight.pow(2).mean()
        if model.wave_embedding is not None:
            reg = reg + 0.2 * float(wave_reg) * model.wave_embedding.weight.pow(2).mean()

    total = 1.5 * bce + 1.0 * gold_loss + 0.5 * dmg_loss + 0.25 * hits_loss + reg
    return total, {
        "loss": total.detach(),
        "bce": bce.detach(),
        "gold_loss": gold_loss.detach(),
        "dmg_loss": dmg_loss.detach(),
        "hits_loss": hits_loss.detach(),
    }


def stack_wave_samples_to_device(
    samples: Sequence[Mapping[str, Any]], device: torch.device
) -> dict[str, Any]:
    """Pack wave samples into a single GPU-resident tensor dictionary."""
    bf: dict[str, torch.Tensor] = {}
    for k in FEATURE_KEYS:
        arr = np.stack([s["build_feats"][k] for s in samples], axis=0)
        t = torch.from_numpy(np.ascontiguousarray(arr))
        t = t.to(device=device, dtype=torch.long if k in INT_FEATURE_KEYS else torch.float32)
        bf[k] = t

    def _fvec(name: str) -> torch.Tensor:
        arr = np.asarray([s[name] for s in samples], dtype=np.float32)
        return torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=torch.float32)

    wave_idx_arr = np.asarray(
        [max(0, min(MAX_WAVE_EMB_IDX, int(s.get("wave_idx", s.get("wave", 0))))) for s in samples],
        dtype=np.int64,
    )
    hist_arr = np.stack(
        [np.asarray(s.get("hist_vec", DEFAULT_HIST_VEC), dtype=np.float32) for s in samples],
        axis=0,
    )

    return {
        "build_feats": bf,
        "wave_physics": _fvec("wave_physics"),
        "wave_idx": torch.from_numpy(np.ascontiguousarray(wave_idx_arr)).to(device=device, dtype=torch.long),
        "hist_vec": torch.from_numpy(np.ascontiguousarray(hist_arr)).to(device=device, dtype=torch.float32),
        "gold_ceiling": _fvec("gold_ceiling"),
        "survived": _fvec("survived"),
        "gold_earned": _fvec("gold_earned"),
        "damage_taken": _fvec("damage_taken"),
        "hits_taken": _fvec("hits_taken"),
    }


def roc_auc_score(y_true: Sequence[float], y_score: Sequence[float]) -> float:
    """Pure-Python Mann-Whitney ROC-AUC handling ties and filtering non-finite scores."""
    pairs = [
        (float(sc), float(y))
        for sc, y in zip(y_score, y_true)
        if math.isfinite(float(sc)) and math.isfinite(float(y))
    ]
    pairs.sort(key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y > 0.5)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        pos_in_tie = sum(1 for k in range(i, j) if pairs[k][1] > 0.5)
        rank_sum += avg_rank * pos_in_tie
        i = j
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def regression_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def ece_score(y_true: np.ndarray, probs: np.ndarray, bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    probs = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    n = len(y_true)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        if b == bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 3:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= np.mean(ra)
    rb -= np.mean(rb)
    denom = float(np.sqrt(np.sum(ra ** 2) * np.sum(rb ** 2)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(ra * rb) / denom)


__all__ = [
    "CombatWorldModel",
    "DEFAULT_HIST_VEC",
    "HIST_DIM",
    "MAX_WAVE_EMB_IDX",
    "attach_history_features",
    "compute_world_model_loss",
    "ece_score",
    "history_vector_from_state",
    "init_history_state",
    "load_combat_wave_samples",
    "regression_r2",
    "roc_auc_score",
    "spearman_corr",
    "split_wave_samples_kfold",
    "split_wave_samples_train_val_test",
    "stack_wave_samples_to_device",
    "update_history_state",
]
