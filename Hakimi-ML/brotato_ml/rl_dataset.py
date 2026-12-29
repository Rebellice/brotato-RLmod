"""Transition extraction and dataset utilities for offline-to-online RL."""

from __future__ import annotations

import copy
import json
import math
import random
import statistics
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from . import rewards
from .catalog import HextechCatalog, load_catalog
from .dataset import (
    FEATURE_KEYS,
    INT_FEATURE_KEYS,
    apply_effects_to_state,
    load_episode_records,
)
from .features import (
    apply_hypothetical_hextech,
    apply_hypothetical_shop_offer,
    apply_hypothetical_starting_weapon,
    encode_build_state,
)

META_FEAT_DIM = 9
LOCK_FEAT_DIM = 6


def _finite(value: Any, default: float = 0.0) -> float:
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


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def extract_lock_feats(
    offer: Mapping[str, Any], req: Mapping[str, Any], state: Mapping[str, Any]
) -> np.ndarray:
    """Return the finite 6D shop-lock feature vector."""
    offer = offer if isinstance(offer, Mapping) else {}
    req = req if isinstance(req, Mapping) else {}
    state = state if isinstance(state, Mapping) else {}
    gold = max(0.0, _finite(state.get("gold", 0.0), 0.0))
    wave = max(1.0, _finite(state.get("wave", 1.0), 1.0))
    price = max(0.0, _finite(offer.get("price", 0.0), 0.0))
    offers_raw = req.get("offers") if isinstance(req.get("offers"), list) else []
    locked_count = sum(
        1
        for o in offers_raw
        if isinstance(o, Mapping) and _as_bool(o.get("locked", False))
    )
    kind = str(offer.get("kind", "") or "").strip().lower()
    would_combine = 1.0 if _as_bool(offer.get("would_combine", False)) else 0.0
    vec = np.asarray(
        [
            min(5.0, price / 100.0),
            min(5.0, max(0.0, price - gold) / 100.0),
            min(1.5, locked_count / 4.0),
            min(1.5, wave / 20.0),
            1.0 if kind == "weapon" else 0.0,
            would_combine,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_meta_feats(
    req: Mapping[str, Any], state: Mapping[str, Any]
) -> np.ndarray:
    """Return the finite 9D meta-action feature vector (zero advisor_score).

    dims 0..5: gold, reroll_price, rerolls_used, rerolls_left, wave, is_free_reroll
    dim  6:    reroll cost ratio = min(2.0, reroll_price / max(gold, 1.0)) when price > 0
    dims 7..8: upgrade-panel offer tier summary (max_tier / 3, mean_tier / 3) on
               decide_upgrade; 0.0 on shop/hextech decisions.
    """
    req = req if isinstance(req, Mapping) else {}
    state = state if isinstance(state, Mapping) else {}
    gold = max(0.0, _finite(state.get("gold", req.get("gold", 0.0)), 0.0))
    reroll_price = max(0.0, _finite(req.get("reroll_price", 0.0), 0.0))
    rerolls_used = max(0.0, _finite(req.get("rerolls_used", 0.0), 0.0))
    rerolls_left = max(0.0, _finite(req.get("rerolls_left", 0.0), 0.0))

    wave = max(0.0, _finite(state.get("wave", req.get("wave", 0.0)), 0.0))
    is_free_reroll = 1.0 if (reroll_price <= 0.0 or _as_bool(req.get("free_reroll", False))) else 0.0
    cost_ratio = min(2.0, reroll_price / max(gold, 1.0)) if reroll_price > 0.0 else 0.0

    up_max_tier = 0.0
    up_mean_tier = 0.0
    if str(req.get("type", "") or "").strip().lower() == "decide_upgrade":
        offers_raw = req.get("offers")
        tiers: list[float] = []
        if isinstance(offers_raw, list):
            for raw in offers_raw:
                if isinstance(raw, Mapping) and _as_bool(raw.get("can_pick", True)):
                    tiers.append(max(0.0, min(3.0, _finite(raw.get("tier", 0.0), 0.0))))
        if tiers:
            up_max_tier = max(tiers) / 3.0
            up_mean_tier = (sum(tiers) / len(tiers)) / 3.0

    vec = np.asarray(
        [
            gold / 200.0,
            reroll_price / 50.0,
            rerolls_used / 15.0,
            rerolls_left / 9.0,
            wave / 20.0,
            is_free_reroll,
            cost_ratio,
            up_max_tier,
            up_mean_tier,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _encode_features(
    state: Mapping[str, Any], catalog: HextechCatalog
) -> dict[str, np.ndarray]:
    encoded = encode_build_state(state, catalog)
    return {name: np.asarray(encoded[name]) for name in FEATURE_KEYS}


def _canonical_starting_base(character_id: str, danger: int) -> dict[str, Any]:
    return {
        "character_id": str(character_id or ""),
        "wave": 1,
        "danger": int(danger),
        "gold": 0,
        "hp_max": 15,
        "hp_cur": 15,
        "weapons": [],
        "items": [],
        "hextech": [],
        "stats": {},
    }


def _resolve_danger(records: Sequence[Mapping[str, Any]]) -> int | None:
    for rec in records:
        if str(rec.get("event") or rec.get("type") or "") == "run_start":
            if rec.get("danger") is not None:
                return _as_int(rec.get("danger"), 0)
    for rec in records:
        if str(rec.get("event") or rec.get("type") or "") == "run_end":
            if rec.get("danger") is not None:
                return _as_int(rec.get("danger"), 0)
    for rec in records:
        state = rec.get("build_state") or rec.get("final_build_state")
        if isinstance(state, Mapping) and state.get("danger") is not None:
            return _as_int(state.get("danger"), 0)
    return None


def _first_record(records: Sequence[Mapping[str, Any]], event: str) -> Mapping[str, Any] | None:
    for rec in records:
        if str(rec.get("event") or rec.get("type") or "") == event:
            return rec
    return None


def _character_from_records(records: Sequence[Mapping[str, Any]]) -> str:
    for rec in records:
        if str(rec.get("event") or rec.get("type") or "") == "run_start" and rec.get("character_id"):
            return str(rec["character_id"])
    for rec in records:
        if rec.get("character_id"):
            return str(rec["character_id"])
        state = rec.get("build_state") or rec.get("final_build_state")
        if isinstance(state, Mapping) and state.get("character_id"):
            return str(state["character_id"])
    return "unknown"


def _request_build_state(record: Mapping[str, Any]) -> dict[str, Any]:
    base = record.get("build_state")
    if not isinstance(base, Mapping):
        req = record.get("request")
        if isinstance(req, Mapping):
            base = req.get("build_state")
    if isinstance(base, Mapping):
        return copy.deepcopy(dict(base))
    return {}


def _response_action(record: Mapping[str, Any]) -> tuple[str, int]:
    response = record.get("response")
    if not isinstance(response, Mapping):
        response = {}
    action = str(response.get("action", record.get("action", "")) or "").strip().lower()
    raw_idx = response.get("index", record.get("index", -1))
    try:
        idx = int(raw_idx)
    except (TypeError, ValueError):
        idx = -1
    return action, idx


def _offer_position(offer: Mapping[str, Any], pos: int) -> int:
    try:
        return int(offer.get("index", pos))
    except (TypeError, ValueError):
        return pos


def _select_candidates(
    afterstates: Sequence[Mapping[str, Any]],
    chosen_pos: int,
    max_cands: int,
) -> tuple[list[Mapping[str, Any]], int]:
    limit = max(1, int(max_cands))
    states = list(afterstates)
    if chosen_pos >= 0 and chosen_pos >= limit and len(states) > chosen_pos:
        states = states[: limit - 1] + [states[chosen_pos]]
    states = states[:limit]
    if chosen_pos >= len(states):
        chosen_pos = -1
    return states, chosen_pos


def load_rl_transitions(
    episodes_dirs: Sequence[str | Path],
    catalog: HextechCatalog,
    *,
    target_danger: int | None = 6,
    gamma: float = 0.96,
    max_cands: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract IQL/AWAC transitions from completed matching-danger episodes."""
    if catalog is None:
        catalog = load_catalog()

    paths: list[Path] = []
    for directory in episodes_dirs:
        p = Path(directory)
        if p.is_file() and p.suffix == ".jsonl":
            paths.append(p)
        elif p.exists():
            paths.extend(sorted(p.rglob("*.jsonl")))
    paths = sorted(dict.fromkeys(paths))

    samples: list[dict[str, Any]] = []

    runs = 0
    wins = 0
    final_waves: list[int] = []
    total_returns: list[float] = []
    per_char: dict[str, dict[str, Any]] = {}
    skipped_wrong_danger = 0
    skipped_incomplete = 0
    starting_weapons: set[str] = set()

    for path in paths:
        records = load_episode_records(path)
        if not records:
            continue
        run_end = _first_record(records, "run_end")
        if run_end is None:
            skipped_incomplete += 1
            continue
        danger = _resolve_danger(records)
        if target_danger is not None and danger != int(target_danger):
            skipped_wrong_danger += 1
            continue

        run_id = ""
        for rec in records:
            if rec.get("run_id"):
                run_id = str(rec["run_id"])
                break
        if not run_id:
            run_id = path.stem
        character_id = _character_from_records(records)
        run_start = _first_record(records, "run_start")
        if run_start is not None and run_start.get("starting_weapon"):
            starting_weapons.add(str(run_start.get("starting_weapon")))

        # Chronological wave events and per-wave rewards/returns.
        wave_positions: list[tuple[int, int, Mapping[str, Any]]] = []
        reward_events: list[dict[str, Any]] = []
        max_wave_seen = 0
        for pos, rec in enumerate(records):
            if str(rec.get("event") or rec.get("type") or "") != "wave_end":
                continue
            wave = _as_int(rec.get("wave", 0), 0)
            max_wave_seen = max(max_wave_seen, wave)
            wave_positions.append((pos, wave, rec))
            result = str(rec.get("result", "") or "").strip().lower()
            ev = dict(rec)
            ev["wave"] = wave
            ev["result"] = result
            ev["won"] = result == "won"
            reward_events.append(ev)

        is_truncated = bool(run_end.get("truncated", False))
        final_wave = _as_int(run_end.get("final_wave", max_wave_seen), max_wave_seen)
        if final_wave <= 0:
            final_wave = max_wave_seen
        if "won" in run_end:
            won = bool(run_end.get("won"))
        else:
            won = any(str(ev.get("result", "")).lower() == "won" for ev in reward_events)
        if won and reward_events:
            for ev in reward_events:
                if _as_int(ev.get("wave", 0), 0) == final_wave:
                    ev["won"] = True
        returns = rewards.compute_episode_returns(reward_events, gamma=gamma)
        total_return = rewards.episode_total_return(reward_events)

        runs += 1
        if won:
            wins += 1
        final_waves.append(int(final_wave))
        total_returns.append(float(total_return))
        cs = per_char.setdefault(
            character_id,
            {
                "runs": 0,
                "wins": 0,
                "final_wave_sum": 0.0,
                "max_wave": 0,
                "return_sum": 0.0,
            },
        )
        cs["runs"] += 1
        cs["wins"] += int(bool(won))
        cs["final_wave_sum"] += float(final_wave)
        cs["max_wave"] = max(int(cs["max_wave"]), int(final_wave))
        cs["return_sum"] += float(total_return)

        def _upcoming_wave(decision_pos: int) -> tuple[int, Mapping[str, Any]] | None:
            for wpos, wave, wrec in wave_positions:
                if wpos > decision_pos:
                    return wave, wrec
            return None

        def _next_state_for(
            upcoming: tuple[int, Mapping[str, Any]] | None,
            survived: bool,
            fallback: Mapping[str, Any],
        ) -> dict[str, Any]:
            if survived and upcoming is not None:
                wrec = upcoming[1]
                bs = wrec.get("build_state") or wrec.get("final_build_state")
                if isinstance(bs, Mapping):
                    return copy.deepcopy(dict(bs))
            return copy.deepcopy(dict(fallback))

        last_shop_buy_sig: tuple[int, float, int] | None = None
        upgrade_rerolls_used = 0
        upgrade_reroll_wave: int | None = None
        for pos, rec in enumerate(records):
            event = str(rec.get("event") or rec.get("type") or "").strip().lower()
            if event != "decide_upgrade":
                upgrade_rerolls_used = 0
                upgrade_reroll_wave = None
            if event == "decide_menu":
                last_shop_buy_sig = None
                if str(rec.get("kind", "") or "").strip().lower() != "weapon":
                    continue
            elif event not in (
                "decide_hextech",
                "decide_shop",
                "decide_upgrade",
                "decide_crate",
            ):
                continue
            else:
                if event != "decide_shop":
                    last_shop_buy_sig = None
                else:
                    _s_act, _s_idx = _response_action(rec)
                    if _s_act == "buy":
                        _s_bs = _request_build_state(rec)
                        _sig = (
                            _as_int(_s_bs.get("wave", 0), 0),
                            round(_finite(_s_bs.get("gold", 0.0), 0.0), 2),
                            int(_s_idx),
                        )
                        if _sig == last_shop_buy_sig:
                            continue
                        last_shop_buy_sig = _sig
                    else:
                        last_shop_buy_sig = None
                        if _s_act == "reroll":
                            _s_req = rec.get("request") if isinstance(rec.get("request"), Mapping) else {}
                            _s_offers = [
                                o for o in (_s_req.get("offers") if isinstance(_s_req.get("offers"), list) else [])
                                if isinstance(o, Mapping)
                            ]
                            if len(_s_offers) >= 4 and all(_as_bool(o.get("locked", False)) for o in _s_offers):
                                continue
                        elif _s_act == "go":
                            if _as_bool(rec.get("explore", False)):
                                continue
                            # Skip forced/passive shop exits where no real buy/lock/reroll choice existed.
                            _s_req = rec.get("request") if isinstance(rec.get("request"), Mapping) else {}
                            _s_bs = _request_build_state(rec)
                            _s_gold = max(0.0, _finite(_s_bs.get("gold", 0.0), 0.0))
                            _s_offers = [
                                o for o in (_s_req.get("offers") if isinstance(_s_req.get("offers"), list) else [])
                                if isinstance(o, Mapping)
                            ]
                            _has_buy = any(
                                _as_bool(o.get("can_buy", False))
                                and _s_gold + 1e-9 >= max(0.0, _finite(o.get("price", 0.0), 0.0))
                                for o in _s_offers
                            )
                            _has_lock = any(
                                (not _as_bool(o.get("can_buy", False)))
                                and (not _as_bool(o.get("locked", False)))
                                for o in _s_offers
                            )
                            _all_locked = len(_s_offers) >= 4 and all(
                                _as_bool(o.get("locked", False)) for o in _s_offers
                            )
                            _can_rr = (
                                _as_bool(_s_req.get("can_reroll", False))
                                and (not _all_locked)
                                and _s_gold + 1e-9 >= max(0.0, _finite(_s_req.get("reroll_price", 0.0), 0.0))
                            )
                            if (not _has_buy) and (not _has_lock) and (not _can_rr):
                                continue

            request = rec.get("request") if isinstance(rec.get("request"), Mapping) else {}
            action, action_index = _response_action(rec)
            upcoming = _upcoming_wave(pos)
            if upcoming is None and event == "decide_menu":
                # Autoloop logs may append the next run's pre-run menu decisions
                # after ``run_end``; tie them to this run's wave-1 outcome.
                wave1_rec = None
                for _, wave, wrec in wave_positions:
                    if wave == 1:
                        wave1_rec = wrec
                        break
                if wave1_rec is not None:
                    upcoming = (1, wave1_rec)
            if upcoming is None:
                continue
            target_wave, _ = upcoming
            wave_info = returns.get(target_wave)
            if wave_info is None:
                continue
            survived = bool(wave_info.get("survived", False))
            state_before = _request_build_state(rec)

            afterstate: dict[str, Any]
            action_type = 0
            lock_feats = np.zeros((LOCK_FEAT_DIM,), dtype=np.float32)
            cands_after: list[dict[str, Any]] = []
            cand_pos = -1
            meta_req: Mapping[str, Any] = request

            if event == "decide_menu":
                options_raw = request.get("options")
                if not isinstance(options_raw, list):
                    options_raw = rec.get("options") if isinstance(rec.get("options"), list) else []
                options = [
                    (p, raw)
                    for p, raw in enumerate(options_raw)
                    if isinstance(raw, Mapping)
                ]
                if not options:
                    continue
                state_before = _canonical_starting_base(character_id, danger or 6)
                all_after = [
                    apply_hypothetical_starting_weapon(
                        character_id,
                        raw,
                        danger if danger is not None else 6,
                    )
                    for _, raw in options
                ]
                chosen_pos = 0
                for p_idx, (p, raw) in enumerate(options):
                    if _offer_position(raw, p) == action_index:
                        chosen_pos = p_idx
                        break
                afterstate = all_after[chosen_pos]
                selectable, cand_pos = _select_candidates(all_after, chosen_pos, max_cands)
                cands_after = [dict(s) for s in selectable]
                # For rank loss the afterstate itself is one candidate.
                if cand_pos >= 0:
                    pass
                action_type = 0
            elif event == "decide_hextech":
                offers_raw = request.get("offers")
                offers = [
                    (p, raw)
                    for p, raw in enumerate(offers_raw if isinstance(offers_raw, list) else [])
                    if isinstance(raw, Mapping)
                ]
                pickables = [
                    (p, raw)
                    for p, raw in offers
                    if _as_bool(raw.get("can_pick", True))
                ]
                if action == "pick" and action_index >= 0:
                    chosen_offer = None
                    for p, raw in offers:
                        if _offer_position(raw, p) == action_index:
                            chosen_offer = raw
                            break
                    if chosen_offer is not None:
                        aug_id = str(chosen_offer.get("id", "") or "")
                        afterstate = apply_hypothetical_hextech(state_before, aug_id)
                    else:
                        afterstate = state_before
                    all_after = [
                        apply_hypothetical_hextech(
                            state_before, str(raw.get("id", "") or "")
                        )
                        for _, raw in pickables
                    ]
                    chosen_pos = 0
                    for idx, (p, raw) in enumerate(pickables):
                        if _offer_position(raw, p) == action_index:
                            chosen_pos = idx
                            break
                    selectable, cand_pos = _select_candidates(
                        all_after, chosen_pos, max_cands
                    )
                    cands_after = selectable
                    action_type = 0
                else:
                    afterstate = state_before
                    action_type = 4
            elif event == "decide_shop":
                offers_raw = request.get("offers")
                offers = [
                    (p, raw)
                    for p, raw in enumerate(offers_raw if isinstance(offers_raw, list) else [])
                    if isinstance(raw, Mapping)
                ]
                gold = max(0.0, _finite(state_before.get("gold", 0.0), 0.0))
                buyables = [
                    (p, raw)
                    for p, raw in offers
                    if _as_bool(raw.get("can_buy", False))
                    and gold + 1e-9 >= max(0.0, _finite(raw.get("price", 0.0), 0.0))
                ]
                if action == "buy" and action_index >= 0:
                    chosen_offer = None
                    for p, raw in offers:
                        if _offer_position(raw, p) == action_index:
                            chosen_offer = raw
                            break
                    if chosen_offer is not None:
                        afterstate = apply_hypothetical_shop_offer(
                            state_before, chosen_offer
                        )
                    else:
                        afterstate = state_before
                    all_after = [
                        apply_hypothetical_shop_offer(state_before, raw)
                        for _, raw in buyables
                    ]
                    chosen_pos = 0
                    for idx, (p, raw) in enumerate(buyables):
                        if _offer_position(raw, p) == action_index:
                            chosen_pos = idx
                            break
                    selectable, cand_pos = _select_candidates(
                        all_after, chosen_pos, max_cands
                    )
                    cands_after = selectable
                    action_type = 0
                elif action == "lock":
                    chosen_offer = None
                    for p, raw in offers:
                        if _offer_position(raw, p) == action_index:
                            chosen_offer = raw
                            break
                    if chosen_offer is None:
                        for p, raw in offers:
                            if (not _as_bool(raw.get("can_buy", False))) and (
                                not _as_bool(raw.get("locked", False))
                            ):
                                chosen_offer = raw
                                break
                    if chosen_offer is None:
                        chosen_offer = {}
                    afterstate = apply_hypothetical_shop_offer(
                        state_before, {**chosen_offer, "price": 0.0}
                    )
                    action_type = 5
                    lock_feats = extract_lock_feats(
                        chosen_offer, request, state_before
                    )
                elif action == "reroll":
                    afterstate = state_before
                    action_type = 1
                else:
                    afterstate = state_before
                    action_type = 2
            elif event == "decide_upgrade":
                _u_bs = _request_build_state(rec)
                _u_wave = _as_int(_u_bs.get("wave", 0), 0)
                if upgrade_reroll_wave is None or _u_wave != upgrade_reroll_wave:
                    upgrade_reroll_wave = _u_wave
                    upgrade_rerolls_used = 0
                meta_req = dict(request)
                meta_req.setdefault("type", "decide_upgrade")
                if "rerolls_used" not in meta_req:
                    meta_req["rerolls_used"] = upgrade_rerolls_used
                offers_raw = request.get("offers")
                offers = [
                    (p, raw)
                    for p, raw in enumerate(offers_raw if isinstance(offers_raw, list) else [])
                    if isinstance(raw, Mapping)
                ]
                pickables = [
                    (p, raw)
                    for p, raw in offers
                    if _as_bool(raw.get("can_pick", True))
                ]
                if action == "pick" and action_index >= 0:
                    upgrade_rerolls_used = 0
                    chosen_offer = None
                    for p, raw in offers:
                        if _offer_position(raw, p) == action_index:
                            chosen_offer = raw
                            break
                    if chosen_offer is not None:
                        afterstate = apply_effects_to_state(
                            state_before, chosen_offer.get("effects")
                        )
                    else:
                        afterstate = state_before
                    all_after = [
                        apply_effects_to_state(state_before, raw.get("effects"))
                        for _, raw in pickables
                    ]
                    chosen_pos = 0
                    for idx, (p, raw) in enumerate(pickables):
                        if _offer_position(raw, p) == action_index:
                            chosen_pos = idx
                            break
                    selectable, cand_pos = _select_candidates(
                        all_after, chosen_pos, max_cands
                    )
                    cands_after = selectable
                    action_type = 0
                elif action == "reroll":
                    upgrade_rerolls_used += 1
                    _rr_price = max(0.0, _finite(request.get("reroll_price", 0.0), 0.0))
                    paid_state = copy.deepcopy(dict(state_before))
                    _old_g = state_before.get("gold", 0)
                    _new_g = max(0.0, _finite(_old_g, 0.0) - _rr_price)
                    if isinstance(_old_g, int) and not isinstance(_old_g, bool) and float(_new_g).is_integer():
                        paid_state["gold"] = int(_new_g)
                    else:
                        paid_state["gold"] = float(_new_g)
                    afterstate = paid_state
                    action_type = 3
                else:
                    upgrade_rerolls_used = 0
                    if pickables:
                        afterstate = apply_effects_to_state(
                            state_before, pickables[0][1].get("effects")
                        )
                    else:
                        afterstate = state_before
                    action_type = 0
            else:  # decide_crate
                item = request.get("item")
                if not isinstance(item, Mapping):
                    item = rec.get("item") if isinstance(rec.get("item"), Mapping) else {}
                take_offer = dict(item)
                take_offer["price"] = 0.0
                if not take_offer.get("kind"):
                    take_offer["kind"] = "item"
                take_state = apply_hypothetical_shop_offer(state_before, take_offer)
                recycle_state = copy.deepcopy(state_before)
                recycle_gold = max(0.0, _finite(item.get("recycle_gold", 0.0), 0.0))
                old_gold = recycle_state.get("gold", 0)
                new_gold = max(0.0, _finite(old_gold, 0.0) + recycle_gold)
                recycle_state["gold"] = (
                    int(new_gold)
                    if isinstance(old_gold, int)
                    and not isinstance(old_gold, bool)
                    and float(new_gold).is_integer()
                    else float(new_gold)
                )
                all_after = [take_state, recycle_state]
                cands_after = all_after
                if action == "recycle":
                    afterstate = recycle_state
                    cand_pos = 1
                else:
                    afterstate = take_state
                    cand_pos = 0
                action_type = 0

            next_state = _next_state_for(upcoming, survived, afterstate)
            done = bool(
                (not survived)
                or (
                    (not is_truncated)
                    and (bool(wave_info.get("done", False)) or target_wave >= final_wave)
                )
            )
            rem_target = float(max(0, wave_info.get("rem_waves", 0)) + (1 if survived else 0))

            sample = {
                "state_before": _encode_features(state_before, catalog),
                "afterstate": _encode_features(afterstate, catalog),
                "next_state": _encode_features(next_state, catalog),
                "meta_feats": extract_meta_feats(meta_req, state_before),
                "lock_feats": lock_feats,
                "action_type": int(action_type),
                "wave_reward": float(wave_info.get("reward", 0.0)),
                "mc_return": float(wave_info.get("mc_return", 0.0)),
                "done": bool(done),
                "truncated": bool(is_truncated),
                "next_survive": 1.0 if survived else 0.0,
                "rem_waves": float(max(0.0, rem_target)),
                "cand_states": [
                    _encode_features(candidate, catalog) for candidate in cands_after[: max(1, int(max_cands))]
                ],
                "cand_pos": int(cand_pos),
                "run_id": run_id,
                "character_id": character_id,
                "wave": int(target_wave),
                "event": event,
                "action": action,
                "index": int(action_index),
                "meta": {
                    "run_id": run_id,
                    "character_id": character_id,
                    "wave": int(target_wave),
                    "event": event,
                    "action": action,
                    "source": event,
                },
            }
            samples.append(sample)

    per_char_out: dict[str, dict[str, Any]] = {}
    for char_id, stats in per_char.items():
        n = max(1, int(stats["runs"]))
        per_char_out[char_id] = {
            "runs": int(stats["runs"]),
            "wins": int(stats["wins"]),
            "avg_wave": float(stats["final_wave_sum"] / n),
            "max_wave": int(stats["max_wave"]),
            "avg_return": float(stats["return_sum"] / n),
        }

    summary = {
        "runs": int(runs),
        "wins": int(wins),
        "avg_wave": float(sum(final_waves) / len(final_waves)) if final_waves else 0.0,
        "median_wave": float(statistics.median(final_waves)) if final_waves else 0.0,
        "max_wave": int(max(final_waves)) if final_waves else 0,
        "avg_total_return": float(sum(total_returns) / len(total_returns))
        if total_returns
        else 0.0,
        "per_char": per_char_out,
        "skipped_wrong_danger": int(skipped_wrong_danger),
        "skipped_incomplete": int(skipped_incomplete),
        "unique_starting_weapons": int(len(starting_weapons)),
        "starting_weapons": sorted(starting_weapons),
        "transitions": int(len(samples)),
    }
    return samples, summary


def split_rl_transitions_by_run(
    samples: Sequence[Mapping[str, Any]],
    val_frac: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split transitions strictly by ``run_id``."""
    items = list(samples)
    if not items:
        return [], []
    ratio = max(0.0, min(1.0, float(val_frac)))
    rng = random.Random(seed)

    def _run_id(item: Mapping[str, Any]) -> str:
        if item.get("run_id") is not None:
            return str(item["run_id"])
        meta = item.get("meta")
        if isinstance(meta, Mapping) and meta.get("run_id") is not None:
            return str(meta["run_id"])
        return "unknown"

    run_ids: list[str] = []
    seen: set[str] = set()
    for item in items:
        rid = _run_id(item)
        if rid not in seen:
            seen.add(rid)
            run_ids.append(rid)
    if len(run_ids) == 1:
        return items, items
    shuffled = list(run_ids)
    rng.shuffle(shuffled)
    n_val = max(1, min(len(run_ids) - 1, int(round(len(run_ids) * ratio))))
    val_ids = set(shuffled[:n_val])
    train = [item for item in items if _run_id(item) not in val_ids]
    val = [item for item in items if _run_id(item) in val_ids]
    if not val:
        val = train
    return train, val


def split_rl_transitions_by_run_kfold(
    samples: Sequence[Mapping[str, Any]],
    fold_idx: int,
    num_folds: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically partition transitions by ``crc32(run_id) % num_folds``."""
    items = list(samples)
    if not items:
        return [], []

    def _run_id(item: Mapping[str, Any]) -> str:
        if item.get("run_id") is not None:
            return str(item["run_id"])
        meta = item.get("meta")
        if isinstance(meta, Mapping) and meta.get("run_id") is not None:
            return str(meta["run_id"])
        return "unknown"

    run_ids: list[str] = []
    seen: set[str] = set()
    for item in items:
        rid = _run_id(item)
        if rid not in seen:
            seen.add(rid)
            run_ids.append(rid)
    if len(run_ids) <= 1:
        return items, items

    k = max(2, int(num_folds))
    f = int(fold_idx) % k
    val_ids = {
        rid
        for rid in run_ids
        if (zlib.crc32(rid.encode("utf-8")) & 0xFFFFFFFF) % k == f
    }
    if not val_ids or len(val_ids) >= len(run_ids):
        sorted_ids = sorted(run_ids)
        val_ids = {sorted_ids[f % len(sorted_ids)]}
    train = [item for item in items if _run_id(item) not in val_ids]
    val = [item for item in items if _run_id(item) in val_ids]
    if not train:
        train = val
    if not val:
        val = train
    return train, val


def _feature_tensors(features: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for name in FEATURE_KEYS:
        arr = np.asarray(features[name])
        if np.ndim(arr) == 0:
            tensor = torch.from_numpy(arr.copy())
        else:
            tensor = torch.from_numpy(np.ascontiguousarray(arr))
        if name in INT_FEATURE_KEYS:
            tensor = tensor.to(dtype=torch.long)
        else:
            tensor = tensor.to(dtype=torch.float32)
        out[name] = tensor
    return out


class RLTransitionDataset(torch.utils.data.Dataset):
    """Torch dataset wrapping extracted RL transitions."""

    def __init__(self, samples: Sequence[Mapping[str, Any]]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        cand_inputs = sample.get("cand_states") or []
        return {
            "state_before": _feature_tensors(sample["state_before"]),
            "afterstate": _feature_tensors(sample["afterstate"]),
            "next_state": _feature_tensors(sample["next_state"]),
            "meta_feats": torch.tensor(
                np.asarray(
                    sample.get(
                        "meta_feats", np.zeros(META_FEAT_DIM, dtype=np.float32)
                    ),
                    dtype=np.float32,
                ),
                dtype=torch.float32,
            ),
            "lock_feats": torch.tensor(
                np.asarray(
                    sample.get(
                        "lock_feats", np.zeros(LOCK_FEAT_DIM, dtype=np.float32)
                    ),
                    dtype=np.float32,
                ),
                dtype=torch.float32,
            ),
            "action_type": torch.tensor(int(sample.get("action_type", 0)), dtype=torch.long),
            "wave_reward": torch.tensor(float(sample.get("wave_reward", 0.0)), dtype=torch.float32),
            "mc_return": torch.tensor(float(sample.get("mc_return", 0.0)), dtype=torch.float32),
            "done": torch.tensor(bool(sample.get("done", False)), dtype=torch.bool),
            "truncated": torch.tensor(bool(sample.get("truncated", False)), dtype=torch.bool),
            "next_survive": torch.tensor(float(sample.get("next_survive", 0.0)), dtype=torch.float32),
            "rem_waves": torch.tensor(float(sample.get("rem_waves", 0.0)), dtype=torch.float32),
            "sample_weight": torch.tensor(float(sample.get("sample_weight", 1.0)), dtype=torch.float32),
            "cand_states": [_feature_tensors(c) for c in cand_inputs],
            "cand_pos": torch.tensor(int(sample.get("cand_pos", -1)), dtype=torch.long),
            "meta": dict(sample.get("meta", {})),
        }


def collate_rl_batch(batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Collate dataset items into the nested batch expected by IQL loss."""
    if not batch:
        raise ValueError("Cannot collate an empty RL batch")
    first = batch[0]
    feature_names = list(first["state_before"].keys())
    max_k = max(1, max(len(item.get("cand_states") or []) for item in batch))

    def _stack_states(key: str) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for name in feature_names:
            out[name] = torch.stack([item[key][name] for item in batch], dim=0)
        return out

    state_before = _stack_states("state_before")
    afterstate = _stack_states("afterstate")
    next_state = _stack_states("next_state")

    cand_states: dict[str, torch.Tensor] = {}
    template = next(iter(state_before.values()))
    for name in feature_names:
        sample_t = first["state_before"][name]
        per_item: list[torch.Tensor] = []
        for item in batch:
            cands = item.get("cand_states") or []
            rows = [cand[name] for cand in cands]
            while len(rows) < max_k:
                if name in INT_FEATURE_KEYS:
                    rows.append(torch.zeros_like(sample_t))
                else:
                    rows.append(torch.zeros_like(sample_t))
            per_item.append(torch.stack(rows[:max_k], dim=0))
        cand_states[name] = torch.stack(per_item, dim=0)

    cand_mask = torch.zeros((len(batch), max_k), dtype=torch.float32)
    for idx, item in enumerate(batch):
        n = len(item.get("cand_states") or [])
        if n > 0:
            cand_mask[idx, : min(n, max_k)] = 1.0

    return {
        "state_before": state_before,
        "afterstate": afterstate,
        "next_state": next_state,
        "meta_feats": torch.stack([item["meta_feats"] for item in batch], dim=0),
        "lock_feats": torch.stack([item["lock_feats"] for item in batch], dim=0),
        "action_type": torch.stack([item["action_type"] for item in batch], dim=0),
        "wave_reward": torch.stack([item["wave_reward"] for item in batch], dim=0),
        "mc_return": torch.stack([item["mc_return"] for item in batch], dim=0),
        "done": torch.stack([item["done"] for item in batch], dim=0),
        "truncated": torch.stack([item["truncated"] for item in batch], dim=0),
        "next_survive": torch.stack([item["next_survive"] for item in batch], dim=0),
        "rem_waves": torch.stack([item["rem_waves"] for item in batch], dim=0),
        "sample_weight": torch.stack([item["sample_weight"] for item in batch], dim=0),
        "cand_states": cand_states,
        "cand_mask": cand_mask,
        "cand_pos": torch.stack([item["cand_pos"] for item in batch], dim=0),
        "meta": [item.get("meta", {}) for item in batch],
    }


__all__ = [
    "LOCK_FEAT_DIM",
    "META_FEAT_DIM",
    "RLTransitionDataset",
    "collate_rl_batch",
    "extract_lock_feats",
    "extract_meta_feats",
    "load_rl_transitions",
    "split_rl_transitions_by_run",
    "split_rl_transitions_by_run_kfold",
]
