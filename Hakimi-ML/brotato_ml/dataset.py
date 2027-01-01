"""Episode dataset loading, target alignment, and run-level splitting.

Episode ``.jsonl`` files are produced by :mod:`brotato_ml.server`.  Each line
is a JSON object with an ``event`` field (``run_start``, ``decide_*``,
``wave_end``, ``run_end``).  This module converts those trajectories into
labeled ``(encoded_features, targets, masks)`` samples used to train the joint
build-value network.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from .catalog import HextechCatalog, load_catalog
from .features import (
    ARMOR_K,
    DODGE_CAP,
    apply_hypothetical_hextech,
    apply_hypothetical_shop_offer,
    canonical_stat_key,
    encode_build_state,
)

DECISION_EVENTS = (
    "decide_hextech",
    "decide_shop",
    "decide_upgrade",
    "decide_crate",
)
TARGET_KEYS = ("win", "rem_waves", "next_survive", "next_dmg", "next_gold")
FEATURE_KEYS = (
    "char_idx",
    "char_mech",
    "context_vec",
    "stats_vec",
    "weapon_feats",
    "weapon_mask",
    "hextech_ids",
    "hextech_feats",
    "hextech_mask",
    "item_tags",
    "item_mech_ids",
    "item_mech_counts",
)
INT_FEATURE_KEYS = {"char_idx", "hextech_ids", "item_mech_ids"}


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


def _coerce_number_like(original: Any, value: float) -> int | float:
    if isinstance(original, int) and not isinstance(original, bool) and float(value).is_integer():
        return int(value)
    return float(value)


def compute_ehp(build_state: Mapping[str, Any]) -> float:
    """Effective HP using the same formula as ``features._stats_vector``."""
    state = build_state if isinstance(build_state, Mapping) else {}
    stats = state.get("stats") if isinstance(state.get("stats"), Mapping) else {}
    stat_max_hp = _finite(stats.get("stat_max_hp", 0.0), 0.0)
    hp_max = _finite(state.get("hp_max", 0.0), 0.0)
    if hp_max <= 0.0:
        hp_max = max(1.0, stat_max_hp + 1.0)
    armor = max(0.0, _finite(stats.get("stat_armor", 0.0), 0.0))
    armor_mit = min(0.85, armor / (armor + ARMOR_K)) if armor > 0.0 else 0.0
    dodge = max(0.0, _finite(stats.get("stat_dodge", 0.0), 0.0))
    dodge_prob = float(np.clip(dodge / 100.0, 0.0, DODGE_CAP))
    ehp = hp_max / max(1e-3, 1.0 - armor_mit) / max(1e-3, 1.0 - dodge_prob)
    if not math.isfinite(ehp) or ehp <= 0.0:
        return 1.0
    return float(max(1.0, ehp))


def apply_effects_to_state(build_state: Mapping[str, Any], effects: Any) -> dict[str, Any]:
    """Return a deep copy with stat ``effects`` applied (mirrors features.py)."""
    state = copy.deepcopy(dict(build_state))
    if not isinstance(effects, (list, tuple)):
        return state
    stats = state.get("stats")
    if not isinstance(stats, dict):
        stats = dict(stats) if isinstance(stats, Mapping) else {}
        state["stats"] = stats
    for effect in effects:
        if not isinstance(effect, (list, tuple)) or len(effect) < 2:
            continue
        stat_name = canonical_stat_key(str(effect[0]))
        delta = _finite(effect[1], 0.0)
        if delta == 0.0:
            continue
        stats[stat_name] = _finite(stats.get(stat_name, 0.0), 0.0) + delta
        if stat_name == "stat_max_hp" and "hp_max" in state:
            old_hp_max = _finite(state.get("hp_max", 0.0), 0.0)
            new_hp_max = max(1.0, old_hp_max + delta)
            state["hp_max"] = _coerce_number_like(state.get("hp_max"), new_hp_max)
            if "hp_cur" in state:
                old_hp_cur = _finite(state.get("hp_cur", 0.0), 0.0)
                new_hp_cur = min(new_hp_max, old_hp_cur + delta) if delta > 0.0 else min(new_hp_max, old_hp_cur)
                state["hp_cur"] = _coerce_number_like(state.get("hp_cur"), max(1.0, new_hp_cur))
    return state


def _find_offer(offers: Any, index: int) -> Mapping[str, Any] | None:
    if not isinstance(offers, (list, tuple)):
        return None
    for pos, offer in enumerate(offers):
        if not isinstance(offer, Mapping):
            continue
        offer_index = _as_int(offer.get("index", pos), pos)
        if offer_index == index:
            return offer
    return None


def _response_action_index(record: Mapping[str, Any]) -> tuple[str, int]:
    response = record.get("response")
    if not isinstance(response, Mapping):
        response = {}
    action = str(response.get("action", record.get("action", "")) or "").strip().lower()
    raw_index = response.get("index", record.get("index", -1))
    try:
        index = int(raw_index)
    except (TypeError, ValueError):
        index = -1
    return action, index


def _decision_afterstate(record: Mapping[str, Any]) -> dict[str, Any] | None:
    """Construct the post-decision state for pick/buy/take records."""
    event = str(record.get("event") or record.get("type") or "")
    base = record.get("build_state")
    if not isinstance(base, Mapping):
        request = record.get("request")
        if isinstance(request, Mapping) and isinstance(request.get("build_state"), Mapping):
            base = request.get("build_state")
        else:
            return None
    state = copy.deepcopy(dict(base))
    request = record.get("request") if isinstance(record.get("request"), Mapping) else {}
    action, index = _response_action_index(record)

    if event == "decide_hextech" and action == "pick":
        offer = _find_offer(request.get("offers"), index)
        if offer is not None:
            aug_id = str(offer.get("id", "") or "")
            if aug_id:
                return apply_hypothetical_hextech(state, aug_id)
        return state
    if event == "decide_shop" and action == "buy":
        offer = _find_offer(request.get("offers"), index)
        if offer is not None:
            return apply_hypothetical_shop_offer(state, offer)
        return state
    if event == "decide_upgrade" and action == "pick":
        offer = _find_offer(request.get("offers"), index)
        if offer is not None:
            return apply_effects_to_state(state, offer.get("effects"))
        return state
    if event == "decide_crate" and action == "take":
        item = request.get("item")
        if not isinstance(item, Mapping):
            item = record.get("item") if isinstance(record.get("item"), Mapping) else None
        if isinstance(item, Mapping):
            offer = dict(item)
            offer["price"] = 0.0
            if not offer.get("kind"):
                offer["kind"] = "item"
            return apply_hypothetical_shop_offer(state, offer)
        return state
    # Non-committal action (reroll, go, lock, recycle) or unknown -> base state.
    return state


def load_episode_records(path: str | Path) -> list[dict[str, Any]]:
    """Read all JSON objects from a single episode ``.jsonl`` file."""
    records: list[dict[str, Any]] = []
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                records.append(record)
    return records


def _run_id_from_records(records: Sequence[Mapping[str, Any]], fallback: str) -> str:
    for record in records:
        run_id = record.get("run_id")
        if run_id:
            return str(run_id)
    return str(fallback)


def _character_from_records(records: Sequence[Mapping[str, Any]]) -> str:
    for record in records:
        if record.get("event") == "run_start" and record.get("character_id"):
            return str(record["character_id"])
    for record in records:
        if record.get("character_id"):
            return str(record["character_id"])
        state = record.get("build_state") or record.get("final_build_state")
        if isinstance(state, Mapping) and state.get("character_id"):
            return str(state["character_id"])
    return "unknown"


def _make_sample(
    state: Mapping[str, Any],
    *,
    catalog: HextechCatalog,
    won: float,
    rem_waves: float,
    next_survive: float | None,
    next_dmg: float | None,
    next_gold: float | None,
    run_id: str,
    character_id: str,
    source: str,
    wave: int,
    win_valid: bool = True,
) -> dict[str, Any]:
    encoded = encode_build_state(state, catalog)
    features = {name: np.asarray(encoded[name]) for name in FEATURE_KEYS}
    targets = {
        "win": float(won),
        "rem_waves": float(max(0.0, rem_waves)) if rem_waves is not None else 0.0,
        "next_survive": float(next_survive) if next_survive is not None else 0.0,
        "next_dmg": float(max(0.0, next_dmg)) if next_dmg is not None else 0.0,
        "next_gold": float(max(0.0, next_gold)) if next_gold is not None else 0.0,
    }
    has_next = next_survive is not None
    masks = {
        "win": 1.0 if win_valid else 0.0,
        "rem_waves": 1.0 if win_valid else 0.0,
        "next_survive": 1.0 if has_next else 0.0,
        "next_dmg": 1.0 if has_next else 0.0,
        "next_gold": 1.0 if has_next else 0.0,
    }
    return {
        "features": features,
        "targets": targets,
        "masks": masks,
        "ehp": np.float32(compute_ehp(state)),
        "meta": {
            "run_id": run_id,
            "character_id": character_id,
            "source": source,
            "wave": int(wave),
        },
    }


def extract_run_samples(
    records: Sequence[Mapping[str, Any]],
    *,
    run_id: str | None = None,
    catalog: HextechCatalog | None = None,
) -> list[dict[str, Any]]:
    """Extract all labeled samples from one run's chronological records."""
    if catalog is None:
        catalog = load_catalog()
    if not records:
        return []
    resolved_run_id = str(run_id) if run_id else _run_id_from_records(records, "unknown")
    character_id = _character_from_records(records)

    run_end: Mapping[str, Any] | None = None
    wave_events: list[tuple[int, int, Mapping[str, Any]]] = []
    decisions: list[tuple[int, Mapping[str, Any]]] = []

    for pos, record in enumerate(records):
        event = str(record.get("event") or record.get("type") or "")
        if event == "wave_end":
            wave_events.append((pos, _as_int(record.get("wave", 0), 0), record))
        elif event == "run_end":
            run_end = record
        elif event in DECISION_EVENTS:
            decisions.append((pos, record))

    max_wave = max((wave for _, wave, _ in wave_events), default=0)
    if run_end is not None:
        final_wave = _as_int(run_end.get("final_wave", max_wave), max_wave)
        if final_wave <= 0:
            final_wave = max_wave
        if "won" in run_end:
            won = bool(run_end.get("won"))
        else:
            won = any(str(r.get("result", "")).lower() == "won" for _, _, r in wave_events)
    else:
        final_wave = max_wave
        won = False
        if wave_events:
            # Infer termination from the final chronological wave_end result.
            last_wave_event = wave_events[-1][2]
            last_result = str(last_wave_event.get("result", "")).strip().lower()
            won = last_result == "won"
        else:
            final_wave = 0

    # Chronological wave outcomes: wave number -> outcome info.
    outcomes: dict[int, dict[str, Any]] = {}
    for _, wave, record in wave_events:
        result = str(record.get("result", "")).strip().lower()
        outcomes[wave] = {
            "result": result,
            "survived": 1.0 if result in ("ok", "won") else 0.0,
            "damage_taken": max(0.0, _finite(record.get("damage_taken", 0.0), 0.0)),
            "gold_earned": max(
                0.0,
                _finite(
                    record.get("gold_earned", record.get("gold_after", 0.0)),
                    0.0,
                ),
            ),
        }

    samples: list[dict[str, Any]] = []
    won_value = 1.0 if won else 0.0

    # 1) Post-wave samples from every wave_end.
    for _, wave, record in wave_events:
        build_state = record.get("build_state")
        if not isinstance(build_state, Mapping):
            build_state = record.get("final_build_state")
        if not isinstance(build_state, Mapping):
            continue
        next_outcome = outcomes.get(wave + 1)
        if next_outcome is not None:
            next_survive: float | None = next_outcome["survived"]
            next_dmg: float | None = next_outcome["damage_taken"]
            next_gold: float | None = next_outcome["gold_earned"]
        else:
            next_survive = None
            next_dmg = None
            next_gold = None
        samples.append(
            _make_sample(
                build_state,
                catalog=catalog,
                won=won_value,
                rem_waves=float(max(0, final_wave - wave)),
                next_survive=next_survive,
                next_dmg=next_dmg,
                next_gold=next_gold,
                run_id=resolved_run_id,
                character_id=character_id,
                source="wave_end",
                wave=wave,
            )
        )

    # 2) Decision samples matched to the next wave_end chronologically.
    for pos, record in decisions:
        afterstate = _decision_afterstate(record)
        if afterstate is None:
            continue
        next_event: tuple[int, int, Mapping[str, Any]] | None = None
        for wave_pos, wave, wave_record in wave_events:
            if wave_pos > pos:
                next_event = (wave_pos, wave, wave_record)
                break
        if next_event is None:
            continue
        _, target_wave, next_record = next_event
        result = str(next_record.get("result", "")).strip().lower()
        next_survive_val = 1.0 if result in ("ok", "won") else 0.0
        next_dmg_val = max(0.0, _finite(next_record.get("damage_taken", 0.0), 0.0))
        next_gold_val = max(
            0.0,
            _finite(
                next_record.get("gold_earned", next_record.get("gold_after", 0.0)),
                0.0,
            ),
        )
        event = str(record.get("event") or record.get("type") or "decision")
        state_wave = _as_int(afterstate.get("wave", record.get("wave", target_wave - 1)), target_wave - 1)
        samples.append(
            _make_sample(
                afterstate,
                catalog=catalog,
                won=won_value,
                rem_waves=float(max(0, final_wave - (target_wave - 1))),
                next_survive=next_survive_val,
                next_dmg=next_dmg_val,
                next_gold=next_gold_val,
                run_id=resolved_run_id,
                character_id=character_id,
                source=event,
                wave=state_wave,
            )
        )

    return samples


def load_episodes_by_run(
    episodes_dir: str | Path, catalog: HextechCatalog | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Read every ``*.jsonl`` episode and return ``run_id -> samples``."""
    if catalog is None:
        catalog = load_catalog()
    directory = Path(episodes_dir)
    result: dict[str, list[dict[str, Any]]] = {}
    if not directory.exists():
        return result
    for path in sorted(directory.glob("*.jsonl")):
        records = load_episode_records(path)
        if not records:
            continue
        run_id = _run_id_from_records(records, path.stem)
        samples = extract_run_samples(records, run_id=run_id, catalog=catalog)
        if samples:
            result.setdefault(run_id, []).extend(samples)
    return result


def load_samples_from_dir(
    episodes_dir: str | Path, catalog: HextechCatalog | None = None
) -> list[dict[str, Any]]:
    """Flatten all samples from ``episodes_dir`` into a single list."""
    grouped = load_episodes_by_run(episodes_dir, catalog=catalog)
    samples: list[dict[str, Any]] = []
    for run_id in sorted(grouped.keys()):
        samples.extend(grouped[run_id])
    return samples


def split_runs(
    records_by_run: Any,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[Any, Any]:
    """Split runs strictly by ``run_id`` into ``(train, val)``.

    Accepts either a mapping ``run_id -> items`` or a sequence of items that
    carry ``run_id`` (or plain run-id strings).  Returns the same container
    type as the input.  When only one run exists it is shared as a fallback.
    """
    import random

    ratio = max(0.0, min(1.0, float(val_ratio)))
    rng = random.Random(seed)

    if isinstance(records_by_run, Mapping):
        keys = sorted(records_by_run.keys(), key=lambda key: str(key))
        n = len(keys)
        if n == 0:
            return dict(records_by_run), dict(records_by_run)
        if n == 1:
            key = keys[0]
            return ({key: records_by_run[key]}, {key: records_by_run[key]})
        shuffled = list(keys)
        rng.shuffle(shuffled)
        n_val = max(1, min(n - 1, int(round(n * ratio))))
        val_ids = set(shuffled[:n_val])
        train = {key: records_by_run[key] for key in keys if key not in val_ids}
        val = {key: records_by_run[key] for key in keys if key in val_ids}
        return train, val

    items = list(records_by_run)
    if not items:
        return [], []

    def _item_run_id(item: Any) -> str:
        if isinstance(item, str):
            return item
        if isinstance(item, Mapping):
            meta = item.get("meta")
            if isinstance(meta, Mapping) and meta.get("run_id") is not None:
                return str(meta.get("run_id"))
            if item.get("run_id") is not None:
                return str(item.get("run_id"))
        return str(getattr(item, "run_id", "unknown"))

    run_ids: list[str] = []
    seen: set[str] = set()
    for item in items:
        rid = _item_run_id(item)
        if rid not in seen:
            seen.add(rid)
            run_ids.append(rid)

    n = len(run_ids)
    if n == 1:
        return list(items), list(items)
    shuffled = list(run_ids)
    rng.shuffle(shuffled)
    n_val = max(1, min(n - 1, int(round(n * ratio))))
    val_ids = set(shuffled[:n_val])
    train_items = [item for item in items if _item_run_id(item) not in val_ids]
    val_items = [item for item in items if _item_run_id(item) in val_ids]
    return train_items, val_items


def _sample_to_tensors(sample: Mapping[str, Any]) -> dict[str, Any]:
    features: dict[str, torch.Tensor] = {}
    raw_features = sample["features"]
    for name in FEATURE_KEYS:
        raw_array = raw_features[name]
        if np.ndim(raw_array) == 0:
            tensor = torch.from_numpy(np.asarray(raw_array))
        else:
            tensor = torch.from_numpy(np.ascontiguousarray(raw_array))
        if name in INT_FEATURE_KEYS:
            tensor = tensor.to(dtype=torch.long)
        else:
            tensor = tensor.to(dtype=torch.float32)
        features[name] = tensor
    targets = {
        key: torch.tensor(float(sample["targets"].get(key, 0.0)), dtype=torch.float32)
        for key in TARGET_KEYS
    }
    masks = {
        key: torch.tensor(float(sample["masks"].get(key, 0.0)), dtype=torch.float32)
        for key in TARGET_KEYS
    }
    return {
        "features": features,
        "targets": targets,
        "masks": masks,
        "ehp": torch.tensor(float(sample.get("ehp", 1.0)), dtype=torch.float32),
        "meta": dict(sample.get("meta", {})),
    }


class EpisodeDataset(torch.utils.data.Dataset):
    """Torch dataset wrapping a list of extracted episode samples."""

    def __init__(self, samples: Sequence[Mapping[str, Any]]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return _sample_to_tensors(self.samples[index])


def collate_episode_batch(batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Collate samples produced by :class:`EpisodeDataset` into a batch dict."""
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    first = batch[0]
    feature_names = list(first["features"].keys())
    target_keys = list(first["targets"].keys())
    mask_keys = list(first["masks"].keys())

    features = {
        name: torch.stack([item["features"][name] for item in batch], dim=0)
        for name in feature_names
    }
    targets = {
        key: torch.stack([item["targets"][key] for item in batch], dim=0)
        for key in target_keys
    }
    masks = {
        key: torch.stack([item["masks"][key] for item in batch], dim=0)
        for key in mask_keys
    }
    ehp = torch.stack([item["ehp"] for item in batch], dim=0)
    meta = [item.get("meta", {}) for item in batch]
    return {
        "features": features,
        "targets": targets,
        "masks": masks,
        "ehp": ehp,
        "meta": meta,
    }


def summarize_episodes(episodes_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Return per-character episode statistics for ``episodes_dir``."""
    directory = Path(episodes_dir)
    per_char: dict[str, dict[str, Any]] = {}
    if not directory.exists():
        return per_char

    for path in sorted(directory.glob("*.jsonl")):
        records = load_episode_records(path)
        if not records:
            continue
        character_id = _character_from_records(records)
        stats = per_char.setdefault(
            character_id,
            {
                "runs": 0,
                "wins": 0,
                "avg_final_wave": 0.0,
                "max_final_wave": 0,
                "total_waves": 0,
                "_final_wave_sum": 0.0,
                "_hextech": set(),
            },
        )
        stats["runs"] += 1

        run_end: Mapping[str, Any] | None = None
        wave_events: list[tuple[int, Mapping[str, Any]]] = []
        for record in records:
            event = str(record.get("event") or record.get("type") or "")
            if event == "wave_end":
                wave_events.append((_as_int(record.get("wave", 0), 0), record))
            elif event == "run_end":
                run_end = record
            state = record.get("build_state") or record.get("final_build_state")
            if isinstance(state, Mapping):
                hextech = state.get("hextech")
                if isinstance(hextech, list):
                    for entry in hextech:
                        aug_id = (
                            str(entry.get("id", ""))
                            if isinstance(entry, Mapping)
                            else (str(entry) if isinstance(entry, str) else "")
                        )
                        if aug_id:
                            stats["_hextech"].add(aug_id)

        max_wave = max((wave for wave, _ in wave_events), default=0)
        if run_end is not None:
            final_wave = _as_int(run_end.get("final_wave", max_wave), max_wave)
            if final_wave <= 0:
                final_wave = max_wave
            if "won" in run_end:
                won = bool(run_end.get("won"))
            else:
                won = any(
                    str(rec.get("result", "")).strip().lower() == "won"
                    for _, rec in wave_events
                )
        else:
            final_wave = max_wave
            won = bool(
                wave_events
                and str(wave_events[-1][1].get("result", "")).strip().lower() == "won"
            )

        if won:
            stats["wins"] += 1
        stats["_final_wave_sum"] += float(final_wave)
        stats["max_final_wave"] = max(int(stats["max_final_wave"]), int(final_wave))
        stats["total_waves"] += len(wave_events)

    summarized: dict[str, dict[str, Any]] = {}
    for character_id, stats in per_char.items():
        runs = int(stats["runs"])
        summarized[character_id] = {
            "runs": runs,
            "wins": int(stats["wins"]),
            "avg_final_wave": float(stats["_final_wave_sum"] / runs) if runs > 0 else 0.0,
            "max_final_wave": int(stats["max_final_wave"]),
            "total_waves": int(stats["total_waves"]),
            "unique_hextech_seen": int(len(stats["_hextech"])),
        }
    return summarized


__all__ = [
    "DECISION_EVENTS",
    "EpisodeDataset",
    "FEATURE_KEYS",
    "TARGET_KEYS",
    "apply_effects_to_state",
    "collate_episode_batch",
    "compute_ehp",
    "extract_run_samples",
    "load_episodes_by_run",
    "load_episode_records",
    "load_samples_from_dir",
    "split_runs",
    "summarize_episodes",
]
