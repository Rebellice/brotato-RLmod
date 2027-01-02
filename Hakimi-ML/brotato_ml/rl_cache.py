"""Incremental chunked compact tensor cache for RL transition replay pools.

Stores completed episode transitions as compact fp16/int16/uint8 tensor chunks
under ``<out_dir>/rl_cache/`` keyed by (schema, danger, gamma, max_cands,
META_FEAT_DIM, LOCK_FEAT_DIM). Subsequent training rounds parse ONLY newly
completed or changed .jsonl files instead of re-parsing the entire replay pool.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from .catalog import HextechCatalog
from .rl_dataset import LOCK_FEAT_DIM, META_FEAT_DIM, load_rl_transitions

CACHE_SCHEMA_VER = 5
DEFAULT_CHUNK_FILES = 250


def _compute_code_hash() -> str:
    """Hash feature/reward/catalog code & assets so stale caches auto-invalidate."""
    base = Path(__file__).resolve().parent
    root = base.parent
    h = hashlib.sha256()
    for rel in (
        base / "features.py",
        base / "dataset.py",
        base / "rl_dataset.py",
        base / "rewards.py",
        base / "wave_data.py",
        base / "catalog.py",
        root / "data" / "wave_profiles.json",
        root / "data" / "hextech_catalog.json",
        root / "data" / "item_effects_db.json",
        root / "data" / "economy_db.json",
        root / "data" / "item_mech_vocab.json",
    ):
        h.update(rel.name.encode("utf-8"))
        if rel.exists():
            try:
                h.update(rel.read_bytes())
            except OSError:
                pass
    return h.hexdigest()[:16]


def _atomic_replace(tmp: Path, dst: Path) -> None:
    last_exc: Exception | None = None
    for _attempt in range(5):
        try:
            os.replace(tmp, dst)
            return
        except PermissionError as exc:
            last_exc = exc
            time.sleep(0.05)
    if last_exc is not None:
        raise last_exc


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    _atomic_replace(tmp, path)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(obj, str(tmp))
    _atomic_replace(tmp, path)


def _tree_bytes(node: Any) -> int:
    if isinstance(node, torch.Tensor):
        return int(node.numel() * node.element_size())
    if isinstance(node, Mapping):
        return sum(_tree_bytes(v) for v in node.values())
    return 0


def _pad_cand_dim(data: dict[str, Any], target_k: int) -> dict[str, Any]:
    cand_mask = data.get("cand_mask")
    if not isinstance(cand_mask, torch.Tensor) or cand_mask.shape[1] >= target_k:
        return data
    cur_k = int(cand_mask.shape[1])
    pad_k = int(target_k) - cur_k
    n = int(cand_mask.shape[0])
    out = dict(data)
    new_mask = torch.zeros((n, target_k), dtype=cand_mask.dtype, device=cand_mask.device)
    new_mask[:, :cur_k].copy_(cand_mask)
    out["cand_mask"] = new_mask
    cs = data.get("cand_states")
    if isinstance(cs, Mapping):
        new_cs: dict[str, torch.Tensor] = {}
        for name, t in cs.items():
            shape = (n, target_k, *t.shape[2:])
            padded = torch.zeros(shape, dtype=t.dtype, device=t.device)
            padded[:, :cur_k].copy_(t)
            new_cs[name] = padded
        out["cand_states"] = new_cs
    return out


def concat_store_dicts(
    parts: Sequence[tuple[dict[str, Any], int]],
    device: torch.device,
) -> tuple[dict[str, Any], int]:
    """Concatenate compact tensor dicts onto ``device``, unifying cand_states max_k."""
    non_empty = [(d, n) for d, n in parts if n > 0 and d]
    if not non_empty:
        return {}, 0
    target_k = 1
    for d, _ in non_empty:
        cm = d.get("cand_mask")
        if isinstance(cm, torch.Tensor) and cm.ndim == 2:
            target_k = max(target_k, int(cm.shape[1]))
    padded_dicts = [_pad_cand_dim(d, target_k) for d, _ in non_empty]
    total_n = sum(n for _, n in non_empty)

    def _cat_tree(nodes: Sequence[Any]) -> Any:
        first = nodes[0]
        if isinstance(first, torch.Tensor):
            cat = torch.cat(list(nodes), dim=0)
            return cat.to(device=device) if cat.device != device else cat
        if isinstance(first, Mapping):
            return {k: _cat_tree([nd[k] for nd in nodes]) for k in first}
        return first

    if len(padded_dicts) == 1:
        single = padded_dicts[0]
        def _move(node: Any) -> Any:
            if isinstance(node, torch.Tensor):
                return node.to(device=device) if node.device != device else node
            if isinstance(node, Mapping):
                return {k: _move(v) for k, v in node.items()}
            return node
        return _move(single), total_n

    return _cat_tree(padded_dicts), total_n


def _collect_episode_paths(episodes_dirs: Sequence[str | Path]) -> list[Path]:
    paths: list[Path] = []
    for directory in episodes_dirs:
        p = Path(directory)
        if p.is_file() and p.suffix == ".jsonl":
            paths.append(p.resolve())
        elif p.exists():
            paths.extend(x.resolve() for x in sorted(p.rglob("*.jsonl")))
    return sorted(dict.fromkeys(paths))


def _has_run_end_fast(path: Path) -> bool:
    try:
        sz = path.stat().st_size
        if sz <= 0:
            return False
        with path.open("rb") as f:
            if sz > 65536:
                f.seek(sz - 65536)
                tail = f.read(65536)
            else:
                tail = f.read(sz)
        return b'"run_end"' in tail
    except OSError:
        return False


def _merge_dataset_stats(
    chunk_stats: Sequence[Mapping[str, Any]],
    total_transitions: int,
    skipped_incomplete: int,
) -> dict[str, Any]:
    runs = 0
    wins = 0
    waves_sum = 0.0
    max_wave = 0
    returns_sum = 0.0
    per_char: dict[str, dict[str, Any]] = {}
    weapons: set[str] = set()
    wrong_danger = 0
    wave_samples: list[int] = []

    for st in chunk_stats:
        r = int(st.get("runs", 0))
        runs += r
        wins += int(st.get("wins", 0))
        waves_sum += float(st.get("waves_sum", 0.0))
        max_wave = max(max_wave, int(st.get("max_wave", 0)))
        returns_sum += float(st.get("returns_sum", 0.0))
        wrong_danger += int(st.get("skipped_wrong_danger", 0))
        for w in st.get("starting_weapons", []):
            weapons.add(str(w))
        for wf in st.get("final_waves", []):
            wave_samples.append(int(wf))
        pc = st.get("per_char", {})
        if isinstance(pc, Mapping):
            for cid, cinfo in pc.items():
                if not isinstance(cinfo, Mapping):
                    continue
                dst = per_char.setdefault(
                    str(cid),
                    {"runs": 0, "wins": 0, "waves_sum": 0.0, "returns_sum": 0.0},
                )
                dst["runs"] += int(cinfo.get("runs", 0))
                dst["wins"] += int(cinfo.get("wins", 0))
                dst["waves_sum"] += float(cinfo.get("waves_sum", 0.0))
                dst["returns_sum"] += float(cinfo.get("returns_sum", 0.0))

    per_char_out: dict[str, dict[str, Any]] = {}
    for cid, d in sorted(per_char.items()):
        cr = max(1, int(d["runs"]))
        per_char_out[cid] = {
            "runs": int(d["runs"]),
            "wins": int(d["wins"]),
            "avg_wave": d["waves_sum"] / cr,
            "avg_return": d["returns_sum"] / cr,
        }

    avg_wave = (waves_sum / runs) if runs > 0 else 0.0
    avg_return = (returns_sum / runs) if runs > 0 else 0.0
    median_wave = float(statistics.median(wave_samples)) if wave_samples else avg_wave
    return {
        "runs": runs,
        "wins": wins,
        "avg_wave": avg_wave,
        "median_wave": median_wave,
        "max_wave": max_wave,
        "avg_total_return": avg_return,
        "unique_starting_weapons": len(weapons),
        "starting_weapons": sorted(weapons),
        "per_char": per_char_out,
        "transitions": int(total_transitions),
        "skipped_incomplete": int(skipped_incomplete),
        "skipped_wrong_danger": int(wrong_danger),
    }


def _summarize_chunk_stats(
    samples: Sequence[Mapping[str, Any]],
    raw_stats: Mapping[str, Any],
) -> dict[str, Any]:
    runs = int(raw_stats.get("runs", 0))
    avg_w = float(raw_stats.get("avg_wave", 0.0))
    avg_r = float(raw_stats.get("avg_total_return", 0.0))
    per_char_out: dict[str, dict[str, Any]] = {}
    pc = raw_stats.get("per_char", {})
    if isinstance(pc, Mapping):
        for cid, ci in pc.items():
            if not isinstance(ci, Mapping):
                continue
            cr = int(ci.get("runs", 0))
            per_char_out[str(cid)] = {
                "runs": cr,
                "wins": int(ci.get("wins", 0)),
                "waves_sum": float(ci.get("avg_wave", 0.0)) * cr,
                "returns_sum": float(ci.get("avg_return", 0.0)) * cr,
            }
    # Derive final_waves per run_id only if small chunk metadata is available.
    by_rid_max_w: dict[str, int] = {}
    for s in samples:
        rid = str(s.get("run_id") or "")
        w = int(s.get("wave", 0))
        if rid and w > by_rid_max_w.get(rid, 0):
            by_rid_max_w[rid] = w
    return {
        "runs": runs,
        "wins": int(raw_stats.get("wins", 0)),
        "waves_sum": avg_w * runs,
        "max_wave": int(raw_stats.get("max_wave", 0)),
        "returns_sum": avg_r * runs,
        "skipped_wrong_danger": int(raw_stats.get("skipped_wrong_danger", 0)),
        "starting_weapons": list(raw_stats.get("starting_weapons", [])),
        "per_char": per_char_out,
        "final_waves": list(by_rid_max_w.values()),
    }


def load_or_update_cached_store(
    *,
    episodes_dirs: Sequence[str | Path],
    cache_dir: Path,
    catalog: HextechCatalog,
    target_danger: int,
    gamma: float,
    pack_fn: Callable[[list[Any], torch.device], Any],
    max_gpu_store_gb: float = 11.0,
    prefer_gpu_store: bool = True,
    chunk_files: int = DEFAULT_CHUNK_FILES,
    max_recent_runs: int = 0,
) -> tuple[dict[str, Any], int, list[str], dict[str, Any], torch.device, bool]:
    """Incrementally cache completed episode transitions and return merged compact tensors.

    Returns ``(data_dict, num_samples, sample_run_ids, dataset_stats, actual_store_device, fell_back_to_cpu)``.
    """
    t0 = time.perf_counter()
    schema = {
        "ver": CACHE_SCHEMA_VER,
        "code_hash": _compute_code_hash(),
        "target_danger": int(target_danger),
        "gamma": round(float(gamma), 6),
        "meta_feat_dim": int(META_FEAT_DIM),
        "lock_feat_dim": int(LOCK_FEAT_DIM),
        "num_augments": int(catalog.num_augments),
        "feat_dim": int(catalog.feat_dim),
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.json"
    manifest: dict[str, Any] = {"schema": schema, "next_chunk": 0, "chunks": []}

    if manifest_path.exists():
        try:
            loaded_m = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded_m, dict) and loaded_m.get("schema") == schema:
                manifest = loaded_m
            else:
                print("[rl_cache] schema changed; rebuilding compact replay cache", flush=True)
                for old in cache_dir.glob("chunk_*.pt"):
                    try:
                        old.unlink()
                    except OSError:
                        pass
        except Exception:
            manifest = {"schema": schema, "next_chunk": 0, "chunks": []}

    all_paths = _collect_episode_paths(episodes_dirs)
    disk_sig: dict[str, tuple[int, int]] = {}
    for p in all_paths:
        try:
            st = p.stat()
            disk_sig[str(p)] = (int(st.st_size), int(st.st_mtime_ns))
        except OSError:
            continue

    # Retain only valid chunks whose files are still present and unchanged.
    valid_chunks: list[dict[str, Any]] = []
    cached_files: set[str] = set()
    for ch in manifest.get("chunks", []):
        ch_path = cache_dir / str(ch.get("file", ""))
        ch_files = ch.get("files") or {}
        if not ch_path.exists() or not ch_files:
            continue
        all_ok = True
        for fkey, sig in ch_files.items():
            cur = disk_sig.get(fkey)
            if cur is None or [cur[0], cur[1]] != list(sig):
                all_ok = False
                break
        if all_ok:
            valid_chunks.append(ch)
            cached_files.update(ch_files.keys())
        else:
            try:
                ch_path.unlink()
            except OSError:
                pass

    new_completed: list[Path] = []
    skipped_incomplete = 0
    for p in all_paths:
        key = str(p)
        if key in cached_files or key not in disk_sig:
            continue
        if not _has_run_end_fast(p):
            skipped_incomplete += 1
            continue
        new_completed.append(p)

    # Parse and cache newly completed files in bounded chunks.
    next_id = int(manifest.get("next_chunk", 0))
    newly_parsed = 0
    for start in range(0, len(new_completed), max(1, int(chunk_files))):
        batch_paths = new_completed[start : start + max(1, int(chunk_files))]
        samples, raw_stats = load_rl_transitions(
            batch_paths,
            catalog,
            target_danger=int(target_danger),
            gamma=float(gamma),
        )
        # Skip storing empty chunks? Still record them so wrong-danger files aren't re-parsed.
        sample_rids = [
            str(s.get("run_id") if s.get("run_id") is not None else (s.get("meta") or {}).get("run_id", "unknown"))
            for s in samples
        ]
        chunk_stats = _summarize_chunk_stats(samples, raw_stats)
        for s in samples:
            s["sample_weight"] = 1.0
        packed_store = pack_fn(samples, torch.device("cpu")) if samples else None
        del samples
        gc.collect()

        fname = f"chunk_{next_id:04d}.pt"
        next_id += 1
        _atomic_torch_save(
            {
                "data": packed_store.data if packed_store is not None else {},
                "num_samples": int(packed_store.num_samples) if packed_store is not None else 0,
                "run_ids": sample_rids,
                "stats": chunk_stats,
            },
            cache_dir / fname,
        )
        ch_entry = {
            "file": fname,
            "num_samples": int(packed_store.num_samples) if packed_store is not None else 0,
            "files": {str(p): [disk_sig[str(p)][0], disk_sig[str(p)][1]] for p in batch_paths},
            "stats": chunk_stats,
        }
        valid_chunks.append(ch_entry)
        del packed_store
        gc.collect()
        _atomic_write_json(
            manifest_path,
            {"schema": schema, "next_chunk": next_id, "chunks": valid_chunks},
        )
        newly_parsed += len(batch_paths)
        print(
            f"[rl_cache] cached chunk {fname}: +{len(batch_paths)} files "
            f"({newly_parsed}/{len(new_completed)} new)",
            flush=True,
        )

    manifest = {"schema": schema, "next_chunk": next_id, "chunks": valid_chunks}
    _atomic_write_json(manifest_path, manifest)

    # Optional sliding-window policy-era selection (never deletes disk files or cache chunks).
    selected_chunks = valid_chunks
    if int(max_recent_runs) > 0 and valid_chunks:
        target_runs = int(max_recent_runs)
        picked: list[dict[str, Any]] = []
        acc_runs = 0
        for ch in reversed(valid_chunks):
            picked.append(ch)
            ch_runs = int((ch.get("stats") or {}).get("runs", 0))
            acc_runs += ch_runs
            if acc_runs >= target_runs:
                break
        picked.reverse()
        selected_chunks = picked
        if len(selected_chunks) < len(valid_chunks):
            print(
                f"[rl_cache] sliding window: using newest {len(selected_chunks)}/{len(valid_chunks)} "
                f"chunks (~{acc_runs} runs, target>={target_runs})",
                flush=True,
            )

    # Load selected valid compact chunks onto CPU first to check exact byte size before VRAM upload.
    parts: list[tuple[dict[str, Any], int]] = []
    all_rids: list[str] = []
    chunk_stats_list: list[Mapping[str, Any]] = []
    total_bytes = 0
    for ch in selected_chunks:
        payload = torch.load(str(cache_dir / ch["file"]), map_location="cpu", weights_only=False)
        n_ch = int(payload.get("num_samples", 0))
        d_ch = payload.get("data") or {}
        if n_ch > 0 and d_ch:
            parts.append((d_ch, n_ch))
            all_rids.extend(payload.get("run_ids") or [])
            total_bytes += _tree_bytes(d_ch)
        if isinstance(payload.get("stats"), Mapping):
            chunk_stats_list.append(payload["stats"])

    est_gb = total_bytes / 1e9
    max_gb = max(0.5, float(max_gpu_store_gb))
    fell_back_to_cpu = False
    if prefer_gpu_store and torch.cuda.is_available():
        free_cap_gb = max_gb
        try:
            free_b, _total_b = torch.cuda.mem_get_info()
            # Reserve 6.0 GB headroom for activations, grads, and ROCm buffers (and other apps/games).
            free_cap_gb = min(max_gb, max(0.0, (free_b / 1e9) - 6.0))
        except Exception:
            pass
        if est_gb <= free_cap_gb:
            store_device = torch.device("cuda")
        else:
            store_device = torch.device("cpu")
            fell_back_to_cpu = True
            print(
                f"[rl_cache] replay store is {est_gb:.2f} GB (> {free_cap_gb:.2f} GB safe VRAM budget); "
                f"keeping store on CPU to avoid VRAM spillover",
                flush=True,
            )
    else:
        store_device = torch.device("cpu")

    merged_data, total_n = concat_store_dicts(parts, torch.device("cpu"))
    del parts
    gc.collect()
    if store_device.type == "cuda":
        merged_data, total_n = concat_store_dicts([(merged_data, total_n)], store_device)
        gc.collect()

    merged_stats = _merge_dataset_stats(chunk_stats_list, total_n, skipped_incomplete)
    dt = time.perf_counter() - t0
    print(
        f"[rl_cache] ready in {dt:.2f}s: {merged_stats['runs']} runs, {total_n} transitions, "
        f"{est_gb:.2f} GB on {store_device} (reused={len(cached_files)}, parsed_new={newly_parsed})",
        flush=True,
    )
    return merged_data, total_n, all_rids, merged_stats, store_device, fell_back_to_cpu
