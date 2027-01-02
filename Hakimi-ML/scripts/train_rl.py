"""Train the reward-driven offline-to-online RL agent (BuildRLNet, IQL + AWAC).

Usage::

    python scripts/train_rl.py --episodes-dirs data_rl/replay --out-dir checkpoints_rl
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brotato_ml.catalog import HextechCatalog, load_catalog
from brotato_ml.dataset import FEATURE_KEYS, INT_FEATURE_KEYS
from brotato_ml.features import load_item_mech_vocab
from brotato_ml.models.rl_agent_net import BuildRLNet, compute_iql_loss
from brotato_ml.sanity_probe import format_sanity_probe_summary, run_physical_sanity_probe
from brotato_ml.rewards import RETURN_SCALE, WAVE_REWARD_GAMMA
from brotato_ml.rl_dataset import (
    LOCK_FEAT_DIM,
    META_FEAT_DIM,
    RLTransitionDataset,
    collate_rl_batch,
    load_rl_transitions,
    split_rl_transitions_by_run,
    split_rl_transitions_by_run_kfold,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Hakimi-ML reward-driven RL agent")
    parser.add_argument(
        "--episodes-dirs",
        dest="episodes_dirs",
        nargs="+",
        default=["data_rl/replay"],
    )
    parser.add_argument(
        "--sim-dirs",
        dest="sim_dirs",
        nargs="*",
        default=[],
        help="Optional Dyna simulated replay directories (train-only, never in val)",
    )
    parser.add_argument(
        "--sim-weight",
        dest="sim_weight",
        type=float,
        default=0.20,
        help="Sample weight assigned to simulated Dyna transitions relative to real=1.0",
    )
    parser.add_argument("--out-dir", dest="out_dir", default="checkpoints_rl")
    parser.add_argument("--init-checkpoint", dest="init_checkpoint", default=None)
    parser.add_argument("--target-danger", dest="target_danger", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument(
        "--warmstart-lr-scale",
        dest="warmstart_lr_scale",
        type=float,
        default=0.35,
        help="LR multiplier applied when warm-starting from a compatible checkpoint",
    )
    parser.add_argument("--weight-decay", dest="weight_decay", type=float, default=1e-2)
    parser.add_argument("--tau", type=float, default=0.70)
    parser.add_argument("--gamma", type=float, default=WAVE_REWARD_GAMMA)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--d-model", dest="d_model", type=int, default=64)
    parser.add_argument("--n-layers", dest="n_layers", type=int, default=1)
    parser.add_argument("--n-heads", dest="n_heads", type=int, default=4)
    parser.add_argument("--ensemble-size", dest="ensemble_size", type=int, default=1)
    parser.add_argument(
        "--gpu-resident",
        dest="gpu_resident",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--amp",
        dest="amp",
        choices=["auto", "bf16", "fp16", "off"],
        default="auto",
        help="Mixed precision mode on CUDA/ROCm (auto enables bf16 when supported and batch_size>=512)",
    )
    parser.add_argument(
        "--no-cache",
        dest="no_cache",
        action="store_true",
        help="Disable incremental compact replay tensor cache",
    )
    parser.add_argument(
        "--max-gpu-store-gb",
        dest="max_gpu_store_gb",
        type=float,
        default=11.0,
        help="VRAM safety cap for GPU-resident replay tensor store (GB); falls back to CPU above cap",
    )
    parser.add_argument(
        "--max-recent-runs",
        dest="max_recent_runs",
        type=int,
        default=0,
        help="Optional sliding replay window: load only the newest cache chunks covering at least N runs (0 = all)",
    )
    parser.add_argument(
        "--cache-dir",
        dest="cache_dir",
        default=None,
        help="Optional override directory for incremental replay cache (defaults to <out-dir>/rl_cache)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument(
        "--mono-weight",
        dest="mono_weight",
        type=float,
        default=0.5,
        help="Weight for train-only counterfactual monotonicity hinge loss (calibrated from grad-norm ratio; 0 disables)",
    )
    parser.add_argument("--device", default="auto")
    return parser


def _resolve_device(device_arg: str) -> torch.device:
    text = str(device_arg or "auto").strip().lower()
    if text == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if text.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(text)


def _move_value(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device=device)
    if isinstance(value, Mapping):
        return {key: _move_value(val, device) for key, val in value.items()}
    if isinstance(value, list):
        return [_move_value(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_value(item, device) for item in value)
    return value


def _move_batch(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: _move_value(value, device) for key, value in batch.items()}


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def _atomic_replace(tmp_path: Path, dst: Path) -> None:
    last_exc: Exception | None = None
    for _attempt in range(4):
        try:
            os.replace(tmp_path, dst)
            return
        except PermissionError as exc:
            last_exc = exc
            time.sleep(0.05)
    if last_exc is not None:
        raise last_exc


def _atomic_torch_save(payload: Any, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    torch.save(payload, tmp)
    _atomic_replace(tmp, dst)


def _state_dict_is_healthy(sd: Mapping[str, Any] | None, *, max_abs: float = 1e3) -> tuple[bool, str]:
    """Verify every floating-point tensor in a state dict is finite and bounded."""
    if not isinstance(sd, Mapping) or not sd:
        return False, "empty state_dict"
    for name, val in sd.items():
        if isinstance(val, torch.Tensor) and val.is_floating_point():
            if not bool(torch.isfinite(val).all().item()):
                return False, f"non-finite tensor: {name}"
            if val.numel() > 0:
                mx = float(val.abs().max().item())
                if not math.isfinite(mx) or mx >= max_abs:
                    return False, f"extreme tensor {name}: max_abs={mx:.3e}"
    return True, "ok"


def _metrics_are_healthy(metrics: Mapping[str, Any] | None) -> tuple[bool, str]:
    """Reject disguised NaN->0.0 losses and exploded ROCm/HIP corruption metrics."""
    if not isinstance(metrics, Mapping):
        return False, "missing metrics"
    loss = _safe_float(metrics.get("loss", float("nan")), float("nan"))
    v_loss = _safe_float(metrics.get("v_loss", float("nan")), float("nan"))
    if not math.isfinite(loss) or loss <= 1e-4:
        return False, f"suspicious loss={loss}"
    if not math.isfinite(v_loss) or v_loss > 100.0:
        return False, f"exploded v_loss={v_loss}"
    return True, "ok"


def _atomic_write_text(text: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    _atomic_replace(tmp, dst)


_MASK_FEATURE_KEYS = frozenset({"weapon_mask", "hextech_mask"})
_UINT8_FEATURE_KEYS = frozenset({"item_mech_counts"})


def _upcast_batch(node: Any) -> Any:
    """Upcast compact stored tensors (fp16/uint8/int16) to model dtypes on slice."""
    if isinstance(node, torch.Tensor):
        if node.dtype == torch.float16 or node.dtype == torch.uint8:
            return node.to(dtype=torch.float32)
        if node.dtype == torch.int16:
            return node.to(dtype=torch.long)
        return node
    if isinstance(node, Mapping):
        return {key: _upcast_batch(val) for key, val in node.items()}
    return node


def _slice_tree(node: Any, idx: Any) -> Any:
    if isinstance(node, torch.Tensor):
        return node[idx]
    if isinstance(node, Mapping):
        return {key: _slice_tree(val, idx) for key, val in node.items()}
    return node


def _compact_storage_dtype(feat_name: str) -> torch.dtype:
    if feat_name in INT_FEATURE_KEYS:
        return torch.int16
    if feat_name in _MASK_FEATURE_KEYS or feat_name in _UINT8_FEATURE_KEYS:
        return torch.uint8
    return torch.float16


def _pack_feature_into(
    dst: torch.Tensor, dst_idx: Any, arr_like: Any, feat_name: str
) -> None:
    arr = np.asarray(arr_like)
    if feat_name in INT_FEATURE_KEYS:
        arr = np.clip(arr, -32768, 32767).astype(np.int16, copy=False)
    elif feat_name in _MASK_FEATURE_KEYS:
        arr = (arr > 0.5).astype(np.uint8, copy=False)
    elif feat_name in _UINT8_FEATURE_KEYS:
        arr = np.clip(np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0), 0.0, 255.0).astype(
            np.uint8, copy=False
        )
    else:
        arr = np.clip(np.nan_to_num(arr, nan=0.0, posinf=65000.0, neginf=-65000.0), -65000.0, 65000.0).astype(
            np.float16, copy=False
        )
    idx_ndim = len(dst_idx) if isinstance(dst_idx, tuple) else 1
    if dst.ndim == idx_ndim:
        scalar = arr.reshape(-1)[0]
        dst[dst_idx] = int(scalar) if feat_name in INT_FEATURE_KEYS else float(scalar)
    else:
        dst[dst_idx].copy_(torch.from_numpy(np.ascontiguousarray(arr)))


class CompactRLTensorStore:
    """Single shared compact (fp16/int16/uint8) store across all ensemble members."""

    def __init__(self, data: dict[str, Any], num_samples: int, device: torch.device) -> None:
        self.data = data
        self.num_samples = int(num_samples)
        self.device = device

    @classmethod
    def from_samples(
        cls,
        all_samples: list[Any],
        device: torch.device | None = None,
    ) -> "CompactRLTensorStore":
        target_dev = device if device is not None else torch.device("cpu")
        n = len(all_samples)
        if n == 0:
            return cls({}, 0, target_dev)

        first = all_samples[0]
        max_k = 1
        for s in all_samples:
            cands = s.get("cand_states") or []
            if len(cands) > max_k:
                max_k = len(cands)

        def _alloc_state_group(extra_dims: tuple[int, ...] = ()) -> dict[str, torch.Tensor]:
            grp: dict[str, torch.Tensor] = {}
            for name in FEATURE_KEYS:
                shape = (n, *extra_dims, *np.asarray(first["state_before"][name]).shape)
                grp[name] = torch.zeros(shape, dtype=_compact_storage_dtype(name))
            return grp

        data: dict[str, Any] = {
            "state_before": _alloc_state_group(),
            "afterstate": _alloc_state_group(),
            "next_state": _alloc_state_group(),
            "cand_states": _alloc_state_group((max_k,)),
            "cand_mask": torch.zeros((n, max_k), dtype=torch.uint8),
            "meta_feats": torch.zeros((n, META_FEAT_DIM), dtype=torch.float32),
            "lock_feats": torch.zeros((n, LOCK_FEAT_DIM), dtype=torch.float32),
            "action_type": torch.zeros((n,), dtype=torch.int16),
            "cand_pos": torch.full((n,), -1, dtype=torch.int16),
            "wave_reward": torch.zeros((n,), dtype=torch.float32),
            "mc_return": torch.zeros((n,), dtype=torch.float32),
            "done": torch.zeros((n,), dtype=torch.bool),
            "truncated": torch.zeros((n,), dtype=torch.bool),
            "next_survive": torch.zeros((n,), dtype=torch.float32),
            "rem_waves": torch.zeros((n,), dtype=torch.float32),
            "sample_weight": torch.ones((n,), dtype=torch.float32),
        }

        sb_d = data["state_before"]
        af_d = data["afterstate"]
        ns_d = data["next_state"]
        cs_d = data["cand_states"]
        cm_d = data["cand_mask"]
        mf_d = data["meta_feats"]
        lf_d = data["lock_feats"]
        at_d = data["action_type"]
        cp_d = data["cand_pos"]
        wr_d = data["wave_reward"]
        mc_d = data["mc_return"]
        dn_d = data["done"]
        tr_d = data["truncated"]
        sv_d = data["next_survive"]
        rw_d = data["rem_waves"]
        sw_d = data["sample_weight"]

        for i in range(n):
            s = all_samples[i]
            all_samples[i] = None  # Free Python dict incrementally while packing.
            s_b = s["state_before"]
            s_a = s["afterstate"]
            s_n = s["next_state"]
            for name in FEATURE_KEYS:
                _pack_feature_into(sb_d[name], i, s_b[name], name)
                _pack_feature_into(af_d[name], i, s_a[name], name)
                _pack_feature_into(ns_d[name], i, s_n[name], name)
            cands = s.get("cand_states") or []
            n_cands = min(len(cands), max_k)
            if n_cands > 0:
                cm_d[i, :n_cands] = 1
                for k_idx in range(n_cands):
                    ck = cands[k_idx]
                    for name in FEATURE_KEYS:
                        _pack_feature_into(cs_d[name], (i, k_idx), ck[name], name)
            mf_arr = np.asarray(s.get("meta_feats", np.zeros(META_FEAT_DIM, dtype=np.float32)), dtype=np.float32)
            mf_d[i].copy_(torch.from_numpy(np.ascontiguousarray(mf_arr)))
            lf_arr = np.asarray(s.get("lock_feats", np.zeros(LOCK_FEAT_DIM, dtype=np.float32)), dtype=np.float32)
            lf_d[i].copy_(torch.from_numpy(np.ascontiguousarray(lf_arr)))
            at_d[i] = int(s.get("action_type", 0))
            cp_d[i] = int(s.get("cand_pos", -1))
            wr_d[i] = float(s.get("wave_reward", 0.0))
            mc_d[i] = float(s.get("mc_return", 0.0))
            dn_d[i] = bool(s.get("done", False))
            tr_d[i] = bool(s.get("truncated", False))
            sv_d[i] = float(s.get("next_survive", 0.0))
            rw_d[i] = float(s.get("rem_waves", 0.0))
            sw_d[i] = float(s.get("sample_weight", 1.0))
            if (i + 1) % 16384 == 0:
                gc.collect()

        gc.collect()
        if target_dev.type == "cuda":
            for key in list(data.keys()):
                val = data[key]
                if isinstance(val, dict):
                    for sk in list(val.keys()):
                        val[sk] = val[sk].to(device=target_dev)
                else:
                    data[key] = val.to(device=target_dev)
            gc.collect()
        return cls(data, n, target_dev)

    def iter_batches(
        self,
        batch_size: int,
        *,
        shuffle: bool,
        generator: torch.Generator | None = None,
    ) -> Iterator[dict[str, Any]]:
        if self.num_samples <= 0:
            return
        bsz = max(1, int(batch_size))
        if shuffle:
            perm = torch.randperm(self.num_samples, device=self.device, generator=generator)
            for start in range(0, self.num_samples, bsz):
                yield _upcast_batch(_slice_tree(self.data, perm[start : start + bsz]))
        else:
            for start in range(0, self.num_samples, bsz):
                yield _upcast_batch(_slice_tree(self.data, slice(start, min(self.num_samples, start + bsz))))


class IndexedBatchView:
    """Zero-copy fold view over a shared ``CompactRLTensorStore``."""

    def __init__(self, store: CompactRLTensorStore, indices: torch.Tensor) -> None:
        self.store = store
        self.indices = indices.to(device=store.device, dtype=torch.long)
        self.num_samples = int(self.indices.numel())
        self.device = store.device

    def iter_batches(
        self,
        batch_size: int,
        *,
        shuffle: bool,
        generator: torch.Generator | None = None,
    ) -> Iterator[dict[str, Any]]:
        if self.num_samples <= 0:
            return
        bsz = max(1, int(batch_size))
        if shuffle:
            perm = torch.randperm(self.num_samples, device=self.device, generator=generator)
            order = self.indices[perm]
        else:
            order = self.indices
        for start in range(0, self.num_samples, bsz):
            batch_idx = order[start : min(self.num_samples, start + bsz)]
            yield _upcast_batch(_slice_tree(self.store.data, batch_idx))


class GPUResidentBatchStore(CompactRLTensorStore):
    """Backward-compatible wrapper around ``CompactRLTensorStore``."""

    def __init__(self, samples: Sequence[Mapping[str, Any]], device: torch.device) -> None:
        buf = list(samples)
        built = CompactRLTensorStore.from_samples(buf, device=device)
        super().__init__(built.data, built.num_samples, built.device)


def _resolve_amp_dtype(amp_arg: str, device: torch.device, batch_size: int) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    mode = str(amp_arg or "auto").strip().lower()
    if mode == "off":
        return None
    if mode == "bf16":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else None
    if mode == "fp16":
        return torch.float16
    if batch_size >= 512 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return None


def _evaluate(
    model: BuildRLNet,
    target_model: BuildRLNet,
    loader: Any,
    device: torch.device,
    *,
    tau: float,
    gamma: float,
    return_scale: float,
    batch_size: int = 128,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    model.eval()
    target_model.eval()
    zero = torch.zeros((), dtype=torch.float32, device=device)
    totals: dict[str, torch.Tensor] = {
        "loss": zero.clone(),
        "v_loss": zero.clone(),
        "q_loss": zero.clone(),
        "meta_loss": zero.clone(),
        "rank_loss": zero.clone(),
        "aux_loss": zero.clone(),
    }
    seen = 0
    is_batch_store = isinstance(loader, (CompactRLTensorStore, IndexedBatchView))
    batch_iter = (
        loader.iter_batches(batch_size, shuffle=False)
        if is_batch_store
        else loader
    )
    use_amp = (device.type == "cuda") and (amp_dtype is not None)
    with torch.no_grad():
        for raw_batch in batch_iter:
            batch = raw_batch if (is_batch_store and loader.device == device) else _move_batch(raw_batch, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                _, metrics = compute_iql_loss(
                    model,
                    target_model,
                    batch,
                    tau=tau,
                    gamma=gamma,
                    return_scale=return_scale,
                    return_tensor_metrics=True,
                )
            bsz = int(batch["wave_reward"].shape[0])
            for key in totals:
                val = metrics.get(key)
                if isinstance(val, torch.Tensor):
                    totals[key] = totals[key] + val.to(dtype=torch.float32) * float(bsz)
                elif val is not None:
                    totals[key] = totals[key] + float(val) * float(bsz)
            seen += bsz
    denom = max(1, seen)
    return {
        key: _safe_float(float(val.detach().cpu().item()) / denom)
        for key, val in totals.items()
    }


def _arch_matches(
    saved_kwargs: Mapping[str, Any] | None,
    target_kwargs: Mapping[str, Any],
    *,
    allow_meta_expand: bool = False,
) -> bool:
    if not isinstance(saved_kwargs, Mapping):
        return False
    for key in ("num_augments", "feat_dim", "d_model", "n_layers", "n_heads"):
        if key not in saved_kwargs:
            return False
        if int(saved_kwargs[key]) != int(target_kwargs[key]):
            return False
    # Legacy checkpoints omitted meta_feat_dim and used 8D advisor_score features.
    saved_meta_dim = int(saved_kwargs.get("meta_feat_dim", 8))
    target_meta_dim = int(target_kwargs.get("meta_feat_dim", META_FEAT_DIM))
    if saved_meta_dim != target_meta_dim:
        # Allow lossless upward migration from 6D (zero-advisor) to 9D (with upgrade offer/cost stats).
        if allow_meta_expand and saved_meta_dim == 6 and target_meta_dim > saved_meta_dim:
            pass
        else:
            return False
    saved_mech_items = int(saved_kwargs.get("num_mech_items", 0) or 0)
    saved_mech_tokens = int(saved_kwargs.get("num_mech_tokens", 0) or 0)
    target_mech_items = int(target_kwargs.get("num_mech_items", 0) or 0)
    target_mech_tokens = int(target_kwargs.get("num_mech_tokens", 0) or 0)
    if (saved_mech_items, saved_mech_tokens) != (target_mech_items, target_mech_tokens):
        # Allow lossless warm-start from legacy checkpoints without item_mech_proj (0, 0)
        # into zero-initialized residual item_mech_proj.
        if (
            allow_meta_expand
            and saved_mech_items == 0
            and saved_mech_tokens == 0
            and target_mech_items > 0
            and target_mech_tokens > 0
        ):
            return True
        return False
    return True


def _load_init_state(
    init_ckpt: Mapping[str, Any] | None,
    model: BuildRLNet,
    model_kwargs: Mapping[str, Any],
    member_idx: int,
) -> bool:
    if not isinstance(init_ckpt, Mapping):
        return False
    saved_kwargs = init_ckpt.get("model_kwargs")
    if isinstance(saved_kwargs, Mapping) and not _arch_matches(
        saved_kwargs, model_kwargs, allow_meta_expand=True
    ):
        print(
            f"[train_rl] init_checkpoint arch mismatch "
            f"(ckpt d={saved_kwargs.get('d_model')}/L={saved_kwargs.get('n_layers')}/H={saved_kwargs.get('n_heads')}/M={saved_kwargs.get('meta_feat_dim', 8)} "
            f"vs target d={model_kwargs['d_model']}/L={model_kwargs['n_layers']}/H={model_kwargs['n_heads']}/M={model_kwargs.get('meta_feat_dim', META_FEAT_DIM)}); "
            f"training member {member_idx + 1} cleanly from scratch",
            flush=True,
        )
        return False
    ens_list = init_ckpt.get("ensemble_state_dicts")
    state_dict = None
    if isinstance(ens_list, list) and member_idx < len(ens_list) and isinstance(ens_list[member_idx], Mapping):
        state_dict = ens_list[member_idx]
    elif isinstance(init_ckpt.get("model_state_dict"), Mapping):
        state_dict = init_ckpt.get("model_state_dict")
    elif not isinstance(saved_kwargs, Mapping):
        state_dict = init_ckpt
    if not isinstance(state_dict, Mapping):
        return False
    try:
        sd = dict(state_dict)
        if "meta_mlp.0.weight" in sd and hasattr(model, "meta_mlp"):
            src_w = sd["meta_mlp.0.weight"]
            dst_w = model.meta_mlp[0].weight
            if (
                isinstance(src_w, torch.Tensor)
                and src_w.ndim == 2
                and src_w.shape[0] == dst_w.shape[0]
                and src_w.shape[1] < dst_w.shape[1]
            ):
                padded = torch.zeros_like(dst_w.data, dtype=src_w.dtype, device=src_w.device)
                padded[:, : src_w.shape[1]].copy_(src_w)
                sd["meta_mlp.0.weight"] = padded
                print(
                    f"[train_rl] member {member_idx + 1} zero-padded meta_mlp.0.weight "
                    f"{tuple(src_w.shape)} -> {tuple(padded.shape)} (lossless warm-start)",
                    flush=True,
                )
        # Reset upgrade_reroll output row (index 2) when migrating from legacy abs_q
        # checkpoints to zero-centered adv_paid advantage semantics so it starts at 0.
        if str(init_ckpt.get("upgrade_reroll_mode", "abs_q")) != "adv_paid":
            if hasattr(model, "meta_mlp") and isinstance(model.meta_mlp[-1], torch.nn.Linear):
                last_idx = len(model.meta_mlp) - 1
                w_key = f"meta_mlp.{last_idx}.weight"
                b_key = f"meta_mlp.{last_idx}.bias"
                if w_key in sd and isinstance(sd[w_key], torch.Tensor) and sd[w_key].shape[0] > 2:
                    w_clone = sd[w_key].clone()
                    w_clone[2].zero_()
                    sd[w_key] = w_clone
                if b_key in sd and isinstance(sd[b_key], torch.Tensor) and sd[b_key].shape[0] > 2:
                    b_clone = sd[b_key].clone()
                    b_clone[2].zero_()
                    sd[b_key] = b_clone
                print(
                    f"[train_rl] member {member_idx + 1} zeroed meta_mlp[{last_idx}] row 2 "
                    f"(upgrade_reroll abs_q -> adv_paid migration)",
                    flush=True,
                )
        # Preserve freshly loaded item_mech_table buffer when warm-starting legacy checkpoints
        # that had no item_mech_proj yet.
        saved_mech_tokens = int((saved_kwargs or {}).get("num_mech_tokens", 0) or 0)
        target_mech_tokens = int(model_kwargs.get("num_mech_tokens", 0) or 0)
        if saved_mech_tokens == 0 and target_mech_tokens > 0:
            sd.pop("item_mech_table", None)
            print(
                f"[train_rl] member {member_idx + 1} warm-started "
                f"(new item_mech_proj zero-init, tokens=0->{target_mech_tokens})",
                flush=True,
            )
        model.load_state_dict(sd, strict=False)
        return True
    except Exception as exc:
        print(f"[train_rl] failed to warm-start member {member_idx + 1} ({exc}); training fresh", flush=True)
        return False


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _train_single_member(
    *,
    member_idx: int,
    ensemble_size: int,
    member_seed: int,
    train_view: IndexedBatchView,
    val_view: IndexedBatchView,
    model_kwargs: dict[str, Any],
    device: torch.device,
    use_gpu_resident: bool,
    args: argparse.Namespace,
    init_ckpt: Mapping[str, Any] | None,
    dataset_stats: Mapping[str, Any],
    best_path: Path,
    latest_path: Path,
    item_mech_table: torch.Tensor | None = None,
) -> dict[str, Any]:
    _seed_everything(member_seed)
    t_member0 = time.perf_counter()

    batch_size = max(1, int(args.batch_size))
    model: BuildRLNet | None = None
    target_model: BuildRLNet | None = None
    optimizer: torch.optim.AdamW | None = None
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR | None = None
    num_train_out = int(train_view.num_samples)
    num_val_out = int(val_view.num_samples)
    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    best_sd: dict[str, torch.Tensor] | None = None
    latest_sd: dict[str, torch.Tensor] | None = None
    effective_lr = float(args.lr)

    try:
        idx_gen: torch.Generator | None = None
        try:
            idx_gen = torch.Generator(device=train_view.device)
            idx_gen.manual_seed(member_seed)
        except Exception:
            idx_gen = None

        model = BuildRLNet(**model_kwargs, item_mech_table=item_mech_table).to(device)
        loaded = _load_init_state(init_ckpt, model, model_kwargs, member_idx)
        base_lr = float(args.lr)
        lr_scale = max(0.05, min(1.0, float(getattr(args, "warmstart_lr_scale", 0.35))))
        effective_lr = base_lr * lr_scale if loaded else base_lr
        if loaded:
            if ensemble_size > 1:
                print(
                    f"[train_rl] member {member_idx + 1}/{ensemble_size} warm-started "
                    f"(effective_lr={effective_lr:.2e}, fixed_fold={member_idx}/{ensemble_size})",
                    flush=True,
                )
            else:
                print(
                    f"[train_rl] warm-started from {getattr(args, 'init_checkpoint', '')} "
                    f"(effective_lr={effective_lr:.2e})",
                    flush=True,
                )

        target_model = BuildRLNet(**model_kwargs, item_mech_table=item_mech_table).to(device)
        target_model.load_state_dict(model.state_dict())
        target_model.eval()
        for param in target_model.parameters():
            param.requires_grad_(False)

        amp_dtype = _resolve_amp_dtype(getattr(args, "amp", "auto"), device, batch_size)
        use_amp = (device.type == "cuda") and (amp_dtype is not None)
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
        eval_kwargs: dict[str, Any] = {
            "tau": float(args.tau),
            "gamma": float(args.gamma),
            "return_scale": RETURN_SCALE,
            "batch_size": batch_size,
            "amp_dtype": amp_dtype,
        }

        # Epoch-0 real-validation regression guard when warm-starting.
        best_core_loss = float("inf")
        guard_val_loss = float("inf")
        if loaded:
            ok_init_sd, init_sd_reason = _state_dict_is_healthy(model.state_dict())
            if not ok_init_sd:
                raise RuntimeError(
                    f"[train_rl] ABORT member {member_idx + 1}: loaded init weights corrupted ({init_sd_reason})"
                )
            init_val_metrics = _evaluate(model, target_model, val_view, device, **eval_kwargs)
            init_val_loss = _safe_float(init_val_metrics.get("loss", float("inf")), float("inf"))
            ok_init_m, init_m_reason = _metrics_are_healthy(init_val_metrics)
            if not ok_init_m:
                raise RuntimeError(
                    f"[train_rl] ABORT member {member_idx + 1}: epoch-0 baseline unhealthy ({init_m_reason}, metrics={init_val_metrics}); "
                    "possible ROCm/HIP silent kernel/VRAM glitch — refusing to overwrite checkpoint"
                )
            if math.isfinite(init_val_loss):
                best_val_loss = init_val_loss
                guard_val_loss = init_val_loss
                best_core_loss = _safe_float(init_val_metrics["v_loss"] + init_val_metrics["q_loss"], float("inf"))
                best_epoch = 0
                best_metrics = dict(init_val_metrics)
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                latest_sd = best_sd
                print(
                    f"[train_rl] member {member_idx + 1}/{ensemble_size} epoch 0 baseline "
                    f"val_loss={init_val_loss:.4f} val_v={init_val_metrics['v_loss']:.4f} "
                    f"val_q={init_val_metrics['q_loss']:.4f}",
                    flush=True,
                )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=effective_lr,
            weight_decay=float(args.weight_decay),
        )
        epochs = max(1, int(args.epochs))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=effective_lr * 0.05
        )

        ema = 0.995
        patience = max(0, int(getattr(args, "patience", 8)))
        no_improve = 0

        for epoch in range(1, epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            zero_t = torch.zeros((), dtype=torch.float32, device=device)
            running_t: dict[str, torch.Tensor] = {
                "loss": zero_t.clone(),
                "v_loss": zero_t.clone(),
                "q_loss": zero_t.clone(),
                "meta_loss": zero_t.clone(),
                "rank_loss": zero_t.clone(),
                "aux_loss": zero_t.clone(),
            }
            seen = 0
            bad_batches = 0
            for raw_batch in train_view.iter_batches(batch_size, shuffle=True, generator=idx_gen):
                batch = raw_batch if train_view.device == device else _move_batch(raw_batch, device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    loss, metrics = compute_iql_loss(
                        model,
                        target_model,
                        batch,
                        tau=float(args.tau),
                        gamma=float(args.gamma),
                        return_scale=RETURN_SCALE,
                        return_tensor_metrics=True,
                        mono_weight=float(getattr(args, "mono_weight", 0.0)),
                    )
                if not bool(torch.isfinite(loss).item()):
                    bad_batches += 1
                    optimizer.zero_grad(set_to_none=True)
                    if bad_batches > 50:
                        raise RuntimeError(
                            f"[train_rl] ABORT member {member_idx + 1} ep {epoch}: >50 non-finite losses"
                        )
                    continue
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    bad_grad = False
                    for param in model.parameters():
                        if param.grad is not None and not bool(torch.isfinite(param.grad).all().item()):
                            bad_grad = True
                            break
                    if bad_grad:
                        bad_batches += 1
                        optimizer.zero_grad(set_to_none=True)
                        if bad_batches > 50:
                            raise RuntimeError(
                                f"[train_rl] ABORT member {member_idx + 1} ep {epoch}: >50 non-finite grad steps"
                            )
                        continue
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                with torch.no_grad():
                    for t_param, m_param in zip(
                        target_model.parameters(), model.parameters()
                    ):
                        t_param.data.mul_(ema).add_(m_param.data, alpha=1.0 - ema)

                bsz = int(batch["wave_reward"].shape[0])
                for key in running_t:
                    val = metrics.get(key)
                    if isinstance(val, torch.Tensor):
                        running_t[key] = running_t[key] + torch.nan_to_num(
                            val.to(dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0
                        ) * float(bsz)
                    elif val is not None:
                        running_t[key] = running_t[key] + float(val) * float(bsz)
                seen += bsz

            if seen <= 0:
                raise RuntimeError(
                    f"[train_rl] ABORT member {member_idx + 1} ep {epoch}: 0 valid batches processed (bad_batches={bad_batches})"
                )
            scheduler.step()
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()
            denom = max(1, seen)
            train_metrics = {
                key: _safe_float(float(val.detach().cpu().item()) / denom)
                for key, val in running_t.items()
            }
            val_metrics = _evaluate(model, target_model, val_view, device, **eval_kwargs)
            val_loss = _safe_float(val_metrics.get("loss", 0.0), 0.0)
            if not math.isfinite(val_loss):
                val_loss = train_metrics["loss"]
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_metrics["loss"],
                    "val_loss": val_loss,
                    "train_metrics": train_metrics,
                    "val_metrics": val_metrics,
                }
            )
            prefix = (
                f"[rl m={member_idx + 1}/{ensemble_size} ep {epoch}/{epochs}]"
                if ensemble_size > 1
                else f"[rl epoch {epoch}/{epochs}]"
            )
            ep_sec = time.perf_counter() - t_ep
            core_loss = _safe_float(
                float(val_metrics.get("v_loss", 0.0)) + float(val_metrics.get("q_loss", 0.0)),
                float("inf"),
            )
            is_improved = (
                best_sd is None
                or val_loss < guard_val_loss
                or (
                    loaded
                    and core_loss < best_core_loss - 5e-4
                    and val_loss <= guard_val_loss + 0.015
                )
            )
            mark = " *" if is_improved else ""
            print(
                f"{prefix} ({ep_sec:.1f}s) train_loss={train_metrics['loss']:.4f} "
                f"val_loss={val_loss:.4f} val_v={val_metrics['v_loss']:.4f} "
                f"val_q={val_metrics['q_loss']:.4f} val_meta={val_metrics['meta_loss']:.4f} "
                f"val_rank={val_metrics['rank_loss']:.4f}{mark}",
                flush=True,
            )

            cpu_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ok_ep_sd, ep_sd_reason = _state_dict_is_healthy(cpu_sd)
            ok_ep_m, ep_m_reason = _metrics_are_healthy(val_metrics)
            if not ok_ep_sd or not ok_ep_m:
                raise RuntimeError(
                    f"[train_rl] ABORT member {member_idx + 1} ep {epoch}: unhealthy checkpoint "
                    f"(sd={ep_sd_reason}, metrics={ep_m_reason}, val={val_metrics})"
                )
            latest_sd = cpu_sd
            if ensemble_size == 1:
                checkpoint_payload = {
                    "checkpoint_version": 2,
                    "upgrade_reroll_mode": "adv_paid",
                    "ensemble_size": 1,
                    "model_state_dict": cpu_sd,
                    "model_kwargs": dict(model_kwargs),
                    "epoch": int(epoch),
                    "val_loss": float(val_loss),
                    "val_v_loss": _safe_float(val_metrics.get("v_loss", 0.0)),
                    "val_q_loss": _safe_float(val_metrics.get("q_loss", 0.0)),
                    "val_metrics": dict(val_metrics),
                    "dataset_stats": dataset_stats,
                    "reward_gamma": float(args.gamma),
                    "return_scale": RETURN_SCALE,
                }
                _atomic_torch_save(checkpoint_payload, latest_path)

            if is_improved:
                guard_val_loss = min(guard_val_loss, val_loss)
                best_val_loss = val_loss
                best_core_loss = min(best_core_loss, core_loss)
                best_epoch = epoch
                best_metrics = dict(val_metrics)
                best_sd = cpu_sd
                if ensemble_size == 1:
                    _atomic_torch_save(checkpoint_payload, best_path)
                no_improve = 0
            else:
                no_improve += 1
                if patience > 0 and no_improve >= patience:
                    print(
                        f"[train_rl] member {member_idx + 1}/{ensemble_size} early stopping at epoch {epoch} "
                        f"(best_epoch={best_epoch}, best_val_loss={best_val_loss:.4f})",
                        flush=True,
                    )
                    break

        if best_sd is None:
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if latest_sd is None:
            latest_sd = best_sd
        # Ensure single-member warm-start regression guard keeps pre-round best checkpoint on disk.
        if ensemble_size == 1 and loaded and best_epoch == 0:
            guard_payload = {
                "checkpoint_version": 2,
                "upgrade_reroll_mode": "adv_paid",
                "ensemble_size": 1,
                "model_state_dict": best_sd,
                "model_kwargs": dict(model_kwargs),
                "epoch": 0,
                "val_loss": float(best_val_loss),
                "val_v_loss": _safe_float(best_metrics.get("v_loss", 0.0)),
                "val_q_loss": _safe_float(best_metrics.get("q_loss", 0.0)),
                "val_metrics": dict(best_metrics),
                "dataset_stats": dataset_stats,
                "reward_gamma": float(args.gamma),
                "return_scale": RETURN_SCALE,
            }
            _atomic_torch_save(guard_payload, best_path)
    finally:
        del model, target_model, optimizer, scheduler
        gc.collect()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed_sec = time.perf_counter() - t_member0
    if ensemble_size > 1:
        print(
            f"[train_rl] member {member_idx + 1}/{ensemble_size} done in {elapsed_sec:.1f}s "
            f"(best_epoch={best_epoch}, best_val={best_val_loss:.4f})",
            flush=True,
        )
    return {
        "best_sd": best_sd,
        "latest_sd": latest_sd,
        "best_epoch": int(best_epoch),
        "best_val_loss": _safe_float(best_val_loss),
        "best_metrics": best_metrics,
        "history": history,
        "num_train_samples": num_train_out,
        "num_val_samples": num_val_out,
        "elapsed_sec": elapsed_sec,
        "effective_lr": float(effective_lr),
    }


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()
    seed = int(args.seed)
    _seed_everything(seed)

    device = _resolve_device(getattr(args, "device", "auto"))
    gpu_resident_arg = getattr(args, "gpu_resident", None)
    use_gpu_resident = (
        bool(gpu_resident_arg) if gpu_resident_arg is not None else (device.type == "cuda")
    )
    catalog: HextechCatalog = load_catalog()
    episodes_dirs = args.episodes_dirs
    if isinstance(episodes_dirs, (str, Path)):
        episodes_dirs = [episodes_dirs]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    use_cache = not bool(getattr(args, "no_cache", False))
    max_gpu_store_gb = float(getattr(args, "max_gpu_store_gb", 11.0))
    batch_size = max(1, int(args.batch_size))
    amp_dtype = _resolve_amp_dtype(getattr(args, "amp", "auto"), device, batch_size)
    if device.type == "cuda":
        print(
            f"[train_rl] device={device} batch_size={batch_size} "
            f"amp={str(amp_dtype) if amp_dtype is not None else 'off'} cache={use_cache}",
            flush=True,
        )

    sim_dirs = list(getattr(args, "sim_dirs", None) or [])
    sim_weight = max(0.0, float(getattr(args, "sim_weight", 0.20)))
    sim_samples: list[dict[str, Any]] = []
    if sim_dirs and sim_weight > 0.0:
        sim_loaded, sim_stats = load_rl_transitions(
            sim_dirs,
            catalog,
            target_danger=int(args.target_danger),
            gamma=float(args.gamma),
        )
        for s in sim_loaded:
            s["sample_weight"] = sim_weight
        sim_samples = sim_loaded
        print(
            f"[train_rl] loaded {len(sim_samples)} Dyna sim transitions from {sim_stats.get('runs', 0)} "
            f"sim runs (sim_weight={sim_weight:.2f}, val=100% real)",
            flush=True,
        )
    num_sim_samples = len(sim_samples)

    if use_cache:
        from brotato_ml.rl_cache import concat_store_dicts, load_or_update_cached_store

        _cache_dir = Path(args.cache_dir) if getattr(args, "cache_dir", None) else (out_dir / "rl_cache")
        real_data, n_real, sample_rids, dataset_stats, store_device, _fell_back = (
            load_or_update_cached_store(
                episodes_dirs=list(episodes_dirs),
                cache_dir=_cache_dir,
                catalog=catalog,
                target_danger=int(args.target_danger),
                gamma=float(args.gamma),
                pack_fn=CompactRLTensorStore.from_samples,
                max_gpu_store_gb=max_gpu_store_gb,
                prefer_gpu_store=use_gpu_resident,
                max_recent_runs=int(getattr(args, "max_recent_runs", 0)),
            )
        )
        if n_real <= 0:
            raise ValueError(f"No RL transitions found in {episodes_dirs}")
        if _fell_back:
            use_gpu_resident = False
        if sim_samples:
            sim_store = CompactRLTensorStore.from_samples(sim_samples, device=torch.device("cpu"))
            del sim_samples
            gc.collect()
            if store_device.type == "cuda":
                real_cpu, n_real_cpu = concat_store_dicts([(real_data, n_real)], torch.device("cpu"))
                del real_data
                merged_data, total_n = concat_store_dicts(
                    [(real_cpu, n_real_cpu), (sim_store.data, sim_store.num_samples)],
                    store_device,
                )
                del real_cpu, sim_store
            else:
                merged_data, total_n = concat_store_dicts(
                    [(real_data, n_real), (sim_store.data, sim_store.num_samples)],
                    store_device,
                )
                del real_data, sim_store
            shared_store = CompactRLTensorStore(merged_data, total_n, store_device)
        else:
            shared_store = CompactRLTensorStore(real_data, n_real, store_device)
    else:
        samples, dataset_stats = load_rl_transitions(
            list(episodes_dirs),
            catalog,
            target_danger=int(args.target_danger),
            gamma=float(args.gamma),
        )
        if not samples:
            raise ValueError(f"No RL transitions found in {episodes_dirs}")
        for s in samples:
            s["sample_weight"] = 1.0
        n_real = len(samples)
        sample_rids = [
            str(s.get("run_id") if s.get("run_id") is not None else (s.get("meta") or {}).get("run_id", "unknown"))
            for s in samples
        ]
        all_samples: list[Any] = list(samples)
        if sim_samples:
            all_samples.extend(sim_samples)
        del samples, sim_samples
        gc.collect()
        store_device = device if use_gpu_resident else torch.device("cpu")
        shared_store = CompactRLTensorStore.from_samples(all_samples, device=store_device)
        del all_samples
        gc.collect()

    n_heads = max(1, int(getattr(args, "n_heads", 4)))
    n_layers = max(1, int(getattr(args, "n_layers", 1)))
    d_model = int(args.d_model)
    if d_model % n_heads != 0:
        d_model = max(n_heads, (d_model // n_heads) * n_heads)
    ensemble_size = max(1, int(getattr(args, "ensemble_size", 1)))
    item_mech_vocab = load_item_mech_vocab()
    item_mech_table_t = torch.from_numpy(item_mech_vocab["matrix"])
    model_kwargs: dict[str, Any] = {
        "num_augments": int(catalog.num_augments),
        "feat_dim": int(catalog.feat_dim),
        "d_model": int(d_model),
        "char_emb_dim": 16,
        "n_heads": int(n_heads),
        "n_layers": int(n_layers),
        "dropout": float(args.dropout),
        "meta_feat_dim": int(META_FEAT_DIM),
        "num_mech_items": int(item_mech_vocab["num_mech_items"]),
        "num_mech_tokens": int(item_mech_vocab["num_tokens"]),
    }

    init_ckpt: Mapping[str, Any] | None = None
    init_checkpoint = getattr(args, "init_checkpoint", None)
    if init_checkpoint:
        try:
            loaded = torch.load(init_checkpoint, map_location="cpu", weights_only=False)
            if isinstance(loaded, Mapping):
                init_ckpt = loaded
        except Exception as exc:
            print(f"[train_rl] failed to open init_checkpoint ({exc}); training fresh", flush=True)

    best_path = out_dir / "rl_agent_best.pt"
    latest_path = out_dir / "rl_agent_latest.pt"

    # Compute deterministic run-level fold IDs once (-1 = Dyna sim, strictly train-only!).
    real_run_ids: list[str] = []
    seen_rids: set[str] = set()
    for rid in sample_rids:
        if rid not in seen_rids:
            seen_rids.add(rid)
            real_run_ids.append(rid)

    fold_ids = np.full((n_real + num_sim_samples,), -1, dtype=np.int32)
    if ensemble_size > 1:
        sorted_rids = sorted(real_run_ids)
        rid_to_fold = {
            rid: (zlib.crc32(rid.encode("utf-8")) & 0xFFFFFFFF) % ensemble_size
            for rid in real_run_ids
        }
        unique_folds = set(rid_to_fold.values())
        for i, rid in enumerate(sample_rids):
            fold_ids[i] = rid_to_fold[rid]
        fold_fallback_map = {
            f: sorted_rids[f % max(1, len(sorted_rids))] for f in range(ensemble_size)
        } if len(real_run_ids) > 1 and len(unique_folds) < ensemble_size else {}
    else:
        fold_fallback_map = {}
        if len(real_run_ids) <= 1:
            fold_ids[:n_real] = 0
        else:
            shuffled = list(real_run_ids)
            random.Random(seed).shuffle(shuffled)
            n_val = max(1, min(len(real_run_ids) - 1, int(round(len(real_run_ids) * 0.15))))
            val_set = set(shuffled[:n_val])
            for i, rid in enumerate(sample_rids):
                fold_ids[i] = 0 if rid in val_set else 1

    del sample_rids
    gc.collect()
    fold_t = torch.from_numpy(fold_ids).to(device=store_device, dtype=torch.int32)

    members: list[dict[str, Any]] = []
    try:
        for m_idx in range(ensemble_size):
            member_seed = seed + 1009 * m_idx
            if ensemble_size > 1:
                if len(real_run_ids) <= 1:
                    val_idx = torch.arange(n_real, device=store_device, dtype=torch.long)
                    train_idx = torch.arange(shared_store.num_samples, device=store_device, dtype=torch.long)
                else:
                    val_mask = fold_t == m_idx
                    if int(val_mask.sum().item()) == 0 or int(val_mask.sum().item()) >= n_real:
                        val_mask = torch.zeros_like(fold_t, dtype=torch.bool)
                        step = max(1, n_real // max(1, ensemble_size))
                        s_i = (m_idx * step) % max(1, n_real)
                        val_mask[s_i : min(n_real, s_i + max(1, n_real // max(2, ensemble_size)))] = True
                    train_mask = ~val_mask
                    val_idx = torch.nonzero(val_mask, as_tuple=False).squeeze(1)
                    train_idx = torch.nonzero(train_mask, as_tuple=False).squeeze(1)
            else:
                if len(real_run_ids) <= 1:
                    val_idx = torch.arange(n_real, device=store_device, dtype=torch.long)
                    train_idx = torch.arange(shared_store.num_samples, device=store_device, dtype=torch.long)
                else:
                    val_mask = fold_t == 0
                    train_mask = ~val_mask
                    val_idx = torch.nonzero(val_mask, as_tuple=False).squeeze(1)
                    train_idx = torch.nonzero(train_mask, as_tuple=False).squeeze(1)
            res = _train_single_member(
                member_idx=m_idx,
                ensemble_size=ensemble_size,
                member_seed=member_seed,
                train_view=IndexedBatchView(shared_store, train_idx),
                val_view=IndexedBatchView(shared_store, val_idx),
                model_kwargs=model_kwargs,
                device=device,
                use_gpu_resident=use_gpu_resident,
                args=args,
                init_ckpt=init_ckpt,
                dataset_stats=dataset_stats,
                best_path=best_path,
                latest_path=latest_path,
                item_mech_table=item_mech_table_t,
            )
            members.append(res)
    finally:
        del shared_store, fold_t
        gc.collect()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    if ensemble_size > 1:
        member_val_losses = [m["best_val_loss"] for m in members]
        member_best_epochs = [m["best_epoch"] for m in members]
        best_member_idx = min(range(ensemble_size), key=lambda i: member_val_losses[i])
        mean_val_loss = sum(member_val_losses) / ensemble_size
        avg_metrics: dict[str, float] = {}
        metric_keys = list(members[0]["best_metrics"].keys())
        for key in metric_keys:
            avg_metrics[key] = _safe_float(
                sum(float(m["best_metrics"].get(key, 0.0)) for m in members) / ensemble_size
            )
        best_payload = {
            "checkpoint_version": 2,
            "upgrade_reroll_mode": "adv_paid",
            "ensemble_size": int(ensemble_size),
            "model_state_dict": members[best_member_idx]["best_sd"],
            "ensemble_state_dicts": [m["best_sd"] for m in members],
            "member_val_losses": member_val_losses,
            "member_best_epochs": member_best_epochs,
            "model_kwargs": dict(model_kwargs),
            "epoch": int(member_best_epochs[best_member_idx]),
            "val_loss": _safe_float(mean_val_loss),
            "val_v_loss": _safe_float(avg_metrics.get("v_loss", 0.0)),
            "val_q_loss": _safe_float(avg_metrics.get("q_loss", 0.0)),
            "val_metrics": dict(avg_metrics),
            "dataset_stats": dataset_stats,
            "reward_gamma": float(args.gamma),
            "return_scale": RETURN_SCALE,
        }
        latest_payload = dict(best_payload)
        latest_payload["model_state_dict"] = members[best_member_idx]["latest_sd"]
        latest_payload["ensemble_state_dicts"] = [m["latest_sd"] for m in members]
        for mi, m in enumerate(members):
            ok_sd, sd_reason = _state_dict_is_healthy(m["best_sd"])
            ok_m, m_reason = _metrics_are_healthy(m["best_metrics"])
            if not ok_sd or not ok_m:
                raise RuntimeError(
                    f"[train_rl] ABORT ensemble save: member {mi + 1} unhealthy "
                    f"(sd={sd_reason}, metrics={m_reason}); refusing to overwrite {best_path}"
                )
        _atomic_torch_save(latest_payload, latest_path)
        _atomic_torch_save(best_payload, best_path)

        rep_member = members[best_member_idx]
        best_epoch = int(member_best_epochs[best_member_idx])
        best_val_loss = _safe_float(mean_val_loss)
        best_metrics = avg_metrics
        history = rep_member["history"]
        num_train = rep_member["num_train_samples"]
        num_val = rep_member["num_val_samples"]
    else:
        rep_member = members[0]
        member_val_losses = [rep_member["best_val_loss"]]
        member_best_epochs = [int(rep_member["best_epoch"])]
        best_epoch = int(rep_member["best_epoch"])
        best_val_loss = _safe_float(rep_member["best_val_loss"])
        best_metrics = dict(rep_member["best_metrics"])
        history = rep_member["history"]
        num_train = rep_member["num_train_samples"]
        num_val = rep_member["num_val_samples"]

    best_ep0_count = sum(1 for ep in member_best_epochs if int(ep) == 0)
    # Low-write global historical best snapshot (writes only on strict val_loss improvement).
    global_best_meta_path = out_dir / "rl_global_best.json"
    global_best_ckpt_path = out_dir / "rl_agent_global_best.pt"
    prev_global_val = float("inf")
    if global_best_meta_path.exists():
        try:
            gm = json.loads(global_best_meta_path.read_text(encoding="utf-8"))
            if isinstance(gm, Mapping) and gm.get("val_loss") is not None:
                prev_global_val = float(gm["val_loss"])
        except Exception:
            prev_global_val = float("inf")
    if best_path.exists() and float(best_val_loss) < prev_global_val - 1e-6:
        try:
            import shutil

            tmp_gb = out_dir / "rl_agent_global_best.pt.tmp"
            shutil.copy2(best_path, tmp_gb)
            os.replace(tmp_gb, global_best_ckpt_path)
            _atomic_write_text(
                json.dumps(
                    {
                        "val_loss": _safe_float(best_val_loss),
                        "runs": int(dataset_stats.get("runs", 0)),
                        "avg_wave": _safe_float(dataset_stats.get("avg_wave", 0.0)),
                        "member_best_epochs": [int(e) for e in member_best_epochs],
                        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    },
                    indent=2,
                )
                + "\n",
                global_best_meta_path,
            )
        except Exception:
            pass

    # Lightweight read-only physical sanity probe on the final ensemble checkpoint.
    sanity_probe_report: dict[str, Any] = {}
    try:
        probe_models: list[BuildRLNet] = []
        sds_for_probe = (
            [m["best_sd"] for m in members]
            if ensemble_size > 1
            else [rep_member["best_sd"]]
        )
        for sd_p in sds_for_probe:
            pm = BuildRLNet(**model_kwargs, item_mech_table=item_mech_table_t).to(device)
            pm.load_state_dict(sd_p)
            pm.eval()
            probe_models.append(pm)
        sanity_probe_report = run_physical_sanity_probe(probe_models, catalog, device)
        print(format_sanity_probe_summary(sanity_probe_report), flush=True)
        del probe_models
    except Exception as exc:
        print(f"[sanity_probe] skipped ({exc})", flush=True)

    train_wall_sec = time.perf_counter() - t_start
    del init_ckpt, members
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    summary = {
        "episodes_dirs": [str(d) for d in episodes_dirs],
        "out_dir": str(out_dir),
        "checkpoint_path": str(best_path),
        "latest_checkpoint_path": str(latest_path),
        "device": str(device),
        "gpu_resident": bool(use_gpu_resident),
        "ensemble_size": int(ensemble_size),
        "n_layers": int(n_layers),
        "n_heads": int(n_heads),
        "member_val_losses": member_val_losses,
        "member_best_epochs": [int(e) for e in member_best_epochs],
        "best_ep0_count": int(best_ep0_count),
        "train_wall_sec": _safe_float(train_wall_sec),
        "epochs": len(history),
        "batch_size": batch_size,
        "lr": float(args.lr),
        "effective_lr": _safe_float(rep_member.get("effective_lr", float(args.lr))),
        "warmstart_lr_scale": float(getattr(args, "warmstart_lr_scale", 0.35)),
        "weight_decay": float(args.weight_decay),
        "tau": float(args.tau),
        "gamma": float(args.gamma),
        "dropout": float(args.dropout),
        "d_model": int(model_kwargs["d_model"]),
        "meta_feat_dim": int(META_FEAT_DIM),
        "mono_weight": float(getattr(args, "mono_weight", 0.0)),
        "upgrade_reroll_mode": "adv_paid",
        "sanity_probe": sanity_probe_report,
        "seed": seed,
        "num_train_samples": num_train,
        "num_val_samples": num_val,
        "num_sim_samples": num_sim_samples,
        "sim_weight": float(sim_weight) if num_sim_samples > 0 else 0.0,
        "best_epoch": int(best_epoch),
        "best_val_loss": _safe_float(best_val_loss),
        "best_val_v_loss": _safe_float(best_metrics.get("v_loss", 0.0)),
        "best_val_q_loss": _safe_float(best_metrics.get("q_loss", 0.0)),
        "best_val_metrics": {
            key: _safe_float(val) for key, val in best_metrics.items()
        },
        "history": history,
        "dataset_stats": dataset_stats,
    }
    summary_path = out_dir / "rl_train_summary.json"
    _atomic_write_text(json.dumps(summary, indent=2) + "\n", summary_path)
    print(
        f"[train_rl] saved best checkpoint to {best_path} "
        f"(ensemble={ensemble_size}, d_model={d_model}, n_layers={n_layers}, "
        f"val_loss={best_val_loss:.4f}, wall={train_wall_sec:.1f}s)",
        flush=True,
    )
    print(f"[train_rl] wrote summary to {summary_path}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    run_training(args)


if __name__ == "__main__":
    main()
