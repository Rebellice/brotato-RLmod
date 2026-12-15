"""Train the reward-driven offline-to-online RL agent (BuildRLNet, IQL + AWAC).

Usage::

    python scripts/train_rl.py --episodes-dirs data_rl/replay --out-dir checkpoints_rl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brotato_ml.catalog import HextechCatalog, load_catalog
from brotato_ml.models.rl_agent_net import BuildRLNet, compute_iql_loss
from brotato_ml.rewards import RETURN_SCALE, WAVE_REWARD_GAMMA
from brotato_ml.rl_dataset import (
    RLTransitionDataset,
    collate_rl_batch,
    load_rl_transitions,
    split_rl_transitions_by_run,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Hakimi-ML reward-driven RL agent")
    parser.add_argument(
        "--episodes-dirs",
        dest="episodes_dirs",
        nargs="+",
        default=["data_rl/replay"],
    )
    parser.add_argument("--out-dir", dest="out_dir", default="checkpoints_rl")
    parser.add_argument("--init-checkpoint", dest="init_checkpoint", default=None)
    parser.add_argument("--target-danger", dest="target_danger", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", dest="weight_decay", type=float, default=1e-2)
    parser.add_argument("--tau", type=float, default=0.70)
    parser.add_argument("--gamma", type=float, default=WAVE_REWARD_GAMMA)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--d-model", dest="d_model", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=8)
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


def _evaluate(
    model: BuildRLNet,
    target_model: BuildRLNet,
    loader: DataLoader,
    device: torch.device,
    *,
    tau: float,
    gamma: float,
    return_scale: float,
) -> dict[str, float]:
    model.eval()
    target_model.eval()
    totals = {
        "loss": 0.0,
        "v_loss": 0.0,
        "q_loss": 0.0,
        "meta_loss": 0.0,
        "rank_loss": 0.0,
        "aux_loss": 0.0,
    }
    seen = 0
    with torch.no_grad():
        for raw_batch in loader:
            batch = _move_batch(raw_batch, device)
            _, metrics = compute_iql_loss(
                model,
                target_model,
                batch,
                tau=tau,
                gamma=gamma,
                return_scale=return_scale,
            )
            bsz = int(batch["wave_reward"].shape[0])
            for key in totals:
                totals[key] += float(metrics.get(key, 0.0)) * bsz
            seen += bsz
    denom = max(1, seen)
    return {key: _safe_float(value / denom) for key, value in totals.items()}


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = _resolve_device(getattr(args, "device", "auto"))
    catalog: HextechCatalog = load_catalog()
    episodes_dirs = args.episodes_dirs
    if isinstance(episodes_dirs, (str, Path)):
        episodes_dirs = [episodes_dirs]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples, dataset_stats = load_rl_transitions(
        list(episodes_dirs),
        catalog,
        target_danger=int(args.target_danger),
        gamma=float(args.gamma),
    )
    if not samples:
        raise ValueError(f"No RL transitions found in {episodes_dirs}")

    train_samples, val_samples = split_rl_transitions_by_run(
        samples, val_frac=0.15, seed=seed
    )
    if not train_samples:
        train_samples = samples
    if not val_samples:
        val_samples = train_samples

    batch_size = max(1, int(args.batch_size))
    train_loader = DataLoader(
        RLTransitionDataset(train_samples),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_rl_batch,
        num_workers=0,
    )
    val_loader = DataLoader(
        RLTransitionDataset(val_samples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_rl_batch,
        num_workers=0,
    )

    n_heads = 4
    d_model = int(args.d_model)
    if d_model % n_heads != 0:
        d_model = max(n_heads, (d_model // n_heads) * n_heads)
    model_kwargs: dict[str, Any] = {
        "num_augments": int(catalog.num_augments),
        "feat_dim": int(catalog.feat_dim),
        "d_model": int(d_model),
        "char_emb_dim": 16,
        "n_heads": n_heads,
        "n_layers": 1,
        "dropout": float(args.dropout),
    }
    model = BuildRLNet(**model_kwargs).to(device)

    init_checkpoint = getattr(args, "init_checkpoint", None)
    if init_checkpoint:
        try:
            ckpt = torch.load(init_checkpoint, map_location="cpu", weights_only=False)
            state_dict = (
                ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, Mapping) else ckpt
            )
            model.load_state_dict(state_dict, strict=False)
            print(f"[train_rl] warm-started from {init_checkpoint}", flush=True)
        except Exception as exc:
            print(f"[train_rl] failed to warm-start ({exc}); training fresh", flush=True)

    target_model = BuildRLNet(**model_kwargs).to(device)
    target_model.load_state_dict(model.state_dict())
    target_model.eval()
    for param in target_model.parameters():
        param.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    epochs = max(1, int(args.epochs))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=float(args.lr) * 0.05
    )

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    best_path = out_dir / "rl_agent_best.pt"
    latest_path = out_dir / "rl_agent_latest.pt"
    ema = 0.995
    patience = max(0, int(getattr(args, "patience", 8)))
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running = {
            "loss": 0.0,
            "v_loss": 0.0,
            "q_loss": 0.0,
            "meta_loss": 0.0,
            "rank_loss": 0.0,
            "aux_loss": 0.0,
        }
        seen = 0
        for raw_batch in train_loader:
            batch = _move_batch(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = compute_iql_loss(
                model,
                target_model,
                batch,
                tau=float(args.tau),
                gamma=float(args.gamma),
                return_scale=RETURN_SCALE,
            )
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            loss.backward()
            bad_grad = False
            for param in model.parameters():
                if param.grad is not None:
                    if not torch.all(torch.isfinite(param.grad)):
                        bad_grad = True
                        break
            if bad_grad:
                optimizer.zero_grad(set_to_none=True)
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            with torch.no_grad():
                for t_param, m_param in zip(
                    target_model.parameters(), model.parameters()
                ):
                    t_param.data.mul_(ema).add_(m_param.data, alpha=1.0 - ema)

            bsz = int(batch["wave_reward"].shape[0])
            for key in running:
                running[key] += float(metrics.get(key, 0.0)) * bsz
            seen += bsz

        scheduler.step()
        denom = max(1, seen)
        train_metrics = {key: _safe_float(val / denom) for key, val in running.items()}
        val_metrics = _evaluate(
            model,
            target_model,
            val_loader,
            device,
            tau=float(args.tau),
            gamma=float(args.gamma),
            return_scale=RETURN_SCALE,
        )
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
        print(
            f"[rl epoch {epoch}/{epochs}] train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_loss:.4f} val_v={val_metrics['v_loss']:.4f} "
            f"val_q={val_metrics['q_loss']:.4f} val_meta={val_metrics['meta_loss']:.4f} "
            f"val_rank={val_metrics['rank_loss']:.4f}",
            flush=True,
        )

        checkpoint_payload = {
            "model_state_dict": {
                k: v.detach().cpu() for k, v in model.state_dict().items()
            },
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
        torch.save(checkpoint_payload, latest_path)
        if val_loss < best_val_loss or best_epoch == 0:
            best_val_loss = val_loss
            best_epoch = epoch
            best_metrics = dict(val_metrics)
            torch.save(checkpoint_payload, best_path)
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                print(
                    f"[train_rl] early stopping at epoch {epoch} "
                    f"(best_epoch={best_epoch}, best_val_loss={best_val_loss:.4f})",
                    flush=True,
                )
                break

    summary = {
        "episodes_dirs": [str(d) for d in episodes_dirs],
        "out_dir": str(out_dir),
        "checkpoint_path": str(best_path),
        "latest_checkpoint_path": str(latest_path),
        "device": str(device),
        "epochs": len(history),
        "batch_size": batch_size,
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "tau": float(args.tau),
        "gamma": float(args.gamma),
        "dropout": float(args.dropout),
        "d_model": int(model_kwargs["d_model"]),
        "seed": seed,
        "num_train_samples": len(train_samples),
        "num_val_samples": len(val_samples),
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
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[train_rl] saved best checkpoint to {best_path} (epoch {best_epoch})",
        flush=True,
    )
    print(f"[train_rl] wrote summary to {summary_path}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    run_training(args)


if __name__ == "__main__":
    main()
