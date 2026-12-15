"""Train the joint multi-task build-value network on episode trajectories.

Usage::

    python scripts/train_joint_value.py --episodes-dir data/episodes --out-dir checkpoints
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brotato_ml.catalog import HextechCatalog, load_catalog
from brotato_ml.dataset import (
    EpisodeDataset,
    collate_episode_batch,
    load_episodes_by_run,
    split_runs,
    summarize_episodes,
)
from brotato_ml.models.joint_value_net import JointBuildValueNet

LOSS_WEIGHTS: dict[str, float] = {
    "win_logit": 1.0,
    "rem_waves": 1.5,
    "next_survive_logit": 2.0,
    "next_dmg": 0.5,
    "next_gold": 0.5,
}


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.to(dtype=values.dtype)
    total_mask = mask_f.sum()
    numerator = (values * mask_f).sum()
    if float(total_mask.detach().cpu().item()) <= 0.0:
        return values.sum() * 0.0
    return numerator / total_mask.clamp_min(1e-6)


def masked_multitask_loss(
    outputs: Mapping[str, torch.Tensor],
    targets: Mapping[str, torch.Tensor],
    masks: Mapping[str, torch.Tensor],
    weights: Mapping[str, float] | None = None,
) -> torch.Tensor:
    """Masked weighted multi-task loss matching JointBuildValueNet outputs.

    ``rem_waves`` is trained on the ``/20`` scale, while ``next_dmg`` and
    ``next_gold`` are trained in ``log1p`` space.  Zero masks contribute zero
    without producing NaNs.
    """
    w = dict(LOSS_WEIGHTS)
    if weights:
        w.update({str(k): float(v) for k, v in weights.items()})

    win_mask = masks["win"]
    rem_mask = masks["rem_waves"]
    survive_mask = masks["next_survive"]
    dmg_mask = masks["next_dmg"]
    gold_mask = masks["next_gold"]

    win_loss_raw = F.binary_cross_entropy_with_logits(
        outputs["win_logit"], targets["win"], reduction="none"
    )
    rem_loss_raw = F.smooth_l1_loss(
        outputs["rem_waves"] / 20.0, targets["rem_waves"] / 20.0, reduction="none"
    )
    survive_loss_raw = F.binary_cross_entropy_with_logits(
        outputs["next_survive_logit"], targets["next_survive"], reduction="none"
    )
    pred_dmg = torch.log1p(outputs["next_dmg"].clamp_min(0.0))
    target_dmg = torch.log1p(targets["next_dmg"].clamp_min(0.0))
    dmg_loss_raw = F.smooth_l1_loss(pred_dmg, target_dmg, reduction="none")
    pred_gold = torch.log1p(outputs["next_gold"].clamp_min(0.0))
    target_gold = torch.log1p(targets["next_gold"].clamp_min(0.0))
    gold_loss_raw = F.smooth_l1_loss(pred_gold, target_gold, reduction="none")

    total = (
        w["win_logit"] * _masked_mean(win_loss_raw, win_mask)
        + w["rem_waves"] * _masked_mean(rem_loss_raw, rem_mask)
        + w["next_survive_logit"] * _masked_mean(survive_loss_raw, survive_mask)
        + w["next_dmg"] * _masked_mean(dmg_loss_raw, dmg_mask)
        + w["next_gold"] * _masked_mean(gold_loss_raw, gold_mask)
    )
    return total


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Hakimi-ML joint build-value network")
    parser.add_argument("--episodes-dir", dest="episodes_dir", default="data/episodes")
    parser.add_argument("--out-dir", dest="out_dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", dest="weight_decay", type=float, default=1e-4)
    parser.add_argument("--d-model", dest="d_model", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    return parser


def _resolve_device(device_arg: str) -> torch.device:
    text = str(device_arg or "auto").strip().lower()
    if text == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if text.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(text)


def _move_batch(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    moved_features = {
        name: tensor.to(device=device)
        for name, tensor in batch["features"].items()
    }
    moved_targets = {
        name: tensor.to(device=device)
        for name, tensor in batch["targets"].items()
    }
    moved_masks = {
        name: tensor.to(device=device)
        for name, tensor in batch["masks"].items()
    }
    return {
        "features": moved_features,
        "targets": moved_targets,
        "masks": moved_masks,
        "ehp": batch["ehp"].to(device=device),
        "meta": batch.get("meta", []),
    }


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


@torch.no_grad()
def evaluate(
    model: JointBuildValueNet,
    loader: DataLoader,
    device: torch.device,
    weights: Mapping[str, float] | None = None,
) -> tuple[float, dict[str, float]]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    survive_correct = 0.0
    survive_count = 0.0
    dmg_abs = 0.0
    dmg_count = 0.0
    gold_abs = 0.0
    gold_count = 0.0
    rem_abs = 0.0
    rem_count = 0.0

    for raw_batch in loader:
        batch = _move_batch(raw_batch, device)
        features = batch["features"]
        targets = batch["targets"]
        masks = batch["masks"]
        outputs = model(features)
        loss = masked_multitask_loss(outputs, targets, masks, weights)
        batch_size = int(batch["ehp"].shape[0])
        total_loss += float(loss.detach().cpu().item()) * batch_size
        total_samples += batch_size

        survive_mask = masks["next_survive"] > 0.5
        if survive_mask.any():
            pred_survive = (outputs["next_survive_logit"] >= 0.0).to(dtype=torch.float32)
            correct = (pred_survive == targets["next_survive"]).to(dtype=torch.float32)
            survive_correct += float((correct * masks["next_survive"]).sum().cpu().item())
            survive_count += float(masks["next_survive"].sum().cpu().item())

        dmg_mask = masks["next_dmg"]
        if float(dmg_mask.sum().cpu().item()) > 0.0:
            diff = torch.abs(outputs["next_dmg"] - targets["next_dmg"])
            dmg_abs += float((diff * dmg_mask).sum().cpu().item())
            dmg_count += float(dmg_mask.sum().cpu().item())

        gold_mask = masks["next_gold"]
        if float(gold_mask.sum().cpu().item()) > 0.0:
            diff = torch.abs(outputs["next_gold"] - targets["next_gold"])
            gold_abs += float((diff * gold_mask).sum().cpu().item())
            gold_count += float(gold_mask.sum().cpu().item())

        rem_mask = masks["rem_waves"]
        if float(rem_mask.sum().cpu().item()) > 0.0:
            diff = torch.abs(outputs["rem_waves"] - targets["rem_waves"])
            rem_abs += float((diff * rem_mask).sum().cpu().item())
            rem_count += float(rem_mask.sum().cpu().item())

    val_loss = total_loss / total_samples if total_samples > 0 else float("inf")
    metrics = {
        "next_survive_acc": survive_correct / survive_count if survive_count > 0 else 0.0,
        "dmg_mae": dmg_abs / dmg_count if dmg_count > 0 else 0.0,
        "gold_mae": gold_abs / gold_count if gold_count > 0 else 0.0,
        "rem_waves_mae": rem_abs / rem_count if rem_count > 0 else 0.0,
    }
    return _safe_float(val_loss, 0.0), {key: _safe_float(val) for key, val in metrics.items()}


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = _resolve_device(args.device)
    catalog: HextechCatalog = load_catalog()
    episodes_dir = Path(args.episodes_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grouped = load_episodes_by_run(episodes_dir, catalog=catalog)
    if not grouped:
        raise ValueError(f"No usable episode samples found in {episodes_dir}")
    train_grouped, val_grouped = split_runs(grouped, val_ratio=0.15, seed=seed)
    train_samples = [sample for run_id in sorted(train_grouped.keys()) for sample in train_grouped[run_id]]
    val_samples = [sample for run_id in sorted(val_grouped.keys()) for sample in val_grouped[run_id]]
    if not val_samples:
        val_samples = train_samples
    if not train_samples:
        raise ValueError("Training split contains zero samples")

    train_dataset = EpisodeDataset(train_samples)
    val_dataset = EpisodeDataset(val_samples)
    batch_size = max(1, int(args.batch_size))
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_episode_batch,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_episode_batch,
        num_workers=0,
    )

    n_heads = 4
    d_model = int(args.d_model)
    if d_model % n_heads != 0:
        d_model = max(n_heads, (d_model // n_heads) * n_heads)
    model_kwargs = {
        "num_augments": int(catalog.num_augments),
        "feat_dim": int(catalog.feat_dim),
        "d_model": int(d_model),
        "n_heads": n_heads,
        "n_layers": 2,
        "dropout": 0.0,
        "w1": 1.0,
        "w2": 1.0,
        "w3": 1.0,
        "w4": 1.0,
        "w5": 0.25,
    }
    model = JointBuildValueNet(**model_kwargs).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
    )

    dataset_stats = summarize_episodes(episodes_dir)
    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    checkpoint_path = out_dir / "joint_value_best.pt"

    epochs = max(1, int(args.epochs))
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for raw_batch in train_loader:
            batch = _move_batch(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch["features"])
            loss = masked_multitask_loss(outputs, batch["targets"], batch["masks"])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            batch_size_now = int(batch["ehp"].shape[0])
            running_loss += float(loss.detach().cpu().item()) * batch_size_now
            seen += batch_size_now
        train_loss = running_loss / seen if seen > 0 else 0.0
        val_loss, val_metrics = evaluate(model, val_loader, device)
        if not math.isfinite(val_loss):
            val_loss = train_loss
        history.append(
            {
                "epoch": epoch,
                "train_loss": _safe_float(train_loss),
                "val_loss": _safe_float(val_loss),
                "val_metrics": val_metrics,
            }
        )
        print(
            f"[epoch {epoch}/{epochs}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"survive_acc={val_metrics['next_survive_acc']:.3f} "
            f"dmg_mae={val_metrics['dmg_mae']:.2f} gold_mae={val_metrics['gold_mae']:.2f} "
            f"rem_mae={val_metrics['rem_waves_mae']:.2f}",
            flush=True,
        )
        if val_loss < best_val_loss or best_epoch == 0:
            best_val_loss = val_loss
            best_epoch = epoch
            best_metrics = val_metrics
            checkpoint = {
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "model_kwargs": dict(model_kwargs),
                "epoch": int(epoch),
                "val_loss": float(val_loss),
                "val_metrics": dict(val_metrics),
                "dataset_stats": dataset_stats,
            }
            torch.save(checkpoint, checkpoint_path)

    summary = {
        "episodes_dir": str(episodes_dir),
        "out_dir": str(out_dir),
        "checkpoint_path": str(checkpoint_path),
        "device": str(device),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "d_model": int(model_kwargs["d_model"]),
        "seed": seed,
        "num_train_samples": len(train_samples),
        "num_val_samples": len(val_samples),
        "num_train_runs": int(len(train_grouped)),
        "num_val_runs": int(len(val_grouped)),
        "best_epoch": int(best_epoch),
        "best_val_loss": _safe_float(best_val_loss),
        "best_val_metrics": dict(best_metrics),
        "history": history,
        "dataset_stats": dataset_stats,
    }
    summary_path = out_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[train] saved best checkpoint to {checkpoint_path} (epoch {best_epoch})", flush=True)
    print(f"[train] wrote summary to {summary_path}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    run_training(args)


if __name__ == "__main__":
    main()
