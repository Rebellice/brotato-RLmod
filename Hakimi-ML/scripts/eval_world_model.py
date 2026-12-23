"""Ablation benchmark: Black-Box vs Physics-Informed CombatWorldModel (D6).

Splits real ``data_rl/replay`` Danger 6 episodes strictly by CRC32(run_id) into
train (70%) / val (15%) / untouched held-out test (15%). Trains on RX 9070 XT
with GPU-resident batching and compares:
  A. blackbox            (BuildState + 10D context only)
  B. physics_hybrid_1x   (+ 24D exact wave threat & matchup ratios + gold ceiling)
  C. physics_hybrid_5ens (5-member deterministic CRC32 K-fold ensemble on train+val)
Also benchmarks RX 9070 XT batch-4096 simulated combat throughput.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brotato_ml.catalog import load_catalog
from brotato_ml.models.world_model import (
    CombatWorldModel,
    compute_world_model_loss,
    ece_score,
    load_combat_wave_samples,
    regression_r2,
    roc_auc_score,
    spearman_corr,
    split_wave_samples_kfold,
    split_wave_samples_train_val_test,
    stack_wave_samples_to_device,
)
from brotato_ml.wave_data import load_wave_profiles


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _slice_gpu_batch(store: dict[str, Any], idx: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in store.items():
        if isinstance(v, dict):
            out[k] = {sk: sv[idx] for sk, sv in v.items()}
        else:
            out[k] = v[idx]
    return out


def _eval_preds_metrics(
    y_surv: np.ndarray,
    p_surv: np.ndarray,
    y_gold: np.ndarray,
    pred_gold: np.ndarray,
    y_dmg: np.ndarray,
    pred_dmg: np.ndarray,
    waves: np.ndarray,
) -> dict[str, Any]:
    eps = 1e-6
    p_clip = np.clip(p_surv, eps, 1.0 - eps)
    bce = float(-np.mean(y_surv * np.log(p_clip) + (1.0 - y_surv) * np.log(1.0 - p_clip)))
    brier = float(np.mean((p_surv - y_surv) ** 2))
    acc = float(np.mean((p_surv >= 0.5) == (y_surv >= 0.5)))
    auc = roc_auc_score(y_surv.tolist(), p_surv.tolist())
    ece = ece_score(y_surv, p_surv, bins=10)

    gold_mae = float(np.mean(np.abs(pred_gold - y_gold)))
    gold_r2 = regression_r2(y_gold, pred_gold)
    gold_log_mae = float(np.mean(np.abs(np.log1p(np.maximum(0.0, pred_gold)) - np.log1p(np.maximum(0.0, y_gold)))))
    dmg_mae = float(np.mean(np.abs(pred_dmg - y_dmg)))
    dmg_r2 = regression_r2(y_dmg, pred_dmg)

    buckets: dict[str, Any] = {}
    for name, lo, hi in [("W1-5", 1, 5), ("W6-10", 6, 10), ("W11-20", 11, 20)]:
        m = (waves >= lo) & (waves <= hi)
        if not np.any(m):
            continue
        sub_y = y_surv[m]
        sub_p = p_surv[m]
        buckets[name] = {
            "n": int(np.sum(m)),
            "surv_rate": round(float(np.mean(sub_y)), 4),
            "auc": round(roc_auc_score(sub_y.tolist(), sub_p.tolist()), 4),
            "brier": round(float(np.mean((sub_p - sub_y) ** 2)), 4),
            "gold_mae": round(float(np.mean(np.abs(pred_gold[m] - y_gold[m]))), 2),
            "dmg_mae": round(float(np.mean(np.abs(pred_dmg[m] - y_dmg[m]))), 2),
        }

    return {
        "n": int(len(y_surv)),
        "roc_auc": round(auc, 4),
        "bce": round(bce, 4),
        "brier": round(brier, 4),
        "ece": round(ece, 4),
        "acc": round(acc, 4),
        "gold_mae": round(gold_mae, 2),
        "gold_log_mae": round(gold_log_mae, 4),
        "gold_r2": round(gold_r2, 4),
        "dmg_mae": round(dmg_mae, 2),
        "dmg_r2": round(dmg_r2, 4),
        "buckets": buckets,
    }


def _train_one(
    train_store: dict[str, Any],
    val_store: dict[str, Any],
    n_train: int,
    n_val: int,
    *,
    num_augments: int,
    feat_dim: int,
    use_wave_physics: bool,
    device: torch.device,
    seed: int,
    epochs: int = 40,
    patience: int = 8,
    batch_size: int = 256,
    lr: float = 3e-4,
    weight_decay: float = 0.02,
    dropout: float = 0.25,
    d_model: int = 128,
    n_layers: int = 2,
) -> tuple[CombatWorldModel, dict[str, Any]]:
    _seed_all(seed)
    model = CombatWorldModel(
        num_augments=num_augments,
        feat_dim=feat_dim,
        d_model=d_model,
        n_layers=n_layers,
        dropout=dropout,
        use_wave_physics=use_wave_physics,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    best_val = float("inf")
    best_ep = 0
    best_sd: dict[str, torch.Tensor] | None = None
    no_imp = 0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device, generator=gen)
        for st in range(0, n_train, batch_size):
            batch = _slice_gpu_batch(train_store, perm[st : st + batch_size])
            opt.zero_grad(set_to_none=True)
            loss, _ = compute_world_model_loss(model, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        val_sum = torch.zeros((), dtype=torch.float32, device=device)
        seen = 0
        with torch.no_grad():
            for st in range(0, n_val, batch_size):
                ed = min(n_val, st + batch_size)
                batch = _slice_gpu_batch(val_store, slice(st, ed))
                vl, _ = compute_world_model_loss(model, batch)
                val_sum = val_sum + vl.detach() * float(ed - st)
                seen += ed - st
        val_loss = float(val_sum.item()) / max(1, seen)
        if val_loss < best_val:
            best_val = val_loss
            best_ep = ep
            best_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_sd is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.eval()
    return model, {
        "best_epoch": best_ep,
        "best_val_loss": round(best_val, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _predict_models(
    models: Sequence[CombatWorldModel],
    store: dict[str, Any],
    n_samples: int,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    all_p = []
    all_g = []
    all_d = []
    for m in models:
        m.eval()
        ps, gs, ds = [], [], []
        with torch.no_grad():
            for st in range(0, n_samples, batch_size):
                ed = min(n_samples, st + batch_size)
                batch = _slice_gpu_batch(store, slice(st, ed))
                out = m(batch)
                ps.append(out["survive_prob"].detach().cpu().numpy())
                gs.append(out["gold_pred"].detach().cpu().numpy())
                ds.append(out["dmg_pred"].detach().cpu().numpy())
        all_p.append(np.concatenate(ps, axis=0))
        all_g.append(np.concatenate(gs, axis=0))
        all_d.append(np.concatenate(ds, axis=0))
    p_stack = np.stack(all_p, axis=0)
    g_stack = np.stack(all_g, axis=0)
    d_stack = np.stack(all_d, axis=0)
    return (
        p_stack.mean(axis=0),
        p_stack.std(axis=0),
        g_stack.mean(axis=0),
        d_stack.mean(axis=0),
    )


def _benchmark_throughput(
    models: Sequence[CombatWorldModel],
    sample_store: dict[str, Any],
    n_avail: int,
    device: torch.device,
    batch_size: int = 4096,
) -> dict[str, float]:
    reps = math.ceil(batch_size / max(1, n_avail))
    idx = (torch.arange(batch_size, device=device) % n_avail)
    big_batch = _slice_gpu_batch(sample_store, idx)
    with torch.no_grad():
        for _ in range(3):
            for m in models:
                _ = m(big_batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        iters = 20
        t0 = time.perf_counter()
        for _ in range(iters):
            for m in models:
                _ = m(big_batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    waves_per_sec = (iters * batch_size) / max(dt, 1e-6)
    return {
        "batch_size": batch_size,
        "ensemble_size": len(models),
        "waves_per_sec": round(waves_per_sec, 1),
        "equiv_20wave_runs_per_min": round(waves_per_sec * 60.0 / 20.0, 1),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[world_model_eval] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    catalog = load_catalog()
    profiles = load_wave_profiles()
    replay_dir = ROOT / "data_rl" / "replay"

    t_load = time.perf_counter()
    samples, dstats = load_combat_wave_samples([replay_dir], catalog, profiles, target_danger=6)
    print(
        f"[world_model_eval] loaded {dstats['total_waves']} real combat waves from "
        f"{dstats['runs_used']} Danger 6 runs in {time.perf_counter() - t_load:.2f}s "
        f"(survive_rate={dstats['survive_rate']:.4f})",
        flush=True,
    )

    train_s, val_s, test_s = split_wave_samples_train_val_test(samples, val_frac=0.15, test_frac=0.15)
    trainval_s = train_s + val_s
    print(
        f"[world_model_eval] strict run-level split: "
        f"train={len(train_s)} val={len(val_s)} test={len(test_s)}",
        flush=True,
    )

    train_store = stack_wave_samples_to_device(train_s, device)
    val_store = stack_wave_samples_to_device(val_s, device)
    test_store = stack_wave_samples_to_device(test_s, device)

    y_surv = np.asarray([s["survived"] for s in test_s], dtype=np.float64)
    y_gold = np.asarray([s["gold_earned"] for s in test_s], dtype=np.float64)
    y_dmg = np.asarray([s["damage_taken"] for s in test_s], dtype=np.float64)
    waves = np.asarray([s["wave"] for s in test_s], dtype=np.int32)

    # A. Black-Box Baseline
    print("\n--- Training A: Black-Box World Model (no wave physics) ---", flush=True)
    m_bb, info_bb = _train_one(
        train_store, val_store, len(train_s), len(val_s),
        num_augments=catalog.num_augments, feat_dim=catalog.feat_dim,
        use_wave_physics=False, device=device, seed=42,
    )
    p_bb, _, g_bb, d_bb = _predict_models([m_bb], test_store, len(test_s))
    res_bb = {"train": info_bb, "test": _eval_preds_metrics(y_surv, p_bb, y_gold, g_bb, y_dmg, d_bb, waves)}

    # B. Physics-Informed Hybrid (1x)
    print("--- Training B: Physics-Informed Hybrid World Model (1x) ---", flush=True)
    m_ph, info_ph = _train_one(
        train_store, val_store, len(train_s), len(val_s),
        num_augments=catalog.num_augments, feat_dim=catalog.feat_dim,
        use_wave_physics=True, device=device, seed=42,
    )
    p_ph, _, g_ph, d_ph = _predict_models([m_ph], test_store, len(test_s))
    res_ph = {"train": info_ph, "test": _eval_preds_metrics(y_surv, p_ph, y_gold, g_ph, y_dmg, d_ph, waves)}

    # C. Physics-Informed Hybrid 5-Member Ensemble (CRC32 5-fold on train+val, same untouched test!)
    print("--- Training C: Physics-Informed Hybrid 5-Member Ensemble ---", flush=True)
    ens_models: list[CombatWorldModel] = []
    ens_infos: list[dict[str, Any]] = []
    for k in range(5):
        ftr, fva = split_wave_samples_kfold(trainval_s, fold_idx=k, num_folds=5)
        ftr_store = stack_wave_samples_to_device(ftr, device)
        fva_store = stack_wave_samples_to_device(fva, device)
        mk, infok = _train_one(
            ftr_store, fva_store, len(ftr), len(fva),
            num_augments=catalog.num_augments, feat_dim=catalog.feat_dim,
            use_wave_physics=True, device=device, seed=100 + k * 1009,
        )
        ens_models.append(mk)
        ens_infos.append(infok)
        print(f"  member {k+1}/5 done in {infok['elapsed_sec']:.1f}s (best_ep={infok['best_epoch']}, val={infok['best_val_loss']:.4f})", flush=True)

    p_en, p_std, g_en, d_en = _predict_models(ens_models, test_store, len(test_s))
    res_en_test = _eval_preds_metrics(y_surv, p_en, y_gold, g_en, y_dmg, d_en, waves)
    abs_err = np.abs(p_en - y_surv)
    unc_corr = spearman_corr(p_std, abs_err)
    res_en = {
        "members": ens_infos,
        "test": res_en_test,
        "epistemic_uncertainty_spearman_vs_error": round(unc_corr, 4),
        "mean_epistemic_std": round(float(np.mean(p_std)), 4),
    }

    throughput = _benchmark_throughput(ens_models, test_store, len(test_s), device, batch_size=4096)

    report = {
        "dataset_stats": dstats,
        "split": {"train": len(train_s), "val": len(val_s), "test": len(test_s)},
        "blackbox": res_bb,
        "physics_hybrid_1x": res_ph,
        "physics_hybrid_5ens": res_en,
        "rx9070xt_throughput": throughput,
    }
    out_path = ROOT / "reports" / "world_model_ablation_d6.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== HELD-OUT TEST SET COMPARISON (untouched 15% runs) ===")
    print(f"{'Model':22s} | {'AUC':6s} | {'BCE':6s} | {'Brier':6s} | {'ECE':6s} | {'GoldMAE':7s} | {'GoldR2':6s} | {'DmgMAE':6s} | {'DmgR2':6s}")
    for label, entry in [
        ("A. Black-Box (1x)", res_bb["test"]),
        ("B. Physics Hybrid (1x)", res_ph["test"]),
        ("C. Physics Ensemble 5x", res_en["test"]),
    ]:
        print(
            f"{label:22s} | {entry['roc_auc']:6.4f} | {entry['bce']:6.4f} | {entry['brier']:6.4f} | {entry['ece']:6.4f} | "
            f"{entry['gold_mae']:7.2f} | {entry['gold_r2']:6.4f} | {entry['dmg_mae']:6.2f} | {entry['dmg_r2']:6.4f}"
        )

    print("\n=== WAVE BUCKET BREAKDOWN (AUC / GoldMAE / DmgMAE) ===")
    for bname in ("W1-5", "W6-10", "W11-20"):
        parts = []
        for tag, entry in [("BB", res_bb["test"]), ("PH1", res_ph["test"]), ("PH5", res_en["test"])]:
            bk = entry["buckets"].get(bname)
            if bk:
                parts.append(f"{tag}[AUC={bk['auc']:.3f}, G={bk['gold_mae']:.1f}, D={bk['dmg_mae']:.1f}]")
        n_b = res_en["test"]["buckets"].get(bname, {}).get("n", 0)
        print(f"  {bname:6s} (n={n_b:4d}): " + "  ".join(parts))

    print(f"\nEnsemble epistemic std vs |error| Spearman corr: {res_en['epistemic_uncertainty_spearman_vs_error']:.4f} (mean std={res_en['mean_epistemic_std']:.4f})")
    print(f"RX 9070 XT 5-Ensemble throughput (bs=4096): {throughput['waves_per_sec']:.1f} waves/sec (~{throughput['equiv_20wave_runs_per_min']:.0f} full 20-wave runs/min)")
    print(f"Saved report to {out_path}")


if __name__ == "__main__":
    main()
