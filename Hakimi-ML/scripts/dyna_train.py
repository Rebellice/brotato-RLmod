"""AlphaArk-style Dyna training round: WorldModel -> Sim Rollout -> Real+Sim IQL.

1. Trains (or reuses) a 5-member physics-informed ``CombatWorldModel`` ensemble
   strictly on REAL game episodes (saved atomically to ``world_model_best.pt``).
2. Rolls out ``--sim-runs`` 20-wave episodes through ``BrotatoSimEnv`` using the
   current policy + pessimistic WorldModel oracle (``p_mean - beta * p_std``) on
   RX 9070 XT, persisting them ONLY under ``--sim-dir`` (never ``data_rl/replay``).
3. Calls ``train_rl.main(...)`` with ``--episodes-dirs <real> --sim-dirs <sim>``
   and ``--sim-weight <w>``, where validation & early stopping remain 100% REAL.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brotato_ml.catalog import load_catalog
from brotato_ml.models.world_model import (
    CombatWorldModel,
    compute_max_reliable_wave,
    compute_statistical_reliable_wave,
    compute_world_model_loss,
    load_combat_wave_samples,
    split_wave_samples_kfold,
    stack_wave_samples_to_device,
)
from brotato_ml.policies.rl_policy import PureRLPolicy
from brotato_ml.sim import (
    WorldModelCombatOracle,
    load_economy_db,
    rollout_simulated_episodes,
)
from brotato_ml.wave_data import load_wave_profiles
from scripts import train_rl


def _atomic_torch_save(payload: Any, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    torch.save(payload, tmp)
    for _ in range(4):
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            time.sleep(0.05)
    os.replace(tmp, dst)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _slice_batch(store: dict[str, Any], idx: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in store.items():
        if isinstance(v, dict):
            out[k] = {sk: sv[idx] for sk, sv in v.items()}
        else:
            out[k] = v[idx]
    return out


def train_world_model_ensemble(
    *,
    episodes_dirs: list[str],
    out_path: Path,
    target_danger: int,
    device: torch.device,
    ensemble_size: int = 5,
    epochs: int = 35,
    patience: int = 7,
    batch_size: int = 256,
    lr: float = 3e-4,
    weight_decay: float = 0.02,
    dropout: float = 0.25,
    d_model: int = 128,
    n_layers: int = 2,
    seed: int = 100,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    catalog = load_catalog()
    profiles = load_wave_profiles()
    samples, dstats = load_combat_wave_samples(
        episodes_dirs, catalog, profiles, target_danger=target_danger
    )
    if not samples:
        raise ValueError(f"No real combat waves found in {episodes_dirs} for danger={target_danger}")

    model_kwargs = {
        "num_augments": int(catalog.num_augments),
        "feat_dim": int(catalog.feat_dim),
        "d_model": int(d_model),
        "n_layers": int(n_layers),
        "n_heads": 4,
        "dropout": float(dropout),
        "use_wave_physics": True,
        "use_wave_emb": True,
        "wave_emb_dim": 16,
        "use_hist": True,
    }
    wave_reg = 0.5

    k_ens = max(1, int(ensemble_size))
    sds: list[dict[str, torch.Tensor]] = []
    val_losses: list[float] = []
    best_epochs: list[int] = []
    oof_records: list[dict[str, Any]] = []

    for m_idx in range(k_ens):
        m_seed = int(seed) + m_idx * 1009
        _seed_all(m_seed)
        if k_ens > 1:
            tr_s, va_s = split_wave_samples_kfold(samples, fold_idx=m_idx, num_folds=k_ens)
        else:
            tr_s, va_s = split_wave_samples_kfold(samples, fold_idx=0, num_folds=5)
        tr_store = stack_wave_samples_to_device(tr_s, device)
        va_store = stack_wave_samples_to_device(va_s, device)
        n_tr, n_va = len(tr_s), len(va_s)

        model = CombatWorldModel(**model_kwargs).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
        gen = torch.Generator(device=device)
        gen.manual_seed(m_seed)

        best_val = float("inf")
        best_ep = 0
        best_sd: dict[str, torch.Tensor] | None = None
        no_imp = 0

        for ep in range(1, max(1, epochs) + 1):
            model.train()
            perm = torch.randperm(n_tr, device=device, generator=gen)
            for st in range(0, n_tr, batch_size):
                batch = _slice_batch(tr_store, perm[st : st + batch_size])
                opt.zero_grad(set_to_none=True)
                loss, _ = compute_world_model_loss(model, batch, wave_reg=wave_reg)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            val_sum = torch.zeros((), dtype=torch.float32, device=device)
            seen = 0
            with torch.no_grad():
                for st in range(0, n_va, batch_size):
                    ed = min(n_va, st + batch_size)
                    batch = _slice_batch(va_store, slice(st, ed))
                    vl, _ = compute_world_model_loss(model, batch)
                    val_sum = val_sum + vl.detach() * float(ed - st)
                    seen += ed - st
            val_loss = float(val_sum.item()) / max(1, seen)
            if val_loss < best_val:
                best_val = val_loss
                best_ep = ep
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if patience > 0 and no_imp >= patience:
                    break

        if best_sd is None:
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        # Collect leak-free out-of-fold survival predictions for statistical wave reliability (p < 0.05).
        model.load_state_dict(best_sd)
        model.eval()
        tr_wave_surv: dict[int, list[float]] = {}
        for _s in tr_s:
            tr_wave_surv.setdefault(int(_s["wave"]), []).append(float(_s["survived"]))
        w_base_p = {
            _w: (sum(_vs) + 1.0) / (len(_vs) + 2.0)
            for _w, _vs in tr_wave_surv.items()
        }
        with torch.no_grad():
            for st in range(0, n_va, batch_size):
                ed = min(n_va, st + batch_size)
                vb = _slice_batch(va_store, slice(st, ed))
                probs = torch.sigmoid(model(vb)["survive_logit"]).detach().cpu().numpy().reshape(-1)
                for _i in range(ed - st):
                    _rec = va_s[st + _i]
                    _w = int(_rec["wave"])
                    oof_records.append(
                        {
                            "wave": _w,
                            "survived": float(_rec["survived"]),
                            "p_wm": float(probs[_i]),
                            "p_base": float(w_base_p.get(_w, 0.5)),
                        }
                    )
        sds.append(best_sd)
        val_losses.append(round(best_val, 4))
        best_epochs.append(best_ep)
        print(
            f"[dyna_wm] member {m_idx + 1}/{k_ens} done (best_ep={best_ep}, val={best_val:.4f})",
            flush=True,
        )
        del tr_store, va_store, model, opt, sched, tr_s, va_s
        gc.collect()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    lock_file = out_path.parent / "reliable_waves.json"
    locked_waves: set[int] = set()
    if lock_file.exists():
        try:
            ldata = json.loads(lock_file.read_text(encoding="utf-8"))
            for _w in ldata.get("locked_waves", []):
                locked_waves.add(int(_w))
        except Exception:
            pass
    if out_path.exists():
        try:
            prev_ck = torch.load(out_path, map_location="cpu", weights_only=False)
            if isinstance(prev_ck, Mapping):
                for _w in prev_ck.get("locked_reliable_waves", []):
                    locked_waves.add(int(_w))
        except Exception:
            pass

    stat_cutoff, wave_rel_stats = compute_statistical_reliable_wave(
        oof_records, alpha=0.05, max_ci_hw=0.12, locked_waves=locked_waves
    )
    for _ws, _st in wave_rel_stats.items():
        if _st.get("reliable"):
            locked_waves.add(int(_ws))
    locked_sorted = sorted(locked_waves)
    # Persist monotonic lock list atomically so passed waves never regress.
    _lock_tmp = lock_file.with_name(f".{lock_file.name}.{os.getpid()}.tmp")
    _lock_tmp.write_text(
        json.dumps({"locked_waves": locked_sorted, "target_danger": int(target_danger)}, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(_lock_tmp, lock_file)

    max_rel_wave = int(stat_cutoff) if (oof_records or locked_sorted) else int(dstats.get("max_reliable_wave", 1))
    dstats["max_reliable_wave"] = max_rel_wave
    dstats["locked_reliable_waves"] = locked_sorted
    dstats["wave_reliability_stats"] = wave_rel_stats
    best_i = min(range(k_ens), key=lambda i: val_losses[i])
    new_mean_val = round(sum(val_losses) / k_ens, 4)

    # Regression guard: when architecture matches an existing checkpoint, never overwrite a better mean_val_loss.
    prev_best_val: float | None = None
    prev_same_arch = False
    if out_path.exists():
        try:
            prev_ck = torch.load(out_path, map_location="cpu", weights_only=False)
            if isinstance(prev_ck, Mapping) and prev_ck.get("model_kwargs") == model_kwargs:
                prev_same_arch = True
                prev_losses = prev_ck.get("member_val_losses")
                if isinstance(prev_losses, list) and prev_losses:
                    prev_best_val = float(sum(float(x) for x in prev_losses) / len(prev_losses))
            del prev_ck
        except Exception:
            prev_best_val = None
            prev_same_arch = False

    kept_previous = False
    if prev_same_arch and prev_best_val is not None and new_mean_val >= prev_best_val:
        kept_previous = True
        print(
            f"[dyna_wm] regression guard: keeping existing {out_path} "
            f"(prev_mean_val={prev_best_val:.4f} <= new_mean_val={new_mean_val:.4f})",
            flush=True,
        )
    else:
        payload = {
            "checkpoint_version": 2,
            "ensemble_size": k_ens,
            "model_kwargs": model_kwargs,
            "model_state_dict": sds[best_i],
            "ensemble_state_dicts": sds,
            "member_val_losses": val_losses,
            "member_best_epochs": best_epochs,
            "dataset_stats": dstats,
            "max_reliable_wave": max_rel_wave,
            "locked_reliable_waves": locked_sorted,
            "wave_reliability_stats": wave_rel_stats,
            "target_danger": int(target_danger),
        }
        _atomic_torch_save(payload, out_path)
        del payload

    del samples, catalog, profiles, sds
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elapsed = time.perf_counter() - t0
    info = {
        "path": str(out_path),
        "total_waves": dstats["total_waves"],
        "runs_used": dstats["runs_used"],
        "max_reliable_wave": max_rel_wave,
        "locked_reliable_waves": locked_sorted,
        "wave_reliability_stats": wave_rel_stats,
        "mean_val_loss": prev_best_val if (kept_previous and prev_best_val is not None) else new_mean_val,
        "new_mean_val_loss": new_mean_val,
        "kept_previous": kept_previous,
        "member_val_losses": val_losses,
        "elapsed_sec": round(elapsed, 1),
    }
    next_w_info = wave_rel_stats.get(str(max_rel_wave + 1))
    stop_note = ""
    if next_w_info:
        stop_note = (
            f" | stop W{max_rel_wave + 1}: n={next_w_info['n']} hw=+/-{next_w_info['wilson_hw']:.3f} "
            f"gain={next_w_info['bce_gain']:+.4f} p={next_w_info['p_better']:.4f} ({next_w_info['reason']})"
        )
    action_label = "evaluated (kept previous)" if kept_previous else f"saved {k_ens}-ensemble to {out_path}"
    print(
        f"[dyna_wm] {action_label} in {elapsed:.1f}s "
        f"(mean_val={info['mean_val_loss']:.4f}, max_reliable_wave={max_rel_wave} locked={locked_sorted}{stop_note})",
        flush=True,
    )
    return info


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Dyna round: WorldModel -> Sim Rollout -> Real+Sim IQL")
    p.add_argument("--episodes-dirs", dest="episodes_dirs", nargs="+", default=["data_rl/replay"])
    p.add_argument(
        "--wm-extra-dirs",
        dest="wm_extra_dirs",
        nargs="*",
        default=[],
        help="Additional REAL episode dirs used ONLY for CombatWorldModel training (not policy training)",
    )
    p.add_argument("--out-dir", dest="out_dir", default="checkpoints_rl")
    p.add_argument("--sim-dir", dest="sim_dir", default="data_rl/dyna_sim_d6")
    p.add_argument("--world-model-path", dest="world_model_path", default=None)
    p.add_argument("--skip-wm-train", dest="skip_wm_train", action="store_true")
    p.add_argument("--wm-ensemble-size", dest="wm_ensemble_size", type=int, default=5)
    p.add_argument("--wm-epochs", dest="wm_epochs", type=int, default=35)
    p.add_argument("--sim-runs", dest="sim_runs", type=int, default=200)
    p.add_argument("--sim-batch-size", dest="sim_batch_size", type=int, default=200)
    p.add_argument("--sim-weight", dest="sim_weight", type=float, default=0.20)
    p.add_argument("--pessimism-beta", dest="pessimism_beta", type=float, default=0.25)
    p.add_argument(
        "--max-sim-wave",
        dest="max_sim_wave",
        type=int,
        default=0,
        help="Max wave for Dyna simulation (0 = auto-detect max_reliable_wave from real data)",
    )
    p.add_argument("--rollout-temp", dest="rollout_temp", type=float, default=0.06)
    p.add_argument("--rollout-eps", dest="rollout_eps", type=float, default=0.05)
    p.add_argument("--rollout-ucb", dest="rollout_ucb", type=float, default=0.15)
    p.add_argument("--target-danger", dest="target_danger", type=int, default=6)
    p.add_argument("--init-checkpoint", dest="init_checkpoint", default=None)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch-size", dest="batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmstart-lr-scale", dest="warmstart_lr_scale", type=float, default=0.35)
    p.add_argument("--weight-decay", dest="weight_decay", type=float, default=0.02)
    p.add_argument("--tau", type=float, default=0.70)
    p.add_argument("--gamma", type=float, default=0.96)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--d-model", dest="d_model", type=int, default=128)
    p.add_argument("--n-layers", dest="n_layers", type=int, default=2)
    p.add_argument("--n-heads", dest="n_heads", type=int, default=4)
    p.add_argument("--ensemble-size", dest="ensemble_size", type=int, default=5)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--gpu-resident",
        dest="gpu_resident",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    p.add_argument("--amp", dest="amp", choices=["auto", "bf16", "fp16", "off"], default="auto")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    try:
        torch.set_num_threads(min(2, max(1, os.cpu_count() or 1)))
    except Exception:
        pass
    dev_str = str(args.device or "auto").strip().lower()
    if dev_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        d = torch.device(dev_str)
        device = torch.device("cpu") if (d.type == "cuda" and not torch.cuda.is_available()) else d

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wm_path = Path(args.world_model_path) if args.world_model_path else (out_dir / "world_model_best.pt")
    sim_dir = Path(args.sim_dir)

    # 1) Train or reuse 5-member CombatWorldModel on REAL episodes only.
    wm_dirs = list(args.episodes_dirs) + [
        d for d in (args.wm_extra_dirs or []) if d and d not in args.episodes_dirs and Path(d).exists()
    ]
    max_reliable_wave = 20
    if (not args.skip_wm_train) or (not wm_path.exists()):
        wm_info = train_world_model_ensemble(
            episodes_dirs=wm_dirs,
            out_path=wm_path,
            target_danger=int(args.target_danger),
            device=device,
            ensemble_size=int(args.wm_ensemble_size),
            epochs=int(args.wm_epochs),
            seed=int(args.seed),
        )
        max_reliable_wave = int(wm_info.get("max_reliable_wave", 20))
    else:
        print(f"[dyna_wm] reusing existing world model at {wm_path}", flush=True)
        try:
            wm_meta = torch.load(str(wm_path), map_location="cpu", weights_only=False)
            if isinstance(wm_meta, dict) and wm_meta.get("max_reliable_wave") is not None:
                max_reliable_wave = int(wm_meta["max_reliable_wave"])
            elif isinstance(wm_meta, dict) and isinstance(wm_meta.get("dataset_stats"), dict):
                ds_meta = wm_meta["dataset_stats"]
                if ds_meta.get("max_reliable_wave") is not None:
                    max_reliable_wave = int(ds_meta["max_reliable_wave"])
            del wm_meta
        except Exception:
            max_reliable_wave = 20
        gc.collect()

    if int(args.max_sim_wave) > 0:
        effective_max_sim_wave = max(1, min(20, int(args.max_sim_wave)))
    else:
        effective_max_sim_wave = max(1, min(20, int(max_reliable_wave)))
        if effective_max_sim_wave >= 20:
            # Fallback if reusing a legacy world_model_best.pt without max_reliable_wave saved.
            cat_tmp = load_catalog()
            prof_tmp = load_wave_profiles()
            tmp_samples, _ = load_combat_wave_samples(
                wm_dirs, cat_tmp, prof_tmp, target_danger=int(args.target_danger)
            )
            if tmp_samples:
                effective_max_sim_wave, _ = compute_max_reliable_wave(tmp_samples)
            del tmp_samples, cat_tmp, prof_tmp
            gc.collect()

    # 2) Batch-simulate N Dyna episodes using current policy + pessimistic WorldModel.
    init_ckpt = args.init_checkpoint or str(out_dir / "rl_agent_best.pt")
    sim_dirs_for_train: list[str] = []
    init_compatible = False
    if Path(init_ckpt).exists():
        try:
            ic = torch.load(str(init_ckpt), map_location="cpu", weights_only=False)
            skw = ic.get("model_kwargs") if isinstance(ic, dict) else None
            from brotato_ml.models.rl_agent_net import META_FEAT_DIM
            if isinstance(skw, dict) and int(skw.get("meta_feat_dim", 8)) in (6, int(META_FEAT_DIM)):
                init_compatible = True
            del ic
        except Exception:
            init_compatible = False
        gc.collect()

    if int(args.sim_runs) > 0 and init_compatible:
        catalog = load_catalog()
        profiles = load_wave_profiles()
        db = load_economy_db()
        oracle = WorldModelCombatOracle(wm_path, device=str(device))
        policy = PureRLPolicy(
            catalog,
            init_ckpt,
            device=str(device),
            temperature=float(args.rollout_temp),
            epsilon=float(args.rollout_eps),
            ucb_beta=float(args.rollout_ucb),
            target_danger=int(args.target_danger),
        )
        sim_stats = rollout_simulated_episodes(
            num_runs=int(args.sim_runs),
            out_dir=sim_dir,
            policy=policy,
            oracle=oracle,
            danger=int(args.target_danger),
            pessimism_beta=float(args.pessimism_beta),
            max_wave=effective_max_sim_wave,
            seed=int(args.seed) + 313,
            batch_size=int(args.sim_batch_size),
            db=db,
            catalog=catalog,
            profiles=profiles,
            clear_out_dir=True,
        )
        print(
            f"[dyna_sim] rolled out {sim_stats['runs']} runs in {sim_stats['elapsed_sec']:.1f}s "
            f"({sim_stats['runs_per_min']:.1f} runs/min) | max_sim_wave={effective_max_sim_wave} "
            f"avg_wave={sim_stats['avg_wave']:.2f} wins={sim_stats['wins']} "
            f"truncated={sim_stats['truncated_runs']} mean_std={sim_stats['mean_epistemic_std']:.4f}",
            flush=True,
        )
        del oracle, policy, db, catalog, profiles
        gc.collect()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        sim_dirs_for_train = [str(sim_dir)]
    else:
        print(
            f"[dyna_sim] skipped rollout (sim_runs={args.sim_runs}, "
            f"init_exists={Path(init_ckpt).exists()}, init_compatible={init_compatible})",
            flush=True,
        )

    # 3) Train BuildRLNet on Real (weight=1.0) + Dyna Sim (weight=sim_weight); Val = 100% Real!
    rl_argv = [
        "--episodes-dirs", *list(args.episodes_dirs),
        "--out-dir", str(out_dir),
        "--target-danger", str(int(args.target_danger)),
        "--epochs", str(int(args.epochs)),
        "--batch-size", str(int(args.batch_size)),
        "--lr", str(float(args.lr)),
        "--warmstart-lr-scale", str(float(args.warmstart_lr_scale)),
        "--weight-decay", str(float(args.weight_decay)),
        "--tau", str(float(args.tau)),
        "--gamma", str(float(args.gamma)),
        "--dropout", str(float(args.dropout)),
        "--d-model", str(int(args.d_model)),
        "--n-layers", str(int(args.n_layers)),
        "--n-heads", str(int(args.n_heads)),
        "--ensemble-size", str(int(args.ensemble_size)),
        "--patience", str(int(args.patience)),
        "--seed", str(int(args.seed)),
        "--device", str(args.device),
        "--sim-weight", str(float(args.sim_weight)),
    ]
    if sim_dirs_for_train:
        rl_argv.extend(["--sim-dirs", *sim_dirs_for_train])
    if args.gpu_resident is True:
        rl_argv.append("--gpu-resident")
    elif args.gpu_resident is False:
        rl_argv.append("--no-gpu-resident")
    rl_argv.extend(["--amp", str(getattr(args, "amp", "auto"))])
    if Path(init_ckpt).exists():
        rl_argv.extend(["--init-checkpoint", str(init_ckpt)])

    train_rl.main(rl_argv)


if __name__ == "__main__":
    main()
