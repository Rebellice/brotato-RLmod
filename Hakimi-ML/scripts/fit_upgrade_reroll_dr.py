"""Fit a control-variate debiased ``adv_paid`` upgrade-reroll head onto a trained ensemble.

Preserves 100% of the backbone / Twin-Q / Value / shop / hextech / lock weights and solves
a closed-form cross-validated Ridge regression for ``meta_mlp[-1]`` row 2 against:

    target_dr = (q_target - Q_sym(s_{gold - reroll_price})) - b_up(wave)

where ``b_up(wave)`` is the Empirical-Bayes-shrunk residual bias of ``upgrade_pick``
transitions from the same policy window. This removes historical/policy-version Q bias
without hard-coded ``if/else`` rules or disabling ``upgrade_reroll``.

Usage::

    python scripts/fit_upgrade_reroll_dr.py \
        --base-checkpoint checkpoints_rl/backups/20261229_pre_adv_paid/rl_agent_best.pt \
        --out-checkpoint checkpoints_rl/rl_agent_best.pt \
        --max-recent-runs 1800
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brotato_ml.catalog import load_catalog
from brotato_ml.features import LOW_HP_WAVE_THRESHOLD
from brotato_ml.models.rl_agent_net import BuildRLNet
from brotato_ml.rewards import RETURN_SCALE, WAVE_REWARD_GAMMA
from brotato_ml.rl_cache import concat_store_dicts, load_or_update_cached_store
from brotato_ml.rl_dataset import load_rl_transitions
from scripts.train_rl import CompactRLTensorStore, IndexedBatchView


def _extract_upgrade_stats(
    model: BuildRLNet,
    view: IndexedBatchView,
    *,
    return_scale: float,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    hs, mfs, res_l, ws_l = [], [], [], []
    with torch.no_grad():
        for b in view.iter_batches(1024, shuffle=False):
            os_o = model(b["state_before"])
            oa_o = model(b["afterstate"])
            on_o = model(b["next_state"])
            wr = b["wave_reward"].float() / float(return_scale)
            mc = b["mc_return"].float() / float(return_scale)
            vn = torch.where(b["done"].bool(), torch.zeros_like(mc), on_o["v"].float())
            td = wr + float(gamma) * vn
            if "truncated" in b:
                qt = torch.where(b["truncated"].bool(), td, 0.5 * td + 0.5 * mc)
            else:
                qt = 0.5 * td + 0.5 * mc
            q_sym = 0.5 * (oa_o["q1"].float() + oa_o["q2"].float())
            res = qt - q_sym
            w = torch.round(b["state_before"]["context_vec"][:, 0].float() * float(LOW_HP_WAVE_THRESHOLD)).long()
            hs.append(os_o["state_h"].float())
            mfs.append(b["meta_feats"].float())
            res_l.append(res)
            ws_l.append(w)
    return torch.cat(hs, 0), torch.cat(mfs, 0), torch.cat(res_l, 0), torch.cat(ws_l, 0)


def fit_dr_head(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (args.device if args.device != "auto" else "cpu")
    )
    catalog = load_catalog()
    def _resolve_repo_path(p: str) -> Path:
        pp = Path(p)
        return pp if (pp.is_absolute() or pp.exists()) else (ROOT / pp)

    cache_dir = _resolve_repo_path(args.cache_dir)
    episodes_dirs = [_resolve_repo_path(d) for d in args.episodes_dirs]
    real_data, n_real, real_rids, stats, _, _ = load_or_update_cached_store(
        episodes_dirs=episodes_dirs,
        cache_dir=cache_dir,
        catalog=catalog,
        target_danger=int(args.target_danger),
        gamma=float(args.gamma),
        pack_fn=CompactRLTensorStore.from_samples,
        prefer_gpu_store=False,
        max_recent_runs=int(args.max_recent_runs),
    )
    all_rids: list[str] = list(real_rids)
    parts: list[tuple[dict, int]] = [(real_data, n_real)]
    if args.extra_dirs:
        extra_samples, extra_stats = load_rl_transitions(
            list(args.extra_dirs),
            catalog,
            target_danger=int(args.target_danger),
            gamma=float(args.gamma),
        )
        print(
            f"[fit_dr] loaded {len(extra_samples)} extra online transitions from "
            f"{extra_stats.get('runs', 0)} runs (avg_w={extra_stats.get('avg_wave', 0.0):.2f})",
            flush=True,
        )
        if extra_samples:
            all_rids.extend(
                str(s.get("run_id") if s.get("run_id") is not None else (s.get("meta") or {}).get("run_id", "unknown"))
                for s in extra_samples
            )
            ex_store = CompactRLTensorStore.from_samples(extra_samples, device=torch.device("cpu"))
            parts.append((ex_store.data, ex_store.num_samples))

    data, total_n = concat_store_dicts(parts, device)
    del parts
    print(f"[fit_dr] merged N={total_n} transitions onto {device} in {time.perf_counter() - t0:.2f}s", flush=True)

    act_all = data["action_type"].long()
    mf_all = data["meta_feats"].float()
    rr_idx = torch.nonzero(act_all == 3, as_tuple=False).squeeze(1)
    if args.pk_scope == "upgrade_only":
        # Upgrade-panel picks always populate meta_feats[:, 7] (max_tier) OR can include tier-0-only
        # offers whose wave matches an upgrade decision. Prefer upgrade_nonzero_tier when rich,
        # falling back to all_act0 only if too sparse.
        pk_cand = torch.nonzero((act_all == 0) & (mf_all[:, 7] > 0), as_tuple=False).squeeze(1)
        if pk_cand.numel() >= 128:
            pk_idx = pk_cand
            effective_scope = "upgrade_nonzero_tier"
        else:
            pk_idx = torch.nonzero(act_all == 0, as_tuple=False).squeeze(1)
            effective_scope = "all_act0_fallback"
    elif args.pk_scope == "all_act0":
        pk_idx = torch.nonzero(act_all == 0, as_tuple=False).squeeze(1)
        effective_scope = "all_act0"
    else:
        pk_idx = torch.nonzero((act_all == 0) & (mf_all[:, 7] > 0), as_tuple=False).squeeze(1)
        effective_scope = "upgrade_nonzero_tier"
    if rr_idx.numel() < 16 or pk_idx.numel() < 16:
        raise ValueError(f"Insufficient decide_upgrade transitions: RR={rr_idx.numel()}, PK={pk_idx.numel()}")
    print(f"[fit_dr] scope={effective_scope} counts: RR={rr_idx.numel()}, PK={pk_idx.numel()}", flush=True)

    # Precompute deterministic run-level holdout mask on rr_idx to prevent run_id leakage in CV.
    rr_rids = [all_rids[i] if i < len(all_rids) else "unknown" for i in rr_idx.detach().cpu().tolist()]
    rr_hashes = [
        (zlib.crc32(f"{int(args.seed)}:{rid}".encode("utf-8")) & 0xFFFFFFFF) % 100
        for rid in rr_rids
    ]

    store = CompactRLTensorStore(data, total_n, device)
    rr_view = IndexedBatchView(store, rr_idx)
    pk_view = IndexedBatchView(store, pk_idx)

    ckpt = torch.load(str(args.base_checkpoint), map_location="cpu", weights_only=False)
    model_kwargs = dict(ckpt["model_kwargs"])
    if "ensemble_state_dicts" in ckpt and ckpt["ensemble_state_dicts"]:
        sds = list(ckpt["ensemble_state_dicts"])
        is_ens = True
    else:
        sds = [ckpt["model_state_dict"]]
        is_ens = False

    return_scale = float(ckpt.get("return_scale", RETURN_SCALE))
    lam_grid = [float(x) for x in str(args.lam_grid).split(",") if x.strip()]
    new_sds = []
    fit_corrs: list[float] = []
    b_up_globals: list[float] = []
    chosen_lams: list[float] = []
    split_modes: list[str] = []
    for mi, sd in enumerate(sds):
        model = BuildRLNet(**model_kwargs).to(device)
        model.load_state_dict(sd)
        model.eval()
        _, _, pk_res, pk_w = _extract_upgrade_stats(
            model, pk_view, return_scale=return_scale, gamma=float(args.gamma)
        )
        rr_h, rr_mf, rr_res, rr_w = _extract_upgrade_stats(
            model, rr_view, return_scale=return_scale, gamma=float(args.gamma)
        )
        global_b = pk_res.mean()
        wave_b: dict[int, torch.Tensor] = {}
        shrink = float(args.eb_shrinkage)
        for wv in range(0, 25):
            msk = pk_w == wv
            cnt = int(msk.sum().item())
            wave_b[wv] = (
                (pk_res[msk].sum() + shrink * global_b) / (cnt + shrink)
                if cnt > 0
                else global_b
            )
        b_for_rr = torch.stack([wave_b.get(int(wv), global_b) for wv in rr_w.tolist()]).to(device)
        rr_tgt_dr = rr_res - b_for_rr

        with torch.no_grad():
            z_rr = model.meta_mlp[:-1](torch.cat([rr_h, rr_mf], dim=-1))
            va_mask = torch.tensor([(h + mi * 17) % 100 < 20 for h in rr_hashes], device=device, dtype=torch.bool)
            if int(va_mask.sum().item()) < 8 or int((~va_mask).sum().item()) < 8:
                g = torch.Generator(device=device).manual_seed(int(args.seed) + mi)
                perm = torch.randperm(z_rr.shape[0], generator=g, device=device)
                n_va = max(1, int(z_rr.shape[0] * 0.20))
                va_i, tr_i = perm[:n_va], perm[n_va:]
                split_mode = "transition_fallback"
            else:
                va_i = torch.nonzero(va_mask, as_tuple=False).squeeze(1)
                tr_i = torch.nonzero(~va_mask, as_tuple=False).squeeze(1)
                split_mode = "run_id"
            X_tr = torch.cat([z_rr[tr_i], torch.ones((tr_i.numel(), 1), device=device)], dim=-1)
            y_tr = rr_tgt_dr[tr_i]
            X_va = torch.cat([z_rr[va_i], torch.ones((va_i.numel(), 1), device=device)], dim=-1)
            y_va = rr_tgt_dr[va_i]
            XtX = X_tr.T @ X_tr
            Xty = X_tr.T @ y_tr
            eye = torch.eye(XtX.shape[0], device=device)
            eye[-1, -1] = 0.0
            best_lam, best_mse, best_w = lam_grid[0], float("inf"), None
            for lam in lam_grid:
                w_sol = torch.linalg.solve(XtX + lam * eye, Xty)
                mse = float(F.mse_loss(X_va @ w_sol, y_va).item())
                if mse < best_mse:
                    best_mse, best_lam, best_w = mse, lam, w_sol
            X_all = torch.cat([z_rr, torch.ones((z_rr.shape[0], 1), device=device)], dim=-1)
            w_final = torch.linalg.solve(X_all.T @ X_all + best_lam * eye, X_all.T @ rr_tgt_dr)
            pred_va = X_va @ best_w
            corr = (
                float(torch.corrcoef(torch.stack([pred_va, y_va]))[0, 1].item())
                if pred_va.std() > 1e-7
                else 0.0
            )
            # Zero out row 2 when out-of-sample correlation is non-positive so
            # the head cannot inject a runaway constant positive reroll bias.
            guard_note = ""
            if corr <= 0.0:
                w_final = torch.zeros_like(w_final)
                guard_note = " [ZEROED: corr<=0]"
            used_col = rr_mf[:, 2] * 15.0
            u_multi = used_col >= 1.5
            u_zero = used_col < 0.5
            pred_all = X_all @ w_final
            m0 = float(pred_all[u_zero].mean().item()) if bool(u_zero.any()) else 0.0
            mm = float(pred_all[u_multi].mean().item()) if bool(u_multi.any()) else 0.0
            print(
                f"[fit_dr m={mi + 1}/{len(sds)}] split={split_mode} b_up={global_b.item():+.4f} "
                f"lam={best_lam:.0f} val_mse={best_mse:.4f} corr={corr:+.4f} "
                f"mean={float(pred_all.mean()):+.4f} sd={float(pred_all.std()):.4f} "
                f"(u0={m0:+.4f}, u2+={mm:+.4f}){guard_note}",
                flush=True,
            )
            fit_corrs.append(float(corr))
            b_up_globals.append(float(global_b.item()))
            chosen_lams.append(float(best_lam))
            split_modes.append(split_mode)
            model.meta_mlp[-1].weight.data[2].copy_(w_final[:-1])
            model.meta_mlp[-1].bias.data[2].copy_(w_final[-1])
            new_sds.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    out_path = Path(args.out_checkpoint)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(ckpt)
    payload["upgrade_reroll_mode"] = "adv_paid"
    payload["dr_fit_info"] = {
        "fitted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "split_modes": split_modes,
        "wave_scale": float(LOW_HP_WAVE_THRESHOLD),
        "pk_scope": str(effective_scope),
        "max_recent_runs": int(args.max_recent_runs),
        "cached_runs": int(stats.get("runs", 0)),
        "rr_count": int(rr_idx.numel()),
        "pk_count": int(pk_idx.numel()),
        "b_up_globals": b_up_globals,
        "chosen_lams": chosen_lams,
        "val_corrs": fit_corrs,
    }
    member_vals = ckpt.get("member_val_losses")
    best_idx = (
        min(range(len(new_sds)), key=lambda i: float(member_vals[i]))
        if (isinstance(member_vals, list) and len(member_vals) == len(new_sds))
        else 0
    )
    payload["model_state_dict"] = new_sds[best_idx]
    if is_ens:
        payload["ensemble_state_dicts"] = new_sds
    tmp = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, out_path)
    print(f"[fit_dr] saved adv_paid DR checkpoint -> {out_path} (runs={stats.get('runs', 0)})", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fit control-variate debiased adv_paid upgrade-reroll head")
    p.add_argument("--base-checkpoint", required=True)
    p.add_argument("--out-checkpoint", required=True)
    p.add_argument("--episodes-dirs", nargs="+", default=["data_rl/replay"])
    p.add_argument("--extra-dirs", nargs="*", default=[])
    p.add_argument("--cache-dir", default="checkpoints_rl/rl_cache")
    p.add_argument("--max-recent-runs", type=int, default=1800)
    p.add_argument("--pk-scope", choices=["all_act0", "upgrade_only", "upgrade_nonzero_tier"], default="all_act0",
                   help="Control-variate baseline scope (all_act0 includes tier-0-only upgrades on clean features)")
    p.add_argument("--target-danger", type=int, default=6)
    p.add_argument("--gamma", type=float, default=WAVE_REWARD_GAMMA)
    p.add_argument("--eb-shrinkage", type=float, default=50.0)
    p.add_argument("--lam-grid", default="100,300,1000,3000,10000,30000,100000")
    p.add_argument("--seed", type=int, default=200)
    p.add_argument("--device", default="auto")
    return p


def main() -> None:
    fit_dr_head(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
