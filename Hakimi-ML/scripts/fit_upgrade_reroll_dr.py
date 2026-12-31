"""Calibrate the ``adv_paid`` upgrade-reroll head (``meta_mlp[-1]`` row 2).

Supports two modes:
- ``local_bellman`` (default, recommended): zero-survivor-bias, zero-MC-variance
  empirical-pool local Bellman target:
      y_local(s_paid) = E_{O' ~ real_pool(wave, luck)}[ max_j Q_sym(s_paid + o'_j) - Q_sym(s_paid) ]
  Validated out-of-sample on real consecutive (reroll -> next_panel) transitions.
  Encodes states ONCE across all ensemble members for fast post-round calibration.
- ``dr`` (legacy): control-variate debiased full-episode residual ridge fit.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brotato_ml.catalog import load_catalog
from brotato_ml.dataset import apply_effects_to_state
from brotato_ml.features import LOW_HP_WAVE_THRESHOLD, encode_build_state, stack_encoded
from brotato_ml.models.rl_agent_net import BuildRLNet
from brotato_ml.rewards import RETURN_SCALE, WAVE_REWARD_GAMMA
from brotato_ml.rl_cache import concat_store_dicts, load_or_update_cached_store
from brotato_ml.rl_dataset import extract_meta_feats, load_rl_transitions
from scripts.train_rl import CompactRLTensorStore, IndexedBatchView


def _resolve_repo_path(p: str) -> Path:
    pp = Path(p)
    return pp if (pp.is_absolute() or pp.exists()) else (ROOT / pp)


def _luck_bin(stats: dict[str, Any]) -> int:
    try:
        lk = float(stats.get("stat_luck", 0.0) or 0.0)
    except (TypeError, ValueError):
        lk = 0.0
    if lk < 0:
        return 0
    if lk < 10:
        return 1
    if lk < 25:
        return 2
    if lk < 50:
        return 3
    return 4


def _paid_state(bs: dict[str, Any], price: float) -> dict[str, Any]:
    ps = copy.deepcopy(bs)
    raw_g = bs.get("gold", 0.0)
    try:
        g = float(raw_g or 0.0)
    except (TypeError, ValueError):
        g = 0.0
    ng = max(0.0, g - max(0.0, float(price)))
    if isinstance(raw_g, int) and not isinstance(raw_g, bool) and ng.is_integer():
        ps["gold"] = int(ng)
    else:
        ps["gold"] = float(ng)
    return ps


def _encode_states_cpu(
    states: list[dict[str, Any]], catalog: Any
) -> dict[str, torch.Tensor]:
    encs = [encode_build_state(s, catalog) for s in states]
    stacked = stack_encoded(encs)
    out: dict[str, torch.Tensor] = {}
    for k, v in stacked.items():
        arr = np.asarray(v)
        if k in ("char_idx", "hextech_ids"):
            out[k] = torch.from_numpy(arr).to(dtype=torch.long)
        else:
            out[k] = torch.from_numpy(arr).to(dtype=torch.float32)
    return out


def _forward_encoded(
    model: BuildRLNet,
    encoded_cpu: dict[str, torch.Tensor],
    device: torch.device,
    *,
    batch_size: int = 1024,
    need_h_indices: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    first_key = next(iter(encoded_cpu))
    n = int(encoded_cpu[first_key].shape[0])
    qs: list[np.ndarray] = []
    hs: list[np.ndarray] | None = [] if need_h_indices is not None else None
    need_set = None
    if need_h_indices is not None:
        # Collect in exact requested order via a fast scatter map.
        h_buf: dict[int, np.ndarray] = {}
        need_set = set(need_h_indices)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            chunk = {k: v[start:end].to(device=device, non_blocking=True) for k, v in encoded_cpu.items()}
            out = model(chunk)
            q = (0.5 * (out["q1"].float() + out["q2"].float())).detach().cpu().numpy().reshape(-1)
            qs.append(q)
            if need_set is not None:
                h_np = None
                for gi in range(start, end):
                    if gi in need_set:
                        if h_np is None:
                            h_np = out["state_h"].float().detach().cpu().numpy()
                        h_buf[gi] = h_np[gi - start]
    q_all = np.concatenate(qs, axis=0) if qs else np.zeros((0,), dtype=np.float32)
    if need_h_indices is not None:
        h_arr = np.stack([h_buf[i] for i in need_h_indices], axis=0)
        return q_all, h_arr
    return q_all, None


def _collect_upgrade_pool_and_samples(
    episodes_dirs: list[Path],
    *,
    target_danger: int,
    max_recent_runs: int,
    max_fit_samples: int,
    max_real_rr_eval: int,
    seed: int,
) -> tuple[
    dict[tuple[int, int], list[tuple[str, list[dict[str, Any]]]]],
    dict[int, list[tuple[str, list[dict[str, Any]]]]],
    list[tuple[str, dict[str, Any], dict[str, Any], list[dict[str, Any]]]],
    list[tuple[str, dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]],
    int,
]:
    rng = random.Random(int(seed))
    paths: list[Path] = []
    for d in episodes_dirs:
        if d.is_file() and d.suffix == ".jsonl":
            paths.append(d)
        elif d.exists():
            paths.extend(d.rglob("*.jsonl"))
    paths = sorted(set(paths), key=lambda p: p.stat().st_mtime, reverse=True)

    panel_pool_wl: dict[tuple[int, int], list[tuple[str, list[dict[str, Any]]]]] = defaultdict(list)
    panel_pool_w: dict[int, list[tuple[str, list[dict[str, Any]]]]] = defaultdict(list)
    all_fit_candidates: list[tuple[str, dict[str, Any], dict[str, Any], list[dict[str, Any]]]] = []
    real_rr_pairs: list[tuple[str, dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]] = []

    used_runs = 0
    for f in paths:
        if used_runs >= int(max_recent_runs):
            break
        try:
            lines = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        except Exception:
            continue
        ended = False
        danger = None
        rid = f.stem
        up_seq: list[dict[str, Any]] = []
        for ev in lines:
            t = ev.get("event") or ev.get("type")
            if t == "run_start":
                danger = ev.get("danger", danger)
                rid = str(ev.get("run_id") or rid)
            elif t == "run_end":
                ended = True
                danger = ev.get("danger", danger)
            elif t == "decide_upgrade":
                up_seq.append(ev)
        if (not ended) or (danger is not None and int(danger) != int(target_danger)) or (not up_seq):
            continue
        used_runs += 1
        prev_rr = None
        for ev in up_seq:
            req = ev.get("request") or ev
            dec = ev.get("response") or ev
            bs = req.get("build_state") or ev.get("build_state") or {}
            offers = [
                o for o in (req.get("offers") or [])
                if isinstance(o, dict) and o.get("can_pick", True)
            ]
            if not offers:
                prev_rr = None
                continue
            w = int(bs.get("wave", 1) or 1)
            lb = _luck_bin(bs.get("stats") or {})
            slim_offers = [
                {"effects": o.get("effects") or [], "tier": int(o.get("tier", 0) or 0)}
                for o in offers
            ]
            panel_pool_wl[(w, lb)].append((rid, slim_offers))
            panel_pool_w[w].append((rid, slim_offers))

            if prev_rr is not None and prev_rr[0] == w:
                real_rr_pairs.append((rid, prev_rr[1], prev_rr[2], prev_rr[3], slim_offers))

            act = str(dec.get("action") or "").strip().lower()
            rp = float(req.get("reroll_price", 0.0) or 0.0)
            g = float(bs.get("gold", 0.0) or 0.0)
            can_rr = bool(req.get("can_reroll", False)) and g >= rp and rp >= 0.0
            if can_rr:
                all_fit_candidates.append((rid, bs, req, slim_offers))
                if act == "reroll":
                    prev_rr = (w, bs, req, slim_offers)
                else:
                    prev_rr = None
            else:
                prev_rr = None

    rng.shuffle(all_fit_candidates)
    fit_samples = all_fit_candidates[: int(max_fit_samples)]
    rng.shuffle(real_rr_pairs)
    real_rr_eval = real_rr_pairs[: int(max_real_rr_eval)]
    return panel_pool_wl, panel_pool_w, fit_samples, real_rr_eval, used_runs


def _sample_panels(
    pool_wl: dict[tuple[int, int], list[tuple[str, list[dict[str, Any]]]]],
    pool_w: dict[int, list[tuple[str, list[dict[str, Any]]]]],
    w: int,
    lb: int,
    exclude_rid: str,
    m: int,
    rng: random.Random,
) -> list[list[dict[str, Any]]]:
    cand = pool_wl.get((w, lb)) or []
    if len(cand) < 30:
        cand = pool_w.get(w) or []
    if not cand:
        for dw in (1, -1, 2, -2, 3, -3):
            if pool_w.get(w + dw):
                cand = pool_w[w + dw]
                break
    out: list[list[dict[str, Any]]] = []
    tries = 0
    while len(out) < m and tries < m * 6 and cand:
        tries += 1
        rid, offers = cand[rng.randrange(len(cand))]
        if rid == exclude_rid and len(cand) > 4:
            continue
        out.append(offers)
    return out


def _fit_local_bellman(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else (args.device if args.device != "auto" else "cpu")
    )
    catalog = load_catalog()
    episodes_dirs = [_resolve_repo_path(d) for d in args.episodes_dirs]
    if args.extra_dirs:
        episodes_dirs.extend(_resolve_repo_path(d) for d in args.extra_dirs)

    pool_wl, pool_w, fit_samples, real_rr_eval, used_runs = _collect_upgrade_pool_and_samples(
        episodes_dirs,
        target_danger=int(args.target_danger),
        max_recent_runs=int(args.max_recent_runs),
        max_fit_samples=int(args.max_fit_samples),
        max_real_rr_eval=int(args.max_real_rr_eval),
        seed=int(args.seed),
    )
    total_panels = sum(len(v) for v in pool_w.values())
    print(
        f"[fit_lb] runs={used_runs} pool_panels={total_panels} "
        f"fit_samples={len(fit_samples)} real_rr_eval={len(real_rr_eval)} device={device}",
        flush=True,
    )
    if len(fit_samples) < 64:
        raise ValueError(f"Insufficient decide_upgrade samples for local_bellman: {len(fit_samples)}")

    rng = random.Random(int(args.seed) + 7)
    mc_panels = max(2, int(args.mc_panels))
    all_fit_states: list[dict[str, Any]] = []
    states_meta: list[tuple[int, int, int, list[tuple[int, int]]]] = []
    meta_feats_list: list[np.ndarray] = []
    base_indices: list[int] = []
    rids: list[str] = []
    fit_rus: list[int] = []
    fit_mts: list[int] = []
    for rid, bs, req, cur_offers in fit_samples:
        rp = float(req.get("reroll_price", 0.0) or 0.0)
        w = int(bs.get("wave", 1) or 1)
        lb = _luck_bin(bs.get("stats") or {})
        paid = _paid_state(bs, rp)
        sampled = _sample_panels(pool_wl, pool_w, w, lb, rid, mc_panels, rng)
        if not sampled:
            continue
        base_idx = len(all_fit_states)
        all_fit_states.append(bs)
        all_fit_states.append(paid)
        cur_start = len(all_fit_states)
        for o in cur_offers:
            all_fit_states.append(apply_effects_to_state(bs, o["effects"]))
        mc_spans: list[tuple[int, int]] = []
        for offers in sampled:
            s0 = len(all_fit_states)
            for o in offers:
                all_fit_states.append(apply_effects_to_state(paid, o["effects"]))
            mc_spans.append((s0, len(offers)))
        states_meta.append((base_idx, cur_start, len(cur_offers), mc_spans))
        base_indices.append(base_idx)
        meta_feats_list.append(extract_meta_feats(req, bs))
        rids.append(rid)
        fit_rus.append(int(req.get("rerolls_used", 0) or 0))
        fit_mts.append(max(o["tier"] for o in cur_offers))

    rr_states: list[dict[str, Any]] = []
    rr_spans: list[tuple[int, int, int, int, int]] = []
    rr_base_indices: list[int] = []
    rr_mfs: list[np.ndarray] = []
    for _rid, bs, req, cur_offers, next_offers in real_rr_eval:
        rp = float(req.get("reroll_price", 0.0) or 0.0)
        paid = _paid_state(bs, rp)
        b = len(rr_states)
        rr_states.append(bs)
        rr_states.append(paid)
        c0 = len(rr_states)
        for o in cur_offers:
            rr_states.append(apply_effects_to_state(bs, o["effects"]))
        n0 = len(rr_states)
        for o in next_offers:
            rr_states.append(apply_effects_to_state(paid, o["effects"]))
        rr_spans.append((b, c0, len(cur_offers), n0, len(next_offers)))
        rr_base_indices.append(b)
        rr_mfs.append(extract_meta_feats(req, bs))

    # Encode ONCE on CPU and reuse across all ensemble members.
    fit_enc_cpu = _encode_states_cpu(all_fit_states, catalog)
    rr_enc_cpu = _encode_states_cpu(rr_states, catalog) if rr_states else None
    del all_fit_states, rr_states
    print(
        f"[fit_lb] encoded fit_n={len(states_meta)} (mc={mc_panels}) real_rr_n={len(rr_spans)} "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    ckpt = torch.load(str(args.base_checkpoint), map_location="cpu", weights_only=False)
    model_kwargs = dict(ckpt["model_kwargs"])
    if "ensemble_state_dicts" in ckpt and ckpt["ensemble_state_dicts"]:
        sds = list(ckpt["ensemble_state_dicts"])
        is_ens = True
    else:
        sds = [ckpt["model_state_dict"]]
        is_ens = False

    lam_grid = [float(x) for x in str(args.lb_lam_grid).split(",") if x.strip()]
    mf_fit_t = torch.from_numpy(np.stack(meta_feats_list, axis=0)).to(device=device, dtype=torch.float32)
    mf_rr_t = (
        torch.from_numpy(np.stack(rr_mfs, axis=0)).to(device=device, dtype=torch.float32)
        if rr_mfs
        else None
    )
    hashes = [
        (zlib.crc32(f"{int(args.seed)}:{rid}".encode("utf-8")) & 0xFFFFFFFF) % 100
        for rid in rids
    ]

    new_sds: list[dict[str, torch.Tensor]] = []
    fit_corrs: list[float] = []
    chosen_lams: list[float] = []
    rr_corrs: list[float] = []
    rr_biases: list[float] = []
    ens_preds_all: list[np.ndarray] = []
    ens_cur_adv_all: list[np.ndarray] = []
    use_double_q = bool(getattr(args, "double_q", True)) and len(sds) > 1

    # Pre-load ensemble and compute Q on fit_enc_cpu (+ rr_enc_cpu) once so
    # Double-Q cross-valuation can score member m's argmax with mean(Q_{-m}).
    models_ens: list[BuildRLNet] = []
    q_fit_ens: list[np.ndarray] = []
    h_fit_ens: list[np.ndarray] = []
    q_rr_ens: list[np.ndarray] = []
    h_rr_ens: list[np.ndarray] = []
    for mi, sd in enumerate(sds):
        model = BuildRLNet(**model_kwargs).to(device)
        model.load_state_dict(sd)
        model.eval()
        q_fit, h_fit_b = _forward_encoded(
            model, fit_enc_cpu, device, batch_size=1024, need_h_indices=base_indices
        )
        assert h_fit_b is not None
        models_ens.append(model)
        q_fit_ens.append(q_fit)
        h_fit_ens.append(h_fit_b)
        if rr_enc_cpu is not None and mf_rr_t is not None and rr_spans:
            q_rr, h_rr_b = _forward_encoded(
                model, rr_enc_cpu, device, batch_size=1024, need_h_indices=rr_base_indices
            )
            assert h_rr_b is not None
            q_rr_ens.append(q_rr)
            h_rr_ens.append(h_rr_b)

    q_fit_stack = np.stack(q_fit_ens, axis=0)  # (E, N_fit)
    q_fit_sum = q_fit_stack.sum(axis=0)
    n_ens = len(models_ens)
    q_rr_stack = np.stack(q_rr_ens, axis=0) if q_rr_ens else None
    q_rr_sum = q_rr_stack.sum(axis=0) if q_rr_stack is not None else None
    fit_waves = [int(s[1].get("wave", 1) or 1) for s in fit_samples[: len(states_meta)]]

    for mi, model in enumerate(models_ens):
        q_fit = q_fit_ens[mi]
        h_fit_b = h_fit_ens[mi]
        if use_double_q:
            q_other = (q_fit_sum - q_fit) / float(n_ens - 1)
        else:
            q_other = q_fit

        y_mc = np.empty((len(states_meta),), dtype=np.float32)
        cur_adv_all = np.empty((len(states_meta),), dtype=np.float32)
        for i, (base_idx, cur_start, cur_len, mc_spans) in enumerate(states_meta):
            q_paid_other = float(q_other[base_idx + 1])
            q_paid_self = float(q_fit[base_idx + 1])
            cur_adv_all[i] = float(np.max(q_fit[cur_start : cur_start + cur_len])) - q_paid_self
            # Double-Q cross-valuation: member m selects argmax_j, independent
            # other members evaluate the gain Q_{-m}(after) - Q_{-m}(paid).
            # This eliminates max-4 winner's curse AND inter-member offset bias.
            p_advs = []
            for s0, ln in mc_spans:
                j_star = int(np.argmax(q_fit[s0 : s0 + ln]))
                p_advs.append(float(q_other[s0 + j_star]) - q_paid_other)
            y_mc[i] = float(np.mean(p_advs))

        y_mc_t = torch.from_numpy(y_mc).to(device=device, dtype=torch.float32)
        h_t = torch.from_numpy(h_fit_b).to(device=device, dtype=torch.float32)

        with torch.no_grad():
            z_all = model.meta_mlp[:-1](torch.cat([h_t, mf_fit_t], dim=-1))
            va_m = torch.tensor(
                [(h + mi * 17) % 100 < 20 for h in hashes], device=device, dtype=torch.bool
            )
            if int(va_m.sum().item()) < 8 or int((~va_m).sum().item()) < 8:
                g = torch.Generator(device=device).manual_seed(int(args.seed) + mi)
                perm = torch.randperm(z_all.shape[0], generator=g, device=device)
                n_va = max(1, int(z_all.shape[0] * 0.20))
                va_i, tr_i = perm[:n_va], perm[n_va:]
            else:
                va_i = torch.nonzero(va_m, as_tuple=False).squeeze(1)
                tr_i = torch.nonzero(~va_m, as_tuple=False).squeeze(1)
            X_tr = torch.cat([z_all[tr_i], torch.ones((tr_i.numel(), 1), device=device)], dim=-1)
            X_va = torch.cat([z_all[va_i], torch.ones((va_i.numel(), 1), device=device)], dim=-1)
            XtX = X_tr.T @ X_tr
            Xty = X_tr.T @ y_mc_t[tr_i]
            eye = torch.eye(XtX.shape[0], device=device)
            eye[-1, -1] = 0.0
            best_lam, best_mse, best_w = lam_grid[0], float("inf"), None
            for lam in lam_grid:
                w_sol = torch.linalg.solve(XtX + lam * eye, Xty)
                mse = float(F.mse_loss(X_va @ w_sol, y_mc_t[va_i]).item())
                if mse < best_mse:
                    best_mse, best_lam, best_w = mse, lam, w_sol
            pred_va = X_va @ best_w
            corr_mc = (
                float(torch.corrcoef(torch.stack([pred_va, y_mc_t[va_i]]))[0, 1].item())
                if pred_va.std() > 1e-7
                else 0.0
            )
            X_all = torch.cat([z_all, torch.ones((z_all.shape[0], 1), device=device)], dim=-1)
            w_final = torch.linalg.solve(X_all.T @ X_all + best_lam * eye, X_all.T @ y_mc_t)
            pred_all_np = (X_all @ w_final).detach().cpu().numpy()

            real_note = ""
            corr_real = 0.0
            bias_real = 0.0
            if q_rr_stack is not None and q_rr_sum is not None and mf_rr_t is not None and rr_spans:
                q_rr = q_rr_ens[mi]
                q_rr_other = (q_rr_sum - q_rr) / float(n_ens - 1) if use_double_q else q_rr
                h_rr_t = torch.from_numpy(h_rr_ens[mi]).to(device=device, dtype=torch.float32)
                z_rr = model.meta_mlp[:-1](torch.cat([h_rr_t, mf_rr_t], dim=-1))
                X_rr = torch.cat([z_rr, torch.ones((z_rr.shape[0], 1), device=device)], dim=-1)
                pred_rr = (X_rr @ w_final).detach().cpu().numpy()
                real_vals = []
                for b, _c0, _clen, n0, nlen in rr_spans:
                    j_star = int(np.argmax(q_rr[n0 : n0 + nlen]))
                    real_vals.append(float(q_rr_other[n0 + j_star]) - float(q_rr_other[b + 1]))
                real_y = np.array(real_vals, dtype=np.float32)
                corr_real = (
                    float(np.corrcoef(pred_rr, real_y)[0, 1])
                    if pred_rr.std() > 1e-7 and real_y.std() > 1e-7
                    else 0.0
                )
                bias_real = float(np.mean(pred_rr - real_y))
                real_note = (
                    f" real_rr(y={float(real_y.mean()):+.4f}, pred={float(pred_rr.mean()):+.4f}, "
                    f"bias={bias_real:+.4f}, corr={corr_real:+.4f})"
                )

            guard_note = ""
            if (not np.isfinite(corr_mc)) or corr_mc <= 0.0 or abs(bias_real) > 0.05:
                w_final = torch.zeros_like(w_final)
                pred_all_np = np.zeros_like(pred_all_np)
                guard_note = " [ZEROED: guard]"

            print(
                f"[fit_lb m={mi + 1}/{len(sds)}] dq={int(use_double_q)} lam={best_lam:.2g} val_mse={best_mse:.6f} "
                f"corr_mc={corr_mc:+.4f} pred_mean={float(pred_all_np.mean()):+.4f}"
                f"{real_note}{guard_note}",
                flush=True,
            )
            fit_corrs.append(float(corr_mc))
            chosen_lams.append(float(best_lam))
            rr_corrs.append(float(corr_real))
            rr_biases.append(float(bias_real))
            ens_preds_all.append(pred_all_np)
            ens_cur_adv_all.append(cur_adv_all)
            model.meta_mlp[-1].weight.data[2].copy_(w_final[:-1])
            model.meta_mlp[-1].bias.data[2].copy_(w_final[-1])
            new_sds.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    # Summary diagnostic across ALL decide_upgrade panels (not just rerolled subset).
    rec_pess = float(args.recommended_pess_beta)
    if ens_preds_all:
        pm = np.mean(np.stack(ens_preds_all, axis=0), axis=0)
        ps = np.std(np.stack(ens_preds_all, axis=0), axis=0)
        cm = np.mean(np.stack(ens_cur_adv_all, axis=0), axis=0)
        mts_arr = np.array(fit_mts)
        rus_arr = np.array(fit_rus)
        ws_arr = np.array(fit_waves)
        for pb in (0.0, 0.5, 1.0, 1.5, 2.0):
            rr_win = (pm - pb * ps) > cm
            by_t = {int(t): f"{100.0 * rr_win[mts_arr == t].mean():.1f}%" for t in sorted(set(fit_mts))}
            by_u = {
                int(u): f"{100.0 * rr_win[rus_arr == u].mean():.1f}%"
                for u in sorted(set(fit_rus))
                if u <= 3 and int((rus_arr == u).sum()) >= 10
            }
            by_wb = {
                lbl: f"{100.0 * rr_win[msk].mean():.1f}%"
                for lbl, msk in (
                    ("W1-5", ws_arr <= 5),
                    ("W6-10", (ws_arr >= 6) & (ws_arr <= 10)),
                    ("W11-15", (ws_arr >= 11) & (ws_arr <= 15)),
                    ("W16+", ws_arr >= 16),
                )
                if int(msk.sum()) >= 10
            }
            mark = " <--rec" if abs(pb - rec_pess) < 1e-6 else ""
            print(
                f"[fit_lb] ALL_PANELS pess={pb:.2f}: rr_#1={100.0 * rr_win.mean():.1f}% "
                f"by_t={by_t} by_ru={by_u} by_w={by_wb}{mark}",
                flush=True,
            )
        print(
            f"[fit_lb] summary: double_q={use_double_q} pred={pm.mean():+.4f} std={ps.mean():.4f} cur_adv={cm.mean():+.4f}",
            flush=True,
        )

    out_path = Path(args.out_checkpoint)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(ckpt)
    payload["upgrade_reroll_mode"] = "adv_paid"
    payload["dr_fit_info"] = {
        "method": "local_bellman",
        "double_q": bool(use_double_q),
        "recommended_pess_beta": rec_pess,
        "fitted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "max_recent_runs": int(args.max_recent_runs),
        "used_runs": int(used_runs),
        "pool_panels": int(total_panels),
        "fit_samples": int(len(states_meta)),
        "mc_panels": int(mc_panels),
        "real_rr_eval": int(len(rr_spans)),
        "chosen_lams": chosen_lams,
        "val_corrs": fit_corrs,
        "real_rr_corrs": rr_corrs,
        "real_rr_biases": rr_biases,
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
    print(
        f"[fit_lb] saved local_bellman adv_paid checkpoint -> {out_path} "
        f"(elapsed={time.perf_counter() - t0:.1f}s)",
        flush=True,
    )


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


def _fit_legacy_dr(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (args.device if args.device != "auto" else "cpu")
    )
    catalog = load_catalog()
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
            if corr <= 0.0:
                w_final = torch.zeros_like(w_final)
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
        "method": "dr",
        "recommended_pess_beta": 1.5,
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


def fit_dr_head(args: argparse.Namespace) -> None:
    if str(getattr(args, "mode", "local_bellman")) == "local_bellman":
        _fit_local_bellman(args)
    else:
        _fit_legacy_dr(args)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Calibrate adv_paid upgrade-reroll head (local_bellman or legacy DR)")
    p.add_argument("--mode", choices=["local_bellman", "dr"], default="local_bellman")
    p.add_argument("--base-checkpoint", required=True)
    p.add_argument("--out-checkpoint", required=True)
    p.add_argument("--episodes-dirs", nargs="+", default=["data_rl/replay"])
    p.add_argument("--extra-dirs", nargs="*", default=[])
    p.add_argument("--cache-dir", default="checkpoints_rl/rl_cache")
    p.add_argument("--max-recent-runs", type=int, default=1800)
    p.add_argument("--max-fit-samples", type=int, default=2500)
    p.add_argument("--max-real-rr-eval", type=int, default=1200)
    p.add_argument("--mc-panels", type=int, default=8)
    p.add_argument("--lb-lam-grid", default="0.1,0.3,1,3,10,30,100,300,1000,3000")
    p.add_argument("--recommended-pess-beta", type=float, default=2.0)
    p.add_argument("--no-double-q", dest="double_q", action="store_false")
    p.set_defaults(double_q=True)
    p.add_argument("--pk-scope", choices=["all_act0", "upgrade_only", "upgrade_nonzero_tier"], default="all_act0")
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
