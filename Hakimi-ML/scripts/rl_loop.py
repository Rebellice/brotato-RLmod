"""Warm-Start -> Weaned Online Self-Evolution RL loop orchestrator.

Round 0: collect warm-start Nightmare runs (explore_weapons=True) and train a
         reward-driven BuildRLNet checkpoint.
Round 1..K: collect self-play episodes with PureRLPolicy (wean_alpha=0.0,
         zero Pasha rules), append to replay buffer, and retrain.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

# Prevent PyTorch OpenMP worker threads from busy-spinning between small CPU inferences
# (benchmark: cuts spin CPU from 9.96 cores to 3.46 cores at identical latency).
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brotato_ml.catalog import load_catalog
from brotato_ml.dataset import load_episode_records
from brotato_ml.rl_dataset import _resolve_danger, _first_record
from scripts import fast_count_runs, start_collect, train_rl


def _iter_jsonl(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(directory.rglob("*.jsonl"))


def _is_complete_matching(path: Path, danger: int) -> bool:
    return fast_count_runs.is_complete_matching_fast(path, danger)


def count_completed_matching(
    replay_dir: Path, danger: int, *, limit: int | None = None
) -> int:
    return fast_count_runs.count_completed_fast(replay_dir, danger, limit=limit)


def seed_replay_buffer(
    replay_dir: Path,
    seed_dirs: Sequence[str | Path],
    danger: int,
) -> int:
    replay_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for seed in seed_dirs or []:
        seed_path = Path(seed)
        if not seed_path.exists():
            continue
        for path in _iter_jsonl(seed_path):
            if not _is_complete_matching(path, danger):
                continue
            target = replay_dir / path.name
            if target.exists():
                continue
            shutil.copy2(path, target)
            copied += 1
    return copied


def _collect_argv(
    *,
    replay_dir: Path,
    port: int,
    time_scale: float,
    danger: int,
    mode: str,
    max_runs: int,
    temperature: float,
    epsilon: float,
    checkpoint: str | None,
    wean_alpha: float,
    explore_weapons: bool,
    exe: str | None,
    workers: int,
    no_windowed: bool,
    mods_path: str | None,
    with_audio: bool,
    headless_render: bool,
    watchdog_sec: float,
    launch_steam: bool,
) -> list[str]:
    argv = [
        "--port",
        str(port),
        "--time-scale",
        str(time_scale),
        "--danger",
        str(danger),
        "--mode",
        mode,
        "--temperature",
        str(temperature),
        "--epsilon",
        str(epsilon),
        "--wean-alpha",
        str(wean_alpha),
        "--max-runs",
        str(max_runs),
        "--data-dir",
        str(replay_dir),
    ]
    if checkpoint:
        argv.extend(["--checkpoint", str(checkpoint)])
    if explore_weapons:
        argv.append("--explore-weapons")
    if exe:
        argv.extend(["--exe", str(exe), "--workers", str(max(1, workers))])
        if no_windowed:
            argv.append("--no-windowed")
        if mods_path:
            argv.extend(["--mods-path", str(mods_path)])
        if with_audio:
            argv.append("--with-audio")
    if headless_render:
        argv.append("--fast-headless")
    if launch_steam:
        argv.append("--launch-steam")
    if watchdog_sec > 0.0:
        argv.extend(["--watchdog-sec", str(watchdog_sec)])
    return argv


def _run_collect(**kwargs: Any) -> None:
    argv = _collect_argv(**kwargs)
    print(f"[rl_loop] collect: python scripts/start_collect.py {' '.join(argv)}", flush=True)
    start_collect.main(argv)


def _scan_round_replay_metrics(replay_dir: Path, since_ts: float) -> dict[str, Any]:
    """Compute per-round behavior & outcome metrics strictly from newly finished replay files."""
    runs = 0
    wins = 0
    waves: list[int] = []
    sh_buy = 0
    sh_rr = 0
    sh_lk = 0
    sh_go = 0
    all_locked_rr = 0
    rr_spend = 0.0
    buy_spend = 0.0
    gold_in = 0.0
    up_pick = 0
    up_rr = 0
    if replay_dir.exists():
        for path in replay_dir.rglob("*.jsonl"):
            try:
                if path.stat().st_mtime < since_ts:
                    continue
                with path.open("r", encoding="utf-8", errors="replace") as fh:
                    max_w = 0
                    ended = False
                    won = False
                    f_buy = f_rr = f_lk = f_go = f_all_lk_rr = 0
                    f_up_pick = f_up_rr = 0
                    f_rr_spend = f_buy_spend = f_gold_in = 0.0
                    for raw_line in fh:
                        s = raw_line.strip()
                        if not s:
                            continue
                        try:
                            d = json.loads(s)
                        except Exception:
                            continue
                        ev = d.get("event") or d.get("type") or ""
                        if ev == "wave_end":
                            w = int(d.get("wave") or 0)
                            if w > max_w:
                                max_w = w
                            f_gold_in += float(d.get("gold_earned") or 0.0)
                        elif ev == "run_end":
                            ended = True
                            w = int(d.get("final_wave") or d.get("wave") or max_w)
                            if w > max_w:
                                max_w = w
                            if d.get("won") or str(d.get("result", "")).lower() in ("win", "victory"):
                                won = True
                        elif ev == "decide_shop":
                            a = str(d.get("action") or "")
                            req = d.get("request") if isinstance(d.get("request"), Mapping) else {}
                            idx = d.get("index", -1)
                            offers = [o for o in (req.get("offers") or []) if isinstance(o, Mapping)]
                            if a == "buy":
                                f_buy += 1
                                for o in offers:
                                    if o.get("index") == idx:
                                        f_buy_spend += float(o.get("price") or 0.0)
                                        break
                            elif a == "reroll":
                                f_rr += 1
                                f_rr_spend += float(req.get("reroll_price") or 0.0)
                                # A true dead reroll only occurs when ALL physical shop slots
                                # (4 in vanilla Brotato) are locked with zero empty bought slots
                                # left to refill. base_shop.gd's `unlocked_slots` only counts
                                # `active_count - locked_count` (excluding bought empty slots),
                                # so `unlocked_slots == 0` false-positives on legal refill rerolls.
                                t_slots = req.get("total_slots")
                                l_count = req.get("locked_count")
                                if (
                                    t_slots is not None
                                    and l_count is not None
                                    and int(t_slots) > 0
                                ):
                                    if int(l_count) >= int(t_slots):
                                        f_all_lk_rr += 1
                                elif len(offers) >= 4 and all(
                                    bool(o.get("locked", False)) for o in offers
                                ):
                                    f_all_lk_rr += 1
                            elif a == "lock":
                                f_lk += 1
                            elif a == "go":
                                f_go += 1
                        elif ev == "decide_upgrade":
                            if str(d.get("action") or "") == "reroll":
                                f_up_rr += 1
                            else:
                                f_up_pick += 1
                    if ended:
                        runs += 1
                        if won:
                            wins += 1
                        waves.append(max_w)
                        sh_buy += f_buy
                        sh_rr += f_rr
                        sh_lk += f_lk
                        sh_go += f_go
                        all_locked_rr += f_all_lk_rr
                        up_pick += f_up_pick
                        up_rr += f_up_rr
                        rr_spend += f_rr_spend
                        buy_spend += f_buy_spend
                        gold_in += f_gold_in
            except OSError:
                continue
    tot_sh = max(1, sh_buy + sh_rr + sh_lk + sh_go)
    tot_up = max(1, up_pick + up_rr)
    g_den = max(1.0, gold_in)
    return {
        "round_runs": int(runs),
        "round_wins": int(wins),
        "round_avg_wave": round(sum(waves) / len(waves), 2) if waves else 0.0,
        "shop_buy_pct": round(100.0 * sh_buy / tot_sh, 1),
        "shop_rr_pct": round(100.0 * sh_rr / tot_sh, 1),
        "shop_lk_pct": round(100.0 * sh_lk / tot_sh, 1),
        "shop_go_pct": round(100.0 * sh_go / tot_sh, 1),
        "rr_spend_pct": round(100.0 * rr_spend / g_den, 1) if gold_in > 0 else 0.0,
        "buy_spend_pct": round(100.0 * buy_spend / g_den, 1) if gold_in > 0 else 0.0,
        "upgrade_rr_pct": round(100.0 * up_rr / tot_up, 1) if (up_pick + up_rr) > 0 else 0.0,
        "all_locked_rr": int(all_locked_rr),
    }


def _round_record(
    round_idx: int,
    mode: str,
    summary: Mapping[str, Any],
    *,
    temperature: float = 0.0,
    epsilon: float = 0.0,
    round_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    stats = summary.get("dataset_stats", {}) if isinstance(summary, Mapping) else {}
    history = summary.get("history", []) if isinstance(summary, Mapping) else []
    ens_n = int(summary.get("ensemble_size", 1)) if isinstance(summary, Mapping) else 1
    m_epochs = summary.get("member_best_epochs") if isinstance(summary, Mapping) else None
    if isinstance(m_epochs, list) and m_epochs:
        ep0_cnt = sum(1 for e in m_epochs if int(e) == 0)
        ens_n = len(m_epochs)
    else:
        ep0_cnt = int(summary.get("best_ep0_count", 1 if int(summary.get("best_epoch", 0)) == 0 else 0)) if isinstance(summary, Mapping) else 0
    rec: dict[str, Any] = {
        "round": int(round_idx),
        "mode": str(mode),
        "temperature": float(temperature),
        "epsilon": float(epsilon),
        "runs": int(stats.get("runs", 0)),
        "wins": int(stats.get("wins", 0)),
        "avg_wave": float(stats.get("avg_wave", 0.0)),
        "pool_avg_wave": float(stats.get("avg_wave", 0.0)),
        "median_wave": float(stats.get("median_wave", 0.0)),
        "max_wave": int(stats.get("max_wave", 0)),
        "avg_return": float(stats.get("avg_total_return", 0.0)),
        "unique_weapons": int(stats.get("unique_starting_weapons", 0)),
        "starting_weapons": list(stats.get("starting_weapons", [])),
        "per_char": dict(stats.get("per_char", {})),
        "transitions": int(stats.get("transitions", 0)),
        "val_loss": float(summary.get("best_val_loss", 0.0)),
        "val_v_loss": float(summary.get("best_val_v_loss", 0.0)),
        "val_q_loss": float(summary.get("best_val_q_loss", 0.0)),
        "best_epoch": int(summary.get("best_epoch", 0)),
        "best_ep0": f"{ep0_cnt}/{max(1, ens_n)}",
        "epochs": int(summary.get("epochs", len(history))),
    }
    if isinstance(round_metrics, Mapping):
        rec.update(dict(round_metrics))
    return rec


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Warm-Start -> Weaned Pure-RL self-play loop for Hakimi-ML"
    )
    parser.add_argument("--replay-dir", dest="replay_dir", default="data_rl/replay")
    parser.add_argument("--seed-dirs", dest="seed_dirs", nargs="*", default=[])
    parser.add_argument("--out-dir", dest="out_dir", default="checkpoints_rl")
    parser.add_argument(
        "--init-checkpoint",
        dest="init_checkpoint",
        default=None,
        help="Optional pretrained checkpoint to warm-start initial training when out-dir has no best checkpoint yet",
    )
    parser.add_argument("--danger", type=int, default=6)
    parser.add_argument("--warmstart-target", dest="warmstart_target", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--runs-per-round", dest="runs_per_round", type=int, default=4)
    parser.add_argument("--warmstart-epochs", dest="warmstart_epochs", type=int, default=20)
    parser.add_argument("--round-epochs", dest="round_epochs", type=int, default=15)
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmstart-lr-scale", dest="warmstart_lr_scale", type=float, default=0.10)
    parser.add_argument(
        "--mono-weight",
        dest="mono_weight",
        type=float,
        default=0.5,
        help="Weight for train-only counterfactual monotonicity hinge loss passed to train_rl.py",
    )
    parser.add_argument("--weight-decay", dest="weight_decay", type=float, default=1e-2)
    parser.add_argument("--tau", type=float, default=0.70)
    parser.add_argument("--gamma", type=float, default=0.96)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--d-model", dest="d_model", type=int, default=64)
    parser.add_argument("--n-layers", dest="n_layers", type=int, default=1)
    parser.add_argument("--n-heads", dest="n_heads", type=int, default=4)
    parser.add_argument("--ensemble-size", dest="ensemble_size", type=int, default=1)
    parser.add_argument("--ucb-beta", dest="ucb_beta", type=float, default=0.0)
    parser.add_argument(
        "--disable-upgrade-reroll",
        dest="disable_upgrade_reroll",
        action="store_true",
        help="Suppress upgrade-panel rerolls (empirical 56.3%% vs 36.6-43.5%% win rate on current Q)",
    )
    parser.add_argument("--policy-device", dest="policy_device", default="auto")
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
    )
    parser.add_argument("--async-pipeline", dest="async_pipeline", action="store_true")
    parser.add_argument("--train-on-start", dest="train_on_start", action="store_true")
    parser.add_argument(
        "--train-max-recent-runs",
        dest="train_max_recent_runs",
        type=int,
        default=0,
        help="Optional sliding replay window passed to train_rl.py --max-recent-runs (0 = all)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--temp-start", dest="temp_start", type=float, default=0.20)
    parser.add_argument("--temp-end", dest="temp_end", type=float, default=0.04)
    parser.add_argument("--eps-start", dest="eps_start", type=float, default=0.15)
    parser.add_argument("--eps-end", dest="eps_end", type=float, default=0.02)
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--time-scale", dest="time_scale", type=float, default=4.0)
    parser.add_argument("--exe", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--no-windowed", dest="no_windowed", action="store_true")
    parser.add_argument("--mods-path", dest="mods_path", default=None)
    parser.add_argument("--with-audio", dest="with_audio", action="store_true")
    parser.add_argument("--fast-headless", dest="headless_render", action="store_true")
    parser.add_argument("--normal-prio", dest="normal_prio", action="store_true")
    parser.add_argument("--no-pin-cores", dest="no_pin_cores", action="store_true")
    parser.add_argument("--watchdog-sec", dest="watchdog_sec", type=float, default=0.0)
    parser.add_argument("--keep-snapshots", dest="keep_snapshots", type=int, default=40)
    parser.add_argument(
        "--auto-dr-recent-runs",
        dest="auto_dr_recent_runs",
        type=int,
        default=1800,
        help="Automatically run fit_upgrade_reroll_dr.py after each training round using the newest N runs (0 = disable)",
    )
    parser.add_argument("--launch-steam", dest="launch_steam", action="store_true")
    return parser


def _save_round_snapshot(
    ckpt_path: Path,
    out_dir: Path,
    session_tag: str,
    round_idx: int,
    keep_snapshots: int = 40,
) -> Path | None:
    """Save an immutable per-round checkpoint snapshot and prune oldest past keep_snapshots."""
    if keep_snapshots <= 0 or not ckpt_path.exists():
        return None
    snap_dir = out_dir / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap_path = snap_dir / f"rl_agent_{session_tag}_r{int(round_idx):03d}.pt"
    tmp_path = snap_dir / f".{snap_path.name}.{os.getpid()}.tmp"
    shutil.copy2(ckpt_path, tmp_path)
    os.replace(tmp_path, snap_path)
    snaps = sorted(
        snap_dir.glob("rl_agent_*.pt"),
        key=lambda p: (p.stat().st_mtime, p.name),
    )
    excess = len(snaps) - int(keep_snapshots)
    for old in snaps[: max(0, excess)]:
        try:
            old.unlink()
        except OSError:
            pass
    return snap_path


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for _attempt in range(4):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    os.replace(tmp, path)


def _train_argv(
    args: argparse.Namespace,
    replay_dir: Path,
    out_dir: Path,
    epochs: int,
    init_checkpoint: str | None,
    *,
    seed_override: int | None = None,
) -> list[str]:
    seed_val = int(args.seed if seed_override is None else seed_override)
    argv = [
        "--episodes-dirs",
        str(replay_dir),
        "--out-dir",
        str(out_dir),
        "--target-danger",
        str(int(args.danger)),
        "--epochs",
        str(max(1, int(epochs))),
        "--batch-size",
        str(int(args.batch_size)),
        "--lr",
        str(float(args.lr)),
        "--weight-decay",
        str(float(args.weight_decay)),
        "--tau",
        str(float(args.tau)),
        "--gamma",
        str(float(args.gamma)),
        "--dropout",
        str(float(args.dropout)),
        "--d-model",
        str(int(args.d_model)),
        "--n-layers",
        str(max(1, int(getattr(args, "n_layers", 1)))),
        "--n-heads",
        str(max(1, int(getattr(args, "n_heads", 4)))),
        "--ensemble-size",
        str(max(1, int(getattr(args, "ensemble_size", 1)))),
        "--seed",
        str(seed_val),
        "--patience",
        str(int(getattr(args, "patience", 6))),
        "--warmstart-lr-scale",
        str(float(getattr(args, "warmstart_lr_scale", 0.10))),
        "--mono-weight",
        str(float(getattr(args, "mono_weight", 0.5))),
        "--device",
        str(args.device),
    ]
    gpu_res = getattr(args, "gpu_resident", None)
    if gpu_res is True:
        argv.append("--gpu-resident")
    elif gpu_res is False:
        argv.append("--no-gpu-resident")
    argv.extend(["--amp", str(getattr(args, "amp", "auto"))])
    max_recent = int(getattr(args, "train_max_recent_runs", 0))
    if max_recent > 0:
        argv.extend(["--max-recent-runs", str(max_recent)])
    if init_checkpoint:
        argv.extend(["--init-checkpoint", str(init_checkpoint)])
    return argv


def _dr_argv(
    args: argparse.Namespace,
    ckpt_path: Path,
    replay_dir: Path,
    out_dir: Path,
) -> list[str]:
    return [
        "--mode",
        "local_bellman",
        "--base-checkpoint",
        str(ckpt_path),
        "--out-checkpoint",
        str(ckpt_path),
        "--episodes-dirs",
        str(replay_dir),
        "--cache-dir",
        str(out_dir / "rl_cache"),
        "--max-recent-runs",
        str(int(getattr(args, "auto_dr_recent_runs", 1200))),
        "--recommended-pess-beta",
        "2.0",
        "--target-danger",
        str(int(args.danger)),
        "--gamma",
        str(float(args.gamma)),
        "--device",
        str(args.device),
    ]


def _maybe_run_dr_calibration_sync(
    args: argparse.Namespace,
    ckpt_path: Path,
    replay_dir: Path,
    out_dir: Path,
) -> None:
    dr_runs = int(getattr(args, "auto_dr_recent_runs", 1800))
    if dr_runs <= 0 or (not ckpt_path.exists()):
        return
    try:
        from scripts import fit_upgrade_reroll_dr

        dr_args = fit_upgrade_reroll_dr.build_arg_parser().parse_args(
            _dr_argv(args, ckpt_path, replay_dir, out_dir)
        )
        fit_upgrade_reroll_dr.fit_dr_head(dr_args)
    except Exception as exc:
        print(f"[rl_loop] WARNING: auto DR calibration skipped: {exc}", flush=True)


async def _run_dr_calibration_subprocess(
    argv: list[str],
    label: str,
    proc_holder: list[Any] | None = None,
) -> tuple[int, float]:
    t0 = time.perf_counter()
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "fit_upgrade_reroll_dr.py"), *argv]
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    env.setdefault("KMP_BLOCKTIME", "0")
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(ROOT),
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    if proc_holder is not None:
        proc_holder[:] = [proc]
    try:
        assert proc.stdout is not None
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if line:
                try:
                    print(f"[{label}] {line}", flush=True)
                except UnicodeEncodeError:
                    enc = sys.stdout.encoding or "utf-8"
                    safe = line.encode(enc, errors="replace").decode(enc, errors="replace")
                    print(f"[{label}] {safe}", flush=True)
        rc = await proc.wait()
        return int(rc), time.perf_counter() - t0
    finally:
        if proc.returncode is None:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if proc_holder is not None:
            proc_holder.clear()


def _train_once(
    args: argparse.Namespace,
    replay_dir: Path,
    out_dir: Path,
    epochs: int,
    init_checkpoint: str | None,
) -> dict[str, Any]:
    argv = _train_argv(args, replay_dir, out_dir, epochs, init_checkpoint)
    train_rl.main(argv)
    _maybe_run_dr_calibration_sync(args, out_dir / "rl_agent_best.pt", replay_dir, out_dir)
    summary_path = out_dir / "rl_train_summary.json"
    return json.loads(summary_path.read_text(encoding="utf-8"))


async def _spawn_train_subprocess(
    argv: list[str],
    label: str,
    proc_holder: list[Any] | None = None,
    *,
    script_name: str = "train_rl.py",
) -> tuple[int, float]:
    t0 = time.perf_counter()
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / script_name), *argv]
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    env.setdefault("KMP_BLOCKTIME", "0")
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(ROOT),
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    if proc_holder is not None:
        proc_holder[:] = [proc]
    try:
        assert proc.stdout is not None
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if line:
                try:
                    print(f"[{label}] {line}", flush=True)
                except UnicodeEncodeError:
                    enc = sys.stdout.encoding or "utf-8"
                    safe = line.encode(enc, errors="replace").decode(enc, errors="replace")
                    print(f"[{label}] {safe}", flush=True)
        rc = await proc.wait()
        return int(rc), time.perf_counter() - t0
    finally:
        if proc.returncode is None:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if proc_holder is not None:
            proc_holder.clear()


def _ckpt_is_healthy(ckpt_path: Path, *, max_abs: float = 1e3) -> tuple[bool, str]:
    """Verify a saved checkpoint has finite bounded weights and sane val_loss."""
    try:
        import math
        import torch

        if not ckpt_path.exists():
            return False, "missing file"
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if not isinstance(ckpt, Mapping):
            return False, "not a mapping"
        vl = ckpt.get("val_loss")
        if vl is not None:
            fv = float(vl)
            if (not math.isfinite(fv)) or fv <= 1e-4:
                return False, f"invalid val_loss={fv}"
        sds: list[Mapping[str, Any]] = []
        ens = ckpt.get("ensemble_state_dicts")
        if isinstance(ens, list) and ens:
            sds = [s for s in ens if isinstance(s, Mapping)]
        elif isinstance(ckpt.get("model_state_dict"), Mapping):
            sds = [ckpt["model_state_dict"]]
        if not sds:
            return False, "no state_dict"
        for mi, sd in enumerate(sds):
            for name, val in sd.items():
                if isinstance(val, torch.Tensor) and val.is_floating_point():
                    if not bool(torch.isfinite(val).all().item()):
                        return False, f"m={mi} non-finite {name}"
                    if val.numel() > 0:
                        mx = float(val.abs().max().item())
                        if (not math.isfinite(mx)) or mx >= max_abs:
                            return False, f"m={mi} extreme {name}={mx:.3e}"
        return True, "ok"
    except Exception as exc:
        return False, f"load error: {exc}"


def _ckpt_arch_mismatch(ckpt_path: Path, args: argparse.Namespace) -> bool:
    try:
        import torch

        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if not isinstance(ckpt, Mapping):
            return True
        kw = ckpt.get("model_kwargs")
        if not isinstance(kw, Mapping):
            return True
        if int(kw.get("d_model", -1)) != int(args.d_model):
            return True
        if int(kw.get("n_layers", -1)) != max(1, int(getattr(args, "n_layers", 1))):
            return True
        if int(kw.get("n_heads", -1)) != max(1, int(getattr(args, "n_heads", 4))):
            return True
        from brotato_ml.models.rl_agent_net import META_FEAT_DIM

        if int(kw.get("meta_feat_dim", 8)) != int(META_FEAT_DIM):
            return True
        if str(ckpt.get("upgrade_reroll_mode", "abs_q")) != "adv_paid":
            return True
        ens_list = ckpt.get("ensemble_state_dicts")
        cur_ens = len(ens_list) if isinstance(ens_list, list) else 1
        if cur_ens != max(1, int(getattr(args, "ensemble_size", 1))):
            return True
        return False
    except Exception:
        return True


def _schedule_for_round(args: argparse.Namespace, round_idx: int, rounds: int) -> tuple[float, float, float]:
    frac = (round_idx - 1) / max(1, rounds - 1) if rounds > 1 else 0.0
    temp = float(args.temp_start) + (float(args.temp_end) - float(args.temp_start)) * frac
    eps = float(args.eps_start) + (float(args.eps_end) - float(args.eps_start)) * frac
    base_ucb = float(getattr(args, "ucb_beta", 0.0))
    ucb = base_ucb * (1.0 - 0.75 * frac)
    return temp, eps, ucb


async def _run_async_pipeline(
    args: argparse.Namespace,
    *,
    initial_history: list[dict[str, Any]] | None = None,
    skip_warmstart_prep: bool = False,
) -> list[dict[str, Any]]:
    from brotato_ml.server import HakimiMLServer

    replay_dir = Path(args.replay_dir)
    if not replay_dir.is_absolute():
        replay_dir = (ROOT / replay_dir).resolve()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (ROOT / out_dir).resolve()
    replay_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = list(initial_history) if initial_history else []
    history_path = out_dir / "rl_history.json"
    best_ckpt = out_dir / "rl_agent_best.pt"
    latest_ckpt = out_dir / "rl_agent_latest.pt"
    summary_path = out_dir / "rl_train_summary.json"
    session_tag = time.strftime("%Y%m%d_%H%M%S")
    keep_snapshots = int(getattr(args, "keep_snapshots", 40))
    rounds = max(0, int(args.rounds))

    # Defensive fallback if called directly without run_async_loop() when warm-start is actually needed.
    if not skip_warmstart_prep:
        completed_direct = count_completed_matching(replay_dir, int(args.danger))
        if (not best_ckpt.exists()) or completed_direct < int(args.warmstart_target):
            raise RuntimeError(
                "_run_async_pipeline must be called via run_async_loop() so warm-start "
                "collection runs outside the active asyncio event loop."
            )

    run_initial_gpu_train = False
    if best_ckpt.exists():
        arch_mismatch = _ckpt_arch_mismatch(best_ckpt, args)
        run_initial_gpu_train = (
            (not history) and bool(getattr(args, "train_on_start", False))
        ) or arch_mismatch
        if arch_mismatch:
            print(
                "[async_rl] existing checkpoint differs from target ensemble/arch; "
                "actors will start immediately with current weights while GPU upgrades model in parallel",
                flush=True,
            )

    policy_dev_arg = str(getattr(args, "policy_device", "auto") or "auto").strip().lower()
    policy_device = "cpu" if policy_dev_arg == "auto" else policy_dev_arg

    orig_cfg = start_collect._read_cfg()
    active_cfg = dict(orig_cfg)
    active_cfg.update(
        {
            "enabled": True,
            "port": int(args.port),
            "time_scale": float(args.time_scale),
            "autoloop": True,
            "collect_combat": False,
            "headless_render": bool(args.headless_render),
            "mode": "rl_collect",
            "prior_blend": 0.20,
            "wean_alpha": 0.0,
            "target_danger": int(args.danger),
        }
    )
    use_isolated = bool(args.exe) and (
        bool(args.headless_render) or int(args.workers) >= 3
    )
    start_collect._write_cfg(start_collect.RUNTIME_CFG, active_cfg)
    if (not use_isolated) and start_collect.USER_CFG.parent.exists():
        start_collect._write_cfg(start_collect.USER_CFG, active_cfg)

    init_temp, init_eps, init_ucb = _schedule_for_round(args, 1, max(1, rounds))
    completed_runs = 0
    window_runs: list[dict[str, Any]] = []
    window_start_ts = time.time()
    run_event = asyncio.Event()

    def _on_run_end(info: Mapping[str, Any]) -> None:
        nonlocal completed_runs
        completed_runs += 1
        window_runs.append(dict(info) if isinstance(info, Mapping) else {})
        run_event.set()

    server = HakimiMLServer(
        host="127.0.0.1",
        port=int(args.port),
        mode="rl_collect",
        time_scale=float(args.time_scale),
        target_chars=["character_well_rounded", "character_brawler", "character_mage"],
        target_danger=int(args.danger),
        epsilon=init_eps,
        temperature=init_temp,
        collect_combat=False,
        autoloop=True,
        max_waves=0,
        max_runs=0,
        checkpoint=str(best_ckpt if best_ckpt.exists() else latest_ckpt),
        prior_blend=0.20,
        wean_alpha=0.0,
        explore_weapons=False,
        headless_render=bool(args.headless_render),
        drain_active=(bool(args.exe) and int(args.workers) >= 2),
        drain_timeout_sec=240.0,
        drain_min_wave=3,
        policy_device=policy_device,
        ucb_beta=init_ucb,
        allow_upgrade_reroll=not bool(getattr(args, "disable_upgrade_reroll", False)),
        on_run_end=_on_run_end,
        data_dir=replay_dir,
    )

    workers_procs: list[Any] = []
    worker_appdatas: list[Path | None] = []
    spawn_worker = None
    restart_workers = None
    watchdog_sec = float(args.watchdog_sec) if (args.launch_steam or args.exe) else 0.0

    if args.exe:
        exe = str(args.exe)
        no_windowed = bool(args.no_windowed)
        mods_path = args.mods_path
        with_audio = bool(args.with_audio)
        headless_render = bool(args.headless_render)
        num_workers = max(1, int(args.workers))
        stagger_sec = 1.0 if use_isolated else 2.5

        def spawn_worker(worker_idx: int = 0):
            w_appdata = None
            if use_isolated:
                w_appdata = start_collect._prepare_worker_appdata(worker_idx, active_cfg)
            else:
                start_collect._ensure_mod_active("Hakimi-AutoCombat")
            if len(worker_appdatas) > worker_idx:
                worker_appdatas[worker_idx] = w_appdata
            return start_collect._launch_brotato_exe(
                exe,
                no_windowed,
                mods_path=mods_path,
                with_audio=with_audio,
                headless_render=headless_render,
                worker_index=worker_idx,
                worker_appdata=w_appdata,
                normal_prio=bool(getattr(args, "normal_prio", False)),
                pin_cores=bool(headless_render and not getattr(args, "no_pin_cores", False) and num_workers >= 2),
            )

        def restart_workers():
            start_collect._terminate_workers(workers_procs)
            n = len(workers_procs)
            for idx in range(n):
                workers_procs[idx] = spawn_worker(idx)
                if idx < n - 1:
                    time.sleep(stagger_sec)

        print(
            f"[async_rl] Launching {num_workers} persistent CPU Brotato worker(s) "
            f"(policy_device={policy_device}, ensemble={max(1, int(getattr(args, 'ensemble_size', 1)))}, "
            f"d_model={int(args.d_model)}, n_layers={max(1, int(getattr(args, 'n_layers', 1)))})...",
            flush=True,
        )
        worker_appdatas = [None] * num_workers
        for idx in range(num_workers):
            workers_procs.append(spawn_worker(idx))
            if idx < num_workers - 1:
                time.sleep(stagger_sec)
    elif args.launch_steam:
        start_collect._launch_brotato_via_steam()

    active_learner_proc: list[Any] = []
    runs_per_round = max(1, int(args.runs_per_round))

    async def _run_gpu_round(round_idx: int, mode_label: str, epochs: int, temp: float, eps: float, ucb: float) -> bool:
        init_ckpt = str(best_ckpt if best_ckpt.exists() else latest_ckpt)
        prev_good_bak = out_dir / ".rl_agent_prev_good.pt"
        if best_ckpt.exists():
            try:
                shutil.copy2(best_ckpt, prev_good_bak)
            except OSError:
                pass
        argv = _train_argv(
            args,
            replay_dir,
            out_dir,
            epochs,
            init_ckpt,
            seed_override=int(args.seed) + round_idx * 97,
        )
        nonlocal window_start_ts
        runs_before = completed_runs
        print(
            f"[async_rl] round {round_idx}/{rounds} GPU trainer started in background "
            f"while CPU actors keep running (completed_runs={runs_before})",
            flush=True,
        )
        rc, dt = await _spawn_train_subprocess(argv, f"gpu r={round_idx}", active_learner_proc, script_name="train_rl.py")
        if rc != 0:
            print(f"[async_rl] WARNING: GPU trainer round {round_idx} exited with code {rc} after {dt:.1f}s; keeping previous good checkpoint", flush=True)
            if prev_good_bak.exists():
                try:
                    os.replace(prev_good_bak, best_ckpt)
                except OSError:
                    pass
            return False
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        reload_target = best_ckpt if best_ckpt.exists() else latest_ckpt
        ok_ckpt, ckpt_reason = _ckpt_is_healthy(reload_target)
        if not ok_ckpt:
            print(
                f"[async_rl] CRITICAL: round {round_idx} checkpoint rejected ({ckpt_reason}); "
                "restoring previous good checkpoint and skipping hot-reload",
                flush=True,
            )
            if prev_good_bak.exists():
                try:
                    os.replace(prev_good_bak, best_ckpt)
                except OSError:
                    pass
            return False
        # Snapshot scan_ts BEFORE scanning so runs completing during scan are not skipped next round.
        scan_ts = time.time()
        rm = await asyncio.to_thread(_scan_round_replay_metrics, replay_dir, window_start_ts)
        if rm["round_runs"] == 0 and window_runs:
            w_vals = [int(r.get("final_wave", r.get("wave", 0)) or 0) for r in window_runs]
            rm["round_runs"] = len(window_runs)
            rm["round_wins"] = sum(1 for r in window_runs if r.get("won"))
            rm["round_avg_wave"] = round(sum(w_vals) / len(w_vals), 2)
        window_runs.clear()
        window_start_ts = scan_ts
        rec = _round_record(
            round_idx,
            mode_label,
            summary,
            temperature=temp,
            epsilon=eps,
            round_metrics=rm,
        )
        history.append(rec)
        _atomic_write_json(history_path, history)
        dr_runs = int(getattr(args, "auto_dr_recent_runs", 1800))
        if (not bool(getattr(args, "disable_upgrade_reroll", False))) and dr_runs > 0 and reload_target.exists():
            dr_rc, dr_dt = await _run_dr_calibration_subprocess(
                _dr_argv(args, reload_target, replay_dir, out_dir),
                f"dr r={round_idx}",
                active_learner_proc,
            )
            if dr_rc != 0:
                print(
                    f"[async_rl] WARNING: auto DR calibration round {round_idx} exited with code {dr_rc} "
                    f"after {dr_dt:.1f}s; skipping DR overwrite and checking base checkpoint health",
                    flush=True,
                )
            ok_dr, dr_reason = _ckpt_is_healthy(reload_target)
            if not ok_dr:
                print(
                    f"[async_rl] CRITICAL: post-DR checkpoint corrupted ({dr_reason}); "
                    "restoring previous good checkpoint and skipping hot-reload",
                    flush=True,
                )
                if prev_good_bak.exists():
                    try:
                        os.replace(prev_good_bak, best_ckpt)
                    except OSError:
                        pass
                return False
        if prev_good_bak.exists():
            try:
                prev_good_bak.unlink()
            except OSError:
                pass
        snap_path = _save_round_snapshot(
            reload_target, out_dir, session_tag, round_idx, keep_snapshots
        )
        info = server.hot_reload_policy(
            reload_target,
            temperature=temp,
            epsilon=eps,
            ucb_beta=ucb,
        )
        runs_during = completed_runs - runs_before
        snap_note = f" snap={snap_path.name}" if snap_path is not None else ""
        print(
            f"[async_rl] HOT-RELOADED round {round_idx}/{rounds}: "
            f"ensemble={info.get('ensemble_size')} d_model={info.get('d_model')} "
            f"round_avg_w={rec['round_avg_wave']:.2f} (n={rec['round_runs']}, wins={rec['round_wins']}) "
            f"pool_avg_w={rec['pool_avg_wave']:.2f} "
            f"shop(buy={rec['shop_buy_pct']:.1f}%, rr={rec['shop_rr_pct']:.1f}%, go={rec['shop_go_pct']:.1f}%, "
            f"rr_g={rec['rr_spend_pct']:.1f}%, buy_g={rec['buy_spend_pct']:.1f}%) "
            f"up_rr={rec['upgrade_rr_pct']:.1f}% all_lk_rr={rec['all_locked_rr']} "
            f"best_ep0={rec['best_ep0']} val_loss={rec['val_loss']:.4f} "
            f"gpu_sec={dt:.1f}s new_runs_during_gpu={runs_during} total_new_runs={completed_runs}{snap_note}",
            flush=True,
        )
        return True

    async def _learner_supervisor() -> None:
        runs_at_last_train = 0
        consecutive_failures = 0
        if run_initial_gpu_train:
            t0, e0, u0 = _schedule_for_round(args, 1, max(1, rounds))
            ok = await _run_gpu_round(0, "warmstart_async", int(args.warmstart_epochs), t0, e0, u0)
            if not ok:
                consecutive_failures += 1

        for r in range(1, rounds + 1):
            temp, eps, ucb = _schedule_for_round(args, r, rounds)
            while completed_runs - runs_at_last_train < runs_per_round:
                run_event.clear()
                if completed_runs - runs_at_last_train >= runs_per_round:
                    break
                await run_event.wait()
            runs_at_last_train = completed_runs
            ok = await _run_gpu_round(r, "pure_rl_async", int(args.round_epochs), temp, eps, ucb)
            if ok:
                consecutive_failures = 0
            else:
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    print("[async_rl] 3 consecutive GPU trainer failures; stopping cleanly", flush=True)
                    break

        server.request_graceful_stop()

    server_task = asyncio.create_task(server.serve_forever())
    watchdog_task = None
    if watchdog_sec > 0.0 or workers_procs:
        watchdog_task = asyncio.create_task(
            start_collect._watchdog_loop(
                server,
                watchdog_sec,
                workers_procs=workers_procs if args.exe else None,
                spawn_worker=spawn_worker,
                restart_workers=restart_workers,
            )
        )
    learner_task = asyncio.create_task(_learner_supervisor())

    try:
        await asyncio.gather(server_task, learner_task)
    finally:
        if active_learner_proc:
            proc = active_learner_proc[0]
            if proc.returncode is None:
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        for t in (learner_task, watchdog_task):
            if t is not None and not t.done():
                t.cancel()
        await asyncio.gather(
            *[t for t in (learner_task, watchdog_task) if t is not None],
            return_exceptions=True,
        )
        if not server_task.done():
            server_task.cancel()
            await asyncio.gather(server_task, return_exceptions=True)
        if workers_procs:
            print(f"[async_rl] Terminating {len(workers_procs)} Brotato worker(s)...", flush=True)
            start_collect._terminate_workers(workers_procs)
            workers_procs.clear()
        orig_cfg["enabled"] = False
        start_collect._write_cfg(start_collect.RUNTIME_CFG, orig_cfg)
        if start_collect.USER_CFG.exists():
            start_collect.USER_CFG.unlink()
        for w_appdata in worker_appdatas:
            if w_appdata is not None:
                w_cfg = Path(w_appdata) / "Brotato" / "hakimi_ml.json"
                if w_cfg.exists():
                    w_cfg.unlink()
        print("[async_rl] Restored runtime_config.json enabled=false and cleaned worker configs", flush=True)

    return history


def run_async_loop(args: argparse.Namespace) -> list[dict[str, Any]]:
    replay_dir = Path(args.replay_dir)
    if not replay_dir.is_absolute():
        replay_dir = (ROOT / replay_dir).resolve()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (ROOT / out_dir).resolve()
    replay_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    history_path = out_dir / "rl_history.json"
    best_ckpt = out_dir / "rl_agent_best.pt"

    # Run synchronous warm-start collection & initial GPU fit BEFORE creating the asyncio event loop
    # so start_collect.main() can call asyncio.run() without hitting nested-loop RuntimeError.
    try:
        copied = seed_replay_buffer(replay_dir, args.seed_dirs, int(args.danger))
        if copied:
            print(f"[async_rl] seeded {copied} matching danger={args.danger} runs", flush=True)
        completed = count_completed_matching(
            replay_dir, int(args.danger), limit=int(args.warmstart_target)
        )
        needed = max(0, int(args.warmstart_target) - completed)
        if needed > 0:
            print(f"[async_rl] warm-start: have {completed}, need {needed} more runs", flush=True)
            _run_collect(
                replay_dir=replay_dir,
                port=int(args.port),
                time_scale=float(args.time_scale),
                danger=int(args.danger),
                mode="collect",
                max_runs=needed,
                temperature=1.0,
                epsilon=0.15,
                checkpoint=None,
                wean_alpha=0.0,
                explore_weapons=True,
                exe=args.exe,
                workers=int(args.workers),
                no_windowed=bool(args.no_windowed),
                mods_path=args.mods_path,
                with_audio=bool(args.with_audio),
                headless_render=bool(args.headless_render),
                watchdog_sec=float(args.watchdog_sec),
                launch_steam=bool(args.launch_steam),
            )

        if not best_ckpt.exists():
            print("[async_rl] no checkpoint found; running initial GPU training before actor launch", flush=True)
            summary = _train_once(
                args,
                replay_dir,
                out_dir,
                int(args.warmstart_epochs),
                getattr(args, "init_checkpoint", None),
            )
            history.append(_round_record(0, "warmstart", summary))
            _atomic_write_json(history_path, history)

        return asyncio.run(
            _run_async_pipeline(
                args,
                initial_history=history,
                skip_warmstart_prep=True,
            )
        )
    except KeyboardInterrupt:
        print("\n[async_rl] Stopped by user (Ctrl+C).", flush=True)
        return history


def run_loop(args: argparse.Namespace) -> list[dict[str, Any]]:
    if bool(getattr(args, "async_pipeline", False)):
        return run_async_loop(args)

    replay_dir = Path(args.replay_dir)
    if not replay_dir.is_absolute():
        replay_dir = (ROOT / replay_dir).resolve()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (ROOT / out_dir).resolve()
    replay_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Seed replay buffer cleanly (complete + matching danger only).
    copied = seed_replay_buffer(replay_dir, args.seed_dirs, int(args.danger))
    if copied:
        print(f"[rl_loop] seeded {copied} matching danger={args.danger} runs", flush=True)
    completed = count_completed_matching(replay_dir, int(args.danger))

    # 2) Warm-start collection with explore_weapons=True.
    needed = max(0, int(args.warmstart_target) - completed)
    if needed > 0:
        print(
            f"[rl_loop] warm-start: have {completed}, need {needed} more runs",
            flush=True,
        )
        _run_collect(
            replay_dir=replay_dir,
            port=int(args.port),
            time_scale=float(args.time_scale),
            danger=int(args.danger),
            mode="collect",
            max_runs=needed,
            temperature=1.0,
            epsilon=0.15,
            checkpoint=None,
            wean_alpha=0.0,
            explore_weapons=True,
            exe=args.exe,
            workers=int(args.workers),
            no_windowed=bool(args.no_windowed),
            mods_path=args.mods_path,
            with_audio=bool(args.with_audio),
            headless_render=bool(args.headless_render),
            watchdog_sec=float(args.watchdog_sec),
            launch_steam=bool(args.launch_steam),
        )

    history: list[dict[str, Any]] = []
    history_path = out_dir / "rl_history.json"

    # 3) Round 0 warm-start training.
    summary = _train_once(
        args, replay_dir, out_dir, int(args.warmstart_epochs), args.init_checkpoint if hasattr(args, "init_checkpoint") else None
    )
    history.append(_round_record(0, "warmstart", summary))
    history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    best_ckpt = out_dir / "rl_agent_best.pt"
    latest_ckpt = out_dir / "rl_agent_latest.pt"

    # 4) Round 1..K weaned self-play -> replay -> retrain.
    rounds = max(0, int(args.rounds))
    sync_session_tag = time.strftime("%Y%m%d_%H%M%S")
    sync_keep_snapshots = int(getattr(args, "keep_snapshots", 40))
    for r in range(1, rounds + 1):
        frac = (r - 1) / max(1, rounds - 1) if rounds > 1 else 0.0
        temp = float(args.temp_start) + (float(args.temp_end) - float(args.temp_start)) * frac
        eps = float(args.eps_start) + (float(args.eps_end) - float(args.eps_start)) * frac
        print(
            f"[rl_loop] round {r}/{rounds}: pure-RL self-play "
            f"(wean_alpha=0.0, temperature={temp:.3f}, epsilon={eps:.3f})",
            flush=True,
        )
        _run_collect(
            replay_dir=replay_dir,
            port=int(args.port),
            time_scale=float(args.time_scale),
            danger=int(args.danger),
            mode="rl_collect",
            max_runs=int(args.runs_per_round),
            temperature=temp,
            epsilon=eps,
            checkpoint=str(best_ckpt if best_ckpt.exists() else latest_ckpt),
            wean_alpha=0.0,
            explore_weapons=False,
            exe=args.exe,
            workers=int(args.workers),
            no_windowed=bool(args.no_windowed),
            mods_path=args.mods_path,
            with_audio=bool(args.with_audio),
            headless_render=bool(args.headless_render),
            watchdog_sec=float(args.watchdog_sec),
            launch_steam=bool(args.launch_steam),
        )
        init_ckpt = str(best_ckpt if best_ckpt.exists() else latest_ckpt)
        summary = _train_once(
            args, replay_dir, out_dir, int(args.round_epochs), init_ckpt
        )
        history.append(
            _round_record(r, "pure_rl", summary, temperature=temp, epsilon=eps)
        )
        history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        _save_round_snapshot(
            best_ckpt if best_ckpt.exists() else latest_ckpt,
            out_dir,
            sync_session_tag,
            r,
            sync_keep_snapshots,
        )
        print(
            f"[rl_loop] round {r} done: avg_wave={history[-1]['avg_wave']:.2f} "
            f"avg_return={history[-1]['avg_return']:.2f} "
            f"val_v={history[-1]['val_v_loss']:.4f}",
            flush=True,
        )
    return history


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    run_loop(args)


if __name__ == "__main__":
    main()
