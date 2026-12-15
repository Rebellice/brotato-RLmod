"""Warm-Start -> Weaned Online Self-Evolution RL loop orchestrator.

Round 0: collect warm-start Nightmare runs (explore_weapons=True) and train a
         reward-driven BuildRLNet checkpoint.
Round 1..K: collect self-play episodes with PureRLPolicy (wean_alpha=0.0,
         zero Pasha rules), append to replay buffer, and retrain.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brotato_ml.catalog import load_catalog
from brotato_ml.dataset import load_episode_records
from brotato_ml.rl_dataset import _resolve_danger, _first_record
from scripts import start_collect, train_rl


def _iter_jsonl(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(directory.rglob("*.jsonl"))


def _is_complete_matching(path: Path, danger: int) -> bool:
    records = load_episode_records(path)
    if not records:
        return False
    if _first_record(records, "run_end") is None:
        return False
    resolved = _resolve_danger(records)
    return resolved is not None and int(resolved) == int(danger)


def count_completed_matching(replay_dir: Path, danger: int) -> int:
    return sum(
        1 for path in _iter_jsonl(replay_dir) if _is_complete_matching(path, danger)
    )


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


def _round_record(
    round_idx: int,
    mode: str,
    summary: Mapping[str, Any],
    *,
    temperature: float = 0.0,
    epsilon: float = 0.0,
) -> dict[str, Any]:
    stats = summary.get("dataset_stats", {}) if isinstance(summary, Mapping) else {}
    history = summary.get("history", []) if isinstance(summary, Mapping) else []
    return {
        "round": int(round_idx),
        "mode": str(mode),
        "temperature": float(temperature),
        "epsilon": float(epsilon),
        "runs": int(stats.get("runs", 0)),
        "wins": int(stats.get("wins", 0)),
        "avg_wave": float(stats.get("avg_wave", 0.0)),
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
        "epochs": int(summary.get("epochs", len(history))),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Warm-Start -> Weaned Pure-RL self-play loop for Hakimi-ML"
    )
    parser.add_argument("--replay-dir", dest="replay_dir", default="data_rl/replay")
    parser.add_argument("--seed-dirs", dest="seed_dirs", nargs="*", default=[])
    parser.add_argument("--out-dir", dest="out_dir", default="checkpoints_rl")
    parser.add_argument("--danger", type=int, default=6)
    parser.add_argument("--warmstart-target", dest="warmstart_target", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--runs-per-round", dest="runs_per_round", type=int, default=4)
    parser.add_argument("--warmstart-epochs", dest="warmstart_epochs", type=int, default=20)
    parser.add_argument("--round-epochs", dest="round_epochs", type=int, default=15)
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", dest="weight_decay", type=float, default=1e-2)
    parser.add_argument("--tau", type=float, default=0.70)
    parser.add_argument("--gamma", type=float, default=0.96)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--d-model", dest="d_model", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--temp-start", dest="temp_start", type=float, default=0.80)
    parser.add_argument("--temp-end", dest="temp_end", type=float, default=0.15)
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
    parser.add_argument("--watchdog-sec", dest="watchdog_sec", type=float, default=0.0)
    parser.add_argument("--launch-steam", dest="launch_steam", action="store_true")
    return parser


def _train_once(
    args: argparse.Namespace,
    replay_dir: Path,
    out_dir: Path,
    epochs: int,
    init_checkpoint: str | None,
) -> dict[str, Any]:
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
        "--seed",
        str(int(args.seed)),
        "--patience",
        str(int(getattr(args, "patience", 6))),
        "--device",
        str(args.device),
    ]
    if init_checkpoint:
        argv.extend(["--init-checkpoint", str(init_checkpoint)])
    train_rl.main(argv)
    summary_path = out_dir / "rl_train_summary.json"
    return json.loads(summary_path.read_text(encoding="utf-8"))


def run_loop(args: argparse.Namespace) -> list[dict[str, Any]]:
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
