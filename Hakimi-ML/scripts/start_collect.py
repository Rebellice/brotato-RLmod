"""One-click safe launcher for Hakimi-ML data collection / neural eval / benchmarking.

Temporarily enables ``runtime_config.json`` and ``%APPDATA%/Brotato/hakimi_ml.json``
while the server is running, and restores/cleans up on exit so normal Steam play
is untouched.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_CFG = ROOT / "runtime_config.json"
USER_CFG = Path(os.environ.get("APPDATA", "")) / "Brotato" / "hakimi_ml.json"
STEAM_LAUNCH_URL = "steam://rungameid/1942280"


def _read_cfg() -> dict:
    if RUNTIME_CFG.exists():
        return json.loads(RUNTIME_CFG.read_text(encoding="utf-8-sig"))
    return {
        "enabled": False,
        "port": 18765,
        "time_scale": 4.0,
        "autoloop": True,
        "collect_combat": False,
        "mode": "collect",
        "target_chars": ["character_well_rounded", "character_brawler", "character_mage"],
        "target_danger": 5,
    }


def _write_cfg(path: Path, cfg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def _clear_crash_reporter_logs(brotato_dir: Path) -> None:
    """Prevent Brotato 1.2's CrashReporter from disabling mods on the next launch.

    CrashReporter._init() scans user://logs/godot*.log for prior ERROR lines;
    when found (e.g. after a watchdog restart or old parse error), it sets
    ModLoaderStore.ml_options.enable_mods = false for the entire next launch.
    Keep the newest file as ``last_godot.log`` (non-matching name) for debugging.
    """
    logs_dir = brotato_dir / "logs"
    if not logs_dir.is_dir():
        return
    godot_logs = sorted(logs_dir.glob("godot*.log"), key=lambda p: p.stat().st_mtime)
    if not godot_logs:
        return
    try:
        newest = godot_logs[-1]
        backup = logs_dir / "last_godot.log"
        if newest.stat().st_size > 0:
            shutil.copy2(newest, backup)
    except OSError:
        pass
    for p in godot_logs:
        try:
            p.unlink()
        except OSError:
            pass


def _ensure_mod_active(
    mod_id: str = "Hakimi-AutoCombat",
    brotato_dir: Path | None = None,
    repair_empty_mod_list: bool = False,
    disable_hextech: bool | None = None,
) -> None:
    """Re-enable Hakimi-AutoCombat (and optionally manage Hextech mod toggle) in profile."""
    base = brotato_dir if brotato_dir is not None else Path(os.environ.get("APPDATA", "")) / "Brotato"
    prof = base / "mod_user_profiles.json"
    if not prof.exists():
        return
    try:
        data = json.loads(prof.read_text(encoding="utf-8-sig"))
        cur = data.get("current_profile", "default")
        profiles = data.setdefault("profiles", {})
        prof_obj = profiles.setdefault(cur, {})
        mod_list = prof_obj.setdefault("mod_list", {})
        changed = False
        if repair_empty_mod_list and not mod_list:
            # Repair an empty mod_list written during a CrashReporter-disabled run.
            default_mods = {
                "dami-ModOptions": {
                    "is_active": True,
                    "zip_path": "C:/workshop/content/1942280/2944608034/dami-ModOptions-0.6.3.zip",
                },
                "Hakimi-AutoCombat": {
                    "is_active": True,
                    "zip_path": "C:/workshop/content/1942280/2944608034/Hakimi-AutoCombat.zip",
                    "current_config": "default",
                },
                "Untargetable-Hextech": {
                    "is_active": not bool(disable_hextech),
                    "zip_path": "C:/workshop/content/1942280/3805528237/Untargetable-Hextech.zip",
                },
            }
            if all(Path(v["zip_path"]).exists() for v in default_mods.values()):
                mod_list.update(default_mods)
                changed = True
        entry = mod_list.get(mod_id)
        if isinstance(entry, dict) and not entry.get("is_active", True):
            entry["is_active"] = True
            changed = True
        if disable_hextech is not None and repair_empty_mod_list:
            hex_entry = mod_list.get("Untargetable-Hextech")
            want_active = not bool(disable_hextech)
            if isinstance(hex_entry, dict) and bool(hex_entry.get("is_active", True)) != want_active:
                hex_entry["is_active"] = want_active
                changed = True
                print(
                    f"[start_collect] Set Untargetable-Hextech is_active={want_active} in {prof}",
                    flush=True,
                )
        if changed:
            prof.write_text(json.dumps(data, indent="\t", ensure_ascii=False), encoding="utf-8")
            if isinstance(entry, dict) and entry.get("is_active", True):
                print(f"[start_collect] Synced mod profile in {prof}", flush=True)
    except Exception:
        pass


def _prepare_worker_appdata(
    worker_idx: int,
    active_cfg: dict,
    *,
    disable_hextech: bool = False,
) -> Path:
    """Create or update an isolated APPDATA/Brotato profile for ``worker_idx``."""
    worker_root = ROOT / "worker_profiles" / f"w{int(worker_idx)}"
    worker_brotato = worker_root / "Brotato"
    worker_brotato.mkdir(parents=True, exist_ok=True)
    src_brotato = Path(os.environ.get("APPDATA", "")) / "Brotato"

    # Seed once so saves, unlocks, difficulty, and mod profiles carry over without locking Steam APPDATA.
    if src_brotato.exists() and not (worker_brotato / "mod_user_profiles.json").exists():
        skip_dirs = {"logs", "brotato_online_runs"}
        skip_names = {"hakimi_ml.json", "botato_runs.jsonl"}
        ignore_fn = shutil.ignore_patterns("*.bak", "*.log", "hakimi_ml.json", "botato_runs.jsonl")
        for item in src_brotato.iterdir():
            if item.name in skip_names or item.name.endswith((".log", ".bak")):
                continue
            dst = worker_brotato / item.name
            if item.is_dir():
                if item.name in skip_dirs:
                    continue
                if not dst.exists():
                    shutil.copytree(item, dst, dirs_exist_ok=True, ignore=ignore_fn)
            elif item.is_file():
                if not dst.exists():
                    shutil.copy2(item, dst)

    _clear_crash_reporter_logs(worker_brotato)
    _ensure_mod_active(
        "Hakimi-AutoCombat",
        brotato_dir=worker_brotato,
        repair_empty_mod_list=True,
        disable_hextech=bool(disable_hextech),
    )
    _write_cfg(worker_brotato / "hakimi_ml.json", active_cfg)
    return worker_root


def _launch_brotato_via_steam() -> None:
    if sys.platform == "win32":
        subprocess.Popen(["cmd", "/c", "start", "", STEAM_LAUNCH_URL])
    else:  # pragma: no cover - non-Windows dev environment
        subprocess.Popen(["xdg-open", STEAM_LAUNCH_URL])


def _pin_worker_affinity(pid: int, worker_idx: int) -> None:
    """Pin worker onto distinct physical cores first (even logical CPUs), then SMT siblings."""
    if sys.platform != "win32":
        return
    try:
        n_cpu = max(1, int(os.cpu_count() or 1))
        if n_cpu <= 2:
            return
        even_cores = list(range(0, n_cpu, 2))
        odd_cores = list(range(1, n_cpu, 2))
        order = even_cores + odd_cores
        core_id = order[int(worker_idx) % len(order)]
        import ctypes
        PROCESS_SET_INFORMATION = 0x0200
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_SET_INFORMATION, False, int(pid))
        if handle:
            try:
                ctypes.windll.kernel32.SetProcessAffinityMask(handle, ctypes.c_size_t(1 << core_id))
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
    except Exception:
        pass


def _launch_brotato_exe(
    exe: str,
    no_windowed: bool = False,
    mods_path: str | None = None,
    with_audio: bool = False,
    headless_render: bool = False,
    worker_index: int = 0,
    worker_appdata: Path | None = None,
    normal_prio: bool = False,
    pin_cores: bool = False,
    show_windows: bool = False,
) -> subprocess.Popen:
    exe_path = Path(exe).resolve()
    cmd = [str(exe_path)]
    if headless_render and not show_windows:
        cmd.append("--no-window")
    elif not no_windowed:
        cmd.append("--windowed")
        if headless_render:
            pos_x = 10 + (int(worker_index) % 4) * 330
            pos_y = 10 + (int(worker_index) // 4) * 210
            cmd.extend(["--resolution", "320x180", "--position", f"{pos_x},{pos_y}"])
    if headless_render:
        cmd.extend([
            "--ml-headless=1",
            "--fixed-fps", "60",
            "--disable-render-loop",
            "--video-driver", "GLES2",
            "--render-thread", "unsafe",
            "--disable-delta-smoothing",
            "--disable-vsync-via-compositor",
        ])
    cmd.append(f"--ml-worker-id={int(worker_index)}")
    if not with_audio:
        cmd.extend(["--audio-driver", "Dummy"])
    if mods_path:
        cmd.append(f"--mods-path={Path(mods_path).resolve().as_posix()}")
    env = None
    if worker_appdata is not None:
        env = os.environ.copy()
        env["APPDATA"] = str(Path(worker_appdata).resolve())
    creationflags = (
        0
        if normal_prio
        else (getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) if sys.platform == "win32" else 0)
    )
    proc = subprocess.Popen(
        cmd,
        cwd=str(exe_path.parent),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )
    if pin_cores:
        _pin_worker_affinity(proc.pid, worker_index)
    return proc


def _terminate_workers(workers_procs: list) -> None:
    if not workers_procs:
        return
    for proc in list(workers_procs):
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
    deadline = time.time() + 5.0
    for proc in list(workers_procs):
        if proc is None:
            continue
        remaining = max(0.0, deadline - time.time())
        try:
            proc.wait(timeout=remaining)
        except Exception:
            if proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass


def _kill_brotato(exe_prefix: str = r"C:\XboxGames\Brotato") -> None:
    """Terminate only XboxGames Brotato workers matching ``exe_prefix``, never Steam."""
    prefix = os.path.normpath(exe_prefix).rstrip("\\/") + "\\"
    if sys.platform == "win32":
        escaped = prefix.replace("'", "''")
        ps_cmd = (
            "Get-CimInstance Win32_Process -Filter \"Name='Brotato.exe'\" | "
            f"Where-Object {{ $_.ExecutablePath -and $_.ExecutablePath.StartsWith('{escaped}', [System.StringComparison]::OrdinalIgnoreCase) }} | "
            "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:  # pragma: no cover - non-Windows dev environment
        subprocess.run(
            ["pkill", "-f", f"{exe_prefix}.*Brotato"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )


async def _watchdog_loop(
    server,
    watchdog_sec: float,
    workers_procs: list | None = None,
    spawn_worker=None,
    restart_workers=None,
) -> None:
    interval = min(5.0, max(0.5, (watchdog_sec / 2.0) if watchdog_sec > 0.0 else 0.5))
    per_worker_limit = max(float(watchdog_sec), 120.0) if watchdog_sec > 0.0 else 0.0
    worker_spawn_ts: dict[int, float] = {}
    if workers_procs is not None:
        now0 = time.time()
        for idx in range(len(workers_procs)):
            worker_spawn_ts[idx] = now0
    while True:
        await asyncio.sleep(interval)
        now = time.time()
        if workers_procs is not None:
            crashed_indices = [
                idx for idx, proc in enumerate(list(workers_procs))
                if proc is not None and proc.poll() is not None
            ]
            if crashed_indices:
                for idx in crashed_indices:
                    print(
                        f"[watchdog] worker {idx} exited unexpectedly (code={workers_procs[idx].poll()}); "
                        "respawning in 1.0s",
                        flush=True,
                    )
                await asyncio.sleep(1.0)
                for idx in crashed_indices:
                    if spawn_worker is not None and idx < len(workers_procs):
                        workers_procs[idx] = spawn_worker(idx)
                        worker_spawn_ts[idx] = time.time()
                        if hasattr(server, "worker_activity"):
                            server.worker_activity.pop(idx, None)
            for idx, proc in enumerate(list(workers_procs)):
                if idx in crashed_indices:
                    continue
                if per_worker_limit > 0.0 and spawn_worker is not None and proc is not None:
                    w_act = getattr(server, "worker_activity", None)
                    last_w = float(w_act.get(idx, worker_spawn_ts.get(idx, now))) if isinstance(w_act, dict) else now
                    w_idle = now - last_w
                    if w_idle > per_worker_limit:
                        print(
                            f"[watchdog] worker {idx} (pid={proc.pid}) stalled for {w_idle:.1f}s "
                            f"(limit {per_worker_limit:.1f}s); terminating & respawning ONLY worker {idx}",
                            flush=True,
                        )
                        try:
                            proc.terminate()
                        except Exception:
                            pass
                        try:
                            proc.wait(timeout=3.0)
                        except Exception:
                            if proc.poll() is None:
                                try:
                                    proc.kill()
                                except Exception:
                                    pass
                        if idx < len(workers_procs):
                            workers_procs[idx] = spawn_worker(idx)
                            worker_spawn_ts[idx] = time.time()
                            if isinstance(w_act, dict):
                                w_act.pop(idx, None)
        if watchdog_sec <= 0.0:
            continue
        last = float(getattr(server, "last_activity_ts", time.time()))
        idle = time.time() - last
        if idle > watchdog_sec:
            print(
                f"[watchdog] no client activity for {idle:.1f}s (limit {watchdog_sec:.1f}s); "
                "restarting Brotato",
                flush=True,
            )
            if restart_workers is not None:
                await asyncio.to_thread(restart_workers)
                if workers_procs is not None:
                    now_r = time.time()
                    for idx in range(len(workers_procs)):
                        worker_spawn_ts[idx] = now_r
                    if hasattr(server, "worker_activity"):
                        server.worker_activity.clear()
            else:
                _kill_brotato()
                _launch_brotato_via_steam()
            # Reset the clock so the game has a full watchdog window to reconnect.
            server.last_activity_ts = time.time()


async def _serve(
    server,
    watchdog_sec: float,
    workers_procs: list | None = None,
    spawn_worker=None,
    restart_workers=None,
) -> None:
    task = None
    if watchdog_sec > 0.0 or workers_procs is not None:
        task = asyncio.create_task(
            _watchdog_loop(
                server,
                watchdog_sec,
                workers_procs=workers_procs,
                spawn_worker=spawn_worker,
                restart_workers=restart_workers,
            )
        )
    try:
        await server.serve_forever()
    finally:
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Start Hakimi-ML collection server safely")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--time-scale", type=float, default=4.0)
    parser.add_argument("--danger", type=int, default=5)
    parser.add_argument("--epsilon", type=float, default=0.15)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--mode",
        default="collect",
        choices=["collect", "pasha", "eval", "neural_collect", "rl_collect", "rl_eval"],
        help="Server mode: pasha (pure ShopAdvisor), collect (Phase 0 prior), neural_collect/eval, or rl_collect/rl_eval",
    )
    parser.add_argument("--checkpoint", default=None, help="Path to joint_value_best.pt or rl_agent_best.pt")
    parser.add_argument("--prior-blend", dest="prior_blend", type=float, default=0.20)
    parser.add_argument("--wean-alpha", dest="wean_alpha", type=float, default=0.0)
    parser.add_argument("--explore-weapons", dest="explore_weapons", action="store_true")
    parser.add_argument("--data-dir", dest="data_dir", default="data")
    parser.add_argument("--max-runs", dest="max_runs", type=int, default=0, help="Stop after N runs (0=unlimited)")
    parser.add_argument("--max-waves", type=int, default=0, help="Stop after N completed waves (0=unlimited)")
    parser.add_argument(
        "--watchdog-sec",
        dest="watchdog_sec",
        type=float,
        default=0.0,
        help="Restart Brotato if no client activity for this many seconds (requires --launch-steam)",
    )
    parser.add_argument("--collect-combat", action="store_true")
    parser.add_argument("--launch-steam", action="store_true", help="Launch Brotato via steam://rungameid/1942280")
    parser.add_argument(
        "--exe",
        default=None,
        help="Path to Brotato.exe; when provided, launch directly instead of via Steam",
    )
    parser.add_argument(
        "--no-windowed",
        dest="no_windowed",
        action="store_true",
        help="Do not pass --windowed when launching --exe",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent Brotato worker processes when --exe is used (capped at 1 for Steam launch)",
    )
    parser.add_argument(
        "--mods-path",
        dest="mods_path",
        default=None,
        help="Optional --mods-path passed to Brotato.exe (defaults to <exe_dir>/mods if present)",
    )
    parser.add_argument(
        "--with-audio",
        dest="with_audio",
        action="store_true",
        help="Keep audio enabled when launching --exe (default uses --audio-driver Dummy)",
    )
    parser.add_argument(
        "--fast-headless",
        dest="headless_render",
        action="store_true",
        help="Strip wave rendering (--no-window + fixed-fps 60 + GLES2 + disable-render-loop) for max throughput",
    )
    parser.add_argument(
        "--show-windows",
        dest="show_windows",
        action="store_true",
        help="Show small 320x180 worker windows instead of --no-window when headless",
    )
    parser.add_argument(
        "--normal-prio",
        dest="normal_prio",
        action="store_true",
        help="Launch headless Brotato workers at normal OS priority instead of BELOW_NORMAL",
    )
    parser.add_argument(
        "--no-pin-cores",
        dest="no_pin_cores",
        action="store_true",
        help="Disable per-worker CPU core affinity pinning when headless",
    )
    parser.add_argument(
        "--isolate-profiles",
        dest="isolate_profiles",
        action="store_true",
        help="Give each worker its own isolated APPDATA/Brotato profile under worker_profiles/",
    )
    parser.add_argument(
        "--drain-timeout",
        dest="drain_timeout",
        type=float,
        default=120.0,
        help="Seconds to let in-progress deep runs finish after reaching max_runs",
    )
    parser.add_argument(
        "--drain-min-wave",
        dest="drain_min_wave",
        type=int,
        default=3,
        help="Minimum active wave for a run to be drained cleanly after max_runs",
    )
    parser.add_argument(
        "--no-hextech",
        dest="no_hextech",
        action="store_true",
        help="Disable Untargetable-Hextech in isolated worker profiles (Stage-1 vanilla collection)",
    )
    parser.add_argument(
        "--no-drain",
        dest="no_drain",
        action="store_true",
        help="Stop immediately at max_runs without draining active deep runs",
    )
    parser.add_argument("--no-autoloop", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    args = build_arg_parser().parse_args(argv)

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from brotato_ml.server import HakimiMLServer

    use_isolated = bool(args.exe) and (
        bool(args.isolate_profiles) or bool(args.headless_render) or int(args.workers) >= 3
    )

    orig_cfg = _read_cfg()
    active_cfg = dict(orig_cfg)
    active_cfg.update(
        {
            "enabled": True,
            "port": args.port,
            "time_scale": args.time_scale,
            "autoloop": not args.no_autoloop,
            "collect_combat": bool(args.collect_combat),
            "headless_render": bool(args.headless_render),
            "mode": args.mode,
            "prior_blend": args.prior_blend,
            "wean_alpha": float(args.wean_alpha),
            "target_danger": args.danger,
        }
    )
    _write_cfg(RUNTIME_CFG, active_cfg)
    if (not use_isolated) and USER_CFG.parent.exists():
        _write_cfg(USER_CFG, active_cfg)
    print(
        f"[start_collect] Enabled ML runtime config (mode={args.mode}, time_scale={args.time_scale}, "
        f"fast_headless={bool(args.headless_render)}, isolate_profiles={use_isolated}, port={args.port})",
        flush=True,
    )

    if args.launch_steam and not args.exe:
        print("[start_collect] Launching Brotato via Steam...", flush=True)
        _launch_brotato_via_steam()

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = (ROOT / data_dir).resolve()

    server = HakimiMLServer(
        host="127.0.0.1",
        port=args.port,
        mode=args.mode,
        time_scale=args.time_scale,
        target_chars=["character_well_rounded", "character_brawler", "character_mage"],
        target_danger=args.danger,
        epsilon=args.epsilon,
        temperature=args.temperature,
        collect_combat=args.collect_combat,
        autoloop=not args.no_autoloop,
        max_waves=args.max_waves,
        max_runs=args.max_runs,
        checkpoint=args.checkpoint,
        prior_blend=args.prior_blend,
        wean_alpha=float(args.wean_alpha),
        explore_weapons=bool(args.explore_weapons),
        headless_render=bool(args.headless_render),
        drain_active=(bool(args.exe) and int(args.workers) >= 2 and not bool(args.no_drain)),
        drain_timeout_sec=float(args.drain_timeout),
        drain_min_wave=int(args.drain_min_wave),
        data_dir=data_dir,
    )

    watchdog_sec = float(args.watchdog_sec) if (args.launch_steam or args.exe) else 0.0
    workers_procs: list = []
    worker_appdatas: list[Path | None] = []
    spawn_worker = None
    restart_workers = None
    try:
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
                    w_appdata = _prepare_worker_appdata(
                        worker_idx,
                        active_cfg,
                        disable_hextech=bool(args.no_hextech),
                    )
                else:
                    _ensure_mod_active("Hakimi-AutoCombat")
                if len(worker_appdatas) > worker_idx:
                    worker_appdatas[worker_idx] = w_appdata
                return _launch_brotato_exe(
                    exe,
                    no_windowed,
                    mods_path=mods_path,
                    with_audio=with_audio,
                    headless_render=headless_render,
                    worker_index=worker_idx,
                    worker_appdata=w_appdata,
                    normal_prio=bool(args.normal_prio),
                    pin_cores=bool(headless_render and not args.no_pin_cores and num_workers >= 2),
                    show_windows=bool(args.show_windows),
                )

            def restart_workers():
                _terminate_workers(workers_procs)
                n = len(workers_procs)
                for idx in range(n):
                    workers_procs[idx] = spawn_worker(idx)
                    if idx < n - 1:
                        time.sleep(stagger_sec)

            print(
                f"[start_collect] Launching {num_workers} Brotato worker(s) from {exe}...",
                flush=True,
            )
            worker_appdatas = [None] * num_workers
            for idx in range(num_workers):
                workers_procs.append(spawn_worker(idx))
                if idx < num_workers - 1:
                    time.sleep(stagger_sec)
        asyncio.run(
            _serve(
                server,
                watchdog_sec,
                workers_procs=workers_procs if args.exe else None,
                spawn_worker=spawn_worker,
                restart_workers=restart_workers,
            )
        )
    except KeyboardInterrupt:
        print("\n[start_collect] Stopping...", flush=True)
    finally:
        if workers_procs:
            print(
                f"[start_collect] Terminating {len(workers_procs)} Brotato worker(s)...",
                flush=True,
            )
            _terminate_workers(workers_procs)
            workers_procs.clear()
        orig_cfg["enabled"] = False
        _write_cfg(RUNTIME_CFG, orig_cfg)
        if USER_CFG.exists():
            USER_CFG.unlink()
        for w_appdata in worker_appdatas:
            if w_appdata is not None:
                w_cfg = Path(w_appdata) / "Brotato" / "hakimi_ml.json"
                if w_cfg.exists():
                    w_cfg.unlink()
        print("[start_collect] Restored runtime_config.json enabled=false and removed user://hakimi_ml.json", flush=True)


if __name__ == "__main__":
    main()
