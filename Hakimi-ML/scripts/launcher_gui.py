"""Modern web-dashboard desktop launcher for Hakimi-ML (zero pip dependencies).

Serves ``scripts/dashboard_ui/index.html`` on ``127.0.0.1:<free_port>`` and opens it
in a frameless Microsoft Edge app window. All RL hyperparameters stay cleanly tucked
inside curated presets so the user only picks a tier, presses Start/Stop, and watches
live graphical metrics instead of raw terminal text.

Safety guarantees:
- Kills ONLY engineering Brotato processes under ``C:\\XboxGames\\Brotato\\``.
- Uses ``taskkill /T /F /PID`` on the launcher's own training process tree.
- Restores ``runtime_config.json`` ``enabled=false`` and removes isolated configs on exit.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent
UI_HTML = ROOT / "scripts" / "dashboard_ui" / "index.html"
EXE_PATH = Path(r"C:\XboxGames\Brotato\Brotato.exe")
RUNTIME_CFG = ROOT / "runtime_config.json"
NO_TEX_PCK = ROOT / "no_textures.pck"
LOG_DIR = ROOT / "logs"
NOHEX_REPLAY = ROOT / "data_rl" / "replay_nohex_pasha"
NOHEX_BEST = ROOT / "checkpoints_rl_nohex" / "rl_agent_best.pt"
D6_REPLAY = ROOT / "data_rl" / "replay"
D8_REPLAY = ROOT / "data_rl" / "replay_d8"
USER_CFG = Path(os.environ.get("APPDATA", "")) / "Brotato" / "hakimi_ml.json"
BUILD_MOD_PY = REPO_ROOT / "build_mod.py"
STAGE1_TARGET = 150

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PRESETS: dict[str, dict[str, Any]] = {
    "stage2_d6": {
        "kind": "stage2",
        "log_tag": "stage2_hex_d6",
        "workers": 8,
        "danger": 6,
        "rounds": 25,
        "runs_per_round": 48,
        "train_max_recent_runs": 2800,
        "warmstart_lr_scale": 0.15,
        "normal_prio": True,
        "policy_device": "cuda",
    },
    "stage2_light": {
        "kind": "stage2",
        "log_tag": "stage2_hex_d6_light",
        "workers": 4,
        "danger": 6,
        "rounds": 10,
        "runs_per_round": 24,
        "train_max_recent_runs": 2800,
        "warmstart_lr_scale": 0.15,
        "normal_prio": False,
        "policy_device": "cuda",
    },
    "stage2_d8": {
        "kind": "stage2",
        "log_tag": "stage2_hex_d8",
        "workers": 8,
        "danger": 8,
        "rounds": 15,
        "runs_per_round": 32,
        "train_max_recent_runs": 2800,
        "warmstart_lr_scale": 0.15,
        "normal_prio": True,
        "policy_device": "cuda",
    },
    "stage1_nohex": {
        "kind": "stage1",
        "log_tag": "stage1_nohex_pasha",
        "workers": 6,
        "danger": 6,
        "rounds": 1,
        "runs_per_round": 150,
        "normal_prio": False,
        "policy_device": "cuda",
    },
}

_RE_RUN_END = re.compile(
    r"\[run_end\]\s+wave=(\d+)\s+char=(\S+)\s+dmg=([0-9.]+)\s+gold=([0-9.]+)(?:\s+effective_speedup=([0-9.]+))?(?:\s+phys_fps=[0-9.]+)?(?:\s+won=(\d+))?"
)
_RE_SUMMARY = re.compile(
    r"\[summary\]\s+runs=(\d+)/\d+\s+char=\S+\s+wins=(\d+)\s+final_wave=(\d+)\s+avg_final_wave=([0-9.]+)"
)
_RE_ROUND_START = re.compile(r"\[async_rl\]\s+round\s+(\d+)/(\d+)\s+.*started")
_RE_HOT_RELOAD = re.compile(r"\[async_rl\]\s+HOT-RELOADED\s+round\s+(\d+)/(\d+):")


def _find_python_exe() -> str:
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        cand = exe.with_name("python.exe")
        if cand.exists():
            return str(cand)
    return str(exe)


def _find_edge_exe() -> str | None:
    for p in (
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ):
        if Path(p).exists():
            return p
    return None


def _no_window_flags() -> int:
    return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _stop_xbox_brotato_only() -> int:
    if os.name != "nt":
        return 0
    ps_cmd = (
        "$p = @(Get-CimInstance Win32_Process -Filter \"Name='Brotato.exe'\" -ErrorAction SilentlyContinue "
        "| Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith('C:\\XboxGames\\Brotato\\', [StringComparison]::OrdinalIgnoreCase) }); "
        "foreach ($x in $p) { Stop-Process -Id $x.ProcessId -Force -ErrorAction SilentlyContinue }; "
        "Write-Output $p.Count"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            stderr=subprocess.DEVNULL,
            creationflags=_no_window_flags(),
            timeout=10,
        )
        return int((out.decode("utf-8", errors="ignore").strip() or "0").splitlines()[-1])
    except Exception:
        return 0


def _count_xbox_brotato() -> int:
    if os.name != "nt":
        return 0
    ps_cmd = (
        "$p = @(Get-CimInstance Win32_Process -Filter \"Name='Brotato.exe'\" -ErrorAction SilentlyContinue "
        "| Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith('C:\\XboxGames\\Brotato\\', [StringComparison]::OrdinalIgnoreCase) }); "
        "Write-Output $p.Count"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            stderr=subprocess.DEVNULL,
            creationflags=_no_window_flags(),
            timeout=8,
        )
        return int((out.decode("utf-8", errors="ignore").strip() or "0").splitlines()[-1])
    except Exception:
        return 0


def _is_gamepp_running() -> bool:
    if os.name != "nt":
        return False
    try:
        out = subprocess.check_output(
            ["tasklist", "/FI", "IMAGENAME eq GamePPLite.exe", "/NH"],
            stderr=subprocess.DEVNULL,
            creationflags=_no_window_flags(),
            timeout=5,
        )
        return b"GamePPLite.exe" in out
    except Exception:
        return False


def _restore_runtime_state() -> None:
    if RUNTIME_CFG.exists():
        try:
            cfg = json.loads(RUNTIME_CFG.read_text(encoding="utf-8"))
            if isinstance(cfg, dict):
                cfg["enabled"] = False
                tmp = RUNTIME_CFG.with_name(f".{RUNTIME_CFG.name}.{os.getpid()}.tmp")
                tmp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp, RUNTIME_CFG)
        except Exception:
            pass
    try:
        if USER_CFG.exists():
            USER_CFG.unlink()
    except OSError:
        pass
    wp_root = ROOT / "worker_profiles"
    if wp_root.exists():
        for p in wp_root.rglob("hakimi_ml.json"):
            try:
                p.unlink()
            except OSError:
                pass


def _read_runtime_enabled() -> bool:
    try:
        return bool(json.loads(RUNTIME_CFG.read_text(encoding="utf-8")).get("enabled", False))
    except Exception:
        return False


def _classify_tag(line: str) -> str:
    if any(k in line for k in ("Traceback", "Error:", "ERROR", "失败", "中止", "[异常]")):
        return "err"
    if any(k in line for k in ("WARNING", "WARN", "提示", "已安全关闭", "[停止]")):
        return "warn"
    if any(k in line for k in ("HOT-RELOADED", "[完成]", "saved adv_paid DR", "saved best checkpoint")):
        return "ok"
    if any(k in line for k in ("[dr r=", "[fit_dr", "[步骤", "[summary]", "[rl_cache]")):
        return "cyan"
    if line.startswith("[清理]"):
        return "dim"
    return ""


def _read_history(out_dir: Path) -> list[dict[str, Any]]:
    hp = out_dir / "rl_history.json"
    if not hp.exists():
        return []
    try:
        data = json.loads(hp.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _read_checkpoint_meta(ckpt_path: Path) -> dict[str, Any]:
    if not ckpt_path.exists():
        return {"exists": False}
    st = ckpt_path.stat()
    info: dict[str, Any] = {
        "exists": True,
        "mtime": time.strftime("%m-%d %H:%M", time.localtime(st.st_mtime)),
    }
    try:
        import torch

        obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            ens = obj.get("ensemble_state_dicts")
            info["ensemble_size"] = len(ens) if isinstance(ens, list) else int(obj.get("ensemble_size", 1))
            info["upgrade_reroll_mode"] = obj.get("upgrade_reroll_mode", "abs_q")
            info["val_loss"] = obj.get("val_loss")
            info["dr_fit_info"] = obj.get("dr_fit_info")
    except Exception:
        pass
    return info


class DashboardController:
    def __init__(self) -> None:
        self.python_exe = _find_python_exe()
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[str] | None = None
        self.log_fp = None
        self.running = False
        self.stop_requested = False
        self.active_preset = "stage2_d6"
        self.phase_cls = "idle"
        self.phase_text = "待命中"
        self.run_start_ts = 0.0
        self.log_file_name = ""
        self.logs: list[dict[str, str]] = []
        self.recent_runs: deque[dict[str, Any]] = deque(maxlen=40)
        self.round_cur = 0
        self.round_total = 25
        self.round_done = 0
        self.round_target = 48
        self.live_avg_wave: float | None = None
        self.live_wins: int | None = None
        self.completed_at_round_start = 0
        self.total_completed_live = 0
        self.last_heartbeat = time.time()

        # Cached slow probes updated on background thread so /api/status stays <5ms.
        self._env_cache: dict[str, Any] = {
            "dr_auto": True,
            "cache": False,
            "notex": False,
            "rt_enabled": False,
            "xbox_procs": 0,
            "gamepp": False,
        }
        self._counts_cache: dict[str, int] = {"nohex": 0, "d6": 0, "d8": 0, "stage1_target": STAGE1_TARGET}
        self._model_cache: dict[str, Any] = {"exists": False}
        self._last_model_dir: str = ""
        self._probe_stop = threading.Event()
        self._probe_thread = threading.Thread(target=self._probe_loop, daemon=True)
        self._probe_thread.start()

    def _probe_loop(self) -> None:
        first = True
        while not self._probe_stop.is_set():
            try:
                from scripts import fast_count_runs

                nohex_n = fast_count_runs.count_completed_fast(NOHEX_REPLAY, 6)
                d6_n = fast_count_runs.count_completed_fast(D6_REPLAY, 6)
                d8_n = fast_count_runs.count_completed_fast(D8_REPLAY, 8)
                env = {
                    "dr_auto": (ROOT / "scripts" / "fit_upgrade_reroll_dr.py").exists(),
                    "cache": (ROOT / "checkpoints_rl" / "rl_cache" / "manifest.json").exists(),
                    "notex": NO_TEX_PCK.exists(),
                    "rt_enabled": _read_runtime_enabled(),
                    "xbox_procs": _count_xbox_brotato(),
                    "gamepp": _is_gamepp_running(),
                }
                model_meta = self._model_cache
                with self.lock:
                    cur_preset = PRESETS.get(self.active_preset, PRESETS["stage2_d6"])
                cur_out_dir = "checkpoints_rl_d8" if cur_preset.get("danger") == 8 else (
                    "checkpoints_rl_nohex" if cur_preset.get("kind") == "stage1" else "checkpoints_rl"
                )
                if first or (not self._model_cache.get("exists")) or self.running or cur_out_dir != self._last_model_dir:
                    model_meta = _read_checkpoint_meta(ROOT / cur_out_dir / "rl_agent_best.pt")
                    self._last_model_dir = cur_out_dir
                    first = False
                with self.lock:
                    self._counts_cache = {
                        "nohex": nohex_n,
                        "d6": d6_n,
                        "d8": d8_n,
                        "stage1_target": STAGE1_TARGET,
                    }
                    self._env_cache = env
                    self._model_cache = model_meta
            except Exception:
                pass
            self._probe_stop.wait(5.0)

    def shutdown(self) -> None:
        self._probe_stop.set()

    def _log(self, text: str, tag: str | None = None) -> None:
        t = _classify_tag(text) if tag is None else tag
        with self.lock:
            self.logs.append({"text": text, "tag": t})
            if len(self.logs) > 1500:
                del self.logs[:500]
            if self.log_fp is not None:
                try:
                    self.log_fp.write(text + "\n")
                    self.log_fp.flush()
                except Exception:
                    pass
            self._parse_line_locked(text)

    def _parse_line_locked(self, line: str) -> None:
        m_run = _RE_RUN_END.search(line)
        if m_run:
            wave = int(m_run.group(1))
            self.recent_runs.appendleft(
                {
                    "wave": wave,
                    "char": m_run.group(2),
                    "dmg": float(m_run.group(3)),
                    "gold": float(m_run.group(4)),
                    "speed": float(m_run.group(5)) if m_run.group(5) else 0.0,
                    "won": (int(m_run.group(6)) == 1) if m_run.group(6) is not None else (wave >= 20),
                }
            )
            return
        m_sum = _RE_SUMMARY.search(line)
        if m_sum:
            tot = int(m_sum.group(1))
            self.total_completed_live = tot
            self.live_wins = int(m_sum.group(2))
            self.live_avg_wave = float(m_sum.group(4))
            self.round_done = max(0, tot - self.completed_at_round_start)
            return
        m_rs = _RE_ROUND_START.search(line)
        if m_rs:
            self.round_cur = int(m_rs.group(1))
            self.round_total = int(m_rs.group(2))
            self.phase_cls = "training"
            self.phase_text = f"后台 GPU 训练中 (R{self.round_cur}/{self.round_total})"
            return
        if "[dr r=" in line or "[fit_dr" in line:
            self.phase_cls = "dr"
            self.phase_text = "正在自动 DR 去偏校准"
            return
        m_hr = _RE_HOT_RELOAD.search(line)
        if m_hr:
            self.round_cur = int(m_hr.group(1))
            self.round_total = int(m_hr.group(2))
            self.completed_at_round_start = self.total_completed_live
            self.round_done = 0
            self.phase_cls = "running"
            self.phase_text = f"采集中 (R{self.round_cur}/{self.round_total})"

    def _build_stages(self, preset_key: str) -> tuple[list[tuple[str, list[str]]], str, dict[str, Any]]:
        p = PRESETS.get(preset_key, PRESETS["stage2_d6"])
        danger = int(p["danger"])
        workers = int(p["workers"])
        if p["kind"] == "stage1":
            nohex_n = self._counts_cache.get("nohex", 0)
            need = max(0, STAGE1_TARGET - nohex_n)
            stages: list[tuple[str, list[str]]] = []
            if need > 0:
                stages.append(
                    (
                        f"阶段1 采集 ({need} 局)",
                        [
                            self.python_exe, "-u", "scripts/start_collect.py",
                            "--port", "18765", "--time-scale", "6.0", "--danger", "6",
                            "--mode", "pasha", "--epsilon", "0.0", "--temperature", "0.0",
                            "--data-dir", "data_rl/replay_nohex_pasha", "--max-runs", str(need),
                            "--exe", str(EXE_PATH), "--workers", str(workers),
                            "--fast-headless", "--no-hextech", "--watchdog-sec", "75",
                        ],
                    )
                )
            stages.append(
                (
                    "阶段1 底座预训练",
                    [
                        self.python_exe, "-u", "scripts/train_rl.py",
                        "--episodes-dirs", "data_rl/replay_nohex_pasha",
                        "--out-dir", "checkpoints_rl_nohex", "--target-danger", "6",
                        "--epochs", "35", "--batch-size", "1024", "--amp", "bf16",
                        "--lr", "3e-4", "--weight-decay", "0.02", "--tau", "0.70", "--gamma", "0.96",
                        "--dropout", "0.25", "--d-model", "128", "--n-layers", "2", "--n-heads", "4",
                        "--ensemble-size", "5", "--patience", "5", "--gpu-resident",
                    ],
                )
            )
            return stages, p["log_tag"], p

        replay_dir = "data_rl/replay_d8" if danger == 8 else "data_rl/replay"
        out_dir = "checkpoints_rl_d8" if danger == 8 else "checkpoints_rl"
        warm_t = 32 if danger == 8 else 48
        argv = [
            self.python_exe, "-u", "scripts/rl_loop.py",
            "--async-pipeline", "--train-on-start",
            "--replay-dir", replay_dir, "--out-dir", out_dir,
            "--exe", str(EXE_PATH), "--workers", str(workers),
            "--time-scale", "6.0", "--fast-headless",
            "--danger", str(danger),
            "--warmstart-target", str(warm_t), "--warmstart-epochs", "35",
            "--rounds", str(p["rounds"]), "--runs-per-round", str(p["runs_per_round"]),
            "--round-epochs", "35",
            "--d-model", "128", "--n-layers", "2", "--n-heads", "4", "--ensemble-size", "5",
            "--dropout", "0.25", "--weight-decay", "0.02", "--patience", "3",
            "--lr", "2e-4", "--warmstart-lr-scale", str(p.get("warmstart_lr_scale", 0.15)),
            "--batch-size", "1024", "--amp", "bf16",
            "--ucb-beta", "0.02", "--policy-device", str(p.get("policy_device", "cuda")), "--gpu-resident",
            "--train-max-recent-runs", str(p.get("train_max_recent_runs", 2800)),
            "--auto-dr-recent-runs", "0",
            "--disable-upgrade-reroll",
            "--temp-start", "0.45", "--temp-end", "0.25",
            "--eps-start", "0.03", "--eps-end", "0.01",
            "--watchdog-sec", "75",
        ]
        if p.get("normal_prio", True):
            argv.append("--normal-prio")
        if (not (ROOT / out_dir / "rl_agent_best.pt").exists()) and NOHEX_BEST.exists():
            argv.extend(["--init-checkpoint", "checkpoints_rl_nohex/rl_agent_best.pt"])
        return [("阶段2 自进化", argv)], p["log_tag"], p

    def start(self, preset_key: str) -> bool:
        with self.lock:
            if self.running:
                return False
            self.active_preset = preset_key if preset_key in PRESETS else "stage2_d6"
            stages, log_tag, p = self._build_stages(self.active_preset)
            self.running = True
            self.stop_requested = False
            self.run_start_ts = time.time()
            self.phase_cls = "running"
            self.phase_text = "启动中..."
            self.round_cur = 0
            self.round_total = int(p["rounds"])
            self.round_done = 0
            self.round_target = int(p["runs_per_round"])
            self.completed_at_round_start = 0
            self.total_completed_live = 0
            self.live_avg_wave = None
            self.live_wins = None
            self.recent_runs.clear()
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            log_path = LOG_DIR / f"train_{time.strftime('%Y%m%d_%H%M%S')}_{log_tag}.log"
            self.log_file_name = log_path.name
            self.log_fp = log_path.open("w", encoding="utf-8")

        threading.Thread(target=self._run_stages, args=(stages, True), daemon=True).start()
        return True

    def start_dr_only(self) -> bool:
        with self.lock:
            if self.running:
                return False
            ckpt = ROOT / "checkpoints_rl" / "rl_agent_best.pt"
            if not ckpt.exists():
                return False
            self.running = True
            self.stop_requested = False
            self.run_start_ts = time.time()
            self.phase_cls = "dr"
            self.phase_text = "正在单独校准刷新头..."
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            log_path = LOG_DIR / f"train_{time.strftime('%Y%m%d_%H%M%S')}_dr_calibrate.log"
            self.log_file_name = log_path.name
            self.log_fp = log_path.open("w", encoding="utf-8")
            stages = [
                (
                    "校准升级刷新 DR 头",
                    [
                        self.python_exe, "-u", "scripts/fit_upgrade_reroll_dr.py",
                        "--base-checkpoint", str(ckpt),
                        "--out-checkpoint", str(ckpt),
                        "--episodes-dirs", "data_rl/replay",
                        "--cache-dir", "checkpoints_rl/rl_cache",
                        "--max-recent-runs", "1800",
                        "--target-danger", "6",
                    ],
                )
            ]
        threading.Thread(target=self._run_stages, args=(stages, False), daemon=True).start()
        return True

    def _run_stages(self, stages: list[tuple[str, list[str]]], build_mod: bool) -> None:
        exit_code = 0
        try:
            killed = _stop_xbox_brotato_only()
            if killed > 0:
                self._log(f"[清理] 已安全关闭 {killed} 个残留工程版 Brotato 进程。", "warn")
            if build_mod:
                if not NO_TEX_PCK.exists():
                    self._log("[准备] 生成假贴图加速包 no_textures.pck...", "cyan")
                    if self._run_sub([self.python_exe, "-u", "scripts/build_no_textures_pck.py"], ROOT) != 0:
                        exit_code = 1
                        return
                if BUILD_MOD_PY.exists():
                    self._log("[准备] 打包最新工程版 Mod...", "cyan")
                    rc = self._run_sub([self.python_exe, "-u", str(BUILD_MOD_PY)], REPO_ROOT)
                    if rc != 0:
                        self._log(f"[中止] Mod 打包失败 (exit={rc})", "err")
                        exit_code = rc
                        return
                with self.lock:
                    self.phase_cls = "running"
                    self.phase_text = "采集中（等待首局完成）"
            for idx, (lbl, argv) in enumerate(stages, 1):
                if self.stop_requested:
                    exit_code = -1
                    break
                self._log(f"[步骤 {idx}/{len(stages)}] {lbl}", "cyan")
                rc = self._run_sub(argv, ROOT)
                exit_code = rc
                if rc != 0:
                    if not self.stop_requested:
                        self._log(f"[中止] 步骤 {idx} 退出码: {rc}", "err")
                    break
        except Exception as exc:
            self._log(f"[异常] {exc}", "err")
            exit_code = 1
        finally:
            k2 = _stop_xbox_brotato_only()
            if k2 > 0:
                self._log(f"[清理] 已安全关闭 {k2} 个工程版 Brotato 进程。", "dim")
            _restore_runtime_state()
            self._log("[清理] 已恢复 runtime_config.json enabled=false 并清理隔离配置。", "dim")
            with self.lock:
                self.running = False
                if self.stop_requested:
                    self.phase_cls = "warn"
                    self.phase_text = "已安全停止"
                elif exit_code == 0:
                    self.phase_cls = "idle"
                    self.phase_text = "全部完成 ✓"
                else:
                    self.phase_cls = "err"
                    self.phase_text = f"异常结束 ({exit_code})"
                self.stop_requested = False
                if self.log_fp is not None:
                    try:
                        self.log_fp.close()
                    except Exception:
                        pass
                    self.log_fp = None
                self._model_cache = _read_checkpoint_meta(ROOT / "checkpoints_rl" / "rl_agent_best.pt")

    def _run_sub(self, argv: list[str], cwd: Path) -> int:
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        env.setdefault("KMP_BLOCKTIME", "0")
        proc = subprocess.Popen(
            argv,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=_no_window_flags(),
        )
        with self.lock:
            self.proc = proc
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip("\r\n")
            if line:
                self._log(line)
        rc = proc.wait()
        with self.lock:
            self.proc = None
        return int(rc)

    def stop(self) -> None:
        with self.lock:
            if not self.running:
                return
            self.stop_requested = True
            self.phase_cls = "warn"
            self.phase_text = "正在安全停止..."
            proc = self.proc
        self._log("[停止] 正在终止训练进程树并清理工程版 Brotato...", "warn")

        def _killer() -> None:
            if proc is not None and proc.poll() is None:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=_no_window_flags(),
                        timeout=8,
                    )
                else:
                    proc.terminate()
            _stop_xbox_brotato_only()

        threading.Thread(target=_killer, daemon=True).start()

    def status(self, since: int = 0) -> dict[str, Any]:
        with self.lock:
            new_logs = self.logs[max(0, since):]
            next_seq = len(self.logs)
            elapsed = (time.time() - self.run_start_ts) if (self.running and self.run_start_ts > 0) else 0
            out_dir = ROOT / ("checkpoints_rl_d8" if PRESETS[self.active_preset]["danger"] == 8 else "checkpoints_rl")
            return {
                "running": self.running,
                "phase_cls": self.phase_cls,
                "phase_text": self.phase_text,
                "elapsed_sec": elapsed,
                "log_file": self.log_file_name,
                "progress": {
                    "round_cur": self.round_cur,
                    "round_total": self.round_total,
                    "round_done": self.round_done,
                    "round_target": self.round_target,
                },
                "live_avg_wave": self.live_avg_wave,
                "live_wins": self.live_wins,
                "counts": dict(self._counts_cache),
                "model": dict(self._model_cache),
                "env": dict(self._env_cache),
                "history": _read_history(out_dir),
                "recent_runs": list(self.recent_runs),
                "logs": new_logs,
                "next_log_seq": next_seq,
            }


def _make_handler(ctrl: DashboardController):
    html_bytes = UI_HTML.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, obj: Any, code: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            elif parsed.path == "/api/status":
                qs = urllib.parse.parse_qs(parsed.query)
                since = int((qs.get("since") or ["0"])[0])
                self._send_json(ctrl.status(since))
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            if self.path == "/api/start":
                try:
                    preset = json.loads(body.decode("utf-8") or "{}").get("preset", "stage2_d6")
                except Exception:
                    preset = "stage2_d6"
                ok = ctrl.start(str(preset))
                self._send_json({"ok": ok})
            elif self.path == "/api/stop":
                ctrl.stop()
                self._send_json({"ok": True})
            elif self.path == "/api/dr":
                self._send_json({"ok": ctrl.start_dr_only()})
            elif self.path == "/api/open-logs":
                LOG_DIR.mkdir(parents=True, exist_ok=True)
                if os.name == "nt":
                    os.startfile(str(LOG_DIR))
                self._send_json({"ok": True})
            elif self.path == "/api/heartbeat":
                ctrl.last_heartbeat = time.time()
                self._send_json({"ok": True})
            else:
                self.send_response(404)
                self.end_headers()

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Hakimi-ML Web Dashboard Launcher")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    ctrl = DashboardController()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(ctrl))
    port = srv.server_address[1]
    url = f"http://127.0.0.1:{port}/"

    if args.smoke_test:
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        time.sleep(0.5)
        import urllib.request

        html = urllib.request.urlopen(url, timeout=5).read().decode("utf-8")
        st = json.loads(urllib.request.urlopen(url + "api/status?since=0", timeout=5).read().decode("utf-8"))
        print(f"[Dashboard smoke] url={url} html_len={len(html)} history={len(st['history'])} running={st['running']} counts={st['counts']}")
        srv.shutdown()
        ctrl.shutdown()
        return

    server_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    server_thread.start()

    if not args.no_browser:
        edge = _find_edge_exe()
        if edge:
            profile_dir = Path(os.environ.get("LOCALAPPDATA", str(ROOT))) / "HakimiLauncherEdge"
            profile_dir.mkdir(parents=True, exist_ok=True)
            subprocess.Popen(
                [
                    edge,
                    f"--app={url}",
                    "--window-size=1320,860",
                    f"--user-data-dir={profile_dir}",
                    "--no-first-run",
                    "--no-default-browser-check",
                ],
                creationflags=_no_window_flags(),
            )
        else:
            import webbrowser

            webbrowser.open(url)

    # Auto-exit shortly after UI closes if no training is active.
    try:
        while True:
            time.sleep(2.0)
            if (not ctrl.running) and (time.time() - ctrl.last_heartbeat > 18.0):
                break
    except KeyboardInterrupt:
        pass
    finally:
        ctrl.shutdown()
        srv.shutdown()


if __name__ == "__main__":
    main()
