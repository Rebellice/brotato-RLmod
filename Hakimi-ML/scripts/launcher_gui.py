"""Graphical desktop launcher for Hakimi-ML RL training & diagnostics.

Zero external dependencies (stdlib tkinter). Preserves all safety guarantees of
``launch_rl.ps1``: only stops engineering Brotato processes under
``C:\\XboxGames\\Brotato\\``, restores ``runtime_config.json`` ``enabled=false``,
cleans isolated ``hakimi_ml.json`` configs, and writes full UTF-8 logs to
``Hakimi-ML/logs/``.

Usage::

    python scripts/launcher_gui.py
    python scripts/launcher_gui.py --smoke-test
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent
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

# Dark color palette (clean, low-glare coding theme)
BG = "#161922"
BG_CARD = "#1e2230"
BG_INPUT = "#262b3d"
BG_LOG = "#0f1218"
FG = "#e6e9f2"
FG_DIM = "#8f98b2"
ACCENT = "#5b8cff"
ACCENT_HOVER = "#749eff"
GREEN = "#4ad295"
YELLOW = "#f2c14e"
RED = "#ff6b6b"
CYAN = "#56d2e8"
BORDER = "#2f354a"

PRESETS: dict[str, dict[str, Any]] = {
    "stage2_d6": {
        "label": "[2] 阶段2 · 开海克斯 D6 自进化（推荐）",
        "kind": "stage2",
        "log_tag": "stage2_hex_d6",
        "workers": 12,
        "danger": 6,
        "rounds": 25,
        "runs_per_round": 48,
        "time_scale": 6.0,
        "watchdog_sec": 75.0,
        "port": 18765,
        "warmstart_target": 48,
        "warmstart_epochs": 35,
        "round_epochs": 35,
        "batch_size": 1024,
        "amp": "bf16",
        "lr": "2e-4",
        "warmstart_lr_scale": 0.10,
        "weight_decay": 0.02,
        "dropout": 0.25,
        "patience": 3,
        "d_model": 128,
        "n_layers": 2,
        "n_heads": 4,
        "ensemble_size": 5,
        "gpu_resident": True,
        "train_on_start": True,
        "fast_headless": True,
        "normal_prio": True,
        "auto_build_mod": True,
        "policy_device": "cpu",
        "temp_start": 0.10,
        "temp_end": 0.02,
        "eps_start": 0.10,
        "eps_end": 0.05,
        "ucb_beta": 0.15,
        "auto_dr_recent_runs": 1800,
        "dyna_sim_runs": 200,
        "dyna_pessimism": 0.25,
        "dyna_sim_weight": 0.10,
        "dyna_wm_refresh": 2,
        "keep_snapshots": 40,
    },
    "stage2_light": {
        "label": "[3] 阶段2 · 边玩边训轻量版 (6并发)",
        "kind": "stage2",
        "log_tag": "stage2_hex_d6_light",
        "workers": 6,
        "danger": 6,
        "rounds": 10,
        "runs_per_round": 24,
        "time_scale": 6.0,
        "watchdog_sec": 75.0,
        "port": 18765,
        "warmstart_target": 48,
        "warmstart_epochs": 35,
        "round_epochs": 35,
        "batch_size": 1024,
        "amp": "bf16",
        "lr": "2e-4",
        "warmstart_lr_scale": 0.10,
        "weight_decay": 0.02,
        "dropout": 0.25,
        "patience": 3,
        "d_model": 128,
        "n_layers": 2,
        "n_heads": 4,
        "ensemble_size": 5,
        "gpu_resident": True,
        "train_on_start": True,
        "fast_headless": True,
        "normal_prio": True,
        "auto_build_mod": True,
        "policy_device": "cpu",
        "temp_start": 0.10,
        "temp_end": 0.02,
        "eps_start": 0.10,
        "eps_end": 0.05,
        "ucb_beta": 0.15,
        "auto_dr_recent_runs": 1800,
        "dyna_sim_runs": 200,
        "dyna_pessimism": 0.25,
        "dyna_sim_weight": 0.10,
        "dyna_wm_refresh": 2,
        "keep_snapshots": 40,
    },
    "stage2_d8": {
        "label": "[4] 海克斯污染挑战 (Danger 8)",
        "kind": "stage2",
        "log_tag": "stage2_hex_d8",
        "workers": 12,
        "danger": 8,
        "rounds": 15,
        "runs_per_round": 32,
        "time_scale": 6.0,
        "watchdog_sec": 75.0,
        "port": 18765,
        "warmstart_target": 32,
        "warmstart_epochs": 35,
        "round_epochs": 35,
        "batch_size": 1024,
        "amp": "bf16",
        "lr": "2e-4",
        "warmstart_lr_scale": 0.10,
        "weight_decay": 0.02,
        "dropout": 0.25,
        "patience": 3,
        "d_model": 128,
        "n_layers": 2,
        "n_heads": 4,
        "ensemble_size": 5,
        "gpu_resident": True,
        "train_on_start": True,
        "fast_headless": True,
        "normal_prio": True,
        "auto_build_mod": True,
        "policy_device": "cpu",
        "temp_start": 0.10,
        "temp_end": 0.02,
        "eps_start": 0.10,
        "eps_end": 0.05,
        "ucb_beta": 0.15,
        "auto_dr_recent_runs": 1800,
        "dyna_sim_runs": 0,
        "dyna_pessimism": 0.25,
        "dyna_sim_weight": 0.10,
        "dyna_wm_refresh": 2,
        "keep_snapshots": 40,
    },
    "stage1_nohex": {
        "label": "[1] 阶段1 · 无海克斯纯 Pasha 底座",
        "kind": "stage1",
        "log_tag": "stage1_nohex_pasha",
        "workers": 6,
        "danger": 6,
        "rounds": 1,
        "runs_per_round": 150,
        "time_scale": 6.0,
        "watchdog_sec": 75.0,
        "port": 18765,
        "warmstart_target": 150,
        "warmstart_epochs": 35,
        "round_epochs": 35,
        "batch_size": 1024,
        "amp": "bf16",
        "lr": "3e-4",
        "warmstart_lr_scale": 0.10,
        "weight_decay": 0.02,
        "dropout": 0.25,
        "patience": 5,
        "d_model": 128,
        "n_layers": 2,
        "n_heads": 4,
        "ensemble_size": 5,
        "gpu_resident": True,
        "train_on_start": False,
        "fast_headless": True,
        "normal_prio": False,
        "auto_build_mod": True,
        "policy_device": "cpu",
        "temp_start": 0.0,
        "temp_end": 0.0,
        "eps_start": 0.0,
        "eps_end": 0.0,
        "ucb_beta": 0.0,
        "auto_dr_recent_runs": 0,
        "dyna_sim_runs": 0,
        "dyna_pessimism": 0.25,
        "dyna_sim_weight": 0.10,
        "dyna_wm_refresh": 2,
        "keep_snapshots": 40,
    },
}


def _find_python_exe() -> str:
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        cand = exe.with_name("python.exe")
        if cand.exists():
            return str(cand)
    return str(exe)


def _enable_dpi_awareness() -> None:
    if os.name == "nt":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


def _stop_xbox_brotato_only() -> int:
    """Force-terminate ONLY engineering Brotato instances under C:\\XboxGames\\Brotato\\."""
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
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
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
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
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
            creationflags=subprocess.CREATE_NO_WINDOW,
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


def _read_runtime_enabled() -> bool | None:
    if not RUNTIME_CFG.exists():
        return None
    try:
        return bool(json.loads(RUNTIME_CFG.read_text(encoding="utf-8")).get("enabled", False))
    except Exception:
        return None


def _fast_counts() -> tuple[int, int, int]:
    try:
        from scripts import fast_count_runs

        return (
            fast_count_runs.count_completed_fast(NOHEX_REPLAY, 6),
            fast_count_runs.count_completed_fast(D6_REPLAY, 6),
            fast_count_runs.count_completed_fast(D8_REPLAY, 8),
        )
    except Exception:
        return (0, 0, 0)


def _inspect_checkpoint_meta(ckpt_path: Path) -> dict[str, Any]:
    """Read compact metadata from a checkpoint safely without loading torch if missing."""
    if not ckpt_path.exists():
        return {"exists": False}
    st = ckpt_path.stat()
    info: dict[str, Any] = {
        "exists": True,
        "mtime": time.strftime("%m-%d %H:%M", time.localtime(st.st_mtime)),
        "size_mb": st.st_size / (1024 * 1024),
    }
    try:
        import torch

        obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            kw = obj.get("model_kwargs") or {}
            ens = obj.get("ensemble_state_dicts")
            info["ensemble_size"] = len(ens) if isinstance(ens, list) else int(obj.get("ensemble_size", 1))
            info["d_model"] = kw.get("d_model", "?")
            info["n_layers"] = kw.get("n_layers", "?")
            info["meta_feat_dim"] = kw.get("meta_feat_dim", 8)
            info["upgrade_reroll_mode"] = obj.get("upgrade_reroll_mode", "abs_q")
            info["val_loss"] = obj.get("val_loss")
            info["runs"] = (obj.get("dataset_stats") or {}).get("runs")
            info["dr_fit_info"] = obj.get("dr_fit_info")
    except Exception as exc:
        info["error"] = str(exc)
    return info


class HakimiLauncherGUI:
    def __init__(self, root: tk.Tk, *, smoke_test: bool = False) -> None:
        self.root = root
        self.smoke_test = smoke_test
        self.python_exe = _find_python_exe()
        self.proc: subprocess.Popen[str] | None = None
        self.log_fp = None
        self.log_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self.running = False
        self.stop_requested = False
        self.run_start_ts = 0.0
        self.nohex_count = 0
        self.d6_count = 0
        self.d8_count = 0
        self.latest_status_text = "待命中"

        self.root.title("Hakimi-ML 土豆兄弟 RL 训练启动器")
        self.root.geometry("1160x820")
        self.root.minsize(980, 680)
        self.root.configure(bg=BG)

        self._vars: dict[str, tk.Variable] = {}
        self.preset_key = tk.StringVar(value="stage2_d6")
        self.autoscroll_var = tk.BooleanVar(value=True)

        self._setup_styles()
        self._build_ui()
        self._apply_preset("stage2_d6")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.root.after(100, self._poll_logs)
        self.root.after(1000, self._tick_timer)
        self._refresh_status_async()

        if self.smoke_test:
            self.root.after(300, self._run_smoke_and_quit)

    def _setup_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(".", background=BG, foreground=FG, font=("Microsoft YaHei UI", 9))
        style.configure("Card.TFrame", background=BG_CARD, relief="flat")
        style.configure("Card.TLabel", background=BG_CARD, foreground=FG)
        style.configure("Dim.TLabel", background=BG_CARD, foreground=FG_DIM, font=("Microsoft YaHei UI", 8))
        style.configure("Title.TLabel", background=BG, foreground=FG, font=("Microsoft YaHei UI", 14, "bold"))
        style.configure("Sub.TLabel", background=BG, foreground=FG_DIM, font=("Microsoft YaHei UI", 9))
        style.configure("Badge.TLabel", background=BG_CARD, foreground=CYAN, font=("Microsoft YaHei UI", 9, "bold"))
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=BG_INPUT, foreground=FG_DIM, padding=(12, 6))
        style.map(
            "TNotebook.Tab",
            background=[("selected", BG_CARD)],
            foreground=[("selected", FG)],
        )
        style.configure(
            "TEntry",
            fieldbackground=BG_INPUT,
            foreground=FG,
            insertcolor=FG,
            bordercolor=BORDER,
            padding=3,
        )
        style.configure(
            "TCombobox",
            fieldbackground=BG_INPUT,
            background=BG_INPUT,
            foreground=FG,
            arrowcolor=FG,
            bordercolor=BORDER,
            padding=3,
        )
        style.map("TCombobox", fieldbackground=[("readonly", BG_INPUT)], foreground=[("readonly", FG)])
        style.configure("TCheckbutton", background=BG_CARD, foreground=FG)
        style.map("TCheckbutton", background=[("active", BG_CARD)])
        style.configure("Accent.TButton", background=ACCENT, foreground="#ffffff", font=("Microsoft YaHei UI", 9, "bold"), padding=(14, 7))
        style.map("Accent.TButton", background=[("active", ACCENT_HOVER), ("disabled", "#38415c")])
        style.configure("Danger.TButton", background="#c94a4a", foreground="#ffffff", font=("Microsoft YaHei UI", 9, "bold"), padding=(12, 7))
        style.map("Danger.TButton", background=[("active", "#e05b5b"), ("disabled", "#38415c")])
        style.configure("Ghost.TButton", background=BG_INPUT, foreground=FG, padding=(10, 6))
        style.map("Ghost.TButton", background=[("active", "#343b54")])

    def _build_ui(self) -> None:
        # Header
        hdr = tk.Frame(self.root, bg=BG, padx=14, pady=10)
        hdr.pack(fill="x")
        left_hdr = tk.Frame(hdr, bg=BG)
        left_hdr.pack(side="left", fill="x", expand=True)
        ttk.Label(left_hdr, text="Hakimi-ML 土豆兄弟 RL 训练启动器", style="Title.TLabel").pack(anchor="w")
        self.subtitle_lbl = ttk.Label(
            left_hdr,
            text="端到端纯 RL + Dyna 世界模型 + 自动 DR 去偏校准 + PBRL/LCB 不确定性保护",
            style="Sub.TLabel",
        )
        self.subtitle_lbl.pack(anchor="w", pady=(2, 0))
        self.btn_refresh = ttk.Button(hdr, text="刷新状态", style="Ghost.TButton", command=self._refresh_status_async)
        self.btn_refresh.pack(side="right", padx=(6, 0))

        # Status Cards
        cards = tk.Frame(self.root, bg=BG, padx=14)
        cards.pack(fill="x")
        for i in range(4):
            cards.columnconfigure(i, weight=1, uniform="card")

        self.card_counts = self._make_card(cards, 0, "回放池进度", "扫描中...")
        self.card_model = self._make_card(cards, 1, "当前正式模型 (rl_agent_best.pt)", "读取中...")
        self.card_env = self._make_card(cards, 2, "运行环境与安全检查", "检查中...")
        self.card_live = self._make_card(cards, 3, "本次运行状态", "待命中")

        # Main split: Left params | Right preview + logs
        body = tk.PanedWindow(
            self.root,
            orient="horizontal",
            bg=BG,
            sashwidth=6,
            sashrelief="flat",
            bd=0,
        )
        body.pack(fill="both", expand=True, padx=14, pady=10)

        left_pane = tk.Frame(body, bg=BG)
        right_pane = tk.Frame(body, bg=BG)
        body.add(left_pane, minsize=430, width=490)
        body.add(right_pane, minsize=500, width=640)

        # Preset selector card
        preset_card = ttk.Frame(left_pane, style="Card.TFrame", padding=10)
        preset_card.pack(fill="x", pady=(0, 8))
        ttk.Label(preset_card, text="模式预设（切换后可继续微调任意参数）", style="Dim.TLabel").pack(anchor="w")
        self.preset_combo = ttk.Combobox(
            preset_card,
            state="readonly",
            values=[PRESETS[k]["label"] for k in PRESETS],
        )
        self.preset_combo.pack(fill="x", pady=(4, 0))
        self.preset_combo.bind("<<ComboboxSelected>>", self._on_preset_selected)

        # Parameter Tabs
        nb = ttk.Notebook(left_pane)
        nb.pack(fill="both", expand=True)

        tab_run = ttk.Frame(nb, style="Card.TFrame", padding=10)
        tab_train = ttk.Frame(nb, style="Card.TFrame", padding=10)
        tab_rl = ttk.Frame(nb, style="Card.TFrame", padding=10)
        nb.add(tab_run, text="并发与运行")
        nb.add(tab_train, text="训练与显存")
        nb.add(tab_rl, text="探索 / Dyna / 防乱刷")

        self._add_fields(
            tab_run,
            [
                ("workers", "并发 Worker 数", "int", "推荐 12（轻量 6）"),
                ("danger", "目标难度 Danger", "int", "6=D6 海克斯 / 8=D8 挑战"),
                ("rounds", "自进化轮数 Rounds", "int", "仅阶段 2 生效"),
                ("runs_per_round", "每轮采集局数", "int", "凑够即触发 GPU 训练"),
                ("time_scale", "物理加速倍率", "str", "工程版目标倍率（默认 6.0）"),
                ("watchdog_sec", "卡死看门狗 (秒)", "str", "超时自动重拉 worker"),
                ("port", "本地服务端口", "int", "默认 18765"),
                ("warmstart_target", "热启动最低局数", "int", "不足时先采满"),
                ("fast_headless", "极速无渲染 (--fast-headless)", "bool", "大幅降显存与 CPU"),
                ("normal_prio", "正常进程优先级 (--normal-prio)", "bool", "防 Windows 调度饿死"),
                ("auto_build_mod", "启动前自动打包工程版 Mod", "bool", "调用 build_mod.py"),
            ],
        )
        self._add_fields(
            tab_train,
            [
                ("warmstart_epochs", "热启动轮次 (Round 0)", "int", "配合 early stopping"),
                ("round_epochs", "每轮训练 Epochs", "int", "早停自动收尾"),
                ("batch_size", "Batch Size", "int", "9070 XT 推荐 1024"),
                ("amp", "混合精度 AMP", "combo:bf16,fp16,auto,off", "bf16 最快最稳"),
                ("lr", "基础学习率 LR", "str", "默认 2e-4"),
                ("warmstart_lr_scale", "续训 LR 缩放", "str", "0.10 → 实际 2e-5"),
                ("weight_decay", "权重衰减 Weight Decay", "str", "防过拟合"),
                ("dropout", "Dropout", "str", "默认 0.25"),
                ("patience", "早停 Patience", "int", "连续不降则停"),
                ("d_model", "隐层维度 d_model", "int", "默认 128（换维需重训）"),
                ("n_layers", "Transformer 层数", "int", "默认 2"),
                ("n_heads", "注意力头数", "int", "默认 4"),
                ("ensemble_size", "集成成员数", "int", "默认 5（支持不确定性投票）"),
                ("policy_device", "推理设备", "combo:cpu,cuda,auto", "12 并发推荐 cpu"),
                ("gpu_resident", "显存常驻缓存 (--gpu-resident)", "bool", "超预算自动回落 CPU"),
                ("train_on_start", "启动即后台训一轮 (Round 0)", "bool", "边采边训"),
            ],
        )
        self._add_fields(
            tab_rl,
            [
                ("auto_dr_recent_runs", "每轮自动 DR 去偏窗口 (局)", "int", "默认 1800；0=关闭"),
                ("temp_start", "温度起点 temp_start", "str", "前期探索温度"),
                ("temp_end", "温度终点 temp_end", "str", "后期趋近贪心"),
                ("eps_start", "随机率起点 eps_start", "str", "默认 0.10"),
                ("eps_end", "随机率终点 eps_end", "str", "默认 0.05"),
                ("ucb_beta", "UCB 探索系数", "str", "默认 0.15"),
                ("dyna_sim_runs", "Dyna 世界模型推演局数", "int", "0=关闭模拟"),
                ("dyna_pessimism", "Dyna 悲观惩罚", "str", "默认 0.25"),
                ("dyna_sim_weight", "Dyna 样本权重", "str", "真实=1.0，模拟=0.10"),
                ("dyna_wm_refresh", "世界模型刷新间隔 (轮)", "int", "每 N 轮重训 WM"),
                ("keep_snapshots", "保留历史快照数", "int", "自动清理最旧快照"),
            ],
        )
        # Fixed policy protection info box
        prot = tk.Label(
            tab_rl,
            text=(
                "内置纯 RL 保护（代码默认启用，零硬编码 if/else）：\n"
                "• upgrade_reroll_mode = adv_paid（扣除刷价后算净优势）\n"
                "• upgrade_reroll_pess_beta = 1.5（5 集成意见分歧大时自动保守）\n"
                "• gold / economy_ratio 已解冻，让 Q(s) 看得到花钱成本\n"
                "• 每轮训练完自动执行 fit_upgrade_reroll_dr.py（~23s，失败仅告警）"
            ),
            bg="#182334",
            fg=CYAN,
            justify="left",
            anchor="w",
            padx=8,
            pady=7,
            font=("Microsoft YaHei UI", 8),
        )
        prot.grid(row=20, column=0, columnspan=3, sticky="ew", pady=(10, 0))

        # Action bar on left pane
        btns = tk.Frame(left_pane, bg=BG, pady=8)
        btns.pack(fill="x")
        self.btn_start = ttk.Button(btns, text="开始训练", style="Accent.TButton", command=self._on_start)
        self.btn_start.pack(side="left", padx=(0, 6))
        self.btn_stop = ttk.Button(btns, text="安全停止", style="Danger.TButton", command=self._on_stop, state="disabled")
        self.btn_stop.pack(side="left", padx=(0, 6))
        self.btn_dr_only = ttk.Button(btns, text="仅校准 DR 头", style="Ghost.TButton", command=self._on_dr_only)
        self.btn_dr_only.pack(side="left", padx=(0, 6))
        self.btn_open_logs = ttk.Button(btns, text="打开日志目录", style="Ghost.TButton", command=self._on_open_logs)
        self.btn_open_logs.pack(side="right")

        # Right pane: command preview + live log
        prev_card = ttk.Frame(right_pane, style="Card.TFrame", padding=8)
        prev_card.pack(fill="x", pady=(0, 8))
        prev_hdr = tk.Frame(prev_card, bg=BG_CARD)
        prev_hdr.pack(fill="x")
        ttk.Label(prev_hdr, text="即将执行的命令预览（参数变更实时同步）", style="Dim.TLabel").pack(side="left")
        ttk.Button(prev_hdr, text="复制命令", style="Ghost.TButton", command=self._on_copy_cmd).pack(side="right")
        self.cmd_text = tk.Text(
            prev_card,
            height=4,
            bg=BG_LOG,
            fg="#a7b8e8",
            relief="flat",
            wrap="word",
            font=("Consolas", 9),
            padx=6,
            pady=5,
        )
        self.cmd_text.pack(fill="x", pady=(5, 0))
        self.cmd_text.configure(state="disabled")

        log_card = ttk.Frame(right_pane, style="Card.TFrame", padding=8)
        log_card.pack(fill="both", expand=True)
        log_hdr = tk.Frame(log_card, bg=BG_CARD)
        log_hdr.pack(fill="x")
        ttk.Label(log_hdr, text="实时运行日志", style="Dim.TLabel").pack(side="left")
        ttk.Button(log_hdr, text="清空", style="Ghost.TButton", command=self._on_clear_log).pack(side="right", padx=(6, 0))
        ttk.Checkbutton(log_hdr, text="自动滚到底部", variable=self.autoscroll_var).pack(side="right")

        log_wrap = tk.Frame(log_card, bg=BG_LOG)
        log_wrap.pack(fill="both", expand=True, pady=(5, 0))
        self.log_text = tk.Text(
            log_wrap,
            bg=BG_LOG,
            fg=FG,
            relief="flat",
            wrap="word",
            font=("Consolas", 9),
            padx=8,
            pady=6,
            insertbackground=FG,
        )
        sb = ttk.Scrollbar(log_wrap, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log_text.pack(side="left", fill="both", expand=True)
        self.log_text.tag_configure("dim", foreground=FG_DIM)
        self.log_text.tag_configure("ok", foreground=GREEN)
        self.log_text.tag_configure("warn", foreground=YELLOW)
        self.log_text.tag_configure("err", foreground=RED)
        self.log_text.tag_configure("cyan", foreground=CYAN)
        self.log_text.configure(state="disabled")

        self.log_file_lbl = ttk.Label(log_card, text="日志文件: （未启动）", style="Dim.TLabel")
        self.log_file_lbl.pack(anchor="w", pady=(5, 0))

    def _make_card(self, parent: tk.Widget, col: int, title: str, initial: str) -> ttk.Label:
        frame = ttk.Frame(parent, style="Card.TFrame", padding=(10, 8))
        frame.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 6, 0))
        ttk.Label(frame, text=title, style="Dim.TLabel").pack(anchor="w")
        val = ttk.Label(frame, text=initial, style="Card.TLabel", font=("Microsoft YaHei UI", 9, "bold"), justify="left")
        val.pack(anchor="w", pady=(3, 0))
        return val

    def _add_fields(self, parent: ttk.Frame, specs: list[tuple[str, str, str, str]]) -> None:
        parent.columnconfigure(1, weight=1)
        row = 0
        for key, label, ftype, hint in specs:
            if ftype == "bool":
                var: tk.Variable = tk.BooleanVar(value=False)
                self._vars[key] = var
                cb = ttk.Checkbutton(parent, text=label, variable=var)
                cb.grid(row=row, column=0, columnspan=2, sticky="w", pady=3)
                ttk.Label(parent, text=hint, style="Dim.TLabel").grid(row=row, column=2, sticky="w", padx=(8, 0))
            else:
                ttk.Label(parent, text=label, style="Card.TLabel").grid(row=row, column=0, sticky="w", pady=3, padx=(0, 8))
                var = tk.StringVar(value="")
                self._vars[key] = var
                if ftype.startswith("combo:"):
                    opts = ftype.split(":", 1)[1].split(",")
                    w = ttk.Combobox(parent, textvariable=var, values=opts, state="readonly", width=12)
                else:
                    w = ttk.Entry(parent, textvariable=var, width=14)
                w.grid(row=row, column=1, sticky="ew", pady=3)
                ttk.Label(parent, text=hint, style="Dim.TLabel").grid(row=row, column=2, sticky="w", padx=(8, 0))
            var.trace_add("write", lambda *_: self._update_cmd_preview())
            row += 1

    def _on_preset_selected(self, _evt: Any = None) -> None:
        lbl = self.preset_combo.get()
        for k, v in PRESETS.items():
            if v["label"] == lbl:
                self._apply_preset(k)
                break

    def _apply_preset(self, key: str) -> None:
        preset = PRESETS[key]
        self.preset_key.set(key)
        self.preset_combo.set(preset["label"])
        for field, var in self._vars.items():
            if field in preset:
                val = preset[field]
                if isinstance(var, tk.BooleanVar):
                    var.set(bool(val))
                else:
                    var.set(str(val))
        self._update_cmd_preview()

    def _get_int(self, key: str, default: int, lo: int = 0, hi: int = 100000) -> int:
        try:
            v = int(float(str(self._vars[key].get()).strip()))
            return max(lo, min(hi, v))
        except Exception:
            return default

    def _get_float_str(self, key: str, default: str) -> str:
        raw = str(self._vars[key].get()).strip()
        try:
            float(raw)
            return raw
        except Exception:
            return default

    def _build_stage_commands(self) -> tuple[list[tuple[str, list[str]]], str]:
        p = PRESETS[self.preset_key.get()]
        kind = p["kind"]
        danger = self._get_int("danger", 6, 1, 8)
        workers = self._get_int("workers", 12, 1, 16)
        time_scale = self._get_float_str("time_scale", "6.0")
        watchdog = self._get_float_str("watchdog_sec", "75")
        port = self._get_int("port", 18765, 1024, 65535)
        fast_headless = bool(self._vars["fast_headless"].get())
        normal_prio = bool(self._vars["normal_prio"].get())
        gpu_res = bool(self._vars["gpu_resident"].get())
        amp = str(self._vars["amp"].get() or "bf16")
        stages: list[tuple[str, list[str]]] = []

        if kind == "stage1":
            need = max(0, STAGE1_TARGET - self.nohex_count)
            if need > 0:
                c_args = [
                    self.python_exe, "-u", "scripts/start_collect.py",
                    "--port", str(port),
                    "--time-scale", time_scale,
                    "--danger", str(danger),
                    "--mode", "pasha",
                    "--epsilon", "0.0",
                    "--temperature", "0.0",
                    "--data-dir", "data_rl/replay_nohex_pasha",
                    "--max-runs", str(need),
                    "--exe", str(EXE_PATH),
                    "--workers", str(workers),
                    "--no-hextech",
                    "--watchdog-sec", watchdog,
                ]
                if fast_headless:
                    c_args.append("--fast-headless")
                if normal_prio:
                    c_args.append("--normal-prio")
                stages.append((f"阶段1-采集: 无海克斯纯 Pasha 还需 {need} 局", c_args))
            t_args = [
                self.python_exe, "-u", "scripts/train_rl.py",
                "--episodes-dirs", "data_rl/replay_nohex_pasha",
                "--out-dir", "checkpoints_rl_nohex",
                "--target-danger", str(danger),
                "--epochs", str(self._get_int("warmstart_epochs", 35, 1, 500)),
                "--batch-size", str(self._get_int("batch_size", 1024, 16, 8192)),
                "--amp", amp,
                "--lr", self._get_float_str("lr", "3e-4"),
                "--weight-decay", self._get_float_str("weight_decay", "0.02"),
                "--tau", "0.70",
                "--gamma", "0.96",
                "--dropout", self._get_float_str("dropout", "0.25"),
                "--d-model", str(self._get_int("d_model", 128, 32, 512)),
                "--n-layers", str(self._get_int("n_layers", 2, 1, 8)),
                "--n-heads", str(self._get_int("n_heads", 4, 1, 16)),
                "--ensemble-size", str(self._get_int("ensemble_size", 5, 1, 16)),
                "--patience", str(self._get_int("patience", 5, 1, 50)),
                "--gpu-resident" if gpu_res else "--no-gpu-resident",
            ]
            stages.append(("阶段1-预训练: 无海克斯 5 集成底座", t_args))
            return stages, p["log_tag"]

        if danger == 8:
            replay_dir, out_dir, tag = "data_rl/replay_d8", "checkpoints_rl_d8", "stage2_hex_d8"
        else:
            replay_dir = "data_rl/replay"
            out_dir = "checkpoints_rl"
            tag = p["log_tag"]

        args = [
            self.python_exe, "-u", "scripts/rl_loop.py",
            "--async-pipeline",
            "--replay-dir", replay_dir,
            "--out-dir", out_dir,
            "--exe", str(EXE_PATH),
            "--workers", str(workers),
            "--port", str(port),
            "--time-scale", time_scale,
            "--danger", str(danger),
            "--warmstart-target", str(self._get_int("warmstart_target", 48, 1, 5000)),
            "--warmstart-epochs", str(self._get_int("warmstart_epochs", 35, 1, 500)),
            "--rounds", str(self._get_int("rounds", 25, 1, 500)),
            "--runs-per-round", str(self._get_int("runs_per_round", 48, 1, 1000)),
            "--round-epochs", str(self._get_int("round_epochs", 35, 1, 500)),
            "--d-model", str(self._get_int("d_model", 128, 32, 512)),
            "--n-layers", str(self._get_int("n_layers", 2, 1, 8)),
            "--n-heads", str(self._get_int("n_heads", 4, 1, 16)),
            "--ensemble-size", str(self._get_int("ensemble_size", 5, 1, 16)),
            "--dropout", self._get_float_str("dropout", "0.25"),
            "--weight-decay", self._get_float_str("weight_decay", "0.02"),
            "--patience", str(self._get_int("patience", 3, 1, 50)),
            "--lr", self._get_float_str("lr", "2e-4"),
            "--warmstart-lr-scale", self._get_float_str("warmstart_lr_scale", "0.10"),
            "--batch-size", str(self._get_int("batch_size", 1024, 16, 8192)),
            "--amp", amp,
            "--ucb-beta", self._get_float_str("ucb_beta", "0.15"),
            "--policy-device", str(self._vars["policy_device"].get() or "cpu"),
            "--gpu-resident" if gpu_res else "--no-gpu-resident",
            "--dyna-sim-runs", str(self._get_int("dyna_sim_runs", 200, 0, 5000)),
            "--dyna-pessimism", self._get_float_str("dyna_pessimism", "0.25"),
            "--dyna-sim-weight", self._get_float_str("dyna_sim_weight", "0.10"),
            "--dyna-wm-refresh", str(self._get_int("dyna_wm_refresh", 2, 1, 50)),
            "--auto-dr-recent-runs", str(self._get_int("auto_dr_recent_runs", 1800, 0, 20000)),
            "--keep-snapshots", str(self._get_int("keep_snapshots", 40, 0, 500)),
            "--temp-start", self._get_float_str("temp_start", "0.10"),
            "--temp-end", self._get_float_str("temp_end", "0.02"),
            "--eps-start", self._get_float_str("eps_start", "0.10"),
            "--eps-end", self._get_float_str("eps_end", "0.05"),
            "--watchdog-sec", watchdog,
        ]
        if bool(self._vars["train_on_start"].get()):
            args.insert(args.index("--replay-dir"), "--train-on-start")
        if fast_headless:
            args.append("--fast-headless")
        if normal_prio:
            args.append("--normal-prio")
        if danger == 6 and (ROOT / "data_rl" / "replay_reroll_quarantine" / "episodes").exists():
            args.extend(["--wm-extra-dirs", "data_rl/replay_reroll_quarantine/episodes"])
        out_best = ROOT / out_dir / "rl_agent_best.pt"
        if (not out_best.exists()) and NOHEX_BEST.exists():
            args.extend(["--init-checkpoint", "checkpoints_rl_nohex/rl_agent_best.pt"])
        stages.append((f"阶段2: 开海克斯自进化 (workers={workers}, D{danger})", args))
        return stages, tag

    def _update_cmd_preview(self) -> None:
        try:
            stages, _ = self._build_stage_commands()
            lines = [f"# {lbl}\n" + " ".join(argv) for lbl, argv in stages]
            text = "\n\n".join(lines)
        except Exception as exc:
            text = f"参数预览失败: {exc}"
        self.cmd_text.configure(state="normal")
        self.cmd_text.delete("1.0", "end")
        self.cmd_text.insert("1.0", text)
        self.cmd_text.configure(state="disabled")

    def _append_log(self, msg: str, tag: str | None = None) -> None:
        if tag is None:
            if any(k in msg for k in ("Traceback", "Error:", "ERROR", "失败", "中止")):
                tag = "err"
            elif any(k in msg for k in ("WARNING", "WARN", "提示", "已安全关闭", "跳过")):
                tag = "warn"
            elif any(k in msg for k in ("HOT-RELOADED", "[完成]", "saved best checkpoint")):
                tag = "ok"
            elif any(k in msg for k in ("[dr r=", "[fit_dr", "[步骤", "[summary]", "[rl_cache]")):
                tag = "cyan"
            elif msg.startswith("[清理]"):
                tag = "dim"
        self.log_text.configure(state="normal")
        if tag:
            self.log_text.insert("end", msg + "\n", tag)
        else:
            self.log_text.insert("end", msg + "\n")
        # Keep log buffer bounded so long sessions stay snappy.
        if int(self.log_text.index("end-1c").split(".")[0]) > 4000:
            self.log_text.delete("1.0", "500.0")
        if self.autoscroll_var.get():
            self.log_text.see("end")
        self.log_text.configure(state="disabled")

        if self.log_fp is not None:
            try:
                self.log_fp.write(msg + "\n")
                self.log_fp.flush()
            except Exception:
                pass

    def _poll_logs(self) -> None:
        try:
            for _ in range(200):
                msg, tag = self.log_queue.get_nowait()
                if tag == "__STATE__":
                    self._apply_live_line_state(msg)
                elif tag == "__DONE__":
                    self._finish_run(msg)
                elif tag == "__STATUS__":
                    data = json.loads(msg)
                    self._apply_status_cards(data)
                else:
                    self._append_log(msg, tag or None)
        except queue.Empty:
            pass
        self.root.after(80, self._poll_logs)

    def _apply_live_line_state(self, line: str) -> None:
        m = re.search(r"HOT-RELOADED round (\d+/\d+):.*round_avg_w=([0-9.]+).*val_loss=([0-9.]+)", line)
        if m:
            self.latest_status_text = f"轮次 {m.group(1)} | 当轮均波 {m.group(2)} | val={m.group(3)}"
            return
        m2 = re.search(r"runs=(\d+).*avg_final_wave=([0-9.]+)", line)
        if m2:
            self.latest_status_text = f"已完 {m2.group(1)} 局 | 均波 {m2.group(2)}"
            return
        if "[fit_dr" in line and "saved adv_paid" in line:
            self.latest_status_text = "刚完成 DR 去偏校准，准备热加载..."

    def _tick_timer(self) -> None:
        if self.running and self.run_start_ts > 0:
            el = int(time.time() - self.run_start_ts)
            hh, rem = divmod(el, 3600)
            mm, ss = divmod(rem, 60)
            self.card_live.configure(text=f"运行中  {hh:02d}:{mm:02d}:{ss:02d}\n{self.latest_status_text}")
        self.root.after(1000, self._tick_timer)

    def _refresh_status_async(self) -> None:
        def _worker() -> None:
            nohex_n, d6_n, d8_n = _fast_counts()
            meta = _inspect_checkpoint_meta(ROOT / "checkpoints_rl" / "rl_agent_best.pt")
            wm_exists = (ROOT / "checkpoints_rl" / "world_model_best.pt").exists()
            cache_exists = (ROOT / "checkpoints_rl" / "rl_cache" / "manifest.json").exists()
            payload = {
                "nohex": nohex_n,
                "d6": d6_n,
                "d8": d8_n,
                "nohex_ckpt": NOHEX_BEST.exists(),
                "meta": meta,
                "wm": wm_exists,
                "cache": cache_exists,
                "notex": NO_TEX_PCK.exists(),
                "gamepp": _is_gamepp_running(),
                "rt_enabled": _read_runtime_enabled(),
                "xbox_procs": _count_xbox_brotato(),
            }
            self.log_queue.put((json.dumps(payload), "__STATUS__"))

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_status_cards(self, d: dict[str, Any]) -> None:
        self.nohex_count = int(d["nohex"])
        self.d6_count = int(d["d6"])
        self.d8_count = int(d["d8"])
        nh_tag = "已就绪" if d["nohex_ckpt"] else "未生成"
        self.card_counts.configure(
            text=f"阶段1 Pasha: {self.nohex_count}/{STAGE1_TARGET} [{nh_tag}]\n"
                 f"海克斯 D6: {self.d6_count} 局  |  D8: {self.d8_count} 局"
        )
        m = d["meta"]
        if not m.get("exists"):
            self.card_model.configure(text="未找到 rl_agent_best.pt\n启动时将自动初始化")
        elif "error" in m:
            self.card_model.configure(text=f"读取失败: {m['error'][:36]}")
        else:
            dr = m.get("dr_fit_info")
            dr_txt = f"DR:{dr.get('fitted_at', '')[5:16]}" if isinstance(dr, dict) else "DR:已校准(旧)"
            vl = f"{m['val_loss']:.4f}" if isinstance(m.get("val_loss"), (int, float)) else "?"
            self.card_model.configure(
                text=f"{m['ensemble_size']}集成 d={m['d_model']} L={m['n_layers']} | {m['upgrade_reroll_mode']}\n"
                     f"val={vl} | {dr_txt} | {m['mtime']}"
            )
        rt = "开启" if d["rt_enabled"] else ("关闭" if d["rt_enabled"] is False else "?")
        gpp = "运行中(占CPU!)" if d["gamepp"] else "未运行"
        self.card_env.configure(
            text=f"WM:{'有' if d['wm'] else '无'} 缓存:{'有' if d['cache'] else '无'} 假贴图:{'有' if d['notex'] else '缺'}\n"
                 f"cfg:{rt} | 工程版:{d['xbox_procs']} | GamePP:{gpp}"
        )
        self._update_cmd_preview()

    def _start_pipeline(self, stages: list[tuple[str, list[str]]], log_tag: str) -> None:
        if self.running:
            return
        self.running = True
        self.stop_requested = False
        self.run_start_ts = time.time()
        self.latest_status_text = "准备启动..."
        self.btn_start.configure(state="disabled")
        self.btn_dr_only.configure(state="disabled")
        self.btn_stop.configure(state="normal")

        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = LOG_DIR / f"train_{time.strftime('%Y%m%d_%H%M%S')}_{log_tag}.log"
        self.log_fp = log_path.open("w", encoding="utf-8")
        self.log_file_lbl.configure(text=f"日志文件: {log_path}")

        auto_build = bool(self._vars["auto_build_mod"].get()) and log_tag != "dr_calibrate"

        def _runner() -> None:
            exit_code = 0
            try:
                if _is_gamepp_running():
                    self.log_queue.put(("[提示] 检测到 GamePPLite 正在运行，建议将其屏蔽 C:\\XboxGames\\Brotato\\Brotato.exe 以免白吃 CPU。", "warn"))
                killed = _stop_xbox_brotato_only()
                if killed > 0:
                    self.log_queue.put((f"[清理] 已安全关闭 {killed} 个残留工程版 Brotato 进程（未触碰 Steam 版）。", "warn"))
                if not NO_TEX_PCK.exists():
                    self.log_queue.put(("[准备] 未检测到 no_textures.pck，正在生成...", "cyan"))
                    rc = self._run_subproc([self.python_exe, "-u", "scripts/build_no_textures_pck.py"], cwd=ROOT)
                    if rc != 0:
                        exit_code = rc
                        return
                if auto_build and BUILD_MOD_PY.exists():
                    self.log_queue.put(("[准备] 正在打包最新工程版 Mod (build_mod.py)...", "cyan"))
                    rc = self._run_subproc([self.python_exe, "-u", str(BUILD_MOD_PY)], cwd=REPO_ROOT)
                    if rc != 0:
                        self.log_queue.put((f"[中止] build_mod.py 打包失败 (exit={rc})", "err"))
                        exit_code = rc
                        return
                for idx, (lbl, argv) in enumerate(stages, 1):
                    if self.stop_requested:
                        exit_code = -1
                        break
                    self.log_queue.put((f"\n[步骤 {idx}/{len(stages)}] {lbl}", "cyan"))
                    rc = self._run_subproc(argv, cwd=ROOT)
                    exit_code = rc
                    if rc != 0:
                        if not self.stop_requested:
                            self.log_queue.put((f"[中止] 第 {idx} 步退出码非 0: {rc}", "err"))
                        break
            except Exception as exc:
                self.log_queue.put((f"[异常] {exc}", "err"))
                exit_code = 1
            finally:
                k2 = _stop_xbox_brotato_only()
                if k2 > 0:
                    self.log_queue.put((f"[清理] 已安全关闭 {k2} 个工程版 Brotato 进程。", "dim"))
                _restore_runtime_state()
                self.log_queue.put(("[清理] 已恢复 runtime_config.json enabled=false 并清理隔离配置。", "dim"))
                msg = "已手动停止" if self.stop_requested else ("全部完成" if exit_code == 0 else f"结束 (exit={exit_code})")
                self.log_queue.put((msg, "__DONE__"))

        threading.Thread(target=_runner, daemon=True).start()

    def _run_subproc(self, argv: list[str], *, cwd: Path) -> int:
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.proc = subprocess.Popen(
            argv,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=flags,
        )
        assert self.proc.stdout is not None
        for raw in self.proc.stdout:
            line = raw.rstrip("\r\n")
            if line:
                self.log_queue.put((line, ""))
                self.log_queue.put((line, "__STATE__"))
        rc = self.proc.wait()
        self.proc = None
        return int(rc)

    def _finish_run(self, summary_msg: str) -> None:
        self.running = False
        self.stop_requested = False
        if self.log_fp is not None:
            try:
                self.log_fp.close()
            except Exception:
                pass
            self.log_fp = None
        self.btn_start.configure(state="normal")
        self.btn_dr_only.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.card_live.configure(text=summary_msg)
        self._append_log(f"\n[{summary_msg}]", "ok" if "完成" in summary_msg else "warn")
        self._refresh_status_async()

    def _on_start(self) -> None:
        stages, tag = self._build_stage_commands()
        self._start_pipeline(stages, tag)

    def _kill_proc_tree(self, proc: subprocess.Popen[str] | None) -> None:
        if proc is None or proc.poll() is not None:
            return
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                    timeout=8,
                )
                return
            except Exception:
                pass
        try:
            proc.terminate()
        except Exception:
            pass

    def _on_dr_only(self) -> None:
        danger = self._get_int("danger", 6, 1, 8)
        out_dir = "checkpoints_rl_d8" if danger == 8 else "checkpoints_rl"
        replay_dir = "data_rl/replay_d8" if danger == 8 else "data_rl/replay"
        ckpt = ROOT / out_dir / "rl_agent_best.pt"
        if not ckpt.exists():
            messagebox.showwarning("提示", f"未找到 {out_dir}/rl_agent_best.pt")
            return
        dr_runs = max(100, self._get_int("auto_dr_recent_runs", 1800, 0, 20000))
        argv = [
            self.python_exe, "-u", "scripts/fit_upgrade_reroll_dr.py",
            "--base-checkpoint", str(ckpt),
            "--out-checkpoint", str(ckpt),
            "--episodes-dirs", replay_dir,
            "--cache-dir", f"{out_dir}/rl_cache",
            "--max-recent-runs", str(dr_runs),
            "--target-danger", str(danger),
        ]
        self._start_pipeline([(f"单独校准 D{danger} 升级刷新 DR 头 (最近 {dr_runs} 局)", argv)], "dr_calibrate")

    def _on_stop(self) -> None:
        if not self.running:
            return
        self.stop_requested = True
        self.btn_stop.configure(state="disabled")
        self._append_log("[停止] 正在安全终止训练进程树并清理工程版 Brotato...", "warn")
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        threading.Thread(target=self._force_kill_after_delay, args=(proc,), daemon=True).start()

    def _force_kill_after_delay(self, proc: subprocess.Popen[str] | None) -> None:
        time.sleep(2.0)
        self._kill_proc_tree(proc)
        _stop_xbox_brotato_only()

    def _on_open_logs(self) -> None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(LOG_DIR))

    def _on_copy_cmd(self) -> None:
        text = self.cmd_text.get("1.0", "end").strip()
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self._append_log("[提示] 已复制命令到剪贴板。", "dim")

    def _on_clear_log(self) -> None:
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _on_close(self) -> None:
        if self.running:
            if not messagebox.askyesno("正在训练", "当前仍有训练在运行。确定安全停止并退出启动器吗？"):
                return
            self.stop_requested = True
            self._kill_proc_tree(self.proc)
            _stop_xbox_brotato_only()
            _restore_runtime_state()
        self.root.destroy()

    def _run_smoke_and_quit(self) -> None:
        stages, tag = self._build_stage_commands()
        print(f"[GUI smoke] preset={self.preset_key.get()} tag={tag} stages={len(stages)}")
        print(f"[GUI smoke] preview_len={len(self.cmd_text.get('1.0', 'end'))}")
        print(f"[GUI smoke] cmd0={' '.join(stages[0][1][:12])} ...")
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Hakimi-ML GUI Launcher")
    parser.add_argument("--smoke-test", action="store_true", help="Initialize GUI, print preview summary, and exit")
    args = parser.parse_args()
    _enable_dpi_awareness()
    root = tk.Tk()
    HakimiLauncherGUI(root, smoke_test=bool(args.smoke_test))
    root.mainloop()


if __name__ == "__main__":
    main()
