"""Asyncio NDJSON TCP server for Hakimi-ML (Phase 0 collection + decisions).

Implements the v1 protocol documented in ``PROTOCOL.md``.  Every request is a
single UTF-8 JSON object per line.  Per-run trajectories are appended to
``data/episodes/<run_id>.jsonl`` and optional combat-step buffers are flushed to
``data/combat/<run_id>_w<wave>.npz`` on ``wave_end``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .catalog import HextechCatalog, load_catalog
from .policies import CollectorPolicy

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18765
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _safe_run_id(run_id: Any) -> str:
    text = str(run_id or "unknown")
    return re.sub(r"[^A-Za-z0-9._-]", "_", text) or "unknown"


def _num(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


class HakimiMLServer:
    """NDJSON TCP server exposing all Hakimi-ML v1 protocol messages."""

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        *,
        mode: str = "collect",
        time_scale: float = 4.0,
        target_chars: list[str] | tuple[str, ...] | str | None = None,
        target_danger: int = 5,
        epsilon: float = 0.15,
        temperature: float = 1.0,
        collect_combat: bool = False,
        autoloop: bool = True,
        max_waves: int = 0,
        max_runs: int = 0,
        checkpoint: str | Path | None = None,
        prior_blend: float = 0.20,
        wean_alpha: float = 0.0,
        explore_weapons: bool = False,
        headless_render: bool = False,
        drain_active: bool = False,
        drain_timeout_sec: float = 120.0,
        drain_min_wave: int = 3,
        policy_device: str = "auto",
        ucb_beta: float = 0.0,
        allow_upgrade_reroll: bool = True,
        on_run_end: Any = None,
        data_dir: str | Path | None = None,
        catalog: HextechCatalog | None = None,
        policy: CollectorPolicy | None = None,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.mode = str(mode)
        self.time_scale = float(time_scale)
        if isinstance(target_chars, str):
            parsed_chars = [s for s in re.split(r"[,\s]+", target_chars.strip()) if s]
            self.target_chars = parsed_chars or None
        elif target_chars:
            self.target_chars = [str(c) for c in target_chars]
        else:
            self.target_chars = None
        self.target_danger = int(target_danger)
        self.epsilon = float(epsilon)
        self.temperature = float(temperature)
        self.collect_combat = bool(collect_combat)
        self.autoloop = bool(autoloop)
        self.max_waves = max(0, int(max_waves))
        self.max_runs = max(0, int(max_runs))
        self.checkpoint = str(checkpoint) if checkpoint else None
        self.prior_blend = float(prior_blend)
        self.wean_alpha = float(wean_alpha)
        self.explore_weapons = bool(explore_weapons)
        self.headless_render = bool(headless_render)
        self.drain_active = bool(drain_active)
        self.drain_timeout_sec = max(1.0, float(drain_timeout_sec))
        self.drain_min_wave = max(1, int(drain_min_wave))
        self.policy_device = str(policy_device or "auto")
        self.ucb_beta = float(ucb_beta)
        self.allow_upgrade_reroll = bool(allow_upgrade_reroll)
        self.on_run_end = on_run_end
        self._waves_seen = 0
        self._runs_completed = 0
        self._run_wins = 0
        self._final_wave_sum = 0.0
        self._stop_event: asyncio.Event | None = None
        self._draining = False
        self._drain_run_ids: set[str] = set()
        self._drain_timer: Any = None
        self.last_activity_ts = time.time()

        self.data_dir = Path(data_dir) if data_dir is not None else PROJECT_ROOT / "data"
        self.episodes_dir = self.data_dir / "episodes"
        self.combat_dir = self.data_dir / "combat"
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.combat_dir.mkdir(parents=True, exist_ok=True)

        self.catalog = catalog if catalog is not None else load_catalog()
        if policy is not None:
            self.policy = policy
        elif self.mode in ("rl_collect", "rl_eval"):
            from .policies.rl_policy import PureRLPolicy

            if not self.checkpoint:
                raise ValueError(f"mode {self.mode!r} requires a --checkpoint path")
            eval_mode = self.mode == "rl_eval"
            self.policy = PureRLPolicy(
                self.catalog,
                self.checkpoint,
                device=self.policy_device,
                temperature=0.0 if eval_mode else self.temperature,
                epsilon=0.0 if eval_mode else self.epsilon,
                wean_alpha=self.wean_alpha,
                ucb_beta=0.0 if eval_mode else self.ucb_beta,
                target_chars=self.target_chars,
                target_danger=self.target_danger,
                allow_upgrade_reroll=self.allow_upgrade_reroll,
            )
        elif self.mode == "pasha":
            from .policies.pasha_policy import PurePashaPolicy

            self.policy = PurePashaPolicy(
                target_chars=self.target_chars,
                target_danger=self.target_danger,
                explore_weapons=self.explore_weapons,
            )
        elif self.mode in ("neural_collect", "eval"):
            from .policies.neural_policy import NeuralAfterstatePolicy

            if self.checkpoint:
                eval_mode = self.mode == "eval"
                self.policy = NeuralAfterstatePolicy(
                    self.catalog,
                    self.checkpoint,
                    device=self.policy_device,
                    temperature=0.0 if eval_mode else self.temperature,
                    epsilon=0.0 if eval_mode else self.epsilon,
                    prior_blend=self.prior_blend,
                    target_chars=self.target_chars,
                    target_danger=self.target_danger,
                )
            elif self.mode == "eval":
                self.policy = CollectorPolicy(
                    self.catalog,
                    epsilon=0.0,
                    temperature=0.0,
                    target_chars=self.target_chars,
                    target_danger=self.target_danger,
                    explore_weapons=self.explore_weapons,
                )
            else:
                raise ValueError("mode 'neural_collect' requires a --checkpoint path")
        else:
            self.policy = CollectorPolicy(
                self.catalog,
                epsilon=self.epsilon,
                temperature=self.temperature,
                target_chars=self.target_chars,
                target_danger=self.target_danger,
                explore_weapons=self.explore_weapons,
            )

        self._server: asyncio.AbstractServer | None = None
        self._episode_files: dict[str, Any] = {}
        self._runs: dict[str, dict[str, Any]] = {}
        self._combat_buffers: dict[tuple[str, int], dict[str, list[Any]]] = {}
        self._writers: set[asyncio.StreamWriter] = set()
        self._client_tasks: set[asyncio.Task[Any]] = set()
        self._conn_activity: dict[int, float] = {}
        self._run_activity: dict[str, float] = {}
        self.worker_activity: dict[int, float] = {}

    @property
    def active_connections(self) -> int:
        return len(self._writers)

    def _touch_activity(
        self,
        conn_id: int | None = None,
        run_id: str | None = None,
        worker_id: int | None = None,
    ) -> None:
        now = time.time()
        if conn_id is not None:
            self._conn_activity[conn_id] = now
        if run_id:
            self._run_activity[run_id] = now
        if worker_id is not None and worker_id >= 0:
            self.worker_activity[int(worker_id)] = now
        self.last_activity_ts = now

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    async def start(self) -> int:
        if self._server is not None:
            return self.port
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.combat_dir.mkdir(parents=True, exist_ok=True)
        self._server = await asyncio.start_server(
            self._handle_client, self.host, self.port
        )
        sockets = self._server.sockets or []
        if sockets:
            bound = sockets[0].getsockname()
            self.host = str(bound[0])
            self.port = int(bound[1])
        return self.port

    async def stop(self) -> None:
        if self._drain_timer is not None:
            try:
                self._drain_timer.cancel()
            except Exception:
                pass
            self._drain_timer = None
        server = self._server
        self._server = None
        if server is not None:
            server.close()
        for writer in list(self._writers):
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass
        self._writers.clear()
        for task in list(self._client_tasks):
            if not task.done():
                task.cancel()
        if self._client_tasks:
            await asyncio.gather(*self._client_tasks, return_exceptions=True)
        self._client_tasks.clear()
        if server is not None:
            try:
                await asyncio.wait_for(server.wait_closed(), timeout=2.0)
            except Exception:
                pass
        for handle in self._episode_files.values():
            try:
                handle.flush()
                handle.close()
            except Exception:
                pass
        self._episode_files.clear()

    async def serve_forever(self) -> None:
        await self.start()
        assert self._server is not None
        print(f"[server] listening on {self.host}:{self.port} (mode={self.mode}, time_scale={self.time_scale}, autoloop={self.autoloop}, max_waves={self.max_waves}, max_runs={self.max_runs})", flush=True)
        if self._stop_event is None:
            self._stop_event = asyncio.Event()
        try:
            await self._stop_event.wait()
        finally:
            await self.stop()

    def hot_reload_policy(
        self,
        checkpoint_path: str | Path,
        *,
        temperature: float | None = None,
        epsilon: float | None = None,
        ucb_beta: float | None = None,
    ) -> dict[str, Any]:
        """Atomically hot-reload RL weights/exploration schedule without stopping actors."""
        if hasattr(self.policy, "reload_checkpoint"):
            info = self.policy.reload_checkpoint(
                checkpoint_path,
                temperature=temperature,
                epsilon=epsilon,
                ucb_beta=ucb_beta,
            )
        else:
            from .policies.rl_policy import PureRLPolicy

            temp = self.temperature if temperature is None else float(temperature)
            eps = self.epsilon if epsilon is None else float(epsilon)
            ucb = self.ucb_beta if ucb_beta is None else float(ucb_beta)
            new_policy = PureRLPolicy(
                self.catalog,
                checkpoint_path,
                device=self.policy_device,
                temperature=temp,
                epsilon=eps,
                wean_alpha=self.wean_alpha,
                ucb_beta=ucb,
                target_chars=self.target_chars,
                target_danger=self.target_danger,
                allow_upgrade_reroll=self.allow_upgrade_reroll,
            )
            self.policy = new_policy
            info = dict(getattr(new_policy, "checkpoint_info", {"checkpoint": str(checkpoint_path)}))
        self.checkpoint = str(checkpoint_path)
        if temperature is not None:
            self.temperature = float(temperature)
        if epsilon is not None:
            self.epsilon = float(epsilon)
        if ucb_beta is not None:
            self.ucb_beta = float(ucb_beta)
        return dict(info)

    def _begin_drain_or_stop(self, reason: str) -> None:
        if not self.drain_active:
            print(f"[server] {reason}, stopping cleanly", flush=True)
            self._schedule_stop()
            return
        if not self._draining:
            deep = {
                rid
                for rid, info in self._runs.items()
                if int(_num(info.get("wave", 0), 0)) >= self.drain_min_wave
            }
            if deep:
                self._draining = True
                self._drain_run_ids = deep
                max_w = max(int(_num(self._runs[r].get("wave", 0), 0)) for r in deep)
                print(
                    f"[server] {reason}; draining {len(deep)} active deep run(s) "
                    f"(max_wave={max_w}, timeout={self.drain_timeout_sec:.0f}s)...",
                    flush=True,
                )
                try:
                    loop = asyncio.get_running_loop()
                    self._drain_timer = loop.call_later(
                        self.drain_timeout_sec, self._on_drain_timeout
                    )
                except RuntimeError:
                    self._drain_timer = None
            else:
                print(f"[server] {reason}, stopping cleanly", flush=True)
                self._schedule_stop()

    def request_graceful_stop(self) -> None:
        """Stop an unbounded server while allowing deep in-flight runs to finish."""
        if self._stop_event is None:
            self._stop_event = asyncio.Event()
        if self._stop_event.is_set():
            return
        self._begin_drain_or_stop("graceful stop requested")

    async def __aenter__(self) -> "HakimiMLServer":
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.stop()

    # ------------------------------------------------------------------
    # Connection handling
    # ------------------------------------------------------------------
    def _track_client_task(self, task: asyncio.Task[Any]) -> None:
        self._client_tasks.add(task)
        task.add_done_callback(lambda t: self._client_tasks.discard(t))

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        conn_id = id(writer)
        conn_state: dict[str, Any] = {"run_id": None}
        self._writers.add(writer)
        self._track_client_task(asyncio.current_task())  # type: ignore[arg-type]
        self._touch_activity(conn_id=conn_id)
        try:
            while True:
                try:
                    line = await reader.readline()
                except (ConnectionError, asyncio.CancelledError):
                    break
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                self._touch_activity(
                    conn_id=conn_id,
                    run_id=conn_state.get("run_id"),
                    worker_id=conn_state.get("worker_id"),
                )
                try:
                    msg = json.loads(line.decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    response: dict[str, Any] = {"type": "error", "message": f"bad json: {exc}"}
                else:
                    if not isinstance(msg, dict):
                        response = {"type": "error", "message": "message must be JSON object"}
                    else:
                        try:
                            response = self._dispatch(msg, conn_state)
                        except Exception as exc:  # pragma: no cover - defensive
                            response = {
                                "type": "error",
                                "req_id": msg.get("req_id"),
                                "message": f"{type(exc).__name__}: {exc}",
                            }
                if response is not None:
                    payload = json.dumps(response, ensure_ascii=False) + "\n"
                    try:
                        writer.write(payload.encode("utf-8"))
                        await writer.drain()
                    except (ConnectionError, asyncio.CancelledError):
                        break
        finally:
            self._writers.discard(writer)
            self._conn_activity.pop(conn_id, None)
            wid_close = conn_state.get("worker_id")
            if isinstance(wid_close, int) and wid_close >= 0:
                self.worker_activity.pop(wid_close, None)
            if self._draining and conn_state.get("run_id"):
                rid = str(conn_state["run_id"])
                if rid in self._drain_run_ids:
                    self._drain_run_ids.discard(rid)
                    self._check_drain_complete()
            open_rid = conn_state.get("run_id")
            if open_rid:
                rid_s = str(open_rid)
                self._close_episode_file(rid_s)
                self._runs.pop(rid_s, None)
                if hasattr(self, "_run_activity"):
                    self._run_activity.pop(rid_s, None)
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------
    def _dispatch(
        self, msg: dict[str, Any], conn_state: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        if conn_state is None:
            conn_state = {"run_id": None}
        msg_type = str(msg.get("type", "") or "")
        req_id = msg.get("req_id")
        raw_run_id = msg.get("run_id")
        if raw_run_id:
            conn_state["run_id"] = str(raw_run_id)
        state_run_id = conn_state.get("run_id")
        run_id = str(state_run_id) if state_run_id else "unknown"
        self._touch_activity(
            run_id=run_id if state_run_id else None,
            worker_id=conn_state.get("worker_id"),
        )

        if msg_type == "hello":
            raw_wid = msg.get("worker_id")
            if raw_wid is not None:
                try:
                    wid_int = int(raw_wid)
                except (TypeError, ValueError):
                    wid_int = -1
                if wid_int >= 0:
                    conn_state["worker_id"] = wid_int
                    self._touch_activity(worker_id=wid_int)
            return self._handle_hello(msg)
        if msg_type == "run_start":
            return self._handle_run_start(msg, conn_state)
        if msg_type == "wave_end":
            return self._handle_wave_end(msg, run_id)
        if msg_type == "run_end":
            return self._handle_run_end(msg, run_id)
        if msg_type == "combat_step":
            return self._handle_combat_step(msg, run_id)
        if msg_type == "decide_hextech":
            result = self.policy.decide_hextech(msg)
            return self._decision_response(msg, result, run_id)
        if msg_type == "decide_shop":
            result = self.policy.decide_shop(msg)
            return self._decision_response(msg, result, run_id)
        if msg_type == "decide_upgrade":
            result = self.policy.decide_upgrade(msg)
            return self._decision_response(msg, result, run_id)
        if msg_type == "decide_crate":
            result = self.policy.decide_crate(msg)
            return self._decision_response(msg, result, run_id)
        if msg_type == "decide_menu":
            result = self.policy.decide_menu(msg)
            response = {"type": "decision", "req_id": req_id}
            response.update(result)
            if conn_state is not None and str(msg.get("kind") or "") == "weapon":
                conn_state["pending_weapon_menu"] = {
                    "character_id": msg.get("character_id"),
                    "options": msg.get("options"),
                    "response": dict(result),
                }
            self._log_event(
                run_id,
                {
                    "type": "decide_menu",
                    "event": "decide_menu",
                    "req_id": req_id,
                    "run_id": run_id,
                    "kind": msg.get("kind"),
                    "build_state": msg.get("build_state"),
                    "request": msg,
                    "response": result,
                },
            )
            return response
        return {
            "type": "error",
            "req_id": req_id,
            "message": f"unknown message type: {msg_type!r}",
        }

    def _handle_hello(self, msg: Mapping[str, Any]) -> dict[str, Any]:
        print(
            f"[hello] mod={msg.get('mod_version')} hextech={msg.get('hextech_installed')} "
            f"-> time_scale={self.time_scale} autoloop={self.autoloop}",
            flush=True,
        )
        return {
            "type": "config",
            "req_id": msg.get("req_id"),
            "mode": self.mode,
            "time_scale": self.time_scale,
            "autoloop": self.autoloop,
            "collect_combat": self.collect_combat,
            "headless_render": self.headless_render,
            "target_chars": list(self.target_chars or self.policy.target_chars),
            "target_danger": self.target_danger,
        }

    def _handle_run_start(
        self, msg: Mapping[str, Any], conn_state: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        run_id = str(msg.get("run_id") or f"run-{int(time.time() * 1000)}")
        if conn_state is not None:
            conn_state["run_id"] = run_id
        if self.target_chars and self.policy.target_chars != self.target_chars:
            self.policy.target_chars = list(self.target_chars)
        if msg.get("character_id") is not None:
            # Keep per-run metadata for telemetry.
            pass
        self._runs[run_id] = {
            "character_id": str(msg.get("character_id", "") or ""),
            "danger": int(_num(msg.get("danger", self.target_danger), self.target_danger)),
            "wave": 0,
            "damage_taken_total": 0.0,
            "gold_earned_total": 0.0,
            "last_phys_fps": 0.0,
            "last_effective_speedup": 0.0,
            "started_at": time.time(),
        }
        # Truncate/create a fresh trajectory for this run.
        self._close_episode_file(run_id)
        safe = _safe_run_id(run_id)
        path = self.episodes_dir / f"{safe}.jsonl"
        handle = path.open("w", encoding="utf-8")
        self._episode_files[run_id] = handle
        record = dict(msg)
        record["event"] = "run_start"
        if conn_state is not None and "pending_weapon_menu" in conn_state:
            record["weapon_menu"] = conn_state.pop("pending_weapon_menu")
        self._write_record(run_id, record)
        return {"type": "ack", "req_id": msg.get("req_id"), "run_id": run_id}

    def _decision_response(
        self,
        msg: Mapping[str, Any],
        result: Mapping[str, Any],
        run_id: str = "unknown",
    ) -> dict[str, Any]:
        req_id = msg.get("req_id")
        msg_type = str(msg.get("type", "") or "")
        response: dict[str, Any] = {"type": "decision", "req_id": req_id}
        response.update(result)
        record = {
            "type": msg_type,
            "event": msg_type,
            "req_id": req_id,
            "run_id": run_id,
            "build_state": msg.get("build_state"),
            "request": msg,
            "response": dict(result),
        }
        for key in ("action", "index", "explore", "score"):
            if key in result:
                record[key] = result[key]
        self._log_event(run_id, record)
        return response

    def _handle_wave_end(
        self, msg: Mapping[str, Any], run_id: str = "unknown"
    ) -> dict[str, Any]:
        wave = int(_num(msg.get("wave", 0), 0))
        run = self._runs.setdefault(
            run_id,
            {
                "character_id": "",
                "danger": self.target_danger,
                "wave": 0,
                "damage_taken_total": 0.0,
                "gold_earned_total": 0.0,
                "last_phys_fps": 0.0,
                "last_effective_speedup": 0.0,
            },
        )
        build_state = msg.get("build_state")
        if isinstance(build_state, Mapping):
            char_from_state = build_state.get("character_id")
            if char_from_state:
                run["character_id"] = str(char_from_state)
        run["wave"] = wave
        run["last_result"] = str(msg.get("result", "") or "")
        damage_taken = _num(msg.get("damage_taken", 0.0), 0.0)
        gold_earned = _num(msg.get("gold_earned", msg.get("gold_after", 0)), 0.0)
        run["damage_taken_total"] = _num(run.get("damage_taken_total", 0.0)) + damage_taken
        run["gold_earned_total"] = _num(run.get("gold_earned_total", 0.0)) + gold_earned
        effective_speedup = _num(msg.get("effective_speedup", 0.0), 0.0)
        phys_fps = _num(msg.get("phys_fps", 0.0), 0.0)
        run["last_effective_speedup"] = effective_speedup
        run["last_phys_fps"] = phys_fps

        record = dict(msg)
        record["event"] = "wave_end"
        self._write_record(run_id, record)
        self._flush_combat(run_id, wave)

        char = str(run.get("character_id") or msg.get("character_id", "") or "unknown")
        print(
            f"[wave_end] wave={wave} char={char} dmg={damage_taken:.2f} "
            f"gold={gold_earned:.0f} effective_speedup={effective_speedup:.2f} "
            f"phys_fps={phys_fps:.1f}",
            flush=True,
        )
        self._waves_seen += 1
        if self.max_waves > 0 and self._waves_seen >= self.max_waves and self._stop_event is not None:
            print(f"[server] reached max_waves={self.max_waves}, stopping cleanly", flush=True)
            self._stop_event.set()
        return {"type": "ack", "req_id": msg.get("req_id"), "run_id": run_id}

    def _schedule_stop(self) -> None:
        if self._drain_timer is not None:
            try:
                self._drain_timer.cancel()
            except Exception:
                pass
            self._drain_timer = None
        event = self._stop_event
        if event is None or event.is_set():
            return
        try:
            asyncio.get_running_loop().call_later(0.05, event.set)
        except RuntimeError:
            event.set()

    def _check_drain_complete(self) -> None:
        if self._draining and not self._drain_run_ids:
            print(
                f"[server] drained all deep runs (total_completed={self._runs_completed}), stopping cleanly",
                flush=True,
            )
            self._schedule_stop()

    def _on_drain_timeout(self) -> None:
        if not self._draining:
            return
        print(
            f"[server] drain timeout reached ({len(self._drain_run_ids)} run(s) still active, "
            f"total_completed={self._runs_completed}), stopping cleanly",
            flush=True,
        )
        self._drain_run_ids.clear()
        self._schedule_stop()

    def _handle_run_end(
        self, msg: Mapping[str, Any], run_id: str = "unknown"
    ) -> dict[str, Any]:
        run = self._runs.pop(run_id, {})
        record = dict(msg)
        record["event"] = "run_end"
        self._write_record(run_id, record)
        final_state = msg.get("final_build_state")
        char = str(
            msg.get("character_id")
            or (final_state.get("character_id") if isinstance(final_state, Mapping) else "")
            or run.get("character_id", "")
            or "unknown"
        )
        final_wave = int(_num(msg.get("final_wave", run.get("wave", 0)), 0))
        total_dmg = _num(run.get("damage_taken_total", msg.get("damage_taken", 0.0)))
        total_gold = _num(run.get("gold_earned_total", msg.get("gold_earned", 0.0)))
        effective_speedup = _num(
            msg.get("avg_speedup", msg.get("effective_speedup", run.get("last_effective_speedup", 0.0)))
        )
        phys_fps = _num(msg.get("phys_fps", run.get("last_phys_fps", 0.0)))
        if "won" in msg:
            won = bool(msg.get("won"))
        else:
            won = str(run.get("last_result", "")).strip().lower() == "won"
        print(
            f"[run_end] wave={final_wave} char={char} dmg={total_dmg:.2f} "
            f"gold={total_gold:.0f} effective_speedup={effective_speedup:.2f} "
            f"phys_fps={phys_fps:.1f} won={int(won)}",
            flush=True,
        )
        self._runs_completed += 1
        if won:
            self._run_wins += 1
        self._final_wave_sum += float(final_wave)
        limit = self.max_runs if self.max_runs > 0 else self._runs_completed
        avg_final_wave = self._final_wave_sum / max(1, self._runs_completed)
        print(
            f"[summary] runs={self._runs_completed}/{limit} char={char} wins={self._run_wins} "
            f"final_wave={final_wave} avg_final_wave={avg_final_wave:.2f}",
            flush=True,
        )
        self._drain_run_ids.discard(run_id)
        if self.max_runs > 0 and self._runs_completed >= self.max_runs:
            if not self._draining:
                self._begin_drain_or_stop(f"reached max_runs={self.max_runs}")
            else:
                self._check_drain_complete()
        elif self._draining:
            self._check_drain_complete()
        self._close_episode_file(run_id)
        # Flush any leftover combat buffers for this run.
        for key in [k for k in self._combat_buffers if k[0] == run_id]:
            self._flush_combat(key[0], key[1])
        if self.on_run_end is not None:
            try:
                self.on_run_end(
                    {
                        "run_id": run_id,
                        "final_wave": final_wave,
                        "won": won,
                        "runs_completed": self._runs_completed,
                    }
                )
            except Exception as exc:  # pragma: no cover - defensive
                print(f"[server] on_run_end callback failed: {exc}", flush=True)
        return {"type": "ack", "req_id": msg.get("req_id"), "run_id": run_id}

    def _handle_combat_step(
        self, msg: Mapping[str, Any], run_id: str = "unknown"
    ) -> dict[str, Any]:
        if self.collect_combat:
            wave = int(_num(msg.get("wave", 0), 0))
            key = (run_id, wave)
            buf = self._combat_buffers.setdefault(
                key,
                {
                    "sim_time": [],
                    "global_ctx": [],
                    "cand_feats": [],
                    "arbiter_costs": [],
                    "chosen_idx": [],
                    "hp_cur": [],
                    "hp_max": [],
                },
            )
            buf["sim_time"].append(_num(msg.get("sim_time", 0.0), 0.0))
            buf["global_ctx"].append(msg.get("global_ctx", []))
            buf["cand_feats"].append(msg.get("cand_feats", []))
            buf["arbiter_costs"].append(msg.get("arbiter_costs", []))
            buf["chosen_idx"].append(int(_num(msg.get("chosen_idx", 0), 0)))
            buf["hp_cur"].append(_num(msg.get("hp_cur", 0.0), 0.0))
            buf["hp_max"].append(_num(msg.get("hp_max", 0.0), 0.0))
        return {"type": "ack", "req_id": msg.get("req_id")}

    def _flush_combat(self, run_id: str, wave: int) -> None:
        key = (run_id, wave)
        buf = self._combat_buffers.pop(key, None)
        if not buf:
            return
        arrays: dict[str, np.ndarray] = {}
        for name, values in buf.items():
            if name == "chosen_idx":
                arrays[name] = np.asarray(values, dtype=np.int64)
            elif name in ("sim_time", "hp_cur", "hp_max"):
                arrays[name] = np.asarray(values, dtype=np.float32)
            else:
                try:
                    arrays[name] = np.asarray(values, dtype=np.float32)
                except (ValueError, TypeError):
                    arrays[name] = np.asarray(values, dtype=object)
        path = self.combat_dir / f"{_safe_run_id(run_id)}_w{wave}.npz"
        try:
            np.savez(path, **arrays)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[combat] failed to save {path}: {exc}", flush=True)

    # ------------------------------------------------------------------
    # Episode persistence
    # ------------------------------------------------------------------
    def _episode_path(self, run_id: str) -> Path:
        return self.episodes_dir / f"{_safe_run_id(run_id)}.jsonl"

    def _get_episode_file(self, run_id: str) -> Any:
        handle = self._episode_files.get(run_id)
        if handle is None or handle.closed:
            path = self._episode_path(run_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = path.open("a", encoding="utf-8")
            self._episode_files[run_id] = handle
        return handle

    def _write_record(self, run_id: str, record: Mapping[str, Any]) -> None:
        handle = self._get_episode_file(run_id)
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        if record.get("type") in ("run_start", "wave_end", "run_end"):
            handle.flush()

    def _log_event(self, run_id: str, record: Mapping[str, Any]) -> None:
        self._write_record(run_id, record)

    def _close_episode_file(self, run_id: str) -> None:
        handle = self._episode_files.pop(run_id, None)
        if handle is not None:
            try:
                handle.flush()
                handle.close()
            except Exception:
                pass


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hakimi-ML NDJSON TCP server")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--mode",
        default="collect",
        choices=["collect", "pasha", "eval", "neural_collect", "rl_collect", "rl_eval"],
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--prior-blend", dest="prior_blend", type=float, default=0.20)
    parser.add_argument("--wean-alpha", dest="wean_alpha", type=float, default=0.0)
    parser.add_argument("--explore-weapons", dest="explore_weapons", action="store_true")
    parser.add_argument("--max-runs", dest="max_runs", type=int, default=0)
    parser.add_argument("--max-waves", dest="max_waves", type=int, default=0)
    parser.add_argument("--time-scale", dest="time_scale", type=float, default=4.0)
    parser.add_argument("--target-chars", dest="target_chars", nargs="+", default=None)
    parser.add_argument("--danger", dest="danger", type=int, default=5)
    parser.add_argument("--epsilon", type=float, default=0.15)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--collect-combat", dest="collect_combat", action="store_true")
    parser.add_argument(
        "--autoloop",
        dest="autoloop",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


async def _run_server(args: argparse.Namespace) -> None:
    server = HakimiMLServer(
        host=args.host,
        port=args.port,
        mode=args.mode,
        time_scale=args.time_scale,
        target_chars=args.target_chars,
        target_danger=args.danger,
        epsilon=args.epsilon,
        temperature=args.temperature,
        collect_combat=args.collect_combat,
        autoloop=args.autoloop,
        max_waves=args.max_waves,
        max_runs=args.max_runs,
        checkpoint=args.checkpoint,
        prior_blend=args.prior_blend,
        wean_alpha=args.wean_alpha,
        explore_weapons=args.explore_weapons,
    )
    await server.start()
    print(
        f"Hakimi-ML server listening on {server.host}:{server.port} "
        f"(mode={server.mode}, time_scale={server.time_scale})",
        flush=True,
    )
    try:
        await server.serve_forever()
    finally:
        await server.stop()


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    try:
        asyncio.run(_run_server(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
