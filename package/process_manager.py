"""Managed backend process lifecycle, Win32 Job Object cleanup, and dual power-mode state machine."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Callable

try:
    import psutil  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    psutil = None


class BackendState(StrEnum):
    STOPPED = "stopped"
    STARTING = "starting"
    READY = "ready"
    RELOADING = "reloading"
    STOPPING = "stopping"
    FAILED = "failed"


STATE_CODES: dict[BackendState, int] = {
    BackendState.STOPPED: 0,
    BackendState.STARTING: 1,
    BackendState.READY: 2,
    BackendState.RELOADING: 3,
    BackendState.STOPPING: 4,
    BackendState.FAILED: -1,
}


class Win32JobObject:
    """Windows Job Object with KILL_ON_JOB_CLOSE so child processes never leak as zombies."""

    def __init__(self) -> None:
        self._handle: Any = None
        if os.name != "nt":
            return
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            handle = kernel32.CreateJobObjectW(None, None)
            if not handle:
                return

            class IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
            JobObjectExtendedLimitInformation = 9
            info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = kernel32.SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if ok:
                self._handle = handle
                self._kernel32 = kernel32
            else:
                kernel32.CloseHandle(handle)
        except Exception:
            self._handle = None

    def assign(self, process: subprocess.Popen[Any]) -> bool:
        if os.name != "nt" or not self._handle:
            return False
        try:
            proc_handle = getattr(process, "_handle", None)
            if not proc_handle:
                return False
            return bool(self._kernel32.AssignProcessToJobObject(self._handle, int(proc_handle)))
        except Exception:
            return False

    def close(self) -> None:
        if os.name == "nt" and self._handle:
            try:
                self._kernel32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None


def detect_engine_python(root_dir: str | Path, explicit_python: str = "") -> str:
    """Resolve Python executable for an engine directory using standard conventions."""
    if explicit_python and explicit_python.strip():
        return str(Path(explicit_python.strip().strip('"')).expanduser())
    root = Path(root_dir) if root_dir else None
    if root and root.is_dir():
        candidates = [
            root / "runtime" / "python.exe",
            root / "runtime" / "python",
            root / ".venv" / "Scripts" / "python.exe",
            root / ".venv" / "bin" / "python",
            root / "venv" / "Scripts" / "python.exe",
            root / "venv" / "bin" / "python",
            root / "env" / "python.exe",
            root / "python" / "python.exe",
        ]
        for cand in candidates:
            if cand.is_file():
                return str(cand)
    return sys.executable


def _terminate_process_tree(proc: subprocess.Popen[Any], timeout: float = 3.0) -> None:
    """Terminate a child process and all of its descendants cleanly."""
    if proc.poll() is not None:
        return
    if psutil is not None:
        try:
            parent = psutil.Process(proc.pid)
            children = parent.children(recursive=True)
            for child in children:
                try:
                    child.terminate()
                except Exception:
                    pass
            try:
                parent.terminate()
            except Exception:
                pass
            gone, alive = psutil.wait_procs([parent, *children], timeout=timeout)
            for p in alive:
                try:
                    p.kill()
                except Exception:
                    pass
            psutil.wait_procs(alive, timeout=1.5)
            return
        except Exception:
            pass
    try:
        if os.name != "nt":
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:
            proc.terminate()
        proc.wait(timeout=timeout)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=1.5)
        except Exception:
            pass


@dataclass
class ManagedServiceSpec:
    name: str
    engine: str
    command: list[str]
    cwd: str
    health_probe: Callable[[], bool]
    graceful_stop: Callable[[], None] | None = None
    startup_timeout_s: float = 120.0
    auto_start: bool = True
    log_file: str = ""
    env_overrides: dict[str, str] = field(default_factory=dict)
    max_retries: int = 2
    connection_mode: str = "auto"


class _ServiceRecord:
    def __init__(self, spec: ManagedServiceSpec) -> None:
        self.spec = spec
        self.state: BackendState = BackendState.STOPPED
        self.process: subprocess.Popen[Any] | None = None
        self.log_handle: Any = None
        self.retries: int = 0
        self.last_error: str = ""
        self.started_at: float = 0.0
        self.next_retry_at: float = 0.0
        self.last_probe_at: float = 0.0
        self.attached_external: bool = False
        self.external_only: bool = (
            spec.connection_mode == "external_only" or not spec.auto_start or not spec.command
        )


class ProcessManager:
    """Manages local AI engine subprocesses with health checks, auto-recovery, and dual VRAM modes."""

    def __init__(
        self,
        *,
        log_dir: str = "",
        on_event: Callable[[str, str, dict[str, Any]], None] | None = None,
        poll_interval_s: float = 0.25,
    ) -> None:
        self._lock = threading.RLock()
        self._policy_lock = threading.Lock()
        self._services: dict[str, _ServiceRecord] = {}
        self._job = Win32JobObject()
        self._on_event = on_event
        self._poll_interval_s = max(0.05, float(poll_interval_s))
        self._stop_evt = threading.Event()
        self._wake_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._idle_since: float | None = None
        self._manual_unloaded: bool = False
        self._log_dir = Path(log_dir) if log_dir else (Path(tempfile.gettempdir()) / "omnivoice-logs")
        self._policy_state: dict[str, Any] = {
            "performance_mode": "fast_switch",
            "main_mode": "passthrough",
            "mute_mode1": False,
            "mute_mode2": False,
            "mute_mode3": False,
            "mode2_active": False,
            "mode3_active": False,
            "idle_unload_seconds": 5.0,
            "unload_now": False,
        }

    def _emit(self, event_type: str, service_name: str, **payload: Any) -> None:
        if self._on_event is not None:
            try:
                self._on_event(event_type, service_name, payload)
            except Exception:
                pass

    def register(self, spec: ManagedServiceSpec) -> None:
        with self._lock:
            self._services[spec.name] = _ServiceRecord(spec)

    def start_supervisor(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop_evt.clear()
            self._thread = threading.Thread(
                target=self._supervisor_loop,
                name="omnivoice-process-supervisor",
                daemon=True,
            )
            self._thread.start()

    def state_of(self, name: str) -> BackendState:
        rec = self._services.get(name)
        return rec.state if rec else BackendState.STOPPED

    def state_code_of(self, name: str) -> int:
        return STATE_CODES.get(self.state_of(name), 0)

    def is_ready(self, name: str) -> bool:
        return self.state_of(name) == BackendState.READY

    def is_external_attached(self, name: str) -> bool:
        rec = self._services.get(name)
        return bool(rec and rec.state == BackendState.READY and rec.attached_external)

    def connection_status(self, name: str) -> str:
        with self._lock:
            rec = self._services.get(name)
            if rec is None:
                return "unconfigured"
            if rec.state == BackendState.READY:
                return "external_connected" if rec.attached_external else "local_managed_ready"
            if rec.state == BackendState.STARTING:
                return "local_starting"
            if rec.state == BackendState.FAILED:
                return "failed"
            return "stopped"

    def idle_seconds(self, now: float | None = None) -> float:
        with self._policy_lock:
            if self._idle_since is None:
                return 0.0
            return max(0.0, (time.monotonic() if now is None else now) - self._idle_since)

    def update_power_inputs(
        self,
        *,
        performance_mode: str,
        main_mode: str,
        mute_mode1: bool,
        mute_mode2: bool,
        mute_mode3: bool,
        mode2_active: bool,
        mode3_active: bool,
        idle_unload_seconds: float,
        unload_now: bool,
    ) -> None:
        # Uses dedicated micro-lock so real-time audio process() NEVER blocks on supervisor I/O
        with self._policy_lock:
            prev_unload = self._policy_state.get("unload_now", False)
            self._policy_state.update(
                {
                    "performance_mode": performance_mode,
                    "main_mode": main_mode,
                    "mute_mode1": mute_mode1,
                    "mute_mode2": mute_mode2,
                    "mute_mode3": mute_mode3,
                    "mode2_active": mode2_active,
                    "mode3_active": mode3_active,
                    "idle_unload_seconds": max(0.0, float(idle_unload_seconds)),
                    "unload_now": bool(unload_now),
                }
            )
            if not unload_now and prev_unload:
                self._manual_unloaded = False
        self._wake_evt.set()

    def request_service(self, name: str) -> None:
        """Non-blocking hint that a specific backend (vc/tts) is actively needed now."""
        with self._policy_lock:
            self._idle_since = None
            self._manual_unloaded = False
        if self._lock.acquire(blocking=False):
            try:
                rec = self._services.get(name)
                if rec is not None:
                    rec.last_probe_at = 0.0
                    if rec.state == BackendState.FAILED:
                        rec.retries = 0
                        rec.state = BackendState.STOPPED
                        rec.next_retry_at = 0.0
            finally:
                self._lock.release()
        self._wake_evt.set()

    def ensure_started_now(self, name: str, *, force_probe: bool = False) -> bool:
        """Attach to an existing external service first, or spawn local managed fallback (lock-free I/O)."""
        now = time.monotonic()
        with self._lock:
            rec = self._services.get(name)
            if rec is None:
                return False
            if rec.state in (BackendState.STARTING, BackendState.READY, BackendState.RELOADING):
                return True
            if rec.external_only:
                if not force_probe and rec.last_probe_at and (now - rec.last_probe_at) < 1.5:
                    return False
                rec.last_probe_at = now
                probe_rec = rec
                is_external_only = True
            else:
                if rec.next_retry_at and now < rec.next_retry_at:
                    return False
                rec.last_probe_at = now
                probe_rec = rec
                is_external_only = False

        # Perform network health probe OUTSIDE self._lock so audio threads & readers never stall
        healthy = self._probe_safe(probe_rec)

        with self._lock:
            rec = self._services.get(name)
            if rec is None:
                return False
            if rec.state in (BackendState.STARTING, BackendState.READY, BackendState.RELOADING):
                return True
            if healthy:
                rec.state = BackendState.READY
                rec.attached_external = True
                rec.last_error = ""
                engine = rec.spec.engine
                self._emit("backend_ready", name, engine=engine, attached_external=True)
                return True
            if is_external_only:
                return False
            rec.attached_external = False
            return self._spawn_locked(rec)

    def _spawn_locked(self, rec: _ServiceRecord) -> bool:
        spec = rec.spec
        try:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            log_path = Path(spec.log_file) if spec.log_file else (self._log_dir / f"{spec.name}_{spec.engine}.log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_handle = log_path.open("ab")
        except Exception:
            log_handle = None

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env.update(spec.env_overrides)

        kwargs: dict[str, Any] = {
            "cwd": spec.cwd or None,
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": log_handle if log_handle is not None else subprocess.DEVNULL,
            "stderr": subprocess.STDOUT if log_handle is not None else subprocess.DEVNULL,
            "shell": False,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        else:
            kwargs["start_new_session"] = True

        try:
            proc = subprocess.Popen(spec.command, **kwargs)
        except Exception as exc:
            if log_handle is not None:
                try:
                    log_handle.close()
                except Exception:
                    pass
            rec.state = BackendState.FAILED
            rec.last_error = str(exc)
            self._emit("backend_failed", spec.name, engine=spec.engine, error=str(exc))
            return False

        self._job.assign(proc)
        rec.process = proc
        rec.log_handle = log_handle
        rec.attached_external = False
        rec.state = BackendState.STARTING
        rec.started_at = time.monotonic()
        rec.last_error = ""
        self._emit("backend_starting", spec.name, engine=spec.engine, pid=proc.pid)
        return True

    def _probe_safe(self, rec: _ServiceRecord) -> bool:
        try:
            return bool(rec.spec.health_probe())
        except Exception:
            return False

    def stop_service(self, name: str, *, reason: str = "manual") -> bool:
        with self._lock:
            rec = self._services.get(name)
            if rec is None:
                return False
            proc = rec.process
            log_handle = rec.log_handle
            was_external = rec.attached_external and proc is None
            graceful = None if was_external else rec.spec.graceful_stop
            was_running = proc is not None or rec.state in (
                BackendState.STARTING,
                BackendState.READY,
                BackendState.RELOADING,
            )
            rec.state = BackendState.STOPPING
            rec.process = None
            rec.log_handle = None
            rec.attached_external = False

        # Never terminate externally launched processes that we did not spawn
        if graceful is not None and was_running:
            try:
                graceful()
            except Exception:
                pass
        if proc is not None:
            _terminate_process_tree(proc, timeout=3.0)
        if log_handle is not None:
            try:
                log_handle.close()
            except Exception:
                pass

        with self._lock:
            if name in self._services:
                self._services[name].state = BackendState.STOPPED
                self._services[name].retries = 0
                self._services[name].next_retry_at = 0.0
                self._services[name].attached_external = False
        if was_running:
            self._emit("backend_stopped", name, engine=rec.spec.engine, reason=reason, was_external=was_external)
        return was_running

    def unload_all(self, *, reason: str = "manual") -> int:
        if reason == "manual":
            with self._policy_lock:
                self._manual_unloaded = True
        with self._lock:
            if reason == "game_saver":
                names = [n for n, rec in self._services.items() if rec.process is not None]
            else:
                names = list(self._services.keys())
        stopped = 0
        for name in names:
            if self.stop_service(name, reason=reason):
                stopped += 1
        if stopped > 0 or reason == "manual":
            self._emit("all_unloaded", "all", count=stopped, reason=reason)
        return stopped

    def step_once(self, now: float | None = None) -> None:
        """Execute one deterministic tick of the power policy and health state machine."""
        ts = time.monotonic() if now is None else now
        with self._policy_lock:
            policy = dict(self._policy_state)
            manual_unloaded = self._manual_unloaded
        with self._lock:
            names = list(self._services.keys())

        # 1. Explicit immediate unload takes highest priority
        if policy["unload_now"]:
            if any(
                self.state_of(n) not in (BackendState.STOPPED, BackendState.FAILED) for n in names
            ):
                self.unload_all(reason="manual")
            return

        perf = policy["performance_mode"]
        main_mode = policy["main_mode"]
        vc_needed = (main_mode == "vc") and (not policy["mute_mode1"])
        tts_needed = (
            policy["mode2_active"]
            or policy["mode3_active"]
            or (main_mode == "asr_tts" and not policy["mute_mode3"])
        )

        # 2. Power policy evaluation
        if perf == "fast_switch":
            with self._policy_lock:
                self._idle_since = None
            if not manual_unloaded:
                for name in names:
                    with self._lock:
                        rec = self._services[name]
                        should_run = (
                            rec.spec.auto_start
                            or rec.external_only
                            or (name == "vc" and vc_needed)
                            or (name == "tts" and tts_needed)
                        )
                    if should_run and self.state_of(name) == BackendState.STOPPED:
                        self.ensure_started_now(name)
        else:  # game_saver
            ai_idle = (not vc_needed) and (not tts_needed)
            if ai_idle:
                with self._policy_lock:
                    if self._idle_since is None:
                        self._idle_since = ts
                    elapsed = ts - self._idle_since
                if elapsed >= policy["idle_unload_seconds"]:
                    any_managed_alive = False
                    for n in names:
                        with self._lock:
                            rec = self._services.get(n)
                            if (
                                rec is not None
                                and rec.process is not None
                                and rec.state in (BackendState.STARTING, BackendState.READY, BackendState.RELOADING)
                            ):
                                any_managed_alive = True
                                break
                    if any_managed_alive:
                        self.unload_all(reason="game_saver")
            else:
                with self._policy_lock:
                    self._idle_since = None
                if vc_needed and "vc" in names and self.state_of("vc") == BackendState.STOPPED:
                    self.ensure_started_now("vc")
                if tts_needed and "tts" in names and self.state_of("tts") == BackendState.STOPPED:
                    self.ensure_started_now("tts")

        # 3. Health & crash monitoring for active/starting services
        for name in names:
            with self._lock:
                rec = self._services.get(name)
                if rec is None:
                    continue
                state = rec.state
                proc = rec.process
                started_at = rec.started_at
                timeout_s = rec.spec.startup_timeout_s
                max_retries = rec.spec.max_retries
                engine = rec.spec.engine
                attached_ext = rec.attached_external
                last_probe = rec.last_probe_at

            if state == BackendState.STARTING:
                if proc is not None and proc.poll() is not None:
                    self._handle_crash(name, ts, max_retries, engine, f"exited early with code {proc.returncode}")
                elif self._probe_safe(rec):
                    with self._lock:
                        if rec.state == BackendState.STARTING:
                            rec.state = BackendState.READY
                            rec.retries = 0
                            rec.last_probe_at = ts
                    self._emit("backend_ready", name, engine=engine, attached_external=False)
                elif ts - started_at > timeout_s:
                    self.stop_service(name, reason="startup_timeout")
                    self._handle_crash(name, ts, max_retries, engine, "startup health timeout")
            elif state == BackendState.READY:
                if proc is not None and proc.poll() is not None:
                    self._handle_crash(name, ts, max_retries, engine, f"crashed with code {proc.returncode}")
                elif attached_ext and proc is None and (ts - last_probe) >= 2.5:
                    with self._lock:
                        rec.last_probe_at = ts
                    if not self._probe_safe(rec):
                        with self._lock:
                            rec.state = BackendState.STOPPED
                            rec.attached_external = False
                        self._emit("backend_stopped", name, engine=engine, reason="external_disconnected", was_external=True)

    def _handle_crash(
        self, name: str, ts: float, max_retries: int, engine: str, error: str
    ) -> None:
        with self._lock:
            rec = self._services.get(name)
            if rec is None:
                return
            if rec.log_handle is not None:
                try:
                    rec.log_handle.close()
                except Exception:
                    pass
                rec.log_handle = None
            rec.process = None
            rec.last_error = error
            if rec.retries < max_retries:
                rec.retries += 1
                backoff = float(2 ** (rec.retries - 1))
                rec.next_retry_at = ts + backoff
                rec.state = BackendState.STOPPED
                self._emit("backend_retrying", name, engine=engine, attempt=rec.retries, error=error)
            else:
                rec.state = BackendState.FAILED
                self._emit("backend_failed", name, engine=engine, error=error)

    def _supervisor_loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                self.step_once()
            except Exception:
                pass
            self._wake_evt.wait(timeout=self._poll_interval_s)
            self._wake_evt.clear()

    def shutdown(self) -> None:
        self._stop_evt.set()
        self._wake_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        self.unload_all(reason="shutdown")
        self._job.close()
