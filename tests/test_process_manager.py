"""Tests for ProcessManager: auto-start, fast_switch vs game_saver auto-unload, and clean shutdown."""

from __future__ import annotations

import http.client
import socket
import sys
import time
from pathlib import Path

from package.process_manager import BackendState, ManagedServiceSpec, ProcessManager


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_mock_server(script_path: Path, port: int) -> None:
    script_path.write_text(
        f"""
import http.server, json, sys
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{{"status":"ok"}}')
srv = http.server.ThreadingHTTPServer(("127.0.0.1", {port}), H)
srv.serve_forever()
""",
        encoding="utf-8",
    )


def _probe_http(port: int) -> bool:
    conn = None
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=0.5)
        conn.request("GET", "/health")
        resp = conn.getresponse()
        resp.read()
        return resp.status == 200
    except Exception:
        return False
    finally:
        if conn:
            conn.close()


def _wait_state(pm: ProcessManager, name: str, expected: BackendState, timeout: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pm.state_of(name) == expected:
            return True
        time.sleep(0.05)
    return False


def test_fast_switch_stays_warm_and_game_saver_unloads_and_rewakes(tmp_path: Path) -> None:
    port = _free_port()
    script = tmp_path / "mock_backend.py"
    _write_mock_server(script, port)

    events: list[tuple[str, str]] = []
    pm = ProcessManager(
        log_dir=str(tmp_path / "logs"),
        on_event=lambda ev, name, payload: events.append((ev, name)),
        poll_interval_s=0.05,
    )
    pm.register(
        ManagedServiceSpec(
            name="vc",
            engine="applio_rvc",
            command=[sys.executable, str(script)],
            cwd=str(tmp_path),
            health_probe=lambda: _probe_http(port),
            startup_timeout_s=10.0,
            auto_start=True,
        )
    )
    try:
        # 1. fast_switch auto-starts and stays warm even on passthrough
        pm.update_power_inputs(
            performance_mode="fast_switch",
            main_mode="passthrough",
            mute_mode1=False,
            mute_mode2=False,
            mute_mode3=False,
            mode2_active=False,
            mode3_active=False,
            idle_unload_seconds=0.2,
            unload_now=False,
        )
        pm.start_supervisor()
        assert _wait_state(pm, "vc", BackendState.READY, timeout=8.0)
        assert _probe_http(port) is True
        time.sleep(0.35)
        assert pm.state_of("vc") == BackendState.READY  # stayed warm in fast_switch!

        # 2. Switch to game_saver on passthrough -> automatically terminates after idle delay
        pm.update_power_inputs(
            performance_mode="game_saver",
            main_mode="passthrough",
            mute_mode1=False,
            mute_mode2=False,
            mute_mode3=False,
            mode2_active=False,
            mode3_active=False,
            idle_unload_seconds=0.2,
            unload_now=False,
        )
        assert _wait_state(pm, "vc", BackendState.STOPPED, timeout=5.0)
        assert _probe_http(port) is False

        # 3. Switch back to Mode 1 VC -> automatically re-wakes
        pm.update_power_inputs(
            performance_mode="game_saver",
            main_mode="vc",
            mute_mode1=False,
            mute_mode2=False,
            mute_mode3=False,
            mode2_active=False,
            mode3_active=False,
            idle_unload_seconds=0.2,
            unload_now=False,
        )
        assert _wait_state(pm, "vc", BackendState.READY, timeout=8.0)
        assert _probe_http(port) is True

        # 4. Immediate manual unload_now stops backend right away
        pm.update_power_inputs(
            performance_mode="fast_switch",
            main_mode="vc",
            mute_mode1=False,
            mute_mode2=False,
            mute_mode3=False,
            mode2_active=False,
            mode3_active=False,
            idle_unload_seconds=5.0,
            unload_now=True,
        )
        assert _wait_state(pm, "vc", BackendState.STOPPED, timeout=5.0)
        assert _probe_http(port) is False
    finally:
        pm.shutdown()
        assert _probe_http(port) is False


def test_auto_mode_prefers_external_without_killing_and_falls_back_to_local(tmp_path: Path) -> None:
    import http.server
    import threading

    # 1. Start an already-running external server
    class ExternalHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):  # type: ignore[no-untyped-def]
            pass

        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"external"}')

    ext_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ExternalHandler)
    ext_port = int(ext_srv.server_address[1])
    threading.Thread(target=ext_srv.serve_forever, daemon=True).start()

    graceful_called = []
    script = tmp_path / "fallback_backend.py"
    _write_mock_server(script, ext_port)

    pm_ext = ProcessManager(log_dir=str(tmp_path / "logs1"), poll_interval_s=0.05)
    pm_ext.register(
        ManagedServiceSpec(
            name="vc",
            engine="applio_rvc",
            command=[sys.executable, str(script)],
            cwd=str(tmp_path),
            health_probe=lambda: _probe_http(ext_port),
            graceful_stop=lambda: graceful_called.append(True),
            startup_timeout_s=8.0,
            auto_start=True,
            connection_mode="auto",
        )
    )
    try:
        pm_ext.update_power_inputs(
            performance_mode="fast_switch",
            main_mode="vc",
            mute_mode1=False,
            mute_mode2=False,
            mute_mode3=False,
            mode2_active=False,
            mode3_active=False,
            idle_unload_seconds=0.2,
            unload_now=False,
        )
        pm_ext.start_supervisor()
        assert _wait_state(pm_ext, "vc", BackendState.READY, timeout=5.0)
        assert pm_ext.is_external_attached("vc") is True
        assert pm_ext.connection_status("vc") == "external_connected"
    finally:
        pm_ext.shutdown()
        # External server MUST still be alive and graceful_stop MUST NOT have been called on it
        assert not graceful_called
        assert _probe_http(ext_port) is True
        ext_srv.shutdown()
        ext_srv.server_close()

    # 2. external_only mode NEVER spawns local process when offline
    offline_port = _free_port()
    script_offline = tmp_path / "never_spawn.py"
    _write_mock_server(script_offline, offline_port)
    pm_only = ProcessManager(log_dir=str(tmp_path / "logs2"), poll_interval_s=0.05)
    pm_only.register(
        ManagedServiceSpec(
            name="vc",
            engine="applio_rvc",
            command=[sys.executable, str(script_offline)],
            cwd=str(tmp_path),
            health_probe=lambda: _probe_http(offline_port),
            startup_timeout_s=5.0,
            auto_start=True,
            connection_mode="external_only",
        )
    )
    try:
        assert pm_only.ensure_started_now("vc", force_probe=True) is False
        assert pm_only.state_of("vc") == BackendState.STOPPED
        assert _probe_http(offline_port) is False
    finally:
        pm_only.shutdown()

    # 3. auto mode falls back to local managed subprocess when no external server is listening
    pm_fb = ProcessManager(log_dir=str(tmp_path / "logs3"), poll_interval_s=0.05)
    pm_fb.register(
        ManagedServiceSpec(
            name="vc",
            engine="applio_rvc",
            command=[sys.executable, str(script_offline)],
            cwd=str(tmp_path),
            health_probe=lambda: _probe_http(offline_port),
            startup_timeout_s=8.0,
            auto_start=True,
            connection_mode="auto",
        )
    )
    try:
        pm_fb.update_power_inputs(
            performance_mode="fast_switch",
            main_mode="vc",
            mute_mode1=False,
            mute_mode2=False,
            mute_mode3=False,
            mode2_active=False,
            mode3_active=False,
            idle_unload_seconds=5.0,
            unload_now=False,
        )
        pm_fb.start_supervisor()
        assert _wait_state(pm_fb, "vc", BackendState.READY, timeout=8.0)
        assert pm_fb.is_external_attached("vc") is False
        assert pm_fb.connection_status("vc") == "local_managed_ready"
    finally:
        pm_fb.shutdown()
        assert _probe_http(offline_port) is False


def test_update_power_inputs_never_blocks_during_slow_health_probe(tmp_path: Path) -> None:
    import threading

    probe_started = threading.Event()
    release_probe = threading.Event()

    def slow_probe() -> bool:
        probe_started.set()
        release_probe.wait(timeout=2.0)
        return False

    pm = ProcessManager(log_dir=str(tmp_path / "logs_nonblock"), poll_interval_s=0.05)
    pm.register(
        ManagedServiceSpec(
            name="vc",
            engine="applio_rvc",
            command=[],
            cwd="",
            health_probe=slow_probe,
            auto_start=False,
            connection_mode="external_only",
        )
    )
    try:
        pm.start_supervisor()
        assert probe_started.wait(timeout=2.0)
        t0 = time.perf_counter()
        for _ in range(50):
            pm.update_power_inputs(
                performance_mode="fast_switch",
                main_mode="passthrough",
                mute_mode1=False,
                mute_mode2=False,
                mute_mode3=False,
                mode2_active=False,
                mode3_active=False,
                idle_unload_seconds=5.0,
                unload_now=False,
            )
            _ = pm.is_ready("vc")
            _ = pm.state_code_of("vc")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 50.0, f"Audio-thread methods stalled during probe: {elapsed_ms:.2f}ms"
    finally:
        release_probe.set()
        pm.shutdown()
