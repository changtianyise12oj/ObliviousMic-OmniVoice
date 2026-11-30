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
