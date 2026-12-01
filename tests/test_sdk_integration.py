"""End-to-end ObliviousMic SDK integration test: install .obmic.zip via real PluginManager and run full lifecycle."""

from __future__ import annotations

import json
import threading
import time
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from obliviousmic.adapters import create_adapter
from obliviousmic.plugin_manager import PluginManager
from obliviousmic.sdk import (
    AudioFormat,
    AudioPacket,
    ModuleRegistry,
    PortBundle,
    PrepareContext,
    StreamContext,
    TextSegment,
)

from package.adapters.base import encode_wav_bytes
from tools.build_release import build_zip

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "package"


def _make_mock_tts_server() -> tuple[ThreadingHTTPServer, int]:
    t_axis = np.arange(4800, dtype=np.float32) / 48000.0
    wav = encode_wav_bytes(0.4 * np.sin(2.0 * np.pi * 520.0 * t_axis), 48000)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"message":"success"}')

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or "0")
            if n:
                self.rfile.read(n)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav)))
            self.end_headers()
            self.wfile.write(wav)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port


def test_real_plugin_manager_install_and_multiport_flow(tmp_path: Path) -> None:
    zip_path, _, _ = build_zip(PKG, tmp_path / "dist")
    data_root = tmp_path / "obmic-data"
    registry = ModuleRegistry()
    pm = PluginManager(data_root, registry)
    pm.install(zip_path, trusted=True)

    reg = registry.get("io.github.changtianyise12oj.omnivoice")
    assert reg.manifest.module_id == "io.github.changtianyise12oj.omnivoice"
    assert len(reg.actions) == 1

    # Prepare local mock TTS profile
    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(encode_wav_bytes(np.zeros(1600, dtype=np.float32), 16000))
    profiles_json = tmp_path / "profiles.json"
    profiles_json.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "profiles": [
                    {
                        "id": "demo",
                        "display_names": {"zh-CN": "测试音色", "en": "Demo Voice"},
                        "tts": {
                            "enabled": True,
                            "engine": "gpt_sovits",
                            "ref_audio": str(ref_wav),
                            "ref_text": "你好",
                        },
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    srv, port = _make_mock_tts_server()
    adapter = create_adapter(reg, "omnivoice-node-1")
    fmt = AudioFormat(sample_rate=48000, channels=1)
    try:
        adapter.prepare(
            PrepareContext(
                node_instance_id="omnivoice-node-1",
                inputs={"audio": fmt},
                outputs={"audio": fmt},
                mode="realtime",
            ),
            {
                "main_mode": "passthrough",
                "vc_engine": "disabled",
                "tts_engine": "gpt_sovits",
                "gptsovits_auto_start": False,
                "gptsovits_base_url": f"http://127.0.0.1:{port}",
                "profiles_path": str(profiles_json),
                "mode2_voice": "demo",
                "mode3_voice": "demo",
                "ui_language": "zh-CN",
            },
        )
        stream = StreamContext("main", 0)
        adapter.start(stream)

        # Send silent mic + Mode 2 manual text packet simultaneously
        seg = TextSegment("utt-1", "测试并行手动播报", Fraction(0), Fraction(1, 10), "zh", final=True, revision=0)
        mic_pkt = AudioPacket(
            samples=np.zeros((480, 1), dtype=np.float32),
            format=fmt,
            media_start=Fraction(0),
            stream_id="main",
            epoch_id=0,
            sequence=0,
        )
        out1 = adapter.process(
            PortBundle({"audio": (mic_pkt,), "text": (seg.to_packet("keyboard", stream),)})
        )
        assert "audio" in out1.ports
        assert "status_text" in out1.ports

        # Wait briefly for background TTS worker to fill Mode 2 buffer and verify audio output
        got_tts_audio = False
        for seq in range(1, 40):
            time.sleep(0.02)
            pkt = AudioPacket(
                samples=np.zeros((480, 1), dtype=np.float32),
                format=fmt,
                media_start=Fraction(seq * 480, 48000),
                stream_id="main",
                epoch_id=0,
                sequence=seq,
            )
            res = adapter.process(PortBundle.audio(pkt))
            if float(np.max(np.abs(res.ports["audio"][0].samples))) > 0.05:
                got_tts_audio = True
                break
        assert got_tts_audio is True

        # Hot-update 3-way mute & mode switching
        adapter.update_parameters({"mute_mode1": True, "performance_mode": "game_saver"}, expected_revision=0)
        pkt_next = AudioPacket(
            samples=np.full((480, 1), 0.4, dtype=np.float32),
            format=fmt,
            media_start=Fraction(50 * 480, 48000),
            stream_id="main",
            epoch_id=0,
            sequence=50,
        )
        adapter.process(PortBundle.audio(pkt_next))
        mon = adapter.report_monitor()
        assert mon["mute_mode1"] is True
        assert mon["performance_mode_code"] == 1
        assert mon["profiles_loaded_count"] == 1

        # Test Mode 3 asr_text port hot switch
        adapter.update_parameters({"main_mode": "asr_tts"}, expected_revision=1)
        asr_seg = TextSegment("asr-1", "语音识别测试", Fraction(1), Fraction(2), "zh", final=True, revision=0)
        adapter.process(
            PortBundle(
                {
                    "audio": (
                        AudioPacket(
                            samples=np.zeros((480, 1), dtype=np.float32),
                            format=fmt,
                            media_start=Fraction(51 * 480, 48000),
                            stream_id="main",
                            epoch_id=0,
                            sequence=51,
                        ),
                    ),
                    "asr_text": (asr_seg.to_packet("whisper", stream),),
                }
            )
        )
        got_mode3_audio = False
        for seq in range(52, 90):
            time.sleep(0.02)
            res = adapter.process(
                PortBundle.audio(
                    AudioPacket(
                        samples=np.zeros((480, 1), dtype=np.float32),
                        format=fmt,
                        media_start=Fraction(seq * 480, 48000),
                        stream_id="main",
                        epoch_id=0,
                        sequence=seq,
                    )
                )
            )
            if float(np.max(np.abs(res.ports["audio"][0].samples))) > 0.05:
                got_mode3_audio = True
                break
        assert got_mode3_audio is True

        # Flush & stop cleanly
        flush_res = adapter.flush()
        assert flush_res is not None
        adapter.stop()
    finally:
        adapter.dispose()
        srv.shutdown()
        srv.server_close()


def test_web_service_import_and_graph_validation(tmp_path: Path) -> None:
    from obliviousmic.web.service import WebService

    zip_path, _, _ = build_zip(PKG, tmp_path / "dist")
    service = WebService(root=tmp_path / "web-data")
    try:
        service.plugins.install(zip_path, trusted=True)
        reg = service.registry.get("io.github.changtianyise12oj.omnivoice")
        assert reg.manifest.document["display_names"]["zh-CN"] == "全能声境 · OmniVoice"
        assert reg.manifest.document["display_names"]["en"] == "OmniVoice Studio"

        # Execute zero-input check_backends action via real WebService job manager
        job = service.module_action(
            "io.github.changtianyise12oj.omnivoice",
            "check_backends",
            {},
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            current = service.jobs.get(job["job_id"])
            if current["state"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        final_job = service.jobs.get(job["job_id"])
        assert final_job["state"] == "completed", final_job
        assert final_job["result"]["ok"] is True
        assert final_job["result"]["connection_mode"] == "auto"
        assert "checks" in final_job["result"]
        assert "profiles" in final_job["result"]

        # Validate & apply a real multi-port DAG graph via WebService (same path as WebUI "Validate & Apply")
        ws = service.workspace()
        cfg = ws["configuration"]
        dag_graph = {
            "graph_schema": 1,
            "graph_id": cfg["graph"]["graph_id"],
            "revision": cfg["graph"]["revision"],
            "execution": "dag",
            "failure_policy": "mute_for_private_route",
            "nodes": [
                {"id": "capture_1", "type": "core.capture"},
                {"id": "kbd", "type": "core.text_source"},
                {
                    "id": "omni",
                    "type": "io.github.changtianyise12oj.omnivoice",
                    "module_version": reg.manifest.document["module_version"],
                    "settings": {
                        "vc_engine": "disabled",
                        "tts_engine": "disabled",
                    },
                },
                {"id": "device_sink_1", "type": "core.device_sink"},
                {"id": "device_sink_2", "type": "core.device_sink"},
                {"id": "hud", "type": "core.text_sink"},
            ],
            "edges": [
                {"from": "capture_1.audio", "to": "omni.audio"},
                {"from": "kbd.text", "to": "omni.text"},
                {"from": "omni.audio", "to": "device_sink_1.audio"},
                {"from": "omni.monitor_audio", "to": "device_sink_2.audio"},
                {"from": "omni.status_text", "to": "hud.text"},
            ],
        }
        applied = service.save_apply_graph(
            {"graph": dag_graph},
            revision=cfg["revision"],
            runtime_revision=service.manager.revision,
        )
        apply_job_id = applied["job"]["job_id"]
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            cur = service.jobs.get(apply_job_id)
            if cur["state"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        final_apply = service.jobs.get(apply_job_id)
        assert final_apply["state"] == "completed", final_apply
    finally:
        service.close()

