"""Mock HTTP tests for GPT-SoVITS, Fish Speech, Custom HTTP TTS, Applio VC, and Mode 3 ASR."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from package.adapters.asr_http import EnergyVADSegmenter, OpenAICompatibleASRAdapter
from package.adapters.base import encode_wav_bytes
from package.adapters.tts_fishspeech import FishSpeechTTSAdapter
from package.adapters.tts_gptsovits import GPTSoVITSTTSAdapter
from package.adapters.tts_http_custom import CustomHTTPTTSAdapter
from package.adapters.vc_applio import ApplioVCAdapter
from package.profiles import TTSProfileConfig, VCProfileConfig, VoiceProfile


def _make_sample_wav(sr: int = 32000, frames: int = 3200) -> bytes:
    t = np.arange(frames, dtype=np.float32) / float(sr)
    sig = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    return encode_wav_bytes(sig, sr)


def _start_server(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{port}"


def test_gptsovits_adapter_weight_hot_swap_and_streaming() -> None:
    calls: list[str] = []
    wav_data = _make_sample_wav(32000, 3200)

    class MockGSV(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def do_GET(self) -> None:
            calls.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"message":"success"}')

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            calls.append(f"POST:{self.path}:{body['text']}")
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_data)))
            self.end_headers()
            self.wfile.write(wav_data)

    srv, url = _start_server(MockGSV)
    try:
        adapter = GPTSoVITSTTSAdapter(url, streaming_mode=2)
        assert adapter.health_check() is True

        prof = VoiceProfile(
            id="v1",
            tts=TTSProfileConfig(
                enabled=True,
                engine="gpt_sovits",
                gpt_weights="models/a.ckpt",
                sovits_weights="models/a.pth",
                ref_audio="refs/a.wav",
                ref_text="测试参考",
            ),
        )
        chunks1 = list(adapter.synthesize_stream("第一句", prof))
        assert sum(c[0].shape[0] for c in chunks1) == 3200
        assert chunks1[0][1] == 32000
        # Second call with same weights skips /set_*_weights
        calls_before = len(calls)
        chunks2 = list(adapter.synthesize_stream("第二句", prof))
        assert sum(c[0].shape[0] for c in chunks2) == 3200
        new_calls = calls[calls_before:]
        assert not any("/set_gpt_weights" in c for c in new_calls)
        assert any("POST:/tts:第二句" == c for c in new_calls)
    finally:
        srv.shutdown()
        srv.server_close()


def test_fish_speech_and_custom_http_tts(tmp_path: Path) -> None:
    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(_make_sample_wav(24000, 1200))
    resp_wav = _make_sample_wav(44100, 4410)
    seen_payloads: list[dict[str, Any]] = []

    class MockFish(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_payloads.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(resp_wav)))
            self.end_headers()
            self.wfile.write(resp_wav)

    srv, url = _start_server(MockFish)
    try:
        fish = FishSpeechTTSAdapter(url, streaming=True)
        assert fish.health_check() is True
        prof = VoiceProfile(
            id="fish1",
            tts=TTSProfileConfig(
                enabled=True, engine="fish_speech", ref_audio=str(ref_wav), ref_text="hello"
            ),
        )
        chunks = list(fish.synthesize_stream("Hello Fish", prof))
        assert sum(c[0].shape[0] for c in chunks) == 4410
        assert len(seen_payloads[0]["references"]) == 1

        custom = CustomHTTPTTSAdapter(f"{url}/custom")
        c_chunks = list(custom.synthesize_stream("Custom test", prof))
        assert sum(c[0].shape[0] for c in c_chunks) == 4410
    finally:
        srv.shutdown()
        srv.server_close()


def test_applio_vc_adapter_binary_protocol() -> None:
    loaded_models: list[str] = []

    class MockApplio(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a: Any) -> None:
            pass

        def do_GET(self) -> None:
            body = b'{"status":"ok","model_loaded":true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length) if length else b""
            if self.path == "/load_model":
                cfg = json.loads(raw.decode("utf-8"))
                loaded_models.append(cfg["model_path"])
                resp = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
            elif self.path == "/convert":
                pcm = np.frombuffer(raw, dtype="<f4").copy()
                out = (pcm * 0.5).astype("<f4").tobytes()
                self.send_response(200)
                self.send_header("X-Sample-Rate", "48000")
                self.send_header("X-Latency-Ms", "12.5")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
            else:
                resp = b'{"status":"unloaded"}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

    srv, url = _start_server(MockApplio)
    try:
        vc = ApplioVCAdapter(url)
        assert vc.health_check() is True
        prof = VoiceProfile(
            id="vc1",
            vc=VCProfileConfig(enabled=True, engine="applio_rvc", model_path="voice.pth", pitch=2),
        )
        inp = np.full((9600, 1), 0.4, dtype=np.float32)
        out, sr, latency_ms = vc.convert_chunk(inp, 48000, prof, pitch_offset=1)
        assert sr == 48000
        assert out.shape == (9600, 1)
        assert np.allclose(out, 0.2, atol=1e-5)
        assert latency_ms == 12.5
        assert loaded_models == ["voice.pth"]
        vc.unload_model()
    finally:
        srv.shutdown()
        srv.server_close()


def test_builtin_vad_and_openai_asr_adapter() -> None:
    vad = EnergyVADSegmenter(
        sample_rate=16000, threshold_db=-30.0, silence_ms=200, min_speech_ms=200, max_segment_ms=5000
    )
    silence = np.zeros((1600, 1), dtype=np.float32)
    speech = np.full((1600, 1), 0.3, dtype=np.float32)

    assert vad.feed(silence) is None
    assert vad.feed(speech) is None
    assert vad.feed(speech) is None
    assert vad.feed(speech) is None
    assert vad.feed(silence) is None
    utterance = vad.feed(silence)
    assert utterance is not None and utterance.shape[0] >= 4800

    class MockASR(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(length)
            assert b"speech.wav" in body
            resp = json.dumps({"text": "识别成功测试"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv, url = _start_server(MockASR)
    try:
        asr = OpenAICompatibleASRAdapter(f"{url}/v1/audio/transcriptions", api_key="test-key")
        text = asr.transcribe(utterance, 16000, language="zh")
        assert text == "识别成功测试"
    finally:
        srv.shutdown()
        srv.server_close()


def test_gptsovits_warmup_and_cold_queue_anti_backlog() -> None:
    calls: list[str] = []

    class MockWarmupGSV(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def do_GET(self) -> None:
            calls.append(self.path.split("?", 1)[0])
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(length)
            calls.append("/tts")
            wav = encode_wav_bytes(np.zeros(800, dtype=np.float32), 32000)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav)))
            self.end_headers()
            self.wfile.write(wav)

    srv, url = _start_server(MockWarmupGSV)
    try:
        adapter = GPTSoVITSTTSAdapter(url, streaming_mode=2)
        prof = VoiceProfile(
            id="demo",
            tts=TTSProfileConfig(
                enabled=True,
                engine="gpt_sovits",
                gpt_weights="g.ckpt",
                sovits_weights="s.pth",
                ref_audio="ref.wav",
                ref_text="hi",
            ),
        )
        assert adapter.is_warmed_for(prof) is False
        assert adapter.warmup(prof) is True
        assert adapter.is_warmed_for(prof) is True
        assert calls == ["/set_gpt_weights", "/set_sovits_weights", "/tts"]

        # Second warmup for same profile is an instant no-op
        assert adapter.warmup(prof) is True
        assert len(calls) == 3

        # Cache reset clears warm flag
        adapter.reset_weight_cache()
        assert adapter.is_warmed_for(prof) is False
    finally:
        srv.shutdown()
        srv.server_close()

    # Verify cold queue retains only latest utterance before warmup completes
    from package.runtime import OmniVoiceModule

    mod = OmniVoiceModule()
    mod._settings = {"tts_engine": "gpt_sovits", "tts_queue_max": 8}
    mod._tts_warming = True
    for i in range(5):
        mod._enqueue_text(mod._mode2_text_queue, f"msg-{i}", "zh-CN")
    assert mod._mode2_text_queue.qsize() == 1
    latest_text, _, _ = mod._mode2_text_queue.get_nowait()
    assert latest_text == "msg-4"
