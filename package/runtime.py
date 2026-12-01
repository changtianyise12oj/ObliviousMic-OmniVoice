"""SPDX-License-Identifier: Apache-2.0. OmniVoice Studio Module API v1 runtime entrypoint."""

from __future__ import annotations

import json
import os
import queue
import threading
import time
import webbrowser
from collections import deque
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from obliviousmic.sdk import (
    AudioFormat,
    AudioPacket,
    FlushResult,
    Latency,
    PortBundle,
    PrepareContext,
    PublicModuleError,
    StreamContext,
    TextSegment,
)

from .adapters.asr_http import EnergyVADSegmenter, OpenAICompatibleASRAdapter
from .adapters.base import AdapterError, TTSAdapter, VCAdapter
from .adapters.tts_fishspeech import FishSpeechTTSAdapter
from .adapters.tts_gptsovits import GPTSoVITSTTSAdapter
from .adapters.tts_http_custom import CustomHTTPTTSAdapter
from .adapters.vc_applio import ApplioVCAdapter
from .audio_pipeline import DualTrackAudioPipeline, PipelineSnapshot, match_channels
from .console_server import CONSOLE_HOT_FIELDS, LocalConsoleServer
from .i18n import resolve_language, t
from .process_manager import (
    BackendState,
    ManagedServiceSpec,
    ProcessManager,
    detect_engine_python,
)
from .profiles import ProfileStore

_ACTIVE_LOCK = threading.Lock()
_ACTIVE_INSTANCES: set[OmniVoiceModule] = set()

_MAIN_MODE_CODES = {"passthrough": 0, "vc": 1, "asr_tts": 2}
_PERF_MODE_CODES = {"fast_switch": 0, "game_saver": 1}


def _load_manifest_dict() -> dict[str, Any]:
    return json.loads(Path(__file__).with_name("obliviousmic.module.json").read_text("utf-8"))


def _resolve_base_url(explicit: str, port: int) -> str:
    cleaned = str(explicit or "").strip()
    if cleaned:
        return cleaned.rstrip("/")
    return f"http://127.0.0.1:{int(port)}"


def _build_tts_adapter(engine: str, settings: dict[str, Any]) -> TTSAdapter | None:
    if engine == "gpt_sovits":
        url = _resolve_base_url(
            settings.get("gptsovits_base_url", ""), int(settings.get("gptsovits_port", 9880))
        )
        return GPTSoVITSTTSAdapter(
            url, streaming_mode=int(settings.get("gptsovits_streaming_mode", 2))
        )
    if engine == "fish_speech":
        url = _resolve_base_url(
            settings.get("fish_base_url", ""), int(settings.get("fish_port", 8080))
        )
        return FishSpeechTTSAdapter(url, api_key=str(settings.get("fish_api_key", "")))
    if engine == "http_custom":
        return CustomHTTPTTSAdapter(
            url=str(settings.get("custom_tts_url", "")),
            method=str(settings.get("custom_tts_method", "POST")),
            headers_json=str(settings.get("custom_tts_headers_json", "{}")),
            body_template=str(
                settings.get(
                    "custom_tts_body_template",
                    '{"text": "{text}", "voice": "{voice}", "lang": "{lang}", "speed": {speed}}',
                )
            ),
        )
    return None


class _TextDeduplicator:
    """Strictly deduplicates org.obliviousmic.text.v1 packets by (stream_id, epoch_id, id, revision)."""

    def __init__(self, max_entries: int = 2048) -> None:
        self._stream_key: tuple[str, int] | None = None
        self._seen: dict[str, int] = {}
        self._order: deque[str] = deque()
        self._max_entries = max_entries

    def reset(self) -> None:
        self._stream_key = None
        self._seen.clear()
        self._order.clear()

    def accept(self, packet: Any) -> TextSegment | None:
        try:
            seg = TextSegment.from_packet(packet)
        except Exception:
            return None
        stream_key = (packet.stream_id, packet.epoch_id)
        if self._stream_key != stream_key:
            self._stream_key = stream_key
            self._seen.clear()
            self._order.clear()
        if not seg.final or not seg.text.strip():
            return None
        prev_rev = self._seen.get(seg.segment_id)
        if prev_rev is not None and seg.revision <= prev_rev:
            return None
        if seg.segment_id not in self._seen:
            self._order.append(seg.segment_id)
            while len(self._order) > self._max_entries:
                evicted = self._order.popleft()
                self._seen.pop(evicted, None)
        self._seen[seg.segment_id] = seg.revision
        return seg


class OmniVoiceModule:
    """ObliviousMic Module API v1 unified voice hub."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._settings: dict[str, Any] = {}
        self._context: PrepareContext | None = None
        self._stream: StreamContext | None = None
        self._in_fmt: AudioFormat | None = None
        self._out_fmt: AudioFormat | None = None
        self._tts_out_fmt: AudioFormat | None = None
        self._asr_tts_out_fmt: AudioFormat | None = None

        self._pipeline: DualTrackAudioPipeline | None = None
        self._profiles = ProfileStore()
        self._process_mgr: ProcessManager | None = None
        self._console: LocalConsoleServer | None = None
        self._vc_adapter: VCAdapter | None = None
        self._tts_adapters: dict[str, TTSAdapter] = {}
        self._asr_adapter: OpenAICompatibleASRAdapter | None = None
        self._vad: EnergyVADSegmenter | None = None

        self._mode2_dedup = _TextDeduplicator()
        self._mode3_dedup = _TextDeduplicator()

        self._vc_in_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=32)
        self._asr_in_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=64)
        self._mode2_text_queue: queue.Queue[tuple[str, str, float]] = queue.Queue(maxsize=64)
        self._mode3_text_queue: queue.Queue[tuple[str, str, float]] = queue.Queue(maxsize=64)
        self._status_outbox: deque[str] = deque(maxlen=32)

        self._stop_workers = threading.Event()
        self._reload_profiles_evt = threading.Event()
        self._tts_warmup_evt = threading.Event()
        self._mode2_cancel_evt = threading.Event()
        self._mode3_cancel_evt = threading.Event()
        self._workers: list[threading.Thread] = []

        self._status_seq = 0
        self._last_media_time = Fraction(0)
        self._last_out_seq = 0
        self._vc_latency_ms = 0.0
        self._tts_first_chunk_ms = 0.0
        self._last_error_code: str | None = None
        self._mode2_synthesizing = False
        self._mode3_synthesizing = False
        self._tts_warming = False
        self._tts_warmup_failed_key: tuple[str, str, str] | None = None
        self._disposed = False

    @staticmethod
    def validate_settings(config: dict[str, Any]) -> None:
        """Pure, side-effect-free cross-field settings validation (no I/O)."""
        headers_raw = config.get("custom_tts_headers_json", "{}")
        if headers_raw:
            try:
                parsed = json.loads(str(headers_raw))
            except Exception as exc:
                raise PublicModuleError("invalid_custom_tts_headers") from exc
            if not isinstance(parsed, dict):
                raise PublicModuleError("invalid_custom_tts_headers")

        # Ensure locally auto-started services do not collide on identical ports
        if config.get("connection_mode", "auto") != "external_only":
            used_ports: dict[int, str] = {}
            if config.get("vc_engine") == "applio_rvc" and config.get("applio_auto_start", True):
                p = int(config.get("applio_port", 9890))
                used_ports[p] = "applio_rvc"
            tts_eng = config.get("tts_engine")
            if tts_eng == "gpt_sovits" and config.get("gptsovits_auto_start", True):
                p = int(config.get("gptsovits_port", 9880))
                if p in used_ports:
                    raise PublicModuleError("backend_port_conflict")
                used_ports[p] = "gpt_sovits"
            if tts_eng == "fish_speech" and config.get("fish_auto_start", True):
                p = int(config.get("fish_port", 8080))
                if p in used_ports:
                    raise PublicModuleError("backend_port_conflict")
                used_ports[p] = "fish_speech"

    def validate_parameters(self, merged: dict[str, Any]) -> None:
        """Pure hot-parameter validation; never blocks or touches I/O."""
        self.validate_settings(merged)

    def describe(self) -> dict[str, Any]:
        return _load_manifest_dict()

    def _lang(self) -> str:
        return resolve_language(self._settings.get("ui_language", "auto"))

    def _push_status(self, key: str, **kwargs: Any) -> None:
        if not self._settings.get("emit_status_text", True):
            return
        msg = t(key, self._lang(), **kwargs)
        if msg:
            self._status_outbox.append(msg)

    def _on_process_event(self, event_type: str, service_name: str, payload: dict[str, Any]) -> None:
        engine = str(payload.get("engine", service_name))
        if event_type == "backend_starting":
            self._push_status("status_waking_backend", engine=engine)
        elif event_type == "backend_ready":
            self._last_error_code = None
            if payload.get("attached_external"):
                self._push_status("status_backend_ready_external", engine=engine)
            else:
                self._push_status("status_backend_ready", engine=engine)
        elif event_type == "backend_failed":
            self._last_error_code = "backend_unavailable"
            self._push_status("status_backend_failed", engine=engine)
        elif event_type == "all_unloaded":
            if isinstance(self._vc_adapter, ApplioVCAdapter):
                self._vc_adapter.reset_model_cache()
            gsv = self._tts_adapters.get("gpt_sovits")
            if isinstance(gsv, GPTSoVITSTTSAdapter):
                gsv.reset_weight_cache()
            if payload.get("reason") == "game_saver":
                self._push_status("status_game_saver_unloaded")
            elif payload.get("reason") == "manual":
                self._push_status("status_backends_unloaded")

    def prepare(self, context: PrepareContext, settings: dict[str, Any]) -> None:
        self._cleanup_runtime()
        self._context = context
        self._settings = dict(settings)
        self._in_fmt = context.inputs.get("audio")
        self._out_fmt = context.outputs.get("audio") or self._in_fmt
        self._tts_out_fmt = context.outputs.get("tts_audio")
        self._asr_tts_out_fmt = context.outputs.get("asr_tts_audio")
        if self._in_fmt is None or self._out_fmt is None:
            raise PublicModuleError("audio_port_missing")

        self._pipeline = DualTrackAudioPipeline(
            sample_rate=self._out_fmt.sample_rate,
            channels=self._out_fmt.channels,
        )
        self._vad = EnergyVADSegmenter(
            sample_rate=self._in_fmt.sample_rate,
            threshold_db=float(self._settings.get("asr_vad_threshold_db", -38.0)),
            silence_ms=int(self._settings.get("asr_vad_silence_ms", 700)),
            min_speech_ms=int(self._settings.get("asr_vad_min_speech_ms", 350)),
            max_segment_ms=int(self._settings.get("asr_vad_max_segment_ms", 12000)),
        )

        # Load profiles (allowed in prepare)
        self._profiles.load_from_settings(self._settings)

        # Configure engine adapters & ProcessManager
        self._setup_adapters_and_processes()
        self._sync_power_policy()

        # Start optional loopback-only real-time web console (127.0.0.1 only)
        if bool(self._settings.get("console_enabled", True)):
            self._console = LocalConsoleServer(
                port=int(self._settings.get("console_port", 9895)),
                get_state=self.console_state,
                apply_update=self.apply_console_update,
                enqueue_speak=self.enqueue_manual_tts,
                reload_profiles=self.reload_profiles_now,
                unload_now=self.console_unload_now,
            )
            self._console.start()

        with _ACTIVE_LOCK:
            _ACTIVE_INSTANCES.add(self)

    def _setup_adapters_and_processes(self) -> None:
        cfg = self._settings
        self._tts_adapters = {}
        self._vc_adapter = None

        pm = ProcessManager(
            log_dir=str(cfg.get("log_dir", "")),
            on_event=self._on_process_event,
        )
        startup_timeout = float(cfg.get("backend_startup_timeout_s", 120.0))
        connection_mode = str(cfg.get("connection_mode", "auto") or "auto")
        allow_local_spawn = connection_mode != "external_only"

        # 1. VC Backend (Applio RVC)
        vc_engine = cfg.get("vc_engine", "applio_rvc")
        if vc_engine == "applio_rvc":
            applio_port = int(cfg.get("applio_port", 9890))
            applio_url = _resolve_base_url(cfg.get("applio_base_url", ""), applio_port)
            vc_adapter = ApplioVCAdapter(
                applio_url,
                block_ms=int(cfg.get("applio_block_ms", 200)),
                crossfade_ms=int(cfg.get("applio_crossfade_ms", 40)),
                extra_ms=int(cfg.get("applio_extra_ms", 400)),
            )
            self._vc_adapter = vc_adapter

            applio_root = str(cfg.get("applio_root_dir", "")).strip()
            auto_start = (
                allow_local_spawn
                and bool(cfg.get("applio_auto_start", True))
                and bool(applio_root)
                and Path(applio_root).is_dir()
            )
            worker_script = str((Path(__file__).resolve().parent / "workers" / "applio_vc_worker.py").resolve())
            cmd: list[str] = []
            if auto_start:
                py_exe = detect_engine_python(applio_root, str(cfg.get("applio_python_exe", "")))
                cmd = [
                    py_exe,
                    worker_script,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(applio_port),
                    "--applio-root",
                    applio_root,
                    "--device",
                    str(cfg.get("applio_device", "cuda") or "cuda"),
                ]
            pm.register(
                ManagedServiceSpec(
                    name="vc",
                    engine="applio_rvc",
                    command=cmd,
                    cwd=applio_root,
                    health_probe=vc_adapter.health_check,
                    graceful_stop=vc_adapter.shutdown_remote,
                    startup_timeout_s=startup_timeout,
                    auto_start=auto_start,
                    connection_mode=connection_mode,
                )
            )

        # 2. TTS Backends (GPT-SoVITS / Fish Speech / Custom HTTP)
        tts_engine = cfg.get("tts_engine", "gpt_sovits")
        if tts_engine != "disabled":
            adapter = _build_tts_adapter(tts_engine, cfg)
            if adapter is not None:
                self._tts_adapters[tts_engine] = adapter
            if tts_engine == "gpt_sovits" and isinstance(adapter, GPTSoVITSTTSAdapter):
                gsv_root = str(cfg.get("gptsovits_root_dir", "")).strip()
                gsv_port = int(cfg.get("gptsovits_port", 9880))
                auto_start = (
                    allow_local_spawn
                    and bool(cfg.get("gptsovits_auto_start", True))
                    and bool(gsv_root)
                    and Path(gsv_root).is_dir()
                )
                cmd = []
                gsv_env: dict[str, str] = {}
                if auto_start:
                    py_exe = detect_engine_python(gsv_root, str(cfg.get("gptsovits_python_exe", "")))
                    api_script = str(Path(gsv_root) / "api_v2.py")
                    cmd = [py_exe, "-I", api_script, "-a", "127.0.0.1", "-p", str(gsv_port)]
                    gsv_cfg = str(cfg.get("gptsovits_config_path", "")).strip()
                    if gsv_cfg:
                        cmd.extend(["-c", gsv_cfg])
                    runtime_dir = Path(gsv_root) / "runtime"
                    if runtime_dir.is_dir():
                        gsv_env["PATH"] = str(runtime_dir) + os.pathsep + os.environ.get("PATH", "")
                pm.register(
                    ManagedServiceSpec(
                        name="tts",
                        engine="gpt_sovits",
                        command=cmd,
                        cwd=gsv_root,
                        health_probe=adapter.health_check,
                        graceful_stop=adapter.shutdown_remote,
                        startup_timeout_s=startup_timeout,
                        auto_start=auto_start,
                        env_overrides=gsv_env,
                        connection_mode=connection_mode,
                    )
                )
            elif tts_engine == "fish_speech" and isinstance(adapter, FishSpeechTTSAdapter):
                fish_root = str(cfg.get("fish_root_dir", "")).strip()
                fish_port = int(cfg.get("fish_port", 8080))
                auto_start = (
                    allow_local_spawn
                    and bool(cfg.get("fish_auto_start", True))
                    and bool(fish_root)
                    and Path(fish_root).is_dir()
                )
                cmd = []
                if auto_start:
                    py_exe = detect_engine_python(fish_root, str(cfg.get("fish_python_exe", "")))
                    api_script = str(Path(fish_root) / "tools" / "api_server.py")
                    cmd = [py_exe, api_script, "--listen", f"127.0.0.1:{fish_port}"]
                    ckpt = str(cfg.get("fish_checkpoint_dir", "")).strip()
                    if ckpt:
                        cmd.extend(["--llama-checkpoint-path", ckpt])
                        vq = Path(ckpt) / "firefly-gan-vq-fsq-8x1024-21hz-generator.pth"
                        if vq.is_file():
                            cmd.extend(["--decoder-checkpoint-path", str(vq)])
                pm.register(
                    ManagedServiceSpec(
                        name="tts",
                        engine="fish_speech",
                        command=cmd,
                        cwd=fish_root,
                        health_probe=adapter.health_check,
                        graceful_stop=None,
                        startup_timeout_s=startup_timeout,
                        auto_start=auto_start,
                        connection_mode=connection_mode,
                    )
                )

        # 3. Mode 3 Optional Built-in HTTP ASR
        self._refresh_asr_adapter()
        self._process_mgr = pm

    def _refresh_asr_adapter(self) -> None:
        url = str(self._settings.get("asr_http_url", "")).strip()
        if url:
            self._asr_adapter = OpenAICompatibleASRAdapter(
                url=url,
                api_key=str(self._settings.get("asr_http_api_key", "")),
                model=str(self._settings.get("asr_http_model", "whisper-1")),
            )
        else:
            self._asr_adapter = None

    def _get_tts_adapter_for(self, engine: str) -> TTSAdapter | None:
        if engine in self._tts_adapters:
            return self._tts_adapters[engine]
        adapter = _build_tts_adapter(engine, self._settings)
        if adapter is not None:
            self._tts_adapters[engine] = adapter
        return adapter

    def _sync_power_policy(self) -> None:
        if self._process_mgr is None:
            return
        cfg = self._settings
        pipe = self._pipeline
        mode2_active = bool(
            self._mode2_synthesizing
            or self._tts_warming
            or not self._mode2_text_queue.empty()
            or (pipe is not None and pipe.mode2_buffer.buffered_frames > 0)
        )
        mode3_active = bool(
            self._mode3_synthesizing
            or not self._mode3_text_queue.empty()
            or (pipe is not None and pipe.mode3_buffer.buffered_frames > 0)
        )
        self._process_mgr.update_power_inputs(
            performance_mode=str(cfg.get("performance_mode", "fast_switch")),
            main_mode=str(cfg.get("main_mode", "passthrough")),
            mute_mode1=bool(cfg.get("mute_mode1", False)),
            mute_mode2=bool(cfg.get("mute_mode2", False)),
            mute_mode3=bool(cfg.get("mute_mode3", False)),
            mode2_active=mode2_active,
            mode3_active=mode3_active,
            idle_unload_seconds=float(cfg.get("idle_unload_seconds", 5.0)),
            unload_now=bool(cfg.get("unload_backends_now", False)),
        )

    def start(self, stream: StreamContext) -> None:
        self._stream = stream
        self._last_media_time = Fraction(0)
        self._last_out_seq = 0
        self._mode2_dedup.reset()
        self._mode3_dedup.reset()
        self._stop_workers.clear()
        self._mode2_cancel_evt.clear()
        self._mode3_cancel_evt.clear()

        if self._process_mgr is not None:
            self._process_mgr.start_supervisor()
            self._sync_power_policy()

        self._workers = [
            threading.Thread(target=self._vc_worker_loop, name="omnivoice-vc-worker", daemon=True),
            threading.Thread(
                target=self._tts_worker_loop,
                args=("mode2",),
                name="omnivoice-mode2-tts",
                daemon=True,
            ),
            threading.Thread(
                target=self._tts_worker_loop,
                args=("mode3",),
                name="omnivoice-mode3-tts",
                daemon=True,
            ),
            threading.Thread(target=self._asr_worker_loop, name="omnivoice-asr-worker", daemon=True),
            threading.Thread(target=self._control_worker_loop, name="omnivoice-ctrl-worker", daemon=True),
        ]
        for w in self._workers:
            w.start()

        mode_key = f"mode_{self._settings.get('main_mode', 'passthrough')}"
        perf_key = f"perf_{self._settings.get('performance_mode', 'fast_switch')}"
        self._push_status(
            "status_ready",
            mode=t(mode_key, self._lang()),
            perf=t(perf_key, self._lang()),
        )

    def _build_snapshot(self) -> PipelineSnapshot:
        cfg = self._settings
        vc_ready = self._process_mgr.is_ready("vc") if self._process_mgr else False
        return PipelineSnapshot(
            main_mode=str(cfg.get("main_mode", "passthrough")),
            mute_mode1=bool(cfg.get("mute_mode1", False)),
            mute_mode2=bool(cfg.get("mute_mode2", False)),
            mute_mode3=bool(cfg.get("mute_mode3", False)),
            mode2_mix_strategy=str(cfg.get("mode2_mix_strategy", "mix")),
            duck_gain_db=float(cfg.get("duck_gain_db", -12.0)),
            mode2_gain_db=float(cfg.get("mode2_gain_db", 0.0)),
            mode3_gain_db=float(cfg.get("mode3_gain_db", 0.0)),
            crossfade_ms=float(cfg.get("crossfade_ms", 8.0)),
            soft_limiter_ceiling=float(cfg.get("soft_limiter_ceiling", 0.98)),
            vc_ready=vc_ready,
        )

    def _target_tts_warmup_profile(self) -> Any:
        cfg = self._settings
        if str(cfg.get("main_mode", "passthrough")) == "asr_tts":
            return self._profiles.resolve_tts_profile(
                str(cfg.get("mode3_voice", "")),
                fallback_id=str(cfg.get("mode2_voice", "")),
            )
        return self._profiles.resolve_tts_profile(str(cfg.get("mode2_voice", "")))

    def _is_tts_warm_ready(self) -> bool:
        pm = self._process_mgr
        if pm is not None and not pm.is_ready("tts"):
            return False
        if self._tts_warming:
            return False
        prof = self._target_tts_warmup_profile()
        engine = (
            prof.tts.engine
            if (prof is not None and prof.tts.enabled)
            else str(self._settings.get("tts_engine", "gpt_sovits"))
        )
        if engine != "gpt_sovits":
            return True
        adapter = self._tts_adapters.get("gpt_sovits")
        if not isinstance(adapter, GPTSoVITSTTSAdapter):
            return True
        key = adapter.profile_warmup_key(prof)
        if key is None:
            return True
        if self._tts_warmup_failed_key == key:
            return True
        return adapter.is_warmed_for(prof)

    def _enqueue_text(
        self,
        target_queue: queue.Queue[tuple[str, str, float]],
        text: str,
        lang: str,
    ) -> None:
        # While TTS is still cold-starting or warming weights, keep only the latest
        # utterance so queued messages do not burst out all at once upon readiness.
        warm_ready = self._is_tts_warm_ready()
        max_depth = max(1, int(self._settings.get("tts_queue_max", 8))) if warm_ready else 1
        while target_queue.qsize() >= max_depth:
            try:
                target_queue.get_nowait()
            except queue.Empty:
                break
        try:
            target_queue.put_nowait((text, lang, time.monotonic()))
        except queue.Full:
            pass

    def _enqueue_audio_nonblocking(self, target_queue: queue.Queue[np.ndarray], samples: np.ndarray) -> None:
        chunk = np.ascontiguousarray(samples, dtype=np.float32).copy()
        if target_queue.full():
            try:
                target_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            target_queue.put_nowait(chunk)
        except queue.Full:
            pass

    def process(self, bundle: PortBundle) -> PortBundle:
        """Real-time audio/text processing callback: strictly non-blocking, zero I/O."""
        assert self._pipeline is not None and self._out_fmt is not None

        cfg = self._settings
        main_mode = str(cfg.get("main_mode", "passthrough"))
        mute_mode1 = bool(cfg.get("mute_mode1", False))
        mute_mode2 = bool(cfg.get("mute_mode2", False))
        mute_mode3 = bool(cfg.get("mute_mode3", False))
        asr_source = str(cfg.get("asr_source", "port_only"))

        # 1. Mode 2 independent parallel manual text TTS port
        for pkt in bundle.ports.get("text", ()):
            seg = self._mode2_dedup.accept(pkt)
            if seg is not None and not mute_mode2:
                self._mode2_cancel_evt.clear()
                self._enqueue_text(self._mode2_text_queue, seg.text, seg.language)
                if self._process_mgr is not None:
                    self._process_mgr.request_service("tts")

        # 2. Mode 3 external Whisper / ASR text port
        if main_mode == "asr_tts" and not mute_mode3 and asr_source in ("port_only", "hybrid"):
            for pkt in bundle.ports.get("asr_text", ()):
                seg = self._mode3_dedup.accept(pkt)
                if seg is not None:
                    self._mode3_cancel_evt.clear()
                    self._enqueue_text(self._mode3_text_queue, seg.text, seg.language)
                    if self._process_mgr is not None:
                        self._process_mgr.request_service("tts")

        # 3. Audio processing (strictly in-memory ring buffers + soft limiter)
        snap = self._build_snapshot()
        audio_outputs: list[AudioPacket] = []
        tts_outputs: list[AudioPacket] = []
        asr_tts_outputs: list[AudioPacket] = []
        split_m2 = self._tts_out_fmt is not None
        split_m3 = self._asr_tts_out_fmt is not None
        for pkt in bundle.ports.get("audio", ()):
            if not isinstance(pkt, AudioPacket):
                continue
            self._last_media_time = pkt.media_end
            self._last_out_seq = pkt.sequence

            # Non-blocking background handoff for VC / built-in Mode 3 ASR
            if main_mode == "vc" and not mute_mode1 and self._vc_adapter is not None:
                self._enqueue_audio_nonblocking(self._vc_in_queue, pkt.samples)
            elif (
                main_mode == "asr_tts"
                and not mute_mode3
                and asr_source in ("builtin_http", "hybrid")
                and self._asr_adapter is not None
            ):
                self._enqueue_audio_nonblocking(self._asr_in_queue, pkt.samples)

            main_mixed, tts_mixed, asr_tts_mixed = self._pipeline.process_frame_split(
                pkt.samples, snap, split_mode2=split_m2, split_mode3=split_m3
            )
            out_pkt = AudioPacket(
                samples=main_mixed,
                format=self._out_fmt,
                media_start=pkt.media_start,
                stream_id=pkt.stream_id,
                epoch_id=pkt.epoch_id,
                sequence=pkt.sequence,
                flags=pkt.flags,
            )
            audio_outputs.append(out_pkt)
            if self._tts_out_fmt is not None:
                tts_samples = (
                    match_channels(tts_mixed, self._tts_out_fmt.channels)
                    if self._tts_out_fmt.channels != self._out_fmt.channels
                    else tts_mixed
                )
                tts_outputs.append(
                    AudioPacket(
                        samples=tts_samples,
                        format=self._tts_out_fmt,
                        media_start=pkt.media_start,
                        stream_id=pkt.stream_id,
                        epoch_id=pkt.epoch_id,
                        sequence=pkt.sequence,
                        flags=pkt.flags,
                    )
                )
            if self._asr_tts_out_fmt is not None:
                asr_samples = (
                    match_channels(asr_tts_mixed, self._asr_tts_out_fmt.channels)
                    if self._asr_tts_out_fmt.channels != self._out_fmt.channels
                    else asr_tts_mixed
                )
                asr_tts_outputs.append(
                    AudioPacket(
                        samples=asr_samples,
                        format=self._asr_tts_out_fmt,
                        media_start=pkt.media_start,
                        stream_id=pkt.stream_id,
                        epoch_id=pkt.epoch_id,
                        sequence=pkt.sequence,
                        flags=pkt.flags,
                    )
                )

        # Sync power policy state (pure in-memory lock)
        self._sync_power_policy()

        out_ports: dict[str, tuple[Any, ...]] = {}
        if audio_outputs:
            out_ports["audio"] = tuple(audio_outputs)
        if tts_outputs:
            out_ports["tts_audio"] = tuple(tts_outputs)
        if asr_tts_outputs:
            out_ports["asr_tts_audio"] = tuple(asr_tts_outputs)

        # 4. Optional status_text HUD metadata packets
        if cfg.get("emit_status_text", True) and self._status_outbox and self._stream is not None:
            status_packets = []
            node_id = self._context.node_instance_id if self._context else "omnivoice"
            lang = self._lang()
            while self._status_outbox:
                text_msg = self._status_outbox.popleft()
                self._status_seq += 1
                seg = TextSegment(
                    segment_id=f"omnivoice-status-{self._status_seq}",
                    text=text_msg,
                    start=self._last_media_time,
                    end=self._last_media_time,
                    language=lang,
                    final=True,
                    revision=0,
                )
                status_packets.append(seg.to_packet(node_id, self._stream, private=True))
            if status_packets:
                out_ports["status_text"] = tuple(status_packets)

        return PortBundle(out_ports)

    def update_parameters(self, change: dict[str, Any]) -> None:
        """Hot parameter update serialized with process(): strictly non-blocking, zero I/O."""
        old = self._settings
        new = {**old, **change}
        self._settings = new

        if "main_mode" in change and change["main_mode"] != old.get("main_mode"):
            mode_key = f"mode_{change['main_mode']}"
            self._push_status("status_mode_switched", mode=t(mode_key, self._lang()))
            if change["main_mode"] == "vc" and self._process_mgr is not None:
                self._process_mgr.request_service("vc")
            elif change["main_mode"] == "asr_tts" and self._process_mgr is not None:
                self._process_mgr.request_service("tts")

        if "performance_mode" in change and change["performance_mode"] != old.get("performance_mode"):
            perf_key = f"perf_{change['performance_mode']}"
            self._push_status("status_perf_switched", perf=t(perf_key, self._lang()))

        if change.get("mute_mode2") is True:
            self._mode2_cancel_evt.set()
            self._drain_queue(self._mode2_text_queue)
            if self._pipeline is not None:
                self._pipeline.mode2_buffer.clear()
        elif change.get("mute_mode2") is False:
            self._mode2_cancel_evt.clear()

        if change.get("mute_mode3") is True:
            self._mode3_cancel_evt.set()
            self._drain_queue(self._mode3_text_queue)
            if self._pipeline is not None:
                self._pipeline.mode3_buffer.clear()
            if self._vad is not None:
                self._vad.reset()
        elif change.get("mute_mode3") is False:
            self._mode3_cancel_evt.clear()

        for field_name, track_key in (
            ("mode1_voice", "track_mode1"),
            ("mode2_voice", "track_mode2"),
            ("mode3_voice", "track_mode3"),
        ):
            if field_name in change and change[field_name] != old.get(field_name):
                vid = str(change[field_name] or "").strip()
                prof = self._profiles.get(vid) if vid else None
                label = prof.label(self._lang()) if prof else (vid or "auto")
                self._push_status("status_voice_switched", track=t(track_key, self._lang()), voice=label)
                if field_name in ("mode2_voice", "mode3_voice"):
                    self._tts_warmup_failed_key = None
                    self._tts_warmup_evt.set()

        if any(
            k in change
            for k in ("profiles_path", "models_root_dir", "refs_root_dir", "reload_profiles_token")
        ):
            self._reload_profiles_evt.set()

        if "gptsovits_streaming_mode" in change:
            gsv = self._tts_adapters.get("gpt_sovits")
            if isinstance(gsv, GPTSoVITSTTSAdapter):
                gsv.streaming_mode = int(change["gptsovits_streaming_mode"])

        if any(
            k in change
            for k in (
                "custom_tts_url",
                "custom_tts_method",
                "custom_tts_headers_json",
                "custom_tts_body_template",
            )
        ):
            self._tts_adapters.pop("http_custom", None)

        if "fish_api_key" in change:
            fish = self._tts_adapters.get("fish_speech")
            if isinstance(fish, FishSpeechTTSAdapter):
                fish.api_key = str(change["fish_api_key"] or "").strip()

        if any(k in change for k in ("asr_http_url", "asr_http_api_key", "asr_http_model")):
            self._refresh_asr_adapter()

        if self._vad is not None and any(
            k in change
            for k in (
                "asr_vad_threshold_db",
                "asr_vad_silence_ms",
                "asr_vad_min_speech_ms",
                "asr_vad_max_segment_ms",
            )
        ):
            self._vad.update_config(
                threshold_db=float(new.get("asr_vad_threshold_db", -38.0)),
                silence_ms=int(new.get("asr_vad_silence_ms", 700)),
                min_speech_ms=int(new.get("asr_vad_min_speech_ms", 350)),
                max_segment_ms=int(new.get("asr_vad_max_segment_ms", 12000)),
            )

        self._sync_power_policy()

    def report_latency(self) -> Latency:
        main_mode = self._settings.get("main_mode", "passthrough")
        if main_mode == "vc":
            block_ms = int(self._settings.get("applio_block_ms", 200))
            return Latency(seconds=Fraction(block_ms, 1000), mode="variable")
        return Latency(seconds=Fraction(0), mode="variable")

    def report_monitor(self) -> dict[str, Any]:
        """Fast lock-free scalar telemetry (<= 32 fields, zero I/O)."""
        cfg = self._settings
        pm = self._process_mgr
        pipe = self._pipeline
        sr = self._out_fmt.sample_rate if self._out_fmt else 48000
        metrics: dict[str, Any] = {
            "active_mode_code": _MAIN_MODE_CODES.get(str(cfg.get("main_mode", "passthrough")), 0),
            "performance_mode_code": _PERF_MODE_CODES.get(
                str(cfg.get("performance_mode", "fast_switch")), 0
            ),
            "mute_mode1": bool(cfg.get("mute_mode1", False)),
            "mute_mode2": bool(cfg.get("mute_mode2", False)),
            "mute_mode3": bool(cfg.get("mute_mode3", False)),
            "vc_backend_state": pm.state_code_of("vc") if pm else 0,
            "tts_backend_state": pm.state_code_of("tts") if pm else 0,
            "vc_ready": pm.is_ready("vc") if pm else False,
            "tts_ready": self._is_tts_warm_ready() if pm else False,
            "tts_warming": bool(self._tts_warming),
            "vc_external_attached": pm.is_external_attached("vc") if pm else False,
            "tts_external_attached": pm.is_external_attached("tts") if pm else False,
            "mode2_queue_depth": int(self._mode2_text_queue.qsize()),
            "mode3_queue_depth": int(self._mode3_text_queue.qsize()),
            "vc_buffered_ms": round(pipe.vc_buffer.buffered_ms(sr), 2) if pipe else 0.0,
            "mode2_buffered_ms": round(pipe.mode2_buffer.buffered_ms(sr), 2) if pipe else 0.0,
            "mode3_buffered_ms": round(pipe.mode3_buffer.buffered_ms(sr), 2) if pipe else 0.0,
            "vc_latency_ms": round(self._vc_latency_ms, 2),
            "tts_first_chunk_ms": round(self._tts_first_chunk_ms, 2),
            "mode2_active": bool(pipe.mode2_active) if pipe else False,
            "mode3_active": bool(pipe.mode3_active) if pipe else False,
            "ducking_active": bool(pipe.ducking_active) if pipe else False,
            "profiles_loaded_count": len(self._profiles.profiles),
            "idle_seconds": round(pm.idle_seconds(), 2) if pm else 0.0,
        }
        if self._last_error_code:
            metrics["request_error_code"] = self._last_error_code
        return metrics

    def describe_live_controls(self) -> dict[str, Any]:
        """Declarative live control panel for ObliviousMic Home & Graph UI (lock-free, zero I/O)."""
        cfg = dict(self._settings)
        pm = self._process_mgr

        def _backend_badge(service_key: str, zh_label: str, en_label: str, latency_ms: float) -> dict[str, Any]:
            code = pm.state_code_of(service_key) if pm else 0
            external = pm.is_external_attached(service_key) if pm else False
            if code == 2:
                if service_key == "tts" and not self._is_tts_warm_ready():
                    state = "starting"
                    zh_text, en_text = "预热权重中", "Warming up"
                else:
                    state = "ready"
                    suffix = f" · {round(latency_ms)}ms" if latency_ms > 0 else ""
                    zh_text = ("外部就绪" if external else "就绪") + suffix
                    en_text = ("External" if external else "Ready") + suffix
            elif code == 1:
                state = "starting"
                zh_text, en_text = "启动中", "Starting"
            elif code == 3:
                state = "warning"
                zh_text, en_text = "释放中", "Stopping"
            elif code == 4:
                state = "error"
                zh_text, en_text = "连接异常", "Error"
            else:
                state = "idle"
                zh_text, en_text = "待机", "Idle"
            return {
                "id": service_key,
                "label": {"zh-CN": zh_label, "en": en_label},
                "state": state,
                "text": {"zh-CN": zh_text, "en": en_text},
            }

        def _profile_options(
            *,
            capability: str,
            empty_zh: str,
            empty_en: str,
            current_value: str,
        ) -> list[dict[str, Any]]:
            options: list[dict[str, Any]] = [
                {"value": "", "label": {"zh-CN": empty_zh, "en": empty_en}}
            ]
            seen = {""}
            for pid in list(self._profiles.order):
                prof = self._profiles.profiles.get(pid)
                if prof is None:
                    continue
                if capability == "vc" and not prof.vc.enabled:
                    continue
                if capability == "tts" and not prof.tts.enabled:
                    continue
                zh_name = prof.label("zh-CN")
                en_name = prof.label("en")
                options.append(
                    {
                        "value": prof.id,
                        "label": {
                            "zh-CN": f"{zh_name} ({prof.id})" if zh_name != prof.id else prof.id,
                            "en": f"{en_name} ({prof.id})" if en_name != prof.id else prof.id,
                        },
                    }
                )
                seen.add(prof.id)
            cur = str(current_value or "").strip()
            if cur and cur not in seen:
                options.append({"value": cur, "label": {"zh-CN": cur, "en": cur}})
            return options

        mode1_voice = str(cfg.get("mode1_voice", ""))
        mode2_voice = str(cfg.get("mode2_voice", ""))
        mode3_voice = str(cfg.get("mode3_voice", ""))

        return {
            "schema_version": 1,
            "title": {"zh-CN": "全能声境 · 实时控制", "en": "OmniVoice · Live Controls"},
            "status": [
                _backend_badge("vc", "RVC 变声", "RVC VC", self._vc_latency_ms),
                _backend_badge("tts", "TTS 合成", "TTS", self._tts_first_chunk_ms),
            ],
            "controls": [
                {
                    "id": "main_mode",
                    "kind": "segmented",
                    "group": {"zh-CN": "工作模式", "en": "Main Mode"},
                    "label": {"zh-CN": "主麦输出模式", "en": "Main Microphone Mode"},
                    "value": str(cfg.get("main_mode", "passthrough")),
                    "options": [
                        {
                            "value": "passthrough",
                            "label": {"zh-CN": "原声直通", "en": "Passthrough"},
                        },
                        {
                            "value": "vc",
                            "label": {"zh-CN": "模式 1 · 实时变声", "en": "Mode 1 · Realtime VC"},
                        },
                        {
                            "value": "asr_tts",
                            "label": {"zh-CN": "模式 3 · 识别转 TTS", "en": "Mode 3 · ASR to TTS"},
                        },
                    ],
                },
                {
                    "id": "mode1_voice",
                    "kind": "select",
                    "group": {"zh-CN": "三路独立音色", "en": "Independent Voices"},
                    "label": {"zh-CN": "模式 1 · 实时变声角色", "en": "Mode 1 · VC Voice"},
                    "value": mode1_voice,
                    "options": _profile_options(
                        capability="vc",
                        empty_zh="自动选择默认 RVC 角色",
                        empty_en="Auto default RVC voice",
                        current_value=mode1_voice,
                    ),
                },
                {
                    "id": "mode2_voice",
                    "kind": "select",
                    "group": {"zh-CN": "三路独立音色", "en": "Independent Voices"},
                    "label": {"zh-CN": "模式 2 · 手动文字 TTS 角色", "en": "Mode 2 · Manual TTS Voice"},
                    "value": mode2_voice,
                    "options": _profile_options(
                        capability="tts",
                        empty_zh="自动选择默认 TTS 角色",
                        empty_en="Auto default TTS voice",
                        current_value=mode2_voice,
                    ),
                },
                {
                    "id": "mode3_voice",
                    "kind": "select",
                    "group": {"zh-CN": "三路独立音色", "en": "Independent Voices"},
                    "label": {"zh-CN": "模式 3 · 识别转 TTS 角色", "en": "Mode 3 · ASR-TTS Voice"},
                    "value": mode3_voice,
                    "options": _profile_options(
                        capability="tts",
                        empty_zh="跟随模式 2 音色",
                        empty_en="Follow Mode 2 voice",
                        current_value=mode3_voice,
                    ),
                },
                {
                    "id": "mode1_pitch_override",
                    "kind": "range",
                    "group": {"zh-CN": "三路独立音色", "en": "Independent Voices"},
                    "label": {"zh-CN": "模式 1 变调微调", "en": "Mode 1 Pitch Offset"},
                    "value": int(cfg.get("mode1_pitch_override", 0)),
                    "min": -12,
                    "max": 12,
                    "step": 1,
                    "unit": "st",
                },
                {
                    "id": "mute_mode1",
                    "kind": "toggle",
                    "group": {"zh-CN": "快速静音与显存", "en": "Mutes & VRAM"},
                    "label": {"zh-CN": "静音 · 主麦 / 变声", "en": "Mute · Main / VC"},
                    "tone": "danger",
                    "value": bool(cfg.get("mute_mode1", False)),
                },
                {
                    "id": "mute_mode2",
                    "kind": "toggle",
                    "group": {"zh-CN": "快速静音与显存", "en": "Mutes & VRAM"},
                    "label": {"zh-CN": "静音 · 手动 TTS", "en": "Mute · Manual TTS"},
                    "tone": "danger",
                    "value": bool(cfg.get("mute_mode2", False)),
                },
                {
                    "id": "mute_mode3",
                    "kind": "toggle",
                    "group": {"zh-CN": "快速静音与显存", "en": "Mutes & VRAM"},
                    "label": {"zh-CN": "静音 · 识别转 TTS", "en": "Mute · ASR-TTS"},
                    "tone": "danger",
                    "value": bool(cfg.get("mute_mode3", False)),
                },
                {
                    "id": "performance_mode",
                    "kind": "segmented",
                    "group": {"zh-CN": "快速静音与显存", "en": "Mutes & VRAM"},
                    "label": {"zh-CN": "显存策略", "en": "VRAM Policy"},
                    "value": str(cfg.get("performance_mode", "fast_switch")),
                    "options": [
                        {
                            "value": "fast_switch",
                            "label": {"zh-CN": "快速切换（常驻）", "en": "Fast Switch"},
                        },
                        {
                            "value": "game_saver",
                            "label": {"zh-CN": "3A 节能（空闲释放）", "en": "3A Game Saver"},
                        },
                    ],
                },
                {
                    "id": "unload_backends_now",
                    "kind": "toggle",
                    "group": {"zh-CN": "快速静音与显存", "en": "Mutes & VRAM"},
                    "label": {"zh-CN": "立即释放显存", "en": "Unload VRAM Now"},
                    "tone": "danger",
                    "value": bool(cfg.get("unload_backends_now", False)),
                },
            ],
        }

    def flush(self) -> FlushResult:
        if self._pipeline is None or self._out_fmt is None or self._stream is None:
            return FlushResult(PortBundle(), drained=True)
        snap = self._build_snapshot()
        block = min(4096, self._out_fmt.sample_rate // 10)
        split_m2 = self._tts_out_fmt is not None
        split_m3 = self._asr_tts_out_fmt is not None
        tail, tts_tail, asr_tail, drained = self._pipeline.flush_tail_split(
            block, snap, split_mode2=split_m2, split_mode3=split_m3
        )
        if tail.shape[0] == 0:
            return FlushResult(PortBundle(), drained=True)
        self._last_out_seq += 1
        pkt = AudioPacket(
            samples=tail,
            format=self._out_fmt,
            media_start=self._last_media_time,
            stream_id=self._stream.stream_id,
            epoch_id=self._stream.epoch_id,
            sequence=self._last_out_seq,
            flags=frozenset({"eos_tail"}),
        )
        out_ports: dict[str, tuple[Any, ...]] = {"audio": (pkt,)}
        if self._tts_out_fmt is not None:
            tts_samples = (
                match_channels(tts_tail, self._tts_out_fmt.channels)
                if self._tts_out_fmt.channels != self._out_fmt.channels
                else tts_tail
            )
            out_ports["tts_audio"] = (
                AudioPacket(
                    samples=tts_samples,
                    format=self._tts_out_fmt,
                    media_start=self._last_media_time,
                    stream_id=self._stream.stream_id,
                    epoch_id=self._stream.epoch_id,
                    sequence=self._last_out_seq,
                    flags=frozenset({"eos_tail"}),
                ),
            )
        if self._asr_tts_out_fmt is not None:
            asr_samples = (
                match_channels(asr_tail, self._asr_tts_out_fmt.channels)
                if self._asr_tts_out_fmt.channels != self._out_fmt.channels
                else asr_tail
            )
            out_ports["asr_tts_audio"] = (
                AudioPacket(
                    samples=asr_samples,
                    format=self._asr_tts_out_fmt,
                    media_start=self._last_media_time,
                    stream_id=self._stream.stream_id,
                    epoch_id=self._stream.epoch_id,
                    sequence=self._last_out_seq,
                    flags=frozenset({"eos_tail"}),
                ),
            )
        self._last_media_time = pkt.media_end
        return FlushResult(PortBundle(out_ports), drained=drained)

    def reset(self, reason: str) -> None:
        self._mode2_cancel_evt.set()
        self._mode3_cancel_evt.set()
        self._drain_queue(self._vc_in_queue)
        self._drain_queue(self._asr_in_queue)
        self._drain_queue(self._mode2_text_queue)
        self._drain_queue(self._mode3_text_queue)
        self._mode2_dedup.reset()
        self._mode3_dedup.reset()
        self._status_outbox.clear()
        if self._pipeline is not None:
            self._pipeline.reset()
        if self._vad is not None:
            self._vad.reset()
        self._mode2_cancel_evt.clear()
        self._mode3_cancel_evt.clear()

    def stop(self) -> None:
        self._stop_workers.set()
        self._mode2_cancel_evt.set()
        self._mode3_cancel_evt.set()
        for w in self._workers:
            if w.is_alive():
                w.join(timeout=2.0)
        self._workers.clear()
        if self._process_mgr is not None:
            self._process_mgr.unload_all(reason="stop")

    def dispose(self) -> None:
        if self._disposed:
            return
        self._disposed = True
        self._cleanup_runtime()
        with _ACTIVE_LOCK:
            _ACTIVE_INSTANCES.discard(self)

    def force_unload_backends(self) -> int:
        """Called by the unload_backends action to immediately release VRAM."""
        self._mode2_cancel_evt.set()
        self._mode3_cancel_evt.set()
        if self._process_mgr is not None:
            return self._process_mgr.unload_all(reason="manual")
        return 0

    def console_state(self) -> dict[str, Any]:
        """Sanitized live state snapshot for the local loopback console (never exposes secrets)."""
        cfg = dict(self._settings)
        safe_settings = {k: cfg[k] for k in CONSOLE_HOT_FIELDS if k in cfg}
        safe_settings["connection_mode"] = str(cfg.get("connection_mode", "auto"))
        return {
            "ok": True,
            "console_url": self._console.url if self._console else "",
            "settings": safe_settings,
            "monitor": self.report_monitor(),
            "profiles": self._profiles.inspect_profiles(language=self._lang()),
        }

    def apply_console_update(self, change: dict[str, Any]) -> dict[str, Any]:
        filtered = {k: v for k, v in change.items() if k in CONSOLE_HOT_FIELDS}
        if filtered:
            self.update_parameters(filtered)
        return self.console_state()

    def enqueue_manual_tts(self, text: str) -> bool:
        cleaned = str(text or "").strip()
        if not cleaned or bool(self._settings.get("mute_mode2", False)):
            return False
        self._mode2_cancel_evt.clear()
        self._enqueue_text(self._mode2_text_queue, cleaned, self._lang())
        if self._process_mgr is not None:
            self._process_mgr.request_service("tts")
        return True

    def reload_profiles_now(self) -> dict[str, Any]:
        ok, err = self._profiles.load_from_settings(self._settings)
        if ok:
            self._push_status("status_profiles_reloaded", count=len(self._profiles.profiles))
        elif err:
            self._last_error_code = "profiles_load_failed"
        return self.console_state()

    def console_unload_now(self) -> dict[str, Any]:
        self.force_unload_backends()
        return self.console_state()

    def _cleanup_runtime(self) -> None:
        self._stop_workers.set()
        self._mode2_cancel_evt.set()
        self._mode3_cancel_evt.set()
        for w in self._workers:
            if w.is_alive():
                w.join(timeout=2.0)
        self._workers.clear()
        if self._console is not None:
            self._console.stop()
            self._console = None
        if self._process_mgr is not None:
            self._process_mgr.shutdown()
            self._process_mgr = None

    @staticmethod
    def _drain_queue(q: queue.Queue[Any]) -> None:
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

    # ------------------------------------------------------------------
    # Background worker loops (NEVER run on process() / device callback)
    # ------------------------------------------------------------------

    def _maybe_warmup_tts(self) -> None:
        pm = self._process_mgr
        if pm is None or self._stop_workers.is_set():
            return
        adapter = self._tts_adapters.get("gpt_sovits")
        if not isinstance(adapter, GPTSoVITSTTSAdapter):
            return
        if not pm.is_ready("tts"):
            adapter.reset_weight_cache()
            self._tts_warmup_failed_key = None
            return
        cfg = self._settings
        if bool(cfg.get("unload_backends_now", False)):
            return
        if self._mode2_synthesizing or self._mode3_synthesizing:
            return
        prof = self._target_tts_warmup_profile()
        if prof is None or not prof.tts.enabled or prof.tts.engine != "gpt_sovits":
            return
        key = adapter.profile_warmup_key(prof)
        if key is None or adapter.is_warmed_for(prof) or self._tts_warmup_failed_key == key:
            return
        self._tts_warming = True
        self._sync_power_policy()
        try:
            timeout_s = max(float(cfg.get("backend_startup_timeout_s", 120.0)), 90.0)
            adapter.warmup(prof, cancel_event=self._stop_workers, timeout_s=timeout_s)
            self._tts_warmup_failed_key = None
        except Exception:
            self._tts_warmup_failed_key = key
        finally:
            self._tts_warming = False
            self._sync_power_policy()

    def _control_worker_loop(self) -> None:
        while not self._stop_workers.is_set():
            woke_reload = self._reload_profiles_evt.wait(timeout=0.3)
            if woke_reload:
                self._reload_profiles_evt.clear()
                ok, err = self._profiles.load_from_settings(self._settings)
                if ok:
                    self._tts_warmup_failed_key = None
                    self._push_status("status_profiles_reloaded", count=len(self._profiles.profiles))
                elif err:
                    self._last_error_code = "profiles_load_failed"
            if self._tts_warmup_evt.is_set():
                self._tts_warmup_evt.clear()
            self._maybe_warmup_tts()

    def _vc_worker_loop(self) -> None:
        in_sr = self._in_fmt.sample_rate if self._in_fmt else 48000
        accum: list[np.ndarray] = []
        accum_frames = 0

        while not self._stop_workers.is_set():
            try:
                chunk = self._vc_in_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            cfg = self._settings
            if cfg.get("main_mode") != "vc" or cfg.get("mute_mode1") or self._vc_adapter is None:
                accum.clear()
                accum_frames = 0
                continue

            block_ms = max(60, int(cfg.get("applio_block_ms", 200)))
            target_frames = max(1, int(round(in_sr * block_ms / 1000.0)))
            mono = match_channels(chunk, 1)[:, 0]
            accum.append(mono)
            accum_frames += mono.shape[0]
            if accum_frames < target_frames:
                continue

            block = np.concatenate(accum)
            accum.clear()
            accum_frames = 0

            # Ensure backend is ready (non-blocking check; supervisor starts it)
            if self._process_mgr is not None and not self._process_mgr.is_ready("vc"):
                self._process_mgr.request_service("vc")
                continue

            prof = self._profiles.resolve_vc_profile(str(cfg.get("mode1_voice", "")))
            external_vc = bool(self._process_mgr and self._process_mgr.is_external_attached("vc"))
            if prof is None and not external_vc:
                continue

            try:
                out_pcm, out_sr, latency_ms = self._vc_adapter.convert_chunk(
                    block,
                    in_sr,
                    prof,
                    pitch_offset=int(cfg.get("mode1_pitch_override", 0)),
                    timeout_s=float(cfg.get("request_timeout_s", 60.0)),
                )
                self._vc_latency_ms = latency_ms
                self._last_error_code = None
                if self._pipeline is not None and not self._settings.get("mute_mode1", False):
                    self._pipeline.push_vc_audio(out_pcm, out_sr)
            except AdapterError as exc:
                self._last_error_code = exc.code
            except Exception:
                self._last_error_code = "vc_inference_failed"

    def _tts_worker_loop(self, track: str) -> None:
        is_mode2 = track == "mode2"
        in_queue = self._mode2_text_queue if is_mode2 else self._mode3_text_queue
        cancel_evt = self._mode2_cancel_evt if is_mode2 else self._mode3_cancel_evt

        while not self._stop_workers.is_set():
            try:
                text, _lang, enqueued_at = in_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            cfg = self._settings
            if is_mode2 and cfg.get("mute_mode2", False):
                continue
            if (not is_mode2) and (cfg.get("mute_mode3", False) or cfg.get("main_mode") != "asr_tts"):
                continue

            # Drop stale backlog utterances so cold-start delays never trigger a burst of old speech.
            max_age_s = 25.0 if is_mode2 else 8.0
            age_s = time.monotonic() - enqueued_at
            if age_s > max_age_s or (not in_queue.empty() and age_s > (10.0 if is_mode2 else 3.0)):
                continue

            if is_mode2:
                self._mode2_synthesizing = True
            else:
                self._mode3_synthesizing = True
            self._sync_power_policy()

            try:
                if is_mode2:
                    prof = self._profiles.resolve_tts_profile(str(cfg.get("mode2_voice", "")))
                else:
                    prof = self._profiles.resolve_tts_profile(
                        str(cfg.get("mode3_voice", "")),
                        fallback_id=str(cfg.get("mode2_voice", "")),
                    )
                engine = prof.tts.engine if (prof and prof.tts.enabled) else str(cfg.get("tts_engine", "gpt_sovits"))
                if engine == "disabled":
                    continue
                adapter = self._get_tts_adapter_for(engine)
                if adapter is None:
                    continue

                # Wait for managed TTS backend if waking up in game_saver mode
                if self._process_mgr is not None and engine in ("gpt_sovits", "fish_speech"):
                    self._process_mgr.request_service("tts")
                    wait_deadline = time.monotonic() + float(cfg.get("backend_startup_timeout_s", 120.0))
                    while (
                        not self._stop_workers.is_set()
                        and not cancel_evt.is_set()
                        and not self._process_mgr.is_ready("tts")
                        and self._process_mgr.state_of("tts") != BackendState.FAILED
                        and time.monotonic() < wait_deadline
                    ):
                        if adapter.health_check(timeout_s=0.5):
                            break
                        time.sleep(0.25)

                if cancel_evt.is_set() or self._stop_workers.is_set():
                    continue

                # Re-check staleness after waiting for backend startup/warmup.
                post_wait_age = time.monotonic() - enqueued_at
                if post_wait_age > max_age_s or (not in_queue.empty() and post_wait_age > 3.0):
                    continue

                preview = text.strip()[:40]
                self._push_status(
                    "status_tts_speaking",
                    track=t("track_mode2" if is_mode2 else "track_mode3", self._lang()),
                    preview=preview,
                )

                t0 = time.perf_counter()
                first_chunk = True
                timeout_s = float(cfg.get("request_timeout_s", 60.0))
                for pcm, sr in adapter.synthesize_stream(
                    text,
                    prof,
                    cancel_event=cancel_evt,
                    timeout_s=timeout_s,
                ):
                    if cancel_evt.is_set() or self._stop_workers.is_set():
                        break
                    if first_chunk:
                        self._tts_first_chunk_ms = (time.perf_counter() - t0) * 1000.0
                        first_chunk = False
                    if self._pipeline is not None:
                        if is_mode2:
                            self._pipeline.push_mode2_audio(pcm, sr)
                        else:
                            self._pipeline.push_mode3_audio(pcm, sr)
                self._last_error_code = None
            except AdapterError as exc:
                self._last_error_code = exc.code
            except Exception:
                self._last_error_code = "tts_synthesis_failed"
            finally:
                if is_mode2:
                    self._mode2_synthesizing = False
                else:
                    self._mode3_synthesizing = False
                self._sync_power_policy()

    def _asr_worker_loop(self) -> None:
        in_sr = self._in_fmt.sample_rate if self._in_fmt else 48000
        while not self._stop_workers.is_set():
            try:
                chunk = self._asr_in_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            cfg = self._settings
            if (
                cfg.get("main_mode") != "asr_tts"
                or cfg.get("mute_mode3", False)
                or cfg.get("asr_source", "port_only") not in ("builtin_http", "hybrid")
                or self._vad is None
                or self._asr_adapter is None
            ):
                continue

            utterance = self._vad.feed(chunk)
            if utterance is None or utterance.size == 0:
                continue

            try:
                recognized = self._asr_adapter.transcribe(
                    utterance,
                    in_sr,
                    language=str(cfg.get("asr_http_language", "")),
                    timeout_s=float(cfg.get("request_timeout_s", 20.0)),
                )
                if recognized and not self._settings.get("mute_mode3", False):
                    self._push_status("status_asr_recognized", preview=recognized[:40])
                    self._enqueue_text(
                        self._mode3_text_queue,
                        recognized,
                        str(cfg.get("asr_http_language", "") or "auto"),
                    )
                    if self._process_mgr is not None:
                        self._process_mgr.request_service("tts")
            except AdapterError as exc:
                self._last_error_code = exc.code
            except Exception:
                self._last_error_code = "asr_request_failed"


# ----------------------------------------------------------------------
# Control-plane Actions (declared in actions.schema.json)
# ----------------------------------------------------------------------


def _load_default_settings() -> dict[str, Any]:
    try:
        schema = json.loads(Path(__file__).with_name("settings.schema.json").read_text("utf-8"))
        return {
            key: prop["default"]
            for key, prop in schema.get("properties", {}).items()
            if "default" in prop
        }
    except Exception:
        return {}


def _resolve_action_settings(context: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Merge schema defaults -> latest saved ObliviousMic preset -> active runtime -> explicit args."""
    merged = _load_default_settings()

    # 1. Read latest saved preset under <data_root>/modules/<module_id>/presets/*.json
    workdir = getattr(context, "workdir", None)
    module_id = getattr(context, "module_id", "io.github.changtianyise12oj.omnivoice")
    if workdir is not None:
        try:
            wd = Path(workdir).resolve()
            for parent in wd.parents:
                presets_dir = parent / "modules" / str(module_id) / "presets"
                if presets_dir.is_dir():
                    candidates = []
                    for p in presets_dir.glob("*.json"):
                        try:
                            rec = json.loads(p.read_text("utf-8"))
                            if isinstance(rec, dict) and isinstance(rec.get("settings"), dict):
                                candidates.append((str(rec.get("updated_at", "")), p.stat().st_mtime, rec))
                        except Exception:
                            continue
                    if candidates:
                        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
                        latest = candidates[0][2]
                        merged.update(latest.get("settings", {}))
                        if isinstance(latest.get("private_settings"), dict):
                            merged.update(latest["private_settings"])
                    break
        except Exception:
            pass

    # 2. Overlay active running instance settings if available
    with _ACTIVE_LOCK:
        active = next(iter(_ACTIVE_INSTANCES), None)
    if active is not None and active._settings:
        merged.update(active._settings)

    # 3. Explicit args win
    if isinstance(args, dict):
        merged.update({k: v for k, v in args.items() if v is not None})
    return merged


def action_open_console(context: Any, args: dict[str, Any]) -> dict[str, Any]:
    cfg = _resolve_action_settings(context, args)
    with _ACTIVE_LOCK:
        active = next(iter(_ACTIVE_INSTANCES), None)
    url = ""
    if active is not None and active._console is not None and active._console.url:
        url = active._console.url
    else:
        port = int(cfg.get("console_port", 9895))
        url = f"http://127.0.0.1:{port}"
    opened = False
    try:
        opened = bool(webbrowser.open(url))
    except Exception:
        opened = False
    running = bool(active is not None and active._console is not None and active._console.url)
    msg = (
        f"已打开实时控制台：{url}"
        if running
        else f"控制台地址：{url}（请先在「处理图」应用包含全能声境的流程图，再刷新该页面）"
    )
    return {
        "ok": True,
        "running": running,
        "opened_browser": opened,
        "console_url": url,
        "message": msg,
    }


def action_check_backends(context: Any, args: dict[str, Any]) -> dict[str, Any]:
    cfg = _resolve_action_settings(context, args)
    lang = resolve_language(cfg.get("ui_language", "auto"))
    connection_mode = str(cfg.get("connection_mode", "auto") or "auto")
    allow_local = connection_mode != "external_only"
    checks: dict[str, Any] = {}
    summary_parts: list[str] = []

    def _effective_mode(online: bool, local_ready: bool) -> str:
        if online:
            return "external_connected"
        if allow_local and local_ready:
            return "local_fallback_ready"
        return "offline_unconfigured"

    vc_engine = str(cfg.get("vc_engine", "applio_rvc"))
    if vc_engine == "applio_rvc":
        root = str(cfg.get("applio_root_dir", "")).strip()
        url = _resolve_base_url(cfg.get("applio_base_url", ""), int(cfg.get("applio_port", 9890)))
        py_exe = detect_engine_python(root, str(cfg.get("applio_python_exe", ""))) if root else ""
        adapter = ApplioVCAdapter(url)
        online = adapter.health_check(timeout_s=1.0)
        root_ok = bool(root and Path(root).is_dir())
        py_ok = bool(py_exe and Path(py_exe).is_file())
        eff = _effective_mode(online, root_ok and py_ok and bool(cfg.get("applio_auto_start", True)))
        checks["applio_rvc"] = {
            "effective_mode": eff,
            "service_online": online,
            "base_url": url,
            "root_exists": root_ok,
            "python_detected": py_exe,
            "python_exists": py_ok,
        }
        summary_parts.append(f"RVC={eff}")

    tts_engine = str(cfg.get("tts_engine", "gpt_sovits"))
    if tts_engine == "gpt_sovits":
        root = str(cfg.get("gptsovits_root_dir", "")).strip()
        url = _resolve_base_url(cfg.get("gptsovits_base_url", ""), int(cfg.get("gptsovits_port", 9880)))
        py_exe = detect_engine_python(root, str(cfg.get("gptsovits_python_exe", ""))) if root else ""
        adapter = GPTSoVITSTTSAdapter(url)
        online = adapter.health_check(timeout_s=1.0)
        root_ok = bool(root and Path(root).is_dir())
        api_ok = bool(root and (Path(root) / "api_v2.py").is_file())
        py_ok = bool(py_exe and Path(py_exe).is_file())
        eff = _effective_mode(online, root_ok and api_ok and py_ok and bool(cfg.get("gptsovits_auto_start", True)))
        checks["gpt_sovits"] = {
            "effective_mode": eff,
            "service_online": online,
            "base_url": url,
            "root_exists": root_ok,
            "api_v2_exists": api_ok,
            "python_detected": py_exe,
            "python_exists": py_ok,
        }
        summary_parts.append(f"GPT-SoVITS={eff}")
    elif tts_engine == "fish_speech":
        root = str(cfg.get("fish_root_dir", "")).strip()
        url = _resolve_base_url(cfg.get("fish_base_url", ""), int(cfg.get("fish_port", 8080)))
        py_exe = detect_engine_python(root, str(cfg.get("fish_python_exe", ""))) if root else ""
        adapter = FishSpeechTTSAdapter(url, api_key=str(cfg.get("fish_api_key", "")))
        online = adapter.health_check(timeout_s=1.0)
        root_ok = bool(root and Path(root).is_dir())
        api_ok = bool(root and (Path(root) / "tools" / "api_server.py").is_file())
        py_ok = bool(py_exe and Path(py_exe).is_file())
        eff = _effective_mode(online, root_ok and api_ok and py_ok and bool(cfg.get("fish_auto_start", True)))
        checks["fish_speech"] = {
            "effective_mode": eff,
            "service_online": online,
            "base_url": url,
            "root_exists": root_ok,
            "api_server_exists": api_ok,
            "python_detected": py_exe,
            "python_exists": py_ok,
        }
        summary_parts.append(f"FishSpeech={eff}")
    elif tts_engine == "http_custom":
        url = str(cfg.get("custom_tts_url", "")).strip()
        adapter = CustomHTTPTTSAdapter(
            url,
            method=str(cfg.get("custom_tts_method", "POST")),
            headers_json=str(cfg.get("custom_tts_headers_json", "{}")),
            body_template=str(cfg.get("custom_tts_body_template", "")),
        )
        online = adapter.health_check(timeout_s=1.0) if url else False
        eff = "external_connected" if online else "offline_unconfigured"
        checks["http_custom"] = {
            "effective_mode": eff,
            "base_url": url,
            "service_online": online,
        }
        summary_parts.append(f"CustomHTTP={eff}")

    # Unified profiles inspection in the same one-click action
    store = ProfileStore()
    prof_ok, prof_err = store.load_from_settings(cfg)
    profiles_list = store.inspect_profiles(language=lang) if prof_ok else []
    profiles_info = {
        "configured": bool(str(cfg.get("profiles_path", "")).strip()),
        "loaded": prof_ok,
        "count": len(profiles_list),
        "profiles_path": str(store.source_path or ""),
        "error": prof_err or "",
        "profiles": profiles_list,
    }
    summary_parts.append(f"profiles={len(profiles_list)}")

    base_msg = t("action_check_ok", lang)
    return {
        "ok": True,
        "connection_mode": connection_mode,
        "message": f"{base_msg} ({connection_mode}: " + ", ".join(summary_parts) + ")",
        "checks": checks,
        "profiles": profiles_info,
    }


def action_scan_profiles(context: Any, args: dict[str, Any]) -> dict[str, Any]:
    cfg = _resolve_action_settings(context, args)
    lang = resolve_language(cfg.get("ui_language", "auto"))
    store = ProfileStore()
    ok, err = store.load_from_settings(cfg)
    if not ok:
        return {
            "ok": False,
            "message": t("action_scan_missing", lang, path=str(store.source_path or "")),
            "error": err,
            "profiles": [],
        }
    details = store.inspect_profiles(language=lang)
    return {
        "ok": True,
        "message": t("action_scan_ok", lang, count=len(details)),
        "profiles_path": str(store.source_path or ""),
        "profiles": details,
    }


def action_test_tts(context: Any, args: dict[str, Any]) -> dict[str, Any]:
    cfg = _resolve_action_settings(context, args)
    lang = resolve_language(cfg.get("ui_language", "auto"))
    store = ProfileStore()
    store.load_from_settings(cfg)
    requested_voice = str(args.get("voice_id", "") or cfg.get("mode2_voice", "")).strip()
    prof = store.resolve_tts_profile(requested_voice)

    engine = str(prof.tts.engine if (prof and prof.tts.enabled) else cfg.get("tts_engine", "gpt_sovits"))
    if engine == "gpt_sovits":
        url = str(args.get("base_url") or _resolve_base_url(cfg.get("gptsovits_base_url", ""), int(cfg.get("gptsovits_port", 9880))))
        adapter: TTSAdapter = GPTSoVITSTTSAdapter(url, streaming_mode=0)
    elif engine == "fish_speech":
        url = str(args.get("base_url") or _resolve_base_url(cfg.get("fish_base_url", ""), int(cfg.get("fish_port", 8080))))
        adapter = FishSpeechTTSAdapter(url, api_key=str(cfg.get("fish_api_key", "")), streaming=False)
    else:
        url = str(args.get("base_url") or cfg.get("custom_tts_url", ""))
        adapter = CustomHTTPTTSAdapter(
            url,
            method=str(cfg.get("custom_tts_method", "POST")),
            headers_json=str(cfg.get("custom_tts_headers_json", "{}")),
            body_template=str(cfg.get("custom_tts_body_template", "")),
        )

    sample_text = str(args.get("text", "你好，这是全能声境语音测试。")).strip()
    t0 = time.perf_counter()
    total_frames = 0
    sr_out = 0
    try:
        for pcm, sr in adapter.synthesize_stream(
            sample_text, prof, timeout_s=float(cfg.get("request_timeout_s", 60.0))
        ):
            total_frames += pcm.shape[0]
            sr_out = sr
        elapsed_ms = int((time.perf_counter() - t0) * 1000.0)
        duration_ms = int((total_frames / float(sr_out)) * 1000.0) if sr_out > 0 else 0
        return {
            "ok": total_frames > 0,
            "message": t(
                "action_tts_ok",
                lang,
                duration_ms=duration_ms,
                sr=sr_out,
                elapsed_ms=elapsed_ms,
            ),
            "frames": total_frames,
            "sample_rate": sr_out,
            "duration_ms": duration_ms,
            "elapsed_ms": elapsed_ms,
        }
    except Exception as exc:
        return {
            "ok": False,
            "message": t("action_tts_failed", lang, reason=str(exc)),
            "error": str(exc),
        }


def action_unload_backends(context: Any, args: dict[str, Any]) -> dict[str, Any]:
    cfg = _resolve_action_settings(context, args)
    lang = resolve_language(cfg.get("ui_language", "auto"))
    with _ACTIVE_LOCK:
        instances = list(_ACTIVE_INSTANCES)
    if not instances:
        return {
            "ok": True,
            "unloaded_instances": 0,
            "message": t("action_unload_none", lang),
        }
    total_services = 0
    for inst in instances:
        total_services += inst.force_unload_backends()
    return {
        "ok": True,
        "unloaded_instances": len(instances),
        "stopped_services": total_services,
        "message": t("action_unload_ok", lang, count=len(instances)),
    }
