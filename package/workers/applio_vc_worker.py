"""Standalone local streaming RVC HTTP worker launched inside Applio's Python/CUDA runtime.

Endpoints:
  GET  /health      -> {"status": "ok", "model_loaded": bool, "model_path": str, "device": str}
  POST /load_model  -> JSON {model_path, index_path, f0_method, sid, index_rate, block_ms, crossfade_ms, extra_ms}
  POST /convert     -> binary float32 48kHz mono PCM in/out with X-Pitch / X-Index-Rate / X-Protect headers
  POST /unload      -> releases VoiceChanger & empties CUDA cache
  POST /shutdown    -> unloads VRAM and stops HTTP server gracefully
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np


def _prepare_faiss_path(index_path: str) -> str:
    """FAISS FileIOReader on Windows cannot open non-ASCII paths; stage into an ASCII temp cache."""
    if not index_path or not os.path.isfile(index_path):
        return ""
    if os.name != "nt":
        return index_path
    try:
        index_path.encode("ascii")
        return index_path
    except UnicodeEncodeError:
        pass
    cache_dir = os.path.join(tempfile.gettempdir(), "omnivoice_faiss_cache")
    os.makedirs(cache_dir, exist_ok=True)
    stat = os.stat(index_path)
    key = hashlib.sha1(f"{os.path.abspath(index_path)}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8")).hexdigest()[:16]
    dst = os.path.join(cache_dir, f"idx_{key}.index")
    if not os.path.isfile(dst):
        shutil.copy2(index_path, dst)
    return dst


class _ApplioEngineHolder:
    def __init__(self, applio_root: str, device: str = "cuda") -> None:
        self.applio_root = os.path.abspath(applio_root)
        self.device = device
        self.lock = threading.RLock()
        self.vc: Any = None
        self.model_path: str = ""
        self.index_path: str = ""
        self.f0_method: str = "rmvpe"
        self.sid: int = 0
        self.block_frame: int = 9600
        self.crossfade_s: float = 0.04
        self.extra_s: float = 0.40
        self.audio_sr: int = 48000

        if self.applio_root and os.path.isdir(self.applio_root):
            os.chdir(self.applio_root)
            if self.applio_root not in sys.path:
                sys.path.insert(0, self.applio_root)

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "status": "ok",
                "model_loaded": self.vc is not None,
                "model_path": self.model_path,
                "index_path": self.index_path,
                "f0_method": self.f0_method,
                "device": self.device,
                "sample_rate": self.audio_sr,
                "block_frame": self.block_frame,
            }

    def load_model(self, cfg: dict[str, Any]) -> dict[str, Any]:
        model_path = str(cfg.get("model_path", "")).strip()
        if not model_path or not os.path.isfile(model_path):
            raise FileNotFoundError(f"RVC model not found: {model_path}")
        index_path = str(cfg.get("index_path", "") or "").strip()
        if index_path and not os.path.isfile(index_path):
            index_path = ""
        safe_index_path = _prepare_faiss_path(index_path) if index_path else ""
        f0_method = str(cfg.get("f0_method", "rmvpe") or "rmvpe").strip()
        sid = int(cfg.get("sid", 0))
        index_rate = float(cfg.get("index_rate", 0.5))
        block_ms = max(60, min(1000, int(cfg.get("block_ms", 200))))
        crossfade_ms = max(10, min(200, int(cfg.get("crossfade_ms", 40))))
        extra_ms = max(100, min(2000, int(cfg.get("extra_ms", 400))))

        target_block = max(1600, int(round(self.audio_sr * block_ms / 1000.0)))
        target_crossfade = crossfade_ms / 1000.0
        target_extra = extra_ms / 1000.0

        with self.lock:
            import torch
            import torchaudio.transforms as tat
            from rvc.realtime.core import AUDIO_SAMPLE_RATE, VoiceChanger

            self.audio_sr = AUDIO_SAMPLE_RATE
            need_full_init = (
                self.vc is None
                or self.block_frame != target_block
                or abs(self.crossfade_s - target_crossfade) > 1e-4
                or abs(self.extra_s - target_extra) > 1e-4
            )
            if need_full_init:
                self._unload_locked()
                self.block_frame = target_block
                self.crossfade_s = target_crossfade
                self.extra_s = target_extra
                self.vc = VoiceChanger(
                    block_frame=self.block_frame,
                    cross_fade_overlap_size=self.crossfade_s,
                    extra_convert_size=self.extra_s,
                    model_path=model_path,
                    index_path=safe_index_path or None,
                    f0_method=f0_method,
                    embedder_model="contentvec",
                    silent_threshold=-90,
                    vad_enabled=False,
                    sid=sid,
                    device=self.device,
                )
                print(f"[OmniVoice Applio Worker] VoiceChanger initialized ({model_path})", flush=True)
                # Use fast FAISS IVF search on CPU for large indexes to prevent GPU VRAM exhaustion
                if safe_index_path and index_rate > 0:
                    try:
                        self.vc.vc_model.pipeline.prepare_index(index_rate)
                        idx_obj = getattr(self.vc.vc_model.pipeline, "index", None)
                        if idx_obj is not None and os.path.getsize(safe_index_path) >= 16 * 1024 * 1024:
                            idx_obj.faiss_cpu = True
                            idx_obj.b_norms = None
                        print("[OmniVoice Applio Worker] FAISS index prepared", flush=True)
                    except Exception as exc:
                        print(f"[OmniVoice Applio Worker] FAISS index warning: {exc}", flush=True)
                # Lightweight single-pass warmup with tiny non-zero signal to prime CUDA JIT kernels once
                try:
                    t_warm = time.perf_counter()
                    rng = np.random.default_rng(0)
                    dummy = (rng.standard_normal(self.block_frame) * 1e-3).astype(np.float32)
                    self.vc.on_request(
                        dummy,
                        f0_up_key=0,
                        index_rate=index_rate,
                        use_phase_vocoder=True,
                    )
                    self.vc.sola_buffer.zero_()
                    self.vc.vc_model.convert_buffer.zero_()
                    self.vc.vc_model.pitch_buffer.zero_()
                    self.vc.vc_model.pitchf_buffer.zero_()
                    print(f"[OmniVoice Applio Worker] Warmup finished in {time.perf_counter() - t_warm:.2f}s", flush=True)
                except Exception as exc:
                    print(f"[OmniVoice Applio Worker] Warmup warning: {exc}", flush=True)
            else:
                # Hot-swap weights / index / f0 without recreating HuBERT
                if self.model_path != model_path:
                    self.vc.vc_model.model_path = model_path
                    self.vc.vc_model.pipeline.vc.load_model(model_path)
                    self.vc.vc_model.pipeline.vc.setup_network()
                    self.vc.vc_model.pipeline.version = self.vc.vc_model.pipeline.vc.version
                    self.vc.vc_model.pipeline.use_f0 = self.vc.vc_model.pipeline.vc.use_f0
                    self.vc.vc_model.pipeline.tgt_sr = self.vc.vc_model.pipeline.vc.tgt_sr
                    self.vc.vc_model.resample_out = tat.Resample(
                        orig_freq=self.vc.vc_model.pipeline.tgt_sr,
                        new_freq=AUDIO_SAMPLE_RATE,
                        dtype=torch.float32,
                    ).to(self.vc.vc_model.device)
                if self.index_path != index_path:
                    from rvc.realtime.utils.torch import IndexWrapper

                    self.vc.vc_model.pipeline._graph_cache = None
                    self.vc.vc_model.pipeline.big_tsr = None
                    self.vc.vc_model.pipeline.index = (
                        IndexWrapper(
                            safe_index_path,
                            device=self.vc.device,
                            dtype=self.vc.vc_model.dtype,
                        )
                        if safe_index_path
                        else None
                    )
                    self.vc.vc_model.index_path = safe_index_path or None
                    if safe_index_path and index_rate > 0:
                        try:
                            self.vc.vc_model.pipeline.prepare_index(index_rate)
                            idx_obj = getattr(self.vc.vc_model.pipeline, "index", None)
                            if idx_obj is not None and os.path.getsize(safe_index_path) >= 16 * 1024 * 1024:
                                idx_obj.faiss_cpu = True
                                idx_obj.b_norms = None
                        except Exception:
                            pass
                if self.f0_method != f0_method:
                    self.vc.vc_model.pipeline.f0_model = self.vc.vc_model.pipeline.setup_f0(f0_method)
                    self.vc.vc_model.pipeline.f0_method = f0_method
                if self.sid != sid:
                    self.vc.vc_model.pipeline.sid = sid
                    self.vc.vc_model.pipeline.torch_sid = torch.tensor(
                        [sid], device=self.vc.vc_model.pipeline.device, dtype=torch.int64
                    )

            self.model_path = model_path
            self.index_path = index_path
            self.f0_method = f0_method
            self.sid = sid
            return self.status()

    def convert(
        self,
        audio_in: np.ndarray,
        *,
        pitch: int = 0,
        index_rate: float = 0.5,
        protect: float = 0.33,
        volume_envelope: float = 1.0,
    ) -> tuple[np.ndarray, float]:
        with self.lock:
            if self.vc is None:
                raise RuntimeError("No RVC model loaded")
            n_in = audio_in.shape[0]
            if n_in == 0:
                return np.zeros(0, dtype=np.float32), 0.0

            t0 = time.perf_counter()
            outputs: list[np.ndarray] = []
            offset = 0
            while offset < n_in:
                chunk = audio_in[offset : offset + self.block_frame]
                orig_len = chunk.shape[0]
                if orig_len < self.block_frame:
                    padded = np.zeros(self.block_frame, dtype=np.float32)
                    padded[:orig_len] = chunk
                    chunk = padded
                result, _, _ = self.vc.on_request(
                    chunk,
                    f0_up_key=pitch,
                    index_rate=index_rate,
                    protect=protect,
                    volume_envelope=volume_envelope,
                    use_phase_vocoder=True,
                )
                outputs.append(np.asarray(result[:orig_len], dtype=np.float32))
                offset += self.block_frame
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            merged = np.concatenate(outputs) if len(outputs) > 1 else outputs[0]
            return np.ascontiguousarray(merged, dtype="<f4"), elapsed_ms

    def _unload_locked(self) -> None:
        if self.vc is not None:
            try:
                del self.vc
            except Exception:
                pass
            self.vc = None
        self.model_path = ""
        self.index_path = ""
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    def unload(self) -> dict[str, Any]:
        with self.lock:
            self._unload_locked()
            return {"status": "unloaded"}


def create_server(host: str, port: int, holder: _ApplioEngineHolder) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep stdout/stderr concise; write only errors if needed
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, holder.status())
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            try:
                if self.path == "/load_model":
                    cfg = json.loads(body.decode("utf-8")) if body else {}
                    res = holder.load_model(cfg)
                    self._send_json(200, res)
                elif self.path == "/convert":
                    if holder.vc is None:
                        self._send_json(409, {"error": "model_not_loaded"})
                        return
                    pcm = np.frombuffer(body, dtype="<f4").copy()
                    pitch = int(self.headers.get("X-Pitch") or "0")
                    index_rate = float(self.headers.get("X-Index-Rate") or "0.5")
                    protect = float(self.headers.get("X-Protect") or "0.33")
                    vol_env = float(self.headers.get("X-Volume-Envelope") or "1.0")
                    out_pcm, elapsed_ms = holder.convert(
                        pcm,
                        pitch=pitch,
                        index_rate=index_rate,
                        protect=protect,
                        volume_envelope=vol_env,
                    )
                    out_bytes = out_pcm.tobytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(out_bytes)))
                    self.send_header("X-Sample-Rate", str(holder.audio_sr))
                    self.send_header("X-Latency-Ms", f"{elapsed_ms:.2f}")
                    self.end_headers()
                    self.wfile.write(out_bytes)
                elif self.path == "/unload":
                    self._send_json(200, holder.unload())
                elif self.path == "/shutdown":
                    holder.unload()
                    self._send_json(200, {"status": "shutting_down"})
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                else:
                    self._send_json(404, {"error": "not_found"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="OmniVoice Applio RVC Realtime Worker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9890)
    parser.add_argument("--applio-root", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    holder = _ApplioEngineHolder(args.applio_root, device=args.device)
    server = create_server(args.host, args.port, holder)
    print(f"[OmniVoice Applio Worker] listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        holder.unload()
        server.server_close()


if __name__ == "__main__":
    main()
