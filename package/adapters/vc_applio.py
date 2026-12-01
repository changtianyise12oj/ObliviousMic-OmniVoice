"""Low-latency HTTP binary client for the managed Applio RVC realtime worker."""

from __future__ import annotations

import http.client
import json
import threading
import time
from typing import Any
from urllib.parse import urlparse

import numpy as np

from ..audio_pipeline import match_channels, resample_audio
from ..profiles import VoiceProfile
from .base import AdapterError, VCAdapter


class ApplioVCAdapter(VCAdapter):
    """Persistent Keep-Alive HTTP client communicating with applio_vc_worker.py."""

    WORKER_SAMPLE_RATE = 48000

    def __init__(
        self,
        base_url: str,
        *,
        block_ms: int = 200,
        crossfade_ms: int = 40,
        extra_ms: int = 400,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.block_ms = int(block_ms)
        self.crossfade_ms = int(crossfade_ms)
        self.extra_ms = int(extra_ms)
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None
        self._loaded_key: tuple[str, str, str, int] | None = None

    def _new_conn(self, timeout_s: float) -> tuple[http.client.HTTPConnection, str]:
        parsed = urlparse(self.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        prefix = parsed.path.rstrip("/")
        if parsed.scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(host, port, timeout=timeout_s)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
        return conn, prefix

    def _close_persistent(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def reset_model_cache(self) -> None:
        with self._lock:
            self._loaded_key = None
            self._close_persistent()

    def health_check(self, timeout_s: float = 1.0) -> bool:
        conn = None
        try:
            conn, prefix = self._new_conn(timeout_s)
            conn.request("GET", f"{prefix}/health")
            resp = conn.getresponse()
            resp.read()
            return resp.status == 200
        except Exception:
            return False
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def ensure_model(self, profile: VoiceProfile, *, timeout_s: float = 120.0) -> bool:
        if not profile.vc.enabled or not profile.vc.model_path:
            raise AdapterError("vc_profile_missing", "VC profile has no model_path")
        key = (
            profile.vc.model_path,
            profile.vc.index_path or "",
            profile.vc.f0_method or "rmvpe",
            int(profile.vc.sid),
        )
        with self._lock:
            if self._loaded_key == key:
                return True
            payload: dict[str, Any] = {
                "model_path": profile.vc.model_path,
                "index_path": profile.vc.index_path or "",
                "f0_method": profile.vc.f0_method or "rmvpe",
                "sid": int(profile.vc.sid),
                "index_rate": float(profile.vc.index_rate),
                "block_ms": self.block_ms,
                "crossfade_ms": self.crossfade_ms,
                "extra_ms": self.extra_ms,
            }
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            conn, prefix = self._new_conn(timeout_s)
            try:
                conn.request(
                    "POST",
                    f"{prefix}/load_model",
                    body=body,
                    headers={"Content-Type": "application/json; charset=utf-8"},
                )
                resp = conn.getresponse()
                resp_body = resp.read()
                if resp.status != 200:
                    raise AdapterError(
                        "applio_load_failed", f"HTTP {resp.status}: {resp_body[:300]!r}"
                    )
                self._loaded_key = key
                return True
            except AdapterError:
                raise
            except Exception as exc:
                raise AdapterError("applio_unreachable", str(exc)) from exc
            finally:
                conn.close()

    def convert_chunk(
        self,
        pcm_f32: np.ndarray,
        sample_rate: int,
        profile: VoiceProfile | None,
        *,
        pitch_offset: int = 0,
        timeout_s: float = 5.0,
    ) -> tuple[np.ndarray, int, float]:
        if profile is not None:
            self.ensure_model(profile, timeout_s=max(timeout_s, 120.0))

        mono = match_channels(pcm_f32, 1)[:, 0]
        if sample_rate != self.WORKER_SAMPLE_RATE:
            mono = resample_audio(mono, sample_rate, self.WORKER_SAMPLE_RATE)
        raw_bytes = np.ascontiguousarray(mono, dtype="<f4").tobytes()

        if profile is not None:
            pitch = int(profile.vc.pitch) + int(pitch_offset)
            index_rate = float(profile.vc.index_rate)
            protect = float(profile.vc.protect)
            volume_env = float(profile.vc.volume_envelope)
        else:
            pitch = int(pitch_offset)
            index_rate = 0.5
            protect = 0.33
            volume_env = 1.0

        headers = {
            "Content-Type": "application/octet-stream",
            "X-Sample-Rate": str(self.WORKER_SAMPLE_RATE),
            "X-Pitch": str(pitch),
            "X-Index-Rate": f"{index_rate:.4f}",
            "X-Protect": f"{protect:.4f}",
            "X-Volume-Envelope": f"{volume_env:.4f}",
            "Connection": "keep-alive",
        }

        t0 = time.perf_counter()
        with self._lock:
            for attempt in range(2):
                try:
                    if self._conn is None:
                        self._conn, self._prefix = self._new_conn(timeout_s)
                    else:
                        self._conn.timeout = timeout_s
                    self._conn.request("POST", f"{self._prefix}/convert", body=raw_bytes, headers=headers)
                    resp = self._conn.getresponse()
                    out_bytes = resp.read()
                    if resp.status != 200:
                        if resp.status == 409:
                            self._loaded_key = None
                        raise AdapterError(
                            "applio_convert_failed", f"HTTP {resp.status}: {out_bytes[:200]!r}"
                        )
                    out_sr = int(resp.getheader("X-Sample-Rate") or self.WORKER_SAMPLE_RATE)
                    latency_hdr = resp.getheader("X-Latency-Ms")
                    elapsed_ms = (
                        float(latency_hdr)
                        if latency_hdr is not None
                        else (time.perf_counter() - t0) * 1000.0
                    )
                    out_pcm = np.frombuffer(out_bytes, dtype="<f4").copy().reshape(-1, 1)
                    return out_pcm, out_sr, elapsed_ms
                except AdapterError:
                    raise
                except Exception as exc:
                    self._close_persistent()
                    if attempt == 1:
                        raise AdapterError("applio_convert_unreachable", str(exc)) from exc
        raise AdapterError("applio_convert_unreachable", "Exhausted retries")

    def unload_model(self) -> None:
        self.reset_model_cache()
        conn = None
        try:
            conn, prefix = self._new_conn(3.0)
            conn.request("POST", f"{prefix}/unload")
            conn.getresponse().read()
        except Exception:
            pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def shutdown_remote(self) -> None:
        self.reset_model_cache()
        conn = None
        try:
            conn, prefix = self._new_conn(2.0)
            conn.request("POST", f"{prefix}/shutdown")
            conn.getresponse().read()
        except Exception:
            pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
