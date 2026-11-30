"""Fish Speech api_server (/v1/tts) zero-shot TTS adapter."""

from __future__ import annotations

import base64
import http.client
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

from ..profiles import VoiceProfile
from .base import AdapterError, StreamingWavDecoder, TTSAdapter, decode_wav_bytes


class FishSpeechTTSAdapter(TTSAdapter):
    def __init__(self, base_url: str, *, api_key: str = "", streaming: bool = True) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.streaming = bool(streaming)
        self._ref_cache: dict[str, str] = {}
        self._lock = threading.Lock()

    def _open_conn(self, timeout_s: float) -> tuple[http.client.HTTPConnection, str]:
        parsed = urlparse(self.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        prefix = parsed.path.rstrip("/")
        if parsed.scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(host, port, timeout=timeout_s)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
        return conn, prefix

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json; charset=utf-8"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def health_check(self, timeout_s: float = 1.5) -> bool:
        conn = None
        try:
            conn, prefix = self._open_conn(timeout_s)
            conn.request("GET", f"{prefix}/v1/health", headers=self._headers())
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

    def _load_ref_b64(self, audio_path: str) -> str:
        with self._lock:
            cached = self._ref_cache.get(audio_path)
            if cached is not None:
                return cached
        p = Path(audio_path)
        if not p.is_file():
            raise AdapterError("fish_ref_audio_missing", f"Reference audio not found: {audio_path}")
        encoded = base64.b64encode(p.read_bytes()).decode("ascii")
        with self._lock:
            if len(self._ref_cache) > 32:
                self._ref_cache.clear()
            self._ref_cache[audio_path] = encoded
        return encoded

    def synthesize_stream(
        self,
        text: str,
        profile: VoiceProfile | None,
        *,
        cancel_event: threading.Event | None = None,
        timeout_s: float = 20.0,
    ) -> Iterator[tuple[np.ndarray, int]]:
        if not text or not text.strip():
            return
        references: list[dict[str, Any]] = []
        reference_id: str | None = None
        top_p = 0.7
        temperature = 0.7
        if profile is not None and profile.tts.enabled:
            if profile.tts.reference_id:
                reference_id = profile.tts.reference_id
            elif profile.tts.ref_audio:
                references.append(
                    {
                        "audio": self._load_ref_b64(profile.tts.ref_audio),
                        "text": profile.tts.ref_text or "",
                    }
                )
            top_p = min(max(float(profile.tts.top_p), 0.1), 1.0)
            temperature = min(max(float(profile.tts.temperature), 0.1), 1.0)

        payload: dict[str, Any] = {
            "text": text.strip(),
            "format": "wav",
            "streaming": self.streaming,
            "normalize": True,
            "top_p": top_p,
            "temperature": temperature,
            "references": references,
        }
        if reference_id:
            payload["reference_id"] = reference_id

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn, prefix = self._open_conn(timeout_s)
        try:
            conn.request("POST", f"{prefix}/v1/tts", body=body_bytes, headers=self._headers())
            resp = conn.getresponse()
            if resp.status != 200:
                err_body = resp.read()
                raise AdapterError("fish_tts_error", f"HTTP {resp.status}: {err_body[:300]!r}")

            if self.streaming:
                decoder = StreamingWavDecoder(default_sample_rate=44100)
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    chunk = resp.read(4096)
                    if not chunk:
                        break
                    decoded = decoder.feed(chunk)
                    if decoded is not None:
                        yield decoded
            else:
                raw = resp.read()
                if cancel_event is not None and cancel_event.is_set():
                    return
                pcm, sr = decode_wav_bytes(raw)
                if pcm.shape[0] > 0:
                    yield pcm, sr
        except AdapterError:
            raise
        except Exception as exc:
            raise AdapterError("fish_request_failed", str(exc)) from exc
        finally:
            try:
                conn.close()
            except Exception:
                pass
