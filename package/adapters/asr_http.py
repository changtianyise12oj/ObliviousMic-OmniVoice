"""Mode 3 optional on-demand energy VAD segmenter and OpenAI-compatible HTTP ASR adapter."""

from __future__ import annotations

import http.client
import json
import uuid
from collections import deque
from urllib.parse import urlparse

import numpy as np

from ..audio_pipeline import match_channels, resample_audio, rms_dbfs
from .base import ASRAdapter, AdapterError, encode_wav_bytes


class EnergyVADSegmenter:
    """Lightweight, zero-dependency energy VAD for Mode 3 on-demand speech segmentation."""

    def __init__(
        self,
        sample_rate: int,
        *,
        threshold_db: float = -38.0,
        silence_ms: int = 700,
        min_speech_ms: int = 350,
        max_segment_ms: int = 12000,
        pre_roll_ms: int = 150,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.threshold_db = float(threshold_db)
        self.silence_ms = int(silence_ms)
        self.min_speech_ms = int(min_speech_ms)
        self.max_segment_ms = int(max_segment_ms)
        self.pre_roll_frames = max(1, int(self.sample_rate * pre_roll_ms / 1000))

        self._pre_roll: deque[np.ndarray] = deque()
        self._pre_roll_len = 0
        self._speech_chunks: list[np.ndarray] = []
        self._speech_frames = 0
        self._silence_frames = 0
        self._in_speech = False

    def update_config(
        self,
        *,
        threshold_db: float,
        silence_ms: int,
        min_speech_ms: int,
        max_segment_ms: int,
    ) -> None:
        self.threshold_db = float(threshold_db)
        self.silence_ms = int(silence_ms)
        self.min_speech_ms = int(min_speech_ms)
        self.max_segment_ms = int(max_segment_ms)

    def reset(self) -> None:
        self._pre_roll.clear()
        self._pre_roll_len = 0
        self._speech_chunks.clear()
        self._speech_frames = 0
        self._silence_frames = 0
        self._in_speech = False

    def feed(self, samples: np.ndarray) -> np.ndarray | None:
        """Feed mono/multi-channel PCM; returns a complete mono utterance array when segmented."""
        mono = match_channels(samples, 1)[:, 0]
        n = mono.shape[0]
        if n == 0:
            return None
        level = rms_dbfs(mono)
        is_voice = level >= self.threshold_db

        silence_limit = int(self.sample_rate * self.silence_ms / 1000)
        min_speech = int(self.sample_rate * self.min_speech_ms / 1000)
        max_segment = int(self.sample_rate * self.max_segment_ms / 1000)

        if not self._in_speech:
            if is_voice:
                self._in_speech = True
                self._speech_chunks = list(self._pre_roll) + [mono.copy()]
                self._speech_frames = self._pre_roll_len + n
                self._silence_frames = 0
                self._pre_roll.clear()
                self._pre_roll_len = 0
            else:
                self._pre_roll.append(mono.copy())
                self._pre_roll_len += n
                while self._pre_roll_len > self.pre_roll_frames and len(self._pre_roll) > 1:
                    removed = self._pre_roll.popleft()
                    self._pre_roll_len -= removed.shape[0]
            return None

        self._speech_chunks.append(mono.copy())
        self._speech_frames += n
        if is_voice:
            self._silence_frames = 0
        else:
            self._silence_frames += n

        if self._silence_frames >= silence_limit or self._speech_frames >= max_segment:
            utterance = np.concatenate(self._speech_chunks) if self._speech_chunks else np.zeros(0, dtype=np.float32)
            active_frames = self._speech_frames - self._silence_frames
            self.reset()
            if active_frames >= min_speech and utterance.size > 0:
                return np.ascontiguousarray(utterance, dtype=np.float32)
        return None


class OpenAICompatibleASRAdapter(ASRAdapter):
    """Multipart/form-data client compatible with OpenAI /v1/audio/transcriptions endpoints."""

    def __init__(self, url: str, *, api_key: str = "", model: str = "whisper-1") -> None:
        self.url = url.strip()
        self.api_key = api_key.strip()
        self.model = model.strip() or "whisper-1"

    def health_check(self, timeout_s: float = 1.5) -> bool:
        if not self.url:
            return False
        parsed = urlparse(self.url)
        if not parsed.hostname:
            return False
        conn = None
        try:
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            if parsed.scheme == "https":
                conn = http.client.HTTPSConnection(parsed.hostname, port, timeout=timeout_s)
            else:
                conn = http.client.HTTPConnection(parsed.hostname, port, timeout=timeout_s)
            conn.request("GET", "/")
            resp = conn.getresponse()
            resp.read()
            return resp.status < 500
        except Exception:
            return False
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def transcribe(
        self,
        pcm_f32: np.ndarray,
        sample_rate: int,
        *,
        language: str = "",
        timeout_s: float = 20.0,
    ) -> str:
        if not self.url:
            raise AdapterError("asr_url_missing", "External ASR URL is empty")
        mono_16k = resample_audio(match_channels(pcm_f32, 1)[:, 0], sample_rate, 16000)
        wav_bytes = encode_wav_bytes(mono_16k, 16000)

        boundary = f"----OmniVoiceBoundary{uuid.uuid4().hex}"
        parts: list[bytes] = []

        def add_field(name: str, value: str) -> None:
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n".encode("utf-8")
            )

        add_field("model", self.model)
        if language and language != "auto":
            add_field("language", language)
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="speech.wav"\r\n'
            f"Content-Type: audio/wav\r\n\r\n".encode("utf-8")
            + wav_bytes
            + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(parts)

        parsed = urlparse(self.url)
        if not parsed.hostname:
            raise AdapterError("asr_invalid_url", f"Invalid ASR URL: {self.url}")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        path = parsed.path or "/v1/audio/transcriptions"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        headers = {
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(body)),
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        if parsed.scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(parsed.hostname, port, timeout=timeout_s)
        else:
            conn = http.client.HTTPConnection(parsed.hostname, port, timeout=timeout_s)
        try:
            conn.request("POST", path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                raise AdapterError("asr_http_error", f"HTTP {resp.status}: {raw[:300]!r}")
            decoded = json.loads(raw.decode("utf-8"))
            if isinstance(decoded, dict):
                return str(decoded.get("text", "")).strip()
            return ""
        except AdapterError:
            raise
        except Exception as exc:
            raise AdapterError("asr_request_failed", str(exc)) from exc
        finally:
            conn.close()
