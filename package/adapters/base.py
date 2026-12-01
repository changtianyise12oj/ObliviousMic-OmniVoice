"""Abstract engine adapter interfaces and streaming WAV/PCM codecs."""

from __future__ import annotations

import io
import struct
import threading
import wave
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any

import numpy as np

from ..profiles import VoiceProfile

try:
    import soundfile as sf  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    sf = None


class AdapterError(RuntimeError):
    """Error raised by an engine adapter with a stable public error code."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        super().__init__(detail or code)


def encode_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode float32 mono/stereo PCM into 16-bit PCM WAV bytes."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        channels = arr.shape[1]
    else:
        channels = 1
        arr = arr[:, np.newaxis]
    clipped = np.clip(arr, -1.0, 1.0)
    int16 = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(int16.tobytes())
    return buf.getvalue()


def decode_wav_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """Decode complete WAV/FLAC/OGG audio bytes into contiguous float32 [frames, channels]."""
    if not data:
        return np.zeros((0, 1), dtype=np.float32), 16000
    if sf is not None:
        try:
            audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
            return np.ascontiguousarray(audio, dtype=np.float32), int(sr)
        except Exception:
            pass
    with wave.open(io.BytesIO(data), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    pcm = _pcm_bytes_to_float32(raw, sampwidth, channels, audio_format=1)
    return pcm, int(sr)


def _pcm_bytes_to_float32(
    raw: bytes, sample_width: int, channels: int, audio_format: int = 1
) -> np.ndarray:
    if not raw:
        return np.zeros((0, channels), dtype=np.float32)
    if audio_format == 3 and sample_width == 4:
        arr = np.frombuffer(raw, dtype="<f4").copy()
    elif sample_width == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sample_width == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise AdapterError("audio_decode_failed", f"unsupported sample width: {sample_width}")
    usable = (arr.size // channels) * channels
    if usable == 0:
        return np.zeros((0, channels), dtype=np.float32)
    return np.ascontiguousarray(arr[:usable].reshape(-1, channels), dtype=np.float32)


class StreamingWavDecoder:
    """Incremental WAV stream parser yielding float32 PCM chunks with minimal latency."""

    def __init__(self, default_sample_rate: int = 32000) -> None:
        self._buf = bytearray()
        self._header_parsed = False
        self.sample_rate = default_sample_rate
        self.channels = 1
        self.sample_width = 2
        self.audio_format = 1

    def feed(self, chunk: bytes) -> tuple[np.ndarray, int] | None:
        if not chunk:
            return None
        self._buf.extend(chunk)
        if not self._header_parsed:
            if len(self._buf) < 12:
                return None
            if bytes(self._buf[:4]) != b"RIFF" or bytes(self._buf[8:12]) != b"WAVE":
                # Not a RIFF WAV stream; treat as raw int16 mono PCM fallback
                self._header_parsed = True
            else:
                if not self._try_parse_riff_header():
                    return None
        frame_bytes = self.sample_width * self.channels
        available = (len(self._buf) // frame_bytes) * frame_bytes
        if available <= 0:
            return None
        raw = bytes(self._buf[:available])
        del self._buf[:available]
        pcm = _pcm_bytes_to_float32(raw, self.sample_width, self.channels, self.audio_format)
        if pcm.shape[0] == 0:
            return None
        return pcm, self.sample_rate

    def _try_parse_riff_header(self) -> bool:
        pos = 12
        total = len(self._buf)
        found_fmt = False
        while pos + 8 <= total:
            chunk_id = bytes(self._buf[pos : pos + 4])
            chunk_size = struct.unpack_from("<I", self._buf, pos + 4)[0]
            pos += 8
            if chunk_id == b"fmt ":
                if pos + chunk_size > total:
                    return False
                if chunk_size >= 16:
                    fmt, ch, sr, _, _, bits = struct.unpack_from("<HHIIHH", self._buf, pos)
                    self.audio_format = int(fmt)
                    self.channels = max(1, int(ch))
                    self.sample_rate = max(8000, int(sr))
                    self.sample_width = max(1, int(bits) // 8)
                    found_fmt = True
                pos += chunk_size + (chunk_size % 2)
            elif chunk_id == b"data":
                del self._buf[:pos]
                self._header_parsed = True
                return True
            else:
                if pos + chunk_size > total:
                    return False
                pos += chunk_size + (chunk_size % 2)
        return False if not found_fmt or pos + 8 > total else False


class TTSAdapter(ABC):
    """Base interface for TTS backends."""

    @abstractmethod
    def health_check(self, timeout_s: float = 1.5) -> bool:
        ...

    @abstractmethod
    def synthesize_stream(
        self,
        text: str,
        profile: VoiceProfile | None,
        *,
        cancel_event: threading.Event | None = None,
        timeout_s: float = 20.0,
    ) -> Iterator[tuple[np.ndarray, int]]:
        ...

    def shutdown_remote(self) -> None:
        return None


class VCAdapter(ABC):
    """Base interface for realtime voice conversion backends."""

    @abstractmethod
    def health_check(self, timeout_s: float = 1.0) -> bool:
        ...

    @abstractmethod
    def ensure_model(self, profile: VoiceProfile, *, timeout_s: float = 60.0) -> bool:
        ...

    @abstractmethod
    def convert_chunk(
        self,
        pcm_f32: np.ndarray,
        sample_rate: int,
        profile: VoiceProfile | None,
        *,
        pitch_offset: int = 0,
        timeout_s: float = 5.0,
    ) -> tuple[np.ndarray, int, float]:
        ...

    def unload_model(self) -> None:
        return None

    def shutdown_remote(self) -> None:
        return None


class ASRAdapter(ABC):
    """Base interface for speech-to-text backends."""

    @abstractmethod
    def health_check(self, timeout_s: float = 1.5) -> bool:
        ...

    @abstractmethod
    def transcribe(
        self,
        pcm_f32: np.ndarray,
        sample_rate: int,
        *,
        language: str = "",
        timeout_s: float = 20.0,
    ) -> str:
        ...
