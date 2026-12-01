"""Dual-track lock-light audio pipeline: RingBuffers, resampling, crossfade, ducking, soft limiter."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from threading import Lock
from typing import Any

import numpy as np

try:
    import soxr  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    soxr = None


def db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def match_channels(samples: np.ndarray, target_channels: int) -> np.ndarray:
    """Convert 1D or 2D float32 audio to contiguous [frames, target_channels]."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    elif arr.ndim != 2:
        arr = arr.reshape(-1, 1)
    if arr.shape[0] == 0:
        return np.zeros((0, target_channels), dtype=np.float32)
    src_ch = arr.shape[1]
    if src_ch == target_channels:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if src_ch == 1 and target_channels > 1:
        return np.ascontiguousarray(np.repeat(arr, target_channels, axis=1), dtype=np.float32)
    if target_channels == 1:
        mono = np.mean(arr, axis=1, keepdims=True, dtype=np.float32)
        return np.ascontiguousarray(mono, dtype=np.float32)
    if src_ch > target_channels:
        return np.ascontiguousarray(arr[:, :target_channels], dtype=np.float32)
    pad = np.zeros((arr.shape[0], target_channels - src_ch), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate([arr, pad], axis=1), dtype=np.float32)


def resample_audio(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample float32 [frames, channels] or [frames] audio using soxr (with linear fallback)."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0 or src_sr == dst_sr:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError("sample rates must be positive")
    if soxr is not None:
        resampled = soxr.resample(arr, src_sr, dst_sr, quality="HQ")
        return np.ascontiguousarray(resampled, dtype=np.float32)
    # Fallback linear interpolation when soxr is unavailable
    is_1d = arr.ndim == 1
    work = arr[:, np.newaxis] if is_1d else arr
    n_in = work.shape[0]
    n_out = max(1, int(round(n_in * (dst_sr / src_sr))))
    x_old = np.linspace(0.0, 1.0, num=n_in, endpoint=False, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False, dtype=np.float64)
    out = np.empty((n_out, work.shape[1]), dtype=np.float32)
    for ch in range(work.shape[1]):
        out[:, ch] = np.interp(x_new, x_old, work[:, ch]).astype(np.float32)
    return np.ascontiguousarray(out[:, 0] if is_1d else out, dtype=np.float32)


def soft_limit(samples: np.ndarray, ceiling: float = 0.98) -> np.ndarray:
    """Smooth soft-clipping limiter keeping output strictly inside [-ceiling, +ceiling]."""
    ceil = float(min(max(ceiling, 0.5), 1.0))
    knee = ceil * 0.85
    headroom = max(ceil - knee, 1e-4)
    x = np.asarray(samples, dtype=np.float32)
    mag = np.abs(x)
    over = mag > knee
    if not np.any(over):
        return np.ascontiguousarray(x, dtype=np.float32)
    out = x.copy()
    excess = (mag[over] - knee) / headroom
    compressed = knee + headroom * np.tanh(excess)
    out[over] = np.sign(x[over]) * compressed
    np.clip(out, -ceil, ceil, out=out)
    return np.ascontiguousarray(out, dtype=np.float32)


class AudioRingBuffer:
    """Thread-safe chunked FIFO ring buffer for interleaved float32 [frames, channels] PCM."""

    def __init__(self, channels: int, max_frames: int = 480000) -> None:
        self.channels = channels
        self.max_frames = max(1, int(max_frames))
        self._chunks: deque[np.ndarray] = deque()
        self._offset = 0
        self._total = 0
        self._lock = Lock()

    @property
    def buffered_frames(self) -> int:
        with self._lock:
            return self._total

    def buffered_ms(self, sample_rate: int) -> float:
        if sample_rate <= 0:
            return 0.0
        return (self.buffered_frames / float(sample_rate)) * 1000.0

    def push(self, samples: np.ndarray) -> int:
        """Append frames; drops oldest frames if capacity would be exceeded."""
        chunk = match_channels(samples, self.channels)
        n = chunk.shape[0]
        if n == 0:
            return 0
        with self._lock:
            if n >= self.max_frames:
                self._chunks.clear()
                self._chunks.append(np.ascontiguousarray(chunk[-self.max_frames :], dtype=np.float32))
                self._offset = 0
                self._total = self.max_frames
                return self.max_frames
            self._chunks.append(chunk)
            self._total += n
            overflow = self._total - self.max_frames
            while overflow > 0 and self._chunks:
                head = self._chunks[0]
                avail = head.shape[0] - self._offset
                if avail <= overflow:
                    self._chunks.popleft()
                    self._offset = 0
                    self._total -= avail
                    overflow -= avail
                else:
                    self._offset += overflow
                    self._total -= overflow
                    overflow = 0
            return n

    def pop(self, frames: int) -> tuple[np.ndarray, int]:
        """Pop up to `frames`, zero-padding any shortfall. Returns (array, valid_frames)."""
        out = np.zeros((frames, self.channels), dtype=np.float32)
        if frames <= 0:
            return out, 0
        filled = 0
        with self._lock:
            while filled < frames and self._chunks:
                head = self._chunks[0]
                avail = head.shape[0] - self._offset
                take = min(frames - filled, avail)
                out[filled : filled + take] = head[self._offset : self._offset + take]
                filled += take
                self._total -= take
                if take == avail:
                    self._chunks.popleft()
                    self._offset = 0
                else:
                    self._offset += take
        return out, filled

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._offset = 0
            self._total = 0


class SmoothGain:
    """Click-free per-sample gain smoother using cosine-shaped ramp."""

    def __init__(self, initial: float = 1.0) -> None:
        self.current = float(initial)

    def reset(self, value: float = 1.0) -> None:
        self.current = float(value)

    def apply(self, samples: np.ndarray, target: float, ramp_frames: int) -> np.ndarray:
        n = samples.shape[0]
        if n == 0:
            self.current = float(target)
            return samples
        if abs(self.current - target) < 1e-6:
            self.current = float(target)
            if abs(target - 1.0) < 1e-6:
                return samples
            if target == 0.0:
                return np.zeros_like(samples)
            return samples * np.float32(target)
        steps = max(1, int(ramp_frames))
        count = min(n, steps)
        # Smooth cosine ease-in-out for zero zipper/click artifacts
        t_axis = np.linspace(0.0, 1.0, num=count, endpoint=True, dtype=np.float32)
        interp = 0.5 - 0.5 * np.cos(np.pi * t_axis)
        start = self.current
        end_step = start + (target - start) * (count / float(steps))
        ramp = start + (end_step - start) * interp
        if count < n:
            env = np.empty(n, dtype=np.float32)
            env[:count] = ramp
            env[count:] = np.float32(target)
            self.current = float(target)
        else:
            env = ramp
            self.current = float(end_step)
        return samples * env[:, np.newaxis]


@dataclass
class PipelineSnapshot:
    main_mode: str = "passthrough"
    mute_mode1: bool = False
    mute_mode2: bool = False
    mute_mode3: bool = False
    monitor_passthrough: bool = False
    monitor_mode1: bool = False
    monitor_mode2: bool = True
    monitor_mode3: bool = False
    mode2_mix_strategy: str = "mix"
    duck_gain_db: float = -12.0
    mode2_gain_db: float = 0.0
    mode3_gain_db: float = 0.0
    crossfade_ms: float = 8.0
    soft_limiter_ceiling: float = 0.98
    vc_ready: bool = False


class DualTrackAudioPipeline:
    """Lock-free real-time mixer combining main voice track, parallel Mode 2 TTS, and isolated monitor bus."""

    def __init__(self, sample_rate: int, channels: int) -> None:
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        max_tts_frames = self.sample_rate * 30  # up to 30 seconds buffered per TTS track
        max_vc_frames = self.sample_rate * 4    # up to 4 seconds buffered for realtime VC
        self.vc_buffer = AudioRingBuffer(self.channels, max_frames=max_vc_frames)
        self.mode2_buffer = AudioRingBuffer(self.channels, max_frames=max_tts_frames)
        self.mode3_buffer = AudioRingBuffer(self.channels, max_frames=max_tts_frames)

        self._gain_mode1 = SmoothGain(1.0)
        self._gain_mode2 = SmoothGain(1.0)
        self._gain_mode3 = SmoothGain(1.0)
        self._gain_duck = SmoothGain(1.0)
        self._mon_gain_pass = SmoothGain(0.0)
        self._mon_gain_mode1 = SmoothGain(0.0)
        self._mon_gain_mode2 = SmoothGain(1.0)
        self._mon_gain_mode3 = SmoothGain(0.0)
        self._prev_mute_mode2 = False
        self._prev_mute_mode3 = False
        self._prev_main_mode = "passthrough"
        self.mode2_active = False
        self.mode3_active = False
        self.ducking_active = False

    def push_vc_audio(self, samples: np.ndarray, src_sr: int) -> int:
        resampled = resample_audio(samples, src_sr, self.sample_rate)
        return self.vc_buffer.push(resampled)

    def push_mode2_audio(self, samples: np.ndarray, src_sr: int) -> int:
        resampled = resample_audio(samples, src_sr, self.sample_rate)
        return self.mode2_buffer.push(resampled)

    def push_mode3_audio(self, samples: np.ndarray, src_sr: int) -> int:
        resampled = resample_audio(samples, src_sr, self.sample_rate)
        return self.mode3_buffer.push(resampled)

    def _ramp_frames(self, crossfade_ms: float) -> int:
        return max(1, int(round(self.sample_rate * max(1.0, crossfade_ms) / 1000.0)))

    def process_frame_dual(
        self, mic_samples: np.ndarray, snap: PipelineSnapshot
    ) -> tuple[np.ndarray, np.ndarray]:
        """Process one audio block strictly in memory; returns (main_out, monitor_out)."""
        mic = match_channels(mic_samples, self.channels)
        frames = mic.shape[0]
        if frames == 0:
            empty = np.zeros((0, self.channels), dtype=np.float32)
            return empty, empty.copy()

        ramp = self._ramp_frames(snap.crossfade_ms)
        zeros = np.zeros((frames, self.channels), dtype=np.float32)

        # Clear Mode 2 / Mode 3 queued audio immediately on rising mute edge
        if snap.mute_mode2 and not self._prev_mute_mode2:
            self.mode2_buffer.clear()
        if snap.mute_mode3 and not self._prev_mute_mode3:
            self.mode3_buffer.clear()
        if snap.main_mode != self._prev_main_mode and snap.main_mode != "vc":
            self.vc_buffer.clear()

        self._prev_mute_mode2 = snap.mute_mode2
        self._prev_mute_mode3 = snap.mute_mode3
        self._prev_main_mode = snap.main_mode

        # 1. Main track (passthrough / Mode 1 VC / Mode 3 ASR-TTS)
        mon_pass_src = zeros
        mon_pass_target = 0.0
        mon_vc_src = zeros
        mon_vc_target = 0.0
        mon_m3_src = zeros
        mon_m3_target = 0.0

        if snap.main_mode == "passthrough":
            raw_main = mic
            main_track = self._gain_mode1.apply(raw_main, 0.0 if snap.mute_mode1 else 1.0, ramp)
            mon_pass_src = mic
            mon_pass_target = 1.0 if (snap.monitor_passthrough and not snap.mute_mode1) else 0.0
            self.mode3_active = False
        elif snap.main_mode == "vc":
            vc_chunk, vc_valid = self.vc_buffer.pop(frames)
            if vc_valid > 0:
                raw_main = vc_chunk
                mon_vc_src = vc_chunk
                mon_vc_target = 1.0 if (snap.monitor_mode1 and not snap.mute_mode1) else 0.0
            elif not snap.vc_ready:
                # Safe degradation while backend is waking or failed: keep passthrough alive
                raw_main = mic
                mon_pass_src = mic
                mon_pass_target = 1.0 if (snap.monitor_passthrough and not snap.mute_mode1) else 0.0
            else:
                # Buffer underrun while VC is ready: output silence smoothly (avoids raw voice leak)
                raw_main = vc_chunk
            main_track = self._gain_mode1.apply(raw_main, 0.0 if snap.mute_mode1 else 1.0, ramp)
            self.mode3_active = False
        else:  # asr_tts (Mode 3)
            m3_chunk, m3_valid = self.mode3_buffer.pop(frames)
            self.mode3_active = (m3_valid > 0) and (not snap.mute_mode3)
            m3_target = 0.0 if snap.mute_mode3 else db_to_linear(snap.mode3_gain_db)
            main_track = self._gain_mode3.apply(m3_chunk, m3_target, ramp)
            mon_m3_src = m3_chunk
            mon_m3_target = m3_target if snap.monitor_mode3 else 0.0

        # 2. Independent parallel Mode 2 manual TTS track
        m2_chunk, m2_valid = self.mode2_buffer.pop(frames)
        self.mode2_active = (m2_valid > 0) and (not snap.mute_mode2)
        m2_target = 0.0 if snap.mute_mode2 else db_to_linear(snap.mode2_gain_db)
        mode2_track = self._gain_mode2.apply(m2_chunk, m2_target, ramp)

        # 3. Concurrent mix strategy (mix / duck / solo) for main output
        if self.mode2_active and snap.mode2_mix_strategy == "duck":
            duck_target = db_to_linear(snap.duck_gain_db)
            self.ducking_active = True
        elif self.mode2_active and snap.mode2_mix_strategy == "solo":
            duck_target = 0.0
            self.ducking_active = True
        else:
            duck_target = 1.0
            self.ducking_active = False

        main_ducked = self._gain_duck.apply(main_track, duck_target, ramp)
        main_out = soft_limit(main_ducked + mode2_track, ceiling=snap.soft_limiter_ceiling)

        # 4. Isolated local headphone monitor bus (per-mode hot switches)
        mon_pass = self._mon_gain_pass.apply(mon_pass_src, mon_pass_target, ramp)
        mon_vc = self._mon_gain_mode1.apply(mon_vc_src, mon_vc_target, ramp)
        mon_m2 = self._mon_gain_mode2.apply(m2_chunk, m2_target if snap.monitor_mode2 else 0.0, ramp)
        mon_m3 = self._mon_gain_mode3.apply(mon_m3_src, mon_m3_target, ramp)
        monitor_out = soft_limit(mon_pass + mon_vc + mon_m2 + mon_m3, ceiling=snap.soft_limiter_ceiling)

        return main_out, monitor_out

    def process_frame(self, mic_samples: np.ndarray, snap: PipelineSnapshot) -> np.ndarray:
        """Process one incoming audio block and return main output only (backward-compatible helper)."""
        main_out, _ = self.process_frame_dual(mic_samples, snap)
        return main_out

    def has_tail(self) -> bool:
        return (
            self.mode2_buffer.buffered_frames > 0
            or self.mode3_buffer.buffered_frames > 0
            or self.vc_buffer.buffered_frames > 0
        )

    def flush_tail_dual(
        self, max_frames: int, snap: PipelineSnapshot
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Drain remaining buffered audio cleanly on both main and monitor outputs during flush()."""
        remaining = max(
            self.mode2_buffer.buffered_frames,
            self.mode3_buffer.buffered_frames,
            self.vc_buffer.buffered_frames,
        )
        if remaining <= 0:
            empty = np.zeros((0, self.channels), dtype=np.float32)
            return empty, empty.copy(), True
        take = min(int(max_frames), remaining)
        zeros = np.zeros((take, self.channels), dtype=np.float32)
        flush_snap = PipelineSnapshot(
            main_mode=snap.main_mode,
            mute_mode1=snap.mute_mode1 or (snap.main_mode == "passthrough"),
            mute_mode2=snap.mute_mode2,
            mute_mode3=snap.mute_mode3,
            monitor_passthrough=False,
            monitor_mode1=snap.monitor_mode1,
            monitor_mode2=snap.monitor_mode2,
            monitor_mode3=snap.monitor_mode3,
            mode2_mix_strategy=snap.mode2_mix_strategy,
            duck_gain_db=snap.duck_gain_db,
            mode2_gain_db=snap.mode2_gain_db,
            mode3_gain_db=snap.mode3_gain_db,
            crossfade_ms=snap.crossfade_ms,
            soft_limiter_ceiling=snap.soft_limiter_ceiling,
            vc_ready=True,
        )
        main_out, mon_out = self.process_frame_dual(zeros, flush_snap)
        return main_out, mon_out, not self.has_tail()

    def flush_tail(self, max_frames: int, snap: PipelineSnapshot) -> tuple[np.ndarray, bool]:
        """Drain remaining buffered audio cleanly during EOS flush()."""
        main_out, _, drained = self.flush_tail_dual(max_frames, snap)
        return main_out, drained

    def reset(self) -> None:
        self.vc_buffer.clear()
        self.mode2_buffer.clear()
        self.mode3_buffer.clear()
        self._gain_mode1.reset(1.0)
        self._gain_mode2.reset(1.0)
        self._gain_mode3.reset(1.0)
        self._gain_duck.reset(1.0)
        self._mon_gain_pass.reset(0.0)
        self._mon_gain_mode1.reset(0.0)
        self._mon_gain_mode2.reset(1.0)
        self._mon_gain_mode3.reset(0.0)
        self.mode2_active = False
        self.mode3_active = False
        self.ducking_active = False


def rms_dbfs(samples: np.ndarray) -> float:
    """Compute RMS level in dBFS for mono/multi-channel float32 samples."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    if rms <= 1e-7:
        return -120.0
    return float(20.0 * math.log10(rms))
