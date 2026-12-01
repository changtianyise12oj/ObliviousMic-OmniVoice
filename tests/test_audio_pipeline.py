"""Unit tests for dual-track audio pipeline: concurrent mixing, 3-way mute, ducking, limiter, flush."""

from __future__ import annotations

import numpy as np

from package.audio_pipeline import (
    DualTrackAudioPipeline,
    PipelineSnapshot,
    resample_audio,
    soft_limit,
)


def _tone(frames: int, amp: float = 0.5, freq: float = 440.0, sr: int = 48000, ch: int = 1) -> np.ndarray:
    t = np.arange(frames, dtype=np.float32) / float(sr)
    sig = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return np.repeat(sig[:, np.newaxis], ch, axis=1)


def test_concurrent_mode1_and_mode2_mix_without_clipping() -> None:
    pipe = DualTrackAudioPipeline(sample_rate=48000, channels=1)
    # Push loud Mode 2 TTS audio
    m2 = _tone(4800, amp=0.8, freq=880.0)
    pipe.push_mode2_audio(m2, 48000)

    mic = _tone(4800, amp=0.8, freq=220.0)
    snap = PipelineSnapshot(
        main_mode="passthrough",
        mode2_mix_strategy="mix",
        soft_limiter_ceiling=0.98,
        crossfade_ms=2.0,
    )
    out = pipe.process_frame(mic, snap)
    assert out.shape == (4800, 1)
    assert np.max(np.abs(out)) <= 0.9801
    # Both tracks must be present: energy higher than either silent track
    assert np.sqrt(np.mean(out**2)) > 0.35
    assert pipe.mode2_active is True


def test_three_way_independent_mutes() -> None:
    sr = 48000
    frames = 2400
    pipe = DualTrackAudioPipeline(sample_rate=sr, channels=1)

    # Mute Mode 1 only -> Mode 2 still sounds!
    pipe.push_mode2_audio(_tone(frames, amp=0.4, freq=660.0), sr)
    out = pipe.process_frame(
        _tone(frames, amp=0.5, freq=220.0),
        PipelineSnapshot(main_mode="passthrough", mute_mode1=True, mute_mode2=False, crossfade_ms=1.0),
    )
    # Tail half should match pure Mode 2 (after 1ms crossfade)
    tail_rms = float(np.sqrt(np.mean(out[200:] ** 2)))
    assert tail_rms > 0.2

    # Mute Mode 2 only -> Mode 1 passthrough still sounds and Mode 2 buffer clears!
    pipe.reset()
    pipe.push_mode2_audio(_tone(frames * 2, amp=0.5, freq=660.0), sr)
    mic = _tone(frames, amp=0.4, freq=220.0)
    out2 = pipe.process_frame(
        mic,
        PipelineSnapshot(main_mode="passthrough", mute_mode1=False, mute_mode2=True, crossfade_ms=1.0),
    )
    assert pipe.mode2_buffer.buffered_frames == 0
    assert np.allclose(out2[200:], mic[200:], atol=1e-2)

    # Mode 3 + Mode 2 concurrent, then mute Mode 3 -> Mode 2 stays untouched
    pipe.reset()
    pipe.push_mode3_audio(_tone(frames * 2, amp=0.4, freq=330.0), sr)
    pipe.push_mode2_audio(_tone(frames * 2, amp=0.4, freq=880.0), sr)
    out3 = pipe.process_frame(
        np.zeros((frames, 1), dtype=np.float32),
        PipelineSnapshot(main_mode="asr_tts", mute_mode3=True, mute_mode2=False, crossfade_ms=1.0),
    )
    assert pipe.mode3_buffer.buffered_frames == 0
    assert float(np.sqrt(np.mean(out3[200:] ** 2))) > 0.2


def test_duck_and_solo_strategies() -> None:
    sr = 48000
    frames = 2400
    mic = np.full((frames, 1), 0.5, dtype=np.float32)

    # Solo: Mode 2 active silences main track
    pipe = DualTrackAudioPipeline(sample_rate=sr, channels=1)
    m2 = np.full((frames, 1), 0.1, dtype=np.float32)
    pipe.push_mode2_audio(m2, sr)
    out_solo = pipe.process_frame(
        mic,
        PipelineSnapshot(main_mode="passthrough", mode2_mix_strategy="solo", crossfade_ms=1.0),
    )
    assert pipe.ducking_active is True
    assert np.allclose(out_solo[300:], 0.1, atol=1e-2)

    # Duck: Mode 2 active attenuates main track by -12 dB (~0.251x)
    pipe.reset()
    pipe.push_mode2_audio(m2, sr)
    out_duck = pipe.process_frame(
        mic,
        PipelineSnapshot(
            main_mode="passthrough",
            mode2_mix_strategy="duck",
            duck_gain_db=-12.0,
            crossfade_ms=1.0,
        ),
    )
    expected = 0.5 * (10.0 ** (-12.0 / 20.0)) + 0.1
    assert np.allclose(out_duck[300:], expected, atol=2e-2)


def test_resampling_soft_limiter_and_flush() -> None:
    sig_16k = _tone(1600, amp=0.3, freq=440.0, sr=16000, ch=1)
    sig_48k = resample_audio(sig_16k, 16000, 48000)
    assert abs(sig_48k.shape[0] - 4800) <= 4

    hot = np.array([[2.5], [-3.0], [0.2]], dtype=np.float32)
    limited = soft_limit(hot, ceiling=0.95)
    assert np.max(np.abs(limited)) <= 0.9501
    assert np.isclose(limited[2, 0], 0.2, atol=1e-5)

    pipe = DualTrackAudioPipeline(sample_rate=48000, channels=2)
    pipe.push_mode2_audio(_tone(3000, amp=0.3, sr=48000, ch=1), 48000)
    snap = PipelineSnapshot(main_mode="passthrough")
    chunk1, drained1 = pipe.flush_tail(2000, snap)
    assert chunk1.shape == (2000, 2)
    assert drained1 is False
    chunk2, drained2 = pipe.flush_tail(2000, snap)
    assert chunk2.shape == (1000, 2)
    assert drained2 is True


def test_monitor_bus_independent_per_mode_switches() -> None:
    sr = 48000
    frames = 2400
    mic = np.full((frames, 1), 0.3, dtype=np.float32)
    vc_sig = np.full((frames, 1), 0.25, dtype=np.float32)
    m2_sig = np.full((frames, 1), 0.2, dtype=np.float32)
    m3_sig = np.full((frames, 1), 0.35, dtype=np.float32)

    pipe = DualTrackAudioPipeline(sample_rate=sr, channels=1)

    # 1. Passthrough: main gets mic; monitor stays silent by default, turns on with monitor_passthrough=True
    main_off, mon_off = pipe.process_frame_dual(
        mic,
        PipelineSnapshot(main_mode="passthrough", monitor_passthrough=False, crossfade_ms=1.0),
    )
    assert np.allclose(main_off[300:], 0.3, atol=1e-3)
    assert np.allclose(mon_off[300:], 0.0, atol=1e-4)

    main_on, mon_on = pipe.process_frame_dual(
        mic,
        PipelineSnapshot(main_mode="passthrough", monitor_passthrough=True, crossfade_ms=1.0),
    )
    assert np.allclose(main_on[300:], 0.3, atol=1e-3)
    assert np.allclose(mon_on[300:], 0.3, atol=1e-3)

    # 2. Mode 2 manual TTS: monitored by default while passthrough stays silent on monitor
    pipe.reset()
    pipe.push_mode2_audio(m2_sig, sr)
    main_m2, mon_m2 = pipe.process_frame_dual(
        mic,
        PipelineSnapshot(main_mode="passthrough", monitor_passthrough=False, monitor_mode2=True, crossfade_ms=1.0),
    )
    assert np.allclose(main_m2[300:], 0.5, atol=1e-2)  # mic (0.3) + mode2 (0.2)
    assert np.allclose(mon_m2[300:], 0.2, atol=1e-2)   # mode2 only on monitor!

    # 3. Mode 1 VC: silent on monitor when monitor_mode1=False, audible when True
    pipe.reset()
    pipe.push_vc_audio(vc_sig, sr)
    main_vc_off, mon_vc_off = pipe.process_frame_dual(
        mic,
        PipelineSnapshot(main_mode="vc", vc_ready=True, monitor_mode1=False, crossfade_ms=1.0),
    )
    assert np.allclose(main_vc_off[300:], 0.25, atol=1e-2)
    assert np.allclose(mon_vc_off[300:], 0.0, atol=1e-4)

    pipe.push_vc_audio(vc_sig, sr)
    main_vc_on, mon_vc_on = pipe.process_frame_dual(
        mic,
        PipelineSnapshot(main_mode="vc", vc_ready=True, monitor_mode1=True, crossfade_ms=1.0),
    )
    assert np.allclose(main_vc_on[300:], 0.25, atol=1e-2)
    assert np.allclose(mon_vc_on[300:], 0.25, atol=1e-2)

    # 4. Mode 3 ASR-TTS: silent on monitor when monitor_mode3=False, audible when True
    pipe.reset()
    pipe.push_mode3_audio(m3_sig, sr)
    main_m3_off, mon_m3_off = pipe.process_frame_dual(
        mic,
        PipelineSnapshot(main_mode="asr_tts", monitor_mode3=False, crossfade_ms=1.0),
    )
    assert np.allclose(main_m3_off[300:], 0.35, atol=1e-2)
    assert np.allclose(mon_m3_off[300:], 0.0, atol=1e-4)

    pipe.push_mode3_audio(m3_sig, sr)
    main_m3_on, mon_m3_on = pipe.process_frame_dual(
        mic,
        PipelineSnapshot(main_mode="asr_tts", monitor_mode3=True, crossfade_ms=1.0),
    )
    assert np.allclose(main_m3_on[300:], 0.35, atol=1e-2)
    assert np.allclose(mon_m3_on[300:], 0.35, atol=1e-2)
