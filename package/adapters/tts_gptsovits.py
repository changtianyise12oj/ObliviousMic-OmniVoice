"""GPT-SoVITS api_v2 TTS adapter with streaming WAV decoding and on-demand weight hot-swapping."""

from __future__ import annotations

import http.client
import json
import threading
from collections.abc import Iterator
from typing import Any
from urllib.parse import quote, urlparse

import numpy as np

from ..profiles import VoiceProfile
from .base import AdapterError, StreamingWavDecoder, TTSAdapter, decode_wav_bytes


class GPTSoVITSTTSAdapter(TTSAdapter):
    def __init__(self, base_url: str, *, streaming_mode: int = 2) -> None:
        self.base_url = base_url.rstrip("/")
        self.streaming_mode = int(streaming_mode)
        self._lock = threading.Lock()
        self._warmup_lock = threading.Lock()
        self._loaded_gpt: str = ""
        self._loaded_sovits: str = ""
        self._warmed_key: tuple[str, str, str] | None = None

    @staticmethod
    def profile_warmup_key(profile: VoiceProfile | None) -> tuple[str, str, str] | None:
        if profile is None or not profile.tts.enabled:
            return None
        return (
            str(profile.tts.gpt_weights or ""),
            str(profile.tts.sovits_weights or ""),
            str(profile.tts.ref_audio or ""),
        )

    def is_warmed_for(self, profile: VoiceProfile | None) -> bool:
        key = self.profile_warmup_key(profile)
        if key is None:
            return True
        return self._warmed_key == key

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

    def health_check(self, timeout_s: float = 0.5) -> bool:
        for path in ("/openapi.json", "/docs", "/"):
            conn = None
            try:
                conn, prefix = self._open_conn(timeout_s)
                conn.request("GET", f"{prefix}{path}")
                resp = conn.getresponse()
                resp.read()
                if resp.status < 500:
                    return True
            except (ConnectionRefusedError, TimeoutError, OSError):
                return False
            except Exception:
                continue
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
        return False

    def _set_weights_if_needed(self, profile: VoiceProfile | None, timeout_s: float) -> None:
        if profile is None or not profile.tts.enabled:
            return
        gpt = profile.tts.gpt_weights
        sovits = profile.tts.sovits_weights
        with self._lock:
            if gpt and gpt != self._loaded_gpt:
                self._call_get(f"/set_gpt_weights?weights_path={quote(gpt, safe='')}", timeout_s)
                self._loaded_gpt = gpt
            if sovits and sovits != self._loaded_sovits:
                self._call_get(f"/set_sovits_weights?weights_path={quote(sovits, safe='')}", timeout_s)
                self._loaded_sovits = sovits

    def _call_get(self, path_and_query: str, timeout_s: float) -> None:
        conn, prefix = self._open_conn(timeout_s)
        try:
            conn.request("GET", f"{prefix}{path_and_query}")
            resp = conn.getresponse()
            body = resp.read()
            if resp.status != 200:
                raise AdapterError("gptsovits_weight_error", f"HTTP {resp.status}: {body[:200]!r}")
        except AdapterError:
            raise
        except Exception as exc:
            raise AdapterError("gptsovits_unreachable", str(exc)) from exc
        finally:
            conn.close()

    def reset_weight_cache(self) -> None:
        with self._lock:
            self._loaded_gpt = ""
            self._loaded_sovits = ""
            self._warmed_key = None

    def warmup(
        self,
        profile: VoiceProfile | None,
        *,
        cancel_event: threading.Event | None = None,
        timeout_s: float = 90.0,
    ) -> bool:
        """Pre-load GPT/SoVITS weights and trigger a discarded short synthesis to warm CUDA/ref caches."""
        key = self.profile_warmup_key(profile)
        if key is None:
            return True
        if self._warmed_key == key:
            return True
        with self._warmup_lock:
            if self._warmed_key == key:
                return True
            if cancel_event is not None and cancel_event.is_set():
                return False
            self._set_weights_if_needed(profile, timeout_s=max(timeout_s, 60.0))
            if cancel_event is not None and cancel_event.is_set():
                return False
            # If ref_audio is configured, run one minimal discarded synthesis so PyTorch/CUDA
            # kernels and reference prompt features are compiled before the user speaks.
            if profile is not None and profile.tts.ref_audio:
                warmup_text = "嗯。" if (profile.tts.target_lang or "zh").lower().startswith("zh") else "ok."
                payload: dict[str, Any] = {
                    "text": warmup_text,
                    "text_lang": (profile.tts.target_lang or "zh").lower(),
                    "ref_audio_path": profile.tts.ref_audio,
                    "prompt_text": profile.tts.ref_text or "",
                    "prompt_lang": (profile.tts.ref_lang or "zh").lower(),
                    "top_k": 5,
                    "top_p": 1.0,
                    "temperature": 1.0,
                    "text_split_method": profile.tts.text_split_method or "cut5",
                    "speed_factor": float(profile.tts.speed),
                    "media_type": "wav",
                    "streaming_mode": 2 if self.streaming_mode > 0 else False,
                }
                body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                conn, prefix = self._open_conn(max(timeout_s, 60.0))
                try:
                    conn.request(
                        "POST",
                        f"{prefix}/tts",
                        body=body_bytes,
                        headers={"Content-Type": "application/json; charset=utf-8"},
                    )
                    resp = conn.getresponse()
                    if resp.status != 200:
                        err_body = resp.read()
                        raise AdapterError(
                            "gptsovits_warmup_error",
                            f"HTTP {resp.status}: {err_body[:200]!r}",
                        )
                    # Read just enough to confirm inference started and produced audio header/samples.
                    _ = resp.read(4096)
                except AdapterError:
                    raise
                except Exception as exc:
                    raise AdapterError("gptsovits_warmup_failed", str(exc)) from exc
                finally:
                    try:
                        conn.close()
                    except Exception:
                        pass
            self._warmed_key = key
            return True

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
        if profile is None or not profile.tts.enabled:
            raise AdapterError("tts_profile_missing", "No enabled GPT-SoVITS profile configured")
        if not profile.tts.ref_audio:
            raise AdapterError("tts_ref_audio_missing", "GPT-SoVITS profile requires ref_audio")

        self._set_weights_if_needed(profile, timeout_s=max(timeout_s, 30.0))

        streaming_val: int | bool = self.streaming_mode if self.streaming_mode > 0 else False
        payload: dict[str, Any] = {
            "text": text.strip(),
            "text_lang": (profile.tts.target_lang or "zh").lower(),
            "ref_audio_path": profile.tts.ref_audio,
            "prompt_text": profile.tts.ref_text or "",
            "prompt_lang": (profile.tts.ref_lang or "zh").lower(),
            "top_k": int(profile.tts.top_k),
            "top_p": float(profile.tts.top_p),
            "temperature": float(profile.tts.temperature),
            "text_split_method": profile.tts.text_split_method or "cut5",
            "speed_factor": float(profile.tts.speed),
            "media_type": "wav",
            "streaming_mode": streaming_val,
        }
        if profile.tts.aux_ref_audios:
            payload["aux_ref_audio_paths"] = list(profile.tts.aux_ref_audios)
        if profile.tts.extra:
            for k, v in profile.tts.extra.items():
                payload.setdefault(k, v)

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn, prefix = self._open_conn(timeout_s)
        try:
            conn.request(
                "POST",
                f"{prefix}/tts",
                body=body_bytes,
                headers={"Content-Type": "application/json; charset=utf-8"},
            )
            resp = conn.getresponse()
            if resp.status != 200:
                err_body = resp.read()
                raise AdapterError("gptsovits_tts_error", f"HTTP {resp.status}: {err_body[:300]!r}")

            if streaming_val:
                decoder = StreamingWavDecoder(default_sample_rate=32000)
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    chunk = resp.read(4096)
                    if not chunk:
                        break
                    decoded = decoder.feed(chunk)
                    if decoded is not None:
                        self._warmed_key = self.profile_warmup_key(profile)
                        yield decoded
            else:
                raw = resp.read()
                if cancel_event is not None and cancel_event.is_set():
                    return
                pcm, sr = decode_wav_bytes(raw)
                if pcm.shape[0] > 0:
                    self._warmed_key = self.profile_warmup_key(profile)
                    yield pcm, sr
        except AdapterError:
            raise
        except Exception as exc:
            raise AdapterError("gptsovits_request_failed", str(exc)) from exc
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def shutdown_remote(self) -> None:
        self.reset_weight_cache()
        conn = None
        try:
            conn, prefix = self._open_conn(1.5)
            conn.request("GET", f"{prefix}/control?command=exit")
            conn.getresponse().read()
        except Exception:
            pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
