"""Generic configurable HTTP TTS adapter for community engines (CosyVoice, OpenAI TTS, etc.)."""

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


def _render_template(template: str, variables: dict[str, str]) -> str:
    rendered = template
    for key, val in variables.items():
        rendered = rendered.replace("{" + key + "}", val)
    return rendered


def _json_escape(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)[1:-1]


class CustomHTTPTTSAdapter(TTSAdapter):
    def __init__(
        self,
        url: str,
        *,
        method: str = "POST",
        headers_json: str = "{}",
        body_template: str = '{"text": "{text}", "voice": "{voice}", "lang": "{lang}", "speed": {speed}}',
    ) -> None:
        self.url = url.strip()
        self.method = method.upper() if method else "POST"
        self.headers_json = headers_json or "{}"
        self.body_template = body_template or '{"text": "{text}"}'

    def _parse_headers(self) -> dict[str, str]:
        try:
            parsed = json.loads(self.headers_json)
            if isinstance(parsed, dict):
                return {str(k): str(v) for k, v in parsed.items()}
        except Exception:
            pass
        return {}

    def _open_conn(self, target_url: str, timeout_s: float) -> tuple[http.client.HTTPConnection, str]:
        parsed = urlparse(target_url)
        if not parsed.hostname:
            raise AdapterError("custom_tts_invalid_url", f"Invalid custom TTS URL: {target_url}")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        if parsed.scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(parsed.hostname, port, timeout=timeout_s)
        else:
            conn = http.client.HTTPConnection(parsed.hostname, port, timeout=timeout_s)
        return conn, path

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
            conn.request("GET", "/", headers=self._parse_headers())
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

    def synthesize_stream(
        self,
        text: str,
        profile: VoiceProfile | None,
        *,
        cancel_event: threading.Event | None = None,
        timeout_s: float = 20.0,
    ) -> Iterator[tuple[np.ndarray, int]]:
        if not self.url:
            raise AdapterError("custom_tts_url_missing", "Custom HTTP TTS URL is empty")
        if not text or not text.strip():
            return

        voice = profile.tts.voice_name if profile else "default"
        lang = profile.tts.target_lang if profile else "zh"
        speed = profile.tts.speed if profile else 1.0
        ref_audio = profile.tts.ref_audio if profile else ""
        ref_text = profile.tts.ref_text if profile else ""

        headers = self._parse_headers()
        if self.method == "GET":
            fmt_vars = {
                "text": quote(text.strip(), safe=""),
                "voice": quote(voice, safe=""),
                "lang": quote(lang, safe=""),
                "speed": str(speed),
                "ref_audio": quote(ref_audio, safe=""),
                "ref_text": quote(ref_text, safe=""),
            }
            target_url = _render_template(self.url, fmt_vars)
            body_bytes = None
        else:
            fmt_vars = {
                "text": _json_escape(text.strip()),
                "voice": _json_escape(voice),
                "lang": _json_escape(lang),
                "speed": str(speed),
                "ref_audio": _json_escape(ref_audio),
                "ref_text": _json_escape(ref_text),
            }
            target_url = self.url
            rendered = _render_template(self.body_template, fmt_vars)
            body_bytes = rendered.encode("utf-8")
            headers.setdefault("Content-Type", "application/json; charset=utf-8")

        conn, path = self._open_conn(target_url, timeout_s)
        try:
            conn.request(self.method, path, body=body_bytes, headers=headers)
            resp = conn.getresponse()
            if resp.status != 200:
                err = resp.read()
                raise AdapterError("custom_tts_http_error", f"HTTP {resp.status}: {err[:300]!r}")
            ctype = (resp.getheader("Content-Type") or "").lower()
            if "wav" in ctype or "audio/x-wav" in ctype:
                decoder = StreamingWavDecoder(default_sample_rate=24000)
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
            raise AdapterError("custom_tts_failed", str(exc)) from exc
        finally:
            try:
                conn.close()
            except Exception:
                pass
