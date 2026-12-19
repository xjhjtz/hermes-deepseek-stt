"""DeepSeek Speech-to-Text provider for Hermes (native plugin).

Registers the ``deepseek`` STT provider with Hermes, so voice messages, dictation
and the desktop voice chat transcribe through DeepSeek's ASR API:
``POST https://api.deepseek.com/v1/tools/asr``.

The API takes one complete audio file per request — 16-bit PCM WAV or Ogg Opus,
at most 120 seconds and 8 MiB, no streaming, no model selector and no language
parameter (the language is detected from the audio). This plugin therefore
converts whatever Hermes hands it with ffmpeg into 16 kHz mono 16-bit WAV,
splits it into <=110-second parts, posts the parts one by one and joins the
transcripts.

Billing: 0.78 CNY per hour of audio at list price (0.39 CNY at the current
limited-time price), billed per second with a one-second minimum. Key:
``DEEPSEEK_API_KEY`` (declared in plugin.yaml requires_env).

Configuration (optional)::

    stt:
      provider: deepseek
      deepseek:
        timeout: 120          # per-request HTTP timeout in seconds

``DEEPSEEK_BASE_URL`` is accepted only as the exact ``https://api.deepseek.com``
origin or a loopback test host; anything else is refused with a warning so a
bearer key can never be redirected by an environment variable.

Self-contained on purpose: the plugin imports only the standard library, the
``httpx`` Hermes already ships, and two public Hermes surfaces
(``agent.transcription_provider`` for the ABC and
``agent.web_search_provider.get_provider_env`` for the profile-scoped key).
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

import httpx

from agent.transcription_provider import TranscriptionProvider
from agent.web_search_provider import get_provider_env

logger = logging.getLogger(__name__)

PROVIDER_NAME = "deepseek"
API_KEY_ENV = "DEEPSEEK_API_KEY"
KEY_URL = "https://platform.deepseek.com/api_keys"

_DEFAULT_BASE = "https://api.deepseek.com"
_ASR_PATH = "/v1/tools/asr"

# Vendor limits (https://api-docs.deepseek.com/guides/asr): 120 s and 8 MiB per
# request, 16-bit PCM WAV at 8–48 kHz. 110 s leaves room for the container
# overhead ffmpeg's segmenter leaves on each part.
_SAMPLE_RATE = 16000
SEGMENT_SECONDS = 110
MAX_PART_BYTES = 8 * 1024 * 1024

DEFAULT_TIMEOUT_S = 120.0
_CONNECT_TIMEOUT_S = 15.0
_FFMPEG_TIMEOUT_S = 300
# Only these two statuses are retried: 429 (more than 50 requests in flight on
# the account) and 503 (vendor busy) cost nothing extra to retry. A 504 means
# the vendor already spent time on the clip, so it is reported, not re-sent.
_RETRY_STATUSES = frozenset({429, 503})
_MAX_RETRIES = 2
_RETRY_DELAYS_S = (1.0, 2.0)


def _ok(transcript: str) -> dict[str, Any]:
    return {"success": True, "transcript": transcript, "provider": PROVIDER_NAME}


def _error(message: str) -> dict[str, Any]:
    return {"success": False, "transcript": "", "provider": PROVIDER_NAME, "error": message}


def _api_key() -> str:
    """The DeepSeek key through Hermes' config-aware, profile-scoped helper."""
    return get_provider_env(API_KEY_ENV)


def _missing_key_error() -> str:
    return (
        f"{API_KEY_ENV} is not set. Create a key at {KEY_URL} and add it to "
        "~/.hermes/.env (or export it), then set stt.provider: deepseek and retry."
    )


def _base_url() -> str:
    """``DEEPSEEK_BASE_URL`` as a validated origin: the real API or a loopback test host."""
    raw = (os.environ.get("DEEPSEEK_BASE_URL") or "").strip()
    if not raw:
        return _DEFAULT_BASE
    try:
        parts = urlsplit(raw)
        host = (parts.hostname or "").lower()
    except ValueError:
        logger.warning("DEEPSEEK_BASE_URL ignored (unparseable): using %s", _DEFAULT_BASE)
        return _DEFAULT_BASE
    clean = not (parts.username or parts.password or parts.query or parts.fragment)
    if (
        parts.scheme == "https"
        and host == "api.deepseek.com"
        and parts.port in (None, 443)
        and parts.path in ("", "/")
        and clean
    ):
        return _DEFAULT_BASE
    if parts.scheme in ("http", "https") and host in ("127.0.0.1", "localhost", "::1") and clean:
        return raw.rstrip("/")
    logger.warning(
        "DEEPSEEK_BASE_URL ignored (scheme=%s host=%s): using %s",
        parts.scheme or "?", host or "?", _DEFAULT_BASE,
    )
    return _DEFAULT_BASE


def _detail(resp: httpx.Response) -> str:
    """A bounded, control-character-free excerpt of a vendor error body."""
    try:
        text = resp.text[:4096] if resp.content else ""
    except Exception:  # decoding failure must not mask the status code
        text = ""
    text = "".join(" " if ord(ch) < 32 or ord(ch) == 127 else ch for ch in text)
    text = " ".join(text.split())
    return text[:300]


_HINTS = {
    400: "the audio was rejected (need 16-bit PCM WAV or Ogg Opus, at most 120 s and 8 MiB)",
    402: "DeepSeek balance is insufficient — top up at https://platform.deepseek.com/top_up",
    408: "the upload did not finish in time",
    413: "the file is larger than DeepSeek's 8 MiB limit",
    429: "too many concurrent ASR requests on this account (limit 50)",
    503: "DeepSeek ASR is busy",
    504: "DeepSeek ASR timed out on this clip",
}


def _status_error(status: int, resp: httpx.Response) -> str:
    if status in (401, 403):
        head = f"DeepSeek ASR authentication failed (HTTP {status})"
        head += f": check {API_KEY_ENV} at {KEY_URL}"
    else:
        head = f"DeepSeek ASR failed (HTTP {status})"
        hint = _HINTS.get(status)
        if hint:
            head += f": {hint}"
    detail = _detail(resp)
    return f"{head} — {detail}" if detail else head


def _to_wav_parts(source: Path, ffmpeg: str, workdir: Path, segment_seconds: int) -> list[Path]:
    """Decode *source* with ffmpeg into <=*segment_seconds* 16 kHz mono PCM WAV parts."""
    pattern = str(workdir / "part_%03d.wav")
    proc = subprocess.run(
        [
            ffmpeg, "-v", "error", "-nostdin", "-y", "-i", str(source), "-vn",
            "-ac", "1", "-ar", str(_SAMPLE_RATE), "-c:a", "pcm_s16le",
            "-f", "segment", "-segment_time", str(segment_seconds),
            "-reset_timestamps", "1", pattern,
        ],
        capture_output=True, text=True, timeout=_FFMPEG_TIMEOUT_S,
    )
    if proc.returncode != 0:
        detail = " ".join((proc.stderr or proc.stdout or "").split())[:300]
        raise RuntimeError(f"ffmpeg could not decode {source.name}: {detail or 'no stderr output'}")
    parts = sorted(workdir.glob("part_*.wav"), key=lambda p: p.name)
    if not parts:
        raise RuntimeError(f"ffmpeg produced no audio for {source.name} (no decodable audio stream?)")
    for part in parts:
        if part.stat().st_size > MAX_PART_BYTES:
            raise RuntimeError(f"converted part {part.name} exceeds DeepSeek's 8 MiB limit")
    return parts


def _post_part(part: Path, api_key: str, base_url: str, timeout: float) -> str:
    """POST one WAV part to the ASR endpoint and return its transcript."""
    url = base_url + _ASR_PATH
    headers = {"Authorization": f"Bearer {api_key}"}
    last_error = ""
    for attempt in range(_MAX_RETRIES + 1):
        try:
            with part.open("rb") as fh, httpx.Client(
                timeout=httpx.Timeout(timeout, connect=_CONNECT_TIMEOUT_S),
                follow_redirects=False,
            ) as client:
                resp = client.post(url, headers=headers, files={"file": (part.name, fh, "audio/wav")})
        except httpx.HTTPError as exc:
            # Transport failures (connection reset, read timeout) behave like a
            # busy vendor: one short retry, then report.
            last_error = f"DeepSeek ASR request failed: {type(exc).__name__}"
            if attempt < _MAX_RETRIES:
                time.sleep(_RETRY_DELAYS_S[attempt])
                continue
            raise RuntimeError(last_error) from exc
        if resp.status_code == 200:
            try:
                payload = resp.json()
            except ValueError as exc:
                raise RuntimeError(f"DeepSeek ASR returned non-JSON: {_detail(resp)}") from exc
            if not isinstance(payload, dict):
                raise RuntimeError(f"DeepSeek ASR returned an unexpected body: {_detail(resp)}")
            return str(payload.get("text") or "").strip()
        last_error = _status_error(resp.status_code, resp)
        if resp.status_code in _RETRY_STATUSES and attempt < _MAX_RETRIES:
            logger.info(
                "DeepSeek ASR HTTP %s on attempt %d/%d; retrying in %.1fs",
                resp.status_code, attempt + 1, _MAX_RETRIES + 1, _RETRY_DELAYS_S[attempt],
            )
            time.sleep(_RETRY_DELAYS_S[attempt])
            continue
        raise RuntimeError(last_error)
    raise RuntimeError(last_error or "DeepSeek ASR failed")


def _join_transcripts(chunks: list[str], single_segment: int) -> str:
    """Join per-part transcripts: no separator when a single part, newline between parts."""
    kept = [c.strip() for c in chunks if c and c.strip()]
    if not kept:
        return ""
    if single_segment <= 1:
        return "".join(kept)
    return "\n".join(kept)


def _timeout_seconds() -> float:
    """Per-request HTTP timeout from ``stt.deepseek.timeout``, else the default."""
    raw = None
    try:
        from hermes_cli.config import load_config

        section = (load_config().get("stt") or {}).get(PROVIDER_NAME) or {}
        if isinstance(section, dict):
            raw = section.get("timeout") or section.get("timeout_seconds")
    except Exception:  # config unreadable → default; never fail the call here
        raw = None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT_S
    return value if value > 0 else DEFAULT_TIMEOUT_S


class DeepSeekSTT(TranscriptionProvider):
    """Hermes STT backend for DeepSeek's speech recognition API."""

    @property
    def name(self) -> str:
        return PROVIDER_NAME

    @property
    def display_name(self) -> str:
        return "DeepSeek STT"

    def get_setup_schema(self) -> dict[str, Any]:
        return {
            "name": self.display_name,
            "badge": "paid · per hour",
            "tag": ("Speech to Text via DeepSeek, billed per second of audio; "
                    "the language is detected from the audio."),
            "env_vars": [{
                "key": API_KEY_ENV,
                "prompt": "DeepSeek API key",
                "url": KEY_URL,
            }],
        }

    def is_available(self) -> bool:
        """True when a key resolves. Never raises, never touches the network."""
        try:
            return bool(_api_key().strip())
        except Exception:
            return False

    # DeepSeek ASR is whole-file only (no streaming endpoint), so the default
    # streaming_capable = False is kept: live dictation uses the file path.

    def transcribe(
        self, file_path: str, *, model: Optional[str] = None, language: Optional[str] = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Transcribe *file_path* and return the Hermes envelope.

        *model*, *language* and *prompt* (``extra``) are accepted and ignored:
        the API has no model selector, detects the language itself and supports
        no vocabulary hint. Never raises — failures come back as the error
        envelope.
        """
        try:
            try:
                api_key = _api_key().strip()
            except Exception:
                api_key = ""
            if not api_key:
                return _error(_missing_key_error())
            source = Path(file_path)
            if not source.is_file() or source.stat().st_size == 0:
                return _error(f"audio file is missing or empty: {file_path}")
            ffmpeg = shutil.which("ffmpeg")
            if ffmpeg is None:
                return _error(
                    "ffmpeg is required to decode audio for DeepSeek ASR; install ffmpeg and put it on PATH"
                )
            base_url = _base_url()
            timeout = _timeout_seconds()
            with tempfile.TemporaryDirectory(prefix="hermes-ds-stt-") as tmp:
                parts = _to_wav_parts(source, ffmpeg, Path(tmp), SEGMENT_SECONDS)
                chunks = [_post_part(part, api_key, base_url, timeout) for part in parts]
            transcript = _join_transcripts(chunks, len(parts))
            logger.info(
                "DeepSeek STT transcribed %s in %d part(s) (%d chars)", source.name, len(parts), len(transcript),
            )
            return _ok(transcript)
        except Exception as exc:  # must return the envelope, never raise (ABC contract)
            logger.warning("DeepSeek STT failed for %s: %s", file_path, exc, exc_info=True)
            return _error(f"DeepSeek STT failed: {exc}")


def register(ctx) -> None:
    ctx.register_transcription_provider(DeepSeekSTT())
