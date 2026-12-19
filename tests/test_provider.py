"""Offline tests for the hermes-deepseek-stt plugin.

No key, no network, no billing: a loopback HTTP server stands in for
api.deepseek.com and ``DEEPSEEK_BASE_URL`` points the plugin at it. Needs
ffmpeg on PATH (the plugin decodes audio with it) and Hermes' own Python so
``agent.transcription_provider`` imports.

Run from the repository root:

    python -m unittest discover -s tests
    # or: PYTHONPATH=<hermes-checkout> python -m unittest tests.test_provider
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import unittest
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:  # the plugin subclasses Hermes' ABC; its source must be importable
    import agent.transcription_provider  # noqa: F401
except Exception as exc:  # pragma: no cover - environment gate, not a test failure
    raise unittest.SkipTest(f"Hermes source not importable (put the Hermes checkout on PYTHONPATH): {exc}")

_spec = importlib.util.spec_from_file_location("hermes_deepseek_stt", ROOT / "__init__.py")
plugin = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plugin)
logging.disable(logging.CRITICAL)  # failure paths log warnings; keep test output readable

FFMPEG = shutil.which("ffmpeg")


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        srv = self.server
        srv.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
        if srv.responses:
            status, payload = srv.responses.pop(0)
        else:
            status = 200
            payload = {"request_id": "r", "text": f"part-{len(srv.requests)}", "duration_ms": 1000}
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):  # silence test output
        pass


class _MockASR:
    def __init__(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.httpd.requests = []
        self.httpd.responses = []
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    @property
    def requests(self):
        return self.httpd.requests

    @property
    def responses(self):
        return self.httpd.responses

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def _write_wav(path: Path, seconds: float, rate: int = 16000) -> Path:
    frames = int(seconds * rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * frames)
    return path


@unittest.skipUnless(FFMPEG, "ffmpeg is not on PATH")
class DeepSeekSTTTest(unittest.TestCase):
    def setUp(self):
        self.server = _MockASR()
        self.addCleanup(self.server.close)
        self.tmp = Path(tempfile.mkdtemp(prefix="dstt-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.provider = plugin.DeepSeekSTT()
        self.wav = _write_wav(self.tmp / "clip.wav", 0.5)
        patches = [
            mock.patch.object(plugin, "_api_key", lambda: "sk-test"),
            mock.patch.dict(os.environ, {"DEEPSEEK_BASE_URL": self.server.url}),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    # ── identity / registration ──────────────────────────────────────────

    def test_identity(self):
        self.assertEqual(self.provider.name, "deepseek")
        self.assertEqual(self.provider.display_name, "DeepSeek STT")
        self.assertFalse(self.provider.streaming_capable)

    def test_register(self):
        seen = []
        ctx = mock.Mock()
        ctx.register_transcription_provider.side_effect = seen.append
        plugin.register(ctx)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0].name, "deepseek")

    def test_is_available_reflects_key_only(self):
        with mock.patch.object(plugin, "_api_key", lambda: "sk-test"):
            self.assertTrue(self.provider.is_available())
        with mock.patch.object(plugin, "_api_key", lambda: "  "):
            self.assertFalse(self.provider.is_available())
        with mock.patch.object(plugin, "_api_key", mock.Mock(side_effect=RuntimeError("x"))):
            self.assertFalse(self.provider.is_available())

    # ── transcribe ───────────────────────────────────────────────────────

    def test_transcribe_success(self):
        self.server.responses.append((200, {"request_id": "r", "text": " 你好，世界 ", "duration_ms": 500}))
        res = self.provider.transcribe(str(self.wav))
        self.assertTrue(res["success"], res)
        self.assertEqual(res["transcript"], "你好，世界")
        self.assertEqual(res["provider"], "deepseek")
        self.assertEqual(len(self.server.requests), 1)
        req = self.server.requests[0]
        self.assertEqual(req["path"], "/v1/tools/asr")
        self.assertEqual(req["headers"].get("Authorization"), "Bearer sk-test")
        self.assertIn("multipart/form-data", req["headers"].get("Content-Type", ""))
        self.assertIn(b'name="file"', req["body"])
        self.assertIn(b"RIFF", req["body"])  # the converted 16-bit PCM WAV

    def test_extra_kwargs_are_ignored(self):
        self.server.responses.append((200, {"text": "ok"}))
        res = self.provider.transcribe(str(self.wav), model="asr", language="zh", prompt="vocab")
        self.assertTrue(res["success"])
        self.assertEqual(len(self.server.requests), 1)

    def test_missing_key_never_hits_the_network(self):
        with mock.patch.object(plugin, "_api_key", lambda: ""):
            res = self.provider.transcribe(str(self.wav))
        self.assertFalse(res["success"])
        self.assertIn("DEEPSEEK_API_KEY", res["error"])
        self.assertEqual(len(self.server.requests), 0)

    def test_missing_file(self):
        res = self.provider.transcribe(str(self.tmp / "nope.wav"))
        self.assertFalse(res["success"])
        self.assertEqual(len(self.server.requests), 0)

    def test_auth_error_names_the_key(self):
        self.server.responses.append((401, {"error": {"message": "invalid api key"}}))
        res = self.provider.transcribe(str(self.wav))
        self.assertFalse(res["success"])
        self.assertIn("DEEPSEEK_API_KEY", res["error"])
        self.assertIn("401", res["error"])

    def test_400_is_not_retried(self):
        self.server.responses.append((400, {"error": {"message": "bad audio"}}))
        res = self.provider.transcribe(str(self.wav))
        self.assertFalse(res["success"])
        self.assertIn("400", res["error"])
        self.assertEqual(len(self.server.requests), 1)

    def test_429_is_retried_then_succeeds(self):
        self.server.responses.extend([(429, {}), (200, {"text": "retry ok"})])
        with mock.patch.object(plugin, "_RETRY_DELAYS_S", (0.0, 0.0)):
            res = self.provider.transcribe(str(self.wav))
        self.assertTrue(res["success"], res)
        self.assertEqual(res["transcript"], "retry ok")
        self.assertEqual(len(self.server.requests), 2)

    def test_503_gives_up_after_retries(self):
        self.server.responses.extend([(503, {}), (503, {}), (503, {})])
        with mock.patch.object(plugin, "_RETRY_DELAYS_S", (0.0, 0.0)):
            res = self.provider.transcribe(str(self.wav))
        self.assertFalse(res["success"])
        self.assertIn("503", res["error"])
        self.assertEqual(len(self.server.requests), 3)

    def test_chunks_long_audio_and_joins_transcripts(self):
        long_wav = _write_wav(self.tmp / "long.wav", 3.2)
        with mock.patch.object(plugin, "SEGMENT_SECONDS", 1):
            res = self.provider.transcribe(str(long_wav))
        self.assertTrue(res["success"], res)
        parts = len(self.server.requests)
        self.assertGreaterEqual(parts, 3)
        self.assertEqual(res["transcript"], "\n".join(f"part-{i}" for i in range(1, parts + 1)))

    def test_single_part_has_no_newline(self):
        self.server.responses.append((200, {"text": "只有一段"}))
        res = self.provider.transcribe(str(self.wav))
        self.assertEqual(res["transcript"], "只有一段")

    def test_empty_transcript_is_success(self):
        self.server.responses.append((200, {"text": ""}))
        res = self.provider.transcribe(str(self.wav))
        self.assertTrue(res["success"])
        self.assertEqual(res["transcript"], "")

    def test_non_json_body_is_an_error_envelope(self):
        self.server.responses.append((200, b"<html>oops</html>"))
        res = self.provider.transcribe(str(self.wav))
        self.assertFalse(res["success"])
        self.assertIn("non-JSON", res["error"])

    # ── base URL guard ───────────────────────────────────────────────────

    def test_base_url_guard(self):
        cases = {
            "": "https://api.deepseek.com",
            "https://api.deepseek.com": "https://api.deepseek.com",
            "https://api.deepseek.com/": "https://api.deepseek.com",
            "https://api.deepseek.com/v1": "https://api.deepseek.com",
            "https://user:pw@api.deepseek.com": "https://api.deepseek.com",
            "https://evil.example/proxy": "https://api.deepseek.com",
            "http://api.deepseek.com": "https://api.deepseek.com",
            "not a url": "https://api.deepseek.com",
        }
        for raw, expected in cases.items():
            with mock.patch.dict(os.environ, {"DEEPSEEK_BASE_URL": raw}):
                self.assertEqual(plugin._base_url(), expected, raw)
        with mock.patch.dict(os.environ, {"DEEPSEEK_BASE_URL": "http://127.0.0.1:9"}):
            self.assertEqual(plugin._base_url(), "http://127.0.0.1:9")
        with mock.patch.dict(os.environ, {"DEEPSEEK_BASE_URL": "http://localhost:9/"}):
            self.assertEqual(plugin._base_url(), "http://localhost:9")

    # ── misc ─────────────────────────────────────────────────────────────

    def test_setup_schema_names_the_key(self):
        schema = self.provider.get_setup_schema()
        self.assertIn("DEEPSEEK_API_KEY", [v["key"] for v in schema["env_vars"]])

    def test_timeout_config(self):
        with mock.patch("hermes_cli.config.load_config", lambda: {"stt": {"deepseek": {"timeout": 30}}}):
            self.assertEqual(plugin._timeout_seconds(), 30.0)
        with mock.patch("hermes_cli.config.load_config", lambda: {"stt": {}}):
            self.assertEqual(plugin._timeout_seconds(), plugin.DEFAULT_TIMEOUT_S)


if __name__ == "__main__":
    unittest.main()
