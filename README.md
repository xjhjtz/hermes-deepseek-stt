# hermes-deepseek-stt

DeepSeek Speech-to-Text as a [Hermes Agent](https://hermes-agent.nousresearch.com/docs) voice provider.

Registers the `deepseek` STT provider, so voice messages, dictation and the desktop voice chat
transcribe through DeepSeek's ASR API — `POST https://api.deepseek.com/v1/tools/asr`
([docs](https://api-docs.deepseek.com/zh-cn/guides/asr/)). One file, no dependencies beyond what
Hermes already ships, plus `ffmpeg`.

> 中文简介：把 DeepSeek 的语音识别接口（`/v1/tools/asr`）接成 Hermes 的 `deepseek` STT 提供者。
> 任意 ffmpeg 能解码的音频会先在本地转成 16 kHz 单声道 16-bit PCM WAV，按 110 秒切片后逐段上传、
> 再把结果拼起来。需要 `DEEPSEEK_API_KEY` 和 PATH 里的 ffmpeg。免费/收费以 DeepSeek 官方为准。

## At a glance

| | |
|---|---|
| Plugin name | `deepseek-stt` |
| Registered provider | `deepseek` — the value `stt.provider` holds |
| Kind | `backend` — registers one transcription provider: no tools, no hooks |
| Dependencies | stdlib, the `httpx` Hermes ships, and `ffmpeg` on PATH |
| Vendor API | `POST https://api.deepseek.com/v1/tools/asr` (multipart, one audio file per request) |
| Licence | MIT — community plugin, not affiliated with DeepSeek |

## Install

```bash
hermes plugins install xjhjtz/hermes-deepseek-stt --enable
hermes config set stt.provider deepseek
# DEEPSEEK_API_KEY in ~/.hermes/.env (or the profile's .env) — see the manifest's requires_env
```

Restart the gateway once if it was already running without the plugin. Confirm with
`hermes plugins list` and `hermes tools` (the Speech-to-Text picker lists **DeepSeek STT**).

## What it does

DeepSeek's ASR endpoint takes **one complete file per request**: 16-bit PCM WAV or Ogg Opus,
16-bit PCM at 8–48 kHz, at most **120 seconds** and **8 MiB**. There is no streaming, no model
selector and no language parameter — the language is detected from the audio.

So `transcribe()`:

1. converts the input to 16 kHz mono 16-bit PCM WAV with ffmpeg;
2. segments it into `<=110 s` parts (`ffmpeg -f segment`), each well under the 8 MiB cap;
3. POSTs each part as multipart `file=…` with `Authorization: Bearer <key>`;
4. joins the per-part `text` with newlines (a single part is returned as-is).

The transcript uses the vendor's own punctuation. If a clip is silent and the vendor returns an
empty `text`, the call still succeeds with an empty transcript.

## Limits and billing

| | |
|---|---|
| Per request | 120 s / 8 MiB — handled automatically by segmenting at 110 s |
| Concurrency | 50 requests in flight per account (HTTP 429 beyond) |
| Price | 0.78 CNY per hour of audio at list, 0.39 CNY at the current limited-time price; per second, one-second minimum |
| Not supported | live partial transcripts (`stt.streaming`), custom vocabulary/prompt, language forcing, choosing a model |

`language`, `model` and `prompt` are accepted by `transcribe()` and ignored — the API has no such
parameters, and guessing otherwise would only send a request that can't honour them.

## Configuration

```yaml
stt:
  provider: deepseek
  deepseek:
    timeout: 120        # per-request HTTP timeout in seconds (default 120)
```

`DEEPSEEK_BASE_URL` is honoured only as the exact `https://api.deepseek.com` origin or a loopback
address (`http://127.0.0.1:<port>`), so a test can point the plugin at a mock server without a
bearer key ever being redirectable elsewhere. Anything else is refused with a warning.

The key is read through Hermes' profile-scoped helper (`get_provider_env`), never from
`config.yaml`. `is_available()` is the key alone — no network call, no raise.

## Error mapping

| Status | Meaning |
|---|---|
| 400 | audio rejected (format / size / missing `file` field) — not retried |
| 401 / 403 | authentication failed — the message names `DEEPSEEK_API_KEY` and where to get it |
| 402 | insufficient balance |
| 408 | upload did not finish in time |
| 413 | file above 8 MiB |
| 429 | more than 50 concurrent requests — retried twice (1 s, 2 s), then reported |
| 503 | vendor busy — retried twice, then reported |
| 504 | recognition timed out — reported, not re-sent |

Any failure comes back as Hermes' standard error envelope
(`{"success": false, "transcript": "", "provider": "deepseek", "error": "…"}`); `transcribe()`
never raises.

## Tests

Offline by construction — a loopback HTTP server stands in for the vendor and `DEEPSEEK_BASE_URL`
points the plugin at it. No key is needed and nothing is billed. Needs `ffmpeg` on PATH and the
Hermes checkout importable (for the provider ABC):

```bash
PYTHONPATH=/path/to/hermes-agent python -m unittest discover -s tests
```

18 tests cover registration, `is_available()`, multipart request shape, chunking and transcript
joining, retry/status mapping, the base-URL guard and the empty-transcript / non-JSON paths.

## Layout

```
__init__.py         the whole plugin: DeepSeekSTT(TranscriptionProvider) + register(ctx)
plugin.yaml         manifest (name, kind, requires_env, requires_hermes)
tests/              offline unit tests
LICENSE             MIT
```
