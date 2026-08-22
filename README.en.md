# voice2text

**A Telegram bot in Rust: send a voice message, get text back.**

Transcription runs locally via [whisper.cpp](https://github.com/ggerganov/whisper.cpp)
through the [whisper-rs](https://github.com/tazz4843/whisper-rs) bindings. The network
is only used for the Telegram API — your audio never reaches a third-party service.

Runs on Linux, macOS and Windows. CPU out of the box, GPU behind a single build flag.

> **Note:** the bot talks to users in Russian (greetings, status messages, the `/lang`
> keyboard). Transcription itself is multilingual — Whisper handles ~100 languages.

*[Русский README](README.md)*

---

## Features

- **Formats:** voice messages, audio (mp3, m4a, ogg…), music, video notes, audio documents.
  Documents are filtered by mime type, so archives and images are never downloaded.
- **Languages:** picked with `/lang` buttons, remembered per chat and persisted to disk.
  Separate defaults for private chats (`WHISPER_LANGUAGE`) and groups (`GROUP_LANGUAGE`).
- **Allowlist** of Telegram user ids (`ALLOWED_USER_IDS`).
- **Queue:** heavy jobs run one at a time (`WHISPER_CONCURRENCY`); the rest wait with a
  "queued" status, so the bot stays responsive.
- **Long transcripts** are split across messages within Telegram's limit
  (4096 UTF-16 units), including text with no spaces — Chinese, Japanese.
- **Hallucination guard** for silence and empty files.
- **Optional duration cap** (`WHISPER_MAX_AUDIO_SECS`).

## How it works

```
Telegram ──▶ download file into STORAGE_DIR (20 MB — Bot API limit)
         ──▶ ffmpeg: any format → 16 kHz mono f32 PCM
         ──▶ checks: silent? too long?
         ──▶ queue (semaphore) ──▶ whisper.cpp (GPU or CPU, blocking thread)
         ──▶ reply with text (split across messages if long)
```

Per-chat language choices live in a text file (`PREFS_PATH`), one line per chat:
`chat_id<TAB>language_code` (empty code = auto-detect). Writes are atomic — temp file
plus rename — so a crash mid-write cannot lose the settings.

---

## Requirements

| | Linux | macOS | Windows |
|---|---|---|---|
| Rust (stable) | [rustup](https://rustup.rs) | [rustup](https://rustup.rs) | [rustup](https://rustup.rs) |
| C/C++ toolchain | `gcc`/`clang` | Xcode CLT: `xcode-select --install` | [Build Tools for VS](https://visualstudio.microsoft.com/downloads/) → "Desktop development with C++" |
| CMake | `cmake` package | `brew install cmake` | bundled with Build Tools, or [cmake.org](https://cmake.org/download/) |
| ffmpeg | `ffmpeg` package | `brew install ffmpeg` | `winget install Gyan.FFmpeg` |

`ffmpeg` must be on `PATH` — the bot shells out to it. Verify with `ffmpeg -version`.

## Setup

Clone the repository and change into its directory, then follow your OS.

### Linux / macOS

```bash
# 1. Whisper model → ./models
./download-model.sh small

# 2. Configuration
cp .env.example .env
$EDITOR .env          # set TELOXIDE_TOKEN from @BotFather

# 3. Build
cargo build --release
```

### Windows (PowerShell)

```powershell
# 1. Whisper model → .\models
.\download-model.ps1 small

# 2. Configuration
Copy-Item .env.example .env
notepad .env          # set TELOXIDE_TOKEN from @BotFather

# 3. Build
cargo build --release
```

> If PowerShell blocks the script on execution policy, run it as
> `powershell -ExecutionPolicy Bypass -File .\download-model.ps1 small`

Both scripts download to a temp file and rename only on success, so an interrupted
download never leaves a corrupt "ready" model. An already-downloaded model is left alone.

### Models

`./download-model.sh <model>` (or `.\download-model.ps1 <model>`):

| Model | Size | Notes |
|---|---|---|
| `tiny`, `base` | 75–140 MB | fast, mediocre quality |
| `small` | ~460 MB | sensible minimum, the default |
| `medium` | ~1.5 GB | noticeably better, noticeably slower |
| `large-v3` | ~3 GB | best quality |
| `large-v3-turbo` | ~1.6 GB | close to large-v3, much faster |
| `large-v3-turbo-q8_0` | ~870 MB | quantized turbo — good balance on a GPU |

Full file list: [huggingface.co/ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp/tree/main).
Point `WHISPER_MODEL_PATH` at whatever you downloaded.

## Running

```bash
cargo run --release
# or directly:
#   Linux/macOS: ./target/release/voice2text
#   Windows:     .\target\release\voice2text.exe
```

---

## GPU acceleration

The default build is **CPU-only**, so it compiles anywhere without a CUDA/Vulkan/Metal
SDK. GPU support is a build-time feature:

| Feature | Target | Needs |
|---|---|---|
| `cuda` | NVIDIA | CUDA Toolkit (`nvcc` on `PATH`) |
| `vulkan` | most GPUs | Vulkan SDK |
| `metal` | Apple Silicon | Xcode CLT |
| `hipblas` | AMD | ROCm |
| `openblas` | faster CPU math | OpenBLAS |

```bash
cargo build --release --features cuda
```

If the build cannot find CUDA, point at your CUDA Toolkit installation explicitly —
on Linux that is usually `/usr/local/cuda`:

```bash
CUDA_PATH=/usr/local/cuda PATH="/usr/local/cuda/bin:$PATH" cargo build --release --features cuda
```

To confirm the GPU is actually in use, look for `Бэкенд: CUDA` in the startup log
plus whisper.cpp's own `found 1 CUDA devices: ...`. To fall back to CPU without
rebuilding, set `WHISPER_USE_GPU=false`.

---

## Configuration (`.env`)

| Variable | Purpose | Default |
|---|---|---|
| `TELOXIDE_TOKEN` | bot token from [@BotFather](https://t.me/BotFather) — **required** | — |
| `WHISPER_MODEL_PATH` | path to the GGML model | `models/ggml-small.bin` |
| `WHISPER_USE_GPU` | run on GPU (`true`/`false`) | `true` if built with a GPU feature |
| `WHISPER_LANGUAGE` | default language in private chats (`ru`, `en`…), empty = auto | empty |
| `GROUP_LANGUAGE` | default language in groups | = `WHISPER_LANGUAGE` |
| `STORAGE_DIR` | where incoming audio is saved | `recordings` |
| `PREFS_PATH` | per-chat language file | `lang_prefs.txt` |
| `ALLOWED_USER_IDS` | comma-separated user id allowlist, empty = everyone | empty |
| `WHISPER_CONCURRENCY` | concurrent transcriptions | `1` |
| `WHISPER_MAX_AUDIO_SECS` | duration cap in seconds, `0` = unlimited | unlimited |
| `RUST_LOG` | log level | `info` |

Invalid values (a typo in `ALLOWED_USER_IDS`, a non-numeric `WHISPER_CONCURRENCY`) fail
at startup instead of being silently ignored.

whisper.cpp's own logging is chatty; quiet just that with
`RUST_LOG=info,whisper_rs=warn`.

## Bot commands

- `/start` — greeting and a short help text
- `/lang` (or `/language`) — pick the transcription language (inline buttons)

Commands are registered in the Telegram menu at startup and also work in an
audio file's caption.

## Groups

For the bot to see ordinary voice messages in a group — not just commands — disable
privacy mode in [@BotFather](https://t.me/BotFather): `/setprivacy` → pick the bot →
**Disable**.

Groups use `GROUP_LANGUAGE` (falling back to `WHISPER_LANGUAGE`) until someone picks
another language with `/lang` in that group.

With an allowlist enabled the bot silently ignores other people in groups and replies
"no access" in private chats.

---

## Tests

```bash
cargo test
```

Covers the pure functions: long-text splitting (`split_text` — UTF-16 counting,
space-less text, emoji), per-chat language persistence, `.env` boolean parsing,
and file-extension sanitizing.

## Troubleshooting

| Symptom | Where to look |
|---|---|
| `не удалось запустить ffmpeg` | ffmpeg missing or not on `PATH` — check `ffmpeg -version` |
| `ffmpeg не смог декодировать файл` | the error and log carry ffmpeg's stderr tail; usually not audio, or a corrupt file |
| `Модель не найдена` | download a model, or fix `WHISPER_MODEL_PATH` |
| `Бэкенд: CPU` but you wanted GPU | rebuild with `--features cuda` (or `vulkan`/`metal`/`hipblas`) |
| Bot silent in a group | `/setprivacy` → Disable in @BotFather; check the allowlist |
| Whisper says "Thank you." on silence | shouldn't happen — there's a peak-amplitude check and `suppress_nst`; open an issue if it recurs |
| Build error about `cmake`/compiler | missing C++ toolchain — see the requirements table |

## Limitations

- The Telegram Bot API serves files **up to 20 MB**; larger recordings can't be fetched.
- Incoming audio accumulates in `STORAGE_DIR` and is **never cleaned up automatically**.
- Language preferences live in a flat file — fine for a single instance, not for several.
