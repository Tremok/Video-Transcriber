# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the Script

```Shell
py -3.11 transcriber.py "D:\path\to\your_video.mp4"
```

Requires Python 3.11 specifically. The Ollama service must be running in the system tray before execution.

## Architecture

Single-file pipeline in `transcriber.py` with 4 sequential stages:

1. **`extract_audio()`** — ffmpeg (via `imageio_ffmpeg`) extracts mono 16kHz WAV from any video format
2. **`enhance_audio()`** — `noisereduce` for spectral noise reduction, then ffmpeg highpass filter + loudnorm
3. **`diarize_audio()` + `transcribe()`** — pyannote detects speakers, Whisper transcribes with GPU, output saved as speaker-labeled `_transcription.txt`
4. **`analyze_with_ollama()`** — llama3.1 via local Ollama server generates summary (`_resumen.txt`) and insights (`_insights.txt`)

**Key design detail:** `_patched_load_audio()` monkey-patches `whisper.audio.load_audio` at import time to use the `imageio_ffmpeg` binary instead of a system ffmpeg (which may not exist on PATH).

**Speaker diarization:** `diarize_audio()` runs `pyannote/speaker-diarization-3.1` on GPU, then `_assign_speakers()` matches pyannote timestamps to Whisper segments by overlap. `_format_transcript()` groups consecutive segments from the same speaker into labeled blocks.

**Temp file caching:** If `_temp_audio_enhanced.wav` or `_temp_audio.wav` already exist next to the video, the script reuses them (skipping extraction/enhancement). This allows resuming interrupted runs.

**Output files** are written alongside the original video using the video's base filename as prefix.

## Key Configuration Points

All are top-level constants at the top of `transcriber.py`:

* **Whisper model** (`WHISPER_MODEL`): `"medium"` — change to `tiny/base/small/large`
* **Ollama model** (`OLLAMA_MODEL`): `"llama3.1"` — replace with any locally-pulled model
* **Hugging Face token** (`HF_TOKEN`): required to download the pyannote diarization model (one-time, free) — get one at https://huggingface.co/settings/tokens and accept model terms at https://huggingface.co/pyannote/speaker-diarization-3.1
* **Transcription language** (`transcribe()`, `language="es"`): change to any Whisper language code or `None` for auto-detect

## Dependencies

Install with:

```Shell
py -3.11 -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
py -3.11 -m pip install openai-whisper imageio[ffmpeg] noisereduce soundfile ollama pyannote.audio
```

Ollama must be installed separately and `llama3.1` pulled:

```Shell
ollama pull llama3.1
```

