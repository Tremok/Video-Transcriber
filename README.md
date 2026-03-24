# Video Transcriber

Command-line tool that processes local videos and automatically generates transcription, summary, and insights using 100% local and free AI.

***

## What does it generate for each video?

* **Full transcription** with speaker labels and timestamps → `_transcription.txt`
* **Summary** of the main ideas (maximum 5 sentences) → `_resumen.txt`
* **Insights and key points** numbered (maximum 10 points) → `_insights.txt`

All processing happens locally. No internet required after the first run, no data sent to external servers, and no usage cost.

***

## How does it work?

The program runs a 4-stage pipeline in sequence:

1. **Audio extraction** — ffmpeg converts the video to mono 16kHz WAV
2. **Audio enhancement** — noisereduce removes noise + volume normalization
3. **Speaker identification + Transcription** — pyannote detects who is speaking at each moment, then Whisper transcribes the audio with GPU and saves a speaker-labeled result to disk
4. **Analysis** — Ollama (llama3.1) reads the transcription and generates the summary and insights in parallel

Results are saved in three separate `.txt` files in the same folder as the original video.

***

## System Requirements

### Operating System

* Windows 10 / 11 (64-bit)

### Hardware

* NVIDIA GPU with updated drivers (recommended)
* CUDA Toolkit installed
* Minimum 8 GB RAM
* \~12 GB of free disk space (models + dependencies)

### Software

* Python 3.11 (installed with "Add to PATH" enabled)
* Ollama installed from <https://ollama.com>

***

## Step-by-Step Installation

### Step 1 — Verify Python 3.11

```Shell
py -3.11 --version
```

Should display: `Python 3.11.x`

### Step 2 — Install PyTorch with CUDA support

```Shell
py -3.11 -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Verify the GPU was detected:

```Shell
py -3.11 -c "import torch; print(torch.cuda.is_available())"
```

Should print: `True`

### Step 3 — Install script dependencies

```Shell
py -3.11 -m pip install openai-whisper imageio[ffmpeg] noisereduce soundfile ollama pyannote.audio
```

### Step 4 — Set up Hugging Face for speaker diarization

The speaker diarization model is hosted on Hugging Face. You only need to do this once — after the model downloads it runs fully offline.

**4.1 — Create a free account** at <https://huggingface.co/join>

**4.2 — Accept the model terms**

Go to <https://huggingface.co/pyannote/speaker-diarization-3.1> and click **"Agree and access repository"**.

Also accept the terms for the segmentation model at <https://huggingface.co/pyannote/segmentation-3.0>.

**4.3 — Generate an access token**

Go to <https://huggingface.co/settings/tokens>, click **"New token"**, give it any name, select **"Read"** role, and click **"Generate"**.

**4.4 — Run the script once**

On the first run the script will prompt you to paste the token. It saves it locally to `.hf_token` (gitignored) and never asks again.

> The token is only used on the first run to download the model (\~1 GB cached in `C:\Users\<you>\.cache\huggingface\`). After that it is never used again.

### Step 5 — Install Ollama

Download the installer from <https://ollama.com> and run it normally. Then download the model:

```Shell
ollama pull llama3.1
```

> This downloads \~4.9 GB. To save the model to a custom path, set the `OLLAMA_MODELS` environment variable in Control Panel → User environment variables, then restart Ollama from the system tray.

***

## Python Dependencies

| Package                            | Purpose                                    |
| ---------------------------------- | ------------------------------------------ |
| `openai-whisper`                   | Audio-to-text transcription engine         |
| `imageio[ffmpeg]`                  | Downloads and provides the ffmpeg binary   |
| `noisereduce`                      | Audio noise reduction                      |
| `soundfile`                        | Audio file reading and writing             |
| `ollama`                           | Python client for the Ollama server        |
| `pyannote.audio`                   | Speaker diarization (who is speaking when) |
| `torch / torchvision / torchaudio` | PyTorch with CUDA support for NVIDIA GPU   |

***

## Usage

```Shell
py -3.11 transcriber.py "D:\path\to\your_video.mp4"
```

**Supported formats:** any format compatible with ffmpeg: `.mp4`, `.mkv`, `.avi`, `.mov`, `.webm`, `.flv`, among others.

**Output files:** automatically generated in the same folder as the video:

```text
D:\Videos\lecture.mp4  →  D:\Videos\lecture_transcription.txt
                           D:\Videos\lecture_resumen.txt
                           D:\Videos\lecture_insights.txt
```

> **Note:** The first run downloads the Whisper Medium model (\~1.5 GB) and the pyannote diarization model (\~1 GB) automatically. Subsequent runs are fully offline and faster because both models are cached on disk.

***

## Input Validation

Before starting the pipeline the script validates the input and exits early with a clear message if something is wrong:

| Condition                     | Output                                                                                               |
| ----------------------------- | ---------------------------------------------------------------------------------------------------- |
| File not found                | `[ERROR] File not found: ...`                                                                        |
| Corrupted or unreadable video | `[SKIP] Video file is corrupted or invalid.`                                                         |
| Video has no audio track      | `[SKIP] Video has no audio track — nothing to transcribe.`                                           |
| No voices detected in audio   | `[ERROR] No voices detected in audio — the video may contain only music, sound effects, or silence.` |
| Whisper produces no text      | `[ERROR] Whisper produced no text — audio may be only music or noise with no recognizable speech.`   |
| GPU out of memory             | `[ERROR] Not enough GPU memory for model '...'. Try changing WHISPER_MODEL to 'small' or 'base'.`    |
| Ollama service not running    | `[ERROR] Could not connect to Ollama. Is the service running?`                                       |

`[SKIP]` exits with code 0 (expected, nothing to do). `[ERROR]` exits with code 1 (unexpected failure).

***

## Common Issues

### FileNotFoundError: ffmpeg not found

```Shell
py -3.11 -m pip install imageio[ffmpeg] --upgrade
```

### torch.cuda.is\_available() returns False

* Verify that NVIDIA drivers are up to date
* Verify that CUDA Toolkit is installed
* Make sure the `cu121` version in the pip command matches your CUDA version

### Ollama not responding

Verify that the Ollama service is running. Look for it in the system tray (bottom-right corner). If it's not active, open it from the start menu.

### Strange characters in the output file

Open the `.txt` with an editor that supports UTF-8 such as VS Code or Notepad++.

***

## Code Structure

| Function                | Description                                                                                               |
| ----------------------- | --------------------------------------------------------------------------------------------------------- |
| `_patched_load_audio()` | Replaces Whisper's internal function to use the ffmpeg from imageio                                       |
| `_probe_video()`        | Validates the video is readable and has an audio stream before starting the pipeline                      |
| `_call_ollama()`        | Sends a prompt to the configured Ollama model and returns the response text                               |
| `extract_audio()`       | Extracts audio from the video and saves it as a temporary WAV file                                        |
| `enhance_audio()`       | Applies noise reduction and volume normalization                                                          |
| `diarize_audio()`       | Runs pyannote on GPU to detect speaker segments with timestamps                                           |
| `_assign_speakers()`    | Matches pyannote speaker timestamps to Whisper segments by overlap                                        |
| `_format_transcript()`  | Groups consecutive same-speaker segments into labeled blocks                                              |
| `transcribe()`          | Loads Whisper, transcribes with GPU, merges diarization, saves `_transcription.txt`                       |
| `analyze_with_ollama()` | Reads the transcription from disk and calls the Ollama model in parallel to generate summary and insights |
| `save_results()`        | Writes `_resumen.txt` and `_insights.txt`                                                                 |
| `main()`                | Entry point: validates arguments, coordinates the pipeline, cleans up temp files                          |

***

## Customization

All configurable values are defined as constants near the top of [transcriber.py](transcriber.py):

```Python
FFMPEG_EXE       = imageio_ffmpeg.get_ffmpeg_exe()
WHISPER_MODEL    = "medium"
WHISPER_LANGUAGE = None   # None = auto-detect, or set to "es", "en", "fr", etc.
OLLAMA_MODEL     = "llama3.1"
```

### Change the Whisper model

Set `WHISPER_MODEL` at the top of the file:

```Python
WHISPER_MODEL = "medium"  # change to: tiny, base, small, large
```

| Model    | Size   | Speed    | Accuracy  |
| -------- | ------ | -------- | --------- |
| `tiny`   | 39 MB  | Fastest  | Low       |
| `base`   | 74 MB  | Fast     | Fair      |
| `small`  | 244 MB | Moderate | Good      |
| `medium` | 769 MB | Slow     | Very good |
| `large`  | 1.5 GB | Slowest  | Best      |

### Change the transcription language

Set `WHISPER_LANGUAGE` at the top of the file:

```Python
WHISPER_LANGUAGE = None   # None = auto-detect, or set to "es", "en", "fr", etc.
```

Replace `None` with a language code to force a specific language:

| Code   | Language   | Code   | Language |
| ------ | ---------- | ------ | -------- |
| `"es"` | Spanish    | `"fr"` | French   |
| `"en"` | English    | `"de"` | German   |
| `"pt"` | Portuguese | `"it"` | Italian  |
| `"zh"` | Chinese    | `"ja"` | Japanese |

> Set `WHISPER_LANGUAGE = None` to let Whisper auto-detect the language of each video automatically (slightly slower but works for any language).

### Change the Ollama model

Set `OLLAMA_MODEL` at the top of the file:

```Python
OLLAMA_MODEL = "llama3.1"
```

Replace `"llama3.1"` with any model you have pulled locally. Some alternatives:

```Shell
ollama pull mistral       # ~4.1 GB, fast
ollama pull llama3.2      # ~2.0 GB, smaller/faster
ollama pull llama3.1:70b  # ~40 GB, highest quality (requires high-end GPU)
```

***

## Additional Notes

* For greater accuracy you can change `WHISPER_MODEL` to `"large"` at the top of the file, though it will be slower.
* For other languages set `WHISPER_LANGUAGE` to the desired code (e.g. `"en"`, `"fr"`) or `None` for auto-detect.
* Temporary audio files are automatically deleted when finished.
* The `_transcription.txt` file is **not** deleted when finished — it is one of the three permanent output files.
* If the process is interrupted midway, temporary audio files remain in the video folder and are reused on the next run to save time.

