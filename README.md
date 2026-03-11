# Video Transcriber

Command-line tool that processes local videos and automatically generates transcription, summary, and insights using 100% local and free AI.

---

## What does it generate for each video?

- **Full transcription** of the audio in Spanish → `_transcription.txt`
- **Summary** of the main ideas (maximum 5 sentences) → `_resumen.txt`
- **Insights and key points** numbered (maximum 10 points) → `_insights.txt`

All processing happens locally. No internet required, no data sent to external servers, and no usage cost.

---

## How does it work?

The program runs a 4-stage pipeline in sequence:

1. **Audio extraction** — ffmpeg converts the video to mono 16kHz WAV
2. **Audio enhancement** — noisereduce removes noise + volume normalization
3. **Transcription** — Whisper Medium processes the audio using the GPU (CUDA) and saves the result to disk
4. **Analysis** — Ollama (llama3.1) reads the transcription and generates the summary and insights in parallel

Results are saved in three separate `.txt` files in the same folder as the original video.

---

## System Requirements

### Operating System

- Windows 10 / 11 (64-bit)

### Hardware

- NVIDIA GPU with updated drivers (recommended)
- CUDA Toolkit installed
- Minimum 8 GB RAM
- ~10 GB of free disk space (models + dependencies)

### Software

- Python 3.11 (installed with "Add to PATH" enabled)
- Ollama installed from <https://ollama.com>

---

## Step-by-Step Installation

### Step 1 — Verify Python 3.11

```bash
py -3.11 --version
```

Should display: `Python 3.11.x`

### Step 2 — Install PyTorch with CUDA support

```bash
py -3.11 -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Verify the GPU was detected:

```bash
py -3.11 -c "import torch; print(torch.cuda.is_available())"
```

Should print: `True`

### Step 3 — Install script dependencies

```bash
py -3.11 -m pip install openai-whisper imageio[ffmpeg] noisereduce soundfile ollama
```

### Step 4 — Install Ollama

Download the installer from <https://ollama.com> and run it normally. Then download the model:

```bash
ollama pull llama3.1
```

> This downloads ~4.9 GB. To save the model to a custom path, set the `OLLAMA_MODELS` environment variable in Control Panel → User environment variables, then restart Ollama from the system tray.

---

## Python Dependencies

| Package | Purpose |
| --- | --- |
| `openai-whisper` | Audio-to-text transcription engine |
| `imageio[ffmpeg]` | Downloads and provides the ffmpeg binary |
| `noisereduce` | Audio noise reduction |
| `soundfile` | Audio file reading and writing |
| `ollama` | Python client for the Ollama server |
| `torch / torchvision / torchaudio` | PyTorch with CUDA support for NVIDIA GPU |

---

## Usage

```bash
py -3.11 transcriber.py "D:\path\to\your_video.mp4"
```

**Supported formats:** any format compatible with ffmpeg: `.mp4`, `.mkv`, `.avi`, `.mov`, `.webm`, `.flv`, among others.

**Output files:** automatically generated in the same folder as the video:

```text
D:\Videos\lecture.mp4  →  D:\Videos\lecture_transcription.txt
                           D:\Videos\lecture_resumen.txt
                           D:\Videos\lecture_insights.txt
```

> **Note:** The first run downloads the Whisper Medium model (~1.5 GB) automatically. Subsequent runs are faster because the model is cached on disk.

---

## Common Issues

### FileNotFoundError: ffmpeg not found

```bash
py -3.11 -m pip install imageio[ffmpeg] --upgrade
```

### torch.cuda.is_available() returns False

- Verify that NVIDIA drivers are up to date
- Verify that CUDA Toolkit is installed
- Make sure the `cu121` version in the pip command matches your CUDA version

### Ollama not responding

Verify that the Ollama service is running. Look for it in the system tray (bottom-right corner). If it's not active, open it from the start menu.

### Strange characters in the output file

Open the `.txt` with an editor that supports UTF-8 such as VS Code or Notepad++.

---

## Code Structure

| Function | Description |
| --- | --- |
| `_patched_load_audio()` | Replaces Whisper's internal function to use the ffmpeg from imageio |
| `_call_ollama()` | Sends a prompt to the configured Ollama model and returns the response text |
| `extract_audio()` | Extracts audio from the video and saves it as a temporary WAV file |
| `enhance_audio()` | Applies noise reduction and volume normalization |
| `transcribe()` | Loads Whisper, transcribes the audio with GPU and saves `_transcription.txt` |
| `analyze_with_ollama()` | Reads the transcription from disk and calls the Ollama model in parallel to generate summary and insights |
| `save_results()` | Writes `_resumen.txt` and `_insights.txt` |
| `main()` | Entry point: validates arguments, coordinates the pipeline, cleans up temp files |

---

## Customization

All configurable values are defined as constants near the top of [transcriber.py](transcriber.py):

```python
FFMPEG_EXE   = imageio_ffmpeg.get_ffmpeg_exe()
WHISPER_MODEL = "medium"
OLLAMA_MODEL  = "llama3.1"
```

### Change the Whisper model

Set `WHISPER_MODEL` at the top of the file:

```python
WHISPER_MODEL = "medium"  # change to: tiny, base, small, large
```

| Model | Size | Speed | Accuracy |
| --- | --- | --- | --- |
| `tiny` | 39 MB | Fastest | Low |
| `base` | 74 MB | Fast | Fair |
| `small` | 244 MB | Moderate | Good |
| `medium` | 769 MB | Slow | Very good |
| `large` | 1.5 GB | Slowest | Best |

### Change the transcription language

In the `transcribe()` function:

```python
result = model.transcribe(audio_path, language="es", ...)
```

Replace `"es"` with any supported language code:

| Code | Language | Code | Language |
| --- | --- | --- | --- |
| `"es"` | Spanish | `"fr"` | French |
| `"en"` | English | `"de"` | German |
| `"pt"` | Portuguese | `"it"` | Italian |
| `"zh"` | Chinese | `"ja"` | Japanese |

> Set `language=None` to let Whisper auto-detect the language (slightly slower).

### Change the Ollama model

Set `OLLAMA_MODEL` at the top of the file:

```python
OLLAMA_MODEL = "llama3.1"
```

Replace `"llama3.1"` with any model you have pulled locally. Some alternatives:

```bash
ollama pull mistral       # ~4.1 GB, fast
ollama pull llama3.2      # ~2.0 GB, smaller/faster
ollama pull llama3.1:70b  # ~40 GB, highest quality (requires high-end GPU)
```

---

## Additional Notes

- For greater accuracy you can change `WHISPER_MODEL` to `"large"` at the top of the file, though it will be slower.
- For other languages change the `language` parameter in `model.transcribe()` inside the `transcribe()` function.
- Temporary audio files are automatically deleted when finished.
- The `_transcription.txt` file is **not** deleted when finished — it is one of the three permanent output files.
- If the process is interrupted midway, temporary audio files remain in the video folder and are reused on the next run to save time.
- If `_transcripcion.txt` already exists when starting, the script will ask if you want to overwrite it. Answering `n` cancels execution.
