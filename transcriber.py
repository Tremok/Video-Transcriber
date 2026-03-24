import sys
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import soundfile as sf
import noisereduce as nr
import imageio_ffmpeg
import whisper
import whisper.audio as _whisper_audio
import ollama

# Avoid UnicodeEncodeError on Windows terminals with emoji filenames
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

FFMPEG_EXE       = imageio_ffmpeg.get_ffmpeg_exe()
WHISPER_MODEL    = "medium"
WHISPER_LANGUAGE = None   # None = auto-detect, or set to "es", "en", "fr", etc.
OLLAMA_MODEL     = "llama3.1"

_HF_TOKEN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".hf_token")

def _load_hf_token() -> str:
    if os.path.exists(_HF_TOKEN_FILE):
        with open(_HF_TOKEN_FILE, encoding="utf-8") as fh:
            return fh.read().strip()
    print("Speaker identification requires a Hugging Face token (free).")
    print("Get yours at: https://huggingface.co/settings/tokens")
    token = input("Paste your token here: ").strip()
    if not token:
        print("Error: empty token.")
        sys.exit(1)
    with open(_HF_TOKEN_FILE, "w", encoding="utf-8") as fh:
        fh.write(token)
    print(f"      Token saved to {_HF_TOKEN_FILE} — will not be asked again.")
    return token

HF_TOKEN = _load_hf_token()

# Whisper calls "ffmpeg" by name; replace with the full path from imageio_ffmpeg
def _patched_load_audio(file, sr: int = 16000):
    cmd = [
        FFMPEG_EXE, "-nostdin", "-threads", "0", "-i", file,
        "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", str(sr), "-",
    ]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0

_whisper_audio.load_audio = _patched_load_audio

def _probe_video(video_path: str):
    """Verify the video is readable and has an audio stream before starting the pipeline."""
    result = subprocess.run(
        [FFMPEG_EXE, "-hide_banner", "-i", video_path],
        capture_output=True
    )
    info = result.stderr.decode("utf-8", errors="replace")

    if "Invalid data" in info or "moov atom not found" in info:
        raise ValueError("Video file is corrupted or invalid.")
    if "Duration" not in info and "Stream" not in info:
        raise ValueError("Could not read video file — it may be damaged or an unsupported format.")
    if "Audio:" not in info:
        raise ValueError("Video has no audio track — nothing to transcribe.")

def extract_audio(video_path: str, audio_path: str):
    print(f"[1/4] Extracting audio from: {video_path}")
    try:
        subprocess.run(
            [FFMPEG_EXE, "-y", "-i", video_path, "-ac", "1", "-ar", "16000", audio_path],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"ffmpeg failed to extract audio (code {e.returncode}). "
            "Check that the file is not corrupted and that the filename has no special characters."
        ) from e
    print("      Audio extracted successfully.")

def enhance_audio(audio_path: str) -> str:
    print("[2/4] Enhancing audio quality...")
    enhanced_path = audio_path.replace("_temp_audio.wav", "_temp_audio_enhanced.wav")
    nr_path = audio_path.replace("_temp_audio.wav", "_temp_audio_nr.wav")

    try:
        # Step A: spectral noise reduction
        print("      - Spectral noise reduction (noisereduce)...")
        data, rate = sf.read(audio_path)
        reduced = nr.reduce_noise(y=data, sr=rate, stationary=True, prop_decrease=0.5)
        sf.write(nr_path, reduced, rate)

        # Step B: ffmpeg filters — high-pass cut + normalization
        print("      - High-pass filter + volume normalization...")
        subprocess.run(
            [
                FFMPEG_EXE, "-y", "-i", nr_path,
                "-af", "highpass=f=80,loudnorm",
                "-ar", "16000", "-ac", "1",
                enhanced_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
    finally:
        try:
            os.remove(nr_path)
        except FileNotFoundError:
            pass

    print("      Audio enhanced successfully.")
    return enhanced_path

def diarize_audio(audio_path: str) -> list:
    import torch
    from pyannote.audio import Pipeline
    from huggingface_hub import login

    print("[3/4] Identifying speakers (pyannote)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    login(token=HF_TOKEN, add_to_git_credential=False)
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")
    pipeline.to(device)

    diarization = pipeline(audio_path)

    segments = [
        {"start": turn.start, "end": turn.end, "speaker": speaker}
        for turn, _, speaker in diarization.itertracks(yield_label=True)
    ]

    speaker_count = len({s["speaker"] for s in segments})
    if speaker_count == 0:
        raise ValueError("No voices detected in audio — the video may contain only music, sound effects, or silence.")
    print(f"      {speaker_count} speaker(s) detected.")
    return segments

def _assign_speakers(whisper_segments: list, diarization: list) -> list:
    labeled = []
    for seg in whisper_segments:
        seg_start, seg_end = seg["start"], seg["end"]
        best_speaker = "SPEAKER_00"
        best_overlap = 0.0
        for d in diarization:
            overlap = min(seg_end, d["end"]) - max(seg_start, d["start"])
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = d["speaker"]
        labeled.append({**seg, "speaker": best_speaker})
    return labeled

def _format_transcript(labeled_segments: list) -> str:
    speaker_map: dict = {}
    for seg in labeled_segments:
        s = seg["speaker"]
        if s not in speaker_map:
            speaker_map[s] = f"Speaker {len(speaker_map) + 1}"

    blocks = []
    current_speaker = None
    current_texts: list = []
    current_start = 0.0

    for seg in labeled_segments:
        speaker = speaker_map[seg["speaker"]]
        text = seg["text"].strip()
        if not text:
            continue
        if speaker != current_speaker:
            if current_speaker is not None:
                mm, ss = divmod(int(current_start), 60)
                blocks.append(f"[{current_speaker} — {mm:02d}:{ss:02d}]")
                blocks.append(" ".join(current_texts))
                blocks.append("")
            current_speaker = speaker
            current_texts = [text]
            current_start = seg["start"]
        else:
            current_texts.append(text)

    if current_speaker is not None:
        mm, ss = divmod(int(current_start), 60)
        blocks.append(f"[{current_speaker} — {mm:02d}:{ss:02d}]")
        blocks.append(" ".join(current_texts))

    return "\n".join(blocks)

def transcribe(audio_path: str, output_path: str, diarization: list) -> str:
    print("      Transcribing with Whisper (GPU)...")
    segments: list = []
    try:
        model = whisper.load_model(WHISPER_MODEL)
        result = model.transcribe(audio_path, language=WHISPER_LANGUAGE, fp16=True, verbose=False)
        segments = result["segments"]
        del model, result  # free GPU memory
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            raise RuntimeError(
                f"Not enough GPU memory for model '{WHISPER_MODEL}'. "
                "Try changing WHISPER_MODEL to 'small' or 'base' in the script."
            ) from e
        raise

    labeled = _assign_speakers(segments, diarization)
    text = _format_transcript(labeled)

    if not text.strip():
        raise ValueError("Whisper produced no text — audio may be only music or noise with no recognizable speech.")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")

    print(f"      Transcript saved to: {output_path}")
    return output_path

def _call_ollama(prompt: str) -> str:
    try:
        response = ollama.chat(model=OLLAMA_MODEL, messages=[{"role": "user", "content": prompt}])
        return response["message"]["content"]
    except Exception as e:  # ollama library does not expose a specific exception type
        raise RuntimeError(
            f"Could not connect to Ollama. Is the service running? "
            f"Make sure the model is installed: ollama pull {OLLAMA_MODEL}\n"
            f"Detail: {e}"
        ) from e

def analyze_with_ollama(transcription_path: str) -> dict:
    print(f"[4/4] Analyzing with Ollama ({OLLAMA_MODEL})...")

    with open(transcription_path, "r", encoding="utf-8") as f:
        transcription = f.read()

    prompt_summary = f"""Eres un asistente experto en análisis de contenido.
Dado el siguiente texto transcrito de un video, genera un RESUMEN claro y conciso en español.
El resumen debe capturar las ideas principales en máximo 5 oraciones.

TEXTO:
{transcription}

RESUMEN:"""

    prompt_insights = f"""Eres un asistente experto en análisis de contenido.
Dado el siguiente texto transcrito de un video, extrae los INSIGHTS y PUNTOS CLAVE más importantes en español.
Presenta los insights como una lista numerada, máximo 10 puntos, cada uno con una oración clara y accionable.

TEXTO:
{transcription}

INSIGHTS Y PUNTOS CLAVE:"""

    with ThreadPoolExecutor(max_workers=2) as executor:
        future_summary = executor.submit(_call_ollama, prompt_summary)
        future_insights = executor.submit(_call_ollama, prompt_insights)
        summary = future_summary.result()
        insights = future_insights.result()

    print("      Analysis complete.")
    return {"summary": summary, "insights": insights}

def save_results(video_path: str, analysis: dict):
    base = os.path.splitext(video_path)[0]

    summary_path = base + "_resumen.txt"
    insights_path = base + "_insights.txt"

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(analysis["summary"].strip() + "\n")

    with open(insights_path, "w", encoding="utf-8") as f:
        f.write(analysis["insights"].strip() + "\n")

    print(f"\n[OK] Summary saved to:  {summary_path}")
    print(f"[OK] Insights saved to: {insights_path}")

def main():
    if len(sys.argv) < 2:
        print("Usage: py -3.11 transcriber.py <video_path>")
        print("Example: py -3.11 transcriber.py C:\\Videos\\my_video.mp4")
        sys.exit(1)

    video_path = sys.argv[1]

    if not os.path.exists(video_path):
        print(f"[ERROR] File not found: {video_path}")
        sys.exit(1)

    try:
        _probe_video(video_path)
    except ValueError as e:
        print(f"[SKIP] {e}")
        sys.exit(0)

    base = os.path.splitext(video_path)[0]
    audio_path = base + "_temp_audio.wav"
    enhanced_path = base + "_temp_audio_enhanced.wav"

    try:
        if os.path.exists(enhanced_path):
            print(f"[1/4] Enhanced audio found, reusing: {enhanced_path}")
            transcribe_path = enhanced_path
        else:
            if os.path.exists(audio_path):
                print(f"[1/4] Temp audio found, reusing: {audio_path}")
            else:
                extract_audio(video_path, audio_path)
            transcribe_path = enhance_audio(audio_path)

        diarization = diarize_audio(transcribe_path)
        transcription_path = transcribe(transcribe_path, base + "_transcription.txt", diarization)
        analysis = analyze_with_ollama(transcription_path)
        save_results(video_path, analysis)

    except (ValueError, RuntimeError) as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[ABORTED] Process interrupted by user.")
        sys.exit(1)
    except OSError as e:
        print(f"\n[ERROR] File system error: {e}")
        sys.exit(1)

    for f in [audio_path, enhanced_path]:
        try:
            os.remove(f)
        except FileNotFoundError:
            pass
    print("[OK] Temporary files removed.")

if __name__ == "__main__":
    main()
