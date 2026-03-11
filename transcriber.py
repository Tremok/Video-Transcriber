import sys
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from typing import cast
import numpy as np
import soundfile as sf
import noisereduce as nr
import imageio_ffmpeg
import whisper
import whisper.audio as _whisper_audio
import ollama

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
WHISPER_MODEL = "medium"
OLLAMA_MODEL = "llama3.1"

# Whisper llama "ffmpeg" por nombre; lo reemplazamos con la ruta completa de imageio_ffmpeg
def _patched_load_audio(file, sr: int = 16000):
    cmd = [
        FFMPEG_EXE, "-nostdin", "-threads", "0", "-i", file,
        "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", str(sr), "-",
    ]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0

_whisper_audio.load_audio = _patched_load_audio

def extract_audio(video_path: str, audio_path: str):
    print(f"[1/4] Extrayendo audio de: {video_path}")
    subprocess.run(
        [FFMPEG_EXE, "-y", "-i", video_path, "-ac", "1", "-ar", "16000", audio_path],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    print("      Audio extraído correctamente.")

def enhance_audio(audio_path: str) -> str:
    print("[2/4] Mejorando calidad del audio...")
    enhanced_path = audio_path.replace("_temp_audio.wav", "_temp_audio_enhanced.wav")
    nr_path = audio_path.replace("_temp_audio.wav", "_temp_audio_nr.wav")

    try:
        # Paso A: reduccion espectral de ruido y eco (maneja sonido duplicado/superpuesto)
        print("      - Reduccion espectral de ruido (noisereduce)...")
        data, rate = sf.read(audio_path)
        reduced = nr.reduce_noise(y=data, sr=rate, stationary=True, prop_decrease=0.5)
        sf.write(nr_path, reduced, rate)

        # Paso B: filtros ffmpeg — corte de graves + normalizacion
        print("      - Filtro pasa-altos + normalizacion de volumen...")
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

    print("      Audio mejorado correctamente.")
    return enhanced_path

def transcribe(audio_path: str, output_path: str) -> str:
    if os.path.exists(output_path):
        resp = input(f"\n      El archivo de transcripción ya existe: {output_path}\n      ¿Sobreescribir? (s/n): ").strip().lower()
        if resp != "s":
            print("      Ejecución abortada por el usuario.")
            sys.exit(0)

    print(f"[3/4] Transcribiendo con Whisper (usando GPU)...")
    model = whisper.load_model(WHISPER_MODEL)
    result = model.transcribe(audio_path, language="es", fp16=True, verbose=True)
    text = cast(str, result["text"])
    del model, result  # liberar memoria GPU

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text.strip() + "\n")

    print(f"      Transcripción guardada en: {output_path}")
    return output_path

def _call_ollama(prompt: str) -> str:
    response = ollama.chat(model=OLLAMA_MODEL, messages=[{"role": "user", "content": prompt}])
    return response["message"]["content"]

def analyze_with_ollama(transcription_path: str) -> dict:
    print(f"[4/4] Analizando con Ollama ({OLLAMA_MODEL})...")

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

    print("      Análisis completado.")
    return {"summary": summary, "insights": insights}

def save_results(video_path: str, analysis: dict):
    base = os.path.splitext(video_path)[0]

    summary_path = base + "_resumen.txt"
    insights_path = base + "_insights.txt"

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(analysis["summary"].strip() + "\n")

    with open(insights_path, "w", encoding="utf-8") as f:
        f.write(analysis["insights"].strip() + "\n")

    print(f"\n[OK] Resumen guardado en:  {summary_path}")
    print(f"[OK] Insights guardados en: {insights_path}")

def main():
    if len(sys.argv) < 2:
        print("Uso: py -3.11 transcriber.py <ruta_del_video>")
        print("Ejemplo: py -3.11 transcriber.py C:\\Videos\\mi_video.mp4")
        sys.exit(1)

    video_path = sys.argv[1]

    if not os.path.exists(video_path):
        print(f"Error: No se encontró el archivo: {video_path}")
        sys.exit(1)

    base = os.path.splitext(video_path)[0]
    audio_path = base + "_temp_audio.wav"
    enhanced_path = base + "_temp_audio_enhanced.wav"

    if os.path.exists(enhanced_path):
        print(f"[1/4] Audio mejorado encontrado, reutilizando: {enhanced_path}")
        transcribe_path = enhanced_path
    else:
        if os.path.exists(audio_path):
            print(f"[1/4] Audio temporal encontrado, reutilizando: {audio_path}")
        else:
            extract_audio(video_path, audio_path)
        transcribe_path = enhance_audio(audio_path)

    transcription_path = transcribe(transcribe_path, base + "_transcription.txt")
    analysis = analyze_with_ollama(transcription_path)
    save_results(video_path, analysis)

    for f in [audio_path, enhanced_path]:
        try:
            os.remove(f)
        except FileNotFoundError:
            pass
    print("[OK] Archivos temporales eliminados.")

if __name__ == "__main__":
    main()
