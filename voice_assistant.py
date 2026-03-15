# Todo corriendo en local
# Importamos las librerías
import sounddevice as sd
import soundfile as sf
import numpy as np
import time
import sys
import os

# Configuración
SAMPLE_RATE = 16000
RECORD_SECONDS = 7          # Segundos de grabación por turno
STT_MODEL = "mlx-community/whisper-large-v3-turbo-asr-fp16"
LLM_MODEL = "mlx-community/Qwen3-8B-4bit"
TTS_MODEL = "mlx-community/Kokoro-82M-bf16"
TTS_VOICE = "ef_dora"
TEMP_AUDIO = "/tmp/voice_input.wav"

SYSTEM_PROMPT = """Sos un asistente de voz argentino que corre 100% en local.
Respondés en español rioplatense, de forma breve y clara.
Como tu respuesta se convierte en audio, mantené las respuestas en máximo 3-4 oraciones.
No uses markdown, emojis ni formatos especiales — solo texto plano para hablar."""

def print_step(emoji, msg):
    """Helper para mostrar progreso en la terminal."""
    print(f"\n{emoji}  {msg}")

# ─── Paso 1: Cargar modelos ──────────────────────────────────
# Esto tarda la primera vez (descarga) pero después es rápido

print_step("🔧", "Cargando modelos... (esto puede tardar la primera vez)")

t0 = time.time()

# STT
print("   → Cargando STT (Whisper)...")
from mlx_audio.stt.generate import generate_transcription
# El modelo se descarga/carga en la primera llamada

# LLM
print("   → Cargando LLM...")
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
llm_model, tokenizer = load(LLM_MODEL)

# TTS
print("   → Cargando TTS (Kokoro)...")
from mlx_audio.tts.utils import load_model as load_tts
tts_model = load_tts(TTS_MODEL)

print(f"   ✅ Modelos cargados en {time.time() - t0:.1f}s")

# ─── Paso 2: Funciones del pipeline ──────────────────────────

# Grabar
def grabar_audio(segundos=RECORD_SECONDS):
    """Graba audio del micrófono."""
    print_step("🎤", f"Grabando {segundos} segundos... ¡Hablá ahora!")
    audio = sd.rec(
        int(segundos * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype='float32'
    )
    sd.wait()
    sf.write(TEMP_AUDIO, audio, SAMPLE_RATE)
    print("   ✅ Grabación lista")
    return TEMP_AUDIO

# Transcribir
def transcribir(audio_path):
    """Convierte audio a texto con Whisper MLX."""
    print_step("📝", "Transcribiendo...")
    t0 = time.time()
    result = generate_transcription(
        model=STT_MODEL,
        audio=audio_path,
    )
    texto = result.text.strip()
    print(f"   ✅ Transcripción ({time.time() - t0:.1f}s): \"{texto}\"")
    return texto

# Pensar
def pensar(texto_usuario, historial=None):
    """Genera respuesta con el LLM local."""
    print_step("🧠", "Pensando...")
    t0 = time.time()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Si hay historial, agregarlo para mantener contexto
    if historial:
        messages.extend(historial)

    messages.append({"role": "user", "content": texto_usuario})

    formatted = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    respuesta = generate(
        llm_model,
        tokenizer,
        prompt=formatted,
        max_tokens=300,
        sampler=make_sampler(temp=0.7),
    )

    # Limpiar respuesta (algunos modelos agregan tokens especiales)
    respuesta = respuesta.strip()
    print(f"   ✅ Respuesta ({time.time() - t0:.1f}s): \"{respuesta}\"")
    return respuesta

# Hablar
def hablar(texto):
    """Convierte texto a voz con Kokoro TTS."""
    print_step("🔊", "Generando voz...")
    t0 = time.time()

    audio_chunks = []
    for result in tts_model.generate(texto, voice=TTS_VOICE, speed=1.0, lang_code="e"):
        if hasattr(result, 'audio'):
            audio_chunks.append(np.array(result.audio))

    if audio_chunks:
        # Concatenar todos los chunks
        full_audio = np.concatenate(audio_chunks)

        # Reproducir
        print(f"   ✅ Reproduciendo ({time.time() - t0:.1f}s)")
        sd.play(full_audio, samplerate=24000)
        sd.wait()
    else:
        print("   ⚠️  No se generó audio")

def main():
    print("\n" + "=" * 60)
    print("  🎙️  ASISTENTE DE VOZ LOCAL — MLX en M5")
    print("  Todo corre en tu MacBook. Sin internet. Sin APIs.")
    print("=" * 60)

    historial = []

    while True:
        print("\n" + "-" * 40)
        input("Presioná ENTER para hablar (o Ctrl+C para salir)...")

        try:
            # 1. Grabar
            audio_path = grabar_audio()

            # 2. Transcribir
            texto = transcribir(audio_path)

            if not texto or texto.lower() in ["", ".", "...", "gracias", "chau", "bye"]:
                print("\n👋 ¡Nos vemos!")
                break

            # 3. Pensar
            respuesta = pensar(texto, historial)

            # 4. Hablar
            hablar(respuesta)

            # 5. Guardar en historial (últimos 6 turnos para no pasarse de contexto)
            historial.append({"role": "user", "content": texto})
            historial.append({"role": "assistant", "content": respuesta})
            historial = historial[-6:]

        except KeyboardInterrupt:
            print("\n\n👋 ¡Chau! Cerrando el asistente...")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("Intentá de nuevo...")
            continue

if __name__ == "__main__":
    main()