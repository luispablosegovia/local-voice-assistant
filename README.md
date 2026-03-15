# 🎙️ Local Voice Assistant — MLX on Apple Silicon

> **100% local. Zero cloud. Zero APIs. Everything runs on your Mac.**

A fully offline voice assistant that runs entirely on your Apple Silicon Mac using [MLX](https://github.com/ml-explore/mlx) — Apple's machine learning framework optimized for the Metal GPU. No OpenAI, no Google, no internet required. Just your MacBook and your voice.

Built to run beautifully inside [Kitty](https://sw.kovidgoyal.net/kitty/) — the GPU-accelerated terminal that lets you watch real-time MLX output without frame drops or rendering lag.

---

## Pipeline

```
Micrófono
   │
   ▼
┌──────────────────────────────────────┐
│  🎤  sounddevice  (16 kHz, 7 seg)    │  Captura de voz
└──────────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────────┐
│  📝  Whisper Large V3 Turbo (MLX)    │  Speech → Text
│      mlx-community/whisper-large-    │
│      v3-turbo-asr-fp16               │
└──────────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────────┐
│  🧠  Qwen3 8B 4-bit (MLX)           │  Razonamiento / LLM
│      mlx-community/Qwen3-8B-4bit     │
└──────────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────────┐
│  🔊  Kokoro 82M (MLX)               │  Text → Speech
│      mlx-community/Kokoro-82M-bf16   │
└──────────────────────────────────────┘
   │
   ▼
Parlantes / Auriculares
```

Todo el procesamiento ocurre en la **Neural Engine + GPU** de tu chip Apple Silicon. Los modelos se descargan desde HuggingFace la primera vez y luego quedan en caché local.

---

## Modelos

| Etapa | Modelo | Tamaño | Fuente |
|-------|--------|--------|--------|
| STT | Whisper Large V3 Turbo FP16 | ~1.6 GB | [mlx-community](https://huggingface.co/mlx-community/whisper-large-v3-turbo-asr-fp16) |
| LLM | Qwen3 8B 4-bit | ~4.5 GB | [mlx-community](https://huggingface.co/mlx-community/Qwen3-8B-4bit) |
| TTS | Kokoro 82M BF16 | ~330 MB | [mlx-community](https://huggingface.co/mlx-community/Kokoro-82M-bf16) |

---

## Requisitos

- **macOS** 13.3+ (Ventura o superior)
- **Apple Silicon** — M1, M2, M3, M4 o superior (obligatorio para MLX)
- **Python** 3.10+
- **[Kitty Terminal](https://sw.kovidgoyal.net/kitty/)** — recomendado enfáticamente
- **PortAudio** — necesario para `sounddevice`
- **~7 GB de RAM unificada** disponibles para los modelos

---

## ¿Por qué Kitty?

[Kitty](https://sw.kovidgoyal.net/kitty/) es un emulador de terminal **acelerado por GPU** escrito en C y Python. Es la elección ideal para este proyecto porque:

- **Renderizado por GPU**: usa OpenGL/Metal para dibujar cada frame, evitando el lag de terminales clásicas cuando MLX imprime tokens en tiempo real
- **Sin parpadeos**: el streaming de texto del LLM y las barras de progreso de carga de modelos se muestran suaves y sin cortes
- **Bajo uso de CPU**: al delegar el rendering a la GPU, libera más CPU/Neural Engine para los modelos MLX
- **Soporte nativo de Unicode y emojis**: los indicadores de progreso del asistente (`🎤`, `📝`, `🧠`, `🔊`) se renderizan correctamente
- **Multiplexación**: podés tener el asistente en un panel y logs en otro sin overhead extra

> En terminales como Terminal.app o iTerm2, el streaming de tokens del LLM puede provocar lag visible. En Kitty, el output fluye instantáneamente.

---

## Instalación

### 1. Clonar el repositorio

```bash
git clone https://github.com/TU_USUARIO/local-voice-assistant.git
cd local-voice-assistant
```

### 2. Instalar PortAudio (dependencia de sounddevice)

```bash
brew install portaudio
```

### 3. Crear entorno virtual e instalar dependencias

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> La primera instalación puede tardar varios minutos. `mlx-audio` incluye todas las dependencias de TTS (Kokoro, misaki, espeak-ng, etc.).

### 4. Otorgar permiso de micrófono

En **Configuración del Sistema → Privacidad y Seguridad → Micrófono**, asegurate de darle acceso a Kitty (o a la terminal que uses).

---

## Uso

Abrí Kitty y ejecutá:

```bash
source .venv/bin/activate
python voice_assistant.py
```

La primera ejecución descarga los modelos desde HuggingFace (~6.5 GB en total). Las siguientes arrancan directamente desde caché.

```
============================================================
  🎙️  ASISTENTE DE VOZ LOCAL — MLX en M5
  Todo corre en tu MacBook. Sin internet. Sin APIs.
============================================================

----------------------------------------
Presioná ENTER para hablar (o Ctrl+C para salir)...

🎤  Grabando 7 segundos... ¡Hablá ahora!
   ✅ Grabación lista

📝  Transcribiendo...
   ✅ Transcripción (1.2s): "¿Cuál es la capital de Francia?"

🧠  Pensando...
   ✅ Respuesta (2.8s): "La capital de Francia es París..."

🔊  Generando voz...
   ✅ Reproduciendo (0.9s)
```

Para salir, presioná **Ctrl+C** o decí "chau", "bye" o "gracias".

---

## Configuración

Las constantes al inicio de `voice_assistant.py` permiten personalizar el comportamiento:

```python
SAMPLE_RATE    = 16000                              # Hz de grabación
RECORD_SECONDS = 7                                  # Duración máx. por turno
STT_MODEL      = "mlx-community/whisper-large-v3-turbo-asr-fp16"
LLM_MODEL      = "mlx-community/Qwen3-8B-4bit"
TTS_MODEL      = "mlx-community/Kokoro-82M-bf16"
TTS_VOICE      = "ef_dora"                          # Voz de Kokoro
```

**Voces disponibles en Kokoro** (algunas opciones): `af_heart`, `af_bella`, `am_adam`, `bf_emma`, `ef_dora`

**Para cambiar el modelo LLM**, reemplazá `LLM_MODEL` por cualquier modelo compatible de [mlx-community](https://huggingface.co/mlx-community) (ej. `mlx-community/Llama-3.2-3B-Instruct-4bit` para algo más liviano).

---

## Arquitectura del asistente

El asistente en español rioplatense mantiene un **historial de conversación** de los últimos 6 turnos para tener contexto en diálogos largos. Las respuestas están limitadas a 3-4 oraciones para que el TTS sea fluido y natural.

```python
SYSTEM_PROMPT = """Sos un asistente de voz argentino que corre 100% en local.
Respondés en español rioplatense, de forma breve y clara.
Como tu respuesta se convierte en audio, mantené las respuestas en máximo 3-4 oraciones.
No uses markdown, emojis ni formatos especiales — solo texto plano para hablar."""
```

---

## Privacidad

- **Sin telemetría**: ningún dato sale de tu máquina
- **Sin APIs externas**: no se realizan llamadas HTTP durante el uso normal
- **Audio temporal**: los archivos `.wav` de grabación se almacenan en `/tmp/` y no se persisten
- **Modelos en caché local**: almacenados en `~/.cache/huggingface/` tras la primera descarga

---

## Licencia

MIT — libre para usar, modificar y distribuir.
