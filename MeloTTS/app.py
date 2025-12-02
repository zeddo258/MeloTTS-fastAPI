import io
import os
import wave
import tempfile
from typing import Optional

from fastapi import FastAPI, Response, HTTPException
from pydantic import BaseModel, Field

# MeloTTS
# pip install melo-tts (or install from repo)
from melo.api import TTS

# Optional encoders for mp3/opus/aac/flac (needs ffmpeg in PATH)
# pip install pydub
from pydub import AudioSegment


app = FastAPI(title="OpenAI-compatible TTS (MeloTTS backend)")

# ---- OpenAI-compatible request schema ----


class CreateSpeechRequest(BaseModel):
    model: str = Field(...,
                       description="e.g. 'tts-1' or 'tts-1-hd' (ignored here, for compatibility)")
    input: str = Field(..., description="Text to synthesize")
    voice: Optional[str] = Field(
        "EN-Default", description="Maps to MeloTTS speaker keys")
    response_format: Optional[str] = Field(
        "mp3", description="mp3|opus|aac|flac|wav|pcm (16-bit s16le)")
    speed: Optional[float] = Field(
        1.0, description="Playback speed multiplier (MeloTTS 'speed')")


# ---- Simple voice→language mapping & speaker defaults ----
# MeloTTS uses a 'language' model selector (e.g., 'EN_NEWEST') and a speaker id from spk2id.
# We'll infer the language from the voice prefix and then look up the speaker id.
VOICE_PREFIX_TO_LANGUAGE = {
    "EN": "EN_NEWEST",  # English variants use the newest English checkpoint
    "ES": "ES",
    "FR": "FR",
    "ZH": "ZH",
    "JP": "JP",
    "KR": "KR",
}

# Common voices seen in MeloTTS demos/examples:
#   EN-Default, EN-US, EN-BR, EN-IN, EN-AU, EN-Newest, ES, FR, ZH, JP, KR
DEFAULT_VOICE = "EN-Default"


class MeloEngine:
    """Lazy loader/cacher for MeloTTS models keyed by 'language'."""

    def __init__(self, device: str = "auto"):
        self.device = device
        self.models = {}  # language -> TTS instance

    def get(self, language: str) -> TTS:
        if language not in self.models:
            self.models[language] = TTS(language=language, device=self.device)
        return self.models[language]


engine = MeloEngine(device=os.environ.get("MELOTTS_DEVICE", "auto"))


def infer_language_from_voice(voice: str) -> str:
    for prefix, lang in VOICE_PREFIX_TO_LANGUAGE.items():
        if voice.upper().startswith(prefix + "-") or voice.upper() == prefix:
            return lang
    # Fallback to English if we can’t infer
    return "EN_NEWEST"


def synthesize_wav_bytes(text: str, language: str, voice_key: str, speed: float) -> bytes:
    model = engine.get(language)
    speaker_ids = model.hps.data.spk2id
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        model.tts_to_file(
            text, speaker_ids["ZH"], tmp.name, speed=speed)
        return tmp.read()


def convert_audio(wav_bytes: bytes, response_format: str) -> tuple[bytes, str]:
    """Convert WAV bytes into the requested format. Requires ffmpeg for non-WAV/PCM."""
    fmt = response_format.lower()
    if fmt in ("wav", "wave"):
        return wav_bytes, "audio/wav"

    # Load via pydub
    audio = AudioSegment.from_file(io.BytesIO(wav_bytes), format="wav")

    if fmt == "pcm":
        # Return raw 16-bit PCM (s16le) with 22050 Hz (Melo default) unless WAV differs
        raw = audio.set_sample_width(2).raw_data
        return raw, "audio/pcm"

    out = io.BytesIO()
    if fmt == "mp3":
        audio.export(out, format="mp3")
        return out.getvalue(), "audio/mpeg"
    if fmt == "opus":
        audio.export(out, format="opus")
        return out.getvalue(), "audio/ogg"
    if fmt == "aac":
        audio.export(out, format="aac")
        return out.getvalue(), "audio/aac"
    if fmt == "flac":
        audio.export(out, format="flac")
        return out.getvalue(), "audio/flac"

    raise HTTPException(
        status_code=400, detail=f"Unsupported response_format: {response_format}")


@app.post("/v1/audio/speech")
def create_speech(req: CreateSpeechRequest):
    if not req.input or not req.input.strip():
        raise HTTPException(
            status_code=400, detail="`input` must be non-empty text.")

    language = infer_language_from_voice(req.voice or DEFAULT_VOICE)
    wav_bytes = synthesize_wav_bytes(
        text=req.input,
        language=language,
        voice_key=(req.voice or DEFAULT_VOICE),
        speed=req.speed or 1.0,
    )
    try:
        audio_bytes, mime = convert_audio(
            wav_bytes, req.response_format or "mp3")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Encoding error: {e}")

    return Response(content=audio_bytes, media_type=mime)


# Optional: a tiny /v1/models for SDKs that probe available models
@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {"id": "tts-1", "object": "model", "owned_by": "local-melotts"},
            {"id": "tts-1-hd", "object": "model", "owned_by": "local-melotts"},
        ],
    }
