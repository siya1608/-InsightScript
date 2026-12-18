import os
import tempfile
import requests
import whisper
from pydub import AudioSegment
from dotenv import load_dotenv

load_dotenv()

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
_model = None

SARVAM_STT_TRANSLATE_URL = "https://api.sarvam.ai/speech-to-text-translate"
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v2.5")
SARVAM_PIECE_SECONDS = 25


def load_model():
    global _model
    if _model is None:
        model_name = os.getenv("WHISPER_MODEL", WHISPER_MODEL)
        print(f"Loading Whisper model: {model_name}...")
        _model = whisper.load_model(model_name)
    return _model


def transcribe_whisper(audio_path: str) -> str:
    model = load_model()
    result = model.transcribe(audio_path)
    return result.get("text", "").strip()


def transcribe_sarvam(audio_path: str) -> str:
    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        raise ValueError(
            "SARVAM_API_KEY is not set. Please add it in the sidebar Settings or your .env file to use Hinglish transcription."
        )

    audio = AudioSegment.from_file(audio_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000
    transcripts = []

    for start in range(0, len(audio), piece_ms):
        piece = audio[start : start + piece_ms]
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            piece.export(tmp_path, format="wav")
            with open(tmp_path, "rb") as f:
                response = requests.post(
                    SARVAM_STT_TRANSLATE_URL,
                    headers={"api-subscription-key": api_key},
                    files={"file": ("audio.wav", f, "audio/wav")},
                    data={"model": os.getenv("SARVAM_STT_MODEL", SARVAM_MODEL)},
                    timeout=60,
                )
            if response.status_code != 200:
                raise RuntimeError(
                    f"Sarvam API error ({response.status_code}): {response.text}"
                )
            data = response.json()
            text = data.get("transcript", "").strip()
            if text:
                transcripts.append(text)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    return " ".join(transcripts)


def transcribe_all(chunks: list, language: str = "english") -> str:
    if not chunks:
        raise ValueError("No audio chunks provided for transcription.")

    lang = (language or "english").strip().lower()
    parts = []

    for i, chunk_path in enumerate(chunks):
        print(f"Transcribing chunk {i + 1}/{len(chunks)} ({lang})...")
        if lang == "hinglish":
            text = transcribe_sarvam(chunk_path)
        else:
            text = transcribe_whisper(chunk_path)
        if text:
            parts.append(text)

    full_transcript = "\n".join(parts).strip()
    if not full_transcript:
        raise RuntimeError("Transcription returned empty text. Please check the audio source.")
    return full_transcript
