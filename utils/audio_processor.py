import os
import shutil
import uuid
import yt_dlp
from pydub import AudioSegment

DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)


def _check_ffmpeg():
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg is not installed or not found on PATH. "
            "Install ffmpeg (e.g. `brew install ffmpeg` on macOS or via packages.txt on Streamlit Cloud) "
            "to process audio/video files."
        )


def download_youtube_audio(url: str) -> str:
    _check_ffmpeg()
    unique_id = uuid.uuid4().hex[:8]
    output_path = os.path.join(DOWNLOAD_DIR, f"{unique_id}_%(title).60s.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        base_name = os.path.splitext(ydl.prepare_filename(info))[0]
        filename = f"{base_name}.wav"
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Expected downloaded audio file not found: {filename}")
    return filename


def convert_to_wav(input_path: str) -> str:
    """Convert any audio/video file to 16kHz mono WAV format using pydub."""
    _check_ffmpeg()
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(output_path, format="wav")
    return output_path


def chunk_audio(wav_path: str, chunk_minutes: int = 10) -> list:
    audio = AudioSegment.from_wav(wav_path)
    chunk_ms = chunk_minutes * 60 * 1000
    chunks = []
    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start : start + chunk_ms]
        chunk_path = f"{wav_path}_chunk_{i}.wav"
        chunk.export(chunk_path, format="wav")
        chunks.append(chunk_path)
    return chunks


def save_uploaded_file(uploaded_file) -> str:
    """Save a Streamlit UploadedFile to DOWNLOAD_DIR and return its path."""
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    safe_name = os.path.basename(uploaded_file.name)
    unique_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
    dest_path = os.path.join(DOWNLOAD_DIR, unique_name)
    with open(dest_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return dest_path


def process_input(source: str) -> list:
    source = source.strip()
    if source.startswith("http://") or source.startswith("https://"):
        print("Detected URL. Downloading audio...")
        wav_path = download_youtube_audio(source)
    else:
        print("Detected local file. Converting to WAV...")
        wav_path = convert_to_wav(source)

    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready — {len(chunks)} chunk(s) created.")
    return chunks
