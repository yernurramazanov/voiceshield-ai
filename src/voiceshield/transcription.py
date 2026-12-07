"""Speech-to-text backends for Telegram voice messages.

The default backend runs Whisper locally through faster-whisper, so voice bytes never
leave the machine. The API backend reuses the OpenAI-compatible client.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Protocol

from .config import load_local_env

SUPPORTED_LANGUAGES = ("ru", "kk", "en")
DEFAULT_LOCAL_MODEL = "small"
SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 300
MIN_FALLBACK_PROBABILITY = 0.1


class Transcriber(Protocol):
    def transcribe(self, audio: bytes, filename: str, content_type: str = "audio/ogg") -> str: ...


def default_whisper_dir() -> Path:
    configured = os.getenv("WHISPER_MODEL_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parents[2] / "models" / "whisper"


class LocalWhisperTranscriber:
    """Transcribe in memory with faster-whisper on CPU (int8)."""

    def __init__(self, model_size: str | None = None, *, model=None, download_root: str | Path | None = None):
        self.model_size = model_size or os.getenv("WHISPER_MODEL_SIZE", "").strip() or DEFAULT_LOCAL_MODEL
        self._download_root = Path(download_root) if download_root else default_whisper_dir()
        # Greedy decoding (beam 1) matched beam 5 on our test clips and is ~15% faster on CPU.
        try:
            self.beam_size = max(1, int(os.getenv("WHISPER_BEAM_SIZE", "").strip() or 1))
        except ValueError:
            raise RuntimeError("WHISPER_BEAM_SIZE must be a positive integer") from None
        self._model = model

    def _load(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise RuntimeError("Install optional voice dependencies: pip install -r requirements-audio.txt") from exc
            self._download_root.mkdir(parents=True, exist_ok=True)
            self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8", download_root=str(self._download_root))
        return self._model

    @staticmethod
    def detect_language(model, samples) -> str | None:
        """Map Whisper's guess onto ru/kk/en; None lets Whisper decide for clearly other speech.

        Whisper returns a probability for every language, so the supported ones are always
        present. Kazakh is often misread as a related language (Tatar, Kyrgyz, Uzbek), so we
        fall back to the best supported language only when it still has meaningful probability.
        """
        try:
            top, _, all_probs = model.detect_language(samples)
        except Exception:
            return None
        if top in SUPPORTED_LANGUAGES:
            return top
        scores = {lang: prob for lang, prob in (all_probs or []) if lang in SUPPORTED_LANGUAGES}
        best = max(scores, key=scores.get) if scores else None
        return best if best is not None and scores[best] >= MIN_FALLBACK_PROBABILITY else None

    @staticmethod
    def _decode(audio: bytes):
        """Decode any FFmpeg-readable clip to 16 kHz mono float32 through pipes (no temp files)."""
        import numpy as np

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("Install ffmpeg to transcribe voice messages locally")
        # Untrusted input: allow only the stdin pipe so playlist-style formats cannot open files or URLs.
        result = subprocess.run(
            [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "pipe", "-i", "pipe:0", "-t", str(MAX_AUDIO_SECONDS),
             "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1"],
            input=audio, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60, check=False,
        )
        if result.returncode != 0 or not result.stdout:
            raise RuntimeError("ffmpeg could not decode voice audio")
        return np.frombuffer(result.stdout, dtype=np.float32)

    def transcribe(self, audio: bytes, filename: str = "voice.ogg", content_type: str = "audio/ogg") -> str:
        if not audio:
            raise RuntimeError("Voice clip is empty")
        model = self._load()
        try:
            samples = self._decode(audio)
        except Exception as exc:
            raise RuntimeError(f"Could not decode voice audio ({type(exc).__name__})") from None
        # Whisper often confuses Kazakh with related languages; restrict the choice to ru/kk/en.
        language = self.detect_language(model, samples)
        try:
            segments, _ = model.transcribe(samples, language=language, beam_size=self.beam_size, vad_filter=True)
            transcript = " ".join(segment.text.strip() for segment in segments).strip()
        except Exception as exc:
            raise RuntimeError(f"Local transcription failed ({type(exc).__name__})") from None
        if not transcript:
            raise RuntimeError("Local transcription returned an empty transcript")
        return transcript


def create_transcriber(api_client=None) -> Transcriber:
    """Return the backend chosen by TRANSCRIPTION_BACKEND (local by default, or api)."""
    load_local_env()
    backend = os.getenv("TRANSCRIPTION_BACKEND", "local").strip().casefold() or "local"
    if backend == "local":
        return LocalWhisperTranscriber()
    if backend == "api":
        if api_client is None:
            from .ai import OpenAICompatibleClient
            api_client = OpenAICompatibleClient()
        return api_client
    raise RuntimeError("TRANSCRIPTION_BACKEND must be 'local' or 'api'")
