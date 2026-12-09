"""Speech-to-text backends for Telegram voice messages.

The default backend runs Whisper locally through faster-whisper, so voice bytes never
leave the machine. The API backend reuses the OpenAI-compatible client.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

from .audio import decode_to_float32
from .config import load_local_env

SUPPORTED_LANGUAGES = ("ru", "kk", "en")
DEFAULT_LOCAL_MODEL = "small"
# Language detection is a full encoder pass; `base` picks ru/kk/en as reliably as `small`
# on our clips at a third of the CPU time (evaluation/latency-report.json).
DEFAULT_DETECT_MODEL = "base"
# Kazakh-tuned Whisper base (akuzdeuov/whisper-base.kk, Apache-2.0), converted to CTranslate2 by
# scripts/compare_kazakh_asr.py --prepare. Word error rate on real Kazakh FLEURS test speech:
# 0.11 vs 0.77 for multilingual `small` (evaluation/kazakh-asr-comparison.json).
DEFAULT_KAZAKH_MODEL = "akuzdeuov-base-kk"
MAX_AUDIO_SECONDS = 300
# Kazakh plus the Turkic languages Whisper confuses it with (evaluation/kazakh-language-routing.json)
KAZAKH_RELATED = ("kk", "tt", "ky", "uz", "ba", "tk", "az", "tr")


class Transcriber(Protocol):
    def transcribe(self, audio: bytes, filename: str, content_type: str = "audio/ogg") -> str: ...


def default_whisper_dir() -> Path:
    configured = os.getenv("WHISPER_MODEL_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parents[2] / "models" / "whisper"


def default_kazakh_dir() -> Path | None:
    """The Kazakh model folder, or None when it has not been prepared (then `small` is used)."""
    configured = os.getenv("WHISPER_KK_MODEL_DIR", "").strip()
    if configured.casefold() in {"0", "off", "none"}:
        return None
    path = Path(configured).expanduser() if configured else Path(__file__).resolve().parents[2] / "models" / "whisper-kk" / DEFAULT_KAZAKH_MODEL
    return path if (path / "model.bin").exists() else None


class LocalWhisperTranscriber:
    """Transcribe in memory with faster-whisper on CPU (int8)."""

    def __init__(self, model_size: str | None = None, *, model=None, detect_model=None, kazakh_model=None, download_root: str | Path | None = None):
        self.model_size = model_size or os.getenv("WHISPER_MODEL_SIZE", "").strip() or DEFAULT_LOCAL_MODEL
        self.detect_model_size = os.getenv("WHISPER_DETECT_MODEL_SIZE", "").strip() or DEFAULT_DETECT_MODEL
        self._download_root = Path(download_root) if download_root else default_whisper_dir()
        # Greedy decoding (beam 1) matched beam 5 on our test clips and is ~15% faster on CPU.
        try:
            self.beam_size = max(1, int(os.getenv("WHISPER_BEAM_SIZE", "").strip() or 1))
        except ValueError:
            raise RuntimeError("WHISPER_BEAM_SIZE must be a positive integer") from None
        self._model = model
        # An injected model (tests) also detects the language unless a detector is given.
        self._detect_model = detect_model if detect_model is not None else (model if model is not None else None)
        # Injected models (tests) never load the Kazakh model from disk.
        self._kazakh_dir = None if model is not None else default_kazakh_dir()
        self._kazakh_model = kazakh_model

    def _whisper(self, size: str):
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("Install optional voice dependencies: pip install -r requirements-audio.txt") from exc
        self._download_root.mkdir(parents=True, exist_ok=True)
        return WhisperModel(size, device="cpu", compute_type="int8", download_root=str(self._download_root))

    def _load(self):
        if self._model is None:
            self._model = self._whisper(self.model_size)
        if self._detect_model is None:
            self._detect_model = self._model if self.detect_model_size == self.model_size else self._whisper(self.detect_model_size)
        if self._kazakh_model is None and self._kazakh_dir is not None:
            from faster_whisper import WhisperModel
            self._kazakh_model = WhisperModel(str(self._kazakh_dir), device="cpu", compute_type="int8")
        return self._model

    @staticmethod
    def detect_language(model, samples) -> str | None:
        """Map Whisper's guess onto ru/kk/en (None only if detection itself fails).

        Whisper returns a probability for every language. Kazakh speech is often given to a
        related Turkic language (Tatar, Kyrgyz, Uzbek, Azerbaijani, Turkish...), so when the top
        guess is not ru/kk/en, those probabilities count toward Kazakh. On 150 real Kazakh FLEURS
        dev clips this routes 90% to Kazakh instead of 82%; no Russian clip went to Kazakh.
        """
        try:
            top, _, all_probs = model.detect_language(samples)
        except Exception:
            return None
        if top in SUPPORTED_LANGUAGES:
            return top
        probs = dict(all_probs or [])
        scores = {"kk": sum(probs.get(lang, 0.0) for lang in KAZAKH_RELATED), "ru": probs.get("ru", 0.0), "en": probs.get("en", 0.0)}
        return max(scores, key=scores.get)

    @staticmethod
    def _decode(audio: bytes):
        return decode_to_float32(audio, MAX_AUDIO_SECONDS)

    def transcribe(self, audio: bytes, filename: str = "voice.ogg", content_type: str = "audio/ogg") -> str:
        if not audio:
            raise RuntimeError("Voice clip is empty")
        model = self._load()
        try:
            samples = self._decode(audio)
        except Exception as exc:
            raise RuntimeError(f"Could not decode voice audio ({type(exc).__name__})") from None
        # Whisper often confuses Kazakh with related languages; restrict the choice to ru/kk/en.
        language = self.detect_language(self._detect_model, samples)
        options = {}
        if language == "kk" and self._kazakh_model is not None:
            model, options = self._kazakh_model, {"without_timestamps": True}
        try:
            # No temperature fallback: retries on "low-quality" output took up to 99 s per clip on CPU.
            segments, _ = model.transcribe(samples, language=language, beam_size=self.beam_size, vad_filter=True,
                                           temperature=0.0, condition_on_previous_text=False, **options)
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
