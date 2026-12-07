"""Optional, experimental LCNN voice-authenticity signal.

This wraps a small third-party research model. It is not proof of identity or authenticity.
"""

from __future__ import annotations

from array import array
from hashlib import sha256
import io
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import Request, urlopen
import wave

MODEL_REVISION = "a272b13c143633e25522af89a2156c871f3fe34b"
MODEL_SHA256 = "af9094785634d4eb2a8e1f8dacce994dea1a1a4ae704d4f86f95216b6833186f"
MODEL_URL = (
    "https://huggingface.co/FTIMSDeepFake/deepfake-audio-detector/resolve/"
    f"{MODEL_REVISION}/lcnn_logspec/lcnn_logspec.onnx"
)
MODEL_MAX_BYTES = 10_000_000
SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 3 * SAMPLE_RATE
HOP_SAMPLES = SAMPLE_RATE
MAX_AUDIO_SECONDS = 60
RMS_VOICE_FLOOR = 0.005
CALIBRATION_BIAS = 1.04
DECISION_THRESHOLD = 0.5


def default_model_path() -> Path:
    configured = os.getenv("VOICE_MODEL_PATH", "").strip()
    if configured:
        return Path(configured).expanduser()
    project_root = Path(__file__).resolve().parents[2]
    return project_root / "models" / "voice" / "lcnn_logspec.onnx"


def _ensure_model(path: Path) -> None:
    if path.exists():
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != MODEL_SHA256:
            raise RuntimeError("Voice model checksum mismatch; refusing to load it")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(MODEL_URL, headers={"User-Agent": "VoiceShieldAI/0.1"})
    try:
        with urlopen(request, timeout=60) as response:
            model_bytes = response.read(MODEL_MAX_BYTES + 1)
    except Exception as exc:
        raise RuntimeError(f"Could not download the optional voice model ({type(exc).__name__})") from None
    if len(model_bytes) > MODEL_MAX_BYTES or sha256(model_bytes).hexdigest() != MODEL_SHA256:
        raise RuntimeError("Downloaded voice model failed size or checksum validation")
    temporary = path.with_name(path.name + ".download")
    try:
        temporary.write_bytes(model_bytes)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _decode_wav_pcm16(wav_bytes: bytes) -> list[float]:
    """Read mono 16 kHz PCM WAV to normalized floats without writing audio to disk."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            rate = wav.getframerate()
            if channels != 1 or width != 2 or rate != SAMPLE_RATE:
                raise ValueError("Decoded audio must be mono, 16-bit, 16 kHz PCM")
            # FFmpeg writing WAV to a pipe cannot seek back to fill in the length, so the
            # header says 2^31-1 frames. Count the frames actually present instead.
            # Longer clips are capped: only the first 60 seconds are analyzed.
            data = wav.readframes(MAX_AUDIO_SECONDS * SAMPLE_RATE)
            frames = len(data) // width
            if frames <= 0:
                raise ValueError("Voice clip has no decoded audio")
            samples = array("h", data[: frames * width])
    except (wave.Error, EOFError) as exc:
        raise ValueError("Could not read decoded PCM audio") from exc
    if sys.byteorder != "little":
        samples.byteswap()
    scale = 1.0 / 32768.0
    return [sample * scale for sample in samples]


class VoiceAuthenticityDetector:
    """Run a pinned LCNN model locally on Telegram OGG/Opus audio bytes."""

    def __init__(self, model_path: str | Path | None = None, *, session=None):
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("Install optional voice dependencies: pip install -r requirements-audio.txt") from exc
        self._np = np
        if session is None:
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise RuntimeError("Install optional voice dependencies: pip install -r requirements-audio.txt") from exc
            path = Path(model_path) if model_path else default_model_path()
            _ensure_model(path)
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._session = session
        self._input_name = session.get_inputs()[0].name

    def _decode_telegram_audio(self, audio: bytes) -> list[float]:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("Install ffmpeg to enable the optional voice-authenticity check")
        try:
            result = subprocess.run(
                [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "pipe", "-i", "pipe:0", "-t", str(MAX_AUDIO_SECONDS + 1), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", "-f", "wav", "pipe:1"],
                input=audio,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=25,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"ffmpeg could not decode voice audio ({type(exc).__name__})") from None
        if result.returncode != 0:
            raise RuntimeError("ffmpeg could not decode voice audio")
        return _decode_wav_pcm16(result.stdout)

    @staticmethod
    def _sigmoid(logit: float) -> float:
        value = max(-40.0, min(40.0, float(logit) - CALIBRATION_BIAS))
        return 1.0 / (1.0 + math.exp(-value))

    def analyze_telegram_audio(self, audio: bytes) -> dict[str, object]:
        if not audio:
            raise ValueError("Voice clip is empty")
        samples = self._np.asarray(self._decode_telegram_audio(audio), dtype=self._np.float32)
        if len(samples) < WINDOW_SAMPLES:
            if len(samples) == 0:
                raise ValueError("Voice clip has no audio samples")
            repeats = (WINDOW_SAMPLES + len(samples) - 1) // len(samples)
            samples = self._np.tile(samples, repeats)[:WINDOW_SAMPLES]

        rms = float(self._np.sqrt(self._np.mean(samples * samples)))
        if rms < RMS_VOICE_FLOOR:
            return {"label": "uncertain", "score": None, "windows": 0}

        last_start = max(0, len(samples) - WINDOW_SAMPLES)
        starts = list(range(0, last_start + 1, HOP_SAMPLES))
        # Avoid a nearly identical second window for clips only a few samples over 3 s.
        if not starts:
            starts.append(last_start)
        elif last_start - starts[-1] >= int(0.1 * SAMPLE_RATE) and starts[-1] != last_start:
            starts.append(last_start)
        probabilities: list[float] = []
        for start in starts:
            chunk = samples[start : start + WINDOW_SAMPLES]
            if len(chunk) < WINDOW_SAMPLES:
                repeats = (WINDOW_SAMPLES + len(chunk) - 1) // len(chunk)
                chunk = self._np.tile(chunk, repeats)[:WINDOW_SAMPLES]
            model_input = self._np.ascontiguousarray(chunk[None, :], dtype=self._np.float32)
            output = self._session.run(None, {self._input_name: model_input})
            logit = float(self._np.asarray(output[0]).reshape(-1)[0])
            probabilities.append(self._sigmoid(logit))

        score = sum(probabilities) / len(probabilities)
        label = "possible_synthetic" if score >= DECISION_THRESHOLD else "more_likely_bona_fide"
        return {"label": label, "score": round(score, 4), "windows": len(probabilities)}
