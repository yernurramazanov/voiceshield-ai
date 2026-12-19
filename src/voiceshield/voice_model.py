"""The team's voice-authenticity model: frozen WavLM features + a trained linear head.

WavLM Base Plus (MIT, pinned revision) turns a 4-second window into one 768-dim vector per
transformer layer (mean over time). A logistic-regression head trained by
scripts/train_voice_model.py on our ru/kk/en real-vs-synthetic data scores one
selected layer. The head is a small JSON file committed with the code; the
encoder weights are downloaded once into models/hf/ (ignored by Git).

The score is a warning signal, not proof of who is speaking.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .audio import SAMPLE_RATE, condition_audio, decode_to_float32

ENCODER_NAME = "microsoft/wavlm-base-plus"
ENCODER_REVISION = "4c66d4806a428f2e922ccfa1a962776e232d487b"
DEFAULT_HEAD = Path(__file__).resolve().parent / "models" / "voice_head.json"
MAX_INPUT_SECONDS = 60
MIN_RMS = 0.003  # quieter input is treated as "no clear speech"
MIN_WINDOW_SECONDS = 0.5
# 4 s windows: about half the CPU cost of 8 s on a laptop, and enough for synthesis artefacts.
WINDOW_SECONDS = 4.0
MIN_TAIL_SECONDS = 1.5
MAX_WINDOWS = 5  # score at most the first 20 s so long messages stay within the latency budget


def window_features(encoder, samples):
    """Features for one window of at most 4 s, prepared exactly as in training and in the bot."""
    return encoder.layer_means(condition_audio(samples[: int(WINDOW_SECONDS * SAMPLE_RATE)], SAMPLE_RATE))


def default_cache_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "models" / "hf"


class WavLMEncoder:
    """Per-layer mean-pooled WavLM hidden states for one conditioned clip."""

    def __init__(self, cache_dir: str | Path | None = None):
        try:
            import torch
            from transformers import AutoFeatureExtractor, WavLMModel
        except ImportError as exc:
            raise RuntimeError("Install the voice-model dependencies: pip install -r requirements-audio.txt") from exc
        cache = str(cache_dir or default_cache_dir())
        self._torch = torch
        self._extractor = AutoFeatureExtractor.from_pretrained(ENCODER_NAME, revision=ENCODER_REVISION, cache_dir=cache)
        self._model = WavLMModel.from_pretrained(ENCODER_NAME, revision=ENCODER_REVISION, cache_dir=cache).eval()

    def layer_means(self, samples):
        """Return an array of shape (layers + 1, hidden) for 16 kHz mono float32 samples."""
        inputs = self._extractor(samples, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with self._torch.no_grad():
            hidden = self._model(**inputs, output_hidden_states=True).hidden_states
        return self._torch.stack([layer[0].mean(dim=0) for layer in hidden]).numpy()


class TeamVoiceDetector:
    """Drop-in alternative to the LCNN detector with the same result format."""

    def __init__(self, head_path: str | Path | None = None, *, encoder=None):
        path = Path(head_path) if head_path else DEFAULT_HEAD
        try:
            self.head = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise RuntimeError("The team voice model head is missing; run scripts/train_voice_model.py") from None
        if self.head.get("encoder_revision") != ENCODER_REVISION:
            raise RuntimeError("The voice model head was trained with a different encoder revision")
        self._encoder = encoder

    @property
    def encoder(self):
        if self._encoder is None:
            self._encoder = WavLMEncoder()
        return self._encoder

    def probability(self, layer_means) -> float:
        """Synthetic probability from per-layer features, using the stored scaler and weights."""
        features = layer_means[self.head["layer"]]
        logit = self.head["intercept"]
        for value, mean, scale, weight in zip(features, self.head["scaler_mean"], self.head["scaler_scale"], self.head["coef"]):
            logit += (float(value) - mean) / scale * weight
        return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit))))

    def analyze_samples(self, samples) -> dict[str, object]:
        import numpy as np

        samples = np.asarray(samples, dtype=np.float32)[: MAX_INPUT_SECONDS * SAMPLE_RATE]
        if len(samples) < MIN_WINDOW_SECONDS * SAMPLE_RATE or float(np.sqrt(np.mean(samples**2))) < MIN_RMS:
            return {"label": "uncertain", "score": None, "windows": 0}
        # Score consecutive 4-second windows exactly like training clips, then take a
        # duration-weighted mean. A short tail is skipped once a window exists.
        window = int(WINDOW_SECONDS * SAMPLE_RATE)
        scores: list[tuple[float, int]] = []
        for start in range(0, len(samples), window):
            chunk = samples[start:start + window]
            if len(scores) == MAX_WINDOWS or (scores and len(chunk) < MIN_TAIL_SECONDS * SAMPLE_RATE):
                break
            if len(chunk) < MIN_WINDOW_SECONDS * SAMPLE_RATE or float(np.sqrt(np.mean(chunk**2))) < MIN_RMS:
                continue
            scores.append((self.probability(window_features(self.encoder, chunk)), len(chunk)))
        if not scores:
            return {"label": "uncertain", "score": None, "windows": 0}
        score = round(sum(p * n for p, n in scores) / sum(n for _, n in scores), 4)
        # Middle scores get "not_sure" instead of false reassurance. The band start is chosen on dev by
        # scripts/voice_uncertain_band.py; a head without it keeps the plain two-way decision.
        if score >= self.head["threshold"]:
            label = "possible_synthetic"
        elif score >= self.head.get("not_sure_from", self.head["threshold"]):
            label = "not_sure"
        else:
            label = "more_likely_bona_fide"
        return {"label": label, "score": score, "windows": len(scores), "model": "team-wavlm-logreg"}

    def analyze_telegram_audio(self, audio: bytes) -> dict[str, object]:
        if not audio:
            raise ValueError("Voice clip is empty")
        return self.analyze_samples(decode_to_float32(audio, MAX_INPUT_SECONDS))
