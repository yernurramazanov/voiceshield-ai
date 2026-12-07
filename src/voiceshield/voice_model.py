"""The team's voice-authenticity model: frozen WavLM features + a trained linear head.

WavLM Base Plus (MIT, pinned revision) turns a clip into one 768-dim vector per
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

from .audio import MAX_SECONDS, SAMPLE_RATE, condition_audio, decode_to_float32

ENCODER_NAME = "microsoft/wavlm-base-plus"
ENCODER_REVISION = "4c66d4806a428f2e922ccfa1a962776e232d487b"
DEFAULT_HEAD = Path(__file__).resolve().parent / "models" / "voice_head.json"
MAX_INPUT_SECONDS = 60
MIN_RMS = 0.003  # quieter input is treated as "no clear speech"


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
        if len(samples) == 0 or float(np.sqrt(np.mean(samples**2))) < MIN_RMS:
            return {"label": "uncertain", "score": None, "windows": 0}
        # Score consecutive 8-second windows the same way training clips were prepared, then average.
        window = int(MAX_SECONDS * SAMPLE_RATE)
        starts = range(0, max(1, len(samples) - window // 4), window)
        scores = []
        for start in starts:
            chunk = samples[start:start + window]
            if len(chunk) < SAMPLE_RATE and scores:
                break  # a short tail adds noise once a full window was scored
            if float(np.sqrt(np.mean(chunk**2))) < MIN_RMS:
                continue
            scores.append(self.probability(self.encoder.layer_means(condition_audio(chunk, SAMPLE_RATE))))
        if not scores:
            return {"label": "uncertain", "score": None, "windows": 0}
        score = sum(scores) / len(scores)
        label = "possible_synthetic" if score >= self.head["threshold"] else "more_likely_bona_fide"
        return {"label": label, "score": round(score, 4), "windows": len(scores), "model": "team-wavlm-logreg"}

    def analyze_telegram_audio(self, audio: bytes) -> dict[str, object]:
        if not audio:
            raise ValueError("Voice clip is empty")
        return self.analyze_samples(decode_to_float32(audio, MAX_INPUT_SECONDS))
