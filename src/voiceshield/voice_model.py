"""The team's voice-authenticity model: frozen WavLM features + a trained linear head.

WavLM Base Plus (MIT, pinned revision) turns a 4-second window into one 768-dim vector per
transformer layer (mean over time). A logistic-regression head trained by
scripts/train_voice_model.py on our ru/kk/en real-vs-synthetic data scores one
selected layer. A head may instead name several `layers` and `"pooling": "mean_std"`
(mean and standard deviation over time), as scripts/varied_speech_round2.py trains them.
The head is a small JSON file committed with the code; the encoder weights are downloaded once into models/hf/ (ignored by Git).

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
# scripts/varied_speech_round2.py: better on everyday recordings, worse on the old test set; votes with the open model (voice_vote.py).
VOTE_HEAD = DEFAULT_HEAD.with_name("voice_head_vote.json")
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


def window_stats(encoder, samples):
    """Like window_features, but with mean and standard deviation: shape (layers + 1, 2, hidden)."""
    return encoder.layer_stats(condition_audio(samples[: int(WINDOW_SECONDS * SAMPLE_RATE)], SAMPLE_RATE))


def default_cache_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "models" / "hf"


class WavLMEncoder:
    """Per-layer mean-pooled WavLM hidden states for one conditioned clip."""

    def __init__(self, cache_dir: str | Path | None = None, keep_layers: int | None = None):
        try:
            import torch
            from transformers import AutoFeatureExtractor, WavLMModel
        except ImportError as exc:
            raise RuntimeError("Install the voice-model dependencies: pip install -r requirements-audio.txt") from exc
        cache = str(cache_dir or default_cache_dir())
        self._torch = torch
        self._extractor = AutoFeatureExtractor.from_pretrained(ENCODER_NAME, revision=ENCODER_REVISION, cache_dir=cache)
        self._model = WavLMModel.from_pretrained(ENCODER_NAME, revision=ENCODER_REVISION, cache_dir=cache).eval()
        if keep_layers is not None:
            # Hidden state i depends only on the layers below it, so layers above the highest one a head
            # reads change nothing; dropping them makes the encoder several times faster.
            self._model.encoder.layers = self._model.encoder.layers[:keep_layers]

    def _hidden_states(self, samples):
        inputs = self._extractor(samples, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with self._torch.no_grad():
            return self._model(**inputs, output_hidden_states=True).hidden_states

    def layer_means(self, samples):
        """Return an array of shape (layers + 1, hidden) for 16 kHz mono float32 samples."""
        return self._torch.stack([layer[0].mean(dim=0) for layer in self._hidden_states(samples)]).numpy()

    def layer_stats(self, samples):
        """Return (layers + 1, 2, hidden): mean and population standard deviation over time."""
        stack = self._torch.stack
        return stack([stack([layer[0].mean(dim=0), layer[0].std(dim=0, unbiased=False)]) for layer in self._hidden_states(samples)]).numpy()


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
        self.pooling = self.head.get("pooling", "mean")
        if self.pooling not in {"mean", "mean_std"}:
            raise RuntimeError("The voice model head uses a pooling this version does not support")
        if not len(self.head["coef"]) == len(self.head["scaler_mean"]) == len(self.head["scaler_scale"]):
            raise RuntimeError("The voice model head is damaged: its weight lists differ in length")
        self._encoder = encoder

    @property
    def encoder(self):
        if self._encoder is None:
            self._encoder = WavLMEncoder(keep_layers=max(self.head.get("layers") or [self.head["layer"]]))
        return self._encoder

    def _select(self, features) -> list[float]:
        """The head's inputs: the means of its layers, then (mean_std) their standard deviations."""
        layers = self.head.get("layers") or [self.head["layer"]]
        if self.pooling == "mean":
            return [value for layer in layers for value in features[layer]]
        return [value for statistic in (0, 1) for layer in layers for value in features[layer][statistic]]

    def probability(self, features) -> float:
        """Synthetic probability from window_features (or window_stats for a mean_std head)."""
        features = self._select(features)
        if len(features) != len(self.head["coef"]):
            raise RuntimeError("The voice model head does not fit the encoder's features")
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
        extract = window_stats if self.pooling == "mean_std" else window_features
        scores: list[tuple[float, int]] = []
        for start in range(0, len(samples), window):
            chunk = samples[start:start + window]
            if len(scores) == MAX_WINDOWS or (scores and len(chunk) < MIN_TAIL_SECONDS * SAMPLE_RATE):
                break
            if len(chunk) < MIN_WINDOW_SECONDS * SAMPLE_RATE or float(np.sqrt(np.mean(chunk**2))) < MIN_RMS:
                continue
            scores.append((self.probability(extract(self.encoder, chunk)), len(chunk)))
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
