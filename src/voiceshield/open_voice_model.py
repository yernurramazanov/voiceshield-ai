"""Open-weights AI-voice detector: tropa-voice-mini (Apache-2.0) by wasitaigenerated.com.

A wav2vec 2.0 XLS-R 300M encoder with a small attention head, trained by its authors on undisclosed
data. The network below follows the authors' published `detector.py`; their code is not imported or run.
Only the weights are downloaded: a pinned revision in safetensors format, checked against a pinned
SHA-256. They stay memory-mapped, so the 1.26 GB file does not have to fit into free memory at once.

The score is a warning signal, not proof of who is speaking.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .audio import SAMPLE_RATE, decode_to_float32
from .voice_model import MIN_RMS, MIN_WINDOW_SECONDS, default_cache_dir

REPO = "wasitaigeneratedcom/ai-voice-detector-small"
REVISION = "4858b4064b1f8530def904e6340d2780ad847160"
WEIGHTS_SHA256 = "0fa2240e5178e2e06853ab2444b7188ce72e66c12adef87e3229bdd9be5ea2f1"
MODEL_NAME = "tropa-voice-mini"
WINDOW_SECONDS = 6.0  # the authors' window
MAX_SECONDS = 18.0  # at most three windows, so long messages stay within the latency budget
# The authors' calibration of the raw output (serving_head.json); it does not change the order of scores.
CALIBRATION_A, CALIBRATION_B = 1.4467909565475723, 1.3162840910986644
# Chosen on dev clips by scripts/compare_open_voice_models.py; the test clips were not used.
THRESHOLD, NOT_SURE_FROM = 0.6721, 0.11


def window_starts(length: int, window: int) -> list[int]:
    """Consecutive windows; the last one is moved back so that it ends with the clip."""
    if length <= window:
        return [0]
    starts = list(range(0, length - window + 1, window))
    if starts[-1] != length - window:
        starts.append(length - window)
    return starts


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def download_weights(cache_dir: str | Path | None = None) -> tuple[Path, Path]:
    """Return the local config and weights, downloading them once; a file with other contents is refused."""
    from huggingface_hub import hf_hub_download

    cache = str(cache_dir or default_cache_dir())
    config, weights = (Path(hf_hub_download(REPO, name, revision=REVISION, cache_dir=cache)) for name in ("config.json", "model.safetensors"))
    if _sha256(weights) != WEIGHTS_SHA256:
        raise RuntimeError("The voice model file is damaged or was changed; delete it from models/hf and start again")
    return config, weights


def build_network(config: dict, weights: Path):
    import torch
    from safetensors.torch import load_file
    from torch import nn
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    class AttentiveStatsPool(nn.Module):
        def __init__(self, size: int, bottleneck: int = 128):
            super().__init__()
            self.att = nn.Sequential(nn.Linear(size, bottleneck), nn.Tanh(), nn.Linear(bottleneck, 1))

        def forward(self, x):
            weight = torch.softmax(self.att(x), dim=1)
            mean = (weight * x).sum(1)
            deviation = ((weight * x * x).sum(1) - mean * mean).clamp(min=1e-5).sqrt()
            return torch.cat([mean, deviation], -1)

    class Head(nn.Module):
        def __init__(self, size: int, hidden: int):
            super().__init__()
            self.gate = nn.Linear(size, 1)
            self.proj = nn.Sequential(nn.LayerNorm(size), nn.Linear(size, hidden), nn.GELU())
            self.pool = AttentiveStatsPool(hidden)
            self.cls = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Dropout(0.0), nn.Linear(hidden, 1))

        def forward(self, states):  # (layers, batch, time, size)
            weight = torch.softmax(self.gate(states.mean(2)), dim=0)
            return self.cls(self.pool(self.proj((weight.unsqueeze(2) * states).sum(0)))).squeeze(-1)

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.ssl = Wav2Vec2Model(Wav2Vec2Config(**config["backbone_config"]))
            self.head = Head(config["backbone_config"]["hidden_size"], config["head_hidden"])

        def forward(self, wave):
            wave = (wave - wave.mean(1, keepdim=True)) / (wave.std(1, keepdim=True) + 1e-7)
            return self.head(torch.stack(self.ssl(wave, output_hidden_states=True).hidden_states))

    with torch.device("meta"):  # no random weights in memory first
        network = Network()
    network.load_state_dict(load_file(weights), strict=True, assign=True)
    return network.eval()


class OpenVoiceDetector:
    """Same result format as TeamVoiceDetector."""

    def __init__(self, threshold: float = THRESHOLD, not_sure_from: float = NOT_SURE_FROM, *, single_window: bool = False, score_window=None, cache_dir: str | Path | None = None):
        self.single_window = single_window  # only the middle 6 s: two to three times faster
        self.threshold, self.not_sure_from = threshold, not_sure_from
        self._score_window, self._cache_dir = score_window, cache_dir

    def load(self) -> None:
        """Download (once) and load the model; the bot does this before it starts answering."""
        if self._score_window is not None:
            return
        try:
            import torch
            import transformers  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("Install the voice-model dependencies: pip install -r requirements-audio.txt") from exc
        config, weights = download_weights(self._cache_dir)
        network = build_network(json.loads(config.read_text(encoding="utf-8")), weights)

        def score(window) -> float:
            """Raw output for one window of at most 6 s: higher means more like an AI voice."""
            with torch.inference_mode():
                return float(network(torch.from_numpy(window)[None])[0])

        self._score_window = score

    def analyze_samples(self, samples) -> dict[str, object]:
        import numpy as np

        samples = np.asarray(samples, dtype=np.float32)[: int(MAX_SECONDS * SAMPLE_RATE)]
        self.load()
        window, logits = int(WINDOW_SECONDS * SAMPLE_RATE), []
        starts = [max(0, (len(samples) - window) // 2)] if self.single_window else window_starts(len(samples), window)
        for start in starts:
            chunk = samples[start:start + window]
            if len(chunk) >= MIN_WINDOW_SECONDS * SAMPLE_RATE and float(np.sqrt(np.mean(chunk**2))) >= MIN_RMS:
                logits.append(self._score_window(chunk))
        if not logits:
            return {"label": "uncertain", "score": None, "windows": 0}
        # The authors average the top 30% of windows; with at most three windows that is the highest one.
        score = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, CALIBRATION_A * max(logits) + CALIBRATION_B))))
        score = round(min(0.99, max(0.01, score)), 4)  # the reply never claims 0% or 100%
        label = "possible_synthetic" if score >= self.threshold else "not_sure" if score >= self.not_sure_from else "more_likely_bona_fide"
        return {"label": label, "score": score, "windows": len(logits), "model": MODEL_NAME}

    def analyze_telegram_audio(self, audio: bytes) -> dict[str, object]:
        if not audio:
            raise ValueError("Voice clip is empty")
        return self.analyze_samples(decode_to_float32(audio, MAX_SECONDS))
