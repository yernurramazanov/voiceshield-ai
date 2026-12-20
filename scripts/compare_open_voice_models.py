"""Compare open AI-voice detectors with the team head on everyday recordings and modern TTS.

  python scripts/compare_open_voice_models.py collect
  python scripts/compare_open_voice_models.py score --model current   # then nii, then open
  python scripts/compare_open_voice_models.py report --output evaluation/audio/open-voice-models.json

Why: in a live test the bot called an AI-generated clip more likely human.

Models: `current` (team WavLM head), `nii` (nii-yamagishilab/wav2vec-small-anti-deepfake, CC BY-NC-SA 4.0)
and `open` (wasitaigeneratedcom/ai-voice-detector-small, Apache-2.0). Each is used as released; nothing is trained.

Clips: up to 40 per source, at most 8 s, encoded like a Telegram voice note. Russian TTS and OpenSTT from
RuASD, English commercial TTS and YouTube speech from garystafford/deepfake-audio-detection, real speech from
Common Voice, Golos far-field and KSC2, Kazakh TTS made here with MMS. Dev and test share no TTS system;
dev and test real clips come from different files or corpora.

Rule, written before any candidate was scored on these clips:
  Threshold: lowest value with at most 4% of real dev clips flagged overall and 5% in each language.
  "Not sure" band: smallest low (step 0.01) with at most 10% of real dev clips in [low, threshold).
  Adopt if, on test, (1) EER is lower and detection higher than the current head; (2) false alarms on real
  speech are no higher, overall and in each language; (3) detection is no lower in each language; (4) an 8 s
  clip takes at most 6 s (median) on a laptop CPU. If both candidates pass, the lower dev EER decides.

Clips and scores stay in data/raw/open-voice (ignored by Git); the report holds aggregates only.
`collect` needs pyarrow, which the project itself does not need.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voiceshield.audio import SAMPLE_RATE, decode_to_float32  # noqa: E402

FOLDER = ROOT / "data/raw/open-voice"
CLIPS = FOLDER / "clips"
COUNT = 40
LANGUAGES = ("ru", "kk", "en")
RUASD, COMMERCIAL = "lab260/RuASD", "garystafford/deepfake-audio-detection"
CV, KAZ, FAR = "fixie-ai/common_voice_17_0", "meetkai/kazakh-asr-eval", "bond005/sberdevices_golos_100h_farfield"
RUASD_SOURCES = {
    "dev/synthetic/ru": ("coquiTTS", "piperTTS", "voskTTS", "grad_tts", "edge_tts", "sberTTS"),
    "test/synthetic/ru": ("espeech_podcaster", "mishaf5TTS", "sileroTTS", "11labs", "vkTTS", "xtts_ru_ipa"),
    "dev/real/ru": ("OpenSTT",),
}
COMMERCIAL_SOURCES = {
    "dev/synthetic/en/polly": "fake/po_", "dev/synthetic/en/luvvoice": "fake/lv_", "dev/synthetic/en/kokoro": "fake/hg_",
    "test/synthetic/en/elevenlabs": "fake/el_", "test/synthetic/en/hume": "fake/hu_", "test/synthetic/en/speechify": "fake/sp_",
    "test/real/en/youtube": "real/",
}
# folder: (dataset, file prefix, speaker column, row groups or None for all)
REAL_SOURCES = {
    "dev/real/ru/common-voice": (CV, "ru/validation-00000", "client_id", None),
    "test/real/ru/common-voice": (CV, "ru/test-00000", "client_id", None),
    "dev/real/en/common-voice": (CV, "en/validation-00000", "client_id", None),
    "test/real/en/common-voice": (CV, "en/test-00000", "client_id", None),
    "test/real/ru/golos-farfield": (FAR, "data/test-00000", None, None),
    "dev/real/kk/ksc2-broadcast": (KAZ, "ksc2_broadcast/test-00000", None, None),
    "test/real/kk/ksc2-conversation": (KAZ, "ksc2_conversation/test-00000", None, [1]),
}


# ---------------------------------------------------------------- collect

def encode(samples, path: Path) -> None:
    """Mono 16 kHz Opus at 24 kbit/s, like a Telegram voice note."""
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
    subprocess.run([shutil.which("ffmpeg"), "-nostdin", "-loglevel", "error", "-y", "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", "pipe:0",
                    "-c:a", "libopus", "-b:a", "24k", str(path)], input=pcm, check=True)


def save(items, folder: Path) -> int:
    done = 0
    for data in items:
        try:
            samples = decode_to_float32(data, 8.0)
        except (RuntimeError, ValueError):
            continue
        if len(samples) >= 2 * SAMPLE_RATE:
            encode(samples, folder / f"{done:03d}.ogg")
            done += 1
        if done == COUNT:
            break
    return done


def open_parquet(dataset: str, path: str):
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq

    return pq.ParquetFile(HfFileSystem().open(f"datasets/{dataset}/{path}", block_size=1 << 20), pre_buffer=False)


def parquet_audio(dataset: str, path: str, groups, speaker=None, subset=None):
    table, seen = open_parquet(dataset, path), Counter()
    columns = ["audio", *filter(None, (speaker, "subset" if subset else None))]
    for batch in table.iter_batches(batch_size=16, row_groups=groups or list(range(table.num_row_groups)), columns=columns):
        for row in batch.to_pylist():
            if subset and row["subset"] != subset:
                continue
            if speaker:
                seen[row[speaker]] += 1
                if seen[row[speaker]] > 2:
                    continue
            yield row["audio"]["bytes"]


def ruasd_index() -> dict[str, list]:
    """subset -> [(clips, megabytes, file, row group)]"""
    from huggingface_hub import HfApi

    def read(path):
        table, out = open_parquet(RUASD, path), []
        audio = next(i for i in range(table.metadata.num_columns) if table.metadata.schema.column(i).path == "audio.bytes")
        for group in range(table.num_row_groups):
            size = table.metadata.row_group(group).column(audio).total_compressed_size / 1e6
            counts = Counter(table.read_row_group(group, columns=["subset"])["subset"].to_pylist())
            out += [(name, (clips, size, path, group)) for name, clips in counts.items()]
        return out

    files = [e.path for e in HfApi().list_repo_tree(RUASD, path_in_repo="data", repo_type="dataset") if "/raw-" in e.path]
    index = defaultdict(list)
    with ThreadPoolExecutor(8) as pool:
        for name, entry in (x for part in pool.map(read, files) for x in part):
            index[name].append(entry)
    return index


def kazakh_tts():
    import torch
    from transformers import AutoTokenizer, VitsModel

    model, tokenizer = VitsModel.from_pretrained("facebook/mms-tts-kaz").eval(), AutoTokenizer.from_pretrained("facebook/mms-tts-kaz")
    rows = [json.loads(line) for line in (ROOT / "data/messages_dev.jsonl").read_text(encoding="utf-8").splitlines()]
    done = 0
    for seed, text in enumerate(r["text"] for r in rows if r["language"] == "kk"):
        torch.manual_seed(seed)
        with torch.no_grad():
            wave = model(**tokenizer(text, return_tensors="pt")).waveform[0].numpy()[: 8 * SAMPLE_RATE]
        if len(wave) >= 2 * SAMPLE_RATE and done < COUNT:
            encode(wave * (0.9 / max(1e-6, abs(wave).max())), CLIPS / f"test/synthetic/kk/mms-kaz/{done:03d}.ogg")
            done += 1
    return done


def collect() -> None:
    from huggingface_hub import HfApi, hf_hub_download

    index = ruasd_index()
    commercial = [e.path for e in HfApi().list_repo_tree(COMMERCIAL, repo_type="dataset", recursive=True) if e.path.endswith(".flac")]

    def files(prefix):
        chosen = [f for f in commercial if f.startswith(prefix)]
        random.Random(1).shuffle(chosen)
        return (Path(hf_hub_download(COMMERCIAL, f, repo_type="dataset")).read_bytes() for f in chosen)

    for part, subsets in RUASD_SOURCES.items():
        for subset in subsets:  # a small part with at least 8 clips if there is one, else the part with the most clips
            small = [e for e in index[subset] if e[1] < 20 and e[0] >= 8]
            _, _, path, group = max(small or index[subset], key=lambda e: e[0])
            print(part, subset, save(parquet_audio(RUASD, path, [group], subset=subset), CLIPS / part / subset), flush=True)
    for part, prefix in COMMERCIAL_SOURCES.items():
        print(part, save(files(prefix), CLIPS / part), flush=True)
    for part, (dataset, prefix, speaker, groups) in REAL_SOURCES.items():
        path = next(e.path for e in HfApi().list_repo_tree(dataset, path_in_repo=prefix.rsplit("/", 1)[0], repo_type="dataset") if e.path.startswith(prefix))
        print(part, save(parquet_audio(dataset, path, groups, speaker), CLIPS / part), flush=True)
    print("test/synthetic/kk/mms-kaz", kazakh_tts())


# ---------------------------------------------------------------- score

def nii_name(name: str) -> str:
    """fairseq parameter name -> transformers Wav2Vec2Model parameter name."""
    name = name.removeprefix("m_ssl.model.")
    conv = re.match(r"feature_extractor\.conv_layers\.(\d+)\.(\d+)\.(?:\d+\.)?(weight|bias)$", name)
    if conv:
        return f"feature_extractor.conv_layers.{conv[1]}.{'conv' if conv[2] == '0' else 'layer_norm'}.{conv[3]}"
    if name.startswith("layer_norm."):
        return "feature_projection." + name
    if "self_attn_layer_norm" in name:
        return name.replace("self_attn_layer_norm", "layer_norm")
    for old, new in (("post_extract_proj", "feature_projection.projection"), ("encoder.pos_conv.0.weight_g", "encoder.pos_conv_embed.conv.parametrizations.weight.original0"),
                     ("encoder.pos_conv.0.weight_v", "encoder.pos_conv_embed.conv.parametrizations.weight.original1"), ("encoder.pos_conv.0", "encoder.pos_conv_embed.conv"),
                     ("self_attn", "attention"), ("fc1", "feed_forward.intermediate_dense"), ("fc2", "feed_forward.output_dense")):
        name = name.replace(old, new)
    return name


def nii_scorer():
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    import torch
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    repo = "nii-yamagishilab/wav2vec-small-anti-deepfake"
    state = load_file(hf_hub_download(repo, "model.safetensors"))
    config = Wav2Vec2Config.from_pretrained(repo)
    output = torch.nn.Linear(config.hidden_size, 2)
    output.load_state_dict({"weight": state.pop("proj_fc.weight"), "bias": state.pop("proj_fc.bias")})
    model = Wav2Vec2Model(config).eval()
    missing = model.load_state_dict({nii_name(k): v for k, v in state.items()}, strict=False).missing_keys
    if missing != ["masked_spec_embed"]:  # used only in training
        raise SystemExit(f"unexpected model file: {missing}")

    def score(samples) -> float:
        with torch.inference_mode():
            wave = torch.from_numpy(samples)[None]
            fake, real = output(model(torch.nn.functional.layer_norm(wave, wave.shape)).last_hidden_state.mean(1))[0].tolist()
        return 1 / (1 + 2.718281828459045 ** (-(fake - real) / 4))  # / 4 only spreads the scores; their order is unchanged
    return score


def score(model: str) -> None:
    if model == "nii":
        scorer = nii_scorer()
    else:
        from voiceshield.open_voice_model import OpenVoiceDetector
        from voiceshield.voice_model import TeamVoiceDetector
        detector = TeamVoiceDetector() if model == "current" else OpenVoiceDetector()
        scorer = lambda samples: detector.analyze_samples(samples)["score"]  # noqa: E731
    target = FOLDER / f"scores-{model}.json"
    saved = json.loads(target.read_text()) if target.exists() else {"scores": {}, "seconds": {}}
    for path in sorted(CLIPS.rglob("*.ogg"), key=lambda p: (p.name, str(p))):
        key = path.relative_to(CLIPS).as_posix()
        if key in saved["scores"]:
            continue
        samples = decode_to_float32(path.read_bytes(), 8.0)
        started = time.perf_counter()
        saved["scores"][key] = scorer(samples)
        saved["seconds"][key] = round(time.perf_counter() - started, 2) if len(samples) > 7.5 * SAMPLE_RATE else None
        if len(saved["scores"]) % 25 == 0:
            target.write_text(json.dumps(saved))
            print(model, len(saved["scores"]), flush=True)
    target.write_text(json.dumps(saved))


# ---------------------------------------------------------------- report

def eer(real: list[float], synthetic: list[float]) -> float:
    def rates(limit):
        return sum(s >= limit for s in real) / len(real), sum(s < limit for s in synthetic) / len(synthetic)
    false_alarm, miss = min((rates(t) for t in sorted({*real, *synthetic, 1.1})), key=lambda r: abs(r[0] - r[1]))
    return (false_alarm + miss) / 2


def lowest_threshold(real: list[float], allowed: float) -> float:
    """Lowest threshold that flags at most this share of the clips."""
    return sorted(real, reverse=True)[int(allowed * len(real))] + 1e-4


def choose(real_by_language: dict[str, list[float]]) -> tuple[float, float]:
    """Threshold and start of the "not sure" band, from real dev clips only."""
    everyone = [s for scores in real_by_language.values() for s in scores]
    threshold = round(max(lowest_threshold(everyone, 0.04), *(lowest_threshold(s, 0.05) for s in real_by_language.values())), 4)
    low = next((i / 100 for i in range(int(threshold * 100) + 1) if sum(i / 100 <= s < threshold for s in everyone) <= 0.10 * len(everyone)), threshold)
    return threshold, low


def summary(groups: dict, split: str, threshold: float, low: float) -> dict:
    def scores(label, language=None):
        return [s for (a, b, c, _), values in groups.items() if (a, b) == (split, label) and language in (None, c) for s in values]

    def share(values, start, end=2.0):
        return round(sum(start <= s < end for s in values) / len(values), 4) if values else None

    real, synthetic = scores("real"), scores("synthetic")
    return {"real_clips": len(real), "synthetic_clips": len(synthetic), "eer": round(eer(real, synthetic), 4),
            "false_alarms": share(real, threshold), "detected": share(synthetic, threshold),
            "synthetic_called_human": share(synthetic, 0.0, low), "real_not_sure": share(real, low, threshold),
            "by_language": {x: {"false_alarms": share(scores("real", x), threshold), "detected": share(scores("synthetic", x), threshold)} for x in LANGUAGES},
            "flagged_by_source": {"/".join(k[1:]): {"clips": len(v), "flagged": share(v, threshold)} for k, v in sorted(groups.items()) if k[0] == split}}


def report(output: Path | None) -> None:
    from voiceshield.voice_model import DEFAULT_HEAD

    saved = {m: json.loads((FOLDER / f"scores-{m}.json").read_text()) for m in ("current", "nii", "open")}
    common = [k for k in saved["open"]["scores"] if all(m["scores"].get(k) is not None for m in saved.values())]
    head = json.loads(DEFAULT_HEAD.read_text(encoding="utf-8"))
    result = {"clips_scored_by_all": len(common), "clips_too_quiet_or_short": len(saved["open"]["scores"]) - len(common), "models": {}}
    for model, data in saved.items():
        groups = defaultdict(list)
        for key in common:
            groups[tuple(key.split("/")[:4])].append(data["scores"][key])
        real_dev = defaultdict(list)
        for (split, label, language, _), values in groups.items():
            if (split, label) == ("dev", "real"):
                real_dev[language] += values
        threshold, low = (head["threshold"], head["not_sure_from"]) if model == "current" else choose(real_dev)
        times = [s for s in data["seconds"].values() if s is not None]
        result["models"][model] = {"threshold": round(threshold, 4), "not_sure_from": low, "median_seconds_8s_clip": round(statistics.median(times), 2) if times else None,
                                   **{split: summary(groups, split, threshold, low) for split in ("dev", "test")}}
    old = result["models"]["current"]["test"]
    for model in ("nii", "open"):
        new, seconds = result["models"][model]["test"], result["models"][model]["median_seconds_8s_clip"]
        pairs = [(new["by_language"][x], old["by_language"][x]) for x in LANGUAGES]
        result["models"][model]["rule"] = {
            "eer_lower_and_detection_higher": new["eer"] < old["eer"] and new["detected"] > old["detected"],
            "false_alarms_no_higher": new["false_alarms"] <= old["false_alarms"] and all(a["false_alarms"] <= b["false_alarms"] for a, b in pairs),
            "detection_no_lower_in_each_language": all(a["detected"] >= b["detected"] for a, b in pairs),
            "at_most_6_seconds": seconds is not None and seconds <= 6,
        }
    text = json.dumps(result, ensure_ascii=False, indent=1)
    print(text)
    if output:
        output.write_text(text + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("collect", "score", "report"))
    parser.add_argument("--model", choices=("current", "nii", "open"), default="open")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    {"collect": collect, "score": lambda: score(args.model), "report": lambda: report(args.output)}[args.command]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
