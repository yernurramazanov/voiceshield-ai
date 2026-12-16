"""Experiment: add modern Russian/Kazakh TTS systems from MLAAD to the voice model's training data.

  python scripts/mlaad_experiment.py --output evaluation/audio/mlaad-experiment.json

Why: a rugpt.io voice note from a manual test scored 26% synthetic (missed), while open VITS/SAPI
voices are caught. Training has no modern neural TTS (XTTS, Bark, Edge, OpenAI, Qwen3-TTS, ...).

Data: MLAAD (mueller91/MLAAD on Hugging Face, CC BY-NC 4.0, gated: the user accepts its terms and logs
in with `hf auth login`; the token never passes through this script). Only fake/ru and fake/kk are used.

Split, fixed before any result is seen:
  * TTS systems are grouped into families (model sizes / variants of one system share a family).
  * facebook_mms-tts-rus is skipped (MMS is already in our test split); griffin_lim is skipped (a
    vocoder artefact, not a modern voice).
  * Families sorted by name; every third family (index 0, 3, 6, ...) is HELD OUT and used only for
    the check; the others go to TRAIN. Kazakh `drama-3` is held out, Kazakh `Higgs-Audio-V3` follows
    its family.
  * CLIPS clips per system, taken in sorted file order with a fixed stride.
Every clip is trimmed to 8 s, encoded like a Telegram voice note (Opus 24 kbps) and featurised exactly
like training (first 4 s window, WavLM layer means). Dev and test splits are unchanged; layer, C and
threshold are still chosen on dev.

Adopt rule, fixed before the run: test EER no worse, real-speech false alarms on the test split no
worse, and held-out MLAAD detection higher than the current head. The rugpt.io clip is reported but is
one clip, so it is not part of the rule. Candidate head: data/features/voice_head_mlaad.json.
Audio is cached under D:/voiceshield-cache/mlaad (not committed); the report holds aggregates only.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402

from evaluate_audio import binary_metrics, discrete_eer  # noqa: E402
from train_voice_model import C_GRID, FEATURES, MANIFEST, breakdown, fit, labels, load_rows, rounded, to_arrays  # noqa: E402
from voiceshield.audio import MAX_SECONDS, SAMPLE_RATE, decode_to_float32  # noqa: E402
from voiceshield.voice_model import DEFAULT_HEAD, ENCODER_NAME, ENCODER_REVISION, TeamVoiceDetector, WavLMEncoder, window_features  # noqa: E402

from build_voice_dataset import encode_opus  # noqa: E402

REPO = "mueller91/MLAAD"
CACHE = Path(os.environ.get("MLAAD_CACHE", "D:/voiceshield-cache/mlaad"))
CANDIDATE = ROOT / "data/features/voice_head_mlaad.json"
EXTRA_FEATURES = ROOT / "data/features/mlaad-features.npz"
SKIP = {"facebook_mms-tts-rus", "griffin_lim"}
FAMILY_PREFIXES = {  # variants of one system share a family
    "Audio8-TTS": "Audio8", "MOSS-TTS": "MOSS", "Qwen3-TTS": "Qwen3-TTS", "dots.tts": "dots.tts",
    "tts_models_multilingual_multi-dataset_xtts": "XTTS",
}
HELD_OUT_EXTRA = {("kk", "drama-3")}


def family(system: str) -> str:
    for prefix, name in FAMILY_PREFIXES.items():
        if system.startswith(prefix):
            return name
    return system


def list_systems(api) -> list[tuple[str, str]]:
    systems = []
    for language in ("ru", "kk"):
        for entry in api.list_repo_tree(REPO, path_in_repo=f"fake/{language}", repo_type="dataset"):
            name = entry.path.rsplit("/", 1)[-1]
            if name not in SKIP:
                systems.append((language, name))
    return sorted(systems)


def assign(systems: list[tuple[str, str]]) -> dict[tuple[str, str], str]:
    families = sorted({family(s) for _, s in systems if (_, s) not in HELD_OUT_EXTRA})
    held = {f for i, f in enumerate(families) if i % 3 == 0}
    return {(lang, s): ("held_out" if (lang, s) in HELD_OUT_EXTRA or family(s) in held else "train") for lang, s in systems}


def clip_files(api, language: str, system: str, count: int) -> list[str]:
    files = sorted(e.path for e in api.list_repo_tree(REPO, path_in_repo=f"fake/{language}/{system}", repo_type="dataset") if e.path.endswith((".wav", ".mp3", ".flac")))
    stride = max(1, len(files) // count)
    return files[::stride][:count]


def voice_note(path: Path, work: Path, ffmpeg: str) -> bytes:
    samples = decode_to_float32(path.read_bytes(), 8.0)
    encode_opus(samples, SAMPLE_RATE, work / "clip.ogg", ffmpeg)
    return (work / "clip.ogg").read_bytes()


def main() -> int:
    from huggingface_hub import HfApi, hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--clips", type=int, default=40, help="clips per TTS system")
    parser.add_argument("--extra-clip", type=Path, help="one more clip to score with both heads (e.g. the rugpt.io voice note)")
    args = parser.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    work = Path(tempfile.mkdtemp())
    api = HfApi()
    systems = list_systems(api)
    role = assign(systems)
    print("held out:", sorted(f"{l}/{s}" for (l, s), r in role.items() if r == "held_out"), flush=True)

    # 1. download, encode as voice notes, featurise (cached)
    encoder = WavLMEncoder()
    train_feats, held_notes = [], {}
    for language, system in systems:
        notes = []
        for name in clip_files(api, language, system, args.clips):
            local = Path(hf_hub_download(REPO, name, repo_type="dataset", cache_dir=CACHE))
            notes.append(voice_note(local, work, ffmpeg))
        if role[(language, system)] == "train":
            train_feats += [window_features(encoder, decode_to_float32(n, MAX_SECONDS)).astype(np.float32) for n in notes]
        else:
            held_notes[f"{language}/{system}"] = notes
        print(f"  {language}/{system}: {len(notes)} clips -> {role[(language, system)]}", flush=True)
    extra = np.stack(train_feats)
    np.savez(EXTRA_FEATURES, x=extra)

    # 2. retrain exactly like train_voice_model.py, with the MLAAD train-family clips added to train
    rows = load_rows(MANIFEST)
    with np.load(FEATURES) as data:
        cached = {key: data[key] for key in data.files}
    split = {name: [r for r in rows if r["split"] == name] for name in ("train", "dev", "test")}
    x_train, y_train = to_arrays(split["train"], cached)
    x_train = np.concatenate([x_train, extra])
    y_train = np.concatenate([y_train, np.ones(len(extra), dtype=int)])
    x_dev, y_dev = to_arrays(split["dev"], cached)
    search = []
    for layer in range(x_train.shape[1]):
        for c in C_GRID:
            scaler, model = fit(x_train[:, layer], y_train, c)
            eer = discrete_eer(labels(y_dev), model.predict_proba(scaler.transform(x_dev[:, layer]))[:, 1].tolist())
            search.append({"layer": layer, "C": c, "dev_eer": eer["discrete_eer"], "threshold": eer["eer_threshold"]})
    best = min(search, key=lambda s: (s["dev_eer"], s["C"]))
    scaler, model = fit(x_train[:, best["layer"]], y_train, best["C"])
    CANDIDATE.write_text(json.dumps({
        "encoder": ENCODER_NAME, "encoder_revision": ENCODER_REVISION, "layer": best["layer"], "C": best["C"], "threshold": float(best["threshold"]),
        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
        "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
        "trained_on": f"train split + {len(extra)} MLAAD ru/kk clips from train-family TTS systems (scripts/mlaad_experiment.py)",
    }) + "\n", encoding="utf-8")

    # 3. compare both heads on the frozen test split, held-out MLAAD systems and the extra clip
    x_test, y_test = to_arrays(split["test"], cached)
    extra_clip = voice_note(args.extra_clip, work, ffmpeg) if args.extra_clip else None
    report: dict[str, object] = {
        "candidate": {k: best[k] for k in ("layer", "C", "dev_eer")},
        "systems": {f"{l}/{s}": r for (l, s), r in role.items()},
        "mlaad_train_clips": len(extra), "clips_per_system": args.clips, "heads": {},
    }
    for name, head in (("current_head", DEFAULT_HEAD), ("mlaad_head", CANDIDATE)):
        threshold = json.loads(Path(head).read_text(encoding="utf-8"))["threshold"]
        scorer = TeamVoiceDetector(head, encoder=object())
        scores = [round(scorer.probability(f), 4) for f in x_test]
        predicted = ["synthetic" if s >= threshold else "real" for s in scores]
        detector = TeamVoiceDetector(head)
        held = {}
        for system, notes in held_notes.items():
            out = [detector.analyze_telegram_audio(n) for n in notes]
            held[system] = {"detection_rate": round(sum(o["label"] == "possible_synthetic" for o in out) / len(out), 3),
                            "median_score": round(statistics.median(o["score"] for o in out if o["score"] is not None), 3)}
        all_held = [v["detection_rate"] for v in held.values()]
        result = {
            "test": {"metrics_at_frozen_threshold": rounded(binary_metrics(labels(y_test), predicted)),
                     "eer": round(discrete_eer(labels(y_test), scores)["discrete_eer"], 4), **breakdown(split["test"], scores, threshold)},
            "held_out_mlaad": held,
            "held_out_mean_detection": round(sum(all_held) / len(all_held), 3),
        }
        if extra_clip is not None:
            result["extra_clip"] = detector.analyze_telegram_audio(extra_clip)
        report["heads"][name] = result
        m = result["test"]["metrics_at_frozen_threshold"]
        print(name, "test acc", m["accuracy"], "EER", result["test"]["eer"], "real recall", m["real_recall"],
              "held-out MLAAD", result["held_out_mean_detection"], "extra", result.get("extra_clip"), flush=True)
    shutil.rmtree(work, ignore_errors=True)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
