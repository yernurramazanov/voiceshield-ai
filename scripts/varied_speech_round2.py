"""Second round of scripts/varied_speech_experiment.py: more VITS voices and richer pooling.

  python scripts/varied_speech_round2.py collect
  python scripts/varied_speech_round2.py extract --shard 0/2
  python scripts/varied_speech_round2.py train --output evaluation/audio/varied-speech-round2.json
  python scripts/varied_speech_round2.py band --output evaluation/audio/second-opinion-band.json

Round 1 fixed everyday recordings and modern TTS but missed older Piper (VITS) speech, so it failed its
rule. Round 2 adds to training: Piper denis/dmitri/issai/libritts_r with varied speed and noise; to dev2:
Piper kristin. The head may use mean + standard deviation over time, and more than one WavLM layer.

Round-1 `fresh` and the old test were already seen, so a new group, `confirm`, decides: real clips from
corpus files not used before, other clips of held-out TTS families, MLAAD systems not used before from
those families, and Piper irina. Speakers of Golos and KSC2 are not labelled, so overlap cannot be
excluded there. Nothing is selected on fresh, confirm or the old test.

Selection: lowest mean EER over four parts: leave-source-out predictions on old train clips and on new
train clips, dev, and dev2. Threshold as in round 1 (at most 4% of real clips flagged on dev and dev2).

Adoption rule, written before any round-2 result:
  1. confirm: EER lower and synthetic detection higher than the current head;
  2. confirm: false alarms on real speech no worse than the current head;
  3. old test: false alarms on real speech no worse, and EER at most 0.01 worse.
One candidate is tested. There is no third round on these groups.

`band` was added later, when the rejected head became a second opinion that does not affect the verdict. It
applies the rule of voice_uncertain_band.py to real clips of dev and dev2 and writes the head the bot ships.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import sys

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    if "train" in sys.argv[1:2]:
        os.environ.setdefault(_name, "1")  # the grid runs in parallel processes

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import varied_speech_experiment as r1  # noqa: E402

CACHE = r1.CACHE
CANDIDATE = ROOT / "data/features/voice_head_round2.json"
REAL = [
    ("confirm", "ru", "common-voice-ru", r1.CV, "ru/test-00004", 100),
    ("confirm", "ru", "golos-crowd", r1.GOLOS, "data/test-00000", 100),
    ("confirm", "kk", "ksc2-conversation", r1.KAZ, "ksc2_conversation/test-00001", 100),
    ("confirm", "en", "common-voice-en", r1.CV, "en/test-00009", 100),
]
# group, voice, language, clips, speakers
PIPER = [
    ("train2", "ru_RU-denis-medium", "ru", 100, None), ("train2", "ru_RU-dmitri-medium", "ru", 100, None),
    ("train2", "kk_KZ-issai-high", "kk", 120, 6), ("train2", "en_US-libritts_r-medium", "en", 120, 900),
    ("dev2", "en_US-kristin-medium", "en", 50, None), ("confirm", "ru_RU-irina-medium", "ru", 60, None),
]
GRID_LAYERS = [(l,) for l in range(2, 11)] + [(3, 5), (3, 8), (2, 4, 6, 8)]


def texts(language: str, group: str) -> list[str]:
    if language == "en":
        base = ROOT / "data/raw/librispeech/LibriSpeech/dev-clean"
        speakers = sorted(p for p in base.iterdir() if p.is_dir())[::2]  # the round-1 training speakers
        lines = [line.split(" ", 1)[1].lower() for s in speakers for t in sorted(s.rglob("*.trans.txt")) for line in t.read_text(encoding="utf-8").splitlines()]
        lines = lines[::2] if group == "train2" else lines[1::2]
    else:
        from build_voice_dataset import read_fleurs
        rows = read_fleurs(ROOT / "data/raw/fleurs", language, "train" if group == "train2" else "test")
        lines = sorted({r["text"] for r in rows})
    lines = [t for t in lines if 30 <= len(t) <= 160]
    random.Random(2026).shuffle(lines)
    return lines


def collect_piper() -> None:
    import io
    import wave
    from piper import PiperVoice, SynthesisConfig

    ffmpeg = shutil.which("ffmpeg")
    for group, name, language, count, speakers in PIPER:
        rng = random.Random(f"round2-{name}")
        voice = PiperVoice.load(ROOT / "models/piper" / f"{name}.onnx", espeak_data_dir="D:/voiceshield-cache/espeak-ng-data")

        def items():
            for text in texts(language, group):
                plain = group != "train2"  # dev and confirm use Piper's normal settings
                config = SynthesisConfig(speaker_id=rng.randrange(speakers) if speakers else None,
                                         length_scale=None if plain else rng.uniform(0.85, 1.25),
                                         noise_scale=None if plain else rng.uniform(0.3, 0.9))
                chunks = list(voice.synthesize(text, syn_config=config))
                buffer = io.BytesIO()
                with wave.open(buffer, "wb") as wav:
                    wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(chunks[0].sample_rate)  # noqa: E702
                    wav.writeframes(b"".join(c.audio_int16_bytes for c in chunks))
                yield buffer.getvalue()
        print(group, name, r1.save_notes(items(), CACHE / group / "synthetic" / language / f"piper-{name}", ffmpeg, count), flush=True)


def collect_mlaad(job) -> str:
    from huggingface_hub import HfApi, hf_hub_download
    from mlaad_experiment import REPO, clip_files

    language, system, count, used = job
    folder = CACHE / "confirm" / "synthetic" / language / "".join(c if c.isalnum() or c in "._-" else "_" for c in system)
    files = clip_files(HfApi(), language, system, 10**6)
    if used:
        before = set(clip_files(HfApi(), language, system, used))
        files = [f for f in files if f not in before]
    files = files[:: max(1, len(files) // count)][:count]
    r1.save_notes((Path(hf_hub_download(REPO, f, repo_type="dataset", cache_dir=r1.MLAAD_CACHE)).read_bytes() for f in files), folder, shutil.which("ffmpeg"), count)
    return f"confirm {language}/{system}: {len(list(folder.glob('*.ogg')))}"


def collect() -> None:
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import HfApi
    from mlaad_experiment import REPO

    groups = json.loads((CACHE / "tts-groups.json").read_text(encoding="utf-8"))
    jobs = [(k[:2], k[3:], 15, 40) for k, g in groups.items() if g == "fresh" and k[:2] != "en"]
    fresh = {r1.family(k[3:]) for k, g in groups.items() if g == "fresh"}
    english = [e.path.rsplit("/", 1)[-1] for e in HfApi().list_repo_tree(REPO, path_in_repo="fake/en", repo_type="dataset")]
    jobs += [("en", s, 10, 0) for s in sorted(english) if not r1.SKIP_TTS.search(s) and r1.family(s) in fresh and f"en/{s}" not in groups]

    def guarded(task):
        function, args = task
        try:
            return function(*args)
        except Exception as exc:
            return f"FAILED {args}: {type(exc).__name__} {str(exc)[:200]}"

    ffmpeg = shutil.which("ffmpeg")
    with ThreadPoolExecutor(6) as pool:
        pending = pool.map(guarded, [(r1.collect_real, (j, ffmpeg)) for j in REAL] + [(collect_mlaad, (j,)) for j in jobs])
        collect_piper()
        for line in pending:
            print(line, flush=True)


def inputs() -> list[tuple[str, Path]]:
    from train_voice_model import MANIFEST, load_rows
    old = [("manifest/" + r["sample_id"], MANIFEST.parent / r["path"]) for r in load_rows(MANIFEST)]
    return old + [(p.relative_to(CACHE).as_posix(), p) for p in r1.clips()]


def layer_stats(encoder, samples):
    """(layers, 2, hidden): mean and standard deviation over time for the first 4-second window."""
    from voiceshield.audio import SAMPLE_RATE, condition_audio
    from voiceshield.voice_model import WINDOW_SECONDS

    window = condition_audio(samples[: int(WINDOW_SECONDS * SAMPLE_RATE)], SAMPLE_RATE)
    torch = encoder._torch
    with torch.no_grad():
        hidden = encoder._model(**encoder._extractor(window, sampling_rate=SAMPLE_RATE, return_tensors="pt"), output_hidden_states=True).hidden_states
    return torch.stack([torch.stack([h[0].mean(0), h[0].std(0, unbiased=False)]) for h in hidden]).numpy().astype(np.float32)


def extract(shard: str) -> None:
    import torch
    from voiceshield.audio import MAX_SECONDS, decode_to_float32
    from voiceshield.voice_model import WavLMEncoder

    index, total = map(int, shard.split("/"))
    torch.set_num_threads(max(1, 6 // total))
    folder = CACHE / "stats"
    folder.mkdir(exist_ok=True)
    have = set()
    for file in folder.glob("*.npz"):
        with np.load(file) as data:
            have.update(data.files)
    todo = [(k, p) for k, p in inputs() if k not in have][index::total]
    encoder, part = WavLMEncoder(), {}
    for n, (key, path) in enumerate(todo, 1):
        part[key] = layer_stats(encoder, decode_to_float32(path.read_bytes(), MAX_SECONDS))
        if len(part) == 400 or n == len(todo):  # small files, so a stop loses little and nothing is rewritten
            np.savez(folder / f"{index}of{total}-{os.getpid()}-{n:05d}.npz", **part)
            part = {}
            print(f"shard {shard}: {n}/{len(todo)}", flush=True)


def vector(x, layers, pooling):
    return np.concatenate([x[:, l, 0] for l in layers] + ([x[:, l, 1] for l in layers] if pooling == "mean_std" else []), axis=1)


def train(output: Path | None) -> None:
    from joblib import Parallel, delayed
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler
    from train_voice_model import MANIFEST, load_rows
    from voiceshield.voice_model import DEFAULT_HEAD, ENCODER_NAME, ENCODER_REVISION, TeamVoiceDetector

    stats = {}
    for file in (CACHE / "stats").glob("*.npz"):
        with np.load(file) as data:
            stats.update({k: data[k] for k in data.files})
    wanted = inputs()
    missing = sum(k not in stats for k, _ in wanted)
    if missing:
        raise SystemExit(f"{missing} clips have no features yet; run extract")
    rows = load_rows(MANIFEST)
    sets = {}
    for name in ("train", "dev", "test"):
        part = [r for r in rows if r["split"] == name]
        sets[name] = (np.stack([stats["manifest/" + r["sample_id"]] for r in part]), np.array([r["label"] == "synthetic" for r in part], int),
                      [f"{r['language']}/{r.get('generator_group_id') or r['source']}" for r in part])
    for name in ("train2", "dev2", "fresh", "confirm"):
        keys = [k for k, _ in wanted if k.startswith(name + "/")]
        sets[name] = (np.stack([stats[k] for k in keys]), np.array([k.split("/")[1] == "synthetic" for k in keys], int), ["/".join(k.split("/")[2:4]) for k in keys])
    del stats
    x = np.concatenate([sets["train"][0], sets["train2"][0]])
    y = np.concatenate([sets["train"][1], sets["train2"][1]])
    keys = sets["train"][2] + sets["train2"][2]
    old = np.arange(len(y)) < len(sets["train"][1])
    cells, inverse, count = np.unique([f"{k[:2]}{l}" for k, l in zip(keys, y)], return_inverse=True, return_counts=True)
    weight = len(y) / len(cells) / count[inverse]
    sources = np.unique([k.replace("piper-ru-denis", "piper-ru_RU-denis-medium").replace("piper-ru-dmitri", "piper-ru_RU-dmitri-medium").replace("piper-kk-issai", "piper-kk_KZ-issai-high") for k in keys], return_inverse=True)[1]
    folds = list(StratifiedGroupKFold(4, shuffle=True, random_state=0).split(keys, y, sources))

    def fit(data, index, c):
        scaler = StandardScaler().fit(data[index])
        return scaler, LogisticRegression(C=c, max_iter=1000, tol=1e-3).fit(scaler.transform(data[index]), y[index], sample_weight=weight[index])

    def evaluate(data, dev, dev2, layers, pooling, c):
        held = np.zeros(len(y))
        for a, b in folds:
            scaler, model = fit(data, a, c)
            held[b] = model.decision_function(scaler.transform(data[b]))
        scaler, model = fit(data, np.arange(len(y)), c)
        parts = [r1.eer(y[old], held[old]), r1.eer(y[~old], held[~old]), r1.eer(sets["dev"][1], model.decision_function(scaler.transform(dev))),
                 r1.eer(sets["dev2"][1], model.decision_function(scaler.transform(dev2)))]
        return {"layers": list(layers), "pooling": pooling, "C": c, "mean": round(float(np.mean(parts)), 4),
                "cv_old": round(parts[0], 4), "cv_new": round(parts[1], 4), "dev": round(parts[2], 4), "dev2": round(parts[3], 4)}

    jobs = [(vector(x, l, p), vector(sets["dev"][0], l, p), vector(sets["dev2"][0], l, p), l, p) for l in GRID_LAYERS for p in ("mean", "mean_std")]
    results = Parallel(n_jobs=6, prefer="threads")(delayed(evaluate)(*j, c) for j in jobs for c in (0.0003, 0.001, 0.01))
    results.sort(key=lambda r: (r["mean"], r["C"]))
    for line in results[:8]:
        print(line, flush=True)
    best = results[0]
    data = vector(x, best["layers"], best["pooling"])
    scaler, model = fit(data, np.arange(len(y)), best["C"])
    score = lambda part: np.round(model.predict_proba(scaler.transform(vector(part, best["layers"], best["pooling"])))[:, 1], 4)  # noqa: E731
    threshold = r1.threshold_for([score(sets[n][0])[sets[n][1] == 0] for n in ("dev", "dev2")])
    CANDIDATE.write_text(json.dumps({
        "encoder": ENCODER_NAME, "encoder_revision": ENCODER_REVISION, "layers": best["layers"], "pooling": best["pooling"], "C": best["C"], "threshold": threshold,
        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(), "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
        "trained_on": "train split + varied real speech, modern TTS and extra Piper voices (scripts/varied_speech_round2.py)",
    }) + "\n", encoding="utf-8")

    current = TeamVoiceDetector(DEFAULT_HEAD, encoder=object())
    report = {"selected": {**best, "threshold": threshold}, "top_candidates": results[:8],
              "clips": {n: {"real": int((s[1] == 0).sum()), "synthetic": int(s[1].sum())} for n, s in sets.items()}, "heads": {}}
    for name, scorer, limit in (("current_head", lambda part: np.array([round(current.probability(f[:, 0]), 4) for f in part]), current.head["threshold"]), ("round2_head", score, threshold)):
        result = {}
        for split in ("test", "fresh", "confirm"):
            part, truth, names = sets[split]
            s = scorer(part)
            languages = np.array([k[:2] for k in names])
            result[split] = {"eer": round(r1.eer(truth, s), 4), "false_alarms": round(float((s[truth == 0] >= limit).mean()), 4), "detected": round(float((s[truth == 1] >= limit).mean()), 4),
                             "by_language": {l: {"false_alarms": round(float((s[(truth == 0) & (languages == l)] >= limit).mean()), 4), "detected": round(float((s[(truth == 1) & (languages == l)] >= limit).mean()), 4)} for l in ("ru", "kk", "en")},
                             "by_source": r1.source_rates(names, s, truth, limit)}
            print(name, split, {k: v for k, v in result[split].items() if k != "by_source"}, flush=True)
        report["heads"][name] = result
    a, b = report["heads"]["current_head"], report["heads"]["round2_head"]
    report["rule"] = {
        "confirm_eer_lower_and_detection_higher": b["confirm"]["eer"] < a["confirm"]["eer"] and b["confirm"]["detected"] > a["confirm"]["detected"],
        "confirm_false_alarms_no_worse": b["confirm"]["false_alarms"] <= a["confirm"]["false_alarms"],
        "old_test_false_alarms_no_worse": b["test"]["false_alarms"] <= a["test"]["false_alarms"],
        "old_test_eer_at_most_0.01_worse": b["test"]["eer"] <= a["test"]["eer"] + 0.01,
    }
    report["adopt"] = all(report["rule"].values())
    print("rule", report["rule"], "adopt", report["adopt"], flush=True)
    if output:
        output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def band(output: Path | None) -> None:
    from voice_uncertain_band import choose_low, shares
    from voiceshield.voice_model import SECOND_OPINION_HEAD, TeamVoiceDetector
    from train_voice_model import MANIFEST, load_rows

    detector = TeamVoiceDetector(CANDIDATE, encoder=object())
    split = {"manifest/" + r["sample_id"]: f"{r['split']}/{'synthetic' if r['label'] == 'synthetic' else 'real'}" for r in load_rows(MANIFEST)}
    groups = {}
    for file in (CACHE / "stats").glob("*.npz"):
        with np.load(file) as data:
            for key in data.files:
                group = split.get(key) or "/".join(key.split("/")[:2])
                if not group.startswith("train"):
                    groups.setdefault(group, []).append(round(detector.probability(data[key]), 4))
    threshold = detector.head["threshold"]
    low = choose_low(groups["dev/real"] + groups["dev2/real"], threshold)
    SECOND_OPINION_HEAD.write_text(json.dumps({**detector.head, "not_sure_from": low}) + "\n", encoding="utf-8")
    report = {"rule": "smallest low (step 0.01) with at most 10% of real dev and dev2 clips in [low, threshold)", "low": low, "threshold": threshold,
              "groups": {name: shares(scores, low, threshold) for name, scores in sorted(groups.items())}}
    print(json.dumps(report, indent=1))
    if output:
        output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("collect", "extract", "train", "band"))
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    {"collect": collect, "extract": lambda: extract(args.shard), "train": lambda: train(args.output), "band": lambda: band(args.output)}[args.command]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
