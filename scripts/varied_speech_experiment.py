"""Experiment: modern TTS *and* varied real speech added to the voice model's training data.

  python scripts/varied_speech_experiment.py collect             # public clips -> voice notes (cached)
  python scripts/varied_speech_experiment.py extract --shard 0/2 # WavLM features, one process per shard
  python scripts/varied_speech_experiment.py train --output evaluation/audio/varied-speech-experiment.json

Why: scripts/mlaad_experiment.py added 680 synthetic clips and no real ones. Modern TTS detection rose
from 31% to 99%, but real people were flagged more often. Here every language also gets real speech
from several recording chains, plus new dev and test groups with modern TTS and everyday recordings.

Clips go to train2 / dev2 / fresh. A TTS family, and a speaker where the corpus identifies speakers,
is in one group only. `fresh` is scored once, after layer, C and threshold are fixed on dev + dev2.
Caveat: the nine ru/kk MLAAD systems in `fresh` were also the held-out check on 2026-12-16; the English
systems and all real clips in `fresh` are new.

Selection: lowest mean of (dev EER, dev2 EER). Threshold: lowest value with at most 4% of real clips
flagged on dev and on dev2 separately.

Adoption rule, written before any result:
  1. fresh: EER lower and synthetic detection higher than the current head;
  2. fresh: false alarms on real speech no worse than the current head;
  3. old test: false alarms on real speech no worse, and EER at most 0.01 worse.
(3) allows 0.01 EER, unlike earlier experiments, because the old test has no modern TTS. This
relaxation was decided before the run.

Audio stays in D:/voiceshield-cache/varied (not committed); reports hold aggregates only.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402

CACHE = Path(os.environ.get("VARIED_CACHE", "D:/voiceshield-cache/varied"))
HF_CACHE = "D:/voiceshield-cache/hf"
MLAAD_CACHE = "D:/voiceshield-cache/mlaad"
CANDIDATE = ROOT / "data/features/voice_head_varied.json"
CLIP_SECONDS = 8.0
MAX_REAL_FLAGGED = 0.04

CV, GOLOS, FAR = "fixie-ai/common_voice_17_0", "bond005/sberdevices_golos_10h_crowd", "bond005/sberdevices_golos_100h_farfield"
RULS, POD, KAZ = "istupakov/russian_librispeech", "bond005/podlodka_speech", "meetkai/kazakh-asr-eval"
# group, language, source name, repo, file prefix, clips
REAL = [
    ("train2", "ru", "common-voice-ru", CV, "ru/train-00000", 120),
    ("train2", "ru", "golos-crowd", GOLOS, "data/train-00000", 120),
    ("train2", "ru", "ruls-audiobooks", RULS, "data/train-00000", 120),
    ("train2", "kk", "ksc2-read", KAZ, "ksc2_read/test-00000", 120),
    ("train2", "kk", "ksc2-broadcast", KAZ, "ksc2_broadcast/test-00000", 120),
    ("train2", "en", "common-voice-en", CV, "en/train-00000", 120),
    ("dev2", "ru", "golos-crowd", GOLOS, "data/validation-00000", 60),
    ("dev2", "ru", "common-voice-ru", CV, "ru/validation-00000", 60),
    ("dev2", "kk", "ksc2-parliament", KAZ, "ksc2_parliament/test-00000", 80),
    ("dev2", "en", "common-voice-en", CV, "en/validation-00000", 60),
    ("fresh", "ru", "common-voice-ru", CV, "ru/test-00000", 100),
    ("fresh", "ru", "golos-farfield", FAR, "data/test-00000", 100),
    ("fresh", "ru", "podlodka-podcast", POD, "data/test-00000", 20),
    ("fresh", "kk", "ksc2-conversation", KAZ, "ksc2_conversation/test-00000", 120),
    ("fresh", "en", "common-voice-en", CV, "en/test-00000", 100),
]
SKIP_TTS = re.compile(r"mms-tts|griffin_lim|tts_models_en_|africa-tts|RVC")
ALIASES = {"openaudio": "fish", "hume": "tada", "dramabox": "drama", "echo": "echotts", "suno": "bark", "zonos": "zonos"}
TTS_CLIPS = {"ru": 40, "kk": 40, "en": 12}


def family(system: str) -> str:
    """Rough system family: first word without version numbers, vendor prefixes and 'TTS'."""
    name = system.lower().replace("microsoft ", "").replace("microsoft_", "").replace("tts_models_multilingual_multi-dataset_", "")
    word = re.match(r"[a-z]+", name)
    word = re.sub(r"(?<=.)tts$", "", word.group(0)) if word else name
    return ALIASES.get(word, word)


def assign_tts(systems: list[tuple[str, str]], held_before: set[str]) -> dict[tuple[str, str], str]:
    """Family -> group. Families held out on 2026-12-16 stay out of training in every language."""
    families = sorted({family(s) for _, s in systems})
    group = {f: "fresh" for f in families if f in held_before}
    ru_kk = {family(s) for lang, s in systems if lang != "en"}
    for i, f in enumerate(sorted(ru_kk - set(group))):
        group[f] = "dev2" if i % 4 == 3 else "train2"
    for i, f in enumerate(f for f in families if f not in group):
        group[f] = ("train2", "fresh", "train2", "dev2")[i % 4]
    return {(lang, s): group[family(s)] for lang, s in systems}


def save_notes(items, folder: Path, ffmpeg: str, count: int) -> int:
    from build_voice_dataset import encode_opus
    from voiceshield.audio import SAMPLE_RATE, decode_to_float32

    folder.mkdir(parents=True, exist_ok=True)
    done = len(list(folder.glob("*.ogg")))
    if done >= count:
        return done
    done = 0
    for data in items:
        try:
            samples = decode_to_float32(data, CLIP_SECONDS)
        except (ValueError, RuntimeError):
            continue
        if len(samples) < 2 * SAMPLE_RATE:
            continue
        partial = folder / f"{done:03d}.part.ogg"
        encode_opus(samples, SAMPLE_RATE, partial, ffmpeg)
        partial.replace(folder / f"{done:03d}.ogg")
        done += 1
        if done == count:
            break
    return done


def real_items(repo: str, prefix: str, count: int):
    """Audio bytes spread over the file, one clip per speaker where speakers are given."""
    from huggingface_hub import HfApi, HfFileSystem, hf_hub_download
    import pyarrow.parquet as pq

    folder = prefix.rsplit("/", 1)[0]
    name = next(e.path for e in HfApi().list_repo_tree(repo, path_in_repo=folder, repo_type="dataset") if e.path.startswith(prefix))
    with HfFileSystem().open(f"datasets/{repo}/{name}") as remote:
        groups = pq.ParquetFile(remote).num_row_groups
    handle = HfFileSystem().open(f"datasets/{repo}/{name}") if groups >= 8 else hf_hub_download(repo, name, repo_type="dataset", cache_dir=HF_CACHE)
    table = pq.ParquetFile(handle)
    speaker = next((c for c in ("client_id", "speaker_id") if c in table.schema_arrow.names), None)
    seen = set()
    wanted_groups = range(0, groups, max(1, groups // 8)) if groups >= 8 else range(groups)
    per_group = -(-count * 3 // (2 * len(wanted_groups)))  # spare clips for short or broken ones
    for g in wanted_groups:
        rows = table.read_row_group(g, columns=["audio"] + ([speaker] if speaker else []))
        taken = 0
        step = 1 if speaker else max(1, rows.num_rows // per_group)
        for i in range(0, rows.num_rows, step):
            if taken == per_group:
                break
            who = rows[speaker][i].as_py() if speaker else None
            if who is not None and who in seen:
                continue
            seen.add(who)
            taken += 1
            yield rows["audio"][i].as_py()["bytes"]


def collect_real(job, ffmpeg) -> str:
    group, language, source, repo, prefix, count = job
    folder = CACHE / group / "real" / language / source
    if len(list(folder.glob("*.ogg"))) >= count:
        return f"{group} real {source}: cached"
    return f"{group} real {source}: {save_notes(real_items(repo, prefix, count), folder, ffmpeg, count)}"


def collect_librispeech(ffmpeg) -> str:
    base = ROOT / "data/raw/librispeech/LibriSpeech/dev-clean"
    speakers = sorted(p for p in base.iterdir() if p.is_dir())
    out = []
    for group, part, count in (("train2", speakers[::2], 120), ("fresh", speakers[1::2], 100)):
        per = -(-count // len(part))
        files = [f for s in part for f in sorted(s.rglob("*.flac"))[:: max(1, len(list(s.rglob('*.flac'))) // per)][:per]]
        out.append(f"{group} {save_notes((f.read_bytes() for f in files), CACHE / group / 'real' / 'en' / 'librispeech', ffmpeg, count)}")
    return "librispeech: " + ", ".join(out)


def collect_tts(job, ffmpeg) -> str:
    from huggingface_hub import HfApi, hf_hub_download
    from mlaad_experiment import REPO, clip_files

    (language, system), group = job
    count = TTS_CLIPS[language]
    folder = CACHE / group / "synthetic" / language / re.sub(r"[^A-Za-z0-9._-]", "_", system)
    if len(list(folder.glob("*.ogg"))) < count:
        files = clip_files(HfApi(), language, system, count)
        save_notes((Path(hf_hub_download(REPO, f, repo_type="dataset", cache_dir=MLAAD_CACHE)).read_bytes() for f in files), folder, ffmpeg, count)
    return f"{group} tts {language}/{system}: {len(list(folder.glob('*.ogg')))}"


def collect() -> None:
    from huggingface_hub import HfApi
    from mlaad_experiment import REPO

    ffmpeg = shutil.which("ffmpeg")
    api = HfApi()
    systems = [(lang, e.path.rsplit("/", 1)[-1]) for lang in ("ru", "kk", "en") for e in api.list_repo_tree(REPO, path_in_repo=f"fake/{lang}", repo_type="dataset")]
    systems = sorted(x for x in systems if not SKIP_TTS.search(x[1]))
    earlier = json.loads((ROOT / "evaluation/audio/mlaad-experiment.json").read_text(encoding="utf-8"))["systems"]
    held_before = {family(k.split("/", 1)[1]) for k, v in earlier.items() if v == "held_out"}
    role = assign_tts(systems, held_before)
    # English has ~130 systems: one system per family is enough.
    english = {}
    for (lang, s), g in role.items():
        if lang == "en":
            english.setdefault(family(s), ((lang, s), g))
    chosen = [(k, g) for k, g in role.items() if k[0] != "en"] + list(english.values())
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "tts-groups.json").write_text(json.dumps({f"{l}/{s}": g for (l, s), g in chosen}, indent=1), encoding="utf-8")

    def guarded(task):
        function, job = task
        try:
            return function(job, ffmpeg) if job else function(ffmpeg)
        except Exception as exc:  # one broken source must not stop the rest; counts are checked in train
            return f"FAILED {job}: {type(exc).__name__} {str(exc)[:200]}"

    tasks = [(collect_librispeech, None)] + [(collect_real, j) for j in REAL] + [(collect_tts, j) for j in chosen]
    with ThreadPoolExecutor(6) as pool:
        for line in pool.map(guarded, tasks):
            print(line, flush=True)


def clips() -> list[Path]:
    return sorted(p for p in CACHE.glob("*/*/*/*/*.ogg") if not p.name.endswith(".part.ogg"))


def extract(shard: str) -> None:
    import torch
    from voiceshield.audio import MAX_SECONDS, decode_to_float32
    from voiceshield.voice_model import WavLMEncoder, window_features

    index, total = map(int, shard.split("/"))
    torch.set_num_threads(max(1, 6 // total))
    target = CACHE / f"features-{index}of{total}.npz"
    cached = {}
    if target.exists():
        with np.load(target) as data:
            cached = {k: data[k] for k in data.files}
    todo = [p for p in clips()[index::total] if p.relative_to(CACHE).as_posix() not in cached]
    encoder = WavLMEncoder()
    for n, path in enumerate(todo, 1):
        cached[path.relative_to(CACHE).as_posix()] = window_features(encoder, decode_to_float32(path.read_bytes(), MAX_SECONDS)).astype(np.float32)
        if n % 200 == 0 or n == len(todo):
            np.savez(target, **cached)
            print(f"shard {shard}: {n}/{len(todo)}", flush=True)


def eer(y, s) -> float:
    from evaluate_audio import discrete_eer
    from train_voice_model import labels
    return discrete_eer(labels(y), list(map(float, s)))["discrete_eer"]


def threshold_for(real_sets) -> float:
    """Lowest threshold (4 decimals) flagging at most MAX_REAL_FLAGGED of every real dev set."""
    need = 0.0
    for scores in real_sets:
        ordered = np.sort(scores)[::-1]
        need = max(need, float(ordered[int(MAX_REAL_FLAGGED * len(ordered))]) + 1e-4)
    return round(need, 4)


def source_rates(keys, scores, y, threshold):
    buckets = defaultdict(list)
    for key, score, label in zip(keys, scores, y):
        buckets[(int(label), key)].append(score >= threshold)
    return {("detected " if l else "false alarms ") + k: {"clips": len(v), "rate": round(float(np.mean(v)), 4)} for (l, k), v in sorted(buckets.items())}


def train(output: Path | None) -> None:
    from joblib import Parallel, delayed
    from train_voice_model import FEATURES, MANIFEST, load_rows, to_arrays
    from voiceshield.voice_model import DEFAULT_HEAD, ENCODER_NAME, ENCODER_REVISION, TeamVoiceDetector

    new = {}
    for file in CACHE.glob("features-*.npz"):
        with np.load(file) as data:
            new.update({k: data[k] for k in data.files})
    missing = [p for p in clips() if p.relative_to(CACHE).as_posix() not in new]
    if missing:
        raise SystemExit(f"{len(missing)} clips have no features yet; run extract")
    with np.load(FEATURES) as data:
        cached = {k: data[k] for k in data.files}
    rows = load_rows(MANIFEST)

    sets = {}
    for name in ("train", "dev", "test"):
        part = [r for r in rows if r["split"] == name]
        x, y = to_arrays(part, cached)
        sets[name] = (x, y, [f"{r['language']}/{r.get('generator_group_id') or r['source']}" for r in part])
    for name in ("train2", "dev2", "fresh"):
        keys = sorted(k for k in new if k.startswith(name + "/"))
        sets[name] = (np.stack([new[k] for k in keys]), np.array([k.split("/")[1] == "synthetic" for k in keys], dtype=int),
                      ["/".join(k.split("/")[2:4]) for k in keys])
        print(name, "real", int((sets[name][1] == 0).sum()), "synthetic", int(sets[name][1].sum()), flush=True)

    x_train = np.concatenate([sets["train"][0], sets["train2"][0]])
    y_train = np.concatenate([sets["train"][1], sets["train2"][1]])
    # Every language x label cell gets the same total weight, so no language pairs with one label.
    cells = [f"{k.split('/')[0]}{l}" for k, l in zip(sets["train"][2] + sets["train2"][2], y_train)]
    count = {c: cells.count(c) for c in set(cells)}
    weight = np.array([len(cells) / len(count) / count[c] for c in cells])

    def run(layer, c):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler().fit(x_train[:, layer])
        model = LogisticRegression(C=c, max_iter=3000).fit(scaler.transform(x_train[:, layer]), y_train, sample_weight=weight)
        score = lambda x: model.predict_proba(scaler.transform(x[:, layer]))[:, 1]  # noqa: E731
        d1, d2 = score(sets["dev"][0]), score(sets["dev2"][0])
        e1, e2 = eer(sets["dev"][1], d1), eer(sets["dev2"][1], d2)
        return {"layer": layer, "C": c, "dev_eer": e1, "dev2_eer": e2, "mean": (e1 + e2) / 2,
                "threshold": threshold_for([d1[sets["dev"][1] == 0], d2[sets["dev2"][1] == 0]])}, scaler, model

    grid = [(layer, c) for layer in range(x_train.shape[1]) for c in (0.0003, 0.001, 0.01, 0.1)]
    results = Parallel(n_jobs=4, prefer="threads")(delayed(run)(*g) for g in grid)
    best, scaler, model = min(results, key=lambda r: (r[0]["mean"], r[0]["C"]))
    print("best", best, flush=True)
    CANDIDATE.write_text(json.dumps({
        "encoder": ENCODER_NAME, "encoder_revision": ENCODER_REVISION, "layer": best["layer"], "C": best["C"], "threshold": best["threshold"],
        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(), "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
        "trained_on": "train split + varied real speech and modern TTS (scripts/varied_speech_experiment.py, evaluation/audio/DATASET.md)",
    }) + "\n", encoding="utf-8")

    report = {"selected": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in best.items()},
              "clips": {n: {"real": int((s[1] == 0).sum()), "synthetic": int(s[1].sum())} for n, s in sets.items()},
              "tts_groups": json.loads((CACHE / "tts-groups.json").read_text(encoding="utf-8")), "heads": {}}
    for name, path in (("current_head", DEFAULT_HEAD), ("varied_head", CANDIDATE)):
        detector = TeamVoiceDetector(path, encoder=object())
        threshold = detector.head["threshold"]
        result = {}
        for split in ("dev2", "test", "fresh"):
            x, y, keys = sets[split]
            s = np.array([round(detector.probability(f), 4) for f in x])
            languages = np.array([k.split("/")[0] for k in keys])

            def rate(mask):  # None when a group is empty (no Kazakh TTS in dev2)
                return round(float((s[mask] >= threshold).mean()), 4) if mask.any() else None

            result[split] = {"eer": round(eer(y, s), 4), "false_alarms": round(float((s[y == 0] >= threshold).mean()), 4), "detected": round(float((s[y == 1] >= threshold).mean()), 4),
                             "by_language": {l: {"false_alarms": rate((y == 0) & (languages == l)), "detected": rate((y == 1) & (languages == l))} for l in ("ru", "kk", "en")},
                             "by_source": source_rates(keys, s, y, threshold)}
            print(name, split, {k: v for k, v in result[split].items() if k != "by_source"}, flush=True)
        report["heads"][name] = result
    old, cand = report["heads"]["current_head"], report["heads"]["varied_head"]
    report["rule"] = {
        "fresh_eer_lower_and_detection_higher": cand["fresh"]["eer"] < old["fresh"]["eer"] and cand["fresh"]["detected"] > old["fresh"]["detected"],
        "fresh_false_alarms_no_worse": cand["fresh"]["false_alarms"] <= old["fresh"]["false_alarms"],
        "old_test_false_alarms_no_worse": cand["test"]["false_alarms"] <= old["test"]["false_alarms"],
        "old_test_eer_at_most_0.01_worse": cand["test"]["eer"] <= old["test"]["eer"] + 0.01,
    }
    report["adopt"] = all(report["rule"].values())
    print("rule", report["rule"], "adopt", report["adopt"], flush=True)
    if output:
        output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("collect", "extract", "train"))
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "collect":
        collect()
    elif args.command == "extract":
        extract(args.shard)
    else:
        train(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
