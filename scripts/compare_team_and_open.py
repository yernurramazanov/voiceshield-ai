"""Does the team's voice model suffice on its own? Both bot models on the same clips, through the bot's code.

  python scripts/compare_team_and_open.py time                       # first, on an otherwise idle computer
  python scripts/compare_team_and_open.py score --model open --shard 0/2    # likewise 1/2, and --model team
  python scripts/compare_team_and_open.py report --output evaluation/audio/team-and-open.json

`open` is tropa-voice-mini, `team` is the retrained head (voice_head_vote.json). Both are used as shipped, with their own
thresholds. Nothing is trained or tuned here. Clips are a fixed random sample with a cap per source:

  familiar    new clips from corpora that are also in the team model's training data (`confirm` group and
              LibriSpeech with other speakers); synthetic clips from held-out TTS families
  unfamiliar  `fresh` group: real recordings of kinds never in its training (Russian far-field and podcast; no
              Kazakh or English was available) and MLAAD systems from held-out families
  old_test    test split of the team data set: new speakers and generators, clean read speech and older TTS

Some of these clips were used in earlier reports on the team model, but not to choose its weights or threshold.
The authors of tropa-voice-mini do not disclose their training data, so it may know some of them.

Rule, written before any clip was scored by the open model:
  The team model suffices alone if, in EACH of the three groups, it flags at most 2 points more real clips and
  catches at most 2 points fewer synthetic clips than the open model. Otherwise the open model keeps deciding.
Also reported, without a rule: how often the models contradict each other, and two ways to combine them.

Added later, for speed: `--model fast` is the open model on the middle 6 s only instead of up to three windows.
Condition, written before it was scored: the 51/49 vote with it flags at most one more real clip and catches at
most one fewer synthetic clip than the vote with the full open model. All clips here are at most 8 s long.

Added later: `vote`, the 51/49 vote of src/voiceshield/voice_vote.py on the same scores. Its formula was committed
before it was computed on these clips and has no tuned numbers. Condition: over all clips the vote flags no more
real clips and catches no fewer synthetic ones than the team model alone. The open model alone is shown next to it.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

CACHE = Path("D:/voiceshield-cache/varied")
SCORES = ROOT / "data/features/team-and-open"
UNFAMILIAR_REAL = {"golos-farfield", "podlodka-podcast"}
CAPS = {"real": 50, "synthetic": 5}  # per source; MLAAD has many systems
OLD_CAPS = {"real": 40, "synthetic": 18}
MARGIN = 0.02


def sample() -> dict[str, Path]:
    """{"group/label/language/source/name": file}"""
    from train_voice_model import MANIFEST, load_rows

    sources = defaultdict(list)
    for group, folder in (("familiar", "confirm"), ("unfamiliar", "fresh")):
        for path in sorted((CACHE / folder).rglob("*.ogg")):
            label, language, source = path.relative_to(CACHE / folder).parts[:3]
            if group == "familiar" or label == "synthetic" or source in UNFAMILIAR_REAL:
                sources[group, label, language, source].append((path.stem, path))
            elif source == "librispeech":
                sources["familiar", label, language, source].append((path.stem, path))
    for row in load_rows(MANIFEST):
        if row["split"] == "test":
            label = "synthetic" if row["label"] == "synthetic" else "real"
            source = (row.get("generator_group_id") or row["source"]).replace("/", "_")
            sources["old_test", label, row["language"], source].append((row["sample_id"], MANIFEST.parent / row["path"]))
    chosen = {}
    for key, files in sorted(sources.items()):
        cap = 30 if key[3].startswith("piper-") and key[0] == "familiar" else (OLD_CAPS if key[0] == "old_test" else CAPS)[key[1]]
        files = sorted(files, key=lambda f: f[0])
        for name, path in random.Random("/".join(key)).sample(files, min(cap, len(files))):
            chosen["/".join((*key, name))] = path
    return chosen


def detector(model: str):
    if model in {"open", "fast"}:
        from voiceshield.open_voice_model import OpenVoiceDetector
        result = OpenVoiceDetector(single_window=model == "fast")
        result.load()
    else:
        from voiceshield.voice_model import VOTE_HEAD, TeamVoiceDetector
        result = TeamVoiceDetector(VOTE_HEAD)
        result.encoder
    return result


def score(model: str, shard: str, limit: int | None) -> None:
    import torch

    index, total = map(int, shard.split("/"))
    torch.set_num_threads(max(1, 4 // total))
    SCORES.mkdir(parents=True, exist_ok=True)
    target = SCORES / f"{model}-{index}of{total}.json"
    saved = json.loads(target.read_text()) if target.exists() else {}
    todo = list(sample().items())
    random.Random(0).shuffle(todo)  # a stopped run still covers every group
    todo = [item for item in todo[index::total][:limit] if item[0] not in saved]
    model_detector = detector(model)
    for n, (key, path) in enumerate(todo, 1):
        result = model_detector.analyze_telegram_audio(path.read_bytes())
        saved[key] = [result["label"], result["score"]]
        if n % 20 == 0 or n == len(todo):
            target.write_text(json.dumps(saved))
            print(model, shard, f"{n}/{len(todo)}", flush=True)


def timing() -> None:
    from voiceshield.audio import SAMPLE_RATE, decode_to_float32

    files = []
    for path in sample().values():
        if len(files) == 5:
            break
        if len(decode_to_float32(path.read_bytes(), 30)) >= 7.5 * SAMPLE_RATE:
            files.append(path)
    result = {}
    for model in ("team", "open"):
        model_detector, seconds = detector(model), []
        model_detector.analyze_telegram_audio(files[0].read_bytes())  # warm-up, not counted
        for path in files[1:]:
            started = time.perf_counter()
            model_detector.analyze_telegram_audio(path.read_bytes())
            seconds.append(time.perf_counter() - started)
        result[model] = {"clips": len(seconds), "median_seconds": round(statistics.median(seconds), 2), "slowest": round(max(seconds), 2)}
        del model_detector
    SCORES.mkdir(parents=True, exist_ok=True)
    (SCORES / "timing.json").write_text(json.dumps(result))
    print(result)


def report(output: Path | None, partial: bool) -> None:
    from compare_open_voice_models import eer

    scores = {model: {k: v for f in SCORES.glob(f"{model}-*.json") for k, v in json.loads(f.read_text()).items()} for model in ("team", "open")}
    wanted = sample()
    if partial:  # the order is random, so the clips scored so far are a random part of the sample
        wanted = {k: v for k, v in wanted.items() if all(k in s for s in scores.values())}
    missing = {m: sum(k not in s for k in wanted) for m, s in scores.items()}
    if any(missing.values()):
        raise SystemExit(f"not scored yet: {missing}")
    keys = [k for k in wanted if all(s[k][1] is not None for s in scores.values())]
    flagged = {m: {k: s[k][0] == "possible_synthetic" for k in keys} for m, s in scores.items()}
    flagged["both_must_agree"] = {k: flagged["team"][k] and flagged["open"][k] for k in keys}
    flagged["either_is_enough"] = {k: flagged["team"][k] or flagged["open"][k] for k in keys}

    from voiceshield.open_voice_model import NOT_SURE_FROM, THRESHOLD
    from voiceshield.voice_model import VOTE_HEAD
    from voiceshield.voice_vote import common_scale, label_for, vote

    head = json.loads(VOTE_HEAD.read_text(encoding="utf-8"))
    votes = {k: vote(common_scale(scores["team"][k][1], head["not_sure_from"], head["threshold"]), common_scale(scores["open"][k][1], NOT_SURE_FROM, THRESHOLD)) for k in keys}
    flagged["vote"] = {k: label_for(v) == "possible_synthetic" for k, v in votes.items()}

    def rate(values):
        values = list(values)
        return round(sum(values) / len(values), 4) if values else None

    result = {"partial": partial, "rule_margin": MARGIN, "too_quiet_or_short_for_one_model": len(wanted) - len(keys), "groups": {}, "by_source": {}}
    timing_file = SCORES / "timing.json"
    if timing_file.exists():
        result["seconds_per_8s_clip"] = json.loads(timing_file.read_text())
    for group in ("familiar", "unfamiliar", "old_test"):
        real, synthetic = ([k for k in keys if k.startswith(f"{group}/{label}/")] for label in ("real", "synthetic"))
        entry = {"real": len(real), "synthetic": len(synthetic)}
        for model, flags in flagged.items():
            entry[model] = {"false_alarms": rate(flags[k] for k in real), "detected": rate(flags[k] for k in synthetic)}
            if model in scores:
                s = scores[model]
                entry[model].update({"eer": round(eer([s[k][1] for k in real], [s[k][1] for k in synthetic]), 4),
                                     "real_not_sure": rate(s[k][0] == "not_sure" for k in real),
                                     "synthetic_called_human": rate(s[k][0] == "more_likely_bona_fide" for k in synthetic)})
        opposite = {"possible_synthetic", "more_likely_bona_fide"}
        entry["contradict"] = {"real": rate({scores[m][k][0] for m in scores} == opposite for k in real),
                               "synthetic": rate({scores[m][k][0] for m in scores} == opposite for k in synthetic)}
        entry["by_language"] = {x: {m: {"false_alarms": rate(flagged[m][k] for k in real if k.split("/")[2] == x), "detected": rate(flagged[m][k] for k in synthetic if k.split("/")[2] == x)} for m in scores} for x in ("ru", "kk", "en")}
        entry["team_suffices"] = entry["team"]["false_alarms"] <= entry["open"]["false_alarms"] + MARGIN and entry["team"]["detected"] >= entry["open"]["detected"] - MARGIN
        result["groups"][group] = entry
    totals = {}
    for label in ("real", "synthetic"):
        part = [k for k in keys if k.split("/")[1] == label]
        answers = {m: Counter(scores[m][k][0] for k in part) for m in scores} | {"vote": Counter(label_for(votes[k]) for k in part)}
        totals[label] = {"clips": len(part), **{m: dict(c) for m, c in answers.items()}}
    result["all_clips"] = totals
    count = lambda label, m: totals[label][m].get("possible_synthetic", 0)  # noqa: E731
    result["vote_condition_met"] = count("real", "vote") <= count("real", "team") and count("synthetic", "vote") >= count("synthetic", "team")
    fast = {k: v for f in SCORES.glob("fast-*.json") for k, v in json.loads(f.read_text()).items()}
    if all(k in fast and fast[k][1] is not None for k in keys):
        fast_votes = {k: label_for(vote(common_scale(scores["team"][k][1], head["not_sure_from"], head["threshold"]), common_scale(fast[k][1], NOT_SURE_FROM, THRESHOLD))) for k in keys}
        for label in totals:
            part = [k for k in keys if k.split("/")[1] == label]
            totals[label] |= {"open_one_window": dict(Counter(fast[k][0] for k in part)), "vote_one_window": dict(Counter(fast_votes[k] for k in part))}
        result["one_window_condition_met"] = count("real", "vote_one_window") <= count("real", "vote") + 1 and count("synthetic", "vote_one_window") >= count("synthetic", "vote") - 1
    result["team_suffices_alone"] = all(g["team_suffices"] for g in result["groups"].values())
    sources = defaultdict(list)
    for k in keys:
        sources[k.rsplit("/", 1)[0]].append(k)
    for source, part in sorted(sources.items()):
        result["by_source"][source] = {"clips": len(part), **{f"{m}_flagged": rate(flagged[m][k] for k in part) for m in scores}}
    text = json.dumps(result, ensure_ascii=False, indent=1)
    print(text)
    if output:
        output.write_text(text + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("count", "time", "score", "report"))
    parser.add_argument("--model", choices=("open", "team", "fast"), default="open")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--limit", type=int, help="score only the first clips of this shard")
    parser.add_argument("--partial", action="store_true", help="report the clips both models have scored so far")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    {"count": lambda: print(Counter("/".join(k.split("/")[:2]) for k in sample())), "time": timing,
     "score": lambda: score(args.model, args.shard, args.limit), "report": lambda: report(args.output, args.partial)}[args.command]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
