"""The shipped voice check (team model 51% + open model 49%) on Aibyn's set of everyday recordings and modern TTS.

  python scripts/compare_open_voice_models.py collect        # Aibyn's script: downloads the same clips
  python scripts/vote_on_open_voice_set.py score --model team   # then --model open
  python scripts/vote_on_open_voice_set.py report --output evaluation/audio/vote-on-open-voice-set.json

Why: the team model and the vote were checked mostly on corpora that are also in the team model's training
data. This set comes from other sources (RuASD, YouTube, commercial TTS, Golos far-field, KSC2 conversation);
our retrained head never saw it.

Written before any clip of this set was scored by the retrained head or the vote:
  Everything is scored as the bot ships it: the retrained head (voice_head_vote.json) at its threshold, the
  open model on one 6 s window, the 51/49 vote. Nothing is chosen or tuned on these clips.
  Main numbers: the `test` split. The `dev` split is shown too, because Aibyn used it only to set the open
  model's threshold, not ours.
  Condition: on `test`, the vote flags at most 2 points more real clips than the open model alone and
  catches at least as many synthetic clips minus 2 points. If it fails, the report says so; the bot is not
  changed by this script, and the team decides.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CLIPS = ROOT / "data/raw/open-voice/clips"
SCORES = ROOT / "data/raw/open-voice"


def clips() -> list[Path]:
    return sorted(CLIPS.rglob("*.ogg"))


def key(path: Path) -> str:
    return path.relative_to(CLIPS).as_posix()


def score(model: str) -> None:
    import torch

    torch.set_num_threads(4)
    target = SCORES / f"scores-vote-{model}.json"
    saved = json.loads(target.read_text()) if target.exists() else {}
    if model == "team":
        from voiceshield.voice_model import VOTE_HEAD, TeamVoiceDetector
        detector = TeamVoiceDetector(VOTE_HEAD)
    else:
        from voiceshield.open_voice_model import OpenVoiceDetector
        detector = OpenVoiceDetector(single_window=True)
    todo = [p for p in clips() if key(p) not in saved]
    for n, path in enumerate(todo, 1):
        result = detector.analyze_telegram_audio(path.read_bytes())
        saved[key(path)] = [result["label"], result["score"]]
        if n % 25 == 0 or n == len(todo):
            target.write_text(json.dumps(saved))
            print(model, f"{n}/{len(todo)}", flush=True)


def report(output: Path | None) -> dict:
    from voiceshield.open_voice_model import NOT_SURE_FROM, THRESHOLD
    from voiceshield.voice_model import VOTE_HEAD
    from voiceshield.voice_vote import common_scale, label_for, vote

    head = json.loads(VOTE_HEAD.read_text(encoding="utf-8"))
    team, open_ = (json.loads((SCORES / f"scores-vote-{m}.json").read_text()) for m in ("team", "open"))
    keys = [k for k in team if k in open_ and team[k][1] is not None and open_[k][1] is not None]
    labels = {"team": {k: team[k][0] for k in keys}, "open": {k: open_[k][0] for k in keys},
              "vote": {k: label_for(vote(common_scale(team[k][1], head["not_sure_from"], head["threshold"]),
                                         common_scale(open_[k][1], NOT_SURE_FROM, THRESHOLD))) for k in keys}}

    def rates(part):
        real = [k for k in part if k.split("/")[1] == "real"]
        synthetic = [k for k in part if k.split("/")[1] == "synthetic"]
        out = {"real": len(real), "synthetic": len(synthetic)}
        for m, got in labels.items():
            flagged = lambda ks: round(sum(got[k] == "possible_synthetic" for k in ks) / len(ks), 4) if ks else None  # noqa: E731
            out[m] = {"real_flagged": flagged(real), "synthetic_caught": flagged(synthetic),
                      "synthetic_called_human": round(sum(got[k] == "more_likely_bona_fide" for k in synthetic) / len(synthetic), 4) if synthetic else None}
        return out

    result = {"clips_scored_by_both": len(keys), "clips_too_quiet_or_short": len(set(team) | set(open_)) - len(keys)}
    for split in ("dev", "test"):
        part = [k for k in keys if k.startswith(split + "/")]
        result[split] = rates(part)
        result[split]["by_source"] = {}
        for source in sorted({"/".join(k.split("/")[1:4]) for k in part}):
            sub = [k for k in part if "/".join(k.split("/")[1:4]) == source]
            result[split]["by_source"][source] = {"clips": len(sub), **{m: dict(Counter(labels[m][k] for k in sub)) for m in labels}}
    t = result["test"]
    result["condition_met"] = (t["vote"]["real_flagged"] <= t["open"]["real_flagged"] + 0.02
                               and t["vote"]["synthetic_caught"] >= t["open"]["synthetic_caught"] - 0.02)
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if output:
        output.write_text(text, encoding="utf-8")
    print(text[:1500])
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("score", "report"))
    parser.add_argument("--model", choices=("team", "open"), default="team")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    score(args.model) if args.command == "score" else report(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
