"""Choose a Claude model for the text check on the dev messages, then measure it once on the test set.

  python scripts/claude_text_check.py run --set dev --model claude-haiku-5-5 --budget 0.50     # paid requests
  python scripts/claude_text_check.py report --set dev

Needs AI_BASE_URL=https://api.anthropic.com/v1 and a Claude API key in AI_API_KEY. Answers are saved by message id
and not asked again. --budget stops the run at that many US dollars of estimated cost for this set and model.

Both models get the prompt written for round 2 of scripts/compare_ai_settings.py, before any Claude request.

Rule, committed before the first Claude request.
  Dev (the 75 messages of compare_ai_settings.py). A model qualifies if
    1. AI + rules warn about at most 3 of the 45 Safe messages (the rules alone warn about 1);
    2. the AI alone warns about all 15 Scam messages and at least 13 of the 15 Suspicious ones;
    3. at most 1 message is left without a usable answer, and the median answer time is at most 11 s,
       the median of the free router on the test set.
  If both qualify, the one with more exact labels is chosen; if they are equal, the cheaper one.
  Test (300 messages, run once, only with the chosen model). Adopt it if, against the published free-router run,
    false alarms are lower overall and no higher in any language, accuracy is higher, and at most 1 of 120 scams
    gets no warning. The result is reported whatever it is.

`--run language` repeats the sets after the bot began to name the answer language in the prompt. It chooses nothing: it
checks that the verdicts stay about the same and counts answers explained in another language than the message's.

Limits known in advance: the sets are small and synthetic, and the dev messages were used to tune the rules.
The comparison is run by a Claude agent, so the thresholds are fixed here and every answer is saved for checking.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from compare_ai_settings import ROUND2_PROMPT, sample  # noqa: E402
from voiceshield import ai  # noqa: E402
from voiceshield.risk import _language, analyze_baseline  # noqa: E402

PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-haiku-5-5": (0.10, 0.50)}  # US dollars per million input / output tokens, 2026-12
LANGUAGES = ("ru", "kk", "en")


def messages(name: str) -> list[dict]:
    if name == "dev":
        return sample()
    return [json.loads(line) for line in (ROOT / "data/messages_test.jsonl").read_text(encoding="utf-8").splitlines()]


RUN = ""  # suffix of the files of a repeated run


def saved_path(name: str) -> Path:
    return ROOT / f"evaluation/text/claude-{name}{RUN}-predictions.jsonl"


def load(name: str, model: str) -> dict[str, dict]:
    path = saved_path(name)
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines()) if path.exists() else ()
    return {row["id"]: row for row in rows if row["asked"] == model}


def cost(model: str, rows) -> float:
    price_in, price_out = PRICES[model]
    return sum(r["input_tokens"] * price_in + r["output_tokens"] * price_out for r in rows) / 1e6


def run(name: str, model: str, budget: float) -> int:
    client = ai.OpenAICompatibleClient(model=model)
    client.system_prompt = ROUND2_PROMPT
    usage = {"input_tokens": 0, "output_tokens": 0}
    send = ai._request_json

    def counted(*args):
        result = send(*args)
        for key in usage:
            usage[key] += result.get("usage", {}).get(key, 0)
        return result

    ai._request_json = counted
    done = load(name, model)
    for row in messages(name):
        if row["id"] in done:
            continue
        if cost(model, done.values()) >= budget:
            print(f"{model}: budget reached", file=sys.stderr)
            return 3
        usage.update(input_tokens=0, output_tokens=0)
        started = time.perf_counter()
        answer = {"asked": model, "id": row["id"]}
        try:
            opinion = client.opinion(row["text"])
            answer |= {"ai": opinion[0], "confidence": opinion[1], "label": ai.combine_with_rules(row["text"], *opinion).label, "model": opinion[4],
                       "reasons_language": _language(" ".join(opinion[2])) if opinion[2] else None}
        except ai.ProviderError as exc:
            if "HTTP 4" in str(exc) or "unreachable" in str(exc):  # key, credit, limit or network: nothing to learn
                print(f"{model}: stopped, {exc}", file=sys.stderr)
                return 2
            answer |= {"ai": None, "confidence": None, "label": analyze_baseline(row["text"]).label, "model": None}
        answer |= {"seconds": round(time.perf_counter() - started, 1), **usage}
        done[row["id"]] = answer
        with saved_path(name).open("a", encoding="utf-8", newline="\n") as out:
            out.write(json.dumps(answer, ensure_ascii=False) + "\n")
    print(f"{model}: {len(done)} answers, about ${cost(model, done.values()):.3f}", file=sys.stderr)
    return 0


def summary(rows: list[dict], answers: dict[str, dict], model: str) -> dict:
    def share(label, field, language=None):
        chosen = [answers[r["id"]][field] not in (None, "Safe") for r in rows if r["label"] == label and language in (None, r["language"])]
        return f"{sum(chosen)}/{len(chosen)}"

    return {"messages": len(rows), "accuracy": round(sum(answers[r["id"]]["label"] == r["label"] for r in rows) / len(rows), 3),
            "safe_warned": share("Safe", "label"), "safe_warned_by_language": {x: share("Safe", "label", x) for x in LANGUAGES},
            "accuracy_by_language": {x: round(statistics.mean(answers[r["id"]]["label"] == r["label"] for r in rows if r["language"] == x), 3) for x in LANGUAGES},
            "scam_warned": share("Scam", "label"), "scam_warned_ai_alone": share("Scam", "ai"),
            "suspicious_warned": share("Suspicious", "label"), "suspicious_warned_ai_alone": share("Suspicious", "ai"),
            "explained_in_another_language": {x: sum(answers[r["id"]].get("reasons_language") not in (None, x) for r in rows if r["language"] == x) for x in LANGUAGES}
            if any("reasons_language" in a for a in answers.values()) else "not recorded",
            "no_usable_answer": sum(answers[r["id"]]["ai"] is None for r in rows),
            "median_seconds": statistics.median(answers[r["id"]]["seconds"] for r in rows), "slowest_seconds": max(answers[r["id"]]["seconds"] for r in rows),
            "cost_usd": round(cost(model, answers.values()), 3)}


def report(name: str) -> dict:
    """A model appears only when it has answered every message of the set."""
    rows = messages(name)
    answers = {model: load(name, model) for model in PRICES}
    return {model: summary(rows, saved, model) for model, saved in answers.items() if all(r["id"] in saved for r in rows)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--set", choices=("dev", "test"), default="dev")
    parser.add_argument("--model", choices=tuple(PRICES))
    parser.add_argument("--budget", type=float, default=0.50)
    parser.add_argument("--run", choices=("language",), dest="repeat")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    global RUN
    RUN = f"-{args.repeat}" if args.repeat else ""
    if args.command == "run":
        if not args.model:
            parser.error("run needs --model")
        return run(args.set, args.model, args.budget)
    text = json.dumps(report(args.set), ensure_ascii=False, indent=1)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
