"""Measure how often real Kazakh and Russian speech is routed to the right language.

  python scripts/kazakh_language_routing.py --output evaluation/kazakh-language-routing.json

Runs the bot's language detector (Whisper `base`) on 150 FLEURS kk and 150 FLEURS ru clips per
split (dev was used to choose the rule, test only to confirm it) and compares the old rule (top
guess, else best of ru/kk/en if it has >= 0.1) with the current one in transcription.py (Turkic
guesses count toward Kazakh). `--probes-dir` reuses saved detector probabilities. Aggregates only.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voiceshield.transcription import SUPPORTED_LANGUAGES, LocalWhisperTranscriber  # noqa: E402


class _Saved:
    """Stands in for a Whisper model by replaying saved detector output."""

    def __init__(self, row):
        self.row = row

    def detect_language(self, _samples):
        probs = sorted(self.row["probs"].items(), key=lambda kv: -kv[1])
        return self.row["top"], probs[0][1], probs


def old_rule(row) -> str | None:
    if row["top"] in SUPPORTED_LANGUAGES:
        return row["top"]
    scores = {lang: row["probs"].get(lang, 0.0) for lang in SUPPORTED_LANGUAGES}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 0.1 else None


def probe(split: str) -> list[dict]:
    from faster_whisper import WhisperModel
    from voiceshield.audio import decode_to_float32

    model = WhisperModel("base", device="cpu", compute_type="int8", download_root=str(ROOT / "models/whisper"))
    rows = []
    for lang in ("kk_kz", "ru_ru"):
        folder = ROOT / "data/raw/fleurs" / lang
        with (folder / f"{split}.tsv").open(encoding="utf-8", newline="") as handle:
            items = [r for r in csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) >= 7]
        for item in random.Random(5).sample(items, min(150, len(items))):
            top, _, probs = model.detect_language(decode_to_float32((folder / split / item[1]).read_bytes(), 30.0))
            rows.append({"true": lang[:2], "top": top, "probs": {k: round(v, 4) for k, v in probs[:12]}})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probes-dir", type=Path, help="folder with lang-dev.jsonl / lang-test.jsonl from an earlier run")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report: dict[str, object] = {"detector": "whisper base (int8)", "clips_per_language": 150, "splits": {}}
    for split in ("dev", "test"):
        saved = args.probes_dir / f"lang-{split}.jsonl" if args.probes_dir else None
        rows = [json.loads(line) for line in saved.read_text(encoding="utf-8").splitlines()] if saved else probe(split)
        result = {}
        for name, rule in (("old_rule", old_rule), ("turkic_rule", lambda r: LocalWhisperTranscriber.detect_language(_Saved(r), None))):
            kk = [r for r in rows if r["true"] == "kk"]
            ru = [r for r in rows if r["true"] == "ru"]
            result[name] = {"kazakh_routed_to_kk": round(sum(rule(r) == "kk" for r in kk) / len(kk), 3),
                            "russian_routed_to_ru": round(sum(rule(r) == "ru" for r in ru) / len(ru), 3),
                            "russian_routed_to_kk": round(sum(rule(r) == "kk" for r in ru) / len(ru), 3)}
        report["splits"][split] = result
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
