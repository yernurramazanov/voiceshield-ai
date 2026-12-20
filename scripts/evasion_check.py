"""How many scams the rules still catch when the letters are disguised.

Uses the dev set by default; the disguises are applied mechanically, so this measures the
matching code, not how common such messages are.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voiceshield.risk import analyze_baseline  # noqa: E402

LATIN, CYRILLIC = "aeocpxy", "аеосрху"


def look_alikes(text: str, language: str) -> str:
    """Swap every letter that has a twin in the other alphabet."""
    pair = (LATIN, CYRILLIC) if language == "en" else (CYRILLIC, LATIN)
    return text.translate(str.maketrans(*pair))


def zero_width(text: str, language: str) -> str:
    """Put an invisible character after every letter."""
    return "".join(char + "\u200b" if char.isalpha() else char for char in text)


def spaced(text: str, language: str) -> str:
    """Write every word of three or more letters as separate letters."""
    return re.sub(r"[^\W\d_]{3,}", lambda match: " ".join(match.group()), text)


DISGUISES = {"plain": lambda text, language: text, "look_alikes": look_alikes, "zero_width": zero_width, "spaced": spaced}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "messages_dev.jsonl")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    report = {}
    for name, disguise in DISGUISES.items():
        verdicts = [(row["label"], analyze_baseline(disguise(row["text"], row["language"])).label) for row in rows]
        scams = [found for label, found in verdicts if label == "Scam"]
        safe = [found for label, found in verdicts if label == "Safe"]
        report[name] = {
            "scams": len(scams), "scams_warned": sum(v != "Safe" for v in scams), "scams_called_scam": sum(v == "Scam" for v in scams),
            "safe": len(safe), "safe_flagged": sum(v != "Safe" for v in safe),
        }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
