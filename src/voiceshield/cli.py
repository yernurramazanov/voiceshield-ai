from __future__ import annotations

import argparse
import json
import sys

from .ai import analyze
from .check import run as run_check
from .telegram_bot import run_from_environment


def main() -> int:
    parser = argparse.ArgumentParser(prog="voiceshield", description="Check a message for common scam signals")
    subparsers = parser.add_subparsers(dest="command", required=True)
    analyze_parser = subparsers.add_parser("analyze", help="Analyze one message")
    analyze_parser.add_argument("--ai", action="store_true", help="Use the configured LLM as well as the rules baseline")
    analyze_parser.add_argument("text", nargs="+", help="Message to analyze")
    subparsers.add_parser("bot", help="Run the configured Telegram bot")
    subparsers.add_parser("check", help="Show what is set up on this machine and what is missing")
    args = parser.parse_args()
    try:
        return _run(args)
    except RuntimeError as exc:  # missing settings, provider down: a message, not a traceback
        print(f"voiceshield: {exc}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace) -> int:
    if args.command == "bot":
        run_from_environment()
        return 0
    if args.command == "check":
        return run_check()
    result = analyze(" ".join(args.text), use_ai=args.ai)
    print(json.dumps({"label": result.label, "confidence": result.confidence, "reasons": result.reasons, "next_step": result.next_step, "source": result.source}, ensure_ascii=False, indent=2))
    return 0
