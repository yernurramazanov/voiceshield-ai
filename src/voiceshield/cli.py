from __future__ import annotations

import argparse
import json

from .ai import analyze
from .telegram_bot import run_from_environment


def main() -> int:
    parser = argparse.ArgumentParser(prog="voiceshield", description="Check a message for common scam signals")
    subparsers = parser.add_subparsers(dest="command", required=True)
    analyze_parser = subparsers.add_parser("analyze", help="Analyze one message")
    analyze_parser.add_argument("--ai", action="store_true", help="Use the configured LLM as well as the rules baseline")
    analyze_parser.add_argument("text", nargs="+", help="Message to analyze")
    subparsers.add_parser("bot", help="Run the configured Telegram bot")
    args = parser.parse_args()
    if args.command == "bot":
        run_from_environment()
        return 0
    result = analyze(" ".join(args.text), use_ai=args.ai)
    print(json.dumps({"label": result.label, "confidence": result.confidence, "reasons": result.reasons, "next_step": result.next_step, "source": result.source}, ensure_ascii=False, indent=2))
    return 0
