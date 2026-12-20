"""Small dependency-free loader for the project's local .env file."""

from __future__ import annotations

import os
from pathlib import Path


def load_local_env(path: Path | None = None) -> None:
    """Load simple KEY=VALUE entries without overriding existing environment values.

    Accepts what Windows editors and shell habits produce: a UTF-8 byte order mark,
    an ``export`` prefix, and a comment after an unquoted value.
    """
    env_path = path or Path.cwd() / ".env"
    try:
        lines = env_path.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        return
    except UnicodeDecodeError:  # never quote the bytes: the file holds keys
        raise RuntimeError(f"{env_path.name} is not UTF-8 text; save it again with UTF-8 encoding") from None
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if value[:1] not in ("'", '"'):
            value = "" if value.startswith("#") else value.split(" #", 1)[0].rstrip()
        if value[:1] in ("'", '"') and value[-1:] == value[:1]:
            value = value[1:-1]
        if key and key.replace("_", "").isalnum() and key not in os.environ:
            os.environ[key] = value


def second_opinion_enabled() -> bool:
    """VOICE_SECOND_OPINION=0 turns the team model's second opinion off; it only accompanies the open model."""
    choice = os.getenv("VOICE_DETECTOR", "open").strip().casefold() or "open"
    return choice == "open" and os.getenv("VOICE_SECOND_OPINION", "1").strip().casefold() not in {"0", "false", "no"}
