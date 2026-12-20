"""`python -m voiceshield check`: what is ready on this machine and what is missing.

Works offline, downloads nothing, loads no model and never prints the value of a setting.
"""

from __future__ import annotations

from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import sys
from typing import NamedTuple

from .config import load_local_env, second_opinion_enabled
from .open_voice_model import REPO
from .transcription import DEFAULT_DETECT_MODEL, DEFAULT_LOCAL_MODEL, default_kazakh_dir, default_whisper_dir
from .voice_detector import default_model_path
from .voice_model import DEFAULT_HEAD, ENCODER_NAME, default_cache_dir

OK, NOTE, MISSING = "ok", "note", "MISSING"


class Finding(NamedTuple):
    status: str
    subject: str
    detail: str


def _is_set(name: str) -> bool:
    return bool(os.getenv(name, "").strip())


def _has_files(folder: Path) -> bool:
    return folder.is_dir() and any(folder.iterdir())


def _setting(name: str, purpose: str) -> Finding:
    return Finding(OK, name, "set") if _is_set(name) else Finding(MISSING, name, f"not set in .env; needed for {purpose}")


def _packages(names: tuple[str, ...], purpose: str) -> Finding:
    missing = [name for name in names if find_spec(name) is None]
    if missing:
        return Finding(MISSING, purpose, f"packages not installed: {', '.join(missing)}; run pip install -r requirements-audio.txt")
    return Finding(OK, purpose, "packages installed")


def _transcription() -> list[Finding]:
    backend = os.getenv("TRANSCRIPTION_BACKEND", "local").strip().casefold() or "local"
    if backend == "api":
        return [_setting("AI_TRANSCRIPTION_MODEL", "transcription through the API")]
    if backend != "local":
        return [Finding(MISSING, "TRANSCRIPTION_BACKEND", "must be 'local' or 'api'")]
    findings = [_packages(("numpy", "faster_whisper"), "speech to text")]
    for name in dict.fromkeys((os.getenv("WHISPER_MODEL_SIZE", "").strip() or DEFAULT_LOCAL_MODEL, os.getenv("WHISPER_DETECT_MODEL_SIZE", "").strip() or DEFAULT_DETECT_MODEL)):
        ready = Path(name).is_dir() or _has_files(default_whisper_dir() / f"models--Systran--faster-whisper-{name}")
        findings.append(Finding(OK, f"Whisper {name}", "downloaded") if ready else Finding(NOTE, f"Whisper {name}", "will be downloaded when the bot first starts"))
    if default_kazakh_dir() is None:
        findings.append(Finding(NOTE, "Kazakh speech model", "not prepared, so Kazakh speech is transcribed poorly; run python scripts/compare_kazakh_asr.py --prepare --only akuzdeuov-base-kk"))
    else:
        findings.append(Finding(OK, "Kazakh speech model", "prepared"))
    return findings


def _provider_match() -> list[Finding]:
    claude_key, claude_address = os.getenv("AI_API_KEY", "").startswith("sk-ant-"), "//api.anthropic.com" in os.getenv("AI_BASE_URL", "")
    if not os.getenv("AI_API_KEY") or claude_key == claude_address:
        return []
    return [Finding(MISSING, "AI_BASE_URL", "belongs to another provider than AI_API_KEY; for a Claude key set https://api.anthropic.com/v1 and a Claude model")]


def _encoder(name: str) -> Finding:
    ready = _has_files(default_cache_dir() / f"models--{ENCODER_NAME.replace('/', '--')}")
    return Finding(OK, name, "downloaded") if ready else Finding(NOTE, name, "WavLM, about 380 MB, will be downloaded on first use")


def _voice_check() -> list[Finding]:
    if os.getenv("VOICE_DETECTOR_ENABLED", "1").strip().casefold() in {"0", "false", "no"}:
        return [Finding(NOTE, "voice check", "turned off by VOICE_DETECTOR_ENABLED")]
    choice = os.getenv("VOICE_DETECTOR", "open").strip().casefold() or "open"
    if choice == "lcnn":
        model = Finding(OK, "LCNN model", "downloaded") if default_model_path().exists() else Finding(NOTE, "LCNN model", "will be downloaded on first use")
        return [_packages(("numpy", "onnxruntime"), "voice check"), model]
    if choice == "open":
        ready = any((default_cache_dir() / f"models--{REPO.replace('/', '--')}").glob("snapshots/*/model.safetensors"))
        model = Finding(OK, "voice model", "downloaded") if ready else Finding(NOTE, "voice model", "1.3 GB will be downloaded when the bot first starts")
        return [_packages(("numpy", "torch", "transformers"), "voice check"), model, *([_encoder("second opinion")] if second_opinion_enabled() else [])]
    if choice != "team":
        return [Finding(MISSING, "VOICE_DETECTOR", "must be 'open', 'team' or 'lcnn'")]
    findings = [_packages(("numpy", "torch", "transformers"), "voice check")]
    if not DEFAULT_HEAD.exists():
        findings.append(Finding(MISSING, "team voice model", "src/voiceshield/models/voice_head.json is missing"))
    return [*findings, _encoder("WavLM encoder")]


def collect() -> list[Finding]:
    """Check the settings in effect. A missing item stops the bot or one of its checks."""
    load_local_env()
    version = ".".join(map(str, sys.version_info[:3]))
    return [
        Finding(OK, "Python", version) if sys.version_info >= (3, 11) else Finding(MISSING, "Python", f"{version}; 3.11 or later is needed"),
        _setting("TELEGRAM_BOT_TOKEN", "the bot"),
        _setting("AI_API_KEY", "the AI opinion"),
        _setting("AI_MODEL", "the AI opinion"),
        *_provider_match(),
        Finding(OK, "FFmpeg", "found") if shutil.which("ffmpeg") else Finding(MISSING, "FFmpeg", "not on PATH; needed for voice messages and videos"),
        *_transcription(),
        *_voice_check(),
    ]


def run() -> int:
    findings = collect()
    width = max(len(finding.subject) for finding in findings)
    for finding in findings:
        print(f"[{finding.status:^7}] {finding.subject:<{width}}  {finding.detail}")
    missing = sum(finding.status == MISSING for finding in findings)
    print()
    print(f"{missing} item(s) missing. Text rules work without them: python -m voiceshield analyze \"...\"" if missing else "Ready: python -m voiceshield bot")
    return 1 if missing else 0
