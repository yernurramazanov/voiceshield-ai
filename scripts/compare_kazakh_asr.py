"""Compare Kazakh speech recognition models on real and synthetic Kazakh speech.

  python scripts/compare_kazakh_asr.py --prepare --only akuzdeuov-base-kk   # the bot's Kazakh model (~300 MB)
  python scripts/compare_kazakh_asr.py --prepare            # all candidates (~2 GB, once)

Not compared: Jazira1992/kk-whisper-small (ONNX only), KRASR models (licence 'other'),
kzmaker/faster-whisper-kk (large model, 1.6 GB, too slow for the CPU latency target).
  python scripts/compare_kazakh_asr.py --output evaluation/kazakh-asr-comparison.json

Sets:
  fleurs  - 40 real Kazakh FLEURS *test* recordings with reference text (word error rate)
  tts     - the 20 Kazakh held-out messages read by Piper, as in asr_verdict_check.py
            (word error rate and whether the rules verdict on the transcript matches the original)
All models decode with language forced to Kazakh (the bot would route only clips detected as
Kazakh to a Kazakh model); the base model's language-detection accuracy is reported separately.
Needs requirements-train.txt, the local FLEURS copy and the Piper voices. Reports aggregates only.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
KK_DIR = ROOT / "models" / "whisper-kk"

# name -> (Hugging Face repo, already CTranslate2?, tokenizer source if the repo lacks one, licence)
CANDIDATES = {
    "akuzdeuov-base-kk": ("akuzdeuov/whisper-base.kk", False, "openai/whisper-base", "apache-2.0"),
    "bauyrjanq-small-kk": ("BauyrjanQ/whisper-small-kk", False, "openai/whisper-small", "apache-2.0"),
    "kazakh-turbo-ct2": ("d1nagul00/kazakh-whisper-turbo-ct2", True, None, "apache-2.0"),
}
TOKENIZER_FILES = ("vocab.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "normalizer.json", "merges.txt")


def prepare(only: str | None = None) -> None:
    from huggingface_hub import snapshot_download

    KK_DIR.mkdir(parents=True, exist_ok=True)
    for name, (repo, is_ct2, tokenizer_repo, _) in CANDIDATES.items():
        if only and name != only:
            continue
        target = KK_DIR / name
        if (target / "model.bin").exists():
            print(f"{name}: ready")
            continue
        if is_ct2:
            snapshot_download(repo, local_dir=target)
            print(f"{name}: downloaded")
            continue
        source = Path(snapshot_download(repo, allow_patterns=["*.json", "*.txt", "*.safetensors", "pytorch_model.bin"]))
        work = Path(tempfile.mkdtemp(dir=KK_DIR))
        for item in source.iterdir():
            shutil.copy(item, work / item.name)
        if tokenizer_repo:  # fine-tunes keep the base vocabulary; copy the missing tokenizer files
            tok = Path(snapshot_download(tokenizer_repo, allow_patterns=list(TOKENIZER_FILES)))
            for file in TOKENIZER_FILES:
                if (tok / file).exists() and not (work / file).exists():
                    shutil.copy(tok / file, work / file)
        from ctranslate2.converters import TransformersConverter

        TransformersConverter(str(work), copy_files=["tokenizer.json", "preprocessor_config.json"] if (work / "tokenizer.json").exists() else ["preprocessor_config.json"]).convert(str(target), quantization="int8", force=True)
        shutil.rmtree(work, ignore_errors=True)
        print(f"{name}: converted")


def norm(text: str) -> list[str]:
    return re.sub(r"[^\w ]", " ", text.casefold()).split()


def wer(ref: str, hyp: str) -> float:
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i, a in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, b in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a != b))
    return d[-1] / max(1, len(r))


def fleurs_set(count: int) -> list[tuple[str, object]]:
    from voiceshield.audio import decode_to_float32

    folder = ROOT / "data/raw/fleurs/kk_kz"
    with (folder / "test.tsv").open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) >= 7]
    rows = random.Random(11).sample(rows, count)
    return [(row[3] or row[2], decode_to_float32((folder / "test" / row[1]).read_bytes(), 30.0)) for row in rows]


def tts_set() -> list[tuple[str, object]]:
    import numpy as np
    from build_voice_dataset import encode_opus
    from piper import PiperVoice, SynthesisConfig
    from voiceshield.audio import decode_to_float32

    espeak = Path(os.environ.get("ESPEAK_DATA", "D:/voiceshield-cache/espeak-ng-data"))
    msgs = [json.loads(line) for line in (ROOT / "data/messages_test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(7)  # same draw order as asr_verdict_check.py, so the Kazakh messages are the same 20
    chosen = []
    for lang in ("ru", "kk"):
        for label, n in (("Scam", 8), ("Suspicious", 5), ("Safe", 7)):
            pool = [m for m in msgs if m["language"] == lang and m["label"] == label]
            picked = rng.sample(pool, n)
            if lang == "kk":
                chosen += picked
    voice = PiperVoice.load(ROOT / "models/piper/kk_KZ-issai-high.onnx", espeak_data_dir=espeak)
    out, tmp = [], Path(tempfile.mkdtemp())
    for m in chosen:
        chunks = list(voice.synthesize(m["text"], syn_config=SynthesisConfig(speaker_id=0)))
        audio = np.concatenate([c.audio_float_array for c in chunks])
        encode_opus(audio, chunks[0].sample_rate, tmp / "a.ogg", shutil.which("ffmpeg"))
        out.append((m["text"], decode_to_float32((tmp / "a.ogg").read_bytes(), 300.0)))
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--only", choices=sorted(CANDIDATES), help="prepare one model, e.g. akuzdeuov-base-kk (the bot's Kazakh model)")
    parser.add_argument("--fleurs-clips", type=int, default=40)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.only)
        return 0

    from faster_whisper import WhisperModel
    from voiceshield.risk import analyze_baseline
    from voiceshield.transcription import LocalWhisperTranscriber

    sets = {"fleurs": fleurs_set(args.fleurs_clips), "tts": tts_set()}
    whisper_dir = str(ROOT / "models/whisper")
    detector = WhisperModel("base", device="cpu", compute_type="int8", download_root=whisper_dir)
    detected = {name: sum(LocalWhisperTranscriber.detect_language(detector, x) == "kk" for _, x in clips) / len(clips) for name, clips in sets.items()}

    models = {"whisper-small (current)": lambda: WhisperModel("small", device="cpu", compute_type="int8", download_root=whisper_dir)}
    for name in CANDIDATES:
        models[name] = lambda name=name: WhisperModel(str(KK_DIR / name), device="cpu", compute_type="int8")
    options = dict(language="kk", beam_size=1, vad_filter=True, temperature=0.0, condition_on_previous_text=False, without_timestamps=True)

    report: dict[str, object] = {"base_model_detects_kazakh": {k: round(v, 3) for k, v in detected.items()},
                                 "clips": {k: len(v) for k, v in sets.items()}, "models": {}}
    for name, load in models.items():
        model = load()
        model.transcribe(sets["tts"][0][1], **options)  # warm-up
        result = {}
        for set_name, clips in sets.items():
            wers, secs, same = [], [], []
            for ref, x in clips:
                t0 = time.perf_counter()
                segments, _ = model.transcribe(x, **options)
                text = " ".join(s.text.strip() for s in segments)
                secs.append(time.perf_counter() - t0)
                wers.append(wer(ref, text))
                same.append(analyze_baseline(text).label == analyze_baseline(ref).label)
            result[set_name] = {"median_wer": round(statistics.median(wers), 3), "mean_wer": round(statistics.fmean(wers), 3),
                                "median_s": round(statistics.median(secs), 2), "max_s": round(max(secs), 2)}
            if set_name == "tts":
                result[set_name]["verdict_agreement"] = round(sum(same) / len(same), 3)
        report["models"][name] = result
        print(name, json.dumps(result), flush=True)
        del model
    report["licences"] = {name: lic for name, (_, _, _, lic) in CANDIDATES.items()}
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
