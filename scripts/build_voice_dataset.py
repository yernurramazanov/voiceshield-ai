"""Build the local real-vs-synthetic voice dataset and its JSONL manifest.

Nothing produced here is committed: clips go to evaluation/audio/samples/ and the
manifest to evaluation/audio/manifest.jsonl (both ignored by Git). Only the
aggregate dataset card is meant to be committed.

Sources (download them first, see evaluation/audio/DATASET.md):
  * FLEURS ru_ru / kk_kz (real speech, CC-BY 4.0)
  * ASVspoof 2019 LA train + eval (real and spoofed English speech, ODC-By)
  * Synthetic ru/kk speech generated here from FLEURS sentences with Piper voices,
    Meta MMS-TTS and the local Windows SAPI voice. No real person's voice is cloned.

Split design (checked by scripts/audit_audio_manifest.py): speakers, source
sentences/recordings and synthetic generators never cross train/dev/test, so the
test split measures detection of generators the model has never seen.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
from typing import Callable, Iterator

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from voiceshield.audio import MAX_SECONDS, condition_audio  # noqa: E402  (shared with the bot)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TARGET_RATE = 16_000
CONDITION = "trimmed-8s-rmsnorm-opus24k-mono16k"

# Per language and split: how many real FLEURS clips, and the same number of synthetic clips.
FLEURS_COUNTS = {"train": 300, "dev": 70, "test": 150}  # FLEURS dev has only ~150 distinct sentences per language
# ASVspoof 2019 LA: (bona fide, spoof) per split.
ASVSPOOF_COUNTS = {"train": (300, 300), "dev": (100, 100), "test": (150, 150)}
ASVSPOOF_ATTACKS = {
    "train": ("A01", "A02", "A03", "A04", "A05", "A06"),
    "dev": ("A07", "A08", "A09", "A10", "A11", "A12"),
    # A16 and A19 reuse the A04/A06 algorithms from training, so they are left out.
    "test": ("A13", "A14", "A15", "A17", "A18"),
}

# Synthetic generators per language and split; each generator lives in exactly one split.
GENERATORS = {
    "ru": {
        "train": ("piper-ru-denis", "piper-ru-dmitri"),
        "dev": ("sapi-ru-irina",),
        "test": ("piper-ru-ruslan", "mms-tts-rus"),
    },
    "kk": {
        "train": ("piper-kk-issai",),
        "dev": ("piper-kk-iseke",),
        "test": ("piper-kk-raya", "mms-tts-kaz"),
    },
}
GENERATOR_LICENSE = {
    "piper-ru-denis": "Piper voice ru_RU-denis (CC0)",
    "piper-ru-dmitri": "Piper voice ru_RU-dmitri (CC0)",
    "piper-ru-ruslan": "Piper voice ru_RU-ruslan (CC-BY-NC-SA-4.0)",
    "piper-kk-issai": "Piper voice kk_KZ-issai, IS2AI Kazakh TTS (CC-BY-4.0)",
    "piper-kk-iseke": "Piper voice kk_KZ-iseke, IS2AI Kazakh TTS (CC-BY-4.0)",
    "piper-kk-raya": "Piper voice kk_KZ-raya, IS2AI Kazakh TTS (CC-BY-4.0)",
    "mms-tts-rus": "facebook/mms-tts-rus (CC-BY-NC-4.0)",
    "mms-tts-kaz": "facebook/mms-tts-kaz (CC-BY-NC-4.0)",
    "sapi-ru-irina": "Microsoft Windows SAPI voice Irina, generated locally",
}
PIPER_FILES = {
    "piper-ru-denis": "ru_RU-denis-medium.onnx",
    "piper-ru-dmitri": "ru_RU-dmitri-medium.onnx",
    "piper-ru-ruslan": "ru_RU-ruslan-medium.onnx",
    "piper-kk-issai": "kk_KZ-issai-high.onnx",
    "piper-kk-iseke": "kk_KZ-iseke-x_low.onnx",
    "piper-kk-raya": "kk_KZ-raya-x_low.onnx",
}
FLEURS_LANGS = {"ru": "ru_ru", "kk": "kk_kz"}


@dataclass
class Clip:
    key: str  # stable, private source key; only its hash is written
    label: str
    split: str
    language: str
    source: str
    consent_basis: str
    speaker_group_id: str
    source_group_id: str
    generator_group_id: str | None
    load: Callable[[], tuple[np.ndarray, int]]


def opaque_id(key: str) -> str:
    return "vs-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def encode_opus(samples: np.ndarray, rate: int, destination: Path, ffmpeg: str) -> None:
    """Encode like a Telegram voice note: mono Opus, resampled to 16 kHz first."""
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
    result = subprocess.run(
        [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "s16le", "-ar", str(rate), "-ac", "1",
         "-i", "pipe:0", "-ar", str(TARGET_RATE), "-ac", "1", "-c:a", "libopus", "-b:a", "24k", str(destination)],
        input=pcm, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + result.stderr.decode("utf-8", "replace")[-300:])


# ---------------------------------------------------------------- FLEURS

def read_fleurs(fleurs_dir: Path, lang: str, fleurs_split: str) -> list[dict[str, str]]:
    path = fleurs_dir / FLEURS_LANGS[lang] / f"{fleurs_split}.tsv"
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) >= 7:
                rows.append({"sentence_id": row[0], "file": row[1], "text": row[2], "gender": row[6]})
    return rows


def fleurs_clips(fleurs_dir: Path, rng: random.Random) -> tuple[list[Clip], dict[tuple[str, str], list[tuple[str, str]]]]:
    """Real FLEURS clips per split plus distinct sentences reserved for synthesis."""
    clips: list[Clip] = []
    texts: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for lang in FLEURS_LANGS:
        seen_sentences: set[str] = set()
        for split in ("train", "dev", "test"):
            rows = [r for r in read_fleurs(fleurs_dir, lang, split) if r["sentence_id"] not in seen_sentences]
            by_sentence: dict[str, list[dict[str, str]]] = defaultdict(list)
            for row in rows:
                by_sentence[row["sentence_id"]].append(row)
            sentence_ids = sorted(by_sentence)
            rng.shuffle(sentence_ids)
            count = FLEURS_COUNTS[split]
            if len(sentence_ids) < 2 * count:
                raise SystemExit(f"FLEURS {lang}/{split} has only {len(sentence_ids)} unused sentences")
            # Real recordings and synthetic texts use different sentences, so the text cannot reveal the label.
            for sentence_id in sentence_ids[:count]:
                row = rng.choice(by_sentence[sentence_id])
                audio_path = fleurs_dir / FLEURS_LANGS[lang] / split / row["file"]
                clips.append(Clip(
                    key=f"fleurs/{lang}/{split}/{row['file']}", label="real", split=split, language=lang,
                    source=f"FLEURS {FLEURS_LANGS[lang]} {split}", consent_basis="FLEURS (CC-BY-4.0)",
                    # FLEURS does not publish speaker IDs; its train/dev/test splits are speaker-disjoint.
                    speaker_group_id=f"fleurs-{lang}-{split}-speakers",
                    source_group_id=f"fleurs-{lang}-sentence-{sentence_id}", generator_group_id=None,
                    load=lambda p=audio_path: sf.read(p, dtype="float32"),
                ))
            texts[(lang, split)] = [(sid, by_sentence[sid][0]["text"]) for sid in sentence_ids[count:2 * count]]
            seen_sentences.update(by_sentence)
    return clips, texts


# ---------------------------------------------------------------- synthetic ru/kk

class Synthesizers:
    def __init__(self, piper_dir: Path, espeak_data: Path, work_dir: Path):
        self.piper_dir = piper_dir
        self.espeak_data = espeak_data
        self.work_dir = work_dir
        self._piper: dict[str, object] = {}
        self._mms: dict[str, tuple[object, object]] = {}
        self._sapi: dict[str, Path] = {}

    def piper(self, generator: str, text: str, speaker: int | None) -> tuple[np.ndarray, int]:
        from piper import PiperVoice, SynthesisConfig

        if generator not in self._piper:
            self._piper[generator] = PiperVoice.load(self.piper_dir / PIPER_FILES[generator], espeak_data_dir=self.espeak_data)
        voice = self._piper[generator]
        chunks = list(voice.synthesize(text, syn_config=SynthesisConfig(speaker_id=speaker)))
        audio = np.frombuffer(b"".join(c.audio_int16_bytes for c in chunks), dtype="<i2").astype(np.float32) / 32768
        return audio, chunks[0].sample_rate

    def mms(self, generator: str, text: str, seed: int) -> tuple[np.ndarray, int]:
        import torch
        from transformers import AutoTokenizer, VitsModel

        name = "facebook/" + generator
        if generator not in self._mms:
            self._mms[generator] = (AutoTokenizer.from_pretrained(name), VitsModel.from_pretrained(name).eval())
        tokenizer, model = self._mms[generator]
        torch.manual_seed(seed)
        with torch.no_grad():
            waveform = model(**tokenizer(text, return_tensors="pt")).waveform[0].numpy()
        return waveform.astype(np.float32), model.config.sampling_rate

    def prepare_sapi(self, jobs: list[tuple[str, str]]) -> None:
        """Render all SAPI texts in one PowerShell call (Windows only)."""
        if not jobs:
            return
        out_dir = self.work_dir / "sapi"
        out_dir.mkdir(parents=True, exist_ok=True)
        job_file = self.work_dir / "sapi_jobs.json"
        job_file.write_text(json.dumps([{"id": i, "text": t} for i, t in jobs], ensure_ascii=False), encoding="utf-8")
        script = (
            "Add-Type -AssemblyName System.Speech;"
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.SelectVoice('Microsoft Irina Desktop');"
            f"$jobs = Get-Content -Raw -Encoding UTF8 '{job_file}' | ConvertFrom-Json;"
            f"foreach ($j in $jobs) {{ $s.SetOutputToWaveFile('{out_dir}\\' + $j.id + '.wav'); $s.Speak($j.text) }};"
            "$s.Dispose()"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True)
        for job_id, _ in jobs:
            self._sapi[job_id] = out_dir / f"{job_id}.wav"

    def sapi(self, job_id: str) -> tuple[np.ndarray, int]:
        return sf.read(self._sapi[job_id], dtype="float32")


def synthetic_clips(texts, synth: Synthesizers, rng: random.Random) -> list[Clip]:
    clips: list[Clip] = []
    sapi_jobs: list[tuple[str, str]] = []
    for (lang, split), sentences in sorted(texts.items()):
        generators = GENERATORS[lang][split]
        for index, (sentence_id, text) in enumerate(sentences):
            generator = generators[index % len(generators)]
            speaker = rng.randrange(6) if generator == "piper-kk-issai" else None
            key = f"synthetic/{generator}/{lang}/{split}/{sentence_id}"
            if generator.startswith("piper"):
                load = lambda g=generator, t=text, s=speaker: synth.piper(g, t, s)
            elif generator.startswith("mms"):
                load = lambda g=generator, t=text, k=index: synth.mms(g, t, k)
            else:
                job_id = opaque_id(key)
                sapi_jobs.append((job_id, text))
                load = lambda j=job_id: synth.sapi(j)
            clips.append(Clip(
                key=key, label="synthetic", split=split, language=lang, source=f"synthetic {generator}",
                consent_basis=GENERATOR_LICENSE[generator],
                speaker_group_id=f"{generator}-speaker-{speaker if speaker is not None else 0}",
                source_group_id=f"fleurs-{lang}-sentence-{sentence_id}", generator_group_id=generator, load=load,
            ))
    synth.prepare_sapi(sapi_jobs)
    return clips


# ---------------------------------------------------------------- ASVspoof 2019 LA

def asvspoof_clips(asv_dir: Path, rng: random.Random) -> list[Clip]:
    import pyarrow.parquet as pq

    official = {}
    protocol = asv_dir / "official_eval_protocol.txt"
    for line in protocol.read_text(encoding="utf-8").splitlines():
        speaker, utt, _, system, key = line.split()
        official[utt] = (speaker, system if system != "-" else "bonafide", key)

    clips: list[Clip] = []
    columns = ["speaker_id", "audio_file_name", "system_id", "key"]
    train = pq.read_table(asv_dir / "train.parquet", columns=columns).to_pylist()
    evaluation = pq.read_table(asv_dir / "eval.parquet", columns=columns).to_pylist()
    for index, row in enumerate(evaluation):  # trust the mirror only where it matches the official key
        speaker, system, key = official.get(row["audio_file_name"], (None, None, None))
        expected_key = "bonafide" if row["key"] == 0 else "spoof"
        if (speaker, key) != (row["speaker_id"], expected_key) or (system != "bonafide" and system != row["system_id"]):
            raise SystemExit(f"ASVspoof mirror row {index} does not match the official eval protocol")

    index_of = {
        "train": {r["audio_file_name"]: i for i, r in enumerate(train)},
        "eval": {r["audio_file_name"]: i for i, r in enumerate(evaluation)},
    }
    eval_speakers = sorted({row["speaker_id"] for row in evaluation})
    rng.shuffle(eval_speakers)
    half = len(eval_speakers) // 2
    speakers_for = {"dev": set(eval_speakers[:half]), "test": set(eval_speakers[half:])}

    def pick(rows, split, table):
        bona_count, spoof_count = ASVSPOOF_COUNTS[split]
        allowed = speakers_for.get(split)
        pool = [(i, r) for i, r in enumerate(rows) if allowed is None or r["speaker_id"] in allowed]
        bona = [(i, r) for i, r in pool if r["key"] == 0]
        chosen = rng.sample(bona, bona_count)
        attacks = ASVSPOOF_ATTACKS[split]
        for n, attack in enumerate(attacks):
            spoofs = [(i, r) for i, r in pool if r["key"] == 1 and r["system_id"] == attack]
            share = spoof_count // len(attacks) + (1 if n < spoof_count % len(attacks) else 0)
            chosen += rng.sample(spoofs, share)
        for row_index, row in chosen:
            is_real = row["key"] == 0
            clips.append(Clip(
                key=f"asvspoof2019/{table}/{row['audio_file_name']}", label="real" if is_real else "synthetic",
                split=split, language="en", source=f"ASVspoof 2019 LA {table}",
                consent_basis="ASVspoof 2019 (ODC-By), HF mirror Bisher/ASVspoof_2019_LA",
                speaker_group_id=f"asvspoof2019-{row['speaker_id']}",
                source_group_id=f"asvspoof2019-{row['audio_file_name']}",
                generator_group_id=None if is_real else f"asvspoof2019-{row['system_id']}",
                load=lambda t=table, i=row_index: load_asvspoof(asv_dir, t, i),
            ))

    pick(train, "train", "train")
    pick(evaluation, "dev", "eval")
    pick(evaluation, "test", "eval")
    wanted: dict[str, set[int]] = defaultdict(set)
    for clip in clips:
        table, name = clip.key.split("/")[1:3]
        wanted[table].add(index_of[table][name])
    preload_asvspoof(asv_dir, wanted)
    return clips


_ASV_AUDIO: dict[tuple[str, int], bytes] = {}


def preload_asvspoof(asv_dir: Path, wanted: dict[str, set[int]]) -> None:
    """Read each needed parquet row group once and keep only the chosen clips' bytes."""
    import pyarrow.parquet as pq

    for table, indices in wanted.items():
        parquet = pq.ParquetFile(asv_dir / f"{table}.parquet")
        first = 0
        for group in range(parquet.num_row_groups):
            rows = parquet.metadata.row_group(group).num_rows
            needed = sorted(i for i in indices if first <= i < first + rows)
            if needed:
                audio = parquet.read_row_group(group, columns=["audio"]).column("audio")
                for i in needed:
                    _ASV_AUDIO[(table, i)] = audio[i - first].as_py()["bytes"]
            first += rows


def load_asvspoof(asv_dir: Path, table: str, index: int) -> tuple[np.ndarray, int]:
    return sf.read(io.BytesIO(_ASV_AUDIO[(table, index)]), dtype="float32")


# ---------------------------------------------------------------- main

def iter_rows(clips: list[Clip], out_dir: Path, ffmpeg: str) -> Iterator[dict[str, object]]:
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    for number, clip in enumerate(clips, start=1):
        sample_id = opaque_id(clip.key)
        destination = samples_dir / f"{sample_id}.ogg"
        if not destination.exists():
            samples, rate = clip.load()
            encode_opus(condition_audio(samples, rate), rate, destination, ffmpeg)
        if number % 200 == 0:
            print(f"  {number}/{len(clips)} clips", flush=True)
        row = {
            "sample_id": sample_id, "path": f"samples/{sample_id}.ogg", "label": clip.label, "split": clip.split,
            "language": clip.language, "source": clip.source, "condition": CONDITION, "consent_basis": clip.consent_basis,
            "speaker_group_id": opaque_id(clip.speaker_group_id), "source_group_id": opaque_id(clip.source_group_id),
        }
        if clip.generator_group_id:
            row["generator_group_id"] = clip.generator_group_id
        yield row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fleurs", type=Path, default=REPOSITORY_ROOT / "data/raw/fleurs")
    parser.add_argument("--asvspoof", type=Path, default=REPOSITORY_ROOT / "data/raw/asvspoof2019_la")
    parser.add_argument("--piper", type=Path, default=REPOSITORY_ROOT / "models/piper")
    parser.add_argument("--espeak-data", type=Path, required=True,
                        help="Copy of piper_tts/espeak-ng-data on an ASCII-only path (espeak-ng cannot open non-ASCII paths)")
    parser.add_argument("--out", type=Path, default=REPOSITORY_ROOT / "evaluation/audio")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-asvspoof", action="store_true",
                        help="Build only the FLEURS and synthetic ru/kk clips (for a partial early run)")
    args = parser.parse_args()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg is required")
    rng = random.Random(args.seed)
    with tempfile.TemporaryDirectory(prefix="voiceshield-build-") as work:
        real, texts = fleurs_clips(args.fleurs, rng)
        synth = synthetic_clips(texts, Synthesizers(args.piper, args.espeak_data, Path(work)), rng)
        asv = [] if args.no_asvspoof else asvspoof_clips(args.asvspoof, rng)
        clips = real + synth + asv
        print(f"Building {len(clips)} clips into {args.out / 'samples'}", flush=True)
        rows = list(iter_rows(clips, args.out, ffmpeg))

    manifest = args.out / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    counts = Counter((r["split"], r["language"], r["label"]) for r in rows)
    generators = Counter((r["split"], r.get("generator_group_id", "-")) for r in rows if r["label"] == "synthetic")
    summary = {
        "seed": args.seed, "condition": CONDITION, "rows": len(rows),
        "counts": {f"{s}/{lang}/{label}": n for (s, lang, label), n in sorted(counts.items())},
        "synthetic_generators": {f"{s}/{g}": n for (s, g), n in sorted(generators.items())},
    }
    (args.out / "dataset-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
