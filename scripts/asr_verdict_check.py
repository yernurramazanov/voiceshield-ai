"""Usage: python scripts/asr_verdict_check.py . data/messages_test.jsonl  (needs requirements-train.txt and the Piper voices)

Does a smaller Whisper change the scam verdict? Synthesize held-out test messages, transcribe, compare verdicts.
"bot" is the pipeline the bot uses (base detection, Kazakh-tuned model for Kazakh, small otherwise)."""
import json, random, re, sys, time, tempfile, shutil
from pathlib import Path
import numpy as np
root = Path(sys.argv[1]); sys.path[:0] = [str(root / "src"), str(root / "scripts")]
from build_voice_dataset import encode_opus
from voiceshield.audio import decode_to_float32
from voiceshield.risk import analyze_baseline
from voiceshield.transcription import LocalWhisperTranscriber
from piper import PiperVoice, SynthesisConfig
from faster_whisper import WhisperModel
ff = shutil.which("ffmpeg")
import os; ESPEAK = Path(os.environ.get("ESPEAK_DATA", "D:/voiceshield-cache/espeak-ng-data"))  # ASCII-only copy of espeak-ng-data
msgs = [json.loads(l) for l in (Path(sys.argv[2])).read_text(encoding="utf-8").splitlines() if l.strip()]
rng = random.Random(7); sel = []
for lang in ("ru", "kk"):
    for lab, n in (("Scam", 8), ("Suspicious", 5), ("Safe", 7)):
        pool = [m for m in msgs if m["language"] == lang and m["label"] == lab]; sel += rng.sample(pool, n)
voices = {"ru": PiperVoice.load(root / "models/piper/ru_RU-denis-medium.onnx", espeak_data_dir=ESPEAK),
          "kk": PiperVoice.load(root / "models/piper/kk_KZ-issai-high.onnx", espeak_data_dir=ESPEAK)}
small = WhisperModel("small", device="cpu", compute_type="int8", download_root=str(root / "models/whisper"))
base = WhisperModel("base", device="cpu", compute_type="int8", download_root=str(root / "models/whisper"))
def norm(t): return re.sub(r"[^\w ]", "", t.casefold()).split()
def wer(ref, hyp):
    r, h = norm(ref), norm(hyp); d = list(range(len(h) + 1))
    for i, a in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, b in enumerate(h, 1): prev, d[j] = d[j], min(d[j] + 1, d[j-1] + 1, prev + (a != b))
    return d[-1] / max(1, len(r))
kw = dict(beam_size=1, vad_filter=True, temperature=0.0, condition_on_previous_text=False)
def run(detect_model, decode_model, x):
    t = time.perf_counter(); lang = LocalWhisperTranscriber.detect_language(detect_model, x)
    segs, _ = decode_model.transcribe(x, language=lang, **kw); text = " ".join(s.text.strip() for s in segs)
    return text, time.perf_counter() - t, lang
configs = {"small": (small, small), "base": (base, base), "base-detect+small": (base, small), "bot": (None, None)}
bot = LocalWhisperTranscriber()  # the bot's own pipeline: base detection, Kazakh model for kk, small otherwise
def run_bot(ogg):
    t = time.perf_counter(); text = bot.transcribe(ogg)
    return text, time.perf_counter() - t, None
res = {k: [] for k in configs}; tmp = Path(tempfile.mkdtemp())
for i, m in enumerate(sel):
    v = voices[m["language"]]
    chunks = list(v.synthesize(m["text"], syn_config=SynthesisConfig(speaker_id=0 if m["language"] == "kk" else None)))
    audio = np.concatenate([c.audio_float_array for c in chunks]); rate = chunks[0].sample_rate
    encode_opus(audio, rate, tmp / "a.ogg", ff); x = decode_to_float32((tmp / "a.ogg").read_bytes(), 300.0)
    want = analyze_baseline(m["text"]).label
    for k, (dm, cm) in configs.items():
        if k == "bot":
            text, sec, _ = run_bot((tmp / "a.ogg").read_bytes()); lang = LocalWhisperTranscriber.detect_language(base, x)
        else:
            text, sec, lang = run(dm, cm, x)
        res[k].append({"lang": m["language"], "same_verdict": analyze_baseline(text).label == want, "wer": wer(m["text"], text), "sec": sec, "dur": len(x) / 16000, "lang_ok": lang == m["language"]})
    print(i, m["language"], {k: (round(v[-1]["wer"], 2), v[-1]["same_verdict"], round(v[-1]["sec"], 1)) for k, v in res.items()}, flush=True)
import statistics as st
out = {}
for k, v in res.items():
    out[k] = {lang: {"clips": len(g), "verdict_agreement": round(sum(r["same_verdict"] for r in g) / len(g), 3),
                     "median_wer": round(st.median(r["wer"] for r in g), 3), "language_detected_ok": round(sum(r["lang_ok"] for r in g) / len(g), 3),
                     "median_s": round(st.median(r["sec"] for r in g), 2), "max_s": round(max(r["sec"] for r in g), 2)}
              for lang in ("ru", "kk") for g in [[r for r in v if r["lang"] == lang]]}
out["clip_seconds_median"] = round(st.median(r["dur"] for r in res["small"]), 1)
print(json.dumps(out, indent=2))
