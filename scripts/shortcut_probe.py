"""Shortcut probe: can 8 trivial signal statistics (silence share, energy spread, spectral centroid, ZCR, duration) separate real from synthetic clips without WavLM? Writes evaluation/audio/shortcut-probe-report.json."""
import json, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root / "src"), str(root / "scripts")]
from voiceshield.audio import decode_to_float32, condition_audio, MAX_SECONDS
from evaluate_audio import discrete_eer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
man = root / "evaluation/audio/manifest.jsonl"
rows = [json.loads(l) for l in man.read_text(encoding="utf-8").splitlines() if l.strip()]
def feats(x):
    x = condition_audio(x, 16000)
    f = x[: len(x) // 400 * 400].reshape(-1, 400)
    e = 10 * np.log10((f ** 2).mean(1) + 1e-10)
    spec = np.abs(np.fft.rfft(f * np.hanning(400), axis=1))
    freqs = np.fft.rfftfreq(400, 1 / 16000)
    cent = (spec * freqs).sum(1) / (spec.sum(1) + 1e-9)
    zcr = (np.diff(np.sign(f), axis=1) != 0).mean(1)
    return [ (e < e.max() - 40).mean(), (e < e.max() - 30).mean(), e.std(), np.percentile(e, 5), cent.mean(), cent.std(), zcr.mean(), len(x) / 16000 ]
X = {r["sample_id"]: feats(decode_to_float32((man.parent / r["path"]).read_bytes(), MAX_SECONDS)) for r in rows}
def arr(split, lang=None):
    s = [r for r in rows if r["split"] == split and (lang is None or r["language"] == lang)]
    return np.array([X[r["sample_id"]] for r in s]), np.array([r["label"] == "synthetic" for r in s], int)
xt, yt = arr("train"); sc = StandardScaler().fit(xt); m = LogisticRegression(max_iter=5000, class_weight="balanced").fit(sc.transform(xt), yt)
out = {}
for lang in (None, "ru", "kk", "en"):
    x, y = arr("test", lang)
    p = m.predict_proba(sc.transform(x))[:, 1]
    out[lang or "all"] = round(discrete_eer(["synthetic" if v else "real" for v in y], p.tolist())["discrete_eer"], 4)
report = json.dumps({"probe": "8 simple signal statistics + logistic regression, trained on train, test EER", "test_eer": out}, indent=2)
(root / "evaluation/audio/shortcut-probe-report.json").write_text(report + "\n", encoding="utf-8")
print(report)
