# Evaluation status

## Baseline development-pilot run

- Date: 2026-12-07
- Dataset: `data/evaluation.jsonl`, 42 synthetic text examples across Russian, Kazakh, and English
- System: multilingual weighted rules baseline (`source=rules`)
- Accuracy: 0.667
- Macro precision: 0.758
- Macro recall: 0.739
- Macro F1: 0.684
- Class recall: Safe 1.000, Suspicious 0.818, Scam 0.400

The rules were changed after inspecting examples from this pilot, so this result is for development only and is not an unbiased held-out score. The Scam recall also shows a meaningful failure mode: the baseline often marks scams Suspicious rather than Scam. Keep the warning conservative, and measure a frozen version on a separately labeled test set.

## Initial routed AI evaluation — 2026-12-07

- Provider: OpenRouter free-model router (`openrouter/free`); 42 requests, no charge reported by the free route.
- Code revision used: `babe2b961b1a3a04a472fc859b6d8b033f66ecd6` on `main`.
- Execution environment: Windows, Python 3.12.14; commands were run from the repository root in PowerShell.
- Evaluation command: `python scripts/evaluate.py --mode compare`.
- Verification command: `python -m unittest discover -s tests -v` (17 tests passed on this code revision).
- Dataset: the same 42-message synthetic development pilot as the baseline above.
- AI-mode result is the LLM+rules hybrid: the LLM classifies each message, then the application keeps a higher-severity rules verdict when the baseline finds stronger danger signals. Accuracy: 0.857; macro precision: 0.861; macro recall: 0.845; macro F1: 0.853.
- Baseline accuracy: 0.667; macro precision: 0.758; macro recall: 0.739; macro F1: 0.684.
- AI-minus-baseline deltas: accuracy +0.190; macro precision +0.103; macro recall +0.106; macro F1 +0.169.
- Actual models returned (8): `baidu/ernie-5.5-flash-preview:free`, `liquid/lfm-3-1.7b:free`, `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`, `nvidia/nemotron-3-ultra-550b-a55b:free`, `nvidia/nemotron-3.5-lightning:free`, `nvidia/nemotron-3.5-super-vl:free`, `particle-ai/particle-1:free`, `recursive/flint-v1.1:free`.
- Machine-readable summary: `evaluation/openrouter-free-2026-12-07.json`.

This is a development diagnostic, not a controlled model benchmark: OpenRouter selected different models across requests, and the rules were adjusted after reviewing this same pilot. The AI/baseline comparison uses the same examples, but the set is small, synthetic, and not held out. Do not present it as final performance. Use one fixed model (or report a fixed routing policy) on a larger independently reviewed test set before making final claims.

## Reproduce the checks

From the repository root, after installing Python 3.11+:

```powershell
python -m unittest discover -s tests -v
python scripts/evaluate.py --mode baseline
python scripts/evaluate.py --mode compare
```

The first command is offline. The compare command reads `AI_API_KEY`, `AI_BASE_URL`, and `AI_MODEL` from a local `.env`, sends one text request per row to the configured provider, and prints the aggregate report. The comparison script labels examples from `data/evaluation.jsonl`, scores the rules and AI-mode outputs on those exact same rows, computes accuracy and per-class precision/recall/F1, then macro-averages each metric across the three labels. Its confusion matrix counts expected label by predicted label. The actual returned model IDs and the saved aggregate results are in `openrouter-free-2026-12-07.json`.

For a defense, show the commands in a terminal rooted at the repository and open the JSON report. Keep `.env` closed and never put its API key in screenshots, logs, or the demo video.

## Held-out text test set — rules baseline (2026-12-07)

- Dataset: `data/messages_test.jsonl`, 300 synthetic messages (ru 120, kk 120, en 60; Scam 120, Suspicious 75, Safe 105), written by Gemini through the Antigravity CLI from [`LABELING.md`](LABELING.md). It was committed (frozen) before the first evaluation on it; no rule was changed after seeing its results. More than half of the Safe messages contain trigger words (money, card, code, urgent, mom, bank, link) in harmless contexts, so false alarms are measurable.
- Labels were produced by the same LLM that wrote the messages and spot-checked by Claude; a human review of the labels, especially Kazakh, is still recommended before final claims.
- Rules were revised on the 42-message pilot only (the pilot now scores 1.0, which shows overfitting to the pilot, not quality). Command: `python scripts/evaluate.py --mode baseline --data data/messages_test.jsonl`; full output in `text/baseline-test.json`.

| Metric | All | ru | kk | en |
| --- | --- | --- | --- | --- |
| Accuracy | 0.647 | 0.667 | 0.650 | 0.600 |
| Macro F1 | 0.622 | 0.645 | 0.627 | 0.559 |
| False-alarm rate (Safe → any warning) | 0.029 | 0.024 | 0.048 | 0.000 |
| Scam warning rate (Scam → Suspicious or Scam) | 0.808 | 0.812 | 0.833 | 0.750 |

- Exact Scam recall is 0.392: the rules warn about most scams but usually say Suspicious rather than Scam; 23 of 120 scams (19%) get no warning at all, and 30 of 75 Suspicious messages are marked Safe.
- Rules latency: median 2.6 ms, p95 3.8 ms per message (laptop CPU).
- This is a synthetic set; it says nothing about real-world scam prevalence.

## Final AI evaluation — pending

The AI evaluation on the frozen held-out set is still pending: it needs one request per message (300), more than the free OpenRouter daily quota, so it needs either a paid/fixed-model key or a run split across days with `--limit`. `.env.example` is preconfigured for OpenRouter's OpenAI-compatible free-model router; add your own key to the local `.env`. The router can select a different free model for each request. The evaluation report records the actual model IDs returned, but scores may vary as routing and available free models change. Current OpenRouter docs list a 50-request/day limit for free variants, so the full 42-message comparison should be run once per day at most; check the provider's current quota before running.

```powershell
$env:PYTHONPATH = "src"
python scripts/evaluate.py --mode ai
```

To compare both runs directly on the same dataset, use `--mode compare` (one model request per example). First try `--limit 2` to confirm the key and endpoint; successful and failed attempts may count toward the daily limit.

Record provider, exact model ID, date, full output, and errors. Compare against the baseline on the same frozen test set. The proposal's target of about 300 labeled messages and the voice detector metrics remain outstanding.
