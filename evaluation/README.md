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

## Final AI evaluation — pending

The final evaluation on the larger frozen held-out set is still pending. `.env.example` is preconfigured for OpenRouter's OpenAI-compatible free-model router; add your own key to the local `.env`. The router can select a different free model for each request. The evaluation report records the actual model IDs returned, but scores may vary as routing and available free models change. Current OpenRouter docs list a 50-request/day limit for free variants, so the full 42-message comparison should be run once per day at most; check the provider's current quota before running.

```powershell
$env:PYTHONPATH = "src"
python scripts/evaluate.py --mode ai
```

To compare both runs directly on the same dataset, use `--mode compare` (one model request per example). First try `--limit 2` to confirm the key and endpoint; successful and failed attempts may count toward the daily limit.

Record provider, exact model ID, date, full output, and errors. Compare against the baseline on the same frozen test set. The proposal's target of about 300 labeled messages and the voice detector metrics remain outstanding.
