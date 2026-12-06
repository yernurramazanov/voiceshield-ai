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

## AI model evaluation — pending

The API-backed model has not been evaluated because no API key was available in this environment. `.env.example` is preconfigured for OpenRouter's OpenAI-compatible free-model router; add your own key to the local `.env`. The router can select a different free model for each request. The evaluation report records the actual model IDs returned, but scores may vary as routing and available free models change. Current OpenRouter docs list a 50-request/day limit for free variants, so the full 42-message comparison should be run once per day at most; check the provider's current quota before running.

```powershell
$env:PYTHONPATH = "src"
python scripts/evaluate.py --mode ai
```

To compare both runs directly on the same dataset, use `--mode compare` (one model request per example). First try `--limit 2` to confirm the key and endpoint; successful and failed attempts may count toward the daily limit.

Record provider, exact model ID, date, full output, and errors. Compare against the baseline on the same frozen test set. The proposal's target of about 300 labeled messages and the voice detector metrics remain outstanding.
