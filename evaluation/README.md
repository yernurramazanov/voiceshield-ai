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

The first command is offline. It also checks the text datasets and fails if the published rules metrics no longer match the code (`tests/test_datasets.py`); after an intended rule change, commit a new report and update `REPORTS` there. The compare command reads `AI_API_KEY`, `AI_BASE_URL`, and `AI_MODEL` from a local `.env`, sends one text request per row to the configured provider, and prints the aggregate report. The comparison script labels examples from `data/evaluation.jsonl`, scores the rules and AI-mode outputs on those exact same rows, computes accuracy and per-class precision/recall/F1, then macro-averages each metric across the three labels. Its confusion matrix counts expected label by predicted label. The actual returned model IDs and the saved aggregate results are in `openrouter-free-2026-12-07.json`.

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

## Rule revision on a separate dev set (2026-12-08)

- New dev set `data/messages_dev.jsonl` (150 messages; ru 60, kk 60, en 30; same label mix), written by Gemini from `LABELING.md` only and committed before use. No duplicates of test or pilot messages; card numbers are masked placeholders.
- Rules were revised on dev errors with general cues: a card number shared for a transfer, card-data requests (CVV "three digits", expiry, card PIN, online-banking password), fees to receive a prize or payout, "can't talk / don't call", unsolicited job/loan/cash-on-delivery offers, writing from someone else's or a temporary number, a push to open a link.
- One step was taken back after seeing the test set: on dev, a link on its own had been made a weak cue (Gemini labeled harmless recipe links Safe), which turned 23 test messages that are Suspicious only because of a link into Safe. `LABELING.md` says "a link without a credential request" is Suspicious, so the rule went back to the guide. **Because this correction was made after the test run, v3 test numbers are no longer a clean held-out score**; v2 is the last clean one.

| Test set (300) | v1 (2026-12-07) | v2 dev-tuned, clean | v3 guide-consistent link rule |
| --- | --- | --- | --- |
| Accuracy | 0.647 | 0.677 | 0.760 |
| Macro F1 | 0.622 | 0.637 | 0.746 |
| False-alarm rate | 0.029 | 0.029 | 0.067 |
| Scam warning rate | 0.808 | 0.900 | 0.950 |
| Exact Scam recall | 0.392 | 0.617 | 0.667 |

- v3 by language: ru accuracy 0.750, kk 0.742, en 0.817. Kazakh false alarms are the highest (11.9%).
- Dev (tuned on, optimistic): accuracy 0.640 → 0.913. Pilot still 1.0.
- Full outputs: `text/baseline-test-v2.json`, `text/baseline-test-v3.json`, `text/baseline-dev-v2.json`, `text/baseline-pilot-v2.json`.

## Label review and dev-label fix (2026-12-09)

- The 120 Kazakh test messages were reviewed against `LABELING.md` by the coding agent (Claude), without looking at rule or AI predictions. This is **not** the human native-speaker check, which is still recommended.
- Result: no clear label errors; labels kept unchanged (the test set stays frozen). Three Suspicious messages could reasonably be Safe (`test-kk-suspicious-014` asks a neighbour for a phone number, `-024` asks whether you are home for a water delivery, `-030` a child asks for lunch money) and two rental prepayment scams are close to Suspicious (`test-kk-scam-023`, `-040`). One hard negative uses "аударым" (money transfer) where "аударма" (translation) is meant (`test-kk-safe-015`).
- Dev set: 7 Safe messages with a link and no credential request (recipe, cat photo, café menu; ru 3, kk 3, en 1) contradicted the guide ("a link without a credential request" is Suspicious) and were relabeled Suspicious. The test set had no such case. Dev with the current rules: accuracy 0.960 (`text/baseline-dev-v3.json`); the rules were tuned on dev, so this is optimistic.

## Human check of Kazakh labels (2026-12-20)

- Arnur, a team member, labeled 40 of the 120 Kazakh test messages (random sample: 20 Scam, 10 Suspicious, 10 Safe) on a page that did not show the saved labels. After the first round the instructions were made clearer, and 32 messages were labeled again: the 25 that differed or were "not sure", and 7 that matched. The page said so, therefore the second round is not independent of the labels.

| | Round 1 (40) | After round 2 (40) |
| --- | --- | --- |
| Same label | 15 | 21 |
| Not sure | 9 | 3 |
| Agree whether to warn at all (Scam or Suspicious against Safe), "not sure" left out | 26 of 31 | 33 of 37 |

- All 10 Safe messages were confirmed. The main difference is between Scam and Suspicious: 12 of the 20 Scam messages ended as Suspicious, 3 as Scam, 3 as Safe, 2 as not sure.
- The three Scam messages called Safe imitate a bank or eGov and ask for a code or card data (`test-kk-scam-006`, `-016`, `-017`). Under `LABELING.md` they are Scam. For `-006` the comment was that the eGov site can be trusted; the address in the message is not eGov's. Such messages can look trustworthy to a careful reader.
- `test-kk-suspicious-013` (a collection for the boss's birthday) was called Safe both times, with the comment that this is normal among colleagues. This is a reasonable objection; the label stays borderline.
- **No label was changed**, because the test set is frozen and one reviewer is not enough to overrule it. The check supports the Safe labels of the sample and the decision to warn. It does not confirm the line between Scam and Suspicious, so exact accuracy on Kazakh should be read with care.
- The bot's 46 fixed Kazakh phrases were marked as correct in one quick pass, as were 10 explanations by Claude, one of which was in Russian. This pass is too weak to call the texts proofread.
- Answers and comments: `text/kazakh-human-review.json`.

## Disguised letters (2026-12-20)

- Swapping letters for look-alikes from the other alphabet ("кoд" with a Latin "o") or inserting invisible characters used to hide a message from the rules. Text is now normalized before matching (`normalize_text` in `src/voiceshield/risk.py`).
- `python scripts/evasion_check.py` disguises the dev set mechanically. Scams that get a warning, out of 60:

| Disguise | Before | Now |
| --- | --- | --- |
| None | 60 | 60 |
| Look-alike letters | 47 (4 called Scam) | 60 (57 called Scam) |
| Invisible characters | 21 (0 called Scam) | 60 (59 called Scam) |
| Every word as separate letters | 22 (0 called Scam) | 50 (32 called Scam) |

- Safe messages flagged, out of 45: one in every case, except two when every word is spelled out. All published dev, test and pilot metrics are unchanged.
- "к0д" and "п@роль" are read as "код" and "пароль". Not covered: other digits used as letters, and words written entirely in the other alphabet.

## Warnings about codes (2026-12-20)

- None of the three text sets contains a real one-time-code message, so the metrics did not show that the rules called every one of them Scam ("Your code is 4821. Do not share it with anyone"). The AI cannot lower a rules verdict, so the bot did the same.
- The rules now recognize a warning about codes. They drop the code-request signal only if nothing else is left once the warning and the stated code are removed: no request, no exception such as "except our employee", and no other cue.
- No verdict changed on the 492 messages of the three sets. The wording of the notices in `tests/test_risk.py` was written by the agent, so it shows intended behavior and is not an independent score. Adding real, anonymized bank SMS to a new dev set would measure it properly.

## AI evaluation on the 300-message test set (completed 2026-12-20)

All 300 verdicts are saved. The AI mode is the LLM plus the rules: a stronger rules verdict always wins. Both columns use the same 300 messages. Full output: `text/ai-test-report.json`.

| Metric | Rules only | AI + rules |
| --- | --- | --- |
| Accuracy | 0.760 | 0.830 |
| Macro F1 | 0.746 | 0.806 |
| Scam warning rate (Scam → Suspicious or Scam) | 0.950 | 1.000 |
| Exact Scam recall | 0.667 | 1.000 |
| False-alarm rate (Safe → any warning) | 0.067 | 0.229 |

| AI + rules by language | Accuracy | Macro F1 | False-alarm rate |
| --- | --- | --- | --- |
| en (60) | 0.917 | 0.906 | 0.143 |
| ru (120) | 0.892 | 0.878 | 0.119 |
| kk (120) | 0.725 | 0.680 | 0.381 |

- **The AI misses no scam in this set, but it warns about 24 of 105 Safe messages; the rules warn about 7.** In Kazakh it flags 38% of Safe messages and is slightly less accurate than the rules alone (0.725 against 0.742).
- **One small model causes much of this.** `liquid/lfm-3-1.7b:free` answered 29 messages with accuracy 0.52 and flagged 10 of its 14 Safe ones. The other ten models together flagged 14 of 91 (15%). Each model saw different messages, so this is a hint, not a ranking.
- **Waiting time.** Median 11.0 s, p95 88 s, slowest 304 s per message; 48 of 300 answers took longer than 35 s. The client's 35-second timeout limits each network wait, not the whole answer.
- **Limits.** This is a routed result from 11 free models over 12 days, not a benchmark of one model. The set is synthetic, its labels come from an LLM, and the v3 rules were corrected after seeing test results. A model chosen from these figures must be checked on other messages.

### How it was run


- Run in daily batches with saved verdicts (`text/ai-test-predictions.jsonl`, synthetic test ids and labels only). Requests go in a fixed hashed order, so each partial run mixes languages and labels.
- 2026-12-09: 49 of 300 done; the free route answered HTTP 429 (daily quota). 8 different free models answered. Partial numbers are not reported as results until the run is complete.
- 2026-12-09 (after the 00:00 UTC reset): 99 of 300 done, 50 new requests, no quota stop. 8 free models answered across both batches.
- 2026-12-15: 148 of 300 done. The run stopped once when a free model returned a reply without a JSON object; that message is retried first on the next run.
- 2026-12-16: 198 of 300 done, 50 new requests, no stop.
- 2026-12-17: 248 of 300 done, 50 new requests, no stop.
- 2026-12-19: 298 of 300 done, 50 new requests, no stop.
- 2026-12-20: 300 of 300 done, 2 new requests, no stop.

## Claude models for the text check (2026-12-20)

The free router was compared with Claude, using the stricter prompt from `scripts/compare_ai_settings.py`. The rule was committed before the first Claude request (`scripts/claude_text_check.py`). On 75 dev messages Claude Haiku 5.5 and Claude Opus 5.5 both qualified; Haiku had one more exact label (73 against 72) and was run once on the test set.

| Test set (300) | Rules only | Free router + rules | Claude Haiku 5.5 + rules |
| --- | --- | --- | --- |
| Accuracy | 0.760 | 0.830 | 0.917 |
| Macro F1 | 0.746 | 0.806 | 0.907 |
| Scams without any warning | 6 of 120 | 0 of 120 | 0 of 120 |
| Safe messages flagged | 7 of 105 | 24 of 105 | 17 of 105 |
| Safe flagged, ru / kk / en | 1 / 5 / 1 | 5 / 16 / 3 | 7 / 7 / 3 |
| Suspicious messages called Safe | 24 of 75 | 11 of 75 | 7 of 75 |
| Median / p95 time | 2.6 / 3.8 ms | 11.0 / 88 s | 2.1 / 4.2 s |

- **The rule failed on one of its conditions.** False alarms had to be no higher in any language, and in Russian they rose from 5 to 7 of 42. All other conditions passed. Using Claude in the bot would therefore be a decision against the rule and must be recorded as one.
- Model and prompt changed together, so the gain cannot be assigned to either. The two runs were made on different days.
- The stricter prompt was written after the router's per-model errors on this test set were published. The sets are synthetic, with labels written by an LLM.
- The comparison was run by a Claude agent. All answers are saved in `text/claude-*-predictions.jsonl`.
- **Repeated with the answer language named (the bot's current prompt).** The first version explained 13 of 60 Russian and Kazakh dev messages in English; after the change a count over the 375 dev and test messages found none. That count takes any text with a Kazakh letter for Kazakh, so it misses a Russian explanation that quotes the message, and one such answer was seen later by chance. A stricter recount of 60 new answers on the dev messages, without quoted words, found none. So it is rare, not impossible. The test set gave accuracy 0.927, macro F1 0.918, 13 of 105 Safe messages flagged (ru 4, kk 7, en 2), no scam missed, 8 of 75 Suspicious messages called Safe, median 2.2 s, p95 4.6 s. This was a second look at the test set, made to check the change and not to choose anything. Differences of a few messages between the runs may be chance, so it does not turn the failed rule into a passed one. Files: `text/claude-*-language-*`.
- Estimated cost: $0.57 for the first 450 requests and $0.08 for the repeat; about $0.0002 per message with Haiku.

## Earlier AI notes

`.env.example` is preconfigured for OpenRouter's OpenAI-compatible free-model router; add your own key to the local `.env`. The router can select a different free model for each request. The evaluation report records the actual model IDs returned, but scores may vary as routing and available free models change. Current OpenRouter docs list a 50-request/day limit for free variants, so the full 42-message comparison should be run once per day at most; check the provider's current quota before running.

```powershell
$env:PYTHONPATH = "src"
python scripts/evaluate.py --mode ai
```

To compare both runs directly on the same dataset, use `--mode compare` (one model request per example). First try `--limit 2` to confirm the key and endpoint; successful and failed attempts may count toward the daily limit.

Record provider, exact model ID, date, full output, and errors. Compare against the baseline on the same frozen test set.
