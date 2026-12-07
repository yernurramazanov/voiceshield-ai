# 2026-12-07 — Gemini review of the voice model before training (Yernur)

Tools: Claude Code (Opus 5.5) wrote the dataset builder, model and training code; Antigravity CLI (`agy`, `gemini-4-hydrogen-high`, read-only `--mode plan`) reviewed it **before any features were extracted**, so fixes did not require re-running anything expensive.

## Prompt

> Review scripts/build_voice_dataset.py, scripts/train_voice_model.py, src/voiceshield/voice_model.py, src/voiceshield/audio.py and combine_with_voice in src/voiceshield/risk.py. Look for train/dev/test leakage (speakers, sentences, generators), label shortcuts from audio processing, training/serving mismatch, metric/threshold errors, windowing bugs for long clips, and verdict-escalation logic. No style comments.

## Triage

| # | Finding | Decision |
|---|---|---|
| 1 | Training features skip `condition_audio` after Opus decoding while the bot applies it; features cached as float16 | **Valid.** Added `voice_model.window_features` (decode → condition → WavLM) used by both training and the bot; cache is float32 (new cache file `-v2`). |
| 2 | Dev/test scoring bypasses the bot's code path | Partly valid. With 1, features come from the bot's own path; test clips are ≤ 8 s, i.e. one window. Scores are now rounded like the bot's. Documented in the report. |
| 3 | Piper (VITS) appears in train and test, so "unseen generator" is overstated; dev has one generator per language | **Valid as a claim problem.** DATASET.md now says the Piper architecture is familiar even though test voices are new; results are broken down per generator (MMS, SAPI and ASVspoof A13–A18 are genuinely new). Not regenerated. |
| 4 | Shortcut risk: digital silence inside synthetic pauses vs noise in real recordings | Plausible. Listed as a limitation; per-generator results will be checked for suspiciously perfect scores before deciding on a noise-floor rebuild. |
| 5 | Score rounded after threshold comparison (0.49996 shows as 0.5 but labelled real) | **Valid.** Round first, then compare; regression test added. Tie-break of `discrete_eer` left unchanged. |
| 6 | Window loop: tail check is dead code, < 20 ms clips crash, plain mean over windows | **Valid.** Rewrote windowing: 8 s windows, tails < 2 s dropped, < 0.5 s input is "uncertain", duration-weighted mean. Tests added. |
| 7 | Empty transcript (baseline Suspicious) + synthetic voice became Scam; `bool`/NaN scores accepted | **Valid.** Scam escalation now needs non-empty content with a warning; non-finite or boolean scores are ignored. Tests added. |

Gemini also listed what was done right: sentence/speaker/attack separation with the official-protocol check, one shared codec for every clip, and dev-only selection with a pinned encoder revision.

## Raw Gemini output

```text
### Проблемы

1. **Несоответствие обработки при обучении и в боте (train/serving skew)** — [scripts/build_voice_dataset.py:347-348], [scripts/train_voice_model.py:53-54], [src/voiceshield/voice_model.py:96,106]
   - При сборке датасета `condition_audio` выполняется **до** `encode_opus` (причём на исходной частоте клипа — 22050 Гц у Piper/SAPI против 16000 Гц у остальных), а `train_voice_model.py:53` после `decode_to_float32` **не** вызывает `condition_audio` (плюс сохраняет эмбеддинги в `float16`, тогда как бот считает в `float32`).
   - Бот (`voice_model.py:96, 106`) сначала декодирует весь Telegram Opus, затем режет сырой сигнал на 8-секундные окна и только **потом** применяет `condition_audio` к каждому окну. В итоге бот иначе обрезает Opus pre-skip/padding, повторно нормирует RMS после кодека, а при паузе в начале голосового сообщения первое окно получает урезанный кусок речи (в обучении пауза вырезалась до отсчёта 8 с).

2. **Оценка `dev`/`test` не тестирует реальный инференс бота** — [scripts/train_voice_model.py:139-143]
   - Вопреки комментарию, `train()` гоняет `dev` и `test` через `detector.probability(features)` по кэшированным `float16`-фичам в обход `decode_to_float32`, `analyze_samples`, `condition_audio`, проверки `MIN_RMS` (`uncertain`) и округления скора.

3. **Утечка семейства генераторов и смещённый `dev`** — [scripts/build_voice_dataset.py:57-68,80-87]
   - Голоса разные, но один и тот же движок **Piper (VITS)** попадает в `train` и `test` для `ru` (`piper-ru-denis`/`dmitri` → `piper-ru-ruslan`) и во все три сплита для `kk` (`piper-kk-issai` → `iseke` → `raya`), плюс `mms-tts` в `test` также основан на VITS. Это нарушает заявленную проверку на невиданных генераторах.
   - На `dev` для `ru` и `kk` приходится по одному генератору (`sapi-ru-irina` и `piper-kk-iseke`), поэтому подбор слоя, `C` и порога подгоняется под особенности этих двух конкретных голосов.

4. **Аудио-подсказки метки (shortcuts) в `condition_audio`** — [src/voiceshield/audio.py:51-61]
   - Обрезка по `-40 dB` убирает тишину только по краям, оставляя `pad = 0.1 с` и не трогая внутренние паузы: у синтетики там идеальный ноль (до Opus), а у реальных записей FLEURS/ASVspoof — фоновый шум; вдобавок при шуме громче `-40 dB` края реальных записей не обрезаются вообще.
   - Единичный щелчок/всплеск на микрофоне в реальной записи завышает `energy.max()` и через `peak > 0.97` занижает общую громкость клипа ниже `-23 dBFS`, тогда как синтетика без щелчков стабильно остаётся на `-23 dBFS`.
   - Длина клипа ограничена только сверху (`MAX_SECONDS = 8.0`), оставляя распределение длительности как потенциальный признак.

5. **Ошибки выбора порога и округления** — [scripts/evaluate_audio.py:109-117], [scripts/train_voice_model.py:123-127], [src/voiceshield/voice_model.py:100-101]
   - `min(candidates)` в `discrete_eer` при равенстве `(abs(fpr - fnr), (fpr + fnr) / 2)` берёт **минимальный** `threshold` — то есть точный скор граничного `synthetic`-примера вместо середины зазора между классами. Любой новый синтетический клип чуть ниже этой границы (в т.ч. из-за разницы `float16`/`float32`) станет `real`.
   - В `voice_model.py:100-101` порог сравнивается с сырым `score`, а наружу отдаётся `round(score, 4)`: при `score = 0.49996` и пороге `0.5` вернётся `score: 0.5` с меткой `"more_likely_bona_fide"`.

6. **Баги оконного анализа длинных и коротких клипов** — [src/voiceshield/voice_model.py:84-99], [src/voiceshield/audio.py:48-50]
   - **Мёртвое условие и потеря хвоста (`voice_model.py:88, 92-93`):** из-за `range(0, max(1, len(samples) - window // 4), window)` любое окно после первого имеет длину `>= 2 с` (`window // 4`), поэтому проверка `len(chunk) < SAMPLE_RATE and scores` (< 1 с) никогда не выполняется; хвосты 1–2 с молча отбрасываются, а 2.1 с получают тот же вес, что и полные 8 с.
   - **Краш на коротком (< 20 мс) громком сигнале (`voice_model.py:84-96`, `audio.py:48-50`):** при длине `< 320` сэмплов и `RMS >= MIN_RMS` цикл не прерывается (`scores` пуст), и `condition_audio` кидает необработанный `ValueError("empty audio")`.
   - **Разбавление локальной подделки и усиление шума (`voice_model.py:94-99`):** простое среднее `sum(scores) / len(scores)` занижает оценку, если подделано только одно 8-секундное окно из длинного сообщения. А окно без речи, но с фоновым шумом `>= MIN_RMS` (0.003), `condition_audio` усиливает до `-23 dBFS`, превращая шум в полноценный голос при усреднении.

7. **Повышение вердикта в `combine_with_voice`** — [src/voiceshield/risk.py:103-104,156-162]
   - **Пустой текст становится `"Scam"`:** при сбое транскрибации или отсутствии речи `analyze_baseline("")` (`risk.py:103-104`) возвращает `"Suspicious"`, а `combine_with_voice` (`risk.py:159`) автоматически повышает любой `"Suspicious"` до **`"Scam"`** — хотя в тексте не было признаков мошенничества (вопреки контракту в докстринге).
   - **Язык, `bool`/`NaN` и `confidence`:** вызов с дефолтным `text=""` (`risk.py:158`) даёт `_language("") == "en"`, смешивая английский совет/причину с русскими или казахскими причинами из `result.reasons`. Проверка `isinstance(score, (float, int))` (`risk.py:156`) пропускает `bool` и `NaN`, а строка 162 переносит сырой `score` прямо в `confidence` вердикта (до `0.95` даже при `Safe`-тексте).

---

### Что сделано правильно

1. **Разделение предложений и дикторов (`scripts/build_voice_dataset.py:138-162, 275-290`):** в FLEURS `sentence_id` не пересекаются ни между сплитами, ни между `real` и `synthetic`; в ASVspoof 2019 LA атаки (`A01–A06`, `A07–A12`, `A13–A18` без `A16`/`A19`) и дикторы `eval` строго разведены между `dev` и `test` со сверкой по официальному протоколу.
2. **Единый кодек при сборке датасета (`scripts/build_voice_dataset.py:109-118`):** все клипы перед сохранением кодируются в единый `libopus` 24 kbps @ 16 kHz, что убирает тривиальные подсказки по формату/контейнеру и разнице частот дискретизации выше 8 кГц.
3. **Протокол заморозки и безопасность инференса (`scripts/train_voice_model.py:119-128`, `src/voiceshield/voice_model.py:21,62-63`, `src/voiceshield/audio.py:25`):** гиперпараметры и порог подбираются на `dev`, `test` оценивается один раз; ревизия энкодера (`ENCODER_REVISION`) проверяется при загрузке головы, а в FFmpeg включён `-protocol_whitelist pipe`.
```
