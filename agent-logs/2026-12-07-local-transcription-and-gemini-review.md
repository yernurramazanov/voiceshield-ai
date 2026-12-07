# 2026-12-07 — Local transcription + cross-agent review (Yernur)

Tools: Claude Code (Opus 5.5) wrote and tested the change; Antigravity CLI (`agy`, model `gemini-4-hydrogen-high`, read-only `--mode plan`) reviewed it. Claude triaged the review; nothing from Gemini was applied without a test or a real run.

## Prompt given to Gemini

> Code review of src/voiceshield/transcription.py, src/voiceshield/telegram_bot.py and tests/test_transcription.py (local Telegram voice transcription via faster-whisper). Find real bugs: correctness, audio written to disk, error handling, hangs, subprocess safety. No style comments.

## Triage

| # | Gemini finding | Decision |
|---|---|---|
| 1 | `detect_language` never returns None: Whisper gives a probability for every language, so the ru/kk/en filter is never empty | **Valid.** Our fake model returned one language, which hid it (finding 16). Now: keep Whisper's top guess if it is ru/kk/en; otherwise use the best supported language only if its probability is at least 0.1; otherwise let Whisper decide. Test fake now returns a full distribution. |
| 2 | `ffmpeg -i pipe:0` on untrusted bytes allows playlist formats (HLS/concat) to open files or URLs | **Valid hardening.** Added `-protocol_whitelist pipe` here and in the existing voice detector. |
| 3 | Calling `"ffmpeg"` by name on Windows can pick up a binary from the working directory | **Valid, cheap.** Now runs the absolute path returned by `shutil.which`. |
| 4 | M4A with `moov` at the end cannot be decoded from a pipe | True for some `audio` uploads; Telegram voice notes are OGG/Opus. Left as a known limitation. |
| 5 | `np.frombuffer` returns a read-only array | Not reproduced: real faster-whisper runs worked. No change. |
| 6 | Whitespace `WHISPER_BEAM_SIZE` crashes with ValueError | **Valid.** Now stripped and reported as a clear RuntimeError; test added. |
| 7 | No timeout on Whisper inference | Input is capped at 300 s; accepted. |
| 8–13, 15 | Pre-existing bot issues (single-threaded polling, read timeouts, offset handling, URL escaping, MIME for `audio`, empty `MAX_AUDIO_BYTES`) | Outside this change; recorded for later. |
| 14 | `del audio` only after the LLM call | **Valid, cheap.** Voice bytes are now released in `finally` right after transcription. |
| 16 | Unrealistic fake hides finding 1 | **Valid.** Fixed with 1. |
| 17 | `_decode` is never exercised by unit tests | True; it is covered by the real-audio run below instead of a mock. |

## What neither agent caught in tests: real-audio runs

- faster-whisper 1.2.1 + PyAV 19: `decode_audio` crashes with `TypeError` (`metadata_errors`). Unit tests with a fake model passed. Fixed by decoding with FFmpeg pipes.
- The existing LCNN detector never worked on real audio: FFmpeg writing WAV to a pipe leaves 2^31-1 in the frame-count header, so `_decode_wav_pcm16` always raised and the bot always said "unavailable". Fixed by counting the frames actually read; a regression test fails on the old code and passes on the new.
- After the fixes, on two Windows-TTS clips (synthetic, RU and EN): Whisper `small` transcribed both exactly; LCNN scored 0.92 and 0.95 synthetic (~1 s per clip). Two clips are a smoke test, not an evaluation.

## Raw Gemini output

```text
Ниже реальные баги, найденные при чтении `src/voiceshield/transcription.py`, `src/voiceshield/telegram_bot.py` и `tests/test_transcription.py`. Записи пользовательского аудио на диск в этих трёх файлах нет (декодирование идёт через `pipe:0`/`pipe:1` в памяти, на диск пишется только модель в `download_root`).

### `src/voiceshield/transcription.py`

1. **[transcription.py:55-62](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/src/voiceshield/transcription.py#L55-L62), [transcription.py:89](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/src/voiceshield/transcription.py#L89) — `detect_language` никогда не возвращает `None` для неподдерживаемых языков (корректность)**
   В реальном `faster-whisper` `all_probs` содержит все языки Whisper с ненулевой вероятностью (softmax). Фильтр `if lang in SUPPORTED_LANGUAGES` почти всегда даёт непустой словарь `scores`, поэтому даже для немецкого или турецкого аудио выбирается случайный из `("ru", "kk", "en")` вместо `None`. Кроме того, `detect_language(samples)` запускается до `vad_filter=True` (и в Whisper смотрит только первые 30 секунд): при тишине/шуме в начале клипа выбирается неверный язык и жёстко фиксируется для всей записи.

2. **[transcription.py:72](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/src/voiceshield/transcription.py#L72) — небезопасный автодетект формата в `ffmpeg -i pipe:0` (безопасность subprocess)**
   В `ffmpeg` подаются недоверенные байты из Telegram без ограничения протоколов и демуксеров (нет `-protocol_whitelist` / белого списка форматов). Автоопределение формата позволяет скормить плейлист/манифест (например, HLS `.m3u8`, `concat`, `sdp`), что в зависимости от сборки FFmpeg может вызывать локальное чтение файлов или внешние сетевые запросы (SSRF).

3. **[transcription.py:69-75](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/src/voiceshield/transcription.py#L69-L75) — подмена бинарника на Windows через вызов `"ffmpeg"` по имени (безопасность subprocess)**
   `shutil.which("ffmpeg")` используется только как булева проверка, а `subprocess.run` запускает `"ffmpeg"` без полного пути. На Windows поиск исполняемого файла может подхватить `ffmpeg.exe`/`ffmpeg.bat` из текущей рабочей директории раньше системного `PATH`.

4. **[transcription.py:72](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/src/voiceshield/transcription.py#L72) — сбой декодирования M4A/MP4 через `pipe:0` (корректность)**
   Бот принимает и `message["audio"]` (`telegram_bot.py:113`), куда часто попадают `.m4a`/`.mp4`. У многих таких файлов атом `moov` находится в конце файла, а `pipe:0` не поддерживает `seek`, из-за чего `ffmpeg` падает с ошибкой декодирования.

5. **[transcription.py:78](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/src/voiceshield/transcription.py#L78) — read-only буфер `np.frombuffer` (корректность)**
   `np.frombuffer(result.stdout, dtype=np.float32)` возвращает неизменяемый массив (`writeable=False`). При передаче в C-расширения / PyTorch / VAD-фильтры, требующие записываемый буфер или изменяющие массив на месте, возможны предупреждения или `ValueError: buffer source array is read-only`. Также при некратном 4 размере `stdout` упадёт с `ValueError` (если процесс не вернул ненулевой код).

6. **[transcription.py:41](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/src/voiceshield/transcription.py#L41) — необработанное падение на невалидном `WHISPER_BEAM_SIZE` (обработка ошибок)**
   Пробельная строка (например, `"   "`) в `WHISPER_BEAM_SIZE` истинна для `or 1` и приводит к `ValueError` в `int(...)`.

7. **[transcription.py:91-92](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/src/voiceshield/transcription.py#L91-L92) — отсутствие ограничения времени на `model.transcribe` (зависания)**
   Таймаут 60 с есть только у `ffmpeg`, а сам инференс Whisper на CPU и итерация по генератору `segments` никак не ограничены: сложный/зашумлённый 300-секундный клип или зацикливание декодера надолго подвесят процесс.

---

### `src/voiceshield/telegram_bot.py`

8. **[telegram_bot.py:135-146](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/src/voiceshield/telegram_bot.py#L135-L146) — однопоточная блокировка polling loop (зависания)**
   Скачивание, детекция, `ffmpeg`, CPU-транскрибация и запрос в LLM выполняются синхронно в основном цикле `getUpdates`. Пока обрабатывается одно длинное голосовое сообщение, бот полностью перестаёт отвечать всем остальным пользователям.

9. **[telegram_bot.py:82-85](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/src/voiceshield/telegram_bot.py#L82-L85), [telegram_bot.py:64-66](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/src/voiceshield/telegram_bot.py#L64-L66) — неполный перехват сетевых ошибок и отсутствие общего таймаута чтения (обработка ошибок / зависания)**
   - `except (HTTPError, URLError, TimeoutError, ...)` не ловит исключения, возникающие уже после `urlopen` внутри `response.read()` (например, `http.client.IncompleteRead`, `ConnectionResetError`, `ssl.SSLError`, `UnicodeDecodeError`), из-за чего они не оборачиваются в безопасный `RuntimeError` без URL/токена.
   - `timeout=40.0` в `urlopen` действует на одну сокетную операцию, а не на всё скачивание файла — медленная отдача по одному байту способна удерживать `_download_voice` часами.

10. **[telegram_bot.py:68](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/src/voiceshield/telegram_bot.py#L68) — `AttributeError`, если Telegram API вернёт не-dict JSON (обработка ошибок)**
    `result.get("ok")` упадёт с `AttributeError`, если распарсенный JSON окажется списком, числом или `null`.

11. **[telegram_bot.py:80](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/src/voiceshield/telegram_bot.py#L80) — подстановка `file_path` в URL без экранирования (корректность)**
    `file_path` вставляется в URL напрямую; если в имени/пути файла `audio` окажутся пробелы или спецсимволы, `urlopen` упадёт с `InvalidURL`.

12. **[telegram_bot.py:125](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/src/voiceshield/telegram_bot.py#L125) — захардкоженные `"voice.ogg"` и `"audio/ogg"` (корректность)**
    Для сообщений типа `audio` (`.mp3`, `.m4a`, `.wav`) игнорируются `file_name` и `mime_type` из объекта Telegram. В локальном Whisper это не мешает, но при `TRANSCRIPTION_BACKEND=api` внешний API получает неверный формат/MIME.

13. **[telegram_bot.py:144](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/src/voiceshield/telegram_bot.py#L144) — небезопасное обновление `offset` (корректность / зависание в цикле)**
    Если в `update` отсутствует `update_id` или он равен `None`, `int(update.get("update_id", 0))` либо сбросит `offset` в `1`, либо выбросит `TypeError` во внешний `except`, прервав обработку пачки обновлений без сдвига `offset` — одна и та же пачка будет зациклена каждые 3 секунды.

14. **[telegram_bot.py:126-127](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/src/voiceshield/telegram_bot.py#L126-L127) — `del audio` стоит после сетевого вызова `self.ai.analyze` (обработка ошибок / память)**
    Если `transcribe` или `ai.analyze` зависнет или упадёт с исключением, буфер `audio` (до 20 МБ) остаётся в памяти дольше необходимого; логичнее освобождать его сразу после `transcribe` (или через `try/finally`).

15. **[telegram_bot.py:169](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/src/voiceshield/telegram_bot.py#L169) — падение при пустом `MAX_AUDIO_BYTES=""` в `.env` (обработка ошибок)**
    `os.getenv("MAX_AUDIO_BYTES", "20000000")` при установленной пустой переменной вернёт `""`, что вызовет `ValueError` в `int(...)`.

---

### `tests/test_transcription.py`

16. **[test_transcription.py:44-47](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/tests/test_transcription.py#L44-L47), [test_transcription.py:17-28](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/tests/test_transcription.py#L17-L28) — нереалистичный мок скрывает баг №1 (корректность тестов)**
    `FakeWhisper(probs=[("de", 0.9)])` возвращает список из одного языка, тогда как реальный `faster-whisper` возвращает вероятности для всех языков (включая `ru`/`kk`/`en`). Из-за этого тест `test_unknown_language_falls_back_to_whisper_choice` проходит, хотя в продакшене ветка возврата `None` не работает.

17. **[test_transcription.py:31-34](file:///D:/%D1%84%D0%B0%D0%B9%D0%BD%D0%B0%D0%BB%20%D0%B8%D0%B8/tests/test_transcription.py#L31-L34) — полное отключение `_decode` в `FakeTranscriber` (корректность тестов)**
    `FakeTranscriber` подменяет `_decode` и возвращает `list` `[0.0] * 16_000` вместо `np.ndarray` с `writeable=False`. Из-за этого вызов `ffmpeg`, обработка ошибок/таймаутов `subprocess.run`, проверка `beam_size`/`vad_filter` и поведение read-only буфера вообще не тестируются.
```
