import os
import sys
from pathlib import Path
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceshield.transcription import LocalWhisperTranscriber, create_transcriber  # noqa: E402


class Segment:
    def __init__(self, text):
        self.text = text


class FakeWhisper:
    def __init__(self, probs=None, segments=(" Срочно ", "переведи деньги. ")):
        # Real Whisper returns a probability for every language, sorted high to low.
        self.probs = probs if probs is not None else [("tt", 0.6), ("kk", 0.3), ("ru", 0.08), ("en", 0.02)]
        self.segments = segments
        self.language = "unset"

    def detect_language(self, samples):
        return self.probs[0][0], self.probs[0][1], self.probs

    def transcribe(self, samples, language=None, beam_size=5, vad_filter=True, **options):
        self.language = language
        self.options = options
        return (Segment(text) for text in self.segments), None


class FakeTranscriber(LocalWhisperTranscriber):
    @staticmethod
    def _decode(audio):
        return [0.0] * 16_000


class LocalWhisperTests(unittest.TestCase):
    def test_language_is_restricted_to_supported_set(self):
        model = FakeWhisper()
        transcript = FakeTranscriber(model=model).transcribe(b"ogg-bytes")
        self.assertEqual(model.language, "kk")
        self.assertEqual(transcript, "Срочно переведи деньги.")

    def test_other_language_maps_to_best_supported(self):
        model = FakeWhisper(probs=[("de", 0.95), ("en", 0.03), ("ru", 0.015), ("kk", 0.005)])
        FakeTranscriber(model=model).transcribe(b"ogg-bytes")
        self.assertEqual(model.language, "en")

    def test_turkic_guesses_count_toward_kazakh(self):
        # Kazakh read as Lithuanian/Azerbaijani/Turkish by the detector: Turkic mass beats Russian
        model = FakeWhisper(probs=[("lt", 0.4), ("ru", 0.2), ("az", 0.15), ("tr", 0.1), ("kk", 0.05)])
        FakeTranscriber(model=model).transcribe(b"ogg-bytes")
        self.assertEqual(model.language, "kk")

    def test_russian_top_guess_is_never_moved_to_kazakh(self):
        model = FakeWhisper(probs=[("ru", 0.45), ("kk", 0.3), ("tt", 0.2)])
        FakeTranscriber(model=model).transcribe(b"ogg-bytes")
        self.assertEqual(model.language, "ru")

    def test_supported_top_language_is_kept(self):
        model = FakeWhisper(probs=[("ru", 0.7), ("kk", 0.2), ("en", 0.1)])
        FakeTranscriber(model=model).transcribe(b"ogg-bytes")
        self.assertEqual(model.language, "ru")

    def test_separate_detector_picks_language_and_no_temperature_fallback(self):
        model = FakeWhisper(probs=[("ru", 0.9)])
        detector = FakeWhisper(probs=[("kk", 0.8)])
        FakeTranscriber(model=model, detect_model=detector).transcribe(b"ogg-bytes")
        self.assertEqual(model.language, "kk")  # the detector's choice is used for decoding
        self.assertEqual(model.options["temperature"], 0.0)

    def test_kazakh_speech_goes_to_the_kazakh_model(self):
        model = FakeWhisper(probs=[("kk", 0.9)])
        kazakh = FakeWhisper(segments=("Ақша жібер",))
        transcript = FakeTranscriber(model=model, kazakh_model=kazakh).transcribe(b"ogg-bytes")
        self.assertEqual(transcript, "Ақша жібер")
        self.assertEqual(kazakh.language, "kk")
        self.assertEqual(model.language, "unset")  # the multilingual model did not decode

    def test_russian_speech_stays_on_the_multilingual_model(self):
        model = FakeWhisper(probs=[("ru", 0.9)])
        kazakh = FakeWhisper()
        FakeTranscriber(model=model, kazakh_model=kazakh).transcribe(b"ogg-bytes")
        self.assertEqual(model.language, "ru")
        self.assertEqual(kazakh.language, "unset")

    def test_invalid_beam_size_is_reported(self):
        with mock.patch.dict(os.environ, {"WHISPER_BEAM_SIZE": "   wide"}):
            with self.assertRaisesRegex(RuntimeError, "WHISPER_BEAM_SIZE"):
                LocalWhisperTranscriber(model=FakeWhisper())

    def test_empty_audio_and_empty_transcript_are_errors(self):
        with self.assertRaises(RuntimeError):
            FakeTranscriber(model=FakeWhisper()).transcribe(b"")
        with self.assertRaises(RuntimeError):
            FakeTranscriber(model=FakeWhisper(segments=("  ",))).transcribe(b"ogg-bytes")

    def test_undecodable_audio_is_reported(self):
        class BrokenDecode(LocalWhisperTranscriber):
            @staticmethod
            def _decode(audio):
                raise ValueError("bad container")

        with self.assertRaisesRegex(RuntimeError, "decode"):
            BrokenDecode(model=FakeWhisper()).transcribe(b"not-audio")


class BackendSelectionTests(unittest.TestCase):
    def test_local_is_default(self):
        with mock.patch.dict(os.environ, {"TRANSCRIPTION_BACKEND": ""}):
            self.assertIsInstance(create_transcriber(api_client=object()), LocalWhisperTranscriber)

    def test_api_backend_reuses_client(self):
        client = object()
        with mock.patch.dict(os.environ, {"TRANSCRIPTION_BACKEND": "api"}):
            self.assertIs(create_transcriber(api_client=client), client)

    def test_unknown_backend_is_rejected(self):
        with mock.patch.dict(os.environ, {"TRANSCRIPTION_BACKEND": "cloud"}):
            with self.assertRaises(RuntimeError):
                create_transcriber(api_client=object())


if __name__ == "__main__":
    unittest.main()
