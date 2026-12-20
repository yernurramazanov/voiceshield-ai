import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceshield import open_voice_model
from voiceshield.open_voice_model import OpenVoiceDetector, window_starts
from voiceshield.risk import Analysis
from voiceshield.telegram_bot import create_voice_detector, format_result

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class OpenVoiceModelTests(unittest.TestCase):
    def test_windows_cover_the_whole_clip(self):
        self.assertEqual(window_starts(5, 6), [0])
        self.assertEqual(window_starts(6, 6), [0])
        self.assertEqual(window_starts(8, 6), [0, 2])  # the last window ends with the clip
        self.assertEqual(window_starts(18, 6), [0, 6, 12])

    def test_it_can_be_chosen_and_the_band_is_below_the_threshold(self):
        with mock.patch.dict(os.environ, {"VOICE_DETECTOR": "open"}):
            detector = create_voice_detector()  # nothing is downloaded here
        self.assertIsInstance(detector, OpenVoiceDetector)
        self.assertLess(0.0, detector.not_sure_from)
        self.assertLess(detector.not_sure_from, detector.threshold)
        self.assertLess(detector.threshold, 1.0)

    def test_weights_with_other_contents_are_refused(self):
        path = Path(tempfile.mkdtemp()) / "model.safetensors"
        path.write_bytes(b"other weights")
        hub = mock.Mock(hf_hub_download=mock.Mock(return_value=str(path)))
        with mock.patch.dict(sys.modules, {"huggingface_hub": hub}):
            with self.assertRaises(RuntimeError):
                open_voice_model.download_weights("unused")
            with mock.patch.object(open_voice_model, "WEIGHTS_SHA256", hashlib.sha256(b"other weights").hexdigest()):
                self.assertEqual(open_voice_model.download_weights("unused")[1], path)
        self.assertEqual({call.kwargs["revision"] for call in hub.hf_hub_download.call_args_list}, {open_voice_model.REVISION})

    @unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
    def test_one_synthetic_window_is_enough_and_silence_is_not_scored(self):
        import numpy as np

        seen = []

        def score_window(window):
            seen.append(len(window))
            return 6.0 if len(seen) == 2 else -6.0

        detector = OpenVoiceDetector(0.5, 0.2, score_window=score_window)
        result = detector.analyze_samples(0.2 * np.ones(30 * 16_000, dtype=np.float32))
        self.assertEqual(seen, [96_000] * 3)  # the first 18 s only
        self.assertEqual((result["label"], result["windows"], result["model"]), ("possible_synthetic", 3, "tropa-voice-mini"))
        self.assertEqual(result["score"], 0.99)  # never "100%"
        seen.clear()
        self.assertEqual(detector.analyze_samples(np.zeros(5 * 16_000, dtype=np.float32))["label"], "uncertain")
        self.assertEqual(seen, [])

    @unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
    def test_labels_follow_the_threshold_and_the_band(self):
        import numpy as np

        for logit, label in ((-6.0, "more_likely_bona_fide"), (-1.5, "not_sure"), (2.0, "possible_synthetic")):
            detector = OpenVoiceDetector(0.5, 0.2, score_window=lambda window, logit=logit: logit)
            self.assertEqual(detector.analyze_samples(0.2 * np.ones(32_000, dtype=np.float32))["label"], label)

    def test_human_like_answer_still_gives_no_guarantee(self):
        signal = {"label": "more_likely_bona_fide", "score": 0.02, "model": "tropa-voice-mini"}
        for language, caveat in (("ru", "не гарантия"), ("kk", "кепілдік емес"), ("en", "no guarantee")):
            self.assertIn(caveat, format_result(Analysis("Safe", 0.6, (), "advice"), "hi", signal, language=language))


if __name__ == "__main__":
    unittest.main()
