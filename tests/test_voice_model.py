import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class FakeEncoder:
    """Returns 2 'layers' of 3 features; layer 1 carries the clip's mean amplitude."""

    def __init__(self):
        self.calls = 0

    def layer_means(self, samples):
        import numpy as np

        self.calls += 1
        level = float(np.mean(np.abs(samples)))
        return np.array([[0.0, 0.0, 0.0], [level, 0.0, 0.0]], dtype=np.float32)


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
class TeamVoiceDetectorTests(unittest.TestCase):
    def detector(self, intercept=0.0, threshold=0.5):
        from voiceshield.voice_model import ENCODER_REVISION, TeamVoiceDetector

        head = {"encoder_revision": ENCODER_REVISION, "layer": 1, "threshold": threshold,
                "scaler_mean": [0.0, 0.0, 0.0], "scaler_scale": [1.0, 1.0, 1.0], "coef": [10.0, 0.0, 0.0],
                "intercept": intercept}
        path = Path(tempfile.mkdtemp()) / "head.json"
        path.write_text(json.dumps(head), encoding="utf-8")
        return TeamVoiceDetector(path, encoder=FakeEncoder())

    def test_probability_uses_selected_layer_scaler_and_weights(self):
        import numpy as np

        detector = self.detector(intercept=-1.0)
        features = np.array([[5.0, 5.0, 5.0], [0.1, 9.0, 9.0]])
        self.assertAlmostEqual(detector.probability(features), 0.5)  # 10 * 0.1 - 1 = 0

    def test_long_clip_is_scored_in_capped_four_second_windows(self):
        import numpy as np

        detector = self.detector()
        tone = 0.2 * np.sin(np.arange(20 * 16_000) / 5.0).astype(np.float32)
        result = detector.analyze_samples(tone)
        self.assertEqual(result["windows"], 5)  # 4-second windows, capped at 5
        self.assertEqual(result["label"], "possible_synthetic")
        self.assertEqual(result["model"], "team-wavlm-logreg")

    def test_short_tail_is_skipped_and_tiny_clip_is_uncertain(self):
        import numpy as np

        detector = self.detector()
        tone = 0.2 * np.sin(np.arange(int(9.0 * 16_000)) / 5.0).astype(np.float32)
        self.assertEqual(detector.analyze_samples(tone)["windows"], 2)  # 1 s tail dropped
        self.assertEqual(detector.analyze_samples(tone[:200])["label"], "uncertain")  # 12 ms, no crash

    def test_reported_score_and_label_agree_at_threshold(self):
        import numpy as np

        detector = self.detector(threshold=0.5)
        detector.probability = lambda features: 0.49996  # rounds to 0.5
        result = detector.analyze_samples(0.2 * np.ones(16_000, dtype=np.float32))
        self.assertEqual((result["score"], result["label"]), (0.5, "possible_synthetic"))

    def test_middle_scores_are_not_sure_only_when_the_head_has_a_band(self):
        import numpy as np

        clip = 0.2 * np.ones(16_000, dtype=np.float32)
        detector = self.detector(threshold=0.5)
        detector.probability = lambda features: 0.35
        self.assertEqual(detector.analyze_samples(clip)["label"], "more_likely_bona_fide")
        detector.head["not_sure_from"] = 0.3
        for score, label in ((0.29, "more_likely_bona_fide"), (0.3, "not_sure"), (0.49, "not_sure"), (0.5, "possible_synthetic")):
            detector.probability = lambda features, score=score: score
            self.assertEqual(detector.analyze_samples(clip)["label"], label)

    def test_shipped_head_has_a_band_below_its_threshold(self):
        from voiceshield.voice_model import DEFAULT_HEAD

        head = json.loads(DEFAULT_HEAD.read_text(encoding="utf-8"))
        self.assertLess(0.0, head["not_sure_from"])
        self.assertLess(head["not_sure_from"], head["threshold"])

    def test_silence_is_uncertain_not_a_verdict(self):
        import numpy as np

        detector = self.detector()
        result = detector.analyze_samples(np.zeros(3 * 16_000, dtype=np.float32))
        self.assertEqual(result["label"], "uncertain")
        self.assertEqual(detector.encoder.calls, 0)

    def test_head_for_other_encoder_revision_is_refused(self):
        from voiceshield.voice_model import TeamVoiceDetector

        path = Path(tempfile.mkdtemp()) / "head.json"
        path.write_text(json.dumps({"encoder_revision": "other"}), encoding="utf-8")
        with self.assertRaises(RuntimeError):
            TeamVoiceDetector(path, encoder=FakeEncoder())


if __name__ == "__main__":
    unittest.main()
