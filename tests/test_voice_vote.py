from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceshield.config import voice_detector_choice  # noqa: E402
from voiceshield.risk import Analysis, combine_with_voice  # noqa: E402
from voiceshield.voice_vote import VotingVoiceDetector, common_scale, label_for, vote  # noqa: E402


class Model:
    head = {"not_sure_from": 0.25, "threshold": 0.5}
    not_sure_from, threshold = 0.25, 0.5

    def __init__(self, score):
        self.score = score

    def analyze_telegram_audio(self, audio):
        if isinstance(self.score, Exception):
            raise self.score
        return {"label": "?", "score": self.score, "windows": 1}


def ask(team, open_):
    return VotingVoiceDetector(Model(team), Model(open_)).analyze_telegram_audio(b"x")


class VoteTests(unittest.TestCase):
    def test_common_scale_keeps_each_models_own_limits(self):
        for score, expected in ((0.0, 0.0), (0.11, 0.25), (0.6721, 0.5), (1.0, 1.0)):
            self.assertAlmostEqual(common_scale(score, 0.11, 0.6721), expected)

    def test_the_surer_model_wins(self):
        self.assertEqual(ask(0.95, 0.3)["label"], "possible_synthetic")
        self.assertEqual(ask(0.3, 0.95)["label"], "possible_synthetic")
        self.assertEqual(ask(0.55, 0.02)["label"], "not_sure")
        self.assertEqual(ask(0.1, 0.2)["label"], "more_likely_bona_fide")

    def test_the_team_model_decides_a_tie(self):
        self.assertGreater(vote(0.9, 0.1), 0.5)
        self.assertLess(vote(0.1, 0.9), 0.5)

    def test_one_broken_or_silent_model_leaves_the_other_one(self):
        for broken in (RuntimeError("no model"), None):
            result = ask(broken, 0.9)
            self.assertEqual((result["label"], list(result["votes"])), ("possible_synthetic", ["open"]))
        self.assertEqual(ask(None, None)["label"], "uncertain")
        with self.assertRaises(RuntimeError):
            ask(RuntimeError("a"), RuntimeError("b"))

    def test_only_a_synthetic_result_raises_the_verdict(self):
        safe = Analysis("Safe", 0.6, (), "advice")
        self.assertEqual(combine_with_voice(safe, ask(0.95, 0.9), "See you at dinner").label, "Suspicious")
        self.assertIs(combine_with_voice(safe, ask(0.55, 0.02), "See you at dinner"), safe)

    def test_labels_and_default_setting(self):
        self.assertEqual([label_for(s) for s in (0.24, 0.25, 0.5)], ["more_likely_bona_fide", "not_sure", "possible_synthetic"])
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(voice_detector_choice(), "vote")


if __name__ == "__main__":
    unittest.main()
