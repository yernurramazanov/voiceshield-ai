import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

HAS_AUDIO_DEPS = all(importlib.util.find_spec(name) for name in ("numpy", "soundfile"))


class AudioMetricTests(unittest.TestCase):
    def setUp(self):
        import evaluate_audio

        self.metrics = evaluate_audio

    def test_binary_metrics_counts_synthetic_as_positive(self):
        report = self.metrics.binary_metrics(
            ["real", "real", "synthetic", "synthetic"], ["real", "synthetic", "synthetic", "real"]
        )
        self.assertEqual(report["accuracy"], 0.5)
        self.assertEqual(report["confusion_matrix"]["actual_real"], {"predicted_real": 1, "predicted_synthetic": 1})
        self.assertEqual(report["synthetic_recall"], 0.5)

    def test_eer_is_zero_for_perfect_ranking_and_one_for_reversed(self):
        actual = ["real", "real", "synthetic", "synthetic"]
        self.assertEqual(self.metrics.discrete_eer(actual, [0.1, 0.2, 0.8, 0.9])["discrete_eer"], 0.0)
        # Every real clip outscores every synthetic one: at the FPR = FNR point both are 100%.
        self.assertEqual(self.metrics.discrete_eer(actual, [0.9, 0.8, 0.2, 0.1])["discrete_eer"], 1.0)


class ManifestAuditTests(unittest.TestCase):
    def write_manifest(self, rows):
        folder = Path(tempfile.mkdtemp())
        (folder / "a.ogg").write_bytes(b"x")
        lines = []
        for i, (label, split, speaker, generator) in enumerate(rows):
            row = {"sample_id": f"s{i}", "path": "a.ogg", "label": label, "split": split, "source": "t",
                   "condition": "c", "consent_basis": "test", "speaker_group_id": speaker, "source_group_id": f"src{i}"}
            if generator:
                row["generator_group_id"] = generator
            lines.append(json.dumps(row))
        path = folder / "manifest.jsonl"
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def test_generator_shared_between_splits_blocks_split_claim(self):
        import audit_audio_manifest

        manifest = self.write_manifest([
            ("real", "train", "spk1", None), ("synthetic", "train", "spk2", "gen-a"),
            ("real", "test", "spk3", None), ("synthetic", "test", "spk4", "gen-a"),
        ])
        report, errors = audit_audio_manifest.audit_manifest(manifest)
        self.assertEqual(errors, [])
        self.assertFalse(report["ready_for_split_claim"])
        self.assertEqual(report["group_ids_spanning_splits"]["generator_group_id"], 1)

    def test_disjoint_groups_pass(self):
        import audit_audio_manifest

        manifest = self.write_manifest([
            ("real", "train", "spk1", None), ("synthetic", "train", "spk2", "gen-a"),
            ("real", "test", "spk3", None), ("synthetic", "test", "spk4", "gen-b"),
        ])
        report, _ = audit_audio_manifest.audit_manifest(manifest)
        self.assertTrue(report["ready_for_split_claim"])


@unittest.skipUnless(HAS_AUDIO_DEPS, "dataset-building dependencies (requirements-train.txt) are not installed")
class DatasetConditioningTests(unittest.TestCase):
    def test_silence_is_trimmed_and_level_normalised(self):
        import numpy as np
        import build_voice_dataset as builder

        rate = 16_000
        tone = 0.5 * np.sin(2 * np.pi * 220 * np.arange(rate) / rate).astype(np.float32)
        quiet = np.zeros(2 * rate, dtype=np.float32)
        out = builder.condition_audio(np.concatenate([quiet, tone, quiet]), rate)
        self.assertLess(len(out), 1.3 * rate)  # 1 s of tone plus 0.1 s padding on each side
        rms_db = 20 * np.log10(np.sqrt(np.mean(out**2)))
        self.assertAlmostEqual(rms_db, -23, delta=1.0)

    def test_long_clips_are_capped(self):
        import numpy as np
        import build_voice_dataset as builder

        rate = 16_000
        noise = np.random.default_rng(0).uniform(-0.3, 0.3, 20 * rate).astype(np.float32)
        self.assertEqual(len(builder.condition_audio(noise, rate)), int(builder.MAX_SECONDS * rate))

    def test_opaque_ids_are_stable_and_do_not_leak_keys(self):
        import build_voice_dataset as builder

        key = "fleurs/ru/test/123.wav"
        self.assertEqual(builder.opaque_id(key), builder.opaque_id(key))
        self.assertNotIn("fleurs", builder.opaque_id(key))


if __name__ == "__main__":
    unittest.main()
