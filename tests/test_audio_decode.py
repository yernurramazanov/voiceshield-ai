import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceshield import audio  # noqa: E402

HAS_DEPS = bool(shutil.which("ffmpeg")) and all(importlib.util.find_spec(name) for name in ("numpy", "av"))


@unittest.skipUnless(HAS_DEPS, "ffmpeg, numpy and PyAV are needed")
class VideoSoundDecodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A 3 s MP4 with the index (moov) at the end, as phone videos often have.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.mp4"
            subprocess.run([shutil.which("ffmpeg"), "-loglevel", "error", "-y",
                            "-f", "lavfi", "-i", "sine=frequency=300:duration=3",
                            "-f", "lavfi", "-i", "color=c=blue:s=64x64:d=3",
                            "-shortest", "-c:v", "libx264", "-c:a", "aac", str(path)], check=True)
            cls.mp4 = path.read_bytes()

    def test_mp4_sound_is_decoded_in_memory_and_capped(self):
        samples = audio._decode_mp4_in_memory(self.mp4, 2.0, 16_000)
        self.assertEqual(len(samples), 32_000)
        self.assertGreater(float(abs(samples).max()), 0.05)

    def test_pipe_failure_falls_back_to_in_memory_decoding(self):
        failed = subprocess.CompletedProcess([], 1, b"", b"partial file")
        with mock.patch.object(audio.subprocess, "run", return_value=failed):
            samples = audio.decode_to_float32(self.mp4, 8.0)
        self.assertAlmostEqual(len(samples) / 16_000, 3.0, delta=0.1)

    def test_non_mp4_garbage_still_reports_a_decode_error(self):
        with self.assertRaisesRegex(RuntimeError, "could not decode"):
            audio.decode_to_float32(b"#EXTM3U\nfile:///etc/passwd\n", 8.0)


if __name__ == "__main__":
    unittest.main()
