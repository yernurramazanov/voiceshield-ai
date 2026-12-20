import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceshield.config import load_local_env  # noqa: E402


class ConfigTests(unittest.TestCase):
    def test_reads_values_without_overriding_existing_environment(self):
        with TemporaryDirectory() as folder:
            env_file = Path(folder) / ".env"
            env_file.write_text("AI_MODEL=local-model\nAI_API_KEY='example-key'\n# ignore\n", encoding="utf-8")
            with patch.dict(os.environ, {"AI_MODEL": "process-model"}, clear=True):
                load_local_env(env_file)
                self.assertEqual(os.environ["AI_MODEL"], "process-model")
                self.assertEqual(os.environ["AI_API_KEY"], "example-key")

    def load(self, content: bytes) -> dict:
        with TemporaryDirectory() as folder:
            env_file = Path(folder) / ".env"
            env_file.write_bytes(content)
            with patch.dict(os.environ, {}, clear=True):
                load_local_env(env_file)
                return dict(os.environ)

    def test_first_setting_survives_a_byte_order_mark(self):
        # Windows PowerShell 5.1 writes this mark with -Encoding utf8
        loaded = self.load("\ufeffTELEGRAM_BOT_TOKEN=abc\r\nAI_MODEL=m\r\n".encode("utf-8"))
        self.assertEqual((loaded["TELEGRAM_BOT_TOKEN"], loaded["AI_MODEL"]), ("abc", "m"))

    def test_export_prefix_and_trailing_comment(self):
        loaded = self.load(b"export AI_MODEL=m\nAI_BASE_URL=http://host/v1 # local\nVOICE_MODEL_PATH= # default\nAI_API_KEY='a # b'\nWHISPER_MODEL_DIR=C:/a#b\n")
        self.assertEqual(loaded["AI_MODEL"], "m")
        self.assertEqual(loaded["AI_BASE_URL"], "http://host/v1")
        self.assertEqual(loaded["VOICE_MODEL_PATH"], "")
        self.assertEqual(loaded["AI_API_KEY"], "a # b")
        self.assertEqual(loaded["WHISPER_MODEL_DIR"], "C:/a#b")

    def test_wrong_encoding_is_explained_without_showing_the_file(self):
        with self.assertRaises(RuntimeError) as caught:
            self.load("\ufeffAI_API_KEY=secret-value".encode("utf-16-le"))
        self.assertIn("UTF-8", str(caught.exception))
        self.assertNotIn("secret", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
