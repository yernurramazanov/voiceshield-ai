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


if __name__ == "__main__":
    unittest.main()
