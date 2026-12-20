from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceshield import check  # noqa: E402

SECRETS = {"TELEGRAM_BOT_TOKEN": "123:secret-token", "AI_API_KEY": "secret-key", "AI_MODEL": "some/model"}


class SetupCheckTests(unittest.TestCase):
    def report(self, env, *, ffmpeg=True, packages=True, models=False):
        """Run the check with a controlled machine; return (exit code, printed text)."""
        output = StringIO()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            if models:
                for name in ("models--Systran--faster-whisper-small", "models--Systran--faster-whisper-base", "models--microsoft--wavlm-base-plus"):
                    (root / name).mkdir()
                    (root / name / "refs").mkdir()
                weights = root / "models--wasitaigeneratedcom--ai-voice-detector-small" / "snapshots" / "revision" / "model.safetensors"
                weights.parent.mkdir(parents=True)
                weights.touch()
            with patch.dict(os.environ, env, clear=True), patch.object(check, "load_local_env"), \
                    patch.object(check.shutil, "which", return_value="ffmpeg" if ffmpeg else None), \
                    patch.object(check, "find_spec", return_value=object() if packages else None), \
                    patch.object(check, "default_whisper_dir", return_value=root), patch.object(check, "default_cache_dir", return_value=root), \
                    patch.object(check, "default_kazakh_dir", return_value=root if models else None), redirect_stdout(output):
                code = check.run()
        return code, output.getvalue()

    def test_complete_setup_is_ready(self):
        code, text = self.report(SECRETS, models=True)
        self.assertEqual(code, 0)
        self.assertIn("Ready", text)
        self.assertNotIn("note", text)

    def test_key_of_another_provider_is_reported_without_the_key(self):
        claude = {**SECRETS, "AI_API_KEY": "sk-ant-secret", "AI_MODEL": "claude-opus-5-5"}
        code, text = self.report({**claude, "AI_BASE_URL": "https://openrouter.ai/api/v1"}, models=True)
        self.assertEqual(code, 1)
        self.assertIn("another provider", text)
        self.assertNotIn("sk-ant-secret", text)
        self.assertEqual(self.report({**claude, "AI_BASE_URL": "https://api.anthropic.com/v1"}, models=True)[0], 0)

    def test_team_model_can_still_be_chosen(self):
        code, text = self.report({**SECRETS, "VOICE_DETECTOR": "team"}, models=True)
        self.assertEqual(code, 0)
        self.assertIn("WavLM encoder", text)

    def test_empty_machine_lists_what_is_missing(self):
        code, text = self.report({}, ffmpeg=False, packages=False)
        self.assertEqual(code, 1)
        for subject in ("TELEGRAM_BOT_TOKEN", "AI_API_KEY", "AI_MODEL", "FFmpeg", "faster_whisper", "torch"):
            self.assertIn(subject, text)

    def test_models_not_downloaded_yet_are_a_note_not_an_error(self):
        code, text = self.report(SECRETS)
        self.assertEqual(code, 0)
        self.assertIn("will be downloaded", text)
        self.assertIn("Kazakh speech is transcribed poorly", text)

    def test_values_of_settings_are_never_printed(self):
        _, text = self.report(SECRETS)
        for value in SECRETS.values():
            self.assertNotIn(value, text)

    def test_other_backends_are_checked_instead_of_the_defaults(self):
        code, text = self.report({**SECRETS, "TRANSCRIPTION_BACKEND": "api", "VOICE_DETECTOR_ENABLED": "0"}, packages=False)
        self.assertEqual(code, 1)
        self.assertIn("AI_TRANSCRIPTION_MODEL", text)
        self.assertNotIn("Whisper", text)
        self.assertIn("turned off", text)
        code, text = self.report({**SECRETS, "VOICE_DETECTOR": "other", "TRANSCRIPTION_BACKEND": "other"})
        self.assertEqual(code, 1)
        self.assertIn("must be 'vote', 'open', 'team' or 'lcnn'", text)


if __name__ == "__main__":
    unittest.main()
