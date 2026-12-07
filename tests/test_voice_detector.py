from array import array
import importlib.util
import io
from pathlib import Path
import sys
import unittest
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceshield.voice_detector import VoiceAuthenticityDetector, _decode_wav_pcm16  # noqa: E402


def make_wav(samples: array) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16_000)
        wav.writeframes(samples.tobytes())
    return buffer.getvalue()


class AudioDecoderTests(unittest.TestCase):
    def test_reads_mono_16khz_pcm_in_memory(self):
        samples = array("h", [8192] * 16_000)
        decoded = _decode_wav_pcm16(make_wav(samples))
        self.assertEqual(len(decoded), 16_000)
        self.assertAlmostEqual(decoded[0], 0.25)

    def test_reads_ffmpeg_pipe_wav_with_placeholder_length(self):
        # FFmpeg streaming WAV to stdout leaves 0x7FFFFFFF in the frame-count header field.
        samples = array("h", [100, -200, 300] * 1000)
        wav_bytes = bytearray(make_wav(samples))
        data_size_offset = wav_bytes.index(b"data") + 4
        wav_bytes[data_size_offset:data_size_offset + 4] = (0xFFFFFFFF - 1).to_bytes(4, "little")
        decoded = _decode_wav_pcm16(bytes(wav_bytes))
        self.assertEqual(len(decoded), len(samples))

    def test_rejects_non_mono_input(self):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(16_000)
            wav.writeframes(array("h", [1, 1] * 16).tobytes())
        with self.assertRaises(ValueError):
            _decode_wav_pcm16(buffer.getvalue())


@unittest.skipUnless(importlib.util.find_spec("numpy"), "optional numpy dependency not installed")
class ModelAdapterTests(unittest.TestCase):
    def test_returns_cautious_score_from_mock_model(self):
        class FakeInput:
            name = "audio"

        class FakeSession:
            def get_inputs(self):
                return [FakeInput()]

            def run(self, output_names, inputs):
                self.input_shape = inputs["audio"].shape
                return [[4.04]]

        session = FakeSession()
        detector = VoiceAuthenticityDetector(session=session)
        detector._decode_telegram_audio = lambda _: [0.25] * 16_000
        result = detector.analyze_telegram_audio(b"fake-encoded-clip")
        self.assertEqual(result["label"], "possible_synthetic")
        self.assertEqual(result["windows"], 1)
        self.assertEqual(session.input_shape, (1, 48_000))


if __name__ == "__main__":
    unittest.main()
