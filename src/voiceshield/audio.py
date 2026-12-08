"""Shared in-memory audio decoding through FFmpeg pipes (no temporary files)."""

from __future__ import annotations

import shutil
import subprocess

SAMPLE_RATE = 16_000
MAX_SECONDS = 8.0  # clip length the team voice model was trained on


def decode_to_float32(audio: bytes, max_seconds: float, sample_rate: int = SAMPLE_RATE):
    """Decode any FFmpeg-readable clip to mono float32 at ``sample_rate``.

    Only the stdin pipe protocol is allowed, so playlist-style inputs cannot make
    FFmpeg open local files or URLs. Returns a writable NumPy array.
    """
    import numpy as np

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Install ffmpeg to process voice messages")
    try:
        result = subprocess.run(
            [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "pipe", "-i", "pipe:0",
             "-t", str(max_seconds), "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "pipe:1"],
            input=audio, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"ffmpeg could not decode voice audio ({type(exc).__name__})") from None
    if result.returncode != 0 or not result.stdout:
        # MP4 files (Telegram videos and video notes) often keep their index at the end,
        # which a pipe cannot seek to. Retry in memory with PyAV, MP4 demuxer only.
        try:
            return _decode_mp4_in_memory(audio, max_seconds, sample_rate)
        except Exception:
            raise RuntimeError("ffmpeg could not decode voice audio") from None
    return np.frombuffer(result.stdout, dtype=np.float32).copy()


def _decode_mp4_in_memory(data: bytes, max_seconds: float, sample_rate: int):
    """Decode the audio track of an MP4 held in memory (seekable, no temporary file).

    The demuxer is fixed to MP4/MOV, so playlist formats cannot open files or URLs.
    """
    import io

    import av
    import numpy as np

    limit = int(max_seconds * sample_rate)
    chunks, total = [], 0
    with av.open(io.BytesIO(data), mode="r", format="mp4") as container:
        if not container.streams.audio:
            raise ValueError("no audio track")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)
        for frame in container.decode(container.streams.audio[0]):
            for out in resampler.resample(frame):
                chunk = out.to_ndarray().reshape(-1)
                chunks.append(chunk)
                total += len(chunk)
            if total >= limit:
                break
        else:
            for out in resampler.resample(None):
                chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise ValueError("empty audio track")
    return np.concatenate(chunks)[:limit].astype(np.float32, copy=True)


def condition_audio(samples: np.ndarray, rate: int) -> np.ndarray:
    """Trim leading/trailing silence, cap length and normalise loudness.

    The same processing is applied to every clip so silence length, level or
    duration cannot separate real from synthetic speech.
    """
    import numpy as np

    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    frame = max(1, int(0.02 * rate))
    usable = len(samples) // frame * frame
    if usable == 0:
        raise ValueError("empty audio")
    energy = np.sqrt(np.mean(samples[:usable].reshape(-1, frame) ** 2, axis=1) + 1e-12)
    voiced = np.flatnonzero(energy > energy.max() * 10 ** (-40 / 20))
    pad = int(0.1 * rate)
    start = max(0, voiced[0] * frame - pad)
    end = min(len(samples), (voiced[-1] + 1) * frame + pad)
    samples = samples[start:end][: int(MAX_SECONDS * rate)]
    rms = float(np.sqrt(np.mean(samples**2)) + 1e-9)
    samples = samples * (10 ** (-23 / 20) / rms)
    peak = float(np.abs(samples).max())
    if peak > 0.97:
        samples = samples * (0.97 / peak)
    return samples
