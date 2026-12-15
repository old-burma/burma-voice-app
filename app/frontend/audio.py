"""Prosody DSP: gain, tempo, pitch, pauses and duration fitting."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

from .prosody import Prosody


def _numpy():
    import numpy as np

    return np


def db_to_gain(db: float) -> float:
    return 10 ** (db / 20.0)


def apply_gain(audio, db: float):
    np = _numpy()
    return np.asarray(audio, dtype="float32") * db_to_gain(db)


def concat(parts):
    np = _numpy()
    parts = [np.asarray(part, dtype="float32").reshape(-1) for part in parts if len(part)]
    return np.concatenate(parts) if parts else np.zeros(0, dtype="float32")


def silence(milliseconds: int, sample_rate: int):
    np = _numpy()
    return np.zeros(int(sample_rate * milliseconds / 1000), dtype="float32")


def duration_ms(audio, sample_rate: int) -> int:
    return int(round(len(audio) * 1000 / sample_rate))


def _write_wav(path: Path, audio, sample_rate: int) -> None:
    np = _numpy()
    samples = np.clip(np.asarray(audio, dtype="float32"), -1.0, 1.0)
    pcm = (samples * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def _read_wav(path: Path):
    np = _numpy()
    with wave.open(str(path), "rb") as handle:
        if handle.getsampwidth() != 2 or handle.getnchannels() != 1:
            raise ValueError("expected 16-bit mono WAV")
        pcm = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
    return pcm.astype("float32") / 32768.0


def _atempo_chain(speed: float) -> str:
    filters = []
    while speed > 2.0:
        filters.append("atempo=2.0")
        speed /= 2.0
    while speed < 0.5:
        filters.append("atempo=0.5")
        speed /= 0.5
    filters.append(f"atempo={speed:.5f}")
    return ",".join(filters)


def _ffmpeg_binary():
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001 - optional dependency
        return None


def _ffmpeg_filter(audio, sample_rate: int, filter_chain: str):
    ffmpeg = _ffmpeg_binary()
    if not ffmpeg:
        return None
    with tempfile.TemporaryDirectory() as temp_dir:
        source = Path(temp_dir) / "in.wav"
        target = Path(temp_dir) / "out.wav"
        _write_wav(source, audio, sample_rate)
        try:
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(source),
                    "-filter:a",
                    filter_chain,
                    str(target),
                ],
                check=True,
                capture_output=True,
            )
        except subprocess.CalledProcessError:
            return None
        if not target.exists():
            return None
        return _read_wav(target)


def _resample_linear(audio, factor: float):
    np = _numpy()
    audio = np.asarray(audio, dtype="float32").reshape(-1)
    if factor == 1.0 or len(audio) == 0:
        return audio
    target = max(1, int(round(len(audio) / factor)))
    positions = np.linspace(0, len(audio) - 1, target)
    return np.interp(positions, np.arange(len(audio)), audio).astype("float32")


def change_speed(audio, sample_rate: int, speed: float):
    """Change tempo, preserving pitch when ffmpeg is available."""
    if abs(speed - 1.0) < 1e-3:
        return _numpy().asarray(audio, dtype="float32")
    result = _ffmpeg_filter(audio, sample_rate, _atempo_chain(speed))
    if result is not None:
        return result
    return _resample_linear(audio, speed)


def pitch_shift(audio, sample_rate: int, semitones: float):
    """Shift pitch; no-op (with a warning) when ffmpeg is unavailable."""
    if abs(semitones) < 1e-3:
        return _numpy().asarray(audio, dtype="float32")
    ratio = 2 ** (semitones / 12.0)
    result = _ffmpeg_filter(
        audio, sample_rate, f"rubberband=pitch={ratio:.5f}:formant=preserved"
    )
    if result is not None:
        return result
    chain = (
        f"asetrate={sample_rate * ratio:.2f},aresample={sample_rate},"
        + _atempo_chain(1.0 / ratio)
    )
    result = _ffmpeg_filter(audio, sample_rate, chain)
    if result is None:
        print("[audio] ffmpeg missing: pitch shift skipped")
        return _numpy().asarray(audio, dtype="float32")
    return result


def apply_prosody(audio, sample_rate: int, prosody: Prosody):
    """Apply gain, tempo and pitch in one ffmpeg pass when possible."""
    np = _numpy()
    result = np.asarray(audio, dtype="float32").reshape(-1)
    result = apply_gain(result, prosody.volume_db + 20 * _log10(prosody.energy))
    speed = prosody.speed / prosody.duration_scale
    pitch = prosody.pitch_st
    if abs(speed - 1.0) < 1e-3 and abs(pitch) < 1e-3:
        return result
    ratio = 2 ** (pitch / 12.0)
    if abs(pitch) >= 1e-3:
        shifted = _ffmpeg_filter(
            result,
            sample_rate,
            f"rubberband=pitch={ratio:.5f}:tempo={speed:.5f}:formant=preserved",
        )
        if shifted is not None:
            return shifted
        chain = (
            f"asetrate={sample_rate * ratio:.2f},aresample={sample_rate},"
            + _atempo_chain(speed / ratio)
        )
        shifted = _ffmpeg_filter(result, sample_rate, chain)
        if shifted is not None:
            return shifted
    else:
        changed = _ffmpeg_filter(result, sample_rate, _atempo_chain(speed))
        if changed is not None:
            return changed
    return _resample_linear(result, speed)


def _log10(value: float) -> float:
    import math

    return math.log10(max(1e-6, value))


def fit_to_duration(
    audio,
    sample_rate: int,
    target_ms: int,
    *,
    min_speed: float = 0.5,
    max_speed: float = 2.0,
):
    np = _numpy()
    audio = np.asarray(audio, dtype="float32").reshape(-1)
    current = duration_ms(audio, sample_rate)
    if target_ms <= 0 or current <= 0:
        return audio
    speed = min(max_speed, max(min_speed, current / target_ms))
    result = change_speed(audio, sample_rate, speed)
    target_samples = int(sample_rate * target_ms / 1000)
    if len(result) > target_samples:
        result = result[:target_samples]
    elif len(result) < target_samples:
        result = np.pad(result, (0, target_samples - len(result)))
    return result


def write_wav(path, audio, sample_rate: int) -> None:
    _write_wav(Path(path), audio, sample_rate)


def trim_tail(audio, sample_rate: int = 24000, threshold_ratio: float = 0.02,
              keep_ms: int = 60, fade_ms: int = 20):
    """Trim the low-level breath/noise tail after speech and fade out."""
    import numpy as np

    data = np.asarray(audio, dtype="float32").reshape(-1)
    if len(data) == 0:
        return data
    peak = float(np.max(np.abs(data)))
    if peak <= 0:
        return data
    window = max(1, int(0.02 * sample_rate))
    usable = len(data) - len(data) % window
    if usable == 0:
        return data
    frames = data[:usable].reshape(-1, window)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    threshold = max(0.006, peak * threshold_ratio)
    active = np.where(rms > threshold)[0]
    if len(active) == 0:
        return data
    end = min(len(data), (int(active[-1]) + 1) * window + int(keep_ms * sample_rate / 1000))
    result = data[:end].copy()
    fade = min(int(fade_ms * sample_rate / 1000), len(result))
    if fade > 1:
        result[-fade:] *= np.linspace(1.0, 0.0, fade, dtype="float32")
    return result

def enhance(audio, sample_rate: int = 24000, target_rms: float = 0.13,
            shelf_db: float = 1.5, cutoff_hz: float = 3000.0,
            highpass_hz: float = 60.0, peak: float = 0.97):
    """Clean up the vocoder output: remove rumble, add presence, normalise level."""
    import numpy as np

    data = np.asarray(audio, dtype="float32").reshape(-1).copy()
    if data.size < 64:
        return data
    data -= float(data.mean())
    data = _denoise(data, sample_rate)

    spectrum = np.fft.rfft(data)
    freqs = np.fft.rfftfreq(data.size, 1.0 / sample_rate)
    gain = np.ones_like(freqs)
    gain *= 1.0 / (1.0 + (highpass_hz / np.maximum(freqs, 1e-3)) ** 2)
    shelf = 10 ** (shelf_db / 20.0) - 1.0
    t = np.clip((freqs - cutoff_hz) / max(cutoff_hz, 1.0), 0.0, 1.0)
    gain *= 1.0 + shelf * (t * t * (3.0 - 2.0 * t))
    data = np.fft.irfft(spectrum * gain, n=data.size).astype("float32")

    rms = float(np.sqrt(np.mean(data * data)) + 1e-9)
    data *= min(target_rms / rms, 4.0)
    peak_value = float(np.max(np.abs(data)) + 1e-9)
    if peak_value > peak:
        data = np.tanh(data / peak_value * 1.2) / np.tanh(1.2) * peak
    return data.astype("float32")

def _denoise(data, sample_rate: int = 24000, n_fft: int = 1024, hop: int = 256,
             over: float = 1.2, floor: float = 0.2):
    """Gentle spectral subtraction to reduce breath/noise between words."""
    import numpy as np

    window = np.hanning(n_fft).astype("float32")
    pad = n_fft
    padded = np.concatenate([np.zeros(pad, dtype="float32"), data, np.zeros(pad, dtype="float32")])
    if len(padded) < n_fft:
        return data
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop]
    spec = np.fft.rfft(frames * window, axis=1)
    mag = np.abs(spec)
    energy = mag.mean(axis=1)
    quiet = np.argsort(energy)[: max(1, len(energy) // 10)]
    noise = mag[quiet].mean(axis=0)
    gain = np.maximum(1.0 - over * noise / (mag + 1e-9), floor)
    kernel = np.ones(5, dtype="float32") / 5.0
    flat = np.convolve(gain.ravel(), kernel, mode="same")
    gain = flat.reshape(gain.shape)
    cleaned = np.fft.irfft(spec * gain, n=n_fft, axis=1).astype("float32") * window
    out = np.zeros(len(padded), dtype="float32")
    norm = np.zeros(len(padded), dtype="float32")
    for i, frame in enumerate(cleaned):
        out[i * hop : i * hop + n_fft] += frame
        norm[i * hop : i * hop + n_fft] += window * window
    out = out / np.maximum(norm, 1e-8)
    return out[pad : pad + len(data)]

