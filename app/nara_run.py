#!/usr/bin/env python3
"""Zero ONNX — three-voice Burmese TTS runner (CPU).

Usage:
    python run.py --list
    python run.py --voice Shoon --text "မင်္ဂလာပါ။" --output out.wav
    python run.py --voice Thazin --text "..." --threads 4
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))

from frontend.english import to_tokens  # noqa: E402
from frontend.my_numbers import verbalize  # noqa: E402
from frontend.normalize import normalize_for_tts  # noqa: E402
from frontend.audio import apply_prosody, enhance, pitch_shift, trim_tail  # noqa: E402
from frontend.prosody import Prosody  # noqa: E402
from frontend.normalize import detect_language  # noqa: E402
from frontend.english_tts import EnglishKokoro  # noqa: E402
from frontend.pipeline import phonemize, prepare_names
import piper_engine  # noqa: E402


def split_speech(text: str, limit: int = 200) -> list[str]:
    units = []
    for sentence in re.split(r"(?<=[။!?…\n])\s*", text):
        for clause in re.split(r"(?<=၊)\s*", sentence):
            while len(clause) > limit:
                cut = clause.rfind(" ", 0, limit)
                if cut <= 0:
                    cut = limit
                units.append(clause[:cut])
                clause = clause[cut:].strip()
            if clause.strip():
                units.append(clause.strip())
    pieces: list[str] = []
    current = ""
    for unit in units:
        if current and len(current) + 1 + len(unit) > limit:
            pieces.append(current)
            current = unit
        else:
            current = f"{current} {unit}".strip()
    if current:
        pieces.append(current)
    return pieces


def voices(model_dir: Path | None = None) -> list[str]:
    """List the voices in the package (Nara voices + Piper voices)."""
    root = Path(model_dir) if model_dir else Path(__file__).resolve().parent
    manifest = root / "manifest.json"
    names: list[str] = []
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        names = list(data.get("voices") or [])
    if not names:
        names = sorted(path.parent.name for path in root.glob("*/voice.json"))

    for name in piper_engine.find_piper_voices(root):
        if name not in names:
            names.append(name)
    return names


def low_mem_options(threads: int = 1):
    """SessionOptions tuned for 512MB hosts (Render free).

    Measured locally (Thazin, sequential encode->decode): peak RSS ~245MB
    with BASIC graph optimization + 1 thread, vs ~377MB for the old
    cached both-sessions/4-thread path and >600MB with graph
    optimization disabled. Never cache sessions across voices.
    """
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, min(2, int(threads)))
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return options


def _trim_heap() -> None:
    import gc

    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def clear_sessions() -> None:
    """Kept for API compatibility; sessions are no longer cached."""
    _trim_heap()


def synthesize(
    model_folder: Path,
    text: str,
    *,
    threads: int = 4,
    normalize_numbers: bool = True,
    duration_scale: float | None = None,
    engine: str = "auto",
    speaker_id: int | None = None,
    noise_scale: float | None = None,
    noise_w: float | None = None,
) -> np.ndarray:
    if threads < 1:
        raise ValueError("thread count must be positive")
    if not text.strip():
        raise ValueError("text must contain speech")

    folder = Path(model_folder)
    if engine in ("auto", "piper") and (folder / "model.onnx").exists():
        if normalize_numbers:
            text = verbalize(normalize_for_tts(text))
        voice = piper_engine.load(folder, threads)
        audio = voice.synthesize(
            text,
            speaker_id=speaker_id,
            length_scale=duration_scale,
            noise_scale=noise_scale,
            noise_w=noise_w,
        )
        audio = piper_engine.resample_linear(audio, voice.sample_rate, 24000)
        return enhance(trim_tail(audio, 24000), 24000)

    if engine == "piper":
        raise ValueError(f"{folder} is not a Piper voice (no model.onnx)")

    # Low-memory sequential path for 512MB hosts: load encoder, encode
    # every piece, FREE the encoder, only then load the decoder. Holding
    # both sessions (75MB + 107MB weights + arenas) OOM-killed Render free.
    metadata = json.loads((folder / "voice.json").read_text(encoding="utf-8"))
    if normalize_numbers:
        text = normalize_for_tts(text)
        text = verbalize(text)

    pieces = split_speech(text)
    encoded = []
    encoder = ort.InferenceSession(
        str(folder / "encoder.onnx"), low_mem_options(threads),
        providers=["CPUExecutionProvider"],
    )
    try:
        for piece in pieces:
            chars = phonemize(to_tokens(prepare_names(piece)))
            tokens = [
                metadata["vocab"][char]
                for char in chars
                if char in metadata["vocab"]
            ]
            if not tokens:
                raise ValueError("a passage produced no phonemes")
            if len(tokens) > 508:
                raise ValueError("a passage exceeds the phoneme context limit")
            index = int(
                np.argmin(np.abs(np.asarray(metadata["centers"]) - len(tokens)))
            )
            style = np.asarray([metadata["styles"][index]], dtype=np.float32)
            durations, prosody, encoded_text = encoder.run(
                ["durations", "prosody", "text"],
                {
                    "tokens": np.asarray([[0, *tokens, 0]], dtype=np.int64),
                    "style": style,
                },
            )
            if durations.min() < 1 or not 1 <= durations.sum() <= 20000:
                raise ValueError("invalid predicted duration")
            scale = (
                duration_scale
                if duration_scale is not None
                else float(metadata.get("duration_scale", 1.0))
            )
            if scale != 1.0:
                durations = np.maximum(1, np.round(durations * scale)).astype(np.int64)
            encoded.append((durations, prosody, encoded_text, style))
    finally:
        del encoder
        _trim_heap()

    audio = []
    decoder = ort.InferenceSession(
        str(folder / "decoder.onnx"), low_mem_options(threads),
        providers=["CPUExecutionProvider"],
    )
    try:
        for durations, prosody, encoded_text, style in encoded:
            samples = decoder.run(
                None,
                {
                    "prosody": np.repeat(prosody, durations[0], axis=2),
                    "text": np.repeat(encoded_text, durations[0], axis=2),
                    "style": style,
                },
            )[0].reshape(-1)
            if samples.size < 2400 or not np.isfinite(samples).all():
                raise ValueError("the model produced invalid audio")
            if audio:
                audio.append(np.zeros(4800, dtype=np.float32))
            audio.append(samples.astype(np.float32))
    finally:
        del decoder
        encoded.clear()
        _trim_heap()
    merged = np.clip(np.concatenate(audio), -1, 1)
    shift = float(metadata.get("pitch_shift", 0.0))
    if shift:
        merged = pitch_shift(merged, 24000, shift)
    return enhance(trim_tail(merged, 24000), 24000)


def synthesize_voice(
    voice: str,
    text: str,
    *,
    model_dir: str | Path | None = None,
    threads: int = 4,
    normalize_numbers: bool = True,
    duration_scale: float | None = None,
    speed: float = 1.0,
    pitch: float = 0.0,
    volume: float = 0.0,
    engine: str = "auto",
    speaker_id: int | None = None,
    noise_scale: float | None = None,
    noise_w: float | None = None,
) -> np.ndarray:
    """Speak ``text`` with ``voice`` using the package in ``model_dir``.

    This is the friendly API used by the README:

        audio = synthesize_voice("Shoon", "မင်္ဂလာပါ။")
    """
    root = Path(model_dir) if model_dir else Path(__file__).resolve().parent
    if voice not in voices(root):
        raise ValueError(f"unknown voice {voice!r}; available: {', '.join(voices(root))}")
    piper_voices = piper_engine.find_piper_voices(root)
    if engine == "nara" and voice in piper_voices:
        raise ValueError(f"{voice!r} is a Piper voice; use engine='piper' or 'auto'")
    folder = piper_voices.get(voice, root / voice)
    audio = synthesize(
        folder,
        text,
        threads=threads,
        normalize_numbers=normalize_numbers,
        duration_scale=duration_scale,
        engine=engine,
        speaker_id=speaker_id,
        noise_scale=noise_scale,
        noise_w=noise_w,
    )
    profile = Prosody(speed=speed, pitch_st=pitch, volume_db=volume)
    if profile != Prosody():
        audio = apply_prosody(audio, 24000, profile)
    return trim_tail(audio, 24000)


def synthesize_to_file(
    voice: str,
    text: str,
    output: str | Path,
    **kwargs,
) -> Path:
    """Speak ``text`` and write a 24 kHz mono 16-bit WAV file."""
    audio = synthesize_voice(voice, text, **kwargs)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(target), "wb") as handle:
        handle.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        handle.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", default="Shoon")
    parser.add_argument("--text")
    parser.add_argument("--output", type=Path, default=Path("out.wav"))
    parser.add_argument(
        "--model-dir", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--no-normalize-numbers", action="store_true")
    parser.add_argument("--engine", choices=("auto", "nara", "piper"), default="auto")
    parser.add_argument("--speaker", type=int, help="speaker id for a multi-speaker Piper voice")
    parser.add_argument("--noise-scale", type=float, help="Piper voice variation")
    parser.add_argument("--noise-w", type=float, help="Piper rhythm variation")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--pitch", type=float, default=0.0)
    parser.add_argument("--volume", type=float, default=0.0)
    parser.add_argument("--english-model", default="")
    parser.add_argument("--english-voices", default="")
    parser.add_argument("--english-vocab", default="")
    parser.add_argument("--english-voice", default="af_heart")
    parser.add_argument("--no-english", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    available = voices(args.model_dir)
    if args.list:
        print("\n".join(available))
        return 0
    if args.voice not in available:
        print(f"unknown voice {args.voice}; available: {', '.join(available)}")
        return 1
    if not args.text:
        print("pass --text or --list")
        return 1

    english = None
    english_dir = args.model_dir / "english"
    english_model = Path(args.english_model) if args.english_model else english_dir / "kokoro.int8.onnx"
    english_voices = Path(args.english_voices) if args.english_voices else english_dir / "voices.bin"
    english_vocab = Path(args.english_vocab) if args.english_vocab else english_dir / "vocab.json"
    if (
        not args.no_english
        and english_model.exists()
        and english_voices.exists()
        and english_vocab.exists()
    ):
        english = EnglishKokoro(
            english_model,
            english_voices,
            english_vocab,
            voice=args.english_voice,
            threads=args.threads,
        )

    is_piper = args.engine == "piper" or args.voice in piper_engine.find_piper_voices(args.model_dir)
    if detect_language(args.text) == "en" and english is not None and not is_piper:
        audio = english.synthesize(normalize_for_tts(args.text))
        profile = Prosody(speed=args.speed, pitch_st=args.pitch, volume_db=args.volume)
        if profile != Prosody():
            audio = apply_prosody(audio, 24000, profile)
        audio = trim_tail(audio, 24000)
    else:
        audio = synthesize_voice(
            args.voice,
            args.text,
            model_dir=args.model_dir,
            threads=args.threads,
            normalize_numbers=not args.no_normalize_numbers,
            engine=args.engine,
            speed=args.speed,
            pitch=args.pitch,
            volume=args.volume,
            speaker_id=args.speaker,
            noise_scale=args.noise_scale,
            noise_w=args.noise_w,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(args.output), "wb") as output:
        output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        output.writeframes((audio * 32767).astype("<i2").tobytes())
    print(f"saved {audio.size / 24000:.2f}s to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
