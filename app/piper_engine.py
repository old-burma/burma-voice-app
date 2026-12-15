"""Piper (VITS) voice backend for the Zero ONNX package.

Zero ONNX ships Nara voices, whose graphs are `encoder.onnx` + `decoder.onnx`.
Piper voices are a single graph (`model.onnx` + `model.onnx.json`), so they get
a small adapter here. Text is folded the same way as the training kit
(`amkyawdev/zero-lite-v1`): a consonant followed by asat becomes one coda
token encoded as a Private Use Area codepoint.

Layout::

    <root>/piper/<Voice>/model.onnx
    <root>/piper/<Voice>/model.onnx.json
    <root>/piper/<Voice>/voice.json
"""

from __future__ import annotations

import json
import re
import threading
import unicodedata
from pathlib import Path

import numpy as np
import onnxruntime as ort

ASAT = "\u103a"
VIRAMA = "\u1039"
KINZI = "\u1004\u103a\u1039"
GREAT_SA = "\u103f"

CONSONANTS = "ကခဂဃငစဆဇဈဉညဋဌဍဎဏတထဒဓနပဖဗဘမယရလဝသဟဠအ"
CODA_TOKENS = tuple(f"{consonant}{ASAT}" for consonant in CONSONANTS)
PUA_BASE = 0xE000
CODA_TO_CODEPOINT = {
    coda: chr(PUA_BASE + index) for index, coda in enumerate(CODA_TOKENS)
}

_STACK = re.compile(f"([{CONSONANTS}]){VIRAMA}")
_ASCII_UPPER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
_SENTENCE = re.compile(r"(?<=[။!?…])\s*")
_CLAUSE = re.compile(r"(?<=၊)\s*")


def fold(text: str) -> str:
    """Normalise Burmese text and fold consonant+asat into one coda token."""
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = text.translate(_ASCII_UPPER)
    text = text.replace("\u1037\u103a", "\u103a\u1037")
    text = text.replace(KINZI, "\u1004\u103a")
    text = _STACK.sub(lambda match: match.group(1) + ASAT, text)
    text = text.replace(GREAT_SA, "\u101e\u103a\u101e")

    out: list[str] = []
    index = 0
    while index < len(text):
        codepoint = CODA_TO_CODEPOINT.get(text[index : index + 2])
        if codepoint is not None:
            out.append(codepoint)
            index += 2
            continue
        out.append(text[index])
        index += 1
    return unicodedata.normalize("NFD", "".join(out))


def split_text(text: str, limit: int = 200) -> list[str]:
    """Split at Burmese sentence/clause markers, then at word boundaries."""
    pieces: list[str] = []
    for sentence in _SENTENCE.split(text):
        for clause in _CLAUSE.split(sentence):
            clause = clause.strip()
            while len(clause) > limit:
                cut = clause.rfind(" ", 0, limit)
                if cut <= 0:
                    cut = limit
                pieces.append(clause[:cut].strip())
                clause = clause[cut:].strip()
            if clause:
                pieces.append(clause)
    return pieces


def find_piper_voices(root: str | Path) -> dict[str, Path]:
    """Map voice name -> folder for every ``piper/*/model.onnx`` under root."""
    root = Path(root)
    found: dict[str, Path] = {}
    for model in sorted(root.glob("piper/*/model.onnx")):
        found[model.parent.name] = model.parent
    return found


def resample_linear(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    duration = audio.size / source_rate
    target_length = max(1, int(round(duration * target_rate)))
    positions = np.linspace(0.0, audio.size - 1, target_length)
    return np.interp(positions, np.arange(audio.size), audio).astype(np.float32)


class PiperVoice:
    """A loaded Piper ONNX voice."""

    def __init__(self, folder: str | Path, threads: int = 4) -> None:
        self.folder = Path(folder)
        model_path = self.folder / "model.onnx"
        config_path = self.folder / "model.onnx.json"
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        if not config_path.exists():
            raise FileNotFoundError(config_path)

        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        self.sample_rate = int(self.config["audio"]["sample_rate"])
        self.num_speakers = int(self.config.get("num_speakers", 1))
        self.default_speaker_id = int(self.config.get("default_speaker_id", 0))

        inference = self.config.get("inference", {})
        self.length_scale = float(inference.get("length_scale", 1.0))
        self.noise_scale = float(inference.get("noise_scale", 0.667))
        self.noise_w = float(inference.get("noise_w", 0.8))

        self.id_map = {
            symbol: (ids if isinstance(ids, list) else [ids])
            for symbol, ids in self.config["phoneme_id_map"].items()
        }
        self.pad = self.id_map["_"]
        self.bos = self.id_map["^"]
        self.eos = self.id_map["$"]

        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, threads)
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )

    def phoneme_ids(self, text: str) -> list[int]:
        ids: list[int] = [*self.bos, *self.pad]
        for symbol in fold(text):
            symbol_ids = self.id_map.get(symbol)
            if symbol_ids is None:
                continue
            ids.extend(symbol_ids)
            ids.extend(self.pad)
        ids.extend(self.eos)
        return ids

    def synthesize(
        self,
        text: str,
        *,
        speaker_id: int | None = None,
        length_scale: float | None = None,
        noise_scale: float | None = None,
        noise_w: float | None = None,
        sentence_silence: float = 0.2,
    ) -> np.ndarray:
        parts: list[np.ndarray] = []
        gap = np.zeros(int(self.sample_rate * sentence_silence), dtype=np.float32)

        for piece in split_text(text):
            phoneme_ids = self.phoneme_ids(piece)
            if len(phoneme_ids) <= 2:
                continue

            scales = np.asarray(
                [
                    self.noise_scale if noise_scale is None else noise_scale,
                    self.length_scale if length_scale is None else length_scale,
                    self.noise_w if noise_w is None else noise_w,
                ],
                dtype=np.float32,
            )
            args = {
                "input": np.asarray([phoneme_ids], dtype=np.int64),
                "input_lengths": np.asarray([len(phoneme_ids)], dtype=np.int64),
                "scales": scales,
            }
            if self.num_speakers > 1:
                sid = self.default_speaker_id if speaker_id is None else speaker_id
                args["sid"] = np.asarray([sid], dtype=np.int64)

            audio = self.session.run(None, args)[0].reshape(-1).astype(np.float32)
            if audio.size == 0 or not np.isfinite(audio).all():
                continue
            if parts:
                parts.append(gap)
            parts.append(audio)

        if not parts:
            raise ValueError("a passage produced no audio")
        return np.clip(np.concatenate(parts), -1.0, 1.0)


_CACHE: dict[tuple[str, int], PiperVoice] = {}
_CACHE_LOCK = threading.Lock()


def load(folder: str | Path, threads: int = 4) -> PiperVoice:
    key = (str(Path(folder).resolve()), int(threads))
    with _CACHE_LOCK:
        voice = _CACHE.get(key)
        if voice is None:
            voice = PiperVoice(folder, threads)
            _CACHE[key] = voice
        return voice


def clear_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


def synthesize(
    folder: str | Path,
    text: str,
    *,
    threads: int = 4,
    speaker_id: int | None = None,
    length_scale: float | None = None,
    noise_scale: float | None = None,
    noise_w: float | None = None,
) -> np.ndarray:
    return load(folder, threads).synthesize(
        text,
        speaker_id=speaker_id,
        length_scale=length_scale,
        noise_scale=noise_scale,
        noise_w=noise_w,
    )
