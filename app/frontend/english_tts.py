"""Native English voice for the Zero ONNX package (Kokoro + eSpeak)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


class EnglishKokoro:
    sample_rate = 24_000
    max_phonemes = 510

    def __init__(
        self,
        model_path: str | Path,
        voices_path: str | Path,
        vocab_path: str | Path,
        *,
        voice: str = "af_heart",
        threads: int = 4,
    ) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, threads)
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )
        data = np.load(voices_path)
        self.voices = {name: data[name] for name in data.files}
        data.close()
        self.vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        self.voice = voice if voice in self.voices else sorted(self.voices)[0]
        self._g2p = None

    def _phonemize(self, text: str) -> str:
        if self._g2p is None:
            from misaki import espeak

            self._g2p = espeak.EspeakG2P(language="en-us")
        phonemes, _ = self._g2p(text)
        return "".join(char for char in phonemes if char in self.vocab)

    def synthesize(self, text: str) -> np.ndarray:
        phonemes = self._phonemize(text)
        if not phonemes:
            return np.zeros(0, dtype="float32")
        chunks = []
        for start in range(0, len(phonemes), self.max_phonemes):
            chunk = phonemes[start : start + self.max_phonemes]
            ids = [self.vocab[char] for char in chunk]
            style = self.voices[self.voice][len(chunk) - 1].astype("float32")
            feeds = {
                "tokens": np.array([[0, *ids, 0]], dtype="int64"),
                "style": style,
                "speed": np.array([1.0], dtype="float32"),
            }
            chunks.append(np.asarray(self.session.run(None, feeds)[0]).reshape(-1))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype="float32")
