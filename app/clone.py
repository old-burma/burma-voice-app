"""OpenVoice V2 ONNX timbre clone: Nara base speech + reference tone colour.
Models in models/openvoice/{tone_extract,tone_color}.onnx (MIT, MyShell.ai).
Download with scripts/download_models.py --clone."""
import io, wave
from pathlib import Path
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "openvoice"
_sessions = {}

def available() -> bool:
    return (MODEL_DIR/"tone_extract.onnx").exists() and (MODEL_DIR/"tone_color.onnx").exists()

def _sess(name):
    if name not in _sessions:
        import onnxruntime as ort
        _sessions[name] = ort.InferenceSession(str(MODEL_DIR/f"{name}.onnx"),
                                               providers=["CPUExecutionProvider"])
    return _sessions[name]

def _spec(x: np.ndarray) -> np.ndarray:
    x = np.pad(x, (384,384), mode="reflect")
    win = np.hanning(1025)[:-1].astype(np.float32)
    frames = [np.abs(np.fft.rfft(x[i:i+1024]*win, 1024)) + 1e-6
              for i in range(0, len(x)-1024+1, 256)]
    return np.array(frames, dtype=np.float32)

def _resample(x, sr, target=22050):
    if sr == target: return x
    n = int(len(x)*target/sr)
    return np.interp(np.linspace(0, len(x)-1, n), np.arange(len(x)), x).astype(np.float32)

def load_wav(data: bytes):
    with wave.open(io.BytesIO(data)) as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 2: x = np.frombuffer(raw, dtype=np.int16).astype(np.float32)/32768
    elif sw == 4: x = np.frombuffer(raw, dtype=np.int32).astype(np.float32)/2**31
    else: raise ValueError("reference must be 16/32-bit WAV")
    if ch > 1: x = x.reshape(-1, ch).mean(axis=1)
    return _resample(x, sr), 22050

def clone_timbre(base_audio: np.ndarray, base_sr: int, ref_wav: bytes) -> tuple[np.ndarray,int]:
    """Return (audio, 22050) with reference timbre; words/pronunciation unchanged."""
    if not available():
        raise RuntimeError("clone models not downloaded: run scripts/download_models.py --clone")
    src = _resample(base_audio.astype(np.float32), base_sr)
    ref, _ = load_wav(ref_wav)
    if len(ref) < 22050:
        raise ValueError("reference audio too short: give at least 2 seconds of clear speech")
    ext = _sess("tone_extract")
    src_emb = ext.run(None, {"input": _spec(src)[None]})[0].reshape(1,256,1)
    ref_emb = ext.run(None, {"input": _spec(ref)[None]})[0].reshape(1,256,1)
    sp = _spec(src).T[None]
    out = _sess("tone_color").run(None, {
        "audio": sp, "audio_length": np.array([sp.shape[2]], dtype=np.int64),
        "src_tone": src_emb, "dest_tone": ref_emb,
        "tau": np.array([0.3], dtype=np.float32)})[0][0,0]
    return np.clip(out, -1, 1).astype(np.float32), 22050
