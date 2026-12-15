"""OpenVoice V2 ONNX timbre clone: Nara base speech + reference tone colour.
Models in models/openvoice/{tone_extract,tone_color}.onnx (MIT, MyShell.ai).
Download with scripts/download_models.py --clone.

Low-memory (512MB hosts): sessions are loaded one at a time and freed
between steps; nothing is cached in the long-lived web process. This
module is only imported inside the short-lived synthesis subprocess.
"""
import gc, io, wave
from pathlib import Path
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "openvoice"

def available() -> bool:
    return (MODEL_DIR/"tone_extract.onnx").exists() and (MODEL_DIR/"tone_color.onnx").exists()

def _options():
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    o.inter_op_num_threads = 1
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return o

def _trim():
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass

def _spec(x: np.ndarray) -> np.ndarray:
    # Chunked STFT magnitude; avoids building a big Python list of frames.
    x = np.pad(x, (384, 384), mode="reflect")
    win = np.hanning(1025)[:-1].astype(np.float32)
    n_frames = max(0, (len(x) - 1024) // 256 + 1)
    out = np.empty((n_frames, 513), dtype=np.float32)
    for i in range(n_frames):
        frame = x[i*256:i*256+1024] * win
        out[i] = np.abs(np.fft.rfft(frame, 1024)) + 1e-6
    return out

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
    elif sw == 1: x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32)-128)/128
    else: raise ValueError("reference must be 8/16/32-bit WAV")
    if ch > 1: x = x.reshape(-1, ch).mean(axis=1)
    # Cap reference at 15s: embedding needs only a few seconds, and a
    # long upload must not blow the 512MB budget in _spec.
    x = _resample(x, sr)
    return x[:22050*15], 22050

def clone_timbre(base_audio: np.ndarray, base_sr: int, ref_wav: bytes) -> tuple[np.ndarray,int]:
    """Return (audio, 22050) with reference timbre; words/pronunciation unchanged."""
    if not available():
        raise RuntimeError("clone models not downloaded: run scripts/download_models.py --clone")
    import onnxruntime as ort
    src = _resample(base_audio.astype(np.float32), base_sr)
    ref, _ = load_wav(ref_wav)
    if len(ref) < 22050:
        raise ValueError("reference audio too short: give at least 2 seconds of clear speech")
    # 1) embeddings with the small extractor, then free it.
    ext = ort.InferenceSession(str(MODEL_DIR/"tone_extract.onnx"), _options(),
                               providers=["CPUExecutionProvider"])
    try:
        src_emb = ext.run(None, {"input": _spec(src)[None]})[0].reshape(1,256,1)
        ref_emb = ext.run(None, {"input": _spec(ref)[None]})[0].reshape(1,256,1)
    finally:
        del ext, ref
        _trim()
    sp = _spec(src).T[None]
    del src
    _trim()
    # 2) tone colour (150MB weights) alone in memory.
    color = ort.InferenceSession(str(MODEL_DIR/"tone_color.onnx"), _options(),
                                 providers=["CPUExecutionProvider"])
    try:
        out = color.run(None, {
            "audio": sp, "audio_length": np.array([sp.shape[2]], dtype=np.int64),
            "src_tone": src_emb, "dest_tone": ref_emb,
            "tau": np.array([0.3], dtype=np.float32)})[0][0,0]
    finally:
        del color, sp
        _trim()
    return np.clip(out, -1, 1).astype(np.float32), 22050
