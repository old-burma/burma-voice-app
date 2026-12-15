"""Voice engines. No owner keys ever: Gemini uses the caller's own key only."""
import asyncio, base64, io, os, wave
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

EDGE_VOICES = {"thiha": "my-MM-ThihaNeural", "nilar": "my-MM-NilarNeural"}
GEMINI_VOICES = ["Kore","Charon","Puck","Fenrir","Aoede","Leda","Orus","Zephyr"]
NARA_VOICES = {"shoon":"Shoon","thazin":"Thazin","ko-banyar":"Ko Banyar","htet-myat":"Htet Myat"}

def wav_bytes(audio: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams((1,2,sr,0,"NONE",""))
        w.writeframes((np.clip(audio,-1,1)*32767).astype("<i2").tobytes())
    return buf.getvalue()

def pcm_to_audio(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=np.int16).astype(np.float32)/32768

async def edge_tts(text: str, voice: str, speed: float) -> tuple[bytes,str]:
    import edge_tts
    rate = f"{int(round((speed-1)*100)):+d}%"
    comm = edge_tts.Communicate(text, EDGE_VOICES[voice], rate=rate)
    out = bytearray()
    async for chunk in comm.stream():
        if chunk["type"] == "audio": out += chunk["data"]
    if not out: raise RuntimeError("Edge TTS returned no audio")
    return bytes(out), "audio/mpeg"

async def gemini_tts(text: str, voice: str, api_key: str) -> tuple[bytes,str]:
    """User's own key only (header). Model via GEMINI_TTS_MODEL env."""
    import httpx
    model = os.environ.get("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {"contents":[{"parts":[{"text":text}]}],
               "generationConfig":{"responseModalities":["AUDIO"],
                 "speechConfig":{"voiceConfig":{"prebuiltVoiceConfig":{"voiceName":voice}}}}}
    async with httpx.AsyncClient(timeout=120) as c:
        r = await c.post(url, json=payload, headers={"x-goog-api-key": api_key})
    if r.status_code != 200:
        raise RuntimeError(f"Gemini error {r.status_code}: check your API key / quota")
    try:
        data = r.json()["candidates"][0]["content"]["parts"][0]["inlineData"]["data"]
    except Exception:
        raise RuntimeError("Gemini returned no audio")
    return wav_bytes(pcm_to_audio(base64.b64decode(data)), 24000), "audio/wav"

def nara_available() -> list[str]:
    return [v for v in NARA_VOICES if (MODELS/"nara"/NARA_VOICES[v]/"encoder.onnx").exists()]

def nara_tts(text: str, voice: str, speed: float) -> tuple[np.ndarray,int]:
    """Nara Mini v1 ONNX + Zero-style enhance (inside nara_run.synthesize)."""
    from . import nara_run
    if voice not in nara_available():
        raise RuntimeError("Nara model not downloaded: run scripts/download_models.py")
    audio = nara_run.synthesize_voice(NARA_VOICES[voice], text,
                                      model_dir=MODELS/"nara", speed=speed)
    return audio, 24000

# One heavy ONNX job at a time: two children would OOM a 512MB host.
_HEAVY_LOCK = asyncio.Lock()

async def _run_worker(job: dict) -> bytes:
    """One short-lived worker subprocess; WAV bytes on stdout."""
    import json, os, sys
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "MALLOC_ARENA_MAX": "2"}
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "app.worker",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE, cwd=str(ROOT), env=env)
    try:
        out, err = await asyncio.wait_for(
            proc.communicate(json.dumps(job).encode()), timeout=600)
    except asyncio.TimeoutError:
        proc.kill()
        raise RuntimeError("အသံထုတ်တာ ကြာလွန်းလို့ ရပ်လိုက်တယ် — စာတိုတို ခွဲပို့ကြည့်ပါ")
    if proc.returncode != 0:
        msg = err.decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError(msg[-1] if msg else "Nara/Clone synthesis failed")
    return out

def _ffmpeg_exe() -> str | None:
    import shutil
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None

async def _normalize_reference(data: bytes) -> bytes:
    """Any phone audio (mp3/m4a/aac/ogg/webm/wav) -> mono WAV 22050, 15s cap.

    ffmpeg runs as a small separate subprocess; the heavy ONNX stages
    stay isolated exactly as before (512MB hosts).
    """
    import os, tempfile
    exe = _ffmpeg_exe()
    if not exe:
        if data[:4] == b"RIFF":
            return data
        raise ValueError("reference အသံဖိုင်ကို ဖတ်လို့မရဘူး — WAV/MP3/M4A ဖိုင် တင်ပါ")
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "ref_input")
        with open(src, "wb") as f:
            f.write(data)
        proc = await asyncio.create_subprocess_exec(
            exe, "-v", "error", "-y", "-i", src,
            "-t", "15", "-ac", "1", "-ar", "22050",
            "-c:a", "pcm_s16le", "-f", "wav", "pipe:1",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, _err = await asyncio.wait_for(proc.communicate(), timeout=60)
        except asyncio.TimeoutError:
            proc.kill()
            raise ValueError("reference အသံဖိုင် ပြောင်းတာ ကြာလွန်းတယ် — ဖိုင်တိုတို တင်ပါ")
    if proc.returncode != 0 or out[:4] != b"RIFF" or len(out) < 22050:
        raise ValueError("reference အသံဖိုင်ကို ဖတ်လို့မရဘူး — WAV/MP3/M4A/OGG အသံဖိုင် "
                         "(၂ စက္ကန့်အထက်) တင်ပါ")
    return out

async def _heavy_tts(engine: str, voice: str, text: str, speed: float,
                     ref_wav: bytes | None) -> tuple[bytes, str]:
    """Nara (+Clone) as sequential one-shot subprocesses.

    Clone is split extract -> color so no process holds Nara weights
    and OpenVoice weights together; each child peaks ~260MB and exits,
    returning memory to the OS. Parent + one child < 512MB.
    """
    import os, tempfile
    if engine == "clone" and not ref_wav:
        raise ValueError("Clone အတွက် reference အသံဖိုင် အရင် တင်ပေးပါ")
    if engine == "clone":
        # Fail fast on a bad reference before the slow Nara stage.
        ref_wav = await _normalize_reference(ref_wav)
    if not nara_available():
        raise RuntimeError("Nara model not downloaded: run scripts/download_models.py")
    async with _HEAVY_LOCK:
        wav = await _run_worker({"mode": "nara", "voice": voice,
                                 "text": text, "speed": speed})
        if len(wav) < 1000:
            raise RuntimeError("Nara synthesis failed")
        if engine != "clone":
            return wav, "audio/wav"
        with tempfile.TemporaryDirectory() as td:
            base_path = os.path.join(td, "base.wav")
            ref_path = os.path.join(td, "ref.wav")
            emb_path = os.path.join(td, "emb.npz")
            with open(base_path, "wb") as f: f.write(wav)
            with open(ref_path, "wb") as f: f.write(ref_wav)
            await _run_worker({"mode": "extract", "base_path": base_path,
                               "ref_path": ref_path, "emb_path": emb_path})
            out = await _run_worker({"mode": "color", "base_path": base_path,
                                     "emb_path": emb_path})
        if len(out) < 1000:
            raise RuntimeError("Clone synthesis failed")
        return out, "audio/wav"

async def synthesize(engine: str, voice: str, text: str, speed: float,
                     api_key: str | None, ref_wav: bytes | None) -> tuple[bytes,str]:
    if engine == "edge":
        return await edge_tts(text, voice, speed)
    if engine == "gemini":
        if not api_key: raise ValueError("Gemini key မထည့်ရသေးဘူး — Settings မှာ ကိုယ့် API key ထည့်ပါ")
        return await gemini_tts(text, voice, api_key)
    if engine in ("nara","clone"):
        return await _heavy_tts(engine, voice, text, speed, ref_wav)
    raise ValueError(f"unknown engine {engine}")
