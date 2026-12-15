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

async def synthesize(engine: str, voice: str, text: str, speed: float,
                     api_key: str | None, ref_wav: bytes | None) -> tuple[bytes,str]:
    if engine == "edge":
        return await edge_tts(text, voice, speed)
    if engine == "gemini":
        if not api_key: raise ValueError("Gemini key မထည့်ရသေးဘူး — Settings မှာ ကိုယ့် API key ထည့်ပါ")
        return await gemini_tts(text, voice, api_key)
    if engine in ("nara","clone"):
        base_voice = voice if voice in NARA_VOICES else "thazin"
        audio, sr = await asyncio.to_thread(nara_tts, text, base_voice, speed)
        if engine == "clone":
            if not ref_wav: raise ValueError("Clone အတွက် reference အသံဖိုင် အရင် တင်ပေးပါ")
            from .clone import clone_timbre
            audio, sr = await asyncio.to_thread(clone_timbre, audio, sr, ref_wav)
        return wav_bytes(audio, sr), "audio/wav"
    raise ValueError(f"unknown engine {engine}")
