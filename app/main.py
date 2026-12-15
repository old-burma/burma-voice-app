"""Burma Voice App — NLO. Free Edge voices public; Gemini = user's own key;
Nara Mini offline + enhance; OpenVoice clone. Owner keys never serve strangers."""
import os
from pathlib import Path
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from . import engines
from .clone import available as clone_available
from .textutil import chunk_text, spoken_form

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="Burma Voice App · NLO")

@app.get("/api/health")
def health():
    return {"ok": True, "version": 4, "nara_voices": engines.nara_available(),
            "clone": clone_available(),
            "gemini_model": os.environ.get("GEMINI_TTS_MODEL","gemini-3.8-flash-tts")}

@app.get("/api/voices")
def voices():
    return {"edge": list(engines.EDGE_VOICES), "gemini": engines.GEMINI_VOICES,
            "nara": list(engines.NARA_VOICES), "nara_ready": engines.nara_available(),
            "clone_ready": clone_available()}

@app.post("/api/spoken-form")
def spoken(text: str = Form(...)):
    return {"text": spoken_form(text), "chunks": chunk_text(spoken_form(text))}

@app.post("/api/tts")
async def tts(engine: str = Form(...), voice: str = Form(...), text: str = Form(...),
              speed: float = Form(1.0), spoken: bool = Form(True),
              reference: UploadFile | None = File(None),
              x_gemini_key: str | None = Header(None)):
    if not text.strip():
        raise HTTPException(400, "စာသား အရင် ရေးပေးပါ")
    if len(text) > 5000:
        raise HTTPException(400, "စာသား ရှည်လွန်းတယ် — ၅၀၀၀ လုံးအောက် ခွဲပို့ပါ")
    if engine == "gemini" and not x_gemini_key:
        raise HTTPException(400, "Gemini key မထည့်ရသေးဘူး — Settings မှာ ကိုယ့် API key ထည့်ပါ")
    if engine == "clone" and reference is None:
        raise HTTPException(400, "Clone အတွက် reference အသံဖိုင် အရင် တင်ပေးပါ")
    speed = min(1.5, max(0.5, speed))
    final = spoken_form(text) if spoken else text
    ref = await reference.read() if reference else None
    if ref is not None and len(ref) > 25 * 1024 * 1024:
        raise HTTPException(400, "reference အသံဖိုင် ကြီးလွန်းတယ် — 25MB အောက် ဖိုင်တင်ပါ")
    # long text: chunk and join WAV pieces server-side for nara/clone/gemini;
    # edge handles long text natively.
    try:
        if engine != "edge" and len(final) > 280:
            import io, wave
            pieces = []
            for ch in chunk_text(final):
                data, _ = await engines.synthesize(engine, voice, ch, speed, x_gemini_key, ref)
                pieces.append(data)
            # concat WAV frames (same params per engine)
            frames, params = b"", None
            for p in pieces:
                with wave.open(io.BytesIO(p)) as w:
                    params = w.getparams(); frames += w.readframes(w.getnframes())
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setparams(params); w.writeframes(frames)
            return Response(buf.getvalue(), media_type="audio/wav")
        data, mime = await engines.synthesize(engine, voice, final, speed, x_gemini_key, ref)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(502, str(e))
    return Response(data, media_type=mime)

@app.get("/")
def index():
    return FileResponse(ROOT/"public"/"index.html")

@app.get("/sw.js")
def service_worker():
    return FileResponse(ROOT/"public"/"sw.js", media_type="text/javascript")

@app.get("/manifest.json")
def manifest():
    return FileResponse(ROOT/"public"/"manifest.json", media_type="application/manifest+json")

app.mount("/public", StaticFiles(directory=ROOT/"public"), name="public")
