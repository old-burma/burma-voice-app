---
title: Burma Voice App
emoji: 🎙️
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: မြန်မာ အသံထုတ် — Edge, Nara, Gemini, voice clone · NLO
---

# Burma Voice App · NLO

မြန်မာ အသံထုတ် web app — Burmese text-to-speech with four engines.

## Features
- **Edge TTS** Thiha / Nilar — free, public
- **Nara Mini v1** Shoon / Thazin / Ko Banyar / Htet Myat — offline ONNX,
  Zero-style enhance (denoise, presence shelf, loudness normalize, tail trim)
- **Gemini TTS** Kore / Charon / Puck / Fenrir … — each user supplies their
  **own** API key in Settings (browser local storage only). Owner keys are
  never in this repo and never serve strangers.
- **Voice clone** — OpenVoice V2 ONNX timbre clone on a Nara base voice
  (upload a clear reference WAV, 2s+)
- Spoken-form helper: numbers → Burmese words, ကျွန်မ→ကျမ respelling, Latin hints
- Speed presets ပုံပြင် 0.90 / ပုံမှန် 1.00 / သတင်း 1.05 / ကြော်ငြာ 1.10 + slider
- Long-text chunking with real per-chunk progress (waveform), play/pause,
  MP3/WAV download, history, sample texts
- Liquid Glass silver + smoked UI, phone-first, bottom-sheet pickers

## Online / Offline
- **Online:** Hugging Face Space (Docker, port 7860) — all four engines.
  GitHub Pages static version: Edge + Gemini (own key) in the browser.
- **Offline:** install the web app as a PWA (manifest + service worker):
  UI shell, history and the spoken-form helper open with no internet;
  synthesis then needs network, OR run the full local version offline:
  `bash scripts/run_local.sh` (downloads Nara Thazin + clone models once,
  then Nara/clone work fully offline at http://localhost:7860).
  Browser-only offline Nara synthesis is NOT implemented (190MB/voice
  model + g2p port) — the UI labels this honestly instead of faking it.

## Run locally
```bash
pip install -r requirements.txt
python scripts/download_models.py --voice Thazin   # ~190MB per Nara voice
python scripts/download_models.py --all --clone    # all voices + clone (~920MB)
uvicorn app.main:app --reload --port 8000
# open http://localhost:8000
```
Edge voices work with no model download. Nara/clone need the models above.

## Web app (GitHub Pages)
**https://old-burma.github.io/burma-voice-app/** — static version in `docs/`,
runs entirely in the browser: Edge Thiha/Nilar free (direct websocket),
Gemini voices with your own API key (local storage only), spoken-form
helper, speed presets, history, download. Nara voices + voice clone need
the server version below (models too large for a static page).

## Deploy (Render)
`render.yaml` is included: build installs deps + downloads Thazin,
start runs uvicorn on `$PORT`. Add more voices by changing the build command
to `--all --clone` (watch disk/RAM on free tier; Edge-only is lightest).

Public-edition rule: free Edge voices for everyone; Gemini only with the
visitor's own key. Do not add owner keys to env for public serving.

## API
- `GET /api/health`, `GET /api/voices`
- `POST /api/tts` (form: engine, voice, text, speed, spoken, reference file;
  header `X-Gemini-Key` for Gemini)
- `POST /api/spoken-form`

## Attribution
Uses Nara Mini v1 by Nara contributors, a Kokoro-based Burmese and English
speech model. https://naraaudio.app — https://huggingface.co/YeeNyunn/nara-mini-v1
Licensed under Apache 2.0; see `app/frontend/LICENSE` and `app/frontend/NOTICE`.
Enhance frontend packaging: amkyawdev/zero-onnx-myanmar (Apache-2.0).
OpenVoice V2 by MyShell.ai (MIT), ONNX conversion Hinotsuba/OpenVoice-ONNX-v2.
