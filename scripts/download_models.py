#!/usr/bin/env python3
"""Download voice models (not stored in git).
Nara Mini v1 voices via amkyawdev/zero-onnx-myanmar packaging (Apache-2.0,
byte-identical Nara models + enhance frontend). OpenVoice V2 ONNX (MIT).
Usage: python scripts/download_models.py [--voice Thazin] [--all] [--clone]"""
import argparse, sys, urllib.request
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
HF = "https://huggingface.co/{repo}/resolve/main/{path}"

def fetch(repo, path, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print("have", dest); return
    url = HF.format(repo=repo, path=quote(path))
    print("downloading", url, "->", dest)
    urllib.request.urlretrieve(url, dest)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default="Thazin")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--clone", action="store_true")
    a = ap.parse_args()
    voices = ["Shoon","Thazin","Ko Banyar","Htet Myat"] if a.all else [a.voice]
    for v in voices:
        for f in ("encoder.onnx","decoder.onnx","voice.json"):
            fetch("amkyawdev/zero-onnx-myanmar", f"{v}/{f}", ROOT/"models"/"nara"/v/f)
    if a.clone:
        # OpenVoice V2 ONNX conversion (MIT). Verify source before production use.
        for f in ("tone_extract.onnx","tone_color.onnx"):
            fetch("Hinotsuba/OpenVoice-ONNX-v2", f, ROOT/"models"/"openvoice"/f)
    print("done")

if __name__ == "__main__":
    sys.exit(main())
