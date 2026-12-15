"""Short-lived synthesis subprocess for Nara + Clone (512MB hosts).

The web process stays lean (~55MB RSS). Each Nara/Clone request runs
here, loads ONNX sessions sequentially, writes WAV bytes to stdout and
exits, so all model memory returns to the OS. Peak child RSS measured
~245MB (Nara) — parent + child stays well under Render free's 512MB.

Protocol: JSON on stdin {engine, voice, text, speed, ref_path?},
WAV bytes on stdout, errors as text on stderr with exit code 1.
"""
import json
import os
import sys

# Keep BLAS/OMP thread pools from reserving per-thread arenas.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")


def main() -> int:
    job = json.loads(sys.stdin.read())
    engine, voice, text = job["engine"], job["voice"], job["text"]
    speed = float(job.get("speed", 1.0))
    from . import engines

    base_voice = voice if voice in engines.NARA_VOICES else "thazin"
    audio, sr = engines.nara_tts(text, base_voice, speed)
    if engine == "clone":
        ref_path = job.get("ref_path")
        if not ref_path:
            print("Clone အတွက် reference အသံဖိုင် အရင် တင်ပေးပါ", file=sys.stderr)
            return 1
        from pathlib import Path

        from .clone import clone_timbre

        audio, sr = clone_timbre(audio, sr, Path(ref_path).read_bytes())
    sys.stdout.buffer.write(engines.wav_bytes(audio, sr))
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001 - report to parent as text
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
