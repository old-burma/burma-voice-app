"""Short-lived synthesis subprocesses for Nara + Clone (512MB hosts).

The web process stays lean (~65MB RSS). Heavy work is split into
separate one-shot subprocesses so no process ever holds two model
families at once and all memory returns to the OS on exit:
  mode=nara    Nara encoder->decoder sequentially, WAV to stdout
  mode=extract OpenVoice tone embeddings -> .npz file
  mode=color   OpenVoice tone colour (chunked) -> WAV to stdout
Measured child peaks: nara ~266MB, extract ~100MB, color ~260MB.
Parent + one child stays well under Render free's 512MB.

Protocol: JSON on stdin, WAV bytes on stdout (nara/color),
errors as text on stderr with exit code 1.
"""
import json
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")


def _load_wav_file(path):
    import io
    import wave

    import numpy as np

    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return x.astype(np.float32) / 32768, sr


def main() -> int:
    job = json.loads(sys.stdin.read())
    mode = job.get("mode", "nara")
    from . import engines

    if mode == "nara":
        voice = job["voice"]
        base_voice = voice if voice in engines.NARA_VOICES else "thazin"
        audio, sr = engines.nara_tts(job["text"], base_voice,
                                     float(job.get("speed", 1.0)))
        sys.stdout.buffer.write(engines.wav_bytes(audio, sr))
    elif mode == "extract":
        from pathlib import Path

        import numpy as np

        from .clone import extract_embeddings

        base, sr = _load_wav_file(job["base_path"])
        src_emb, ref_emb = extract_embeddings(
            base, sr, Path(job["ref_path"]).read_bytes())
        np.savez(job["emb_path"], src=src_emb, ref=ref_emb)
    elif mode == "color":
        import numpy as np

        from .clone import apply_tone_color

        base, sr = _load_wav_file(job["base_path"])
        emb = np.load(job["emb_path"])
        audio, out_sr = apply_tone_color(base, sr, emb["src"], emb["ref"])
        sys.stdout.buffer.write(engines.wav_bytes(audio, out_sr))
    else:
        print(f"unknown worker mode {mode}", file=sys.stderr)
        return 1
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001 - report to parent as text
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
