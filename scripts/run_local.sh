#!/usr/bin/env bash
# Burma Voice App — offline/local run (one command).
# First run downloads deps + Nara Thazin + clone models (~350MB).
set -e
cd "$(dirname "$0")/.."
python3 -m venv .venv 2>/dev/null || true
. .venv/bin/activate
pip install -q -r requirements.txt
python scripts/download_models.py --voice Thazin --clone
echo "Burma Voice (offline) -> http://localhost:7860"
exec uvicorn app.main:app --host 0.0.0.0 --port 7860
