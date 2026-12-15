FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/hf_home \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY public ./public
COPY scripts ./scripts
COPY NOTICE ./NOTICE

# Voice models are downloaded at build time (not stored in git):
# Nara Mini v1 all 4 voices (~190MB each) + OpenVoice V2 clone (~160MB).
RUN python scripts/download_models.py --all --clone

RUN useradd -m -u 1000 user && chown -R user:user /app /tmp
USER user

EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
