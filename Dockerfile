# API image. Reference audio, checkpoints and results are mounted at run time, never baked in (see README, Legal).
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY valorant_voice ./valorant_voice
COPY results ./results

# CPU build of torch; for a GPU host install the CUDA build instead (README, Run it locally).
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir ".[tts]"

RUN useradd --create-home app && mkdir -p /data /models /outputs && chown app /data /models /outputs
USER app
ENV VV_DATA_DIR=/data \
    PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["python", "-m", "valorant_voice", "serve", "--host", "0.0.0.0", "--port", "8000"]
