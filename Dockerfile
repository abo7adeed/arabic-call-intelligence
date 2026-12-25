# CPU-only image. Models download on first use into /models (mount a volume).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ACI_DATA_DIR=/data \
    ACI_ASR_MODEL_DIR=/models \
    ACI_ASR_DEVICE=cpu \
    ACI_ASR_COMPUTE_TYPE=int8

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY eval ./eval
COPY dashboard ./dashboard
COPY samples ./samples
COPY docs ./docs

RUN mkdir -p /data /models
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
