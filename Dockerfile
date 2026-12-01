FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RESQORBIT_HOST=0.0.0.0 \
    RESQORBIT_PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY scripts/ ./scripts/
COPY data/samples/ ./data/samples/

RUN mkdir -p data/models data/uploads data/outputs

COPY data/models/detector.labels.json ./data/models/

RUN python -c "from scripts.fetch_assets import download_file, MODEL_URL, MODELS_DIR; download_file(MODEL_URL, MODELS_DIR / 'detector.onnx', timeout=180)"

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
