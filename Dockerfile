FROM python:3.11-slim AS base
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TORCH_HOME=/opt/torch
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-api.txt .
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.13.0 torchvision==0.28.0 \
    && python -m pip install --no-cache-dir -r requirements-api.txt \
    && python -m pip check

FROM base AS exporter
COPY requirements-export.txt .
RUN python -m pip install --no-cache-dir -r requirements-export.txt && python -m pip check
COPY scripts/export_to_onnx.py scripts/
RUN mkdir -p models && python scripts/export_to_onnx.py

FROM base AS serving
ENV INFERENCE_RUNTIME=pytorch WARMUP_STRATEGY=model
RUN useradd --create-home --uid 10001 inference
COPY --from=exporter /opt/torch/ /opt/torch/
COPY --from=exporter /app/models/ ./models/
COPY app/ ./app/
USER inference
RUN --network=none python -m app.smoke_runtimes
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/ready', timeout=3).close()"]
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
