FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# libgomp1 нужен LightGBM/CatBoost, curl — healthcheck.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY service ./service
COPY scripts ./scripts
COPY data ./data
COPY reports ./reports

# Артефакты (очереди, офлайн-метрики, порог fallback) собираются на этапе
# сборки образа, чтобы UI и /api/results были готовы сразу после старта.
RUN python scripts/build_service_artifacts.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

# Несколько процессов uvicorn: CPU-bound inference масштабируется по ядрам,
# каждый воркер загружает свою копию bundle.
ENV WEB_CONCURRENCY=4
CMD ["sh", "-c", "uvicorn service.app:app --host 0.0.0.0 --port 8000 --workers ${WEB_CONCURRENCY}"]
