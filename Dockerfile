# Healthcare Graph RAG API  (docker build -t hgr-api . && docker run -p 8000:8000 hgr-api)
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2

WORKDIR /app
RUN useradd --create-home --uid 10001 app

COPY requirements.txt .
# CPU-only torch keeps the image ~1.5 GB smaller than the default CUDA wheel
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r requirements.txt

# Bake the embedding model into the image so replicas start without network access / HF rate limits
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('BAAI/bge-base-en-v1.5')" \
 && chmod -R a+rX /opt/hf-cache

COPY src ./src
COPY data/seed ./data/seed
COPY data/snapshots ./data/snapshots
COPY docs/RCA_report.md ./docs/RCA_report.md
RUN mkdir -p data/telemetry && chown -R app /app

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health', timeout=4)"

# One process per replica; scale out with Container Apps replicas (the in-process caches are per replica,
# set HGR_REDIS_URL so replicas share the semantic cache).
CMD ["sh", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${WEB_CONCURRENCY:-1}"]
