# syntax=docker/dockerfile:1

FROM python:3.13.14-slim@sha256:9662417aace5ae7b8e2609cce472b72a8958e134ba372808abe9cc1a0c0125e6

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    TORCH_NUM_THREADS=1 \
    VERSIONLENS_EMBEDDING_CACHE_DIR=/app/models/huggingface

WORKDIR /app

# Install pinned Linux x86_64 CPU-only dependencies with SHA-256 hash verification.
COPY backend/requirements-prod-linux.lock /tmp/requirements-prod-linux.lock
RUN python -m pip install \
    --no-deps \
    --require-hashes \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r /tmp/requirements-prod-linux.lock && \
    rm -f /tmp/requirements-prod-linux.lock

# Copy only runtime application and migration metadata (no tests, local DBs, or secrets).
COPY backend/pyproject.toml /app/backend/pyproject.toml
COPY backend/alembic.ini /app/backend/alembic.ini
COPY backend/migrations /app/backend/migrations
COPY backend/app /app/backend/app

RUN python -m pip install --no-deps --no-build-isolation -e /app/backend

# Bake the exact pinned embedding model snapshot and fail build if integrity/contract check fails.
RUN mkdir -p "${VERSIONLENS_EMBEDDING_CACHE_DIR}" && \
    python -c "import os; from pathlib import Path; from huggingface_hub import snapshot_download; from app.services.embeddings.local import BASELINE, SentenceTransformerProvider; cache_dir = Path(os.environ['VERSIONLENS_EMBEDDING_CACHE_DIR']); snapshot_download(repo_id=BASELINE.model_name, revision=BASELINE.model_revision, cache_dir=str(cache_dir), token=False, allow_patterns=['config.json', 'config_sentence_transformers.json', 'modules.json', 'sentence_bert_config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'vocab.txt', 'model.safetensors', '1_Pooling/*']); os.environ['HF_HUB_OFFLINE'] = '1'; p = SentenceTransformerProvider(cache_dir=cache_dir, batch_size=1); p._load_tokenizer(); vecs = p.embed(['VersionLens container build verification']); assert len(vecs) == 1 and len(vecs[0]) == BASELINE.dimension; print(f'Verified {BASELINE.model_name}@{BASELINE.model_revision} dim={len(vecs[0])}')"

RUN groupadd --system --gid 10001 versionlens && \
    useradd --system --uid 10001 --gid versionlens --create-home --home-dir /home/versionlens versionlens && \
    chown -R versionlens:versionlens /app

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

USER versionlens
WORKDIR /app/backend
EXPOSE 8000

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --timeout-graceful-shutdown 30"]
