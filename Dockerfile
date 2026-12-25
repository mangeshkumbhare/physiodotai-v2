FROM node:22-bookworm-slim AS frontend-build

WORKDIR /frontend
COPY ai_tool_frontend/package.json ai_tool_frontend/package-lock.json ./
RUN npm ci
COPY ai_tool_frontend/ ./
RUN npm run build

FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/model-cache/huggingface \
    OLLAMA_HOST=127.0.0.1:11434 \
    OLLAMA_MODELS=/opt/ollama/models \
    OLLAMA_KEEP_ALIVE=30m \
    OLLAMA_NOMIC_EMBEDDING_DIGEST=0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f \
    RERANKER_MODEL=BAAI/bge-reranker-base \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl zstd libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL https://ollama.com/install.sh | sh

COPY requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch>=2.4.1' \
    && python -m pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY config/ ./config/
COPY scripts/ ./scripts/
COPY --from=frontend-build /frontend/dist ./static/

RUN set -eu; \
    ollama serve >/tmp/ollama-build.log 2>&1 & ollama_pid=$!; \
    trap 'kill "$ollama_pid" 2>/dev/null || true' EXIT; \
    ready=0; attempt=0; \
    while [ "$attempt" -lt 60 ]; do \
      if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null; then ready=1; break; fi; \
      attempt=$((attempt + 1)); sleep 1; \
    done; \
    if [ "$ready" -ne 1 ]; then cat /tmp/ollama-build.log; exit 1; fi; \
    ollama pull nomic-embed-text; \
    actual_digest="$(curl -fsS http://127.0.0.1:11434/api/tags | python -c 'import json,sys; models=json.load(sys.stdin).get("models", []); print(next((model.get("digest", "") for model in models if model.get("name") == "nomic-embed-text:latest"), ""))')"; \
    if [ "$actual_digest" != "$OLLAMA_NOMIC_EMBEDDING_DIGEST" ]; then \
      echo "Pulled Nomic model digest does not match the index-compatible digest." >&2; exit 1; \
    fi; \
    python -c "import os; from sentence_transformers import CrossEncoder; CrossEncoder(os.environ['RERANKER_MODEL'], device='cpu')"

EXPOSE 10000

CMD ["sh", "scripts/start_render.sh"]
