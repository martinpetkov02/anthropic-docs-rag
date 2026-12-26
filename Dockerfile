# Stage 1: Build static React SPA (Node is excluded from the final Python runtime image).
FROM docker.io/library/node:24-slim AS frontend
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Runtime image (portable-attributed-v1 default; attributed-flow-v1 via RAG_ANSWER_POLICY=attributed). Secrets supplied at runtime only.
FROM docker.io/library/python:3.13.2-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv \
    HF_HOME=/opt/hf PATH=/opt/venv/bin:$PATH

COPY --from=ghcr.io/astral-sh/uv:0.11.15 /uv /usr/local/bin/uv
WORKDIR /srv

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY app ./app
COPY scripts ./scripts
COPY deploy ./deploy
COPY --from=frontend /ui/dist ./frontend/dist
RUN uv sync --frozen --no-dev && rm -f /usr/local/bin/uv

# Open-weight embedder & reranker weights pinned to the exact benchmark revisions; runtime is offline afterwards.
ARG EMBEDDER_REVISION=f9b9dc8d367d443f2479d27aa5d8d2850c0774ee
ARG RERANKER_REVISION=953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('microsoft/harrier-oss-v1-0.6b', revision='${EMBEDDER_REVISION}', allow_patterns=['*.json','*.safetensors','*.model','*.txt','*.jinja','1_Pooling/*']); snapshot_download('BAAI/bge-reranker-v2-m3', revision='${RERANKER_REVISION}', allow_patterns=['*.json','*.safetensors','*.model'])"
RUN mkdir -p /opt/hf/hub/models--microsoft--harrier-oss-v1-0.6b/refs /opt/hf/hub/models--BAAI--bge-reranker-v2-m3/refs \
    && printf '%s' "${EMBEDDER_REVISION}" > /opt/hf/hub/models--microsoft--harrier-oss-v1-0.6b/refs/main \
    && printf '%s' "${RERANKER_REVISION}" > /opt/hf/hub/models--BAAI--bge-reranker-v2-m3/refs/main
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

RUN useradd --create-home --uid 10001 app && chmod -R a+rX /srv /opt/hf
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)"]
ENTRYPOINT ["/srv/deploy/entrypoint.sh"]
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
