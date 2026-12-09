# syntax=docker/dockerfile:1
# 多阶段构建：Node 构建前端静态资源，Python 精简运行时承载 API。

# ---------- Stage 1: 前端构建 ----------
FROM node:20-alpine AS frontend
WORKDIR /build
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

# ---------- Stage 2: Python 依赖 ----------
FROM python:3.13-slim AS deps
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /opt/tcgen
COPY requirements.runtime.txt ./
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir -r requirements.runtime.txt

# ---------- Stage 3: API 运行镜像 ----------
FROM python:3.13-slim AS api
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/tcgen \
    HOST=0.0.0.0 PORT=8000
WORKDIR /opt/tcgen
COPY --from=deps /usr/local/lib/python3.13/site-packages /usr/local/lib/python3.13/site-packages
COPY --from=deps /usr/local/bin /usr/local/bin
COPY --from=deps /etc/ssl/certs /etc/ssl/certs
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd -r tcgen && useradd -r -g tcgen -d /opt/tcgen -s /usr/sbin/nologin tcgen
COPY app/ ./app/
COPY data/ ./data/
COPY eval/ ./eval/
COPY scripts/ingest_chroma.py scripts/langfuse_canary.py ./scripts/
COPY deploy/entrypoint.sh ./entrypoint.sh
COPY --from=frontend /build/dist ./web/dist
RUN mkdir -p logs/traces data/chroma data/sessions data/drafts \
 && chown -R tcgen:tcgen /opt/tcgen
USER tcgen
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/health >/dev/null || exit 1
ENTRYPOINT ["sh", "/opt/tcgen/entrypoint.sh"]

# ---------- Stage 4: 网关镜像 ----------
FROM nginx:1.27-alpine AS gateway
COPY deploy/nginx.container.conf /etc/nginx/nginx.conf
COPY --from=frontend /build/dist /usr/share/nginx/html
EXPOSE 80
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
  CMD wget -qO- http://127.0.0.1/health >/dev/null 2>&1 || exit 1
