#!/bin/sh
# 容器入口：首次启动时灌入 Chroma 基线语料，失败不阻断启动（检索会降级为关键词）。
set -u

CHROMA_DB="/opt/tcgen/data/chroma/chroma.sqlite3"
mkdir -p /opt/tcgen/logs/traces /opt/tcgen/data/chroma \
         /opt/tcgen/data/sessions /opt/tcgen/data/drafts

if [ ! -f "$CHROMA_DB" ]; then
    echo "[entrypoint] 向量库为空，尝试灌入基线语料..."
    if python scripts/ingest_chroma.py ingest >/tmp/ingest.log 2>&1; then
        echo "[entrypoint] 向量库灌入完成"
    else
        echo "[entrypoint] 向量库灌入失败，RAG 将降级为关键词检索；日志："
        tail -20 /tmp/ingest.log
    fi
else
    echo "[entrypoint] 向量库已存在，跳过灌入"
fi

exec python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 \
    --workers 1 --proxy-headers
