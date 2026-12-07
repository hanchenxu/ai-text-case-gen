"""生产检索管线（）：向量召回 → BM25 融合 → rerank 精排 → top-k。

与 8.x 验收脚本的分工：
  早期评测脚本显式组装每一步，用于对比策略、产出可复现报告；
  本模块是生产链路，固定已验证的最佳策略（混合粗检 + 可开关 rerank），
  对外只暴露 rag_search()——调用方不需要知道内部有几路、谁先谁后。

降级设计（测试开发视角：每个外部依赖都必须有失败路径）：
  1. rerank 异常/超时 → 退回混合粗检结果，记 warning，不中断主链路；
  2. 向量检索异常 → 向上抛，由工具层 fallback 到关键词检索（见 history.py）；
  3. collection 为空或向量结果为空 → BM25 单路仍可工作，不视为错误。

可观测性：SearchResult 带 rerank_applied/rerank_degraded/vector_count，
让"这次检索到底走了哪条路"可断言，而不是靠日志猜。
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.rag.hybrid import BM25, hybrid_search
from app.rag.ingest import (
    DEFAULT_CHUNKS,
    DEFAULT_COLLECTION,
    DEFAULT_PERSIST,
    get_provider,
    load_chunks,
    query as vector_query,
)
from app.rag.rerank import get_reranker, rerank_documents

logger = logging.getLogger(__name__)

ENV_USE_RERANK = "USE_RERANK"
ENV_RERANK_TIMEOUT = "RERANK_TIMEOUT"
ENV_VECTOR_POOL = "RAG_VECTOR_POOL"

DEFAULT_TOP_K = 3
DEFAULT_POOL = 10
DEFAULT_RERANK_TIMEOUT = 5.0  # 工具同步调用，5s 够了；30s 会把 Agent 卡住


@dataclass
class SearchResult:
    """检索结果 + 链路元数据。hits 结构与 ingest.query() 的 result 一致。"""

    hits: list[dict]
    rerank_applied: bool = False
    rerank_degraded: bool = False
    vector_count: int = 0
    strategy: str = "hybrid"


@lru_cache(maxsize=1)
def _bm25_index(chunks_path: Path = DEFAULT_CHUNKS):
    """chunk 文件是离线产物，进程内缓存索引；更新 chunk 后需重启进程。"""
    chunks = load_chunks(chunks_path)
    return chunks, BM25().fit(chunks)


def _env_bool(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


def _env_number(name: str, default, cast):
    """未设置/空串 → 默认值（静默）；有值但非法 → 默认值 + 警告。

    坑：os.getenv(name, "") 在变量未设置时返回空串，float("") 会抛 ValueError，
    若不加区分就会每次调用刷一条假警告，把真正的配置错误淹没在噪音里。
    """
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return cast(raw)
    except (TypeError, ValueError):
        logger.warning("[rag] 环境变量 %s 非法（%r），使用默认值 %s", name, raw, default)
        return default


def _env_float(name: str, default: float) -> float:
    return _env_number(name, default, float)


def _env_int(name: str, default: int) -> int:
    return _env_number(name, default, int)


def rag_search(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    *,
    provider: Any | None = None,
    reranker: Any | None = None,
    use_rerank: bool | None = None,
    chunks_path: Path = DEFAULT_CHUNKS,
    persist_dir: Path = DEFAULT_PERSIST,
    collection_name: str = DEFAULT_COLLECTION,
) -> SearchResult:
    """检索 top-k 历史用例。provider/reranker 可注入，便于单测与换服务。

    use_rerank=None 时读环境变量 USE_RERANK（默认开）；显式传值优先于环境变量。
    """
    chunks, index = _bm25_index(chunks_path)
    text_by_id = {c["chunk_id"]: c["text"] for c in chunks}
    meta_by_id = {c["chunk_id"]: c["metadata"] for c in chunks}

    provider = provider if provider is not None else get_provider()
    pool = max(_env_int(ENV_VECTOR_POOL, DEFAULT_POOL), top_k, 2)

    # 向量路异常直接向上抛：工具层有关键词 fallback，不在这里吞掉。
    # 吞掉会让调用方误以为"检索成功但无结果"，排障时看不到根因。
    vec = vector_query(
        query, provider, top_k=pool,
        persist_dir=persist_dir, collection_name=collection_name,
    )["results"]
    coarse = hybrid_search(query, vec, index, text_by_id, meta_by_id, top_k=pool)
    hits = coarse[:top_k]

    enabled = _env_bool(ENV_USE_RERANK) if use_rerank is None else use_rerank
    if not enabled or not coarse:
        return SearchResult(hits=hits, vector_count=len(vec), strategy="hybrid")

    try:
        ranker = reranker if reranker is not None else get_reranker(
            timeout=_env_float(ENV_RERANK_TIMEOUT, DEFAULT_RERANK_TIMEOUT)
        )
        refined = rerank_documents(query, coarse, provider=ranker, top_n=top_k)
        if not refined:
            logger.warning("[rag] rerank 返回空结果，沿用混合检索")
            return SearchResult(hits=hits, vector_count=len(vec), strategy="hybrid")
        return SearchResult(
            hits=refined, rerank_applied=True,
            vector_count=len(vec), strategy="hybrid+rerank",
        )
    except Exception as exc:
        # rerank 是精度增强，不是主链路：失败就退回粗检，只记日志不中断。
        logger.warning(
            "[rag] rerank 失败，降级为混合检索：%s: %s",
            type(exc).__name__, exc,
        )
        return SearchResult(
            hits=hits, rerank_degraded=True,
            vector_count=len(vec), strategy="hybrid",
        )
