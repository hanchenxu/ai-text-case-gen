"""硅基流动 Rerank API：对粗检结果做精排。

定位：混合检索（8.1）是"粗排"（recall 优先），rerank 是"精排"（precision 优先）。
典型用法：粗检 top-10 → rerank(query, 10 条 text) → 取 top-3 喂给 Agent。

设计决策（2026-12-01 起全链路统一硅基流动）：
1. 与 EmbeddingProvider 同构：RerankProvider 协议 + SiliconFlowRerankProvider 实现。
   早期智谱/本地实现已按决策删除，换服务时只加一个实现、主链路不动。
2. 复用 .env 的 SILICONFLOW_API_KEY，不引入新配置项。
3. rerank_documents() 直接吃 query() 的结果格式，保留 metadata/chunk_id，
   精排后不用重新查库——这是最贴合本项目的接入方式。

运行：
  .venv/bin/python scripts/ingest_chroma.py（配套精排示例）
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol, runtime_checkable

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"
API_KEY_ENV = "SILICONFLOW_API_KEY"


@runtime_checkable
class RerankProvider(Protocol):
    name: str

    def rerank(self, query: str, documents: list[str], top_n: int = 0) -> list[dict]:
        ...


class SiliconFlowRerankProvider:
    """硅基流动 rerank（/v1/rerank，默认 BAAI/bge-reranker-v2-m3 免费）。

    documents 最多 128 条、单条最长 4096 字符，本地截断防护避免 413 或静默丢数据。
    top_n=0 表示返回全部。接口返回的 score 显式再排一次，不盲信接口顺序。
    """

    API_PATH = "/v1/rerank"
    MAX_DOCS = 128
    MAX_CHARS = 4096

    def __init__(self, model_name: str = DEFAULT_MODEL, timeout: float = 30.0,
                 api_key_env: str = API_KEY_ENV,
                 base_url: str = "https://api.siliconflow.cn"):
        load_dotenv(ROOT / ".env")
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise ValueError(f"缺少 {api_key_env}，请在 .env 中配置硅基流动 API Key")
        self.name = model_name
        self.timeout = timeout
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")

    def rerank(self, query: str, documents: list[str], top_n: int = 0) -> list[dict]:
        if not documents:
            return []
        if len(documents) > self.MAX_DOCS:
            raise ValueError(f"rerank 最多 {self.MAX_DOCS} 条文档，当前 {len(documents)} 条")
        safe_docs = [d[:self.MAX_CHARS] for d in documents]
        safe_query = query[:self.MAX_CHARS]

        payload = {
            "model": self.name,
            "query": safe_query,
            "documents": safe_docs,
            "top_n": top_n,
            "return_documents": False,
        }
        try:
            resp = httpx.post(
                f"{self._base_url}{self.API_PATH}",
                headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=self.timeout,
            )
        except httpx.HTTPError as exc:
            raise RuntimeError(f"硅基流动 rerank 网络错误：{type(exc).__name__} {exc}") from exc
        if resp.status_code != 200:
            raise self._api_error(resp)

        results = resp.json().get("results", [])
        ranked = [
            {"index": item["index"], "score": round(item["relevance_score"], 6)}
            for item in sorted(results, key=lambda x: x.get("relevance_score", 0), reverse=True)
        ]
        return ranked[:top_n] if top_n > 0 else ranked

    @staticmethod
    def _api_error(resp: httpx.Response) -> RuntimeError:
        try:
            err = resp.json().get("error", {})
            code, msg = err.get("code", ""), err.get("message", "")
        except Exception:
            code, msg = "", resp.text[:200]
        hint = "（硅基流动限流或额度不足，请检查控制台）" if resp.status_code == 429 else ""
        return RuntimeError(f"硅基流动 rerank 调用失败：HTTP {resp.status_code} code={code} message={msg}{hint}")


def get_reranker(name: str = DEFAULT_MODEL, **kwargs) -> RerankProvider:
    """工厂：目前只有硅基流动实现。换服务时在这里加分支，主链路不动。"""
    if name.startswith("siliconflow:"):
        name = name.split(":", 1)[1]
    if name == DEFAULT_MODEL or name.startswith("BAAI/"):
        return SiliconFlowRerankProvider(name, **kwargs)
    raise ValueError(f"未知 rerank provider：{name}（当前仅支持硅基流动，如 {DEFAULT_MODEL}）")


def rerank_documents(
    query: str,
    results: list[dict],
    provider: RerankProvider | None = None,
    top_n: int = 5,
) -> list[dict]:
    """把 ingest.query() 的结果（含 chunk_id/metadata/text）按 rerank 分数重排。

    输入结果里必须有 text 字段（query() 默认 include documents，一定有）。
    返回项 = 原结果 + score + rerank_rank；原 distance 保留供对比。
    """
    if not results:
        return []
    provider = provider or get_reranker()
    ranked = provider.rerank(query, [r["text"] for r in results], top_n=top_n)
    out = []
    for rank, item in enumerate(ranked, 1):
        src = results[item["index"]]
        out.append({**src, "score": item["score"], "rerank_rank": rank})
    return out
