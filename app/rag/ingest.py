"""把 切好的 chunk 灌入 Chroma，提供自然语言检索。

设计决策（2026-12-01 起全链路统一硅基流动）：
1. embedding 只用硅基流动 BAAI/bge-m3（1024 维，中文优化，免费额度）。
   早期本地模型（bge-small-zh-v1.5）与智谱 embedding 的实现已按决策删除，
   不是删除能力——get_provider 工厂保留，日后换服务只加一个实现。
2. 用 chunk_id (= case_id) 做 Chroma id：upsert 天然幂等，重复灌入不产生副本。
3. collection metadata 记录 embedding 模型 + 维度：换模型必须换 collection，
   不同向量空间混用会产生垃圾结果且极难排查。
4. 持久化到磁盘：data/chroma/，重启进程后检索仍可用。

运行：
  .venv/bin/python scripts/ingest_chroma.py ingest
  .venv/bin/python scripts/ingest_chroma.py query "客厅灯怎么开关"
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Protocol, runtime_checkable

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHUNKS = ROOT / "data" / "chunks" / "history_cases.jsonl"
DEFAULT_PERSIST = ROOT / "data" / "chroma"
# 独立于旧的本地 512 维 collection，防止向量空间混用
DEFAULT_COLLECTION = "history_cases_sf"
DEFAULT_MODEL = "BAAI/bge-m3"
DEFAULT_BASE_URL = "https://api.siliconflow.cn"
API_KEY_ENV = "SILICONFLOW_API_KEY"


@runtime_checkable
class EmbeddingProvider(Protocol):
    name: str
    dimension: int

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class SiliconFlowEmbeddingProvider:
    """硅基流动 embedding（OpenAI 兼容 /v1/embeddings），默认 BAAI/bge-m3。

    批量 32 条一批留余量；按 index 排序防止接口乱序（兼容接口不能盲信顺序）；
    429 或额度不足给出明确提示。维度显式声明，用于 collection 校验。
    """

    API_PATH = "/v1/embeddings"

    def __init__(self, model_name: str = DEFAULT_MODEL, dimension: int = 1024,
                 batch_size: int = 32, timeout: float = 30.0,
                 api_key_env: str = API_KEY_ENV, base_url: str = DEFAULT_BASE_URL):
        load_dotenv(ROOT / ".env")
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise ValueError(f"缺少 {api_key_env}，请在 .env 中配置硅基流动 API Key")
        self.name = model_name
        self.dimension = dimension
        self.batch_size = batch_size
        self.timeout = timeout
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        url = f"{self._base_url}{self.API_PATH}"
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        vectors: list[list[float]] = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            payload = {"model": self.name, "input": batch}
            resp = httpx.post(url, headers=headers, json=payload, timeout=self.timeout)
            if resp.status_code != 200:
                raise self._api_error(resp)
            data = resp.json().get("data", [])
            # 按 index 排序，防止接口返回乱序
            vectors.extend(item["embedding"] for item in sorted(data, key=lambda x: x.get("index", 0)))

        if len(vectors) != len(texts):
            raise RuntimeError(f"embedding 返回数量不匹配：输入 {len(texts)}，返回 {len(vectors)}")
        return vectors

    @staticmethod
    def _api_error(resp: httpx.Response) -> RuntimeError:
        try:
            err = resp.json().get("error", {})
            code, msg = err.get("code", ""), err.get("message", "")
        except Exception:
            code, msg = "", resp.text[:200]
        hint = ""
        if resp.status_code == 429:
            hint = "（硅基流动限流或额度不足，请检查控制台）"
        return RuntimeError(f"硅基流动 embedding 调用失败：HTTP {resp.status_code} code={code} message={msg}{hint}")


def get_provider(name: str = DEFAULT_MODEL, **kwargs) -> EmbeddingProvider:
    """工厂：目前只有硅基流动实现。换服务时在这里加分支，主链路不动。"""
    if name.startswith("siliconflow:"):
        name = name.split(":", 1)[1]
    if name == DEFAULT_MODEL or name.startswith("BAAI/") or name.startswith("openai-compatible:"):
        if name.startswith("openai-compatible:"):
            name = name.split(":", 1)[1]
        return SiliconFlowEmbeddingProvider(name, **kwargs)
    raise ValueError(f"未知 embedding provider：{name}（当前仅支持硅基流动，如 {DEFAULT_MODEL}）")


def load_chunks(path: Path = DEFAULT_CHUNKS) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def get_collection(
    provider: EmbeddingProvider,
    persist_dir: Path = DEFAULT_PERSIST,
    collection_name: str = DEFAULT_COLLECTION,
):
    """拿到（或创建）Chroma collection。metadata 记录模型+维度，防止向量空间混用。"""
    import chromadb

    client = chromadb.PersistentClient(path=str(persist_dir))
    meta = {"hnsw:space": "cosine", "embedding_model": provider.name,
            "embedding_dimension": provider.dimension}
    return client.get_or_create_collection(name=collection_name, metadata=meta)


def ingest(
    provider: EmbeddingProvider,
    chunks: list[dict] | None = None,
    persist_dir: Path = DEFAULT_PERSIST,
    collection_name: str = DEFAULT_COLLECTION,
) -> dict:
    """增量灌入：用 chunk_id 做 id，upsert 语义——重跑覆盖同 ID，不产生副本。"""
    chunks = chunks if chunks is not None else load_chunks()
    collection = get_collection(provider, persist_dir, collection_name)

    stored_model = (collection.metadata or {}).get("embedding_model")
    stored_dim = (collection.metadata or {}).get("embedding_dimension")
    if stored_model and stored_model != provider.name:
        raise ValueError(
            f"collection 用 {stored_model} 建的，当前 provider 是 {provider.name}。"
            "向量空间不同不能混用，请换 collection_name 或删掉 data/chroma 重建。"
        )
    if stored_dim and stored_dim != provider.dimension:
        raise ValueError(
            f"collection 维度 {stored_dim}，当前 provider 维度 {provider.dimension}。"
            "请换 collection_name 或重建。"
        )

    texts = [c["text"] for c in chunks]
    ids = [c["chunk_id"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    vectors = provider.embed(texts)

    collection.upsert(ids=ids, embeddings=vectors, metadatas=metadatas, documents=texts)

    return {
        "collection": collection_name,
        "provider": provider.name,
        "dimension": provider.dimension,
        "upserted": len(chunks),
        "total_in_collection": collection.count(),
        "persist_dir": str(persist_dir),
    }


def query(
    text: str,
    provider: EmbeddingProvider,
    top_k: int = 5,
    persist_dir: Path = DEFAULT_PERSIST,
    collection_name: str = DEFAULT_COLLECTION,
) -> dict:
    """自然语言检索 top-k 相似用例。返回 id/距离/文本/metadata。"""
    collection = get_collection(provider, persist_dir, collection_name)
    if collection.count() == 0:
        return {"query": text, "results": [], "warning": "collection 为空，请先 ingest"}

    vector = provider.embed([text])[0]
    raw = collection.query(
        query_embeddings=[vector],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    results = []
    for i, chunk_id in enumerate(raw["ids"][0]):
        results.append({
            "chunk_id": chunk_id,
            "distance": round(raw["distances"][0][i], 4),
            "metadata": raw["metadatas"][0][i],
            "text": raw["documents"][0][i],
        })
    return {"query": text, "top_k": top_k, "results": results}
