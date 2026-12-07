"""硅基流动 embedding / rerank 的 mock 单测（不依赖真实 key/额度）。

覆盖：请求体构造、批量切分、乱序复位、429 提示、维度校验、截断防护、
结果回填、工厂路由。全链路只保留硅基流动实现后的唯一 rag 单测文件。
运行：.venv/bin/python -m unittest tests.test_siliconflow_rag -v
"""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag.ingest import (  # noqa: E402
    EmbeddingProvider, SiliconFlowEmbeddingProvider, get_provider,
)
from app.rag.rerank import (  # noqa: E402
    RerankProvider, SiliconFlowRerankProvider, get_reranker, rerank_documents,
)


def fake_response(status: int, payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = payload
    resp.text = json.dumps(payload, ensure_ascii=False)
    return resp


def embedding_payload(vectors: list[list[float]], reverse: bool = False) -> dict:
    items = [{"index": i, "embedding": v} for i, v in enumerate(vectors)]
    if reverse:
        items = list(reversed(items))
    return {"model": "BAAI/bge-m3", "data": items}


class TestSiliconFlowEmbedding(unittest.TestCase):
    def test_protocol_and_factory(self):
        with patch.dict("os.environ", {"SILICONFLOW_API_KEY": "test-key"}):
            provider = get_provider("BAAI/bge-m3")
        self.assertIsInstance(provider, SiliconFlowEmbeddingProvider)
        self.assertIsInstance(provider, EmbeddingProvider)
        self.assertEqual(provider.dimension, 1024)

    def test_request_payload_and_path(self):
        with patch.dict("os.environ", {"SILICONFLOW_API_KEY": "test-key"}):
            provider = get_provider()
        with patch("app.rag.ingest.httpx.post", return_value=fake_response(
                200, embedding_payload([[0.1, 0.2], [0.3, 0.4]]))) as post:
            vectors = provider.embed(["文本A", "文本B"])

        self.assertEqual(vectors, [[0.1, 0.2], [0.3, 0.4]])
        args, kwargs = post.call_args
        self.assertTrue(args[0].endswith("/v1/embeddings"))
        self.assertEqual(kwargs["json"]["model"], "BAAI/bge-m3")
        self.assertEqual(kwargs["json"]["input"], ["文本A", "文本B"])
        self.assertNotIn("dimensions", kwargs["json"])  # bge-m3 不接受 dimensions
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-key")

    def test_batch_split(self):
        with patch.dict("os.environ", {"SILICONFLOW_API_KEY": "test-key"}):
            provider = get_provider(batch_size=32)
        texts = [f"文本{i}" for i in range(35)]
        with patch("app.rag.ingest.httpx.post", side_effect=[
            fake_response(200, embedding_payload([[float(i)] for i in range(32)])),
            fake_response(200, embedding_payload([[99.0] for _ in range(3)])),
        ]) as post:
            vectors = provider.embed(texts)
        self.assertEqual(post.call_count, 2)
        self.assertEqual(len(vectors), 35)
        self.assertEqual(len(post.call_args_list[0].kwargs["json"]["input"]), 32)
        self.assertEqual(len(post.call_args_list[1].kwargs["json"]["input"]), 3)

    def test_out_of_order_response_is_sorted(self):
        with patch.dict("os.environ", {"SILICONFLOW_API_KEY": "test-key"}):
            provider = get_provider()
        with patch("app.rag.ingest.httpx.post", return_value=fake_response(
                200, embedding_payload([[0.1], [0.2], [0.3]], reverse=True))):
            vectors = provider.embed(["A", "B", "C"])
        self.assertEqual(vectors, [[0.1], [0.2], [0.3]])

    def test_429_error_has_actionable_hint(self):
        with patch.dict("os.environ", {"SILICONFLOW_API_KEY": "test-key"}):
            provider = get_provider()
        with patch("app.rag.ingest.httpx.post", return_value=fake_response(
                429, {"error": {"code": "429", "message": "rate limit"}})):
            with self.assertRaises(RuntimeError) as ctx:
                provider.embed(["文本"])
        self.assertIn("硅基流动", str(ctx.exception))
        self.assertIn("429", str(ctx.exception))

    def test_empty_input_no_call(self):
        with patch.dict("os.environ", {"SILICONFLOW_API_KEY": "test-key"}):
            provider = get_provider()
        with patch("app.rag.ingest.httpx.post") as post:
            self.assertEqual(provider.embed([]), [])
            post.assert_not_called()


class TestSiliconFlowRerank(unittest.TestCase):
    def test_protocol_and_factory(self):
        with patch.dict("os.environ", {"SILICONFLOW_API_KEY": "test-key"}):
            provider = get_reranker("siliconflow:BAAI/bge-reranker-v2-m3")
        self.assertIsInstance(provider, SiliconFlowRerankProvider)
        self.assertIsInstance(provider, RerankProvider)

    def test_request_payload_and_sort(self):
        with patch.dict("os.environ", {"SILICONFLOW_API_KEY": "test-key"}):
            provider = get_reranker()
        payload = {"results": [
            {"index": 0, "relevance_score": 0.2},
            {"index": 1, "relevance_score": 0.9},
        ]}
        with patch("app.rag.rerank.httpx.post", return_value=fake_response(200, payload)) as post:
            ranked = provider.rerank("query", ["docA", "docB"], top_n=2)

        args, kwargs = post.call_args
        self.assertTrue(args[0].endswith("/v1/rerank"))
        self.assertEqual(kwargs["json"]["model"], "BAAI/bge-reranker-v2-m3")
        self.assertEqual([r["index"] for r in ranked], [1, 0])
        self.assertEqual([r["score"] for r in ranked], [0.9, 0.2])

    def test_docs_truncated_and_count_guard(self):
        with patch.dict("os.environ", {"SILICONFLOW_API_KEY": "test-key"}):
            provider = get_reranker()
        with self.assertRaises(ValueError):
            provider.rerank("q", ["doc"] * 129)
        long_doc = "字" * 5000
        payload = {"results": [{"index": 0, "relevance_score": 0.5}]}
        with patch("app.rag.rerank.httpx.post", return_value=fake_response(200, payload)) as post:
            provider.rerank("q", [long_doc])
        self.assertEqual(len(post.call_args.kwargs["json"]["documents"][0]), 4096)

    def test_429_error_has_actionable_hint(self):
        with patch.dict("os.environ", {"SILICONFLOW_API_KEY": "test-key"}):
            provider = get_reranker()
        with patch("app.rag.rerank.httpx.post", return_value=fake_response(
                429, {"error": {"code": "429", "message": "rate limit"}})):
            with self.assertRaises(RuntimeError) as ctx:
                provider.rerank("q", ["doc"])
        self.assertIn("硅基流动", str(ctx.exception))

    def test_rerank_documents_keeps_metadata(self):
        with patch.dict("os.environ", {"SILICONFLOW_API_KEY": "test-key"}):
            provider = get_reranker()
        results = [
            {"chunk_id": "HC-009", "text": "0-100 设置", "metadata": {"case_id": "HC-009"}},
            {"chunk_id": "HC-010", "text": "越界被拒绝", "metadata": {"case_id": "HC-010"}},
        ]
        payload = {"results": [
            {"index": 1, "relevance_score": 0.8},
            {"index": 0, "relevance_score": 0.1},
        ]}
        with patch("app.rag.rerank.httpx.post", return_value=fake_response(200, payload)):
            out = rerank_documents("超过100", results, provider=provider, top_n=2)
        self.assertEqual([r["chunk_id"] for r in out], ["HC-010", "HC-009"])
        self.assertEqual(out[0]["metadata"]["case_id"], "HC-010")
        self.assertEqual(out[0]["rerank_rank"], 1)

    def test_empty_results_and_unknown_provider(self):
        self.assertEqual(rerank_documents("q", []), [])
        with self.assertRaises(ValueError):
            get_reranker("unknown-model")


if __name__ == "__main__":
    unittest.main(verbosity=2)
