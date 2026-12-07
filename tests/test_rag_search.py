"""：生产检索管线单测。

重点不是"检索准不准"（那是 检索评测集的事），而是**链路行为可断言**：
- rerank 开关（显式参数 / 环境变量）真的生效
- rerank 失败退回混合结果，不中断
- 向量失败向上抛给工具层，不在这里吞掉
- 每次检索走了哪条路可从 SearchResult 读出
"""
import os
import unittest
from unittest.mock import MagicMock, patch

from app.rag.search import SearchResult, rag_search


def _vec_results(ids):
    return [
        {"chunk_id": cid, "distance": round(i * 0.01, 4),
         "metadata": {}, "text": f"[{cid}] 用例文本"}
        for i, cid in enumerate(ids)
    ]


class TestRagSearch(unittest.TestCase):
    def setUp(self):
        self.provider = MagicMock(name="provider")
        self.ranker = MagicMock(name="ranker")
        self.ids = ["HC-001", "HC-002", "HC-003", "HC-009", "HC-010"]
        self.vp = patch("app.rag.search.get_provider", return_value=self.provider)
        self.vq = patch("app.rag.search.vector_query", return_value={"results": _vec_results(self.ids)})
        self.gr = patch("app.rag.search.get_reranker", return_value=self.ranker)
        self.rd = patch("app.rag.search.rerank_documents")
        self.vp.start(); self.vq.start()
        self.mock_gr = self.gr.start()
        self.mock_rd = self.rd.start()
        self.addCleanup(self.vp.stop); self.addCleanup(self.vq.stop)
        self.addCleanup(self.gr.stop); self.addCleanup(self.rd.stop)

    def test_rerank_applied_by_default(self):
        self.mock_rd.return_value = [
            {**r, "score": 0.9 - i * 0.1, "rerank_rank": i + 1}
            for i, r in enumerate(_vec_results(["HC-010", "HC-009", "HC-001"]))
        ]
        result = rag_search("开合度越界", top_k=3)
        self.assertEqual(result.hits[0]["chunk_id"], "HC-010")
        self.assertTrue(result.rerank_applied)
        self.assertFalse(result.rerank_degraded)
        self.assertEqual(result.strategy, "hybrid+rerank")
        self.mock_rd.assert_called_once()

    def test_rerank_off_by_argument(self):
        result = rag_search("客厅灯", top_k=3, use_rerank=False)
        self.assertFalse(result.rerank_applied)
        self.assertEqual(result.strategy, "hybrid")
        self.mock_rd.assert_not_called()
        self.assertEqual(len(result.hits), 3)

    def test_rerank_off_by_env(self):
        with patch.dict(os.environ, {"USE_RERANK": "false"}):
            result = rag_search("客厅灯", top_k=3)
        self.assertFalse(result.rerank_applied)
        self.mock_rd.assert_not_called()

    def test_explicit_arg_overrides_env(self):
        with patch.dict(os.environ, {"USE_RERANK": "false"}):
            self.mock_rd.return_value = _vec_results(["HC-002"])
            result = rag_search("客厅灯", top_k=1, use_rerank=True)
        self.assertTrue(result.rerank_applied)

    def test_rerank_failure_degrades_to_hybrid(self):
        self.mock_rd.side_effect = RuntimeError("429 限流")
        result = rag_search("客厅灯", top_k=3)
        self.assertFalse(result.rerank_applied)
        self.assertTrue(result.rerank_degraded)
        self.assertEqual(result.strategy, "hybrid")
        self.assertEqual(len(result.hits), 3)  # 仍有结果，不中断

    def test_rerank_empty_result_degrades_without_flag(self):
        self.mock_rd.return_value = []
        result = rag_search("客厅灯", top_k=3)
        self.assertEqual(result.strategy, "hybrid")
        self.assertEqual(len(result.hits), 3)

    def test_vector_failure_propagates(self):
        """向量是主链路：失败必须向上抛，由工具层 fallback，不能伪装成空结果。"""
        self.vq.stop()
        with patch("app.rag.search.vector_query", side_effect=RuntimeError("连接失败")):
            with self.assertRaises(RuntimeError):
                rag_search("客厅灯")
        self.vq.start()

    def test_timeout_env_passed_to_reranker(self):
        with patch.dict(os.environ, {"RERANK_TIMEOUT": "2.5"}):
            self.mock_rd.return_value = _vec_results(["HC-001"])
            rag_search("客厅灯", top_k=1)
        self.assertEqual(self.mock_gr.call_args.kwargs["timeout"], 2.5)

    def test_unset_env_does_not_warn(self):
        """未设置的变量不能刷假警告，否则真正的配置错误会被噪音淹没。"""
        clean = {k: v for k, v in os.environ.items()
                 if k not in ("RERANK_TIMEOUT", "RAG_VECTOR_POOL", "USE_RERANK")}
        with patch.dict(os.environ, clean, clear=True), \
             patch("app.rag.search.logger.warning") as warn:
            self.mock_rd.return_value = _vec_results(["HC-001"])
            rag_search("客厅灯", top_k=1)
        warn.assert_not_called()

    def test_invalid_timeout_env_uses_default(self):
        with patch.dict(os.environ, {"RERANK_TIMEOUT": "abc"}):
            self.mock_rd.return_value = _vec_results(["HC-001"])
            rag_search("客厅灯", top_k=1)
        self.assertEqual(self.mock_gr.call_args.kwargs["timeout"], 5.0)

    def test_injected_reranker_skips_factory(self):
        custom = MagicMock(name="custom")
        self.mock_rd.return_value = _vec_results(["HC-001"])
        rag_search("客厅灯", top_k=1, reranker=custom)
        self.mock_gr.assert_not_called()
        self.mock_rd.assert_called_once()
        self.assertIs(self.mock_rd.call_args.kwargs["provider"], custom)


if __name__ == "__main__":
    unittest.main()
