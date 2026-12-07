"""：工具层契约单测。

守住三件事：
1. Agent 侧 schema 不变（只一个必需参数 query，无 top_k）
2. RAG 结果正确映射回 case_id/title/steps/expected
3. RAG 失败退回关键词检索——返回真实用例，不是空列表
"""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from app.rag.search import SearchResult
from app.tools.history import (
    CORPUS_PATH,
    SEARCH_HISTORY_CASES_TOOL,
    search_history_cases,
)


def _case(cid):
    cases = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))["cases"]
    return next(c for c in cases if c["case_id"] == cid)


class TestToolContract(unittest.TestCase):
    def test_schema_unchanged(self):
        fn = SEARCH_HISTORY_CASES_TOOL["function"]
        self.assertEqual(fn["name"], "search_history_cases")
        params = fn["parameters"]
        self.assertEqual(params["required"], ["query"])
        self.assertEqual(list(params["properties"].keys()), ["query"])


class TestRagPath(unittest.TestCase):
    def test_rag_hits_mapped_to_tool_shape(self):
        expected = _case("HC-010")
        hits = [{"chunk_id": "HC-010", "text": "占位", "metadata": {}}]
        with patch("app.tools.history.rag_search", return_value=SearchResult(hits=hits)) as mock:
            out = search_history_cases("开合度越界拒绝")
        mock.assert_called_once()
        self.assertEqual(len(out), 1)
        self.assertEqual(set(out[0].keys()), {"case_id", "title", "steps", "expected"})
        self.assertEqual(out[0]["case_id"], "HC-010")
        self.assertEqual(out[0]["title"], expected["title"])
        self.assertEqual(out[0]["steps"], expected["steps"])
        self.assertEqual(out[0]["expected"], expected["expected"])

    def test_top3_limit(self):
        hits = [{"chunk_id": cid, "text": "", "metadata": {}}
                for cid in ("HC-001", "HC-002", "HC-003", "HC-004")]
        with patch("app.tools.history.rag_search", return_value=SearchResult(hits=hits)):
            out = search_history_cases("客厅灯")
        self.assertEqual(len(out), 3)  # 工具契约固定 top-3，不随生产管线配置漂移

    def test_unknown_chunk_falls_back_to_text(self):
        hits = [{"chunk_id": "HC-001+3", "text": "[HC-001] 客厅灯开关\n第二条", "metadata": {}}]
        with patch("app.tools.history.rag_search", return_value=SearchResult(hits=hits)):
            out = search_history_cases("客厅灯")
        self.assertEqual(out[0]["case_id"], "HC-001+3")
        self.assertEqual(out[0]["title"], "[HC-001] 客厅灯开关")
        self.assertEqual(out[0]["steps"], [])


class TestFallback(unittest.TestCase):
    def test_rag_exception_falls_back_to_keyword(self):
        with patch("app.tools.history.rag_search", side_effect=RuntimeError("硅基流动 429")):
            out = search_history_cases("空调温度边界")
        self.assertTrue(out)  # 关键：不是空列表
        self.assertTrue(all(c["case_id"].startswith("HC-") for c in out))
        self.assertTrue(any("空调" in c["title"] or "温度" in c["title"] for c in out))

    def test_rag_empty_hits_falls_back_to_keyword(self):
        with patch("app.tools.history.rag_search", return_value=SearchResult(hits=[])):
            out = search_history_cases("窗帘开合度")
        self.assertTrue(out)

    def test_empty_query_skips_rag(self):
        with patch("app.tools.history.rag_search") as mock:
            out = search_history_cases("   ")
        self.assertEqual(out, [])
        mock.assert_not_called()

    def test_non_string_query_skips_rag(self):
        with patch("app.tools.history.rag_search") as mock:
            out = search_history_cases(None)
        self.assertEqual(out, [])
        mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
