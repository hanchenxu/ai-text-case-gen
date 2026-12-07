"""混合检索单测：验证 BM25 / query 扩展 / RRF 的关键分支。
运行：.venv/bin/python -m unittest tests.test_hybrid -v
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag.hybrid import (  # noqa: E402
    BM25, expand_query, reciprocal_rank_fusion, tokenize,
)


def chunk(cid: str, text: str) -> dict:
    return {"chunk_id": cid, "text": text, "metadata": {"case_id": cid}}


class TestTokenize(unittest.TestCase):
    def test_chinese_bigrams_and_numbers(self):
        toks = tokenize("开合度设置超过100")
        self.assertIn("开合", toks)
        self.assertIn("超过", toks)
        self.assertIn("100", toks)

    def test_keeps_frequency(self):
        toks = tokenize("越界 越界")
        self.assertEqual(toks.count("越界"), 2)


class TestExpandQuery(unittest.TestCase):
    def test_boundary_hint_expands(self):
        expanded, hits = expand_query("开合度设置超过100会怎样")
        self.assertIn("越界", expanded)
        self.assertEqual(hits, ["超过"])

    def test_normal_query_unchanged(self):
        expanded, hits = expand_query("客厅的灯怎么开关")
        self.assertEqual(expanded, "客厅的灯怎么开关")
        self.assertEqual(hits, [])


class TestBM25(unittest.TestCase):
    def setUp(self):
        self.index = BM25().fit([
            chunk("HC-009", "验证窗帘开合度0-100设置 设置开合度60%"),
            chunk("HC-010", "验证窗帘开合度越界输入被拒绝 拒绝执行 提示合法范围 边界 异常"),
        ])

    def test_ranks_relevant_doc_first(self):
        results = self.index.search("越界拒绝", top_k=2)
        self.assertEqual(results[0][0], "HC-010")

    def test_no_match_returns_empty(self):
        self.assertEqual(self.index.search("外星飞船控制", top_k=2), [])


class TestRRF(unittest.TestCase):
    def test_equal_weights_is_deterministic(self):
        a = reciprocal_rank_fusion([["A", "B"], ["B", "A"]])
        b = reciprocal_rank_fusion([["B", "A"], ["A", "B"]])
        self.assertEqual(a, b)  # 同分按 chunk_id 兜底，不受插入顺序影响
        self.assertEqual(a[0][1], a[1][1])

    def test_weight_breaks_tie(self):
        fused = reciprocal_rank_fusion([["A", "B"], ["B", "A"]], weights=[1.0, 2.0])
        self.assertEqual(fused[0][0], "B")  # 第二路加权后 B 胜出


if __name__ == "__main__":
    unittest.main(verbosity=2)
