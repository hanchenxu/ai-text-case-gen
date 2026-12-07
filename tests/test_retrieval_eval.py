"""评测集自身的健全性单测：防止改 query/标注时破坏覆盖率和结构。

没有这类测试，评测集本身就是"没人测的测试"——改坏了指标会静默失真。
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestRetrievalCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((ROOT / "eval" / "retrieval_cases.json").read_text(encoding="utf-8"))
        cls.cases = cls.data["cases"]
        cls.corpus = {
            c["case_id"] for c in
            json.loads((ROOT / "data" / "corpus" / "history_cases.json").read_text(encoding="utf-8"))["cases"]
        }

    def test_case_count(self):
        self.assertEqual(len(self.cases), 20)

    def test_unique_ids_and_queries(self):
        self.assertEqual(len({c["id"] for c in self.cases}), 20)
        self.assertEqual(len({c["query"] for c in self.cases}), 20)

    def test_relevant_ids_exist_in_corpus(self):
        for c in self.cases:
            with self.subTest(case=c["id"]):
                self.assertTrue(c["relevant_ids"])
                for cid in c["relevant_ids"]:
                    self.assertIn(cid, self.corpus, f"{c['id']} 引用了不存在的用例 {cid}")

    def test_full_corpus_coverage(self):
        covered = {cid for c in self.cases for cid in c["relevant_ids"]}
        self.assertEqual(covered, self.corpus, f"未覆盖用例：{self.corpus - covered}")

    def test_independent_from_tuning_queries(self):
        tuning = {
            "客厅的灯怎么开关", "设备离线时控制失败会怎样", "调暗一点这类语音相对调节",
            "越权控制邻居家的设备", "开合度设置超过100会怎样",
        }
        overlap = {c["query"] for c in self.cases} & tuning
        self.assertFalse(overlap, f"评测集不得与调参 query 重复：{overlap}")

    def test_valid_intent_labels(self):
        valid = set(self.data["meta"]["intent_labels"])
        for c in self.cases:
            with self.subTest(case=c["id"]):
                self.assertIn(c["intent"], valid)

    def test_r10_no_boundary_hint(self):
        """R-10 刻意不含边界词，用于检验 expand_query 不误触发。改动四处都要同步。"""
        r10 = next(c for c in self.cases if c["id"] == "R-10")
        self.assertNotIn("超过", r10["query"])
        self.assertNotIn("越界", r10["query"])
        self.assertEqual(r10["relevant_ids"], ["HC-010"])


if __name__ == "__main__":
    unittest.main()
