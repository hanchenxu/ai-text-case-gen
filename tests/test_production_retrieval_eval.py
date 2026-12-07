"""10.1 生产检索评测脚本单测：mock rag_search，验证统计口径与归因逻辑。

评测脚本本身也必须有测试——命中率口径或归因写错了，报告会静默给出假达标。
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.production_retrieval_eval import (  # noqa: E402
    SearchResult, attribute, evaluate, hit, rate, write_report,
)


def result(chunk_ids, *, rerank_applied=True, degraded=False, strategy="hybrid+rerank"):
    return SearchResult(
        hits=[{"chunk_id": cid, "text": "", "metadata": {}} for cid in chunk_ids],
        rerank_applied=rerank_applied,
        rerank_degraded=degraded,
        strategy=strategy,
    )


def case(cid, query, relevant, intent="normal"):
    return {"id": cid, "query": query, "relevant_ids": relevant,
            "intent": intent, "module": "灯光"}


class TestHelpers(unittest.TestCase):
    def test_hit_and_rate(self):
        self.assertTrue(hit(["a", "b"], {"b"}))
        self.assertFalse(hit(["a", "b"], {"c"}))
        self.assertEqual(rate([True, False, True]), 0.6667)
        self.assertEqual(rate([]), 0.0)


class TestAttribution(unittest.TestCase):
    def _rec(self, **kw):
        base = dict(
            hit3=True, relevant_ids=["HC-001"], prod_top10=[],
            coarse_top3=[], coarse_top10=[], rerank_degraded=False,
        )
        base.update(kw)
        return base

    def test_hit(self):
        self.assertEqual(attribute(self._rec()), "命中")

    def test_degraded(self):
        self.assertIn("降级", attribute(self._rec(hit3=False, rerank_degraded=True)))

    def test_rerank_demoted(self):
        # 粗检 top3 命中，rerank 后不中 → 精排挤掉
        r = self._rec(hit3=False, coarse_top3=["HC-001"])
        self.assertIn("精排挤掉", attribute(r))

    def test_rank_too_low(self):
        r = self._rec(hit3=False, coarse_top3=["X", "Y", "Z"], coarse_top10=["X", "HC-001"])
        self.assertIn("排序靠后", attribute(r))

    def test_recall_failed(self):
        r = self._rec(hit3=False, coarse_top10=["X"], prod_top10=["Y"])
        self.assertIn("召回失败", attribute(r))

    def test_rerank_rescued_in_top10(self):
        r = self._rec(hit3=False, coarse_top3=["X"], coarse_top10=["X"], prod_top10=["HC-001"])
        self.assertIn("top10 有", attribute(r))


class TestEvaluate(unittest.TestCase):
    def test_perfect_run(self):
        cases = [case("R-01", "q1", ["HC-001"]), case("R-02", "q2", ["HC-002"], "boundary")]
        fn = lambda q, top_k=10, use_rerank=True: result(["HC-001" if q == "q1" else "HC-002"])
        recs, s = evaluate(cases, fn)
        self.assertEqual(s["hit@3"], 1.0)
        self.assertEqual(s["hit@1"], 1.0)
        self.assertEqual(s["coarse_hit@3"], 1.0)
        self.assertTrue(s["pass_target"])
        self.assertEqual(s["rerank_applied_n"], 2)
        self.assertEqual(s["rerank_degraded_n"], 0)
        self.assertEqual(s["strategies"], {"hybrid+rerank": 2})
        self.assertEqual(s["hit@3_by_intent"], {"boundary": 1.0, "normal": 1.0})
        self.assertEqual({r["attribution"] for r in recs}, {"命中"})

    def test_target_failure_and_attribution(self):
        cases = [case("R-01", "q1", ["HC-001"]), case("R-02", "q2", ["HC-002"])]
        calls = []

        def fn(q, top_k=10, use_rerank=True):
            calls.append((q, use_rerank))
            if q == "q1":
                return result(["HC-999"])
            # q2: 粗检命中 HC-002，rerank 挤掉
            return result(["HC-002"]) if not use_rerank else result(["HC-888"])

        recs, s = evaluate(cases, fn)
        self.assertEqual(s["hit@3"], 0.0)
        self.assertFalse(s["pass_target"])
        self.assertEqual(s["coarse_hit@3"], 0.5)
        self.assertEqual(recs[1]["attribution"], "精排挤掉（粗检 top3 命中，rerank 后丢失）")
        self.assertIn("精排挤掉（粗检 top3 命中，rerank 后丢失）", s["attribution_counts"])
        # 每条 query 各调两次（生产 + 粗检对照）
        self.assertEqual(len(calls), 4)
        self.assertEqual(sum(not u for _, u in calls), 2)

    def test_multi_case_stratification(self):
        cases = [
            case("R-01", "q1", ["HC-001"]),
            case("R-02", "q2", ["HC-002", "HC-003"]),  # 多用例，只中一条也算命中
        ]
        fn = lambda q, top_k=10, use_rerank=True: result(
            ["HC-001"] if q == "q1" else ["HC-003"]
        )
        _, s = evaluate(cases, fn)
        self.assertEqual(s["hit@3_single"], 1.0)
        self.assertEqual(s["hit@3_multi"], 1.0)

    def test_degraded_path_counted(self):
        cases = [case("R-01", "q1", ["HC-001"])]
        fn = lambda q, top_k=10, use_rerank=True: result(
            ["HC-001"], rerank_applied=False, degraded=True, strategy="hybrid"
        )
        _, s = evaluate(cases, fn)
        self.assertEqual(s["rerank_degraded_n"], 1)
        self.assertEqual(s["strategies"], {"hybrid": 1})


class TestReport(unittest.TestCase):
    def test_report_contains_key_sections(self):
        cases = [case("R-01", "开灯", ["HC-001"])]
        recs, s = evaluate(cases, lambda q, **kw: result(["HC-001"]))
        md = write_report(recs, s)
        self.assertIn("命中率@3", md)
        self.assertIn("bad case 归因", md)
        self.assertIn("R-01", md)
        self.assertIn("命中", md)


if __name__ == "__main__":
    unittest.main()
