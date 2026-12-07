"""质量图（评分节点 + 重试条件边）单测。

全部 mock 生成函数，不烧 API；验证图的路由、反馈注入、重试上限、降级旁路。
"""
import unittest

from app.generate import GenerateResult, QualityPipeline, generate_suite
from app.schemas.case import TestCase, TestSuite


def case(cid, title, steps=None, expected=None, priority="P1"):
    return TestCase(
        case_id=cid, title=title, preconditions=[], steps=steps or ["打开设备"],
        expected_results=expected or ["设备打开成功"], priority=priority,
        requirement_ref="REQ-001",
    )


def clean_suite():
    return TestSuite(requirement="验证灯光", cases=[case(
        "TC-001", "验证主灯开关正常/边界/异常处理",
        expected=["打开成功", "超出范围时失败"],
    )])


def mildly_bad_suite():
    # 只有一组重复：扣分 0.20 → 分数恰好 0.8
    return TestSuite(requirement="验证灯光", cases=[
        case("TC-001", "验证开关", steps=["打开"],
             expected=["打开成功，超出范围时失败"]),
        case("TC-002", "验证开关2", steps=["打开"],
             expected=["打开成功，超出范围时失败"]),
    ])


def bad_suite():
    # 两条 steps/expected 完全相同 → 重复检测命中 → 分数 0.8（<0.7? 不）
    # 再加边界矛盾：总分 1 - 0.2 - 0.3 = 0.5，稳低于 0.7 阈值
    return TestSuite(requirement="验证灯光", cases=[
        case("TC-001", "验证开关", steps=["打开"], expected=["成功"]),
        case("TC-002", "验证开关2", steps=["打开"], expected=["成功"]),
        case("TC-003", "验证范围20-30度", steps=["设置20度", "设置30度"],
             expected=["20度成功", "30度失败"]),
    ])


def ok_result(suite=None, degraded=False):
    return GenerateResult(
        suite=suite or clean_suite(), degraded=degraded,
        kind="empty" if degraded else "", elapsed_sec=1.0,
    )


def run_pipeline(results, *, threshold=0.7, max_retries=1, requirement="验证灯光"):
    """results 是按轮次返回的 GenerateResult 序列；返回 (结果, 每轮收到的 feedback)。"""
    seen = []

    def fake_generate(*, feedback=""):
        seen.append(feedback)
        return results[len(seen) - 1]

    pipeline = QualityPipeline(
        generate_fn=fake_generate, requirement=requirement,
        threshold=threshold, max_retries=max_retries,
    )
    return pipeline.run(), seen


class TestQualityPipeline(unittest.TestCase):
    def test_clean_result_scored_and_no_retry(self):
        result, seen = run_pipeline([ok_result()])
        self.assertEqual(seen, [""])
        self.assertEqual(result.score, 1.0)
        self.assertEqual(result.quality_attempts, 1)
        self.assertIn("dimensions_missing", result.score_details)
        self.assertEqual(result.elapsed_sec, 1.0)

    def test_low_score_retries_once_with_feedback(self):
        result, seen = run_pipeline([ok_result(bad_suite()), ok_result()])
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0], "")
        self.assertIn("质量评分反馈", seen[1])
        self.assertIn("duplicate", seen[1])
        self.assertEqual(result.quality_attempts, 2)
        self.assertEqual(result.score, 1.0)
        self.assertEqual(result.elapsed_sec, 2.0)  # 跨轮累计

    def test_retry_exhausted_keeps_last_result(self):
        result, seen = run_pipeline(
            [ok_result(bad_suite()), ok_result(bad_suite())], max_retries=1,
        )
        self.assertEqual(len(seen), 2)
        self.assertEqual(result.quality_attempts, 2)
        self.assertLess(result.score, 0.7)
        self.assertTrue(result.score_details["issues"])

    def test_zero_retries_scores_but_does_not_regenerate(self):
        result, seen = run_pipeline([ok_result(bad_suite())], max_retries=0)
        self.assertEqual(len(seen), 1)
        self.assertLess(result.score, 0.7)
        self.assertEqual(result.quality_attempts, 1)

    def test_degraded_bypasses_scoring_and_retry(self):
        result, seen = run_pipeline([ok_result(degraded=True)])
        self.assertEqual(len(seen), 1)
        self.assertIsNone(result.score)
        self.assertIsNone(result.score_details)
        self.assertEqual(result.quality_attempts, 1)

    def test_threshold_boundary_is_inclusive(self):
        # 分数恰好等于阈值（0.8）时不再重试
        threshold = 0.8
        result, seen = run_pipeline(
            [ok_result(mildly_bad_suite())], threshold=threshold, max_retries=1,
        )
        self.assertEqual(len(seen), 1)
        self.assertGreaterEqual(result.score, threshold)

    def test_generate_suite_default_no_retry(self):
        """默认 quality_retries=0：评分始终跑，但评测口径不因重试变化。"""
        from unittest.mock import MagicMock, patch
        from app import generate as gen_mod

        fake = MagicMock()
        fake.run.return_value = MagicMock(
            converged=True, answer="验证主灯开关控制", steps=1,
            tool_calls_count=0, trace=[], messages=[],
        )
        with patch.object(gen_mod, "ReActAgent", return_value=fake), \
             patch.object(gen_mod, "guard_answer",
                          return_value=MagicMock(degraded=False)), \
             patch.object(gen_mod, "structure_suite",
                          return_value=(clean_suite(), {"attempts": 1})):
            r = gen_mod.generate_suite(
                client=MagicMock(), model="test", requirement="验证客厅主灯开关控制场景",
            )
        self.assertEqual(fake.run.call_count, 1)
        self.assertEqual(r.quality_attempts, 1)
        self.assertIsNotNone(r.score)


if __name__ == "__main__":
    unittest.main()
