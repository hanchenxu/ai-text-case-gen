"""：重试与降级到简单 prompt 单测（零真实 API）。"""
import unittest
from unittest.mock import MagicMock, patch

from openai import APITimeoutError, AuthenticationError

from app.agent import StructureError
from app.errors import ErrorKind
from app.fallback import generate_with_fallback
from app.generate import GenerateResult
from app.schemas.case import TestCase, TestSuite


def _suite(kind="ok"):
    return TestSuite(
        requirement="测试需求",
        cases=[TestCase(
            case_id="TC-001", title=f"用例-{kind}", preconditions=[],
            steps=["执行"], expected_results=["成功"], priority="P1",
            requirement_ref="REQ-1",
        )],
    )


def _result(**kw):
    d = dict(suite=_suite())
    d.update(kw)
    return GenerateResult(**d)


class TestGenerateWithFallback(unittest.TestCase):
    def test_default_disabled_pure_passthrough(self):
        """fallback=False：异常原样抛，不多调一次（eval 口径不变）。"""
        fn = MagicMock(side_effect=APITimeoutError(request=MagicMock()))
        with self.assertRaises(APITimeoutError):
            generate_with_fallback(fn, client=MagicMock(), model="m",
                                   requirement="req", fallback=False)
        self.assertEqual(fn.call_count, 1)

    def test_success_no_retry(self):
        fn = MagicMock(return_value=_result())
        got = generate_with_fallback(fn, client=MagicMock(), model="m",
                                     requirement="req", fallback=True, retries=1)
        self.assertFalse(got.degraded)
        self.assertEqual(fn.call_count, 1)

    def test_timeout_retry_then_success(self):
        """第一次超时，第二次成功 → 重试命中，不降级。"""
        fn = MagicMock(side_effect=[APITimeoutError(request=MagicMock()), _result()])
        got = generate_with_fallback(fn, client=MagicMock(), model="m",
                                     requirement="req", fallback=True, retries=1)
        self.assertFalse(got.degraded)
        self.assertEqual(fn.call_count, 2)

    def test_auth_error_no_retry(self):
        """鉴权失败不可恢复 → 直接抛，不重试。"""
        fn = MagicMock(side_effect=AuthenticationError("bad", response=MagicMock(status_code=401), body=None))
        with self.assertRaises(AuthenticationError):
            generate_with_fallback(fn, client=MagicMock(), model="m",
                                   requirement="req", fallback=True, retries=2)
        self.assertEqual(fn.call_count, 1)

    @patch("app.fallback._simple_generate")
    def test_retry_exhausted_then_degrade(self, mock_simple):
        """可恢复故障重试耗尽 → 降级简单 prompt。"""
        simple = _result(degraded=True, kind="simple_fallback")
        mock_simple.return_value = simple
        fn = MagicMock(side_effect=[
            StructureError("重试 2 次后仍不合规：x"),
            StructureError("重试 2 次后仍不合规：x"),
        ])
        got = generate_with_fallback(fn, client=MagicMock(), model="m",
                                     requirement="req", fallback=True, retries=1)
        self.assertEqual(fn.call_count, 2)          # 首轮 + 1 重试
        mock_simple.assert_called_once()
        self.assertTrue(got.degraded)
        self.assertEqual(got.kind, "simple_fallback")

    @patch("app.fallback._simple_generate")
    def test_degrade_also_fails_raises(self, mock_simple):
        """降级也失败 → 抛，交给 main.py 分类。"""
        mock_simple.side_effect = StructureError("简单 prompt 降级返回空答案")
        fn = MagicMock(side_effect=APITimeoutError(request=MagicMock()))
        with self.assertRaises(StructureError):
            generate_with_fallback(fn, client=MagicMock(), model="m",
                                   requirement="req", fallback=True, retries=0)

    def test_logger_records_fallback(self):
        """降级过程可观测：logger.step 被调用。"""
        logger = MagicMock()
        with patch("app.fallback._simple_generate",
                   return_value=_result(degraded=True, kind="simple_fallback")):
            generate_with_fallback(
                MagicMock(side_effect=APITimeoutError(request=MagicMock())),
                client=MagicMock(), model="m", requirement="req",
                fallback=True, retries=0, logger=logger,
            )
        titles = [c.args[1] for c in logger.step.call_args_list]
        self.assertTrue(any("降级" in t for t in titles))


class TestClassifyUsedInFallback(unittest.TestCase):
    def test_retryable_set_matches_classifier(self):
        """兜底只重试分类器标记为可恢复的类别，口径统一。"""
        from app.fallback import _RETRYABLE
        for kind in [ErrorKind.RATE_LIMIT, ErrorKind.TIMEOUT, ErrorKind.CONNECTION,
                     ErrorKind.SERVER, ErrorKind.INVALID_JSON, ErrorKind.NOT_CONVERGED]:
            self.assertIn(kind, _RETRYABLE)
        for kind in [ErrorKind.AUTH, ErrorKind.CONFIG, ErrorKind.BAD_REQUEST, ErrorKind.UNKNOWN]:
            self.assertNotIn(kind, _RETRYABLE)


if __name__ == "__main__":
    unittest.main()
