"""：故障分类与结构化错误响应单测（零 API）。"""
import unittest
from unittest.mock import MagicMock

from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)

from app.agent import StructureError
from app.errors import (
    ErrorKind,
    FailureInfo,
    classify_error,
    error_response,
)


def _resp(status):
    r = MagicMock()
    r.status_code = status
    return r


class TestClassifyError(unittest.TestCase):
    def test_rate_limit(self):
        info = classify_error(RateLimitError("quota", response=_resp(429), body=None))
        self.assertEqual(info.kind, ErrorKind.RATE_LIMIT)
        self.assertEqual(info.http_status, 429)
        self.assertTrue(info.retryable)

    def test_timeout(self):
        info = classify_error(APITimeoutError(request=MagicMock()))
        self.assertEqual(info.kind, ErrorKind.TIMEOUT)
        self.assertEqual(info.http_status, 504)
        self.assertTrue(info.retryable)

    def test_connection(self):
        info = classify_error(APIConnectionError(request=MagicMock()))
        self.assertEqual(info.kind, ErrorKind.CONNECTION)
        self.assertEqual(info.http_status, 503)
        self.assertTrue(info.retryable)

    def test_auth_not_retryable(self):
        info = classify_error(AuthenticationError("bad key", response=_resp(401), body=None))
        self.assertEqual(info.kind, ErrorKind.AUTH)
        self.assertFalse(info.retryable)

    def test_bad_request_not_retryable(self):
        info = classify_error(BadRequestError("bad", response=_resp(400), body=None))
        self.assertEqual(info.kind, ErrorKind.BAD_REQUEST)
        self.assertFalse(info.retryable)

    def test_server_error_retryable(self):
        info = classify_error(InternalServerError("oops", response=_resp(500), body=None))
        self.assertEqual(info.kind, ErrorKind.SERVER)
        self.assertTrue(info.retryable)

    def test_invalid_json(self):
        info = classify_error(StructureError("重试 2 次后仍不合规：xxx"))
        self.assertEqual(info.kind, ErrorKind.INVALID_JSON)
        self.assertEqual(info.http_status, 502)
        self.assertTrue(info.retryable)

    def test_not_converged(self):
        info = classify_error(StructureError("ReAct 未收敛（撞到 max_steps）"))
        self.assertEqual(info.kind, ErrorKind.NOT_CONVERGED)
        self.assertTrue(info.retryable)

    def test_config_not_retryable(self):
        info = classify_error(RuntimeError("MODEL_NAME 未在 .env 中配置"))
        self.assertEqual(info.kind, ErrorKind.CONFIG)
        self.assertEqual(info.http_status, 500)
        self.assertFalse(info.retryable)

    def test_unknown_conservative(self):
        info = classify_error(KeyError("whatever"))
        self.assertEqual(info.kind, ErrorKind.UNKNOWN)
        self.assertFalse(info.retryable)

    def test_detail_text_keeps_exception_type(self):
        """兼容旧测试：detail 必须含异常类型名。"""
        text = classify_error(ValueError("LLM 返回格式错误")).detail_text()
        self.assertIn("ValueError", text)
        self.assertIn("LLM 返回格式错误", text)


class TestErrorResponse(unittest.TestCase):
    def test_to_dict_shape(self):
        d = FailureInfo(ErrorKind.TIMEOUT, 504, "超时", True, "APITimeoutError: x").to_dict()
        self.assertEqual(set(d), {"code", "message", "retryable", "detail", "http_status"})
        self.assertEqual(d["code"], "timeout")

    def test_error_response_has_rid(self):
        resp = error_response(APITimeoutError(request=MagicMock()), rid="abc123")
        self.assertEqual(resp.rid, "abc123")
        self.assertEqual(resp.code, ErrorKind.TIMEOUT)
        self.assertTrue(resp.retryable)
        dumped = resp.model_dump(mode="json")
        self.assertEqual(dumped["code"], "timeout")


if __name__ == "__main__":
    unittest.main()
