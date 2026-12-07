"""：API 层故障注入单测——验证「不白屏，有明确提示」。

mock 生成链路抛各类故障，验证：
- /generate：HTTP 状态码按类别（429/504/500）+ 友好 detail + X-Error-Code 响应头
- /generate/stream：error 事件带 code/message/retryable 结构化字段
"""
import json
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from openai import APITimeoutError, RateLimitError

from app.main import app
from app.schemas.case import TestCase, TestSuite

client = TestClient(app)


def _resp(status):
    r = MagicMock()
    r.status_code = status
    return r


def _suite():
    return TestSuite(
        requirement="测试",
        cases=[TestCase(
            case_id="TC-001", title="用例", preconditions=[], steps=["做"],
            expected_results=["成"], priority="P1", requirement_ref="R1",
        )],
    )


def _patch_chain(exc=None, ok=False):
    """构造 patch 组合：generate_with_fallback 抛错或返回成功。"""
    if ok:
        from app.generate import GenerateResult
        return patch("app.main.generate_with_fallback",
                     return_value=GenerateResult(suite=_suite()))
    return patch("app.main.generate_with_fallback", side_effect=exc)


def _parse_sse(text):
    out = []
    for block in text.strip().split("\n\n"):
        ev, data = None, None
        for line in block.strip().splitlines():
            if line.startswith("event: "):
                ev = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        if ev and data:
            out.append((ev, data))
    return out


class TestGenerateErrorResponse(unittest.TestCase):
    def test_rate_limit_429_with_header(self):
        exc = RateLimitError("quota", response=_resp(429), body=None)
        with _patch_chain(exc):
            r = client.post("/generate", json={"requirement": "验证客厅灯光开关控制"})
        self.assertEqual(r.status_code, 429)
        self.assertIn("稍后重试", r.json()["detail"])
        self.assertEqual(r.headers["X-Error-Code"], "rate_limit")
        self.assertEqual(r.headers["X-Retryable"], "true")
        self.assertTrue(r.headers["X-Request-Id"])

    def test_timeout_504(self):
        exc = APITimeoutError(request=MagicMock())
        with _patch_chain(exc):
            r = client.post("/generate", json={"requirement": "验证客厅灯光开关控制"})
        self.assertEqual(r.status_code, 504)
        self.assertIn("超时", r.json()["detail"])
        self.assertEqual(r.headers["X-Error-Code"], "timeout")

    def test_unknown_500_not_retryable(self):
        with _patch_chain(ValueError("bad value")):
            r = client.post("/generate", json={"requirement": "验证客厅灯光开关控制"})
        self.assertEqual(r.status_code, 500)
        self.assertEqual(r.headers["X-Error-Code"], "unknown")
        self.assertEqual(r.headers["X-Retryable"], "false")

    def test_success_still_200(self):
        with _patch_chain(ok=True):
            r = client.post("/generate", json={"requirement": "验证客厅灯光开关控制"})
        self.assertEqual(r.status_code, 200)
        self.assertFalse(r.json()["degraded"])


class TestStreamErrorEvent(unittest.TestCase):
    def test_error_event_structured(self):
        exc = RateLimitError("quota", response=_resp(429), body=None)
        with _patch_chain(exc):
            r = client.post("/generate/stream", json={"requirement": "验证客厅灯光开关控制"})
        self.assertEqual(r.status_code, 200)
        pairs = _parse_sse(r.text)
        errors = [d for ev, d in pairs if ev == "error"]
        self.assertEqual(len(errors), 1)
        err = errors[0]["out"]   # 结构化字段嵌在 SSE 事件的 out 里
        self.assertEqual(err["code"], "rate_limit")
        self.assertEqual(err["http_status"], 429)
        self.assertTrue(err["retryable"])
        self.assertIn("稍后重试", err["message"])
        # 必须是 error 收尾，不能有 result（前端据此决定不渲染用例）
        self.assertFalse(any(ev == "result" for ev, _ in pairs))

    def test_success_event_still_result(self):
        with _patch_chain(ok=True):
            r = client.post("/generate/stream", json={"requirement": "验证客厅灯光开关控制"})
        pairs = _parse_sse(r.text)
        self.assertTrue(any(ev == "result" for ev, _ in pairs))
        self.assertFalse(any(ev == "error" for ev, _ in pairs))


if __name__ == "__main__":
    unittest.main()
