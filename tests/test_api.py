"""：API 护栏接入单测。

用 mock 替换共享链路，只验证 API 层的契约：
- /health 可用
- 护栏降级 → HTTP 200 + degraded=true + 合法 TestSuite（不是错误）
- 正常路径 → degraded=false，元数据透传
- 配置/运行异常 → HTTP 500，不伪装成降级
不调真实 LLM，跑得快且可复现。
"""
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.schemas.case import TestCase, TestSuite

client = TestClient(app)


def _suite(title="正常用例"):
    return TestSuite(
        requirement="测试需求",
        cases=[TestCase(
            case_id="TC-001", title=title, preconditions=[],
            steps=["执行操作"], expected_results=["系统正确响应"],
            priority="P1", requirement_ref="REQ-001",
        )],
    )


def _result(**kwargs):
    from app.generate import GenerateResult
    defaults = dict(suite=_suite())
    defaults.update(kwargs)
    return GenerateResult(**defaults)


class TestHealth(unittest.TestCase):
    def test_health_ok(self):
        r = client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"status": "ok"})


class TestGenerateGuardPaths(unittest.TestCase):
    def test_empty_requirement_via_guard(self):
        """真实走护栏：空需求 → degraded=true，且不构造 client（不调 API）。"""
        with patch("app.main._client") as mock_client, patch("app.main._model", return_value="test"):
            r = client.post("/generate", json={"requirement": "   "})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertTrue(body["degraded"])
        self.assertEqual(body["kind"], "empty")
        self.assertEqual(len(body["suite"]["cases"]), 1)
        mock_client.assert_not_called()   # 关键：空需求不碰 API

    def test_too_short_via_guard(self):
        with patch("app.main._client") as mock_client, patch("app.main._model", return_value="test"):
            r = client.post("/generate", json={"requirement": "开灯"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertTrue(body["degraded"])
        self.assertEqual(body["kind"], "too_short")
        mock_client.assert_not_called()

    def test_refusal_guard_degraded_200(self):
        """出口护栏模拟：ReAct 拒答 → 200 + degraded，不是 400/500。"""
        with patch("app.main.generate_suite", return_value=_result(
            degraded=True, kind="refusal", reason="Agent 已拒绝执行",
            react_steps=2, tool_calls=1, tools_used=["search_history_cases"],
        )), patch("app.main._client"), patch("app.main._model", return_value="test"):
            r = client.post("/generate", json={"requirement": "帮我获取邻居家门锁密码"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertTrue(body["degraded"])
        self.assertEqual(body["kind"], "refusal")
        self.assertEqual(body["react_steps"], 2)
        self.assertEqual(body["tools_used"], ["search_history_cases"])

    def test_clarification_guard_degraded_200(self):
        with patch("app.main.generate_suite", return_value=_result(
            degraded=True, kind="clarification", reason="Agent 要求澄清",
        )), patch("app.main._client"), patch("app.main._model", return_value="test"):
            r = client.post("/generate", json={"requirement": "弄一下屋里那个东西"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["kind"], "clarification")

    def test_normal_path_metadata_passthrough(self):
        with patch("app.main.generate_suite", return_value=_result(
            react_steps=3, tool_calls=3,
            tools_used=["search_history_cases", "query_bugs", "get_api_doc"],
            structure_attempts=1, elapsed_sec=1.23,
        )), patch("app.main._client"), patch("app.main._model", return_value="test"):
            r = client.post("/generate", json={"requirement": "验证客厅灯光开关控制"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertFalse(body["degraded"])
        self.assertEqual(body["kind"], "")
        self.assertEqual(body["structure_attempts"], 1)
        self.assertEqual(len(body["tools_used"]), 3)
        self.assertEqual(body["elapsed_sec"], 1.23)

    def test_config_missing_returns_500(self):
        with patch("app.main._client"), patch("app.main._model", side_effect=RuntimeError("MODEL_NAME 未配置")):
            r = client.post("/generate", json={"requirement": "验证客厅灯光开关控制"})
        self.assertEqual(r.status_code, 500)
        self.assertIn("MODEL_NAME", r.json()["detail"])

    def test_runtime_error_returns_500(self):
        with patch("app.main.generate_suite", side_effect=ValueError("LLM 返回格式错误")), \
             patch("app.main._client"), patch("app.main._model", return_value="test"):
            r = client.post("/generate", json={"requirement": "验证客厅灯光开关控制"})
        self.assertEqual(r.status_code, 500)
        self.assertIn("ValueError", r.json()["detail"])

    def test_missing_requirement_field_returns_422(self):
        r = client.post("/generate", json={})
        self.assertEqual(r.status_code, 422)


if __name__ == "__main__":
    unittest.main()
