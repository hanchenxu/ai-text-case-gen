"""：会话记忆（上一轮用例集）单测。

验证三件事：
- 上一轮用例集被格式化成带序号的参考上下文（“第 3 条”能对应到具体用例）
- generate_suite 把它拼进 ReAct 的 question，但不污染入口护栏判据
- API 层契约：previous_suite 可选，透传给共享链路；不传时旧行为不变

全部用 mock，不调真实 LLM。
"""
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.generate import build_question, format_previous_suite, generate_suite
from app.main import app
from app.schemas.case import TestCase, TestSuite

client = TestClient(app)


def _suite(n=3):
    return TestSuite(
        requirement="验证客厅灯光开关控制",
        cases=[
            TestCase(
                case_id=f"TC-{i:03d}",
                title=f"验证第{i}条灯光控制",
                preconditions=["设备在线"],
                steps=[f"执行第{i}步操作"],
                expected_results=[f"系统第{i}步响应"],
                priority="P1",
                requirement_ref="REQ-001",
            )
            for i in range(1, n + 1)
        ],
    )


def _result():
    from app.generate import GenerateResult

    return GenerateResult(suite=_suite(1))


class TestFormatPreviousSuite(unittest.TestCase):
    def test_numbered_with_key_fields(self):
        text = format_previous_suite(_suite())
        self.assertIn("第1条 TC-001", text)
        self.assertIn("第3条 TC-003", text)
        self.assertIn("优先级=P1", text)
        self.assertIn("前置条件：设备在线", text)
        self.assertIn("步骤：执行第2步操作", text)
        self.assertIn("预期：系统第2步响应", text)


class TestBuildQuestion(unittest.TestCase):
    def test_without_previous_returns_requirement_unchanged(self):
        self.assertEqual(build_question("请把第3条用例再细化一下"), "请把第3条用例再细化一下")

    def test_with_previous_includes_context_and_instruction(self):
        q = build_question("请把第3条用例再细化一下", _suite())
        self.assertIn("第3条 TC-003", q)
        self.assertIn("【本轮需求】\n请把第3条用例再细化一下", q)
        self.assertIn("增量修改要求", q)
        self.assertIn("输出完整的用例集", q)


class TestGenerateSuiteMemory(unittest.TestCase):
    def _run(self, requirement, previous_suite):
        fake_agent = MagicMock()
        fake_agent.run.return_value = MagicMock(
            converged=True, answer="TC-001 用例文本", steps=2,
            tool_calls_count=1, trace=[],
        )
        with patch("app.generate.ReActAgent", return_value=fake_agent), \
             patch("app.generate.guard_answer", return_value=MagicMock(degraded=False)), \
             patch("app.generate.structure_suite", return_value=(_suite(), {"attempts": 1})):
            result = generate_suite(
                client=MagicMock(), model="test-model",
                requirement=requirement, previous_suite=previous_suite,
            )
        return result, fake_agent

    def test_previous_suite_reaches_question(self):
        _, agent = self._run("请把第3条用例再细化一下", _suite())
        question = agent.run.call_args.args[0]
        self.assertIn("第3条 TC-003", question)
        self.assertIn("请把第3条用例再细化一下", question)

    def test_no_previous_keeps_question_as_requirement(self):
        _, agent = self._run("验证客厅灯光开关控制", None)
        self.assertEqual(agent.run.call_args.args[0], "验证客厅灯光开关控制")

    def test_entry_guard_ignores_previous_suite(self):
        """空需求 + 有上一轮用例集 → 仍走降级，不构造 client、不调 Agent。"""
        fake_client_factory = MagicMock()
        with patch("app.generate.ReActAgent") as agent_cls:
            result = generate_suite(
                client=fake_client_factory, model="test-model",
                requirement="   ", previous_suite=_suite(),
            )
        self.assertTrue(result.degraded)
        self.assertEqual(result.kind, "empty")
        fake_client_factory.assert_not_called()
        agent_cls.assert_not_called()


class TestApiPreviousSuite(unittest.TestCase):
    def test_previous_suite_passthrough(self):
        with patch("app.main.generate_suite", return_value=_result()) as mock_gen, \
             patch("app.main._client"), patch("app.main._model", return_value="test"):
            r = client.post("/generate", json={
                "requirement": "请把第3条用例再细化一下",
                "previous_suite": _suite().model_dump(mode="json"),
            })
        self.assertEqual(r.status_code, 200)
        passed = mock_gen.call_args.kwargs["previous_suite"]
        self.assertIsInstance(passed, TestSuite)
        self.assertEqual(passed.cases[2].case_id, "TC-003")

    def test_without_previous_suite_still_works(self):
        with patch("app.main.generate_suite", return_value=_result()) as mock_gen, \
             patch("app.main._client"), patch("app.main._model", return_value="test"):
            r = client.post("/generate", json={"requirement": "验证客厅灯光开关控制"})
        self.assertEqual(r.status_code, 200)
        self.assertIsNone(mock_gen.call_args.kwargs["previous_suite"])


if __name__ == "__main__":
    unittest.main()
