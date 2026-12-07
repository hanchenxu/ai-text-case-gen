"""11.1 契约等价单测：图版 ReActAgent 与手写版 ReActAgentLegacy 行为逐字段一致。

这是"不退化"的第 1 层验证（确定性、不烧 API）：
用同一份 mock LLM 脚本分别驱动两版，断言 ReActResult 六字段与 trace/messages 结构相等。
第二层为真实对照，见评测报告。
"""
import inspect
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from app.agent import ReActAgent, ReActAgentLegacy, ReActResult
from app.agent.react import ReActState


def _resp(content=None, calls=None, finish_reason="stop"):
    """构造一个 OpenAI 兼容的 chat.completions 响应（不依赖真实 SDK）。"""
    msg = SimpleNamespace(content=content, tool_calls=calls or [])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)])


def _tc(call_id, name, arguments):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _msg_shape(messages):
    """把 messages 归一成可比较的元组序列（SDK 对象 vs dict 都覆盖）。"""
    out = []
    for m in messages:
        if isinstance(m, dict):
            out.append((m["role"], m.get("tool_call_id"), m.get("content")))
        else:
            out.append((
                "assistant", m.content,
                [(t.id, t.function.name, t.function.arguments) for t in m.tool_calls],
            ))
    return out


def _run_both(script, tool_map=None, max_steps=3):
    """用同一份脚本各跑一次两版，返回 (legacy_result, graph_result, legacy_client, graph_client)。"""
    results, clients = [], []
    for cls in (ReActAgentLegacy, ReActAgent):
        client = MagicMock()
        client.chat.completions.create.side_effect = [_resp(**s) for s in script]
        clients.append(client)
        results.append(cls(
            client=client, model="test-model", tools=[{"type": "function"}],
            tool_map=tool_map or {}, system_prompt="sys", max_steps=max_steps,
            verbose=False,
        ).run("question"))
    return results[0], results[1], clients[0], clients[1]


class ContractParityTest(unittest.TestCase):
    """新旧两版逐字段等价。"""

    def assert_parity(self, a: ReActResult, b: ReActResult):
        self.assertEqual(a.answer, b.answer)
        self.assertEqual(a.steps, b.steps)
        self.assertEqual(a.tool_calls_count, b.tool_calls_count)
        self.assertEqual(a.converged, b.converged)
        self.assertEqual(a.trace, b.trace)
        self.assertEqual(_msg_shape(a.messages), _msg_shape(b.messages))

    # ---- 场景 1：无工具，一轮直接收敛 ----
    def test_no_tool_converges_in_one_step(self):
        a, b, _, _ = _run_both([dict(content="最终答案")])
        self.assert_parity(a, b)
        self.assertEqual(a.steps, 1)
        self.assertTrue(a.converged)

    def test_final_answer_trace_exact(self):
        a, b, _, _ = _run_both([dict(content="A", finish_reason="stop")])
        expected = [{"step": 1, "action": "final_answer", "finish_reason": "stop", "thought": "A"}]
        self.assertEqual(a.trace, expected)
        self.assertEqual(b.trace, expected)

    # ---- 场景 2：调一次工具后收敛 ----
    def test_one_tool_then_converge(self):
        script = [
            dict(calls=[_tc("c1", "add", '{"a": 1}')], finish_reason="tool_calls"),
            dict(content="done"),
        ]
        a, b, _, _ = _run_both(script, {"add": lambda a: {"sum": a["a"] + 1}})
        self.assert_parity(a, b)
        self.assertEqual(a.tool_calls_count, 1)
        self.assertEqual(a.steps, 2)

    def test_tool_calls_trace_exact(self):
        script = [
            dict(calls=[_tc("c1", "echo", '{"x": 1}')], finish_reason="tool_calls"),
            dict(content="done"),
        ]
        a, b, _, _ = _run_both(script, {"echo": lambda x: {"x": x}})
        expected = [
            {"step": 1, "action": "tool_calls", "finish_reason": "tool_calls", "calls": [
                {"id": "c1", "name": "echo", "arguments": {"x": 1}, "observation": {"x": 1}},
            ]},
            {"step": 2, "action": "final_answer", "finish_reason": "stop", "thought": "done"},
        ]
        self.assertEqual(a.trace, expected)
        self.assertEqual(b.trace, expected)

    # ---- 场景 3：撞 max_steps 未收敛 ----
    def test_max_steps_not_converged(self):
        script = [dict(calls=[_tc("c1", "echo", "{}")], finish_reason="tool_calls")] * 3
        a, b, _, _ = _run_both(script, {"echo": lambda **kw: {"ok": True}}, max_steps=3)
        self.assert_parity(a, b)
        self.assertFalse(a.converged)
        self.assertEqual(a.steps, 3)
        self.assertEqual(a.answer, "[达到最大步数 3，未收敛]")
        self.assertEqual(a.tool_calls_count, 3)

    def test_max_steps_last_round_tools_still_executed(self):
        """撞上限那一轮的工具仍要执行并回填（与手写 for 循环一致）。"""
        script = [dict(calls=[_tc("c1", "echo", "{}")], finish_reason="tool_calls")] * 2
        a, b, _, _ = _run_both(script, {"echo": lambda **kw: {"v": 1}}, max_steps=2)
        self.assertIn({"role": "tool", "tool_call_id": "c1", "content": '{\n  "v": 1\n}'}, a.messages)
        self.assertEqual(_msg_shape(a.messages), _msg_shape(b.messages))

    # ---- 场景 4/5/6：三道防线 ----
    def test_tool_exception_isolated(self):
        def boom():
            raise ValueError("kaboom")
        script = [
            dict(calls=[_tc("c1", "boom", "{}")], finish_reason="tool_calls"),
            dict(content="recovered"),
        ]
        a, b, _, _ = _run_both(script, {"boom": boom})
        self.assert_parity(a, b)
        self.assertTrue(a.converged)
        obs = a.trace[0]["calls"][0]["observation"]
        self.assertIn("kaboom", obs["error"])

    def test_invalid_json_args_become_empty(self):
        script = [
            dict(calls=[_tc("c1", "echo", "not-json")], finish_reason="tool_calls"),
            dict(content="done"),
        ]
        a, b, _, _ = _run_both(script, {"echo": lambda **kw: {"ok": True}})
        self.assert_parity(a, b)
        self.assertEqual(a.trace[0]["calls"][0]["arguments"], {})

    def test_unknown_tool_returns_error_observation(self):
        script = [
            dict(calls=[_tc("c1", "ghost", "{}")], finish_reason="tool_calls"),
            dict(content="done"),
        ]
        a, b, _, _ = _run_both(script, {})
        self.assert_parity(a, b)
        self.assertIn("未知工具", a.trace[0]["calls"][0]["observation"]["error"])

    # ---- 场景 7：一轮多个工具 ----
    def test_multiple_tools_one_turn_pairing(self):
        script = [
            dict(calls=[
                _tc("c1", "echo", '{"x": 1}'),
                _tc("c2", "echo", '{"x": 2}'),
            ], finish_reason="tool_calls"),
            dict(content="done"),
        ]
        a, b, _, _ = _run_both(script, {"echo": lambda x: {"x": x}})
        self.assert_parity(a, b)
        self.assertEqual(a.tool_calls_count, 2)
        tool_ids = [m["tool_call_id"] for m in a.messages
                    if isinstance(m, dict) and m["role"] == "tool"]
        self.assertEqual(tool_ids, ["c1", "c2"])  # 严格配对、顺序一致

    def test_two_tool_rounds(self):
        script = [
            dict(calls=[_tc("c1", "echo", "{}")], finish_reason="tool_calls"),
            dict(calls=[_tc("c2", "echo", "{}")], finish_reason="tool_calls"),
            dict(content="done"),
        ]
        a, b, _, _ = _run_both(script, {"echo": lambda **kw: {"ok": True}}, max_steps=4)
        self.assert_parity(a, b)
        self.assertEqual(a.steps, 3)
        self.assertEqual(a.tool_calls_count, 2)

    # ---- 契约层：调用方式与对外签名 ----
    def test_tools_passed_every_llm_call(self):
        script = [
            dict(calls=[_tc("c1", "echo", "{}")], finish_reason="tool_calls"),
            dict(content="done"),
        ]
        _, _, lc, gc = _run_both(script, {"echo": lambda **kw: {}})
        for client in (lc, gc):
            self.assertEqual(client.chat.completions.create.call_count, 2)
            for call in client.chat.completions.create.call_args_list:
                self.assertEqual(call.kwargs["tool_choice"], "auto")
                self.assertEqual(call.kwargs["temperature"], 0)
                self.assertTrue(call.kwargs["tools"])

    def test_constructor_signatures_identical(self):
        self.assertEqual(
            inspect.signature(ReActAgent.__init__),
            inspect.signature(ReActAgentLegacy.__init__),
        )
        self.assertEqual(
            inspect.signature(ReActAgent.run),
            inspect.signature(ReActAgentLegacy.run),
        )

    def test_result_dataclass_fields_unchanged(self):
        self.assertEqual(
            [f.name for f in __import__("dataclasses").fields(ReActResult)],
            ["answer", "messages", "steps", "tool_calls_count", "converged", "trace"],
        )

    def test_state_reserves_extension_fields(self):
        ann = ReActState.__annotations__
        self.assertIn("score", ann)
        self.assertIn("pending_confirmation", ann)

    def test_legacy_class_still_usable(self):
        client = MagicMock()
        client.chat.completions.create.return_value = _resp(content="legacy ok")
        r = ReActAgentLegacy(
            client=client, model="m", tools=[], tool_map={},
            system_prompt="sys", verbose=False,
        ).run("q")
        self.assertEqual(r.answer, "legacy ok")
        self.assertTrue(r.converged)

    def test_empty_content_answer_is_empty_string(self):
        a, b, _, _ = _run_both([dict(content=None, finish_reason="stop")])
        self.assert_parity(a, b)
        self.assertEqual(a.answer, "")


if __name__ == "__main__":
    unittest.main()
