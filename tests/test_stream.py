"""12.1 SSE 流式输出单测：事件格式 + 端点契约（零 API）。"""
import json
import queue
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.stream import EventBus, StreamEvent
from app.observability import RequestLogger

client = TestClient(app)


def _parse_sse(text: str):
    """把 SSE 文本解析成 (event, data) 列表，跳过 ping。"""
    out = []
    for block in text.strip().split("\n\n"):
        lines = block.strip().splitlines()
        ev, data = None, None
        for line in lines:
            if line.startswith("event: "):
                ev = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        if ev and data:
            out.append((ev, data))
    return out


class TestStreamEvent(unittest.TestCase):
    def test_to_sse_format(self):
        e = StreamEvent(phase="step", n="1", title="测试", inp="输入", out="输出", rid="abc")
        s = e.to_sse()
        self.assertIn("event: step\n", s)
        self.assertIn("data: ", s)
        data = json.loads(s.split("data: ", 1)[1].strip())
        self.assertEqual(data["n"], "1")
        self.assertEqual(data["rid"], "abc")

    def test_bus_emit_then_close(self):
        bus = EventBus(heartbeat_sec=0.2)
        bus.emit(StreamEvent(phase="start"))
        bus.emit(StreamEvent(phase="step", n="1"))
        bus.close()
        events = list(bus.events())
        self.assertEqual([e.phase for e in events], ["start", "step"])

    def test_bus_heartbeat_when_idle(self):
        bus = EventBus(heartbeat_sec=0.05)
        bus.emit(StreamEvent(phase="start"))
        # 不 close，靠 heartbeat 拿几条 ping 后手动停（用限次迭代模拟）
        got = []
        for i, e in enumerate(bus.events()):
            got.append(e.phase)
            if i >= 2:
                break
        self.assertEqual(got[:2], ["start", "ping"])

    def test_logger_sink_gets_same_data(self):
        bus = EventBus()
        trace = RequestLogger("12345678abcdef", sink=bus)
        trace.step("A", "测试步骤", inp={"k": "v"}, out="结果")
        bus.close()
        events = list(bus.events())
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].phase, "step")
        self.assertEqual(events[0].n, "A")
        self.assertEqual(events[0].title, "测试步骤")
        self.assertIn("k", events[0].inp)

    def test_logger_without_sink_no_error(self):
        trace = RequestLogger("12345678")
        trace.step("A", "无 sink")   # 老行为不报错


class TestStreamEndpoint(unittest.TestCase):
    def test_stream_emits_start_and_result(self):
        from app.generate import GenerateResult
        from app.schemas.case import TestCase, TestSuite
        suite = TestSuite(
            requirement="测试需求",
            cases=[TestCase(
                case_id="TC-001", title="用例", steps=["执行"],
                expected_results=["成功"], priority="P1", requirement_ref="R-1",
            )],
        )
        with patch("app.main.generate_suite", return_value=GenerateResult(suite=suite)), \
             patch("app.main._client"), patch("app.main._model", return_value="test"):
            r = client.post("/generate/stream", json={
                "requirement": "测试需求", "session_id": "stream-test-1",
            })
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/event-stream", r.headers["content-type"])
        pairs = _parse_sse(r.text)
        phases = [p for p, _ in pairs]
        self.assertIn("start", phases)
        self.assertIn("result", phases)
        result = [d for p, d in pairs if p == "result"][0]["out"]
        self.assertEqual(result["suite"]["cases"][0]["case_id"], "TC-001")
        self.assertEqual(result["needs_confirmation"], False)

    def test_stream_degraded_path(self):
        with patch("app.main._client"), patch("app.main._model", return_value="test"):
            r = client.post("/generate/stream", json={"requirement": "   "})
        pairs = _parse_sse(r.text)
        result = [d for p, d in pairs if p == "result"][0]["out"]
        self.assertTrue(result["degraded"])

    def test_stream_emits_step_events(self):
        from app.generate import GenerateResult
        from app.schemas.case import TestCase, TestSuite
        suite = TestSuite(
            requirement="测试需求",
            cases=[TestCase(
                case_id="TC-001", title="用例", steps=["执行"],
                expected_results=["成功"], priority="P1", requirement_ref="R-1",
            )],
        )
        with patch("app.main.generate_suite", return_value=GenerateResult(suite=suite)), \
             patch("app.main._client"), patch("app.main._model", return_value="test"):
            r = client.post("/generate/stream", json={"requirement": "测试需求"})
        phases = [p for p, _ in _parse_sse(r.text)]
        # _run_generate 里至少有 A/B/D 三步 + start + result
        self.assertGreaterEqual(phases.count("step"), 3)
        self.assertLess(phases.index("start"), phases.index("result"))


if __name__ == "__main__":
    unittest.main()
