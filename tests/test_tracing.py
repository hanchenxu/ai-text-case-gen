"""可观测性单测：trace 采集 / client 代理 / 本地落盘 / Langfuse 上报降级。

关键验收意图：
- 采集不改变生成链路返回值与异常语义（client 代理只拦 usage，原样返回/抛出）。
- 未配 Langfuse 时优雅降级，不抛异常、不影响落盘。
- Langfuse payload 结构正确（假 server 验证 Basic Auth + batch events）。
- 落盘往返一致，可按 rid 查询。
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from unittest.mock import patch
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from app.tracing import (
    MAX_IO_CHARS, LangfusePublisher, TraceCollector, TraceStore, finalize_trace,
    wrap_client,
)


class _Req:
    requirement = "智能灯开关"
    session_id = "s-trace"
    need_confirmation = True


@dataclass
class _FakeUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass
class _FakeMessage:
    content: str = "ok"


@dataclass
class _FakeChoice:
    message: _FakeMessage = None  # type: ignore[assignment]


@dataclass
class _FakeResp:
    usage: _FakeUsage | None
    choices: list = None  # type: ignore[assignment]


class _FakeCompletions:
    def __init__(self, resp=None, raise_exc=None):
        self._resp = resp or _FakeResp(
            usage=_FakeUsage(10, 20, 30), choices=[_FakeChoice()]
        )
        self._raise = raise_exc

    def create(self, **kwargs):
        if self._raise:
            raise self._raise
        return self._resp


class _FakeChat:
    def __init__(self, resp=None, raise_exc=None):
        self.completions = _FakeCompletions(resp, raise_exc)


class _FakeClient:
    def __init__(self, resp=None, raise_exc=None):
        self.chat = _FakeChat(resp, raise_exc)


class TestTracing(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = TraceStore(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _collector(self, rid="r1"):
        return TraceCollector(rid=rid)

    # ── 采集器基本行为 ──
    def test_llm_calls_accumulate_usage(self):
        c = self._collector()
        c.record_llm_call(model="m", phase="react", prompt_tokens=10,
                          completion_tokens=20, total_tokens=30,
                          latency_sec=0.5, usage_available=True)
        c.record_llm_call(model="m", phase="structure", prompt_tokens=5,
                          completion_tokens=7, total_tokens=12,
                          latency_sec=0.2, usage_available=True)
        rec = c.build(_Req())
        self.assertEqual(rec["usage"]["prompt_tokens"], 15)
        self.assertEqual(rec["usage"]["completion_tokens"], 27)
        self.assertEqual(rec["usage"]["calls"], 2)
        self.assertTrue(rec["usage"]["usage_available"])

    def test_missing_usage_is_honest(self):
        c = self._collector()
        c.record_llm_call(model="m", phase="react", prompt_tokens=0,
                          completion_tokens=0, total_tokens=0,
                          latency_sec=0.1, usage_available=False)
        rec = c.build(_Req())
        self.assertFalse(rec["usage"]["usage_available"])

    def test_tool_trace_brief(self):
        c = self._collector()
        c.attach_tool_trace([{
            "step": 1, "action": "tool_calls",
            "calls": [{"name": "bugs", "arguments": {"q": "x" * 500}, "observation": [{"a": 1}]}],
        }])
        self.assertEqual(len(c.tool_calls), 1)
        self.assertEqual(c.tool_calls[0]["name"], "bugs")
        self.assertLess(len(c.tool_calls[0]["arguments"]), 300)

    def test_finalize_persists_and_returns(self):
        c = self._collector("persist")
        rec = finalize_trace(
            c, _Req(), status="ok",
            publisher=LangfusePublisher(enabled=False), store=self.store,
            response={"needs_confirmation": True, "draft_id": "draft-x"},
        )
        self.assertTrue(Path(rec["trace_path"]).exists())
        self.assertTrue(rec["needs_confirmation"])
        self.assertEqual(rec["draft_id"], "draft-x")
        loaded = self.store.get("persist")
        self.assertEqual(loaded["status"], "ok")
        self.assertEqual(loaded["trace_id"], rec["trace_id"])

    def test_store_list_latest_first(self):
        for rid in ("a", "b"):
            finalize_trace(self._collector(rid), _Req(), store=self.store,
                           publisher=LangfusePublisher(enabled=False))
        ids = [r["rid"] for r in self.store.list(limit=10)]
        self.assertIn("a", ids)
        self.assertIn("b", ids)

    # ── client 代理 ──
    def test_proxy_records_usage_and_returns_resp(self):
        c = self._collector("proxy")
        client = wrap_client(_FakeClient(), c)
        resp = client.chat.completions.create(model="m", messages=[], tools=[{"x": 1}])
        self.assertIsNotNone(resp)
        self.assertEqual(len(c.llm_calls), 1)
        self.assertEqual(c.llm_calls[0]["phase"], "react")
        self.assertEqual(c.llm_calls[0]["total_tokens"], 30)

    def test_proxy_phase_inference(self):
        c = self._collector("phase")
        client = wrap_client(_FakeClient(), c)
        client.chat.completions.create(model="m", messages=[], response_format={"type": "json_object"})
        client.chat.completions.create(model="m", messages=[])
        self.assertEqual([x["phase"] for x in c.llm_calls], ["structure", "simple_fallback"])

    def test_proxy_reraises_exception_and_records_error(self):
        c = self._collector("err")
        client = wrap_client(_FakeClient(raise_exc=RuntimeError("boom")), c)
        with self.assertRaises(RuntimeError):
            client.chat.completions.create(model="m", messages=[])
        self.assertIn("boom", c.llm_calls[0]["error"])

    # ── Langfuse 上报 ──
    def test_publisher_disabled(self):
        pub = LangfusePublisher(enabled=False)
        result = pub.publish({"trace_id": "x"})
        self.assertFalse(result["sent"])
        self.assertEqual(result["reason"], "LANGFUSE_ENABLED 未开启")

    def test_publisher_missing_keys(self):
        pub = LangfusePublisher(enabled=True, public_key="", secret_key="")
        result = pub.publish({"trace_id": "x"})
        self.assertFalse(result["sent"])
        self.assertIn("缺少", result["reason"])

    def test_publisher_base_url_alias_and_implicit_enable(self):
        env = {
            "LANGFUSE_BASE_URL": "https://langfuse.example.com/",
            "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
            "LANGFUSE_SECRET_KEY": "sk-lf-test",
        }
        with patch.dict(os.environ, env, clear=True):
            pub = LangfusePublisher()
        self.assertTrue(pub.enabled)
        self.assertEqual(pub.host, "https://langfuse.example.com")
        self.assertTrue(pub.readiness()["ready"])

    def test_publisher_explicit_disable_wins(self):
        env = {
            "LANGFUSE_BASE_URL": "https://langfuse.example.com",
            "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
            "LANGFUSE_SECRET_KEY": "sk-lf-test",
            "LANGFUSE_ENABLED": "false",
        }
        with patch.dict(os.environ, env, clear=True):
            pub = LangfusePublisher()
        self.assertFalse(pub.enabled)
        self.assertIn("未开启", pub.readiness()["reason"])

    def test_build_events_otlp_spans(self):
        c = self._collector("events")
        c.attach_result(type("R", (), {
            "tools_used": ["t"], "react_steps": 1, "quality_attempts": 1,
            "score": 0.9, "score_details": {"ok": True}, "degraded": False,
            "tool_trace": [{"step": 1, "action": "tool_calls", "calls": [
                {"name": "t", "arguments": {}, "observation": {}}
            ]}],
        })())
        c.record_llm_call(model="m", phase="react", prompt_tokens=1,
                          completion_tokens=2, total_tokens=3,
                          latency_sec=0.1, usage_available=True)
        rec = finalize_trace(c, _Req(), store=self.store,
                             publisher=LangfusePublisher(enabled=False))
        payload = LangfusePublisher.build_events(rec)
        spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
        names = [s["name"] for s in spans]
        self.assertEqual(names[0], "testcase-generate")
        self.assertIn("llm:react", names)
        self.assertIn("tool:t", names)
        self.assertTrue(all(s["traceId"] == rec["trace_id"] for s in spans))
        # trace 级属性必须传播到每个 span（v4 按 observation 过滤/聚合）
        for s in spans:
            keys = [a["key"] for a in s["attributes"]]
            self.assertIn("langfuse.trace.name", keys)
            self.assertIn("langfuse.session.id", keys)
        # score 独立成体，不混进 OTLP span
        self.assertNotIn("score-create", names)
        self.assertEqual(LangfusePublisher.build_score(rec)["value"], 0.9)

    def test_attr_string_vs_int(self):
        # 回归：曾把字符串写成 intValue，会被 Langfuse 拒绝
        from app.tracing import _attr
        self.assertEqual(_attr("k", "abc")["value"]["stringValue"], "abc")
        self.assertEqual(_attr("k", "100", int_value=True)["value"]["intValue"], "100")

    def test_proxy_records_llm_input_output(self):
        resp = _FakeResp(
            usage=_FakeUsage(1, 2, 3),
            choices=[_FakeChoice(message=_FakeMessage(content="答案：42"))],
        )
        c = self._collector("io")
        client = wrap_client(_FakeClient(resp=resp), c)
        client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "问题内容"}]
        )
        call = c.llm_calls[0]
        self.assertIn("问题内容", call["input"])
        self.assertIn("答案：42", call["output"])

    def test_proxy_clips_long_llm_text(self):
        resp = _FakeResp(
            usage=_FakeUsage(1, 2, 3),
            choices=[_FakeChoice(message=_FakeMessage(content="答" * (MAX_IO_CHARS + 50)))],
        )
        c = self._collector("clip")
        client = wrap_client(_FakeClient(resp=resp), c)
        client.chat.completions.create(
            model="m",
            messages=[{"role": "user", "content": "问" * (MAX_IO_CHARS + 50)}],
        )
        call = c.llm_calls[0]
        self.assertTrue(call["input"].endswith("...[truncated]"))
        self.assertTrue(call["output"].endswith("...[truncated]"))
        self.assertLessEqual(len(call["input"]), MAX_IO_CHARS + len("...[truncated]"))

    def test_sdk_message_keeps_role_in_input(self):
        """回归：SDK 对象曾因 default=str 变成 Python repr，role 丢失被 Langfuse 当成 User。"""
        @dataclass
        class _Function:
            name: str
            arguments: str

        @dataclass
        class _ToolCall:
            id: str
            function: _Function
            type: str = "function"

        @dataclass
        class _SdkMessage:
            role: str = "assistant"
            content: object = None
            tool_calls: object = None

        tool_call = _ToolCall(
            id="call_1", function=_Function(name="search_history_cases", arguments='{"query":"x"}')
        )
        assistant_msg = _SdkMessage(tool_calls=[tool_call])
        c = self._collector("role")
        client = wrap_client(
            _FakeClient(resp=_FakeResp(usage=_FakeUsage(1, 2, 3),
                                       choices=[_FakeChoice(message=_FakeMessage(content="ok"))])),
            c,
        )
        client.chat.completions.create(
            model="m",
            messages=[{"role": "user", "content": "hi"}, assistant_msg],
        )
        saved = json.loads(c.llm_calls[0]["input"])
        self.assertEqual(saved[1]["role"], "assistant")
        self.assertIsNone(saved[1]["content"])
        self.assertEqual(saved[1]["tool_calls"][0]["function"]["name"], "search_history_cases")
        self.assertNotIn("role='assistant'", c.llm_calls[0]["input"])

    def test_output_tool_calls_keep_structure(self):
        """回归：output 里的 tool_calls 也应结构化，不是 Python repr。"""
        @dataclass
        class _Fn:
            name: str
            arguments: str

        @dataclass
        class _TC:
            id: str
            function: _Fn

        @dataclass
        class _Msg:
            content: object
            tool_calls: object

        resp = _FakeResp(
            usage=_FakeUsage(1, 2, 3),
            choices=[_FakeChoice(message=_Msg(
                content=None,
                tool_calls=[_TC(id="call_2", function=_Fn(name="query_bugs", arguments='{}'))],
            ))],
        )
        c = self._collector("out-tc")
        client = wrap_client(_FakeClient(resp=resp), c)
        client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
        saved = json.loads(c.llm_calls[0]["output"])
        self.assertEqual(saved["tool_calls"][0]["function"]["name"], "query_bugs")
        self.assertNotIn("function=Function", c.llm_calls[0]["output"])

    def test_build_events_generation_has_input_output(self):
        c = self._collector("gen-io")
        c.record_llm_call(
            model="m", phase="react", prompt_tokens=1, completion_tokens=2,
            total_tokens=3, latency_sec=0.1, usage_available=True,
            input_text='[{"role":"user","content":"hi"}]', output_text="answer",
        )
        rec = finalize_trace(c, _Req(), store=self.store,
                             publisher=LangfusePublisher(enabled=False))
        spans = LangfusePublisher.build_events(rec)["resourceSpans"][0]["scopeSpans"][0]["spans"]
        gen = next(s for s in spans if s["name"] == "llm:react")
        attrs = {a["key"]: a["value"]["stringValue"] for a in gen["attributes"]
                 if "stringValue" in a["value"]}
        self.assertEqual(attrs["langfuse.observation.input"], '[{"role":"user","content":"hi"}]')
        self.assertEqual(attrs["langfuse.observation.output"], "answer")

    def test_call_times_treats_at_as_end(self):
        s, e = LangfusePublisher._call_times(
            {"at": "2026-12-07T15:00:02+00:00", "latency_sec": 2.0},
            "2026-12-07T15:00:00+00:00", "2026-12-07T15:00:10+00:00",
        )
        self.assertEqual(int(e) - int(s), 2_000_000_000)

    def test_tool_span_sits_between_llm_calls(self):
        c = self._collector("order")
        c.started_at = "2026-12-07T15:00:00+00:00"
        c.finished_at = "2026-12-07T15:00:10+00:00"
        for _ in range(2):
            c.record_llm_call(
                model="m", phase="react", prompt_tokens=1, completion_tokens=1,
                total_tokens=2, latency_sec=1.0, usage_available=True,
            )
        c.llm_calls[0]["at"] = "2026-12-07T15:00:01+00:00"
        c.llm_calls[1]["at"] = "2026-12-07T15:00:05+00:00"
        c.attach_tool_trace([{
            "step": 1, "action": "tool_calls",
            "calls": [{"name": "t", "arguments": {}, "observation": {}}],
        }])
        c.attach_result(type("R", (), {
            "tools_used": ["t"], "react_steps": 2, "quality_attempts": 1,
            "score": 0.9, "score_details": {}, "degraded": False,
            "tool_trace": [],
        })())
        rec = finalize_trace(c, _Req(), store=self.store,
                             publisher=LangfusePublisher(enabled=False))
        spans = LangfusePublisher.build_events(rec)["resourceSpans"][0]["scopeSpans"][0]["spans"]
        llms = sorted((s for s in spans if s["name"].startswith("llm:")),
                      key=lambda s: int(s["startTimeUnixNano"]))
        tool = next(s for s in spans if s["name"] == "tool:t")
        self.assertEqual(tool["startTimeUnixNano"], llms[0]["endTimeUnixNano"])
        self.assertEqual(tool["endTimeUnixNano"], llms[1]["startTimeUnixNano"])
        self.assertGreater(int(tool["endTimeUnixNano"]), int(tool["startTimeUnixNano"]))

    def test_publish_to_fake_server(self):
        captured = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                captured.append({
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "version": self.headers.get("x-langfuse-ingestion-version"),
                    "body": json.loads(self.rfile.read(length)),
                })
                self.send_response(207)
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.handle_request, daemon=True)
        thread2 = threading.Thread(target=server.handle_request, daemon=True)
        thread.start()
        thread2.start()
        try:
            pub = LangfusePublisher(
                enabled=True, host=f"http://127.0.0.1:{server.server_port}",
                public_key="pk", secret_key="sk",
            )
            rec = {"trace_id": "fake", "started_at": "2026-01-01T00:00:00",
                   "finished_at": "2026-01-01T00:00:01", "status": "ok", "rid": "r",
                   "request": {"requirement": "x", "session_id": "s"}, "llm_calls": [],
                   "tool_calls": [], "score": 0.8, "degraded": False}
            result = pub.publish(rec)
            self.assertTrue(result["sent"])
            self.assertEqual(result["protocol"], "otlp-v4")
            self.assertTrue(result["score_sent"])
            self.assertTrue(captured[0]["auth"].startswith("Basic "))
            self.assertEqual(captured[0]["version"], "4")
            self.assertIn("/otel/v1/traces", captured[0]["path"])
            self.assertIn("resourceSpans", captured[0]["body"])
            self.assertIn("/scores", captured[1]["path"])
            self.assertEqual(captured[1]["body"]["value"], 0.8)
        finally:
            server.server_close()
            thread.join(timeout=2)
            thread2.join(timeout=2)

    def test_publish_server_error_never_raises(self):
        pub = LangfusePublisher(
            enabled=True, host="http://127.0.0.1:1",  # 必定连接失败
            public_key="pk", secret_key="sk", timeout=0.3,
        )
        result = pub.publish({"trace_id": "x", "started_at": "t", "finished_at": "t",
                              "request": {}, "llm_calls": [], "tool_calls": [],
                              "score": None, "degraded": False})
        self.assertFalse(result["sent"])
        self.assertIn("trace_error", result)


if __name__ == "__main__":
    unittest.main()
