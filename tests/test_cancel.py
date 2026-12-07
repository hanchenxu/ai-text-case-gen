"""用户取消机制单测：令牌/注册表/锁竞态/检查点/API 事件（零真实 API）。"""
import json
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.cancel import CancellationToken, GenerationCancelled, cancel_registry
from app.errors import ErrorKind, classify_error
from app.main import app
from app.stream import EventBus, StreamEvent

client = TestClient(app)


def _parse_sse(text: str):
    out = []
    for block in text.strip().split("\n\n"):
        ev = data = None
        for line in block.strip().splitlines():
            if line.startswith("event: "):
                ev = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        if ev and data:
            out.append((ev, data))
    return out


class TestCancellationToken(unittest.TestCase):
    def test_cancel_is_idempotent(self):
        token = CancellationToken("abc")
        self.assertFalse(token.cancelled)
        self.assertTrue(token.cancel())    # 首次 True
        self.assertTrue(token.cancelled)
        self.assertFalse(token.cancel())   # 重复 False

    def test_raise_if_cancelled(self):
        token = CancellationToken("abc")
        token.raise_if_cancelled()         # 未取消不抛
        token.cancel()
        with self.assertRaises(GenerationCancelled) as ctx:
            token.raise_if_cancelled()
        self.assertEqual(ctx.exception.rid, "abc")

    def test_concurrent_cancel_only_first_true(self):
        token = CancellationToken("abc")
        results = []
        barrier = threading.Barrier(8)

        def worker():
            barrier.wait()
            results.append(token.cancel())

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=2)
        self.assertEqual(results.count(True), 1)
        self.assertEqual(results.count(False), 7)


class TestCancelRegistry(unittest.TestCase):
    def setUp(self):
        self.rid = f"test-{time.time_ns()}"
        self.token = CancellationToken(self.rid)

    def tearDown(self):
        cancel_registry.unregister(self.rid)

    def test_register_get_cancel_unregister(self):
        cancel_registry.register(self.token)
        self.assertTrue(cancel_registry.has(self.rid))
        self.assertIs(cancel_registry.get(self.rid), self.token)
        cancel_registry.cancel(self.rid)
        self.assertTrue(self.token.cancelled)
        self.assertIs(cancel_registry.unregister(self.rid), self.token)
        self.assertIsNone(cancel_registry.get(self.rid))
        self.assertFalse(cancel_registry.has(self.rid))

    def test_cancel_unknown_rid_returns_false(self):
        self.assertFalse(cancel_registry.cancel("no-such-rid"))


class TestEventBusLock(unittest.TestCase):
    def test_close_wins_race_with_emit(self):
        """强制制造 TOCTOU 窗口：emit 已进入 put 但被阻塞，close 并发到来。

        没有锁时 close 会先把 DONE 入队 → 事件排在哨兵之后被丢弃；
        有锁时 close 必须等 emit 完成 → 事件在 DONE 之前，正常消费。
        """
        bus = EventBus()
        entered = threading.Event()
        release = threading.Event()
        orig_put = bus._q.put

        def slow_put(item):
            if item is not bus._DONE:
                entered.set()
                release.wait(timeout=2)
            orig_put(item)

        bus._q.put = slow_put
        got = []

        def consumer():
            got.extend(e.phase for e in bus.events())

        t_consume = threading.Thread(target=consumer, daemon=True)
        t_consume.start()

        def emitter():
            bus.emit(StreamEvent(phase="step", n="1"))

        t_emit = threading.Thread(target=emitter, daemon=True)
        t_emit.start()
        self.assertTrue(entered.wait(timeout=2), "emit 未进入 put")

        t_close = threading.Thread(target=bus.close, daemon=True)
        t_close.start()
        time.sleep(0.05)                      # 给 close 时间撞到锁
        release.set()                         # 放行 emit

        for t in (t_emit, t_close, t_consume):
            t.join(timeout=3)
        # DONE 哨兵不进 got（events() 遇它就 return），所以正确结果只有 step 一条：
        # 说明事件排在哨兵**之前**被消费了——没被 TOCTOU 丢掉。
        self.assertEqual(got, ["step"])

    def test_emit_after_close_is_noop(self):
        bus = EventBus()
        bus.emit(StreamEvent(phase="start"))
        bus.close()
        bus.emit(StreamEvent(phase="step"))
        self.assertEqual([e.phase for e in bus.events()], ["start"])


class TestCancellationClassification(unittest.TestCase):
    def test_cancelled_is_not_a_failure(self):
        info = classify_error(GenerationCancelled("abc"))
        self.assertEqual(info.kind, ErrorKind.CANCELLED)
        self.assertEqual(info.http_status, 499)
        self.assertFalse(info.retryable)
        self.assertIn("取消", info.user_message)


class TestFallbackRespectsCancel(unittest.TestCase):
    def test_pre_cancelled_skips_generate(self):
        from app.fallback import generate_with_fallback
        from app.generate import GenerateResult

        token = CancellationToken("abc")
        token.cancel()
        fn = MagicMock(return_value=GenerateResult(suite=MagicMock()))
        with self.assertRaises(GenerationCancelled):
            generate_with_fallback(
                fn, client=MagicMock(), model="m", requirement="需求",
                fallback=True, cancel_token=token,
            )
        fn.assert_not_called()

    def test_cancel_from_generate_is_not_retried(self):
        from app.fallback import generate_with_fallback

        token = CancellationToken("abc")
        fn = MagicMock(side_effect=GenerationCancelled("abc"))
        with self.assertRaises(GenerationCancelled):
            generate_with_fallback(
                fn, client=MagicMock(), model="m", requirement="需求",
                fallback=True, retries=2, cancel_token=token,
            )
        self.assertEqual(fn.call_count, 1)   # 没有重试、没有降级


class TestCancelAPI(unittest.TestCase):
    def test_cancel_unknown_rid_returns_404(self):
        r = client.post("/cancel", json={"rid": "no-such-rid"})
        self.assertEqual(r.status_code, 404)

    def test_sse_emits_cancelled_event_and_skips_write(self):
        rid_holder = {}

        def fake_run(req, trace, cancel_token=None):
            rid_holder["rid"] = trace.rid
            cancel_token.cancel()
            cancel_token.raise_if_cancelled()

        with patch("app.main._run_generate", side_effect=fake_run), \
             patch("app.main.session_store.append_events") as append:
            r = client.post("/generate/stream", json={
                "requirement": "取消测试", "session_id": "cancel-test-write",
            })
        pairs = _parse_sse(r.text)
        phases = [p for p, _ in pairs]
        self.assertIn("cancelled", phases)
        self.assertNotIn("result", phases)
        self.assertNotIn("error", phases)
        append.assert_not_called()              # 取消不写会话历史
        self.assertIsNone(cancel_registry.get(rid_holder["rid"]))  # 已注销

    def test_cancel_endpoint_signals_running_stream(self):
        """真实走一遍：启动流式 → 拿 rid → POST /cancel → 收到 cancelled 事件。"""
        started = threading.Event()
        proceed = threading.Event()

        def slow_run(req, trace, cancel_token=None):
            started.set()
            for _ in range(200):                 # 等取消信号，最多 2 秒
                if cancel_token and cancel_token.cancelled:
                    cancel_token.raise_if_cancelled()
                time.sleep(0.01)
            proceed.set()

        captured = {}

        def call_stream():
            r = client.post("/generate/stream", json={"requirement": "取消集成测试"})
            captured["text"] = r.text

        with patch("app.main._run_generate", side_effect=slow_run):
            t = threading.Thread(target=call_stream, daemon=True)
            t.start()
            self.assertTrue(started.wait(timeout=3))

            # 从注册表取 rid（与 SSE 事件里的 rid 同源）
            with cancel_registry._lock:
                rids = list(cancel_registry._tokens.keys())
            self.assertEqual(len(rids), 1)
            rid = rids[0]

            resp = client.post("/cancel", json={"rid": rid})
            self.assertEqual(resp.status_code, 200)
            self.assertTrue(resp.json()["cancelled"])
            t.join(timeout=5)

            phases = [p for p, _ in _parse_sse(captured.get("text", ""))]
            self.assertIn("cancelled", phases)
            self.assertNotIn("result", phases)

            # 重复取消幂等（此时注册表可能已注销 → 404 也算正确；这里只断言不 500）
            again = client.post("/cancel", json={"rid": rid})
            self.assertIn(again.status_code, (200, 404))


if __name__ == "__main__":
    unittest.main()
