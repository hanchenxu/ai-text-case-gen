"""：会话记忆持久化单测。

验证三件事：
- SessionStore 按 ID 隔离、原子落盘、重启能恢复
- API 层：带 session_id 的请求自动取回上一轮 suite；显式 previous_suite 优先
- 存储故障不拖垮生成链路（降级为纯内存）

全部用临时目录，不碰真实 data/sessions/sessions.json。
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.generate import GenerateResult
from app.main import app
from app.memory import SessionStore
from app.schemas.case import TestCase, TestSuite

client = TestClient(app)


def _suite(case_id="TC-001", title="初始用例"):
    return TestSuite(
        requirement="验证客厅灯光开关控制",
        cases=[TestCase(
            case_id=case_id, title=title, preconditions=[],
            steps=["执行操作"], expected_results=["系统响应"],
            priority="P1", requirement_ref="REQ-001",
        )],
    )


def _result(**kwargs):
    defaults = dict(suite=_suite())
    defaults.update(kwargs)
    return GenerateResult(**defaults)


class TestSessionStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "sessions" / "sessions.json"
        self.store = SessionStore(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_set_get_and_isolation(self):
        self.store.set("s1", _suite("TC-001", "会话1的用例"))
        self.store.set("s2", _suite("TC-002", "会话2的用例"))
        self.assertEqual(self.store.get("s1").cases[0].title, "会话1的用例")
        self.assertEqual(self.store.get("s2").cases[0].title, "会话2的用例")
        self.assertIsNone(self.store.get("not-exist"))
        self.assertIsNone(self.store.get(None))

    def test_atomic_flush_no_tmp_left(self):
        self.store.set("s1", _suite())
        self.assertTrue(self.path.exists())
        self.assertFalse(self.path.with_suffix(".json.tmp").exists())
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertIn("s1", payload)
        # C 方案：落盘结构升级为 SessionRecord，用例集在 current 下
        self.assertEqual(payload["s1"]["current"]["cases"][0]["case_id"], "TC-001")
        self.assertEqual(payload["s1"]["history"], [])

    def test_restart_recovers(self):
        """重新构造 store = 模拟服务重启，应能从文件恢复。"""
        self.store.set("s1", _suite("TC-009", "重启前写入"))
        revived = SessionStore(self.path)
        self.assertEqual(revived.get("s1").cases[0].title, "重启前写入")

    def test_corrupted_file_degrades_to_memory(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("{坏掉的 JSON", encoding="utf-8")
        store = SessionStore(self.path)
        self.assertEqual(len(store), 0)
        store.set("s1", _suite())  # 仍可正常写入，不抛
        self.assertIsNotNone(store.get("s1"))


class TestApiSessionRecall(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = SessionStore(Path(self.tmp.name) / "sessions.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_session_id_recalls_previous_suite(self):
        """第二轮只带 session_id，不带 previous_suite → 自动取回上一轮。"""
        self.store.set("session-A", _suite("TC-003", "上一轮的第三条"))
        with patch("app.main.session_store", self.store), \
             patch("app.main.generate_suite", return_value=_result()) as mock_gen, \
             patch("app.main._client"), patch("app.main._model", return_value="test"):
            r = client.post("/generate", json={
                "requirement": "第3条再细化一下", "session_id": "session-A",
            })
        self.assertEqual(r.status_code, 200)
        previous = mock_gen.call_args.kwargs["previous_suite"]
        self.assertIsNotNone(previous)
        self.assertEqual(previous.cases[0].title, "上一轮的第三条")
        self.assertEqual(r.json()["session_id"], "session-A")

    def test_explicit_previous_wins_over_session(self):
        self.store.set("session-A", _suite("TC-003", "store 里的旧用例"))
        explicit = _suite("TC-099", "显式传回的用例")
        with patch("app.main.session_store", self.store), \
             patch("app.main.generate_suite", return_value=_result()) as mock_gen, \
             patch("app.main._client"), patch("app.main._model", return_value="test"):
            r = client.post("/generate", json={
                "requirement": "第3条再细化一下", "session_id": "session-A",
                "previous_suite": explicit.model_dump(mode="json"),
            })
        self.assertEqual(r.status_code, 200)
        previous = mock_gen.call_args.kwargs["previous_suite"]
        self.assertEqual(previous.cases[0].case_id, "TC-099")

    def test_writes_back_even_on_degraded(self):
        """降级 suite 也写回，保证服务端记忆与调用方看到的一致。"""
        degraded_suite = _suite("TC-D01", "降级用例")
        with patch("app.main.session_store", self.store), \
             patch("app.main.generate_suite", return_value=_result(
                 suite=degraded_suite, degraded=True, kind="empty",
             )), patch("app.main._client"), patch("app.main._model", return_value="test"):
            r = client.post("/generate", json={
                "requirement": "第3条再细化一下", "session_id": "session-B",
            })
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.store.get("session-B").cases[0].case_id, "TC-D01")

    def test_no_session_id_keeps_9_2_behavior(self):
        """不传 session_id 时不读写 store，行为与 9.2 一致。"""
        fake_store = MagicMock()
        with patch("app.main.session_store", fake_store), \
             patch("app.main.generate_suite", return_value=_result()) as mock_gen, \
             patch("app.main._client"), patch("app.main._model", return_value="test"):
            r = client.post("/generate", json={"requirement": "验证客厅灯光开关控制"})
        self.assertEqual(r.status_code, 200)
        fake_store.get.assert_not_called()
        fake_store.set.assert_not_called()
        self.assertIsNone(mock_gen.call_args.kwargs["previous_suite"])
        self.assertIsNone(r.json()["session_id"])

    def test_store_write_failure_does_not_break_api(self):
        """落盘失败只告警，本次响应仍正常。"""
        fake_store = MagicMock()
        fake_store.set.side_effect = OSError("磁盘满")
        with patch("app.main.session_store", fake_store), \
             patch("app.main.generate_suite", return_value=_result()), \
             patch("app.main._client"), patch("app.main._model", return_value="test"):
            r = client.post("/generate", json={
                "requirement": "验证客厅灯光开关控制", "session_id": "session-C",
            })
        self.assertEqual(r.status_code, 200)
        self.assertFalse(r.json()["degraded"])


if __name__ == "__main__":
    unittest.main()
