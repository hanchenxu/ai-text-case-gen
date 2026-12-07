"""11.3 人工确认 API 单测：暂停 → 恢复 → 定稿写回（零 API）。

用临时 DraftStore / SessionStore 替换全局单例，避免污染真实会话文件。
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.confirm import DraftStore
from app.generate import GenerateResult
from app.main import app
from app.memory import SessionStore
from app.schemas.case import Priority, TestCase, TestSuite

client = TestClient(app)


def _suite(*priorities):
    priorities = priorities or ("P1",)
    return TestSuite(
        requirement="验证客厅灯光控制",
        cases=[
            TestCase(
                case_id=f"TC-{i:03d}", title=f"验证场景{i}",
                steps=["说打开灯"], expected_results=["灯打开成功"],
                priority=Priority(p), requirement_ref="REQ-001",
            )
            for i, p in enumerate(priorities, 1)
        ],
    )


def _result(suite):
    return GenerateResult(suite=suite)


class TestConfirmFlow(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.draft_store = DraftStore(root / "drafts.json")
        self.session_store = SessionStore(root / "sessions.json")
        self.patches = [
            patch("app.main.draft_store", self.draft_store),
            patch("app.main.session_store", self.session_store),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def _generate(self, suite, *, need_confirmation=True, sid="sess-1"):
        payload = {
            "requirement": "验证客厅灯光控制", "session_id": sid,
            "need_confirmation": need_confirmation,
        }
        with patch("app.main.generate_suite", return_value=_result(suite)), \
             patch("app.main._client"), patch("app.main._model", return_value="test"):
            return client.post("/generate", json=payload)

    def test_p0_pauses_and_does_not_write_history(self):
        r = self._generate(_suite("P0", "P1"))
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertTrue(body["needs_confirmation"])
        self.assertIsNotNone(body["draft_id"])
        self.assertEqual(body["high_risk_ids"], ["TC-001"])
        # 关键：暂停时会话历史为空（未定稿）
        self.assertEqual(len(self.session_store.get_history("sess-1")), 0)
        self.assertEqual(len(self.draft_store), 1)

    def test_no_p0_no_pause(self):
        r = self._generate(_suite("P1", "P2"))
        body = r.json()
        self.assertFalse(body["needs_confirmation"])
        self.assertIsNone(body["draft_id"])
        # 无 P0 直接写回历史
        self.assertIsNotNone(self.session_store.get("sess-1"))
        self.assertEqual(len(self.draft_store), 0)

    def test_switch_off_keeps_old_behavior(self):
        r = self._generate(_suite("P0"), need_confirmation=False)
        body = r.json()
        self.assertFalse(body["needs_confirmation"])
        self.assertIsNotNone(self.session_store.get("sess-1"))

    def test_approve_finalizes_and_writes_history(self):
        draft_id = self._generate(_suite("P0", "P1")).json()["draft_id"]
        r = client.post("/confirm", json={
            "draft_id": draft_id, "action": "approve", "note": "看起来没问题",
        })
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "approved")
        self.assertEqual(len(body["suite"]["cases"]), 2)
        self.assertEqual(body["change_events"], 2)  # 首轮整体记 add
        # 定稿后会话有内容、草稿已终态
        self.assertIsNotNone(self.session_store.get("sess-1"))
        self.assertEqual(
            self.draft_store.get(draft_id).status.value, "approved"
        )

    def test_edit_finalizes_edited_suite(self):
        draft_id = self._generate(_suite("P0")).json()["draft_id"]
        edited = _suite("P0", "P2")
        r = client.post("/confirm", json={
            "draft_id": draft_id, "action": "edit",
            "edited_suite": edited.model_dump(mode="json"),
        })
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.json()["suite"]["cases"]), 2)
        self.assertEqual(len(self.session_store.get("sess-1").cases), 2)

    def test_edit_without_suite_returns_400(self):
        draft_id = self._generate(_suite("P0")).json()["draft_id"]
        r = client.post("/confirm", json={"draft_id": draft_id, "action": "edit"})
        self.assertEqual(r.status_code, 400)

    def test_reject_leaves_session_untouched(self):
        draft_id = self._generate(_suite("P0")).json()["draft_id"]
        r = client.post("/confirm", json={"draft_id": draft_id, "action": "reject"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "rejected")
        self.assertIsNone(r.json()["suite"])
        self.assertIsNone(self.session_store.get("sess-1"))

    def test_double_confirm_returns_409(self):
        draft_id = self._generate(_suite("P0")).json()["draft_id"]
        client.post("/confirm", json={"draft_id": draft_id, "action": "approve"})
        r = client.post("/confirm", json={"draft_id": draft_id, "action": "reject"})
        self.assertEqual(r.status_code, 409)

    def test_unknown_draft_returns_404(self):
        r = client.post("/confirm", json={"draft_id": "none", "action": "approve"})
        self.assertEqual(r.status_code, 404)

    def test_list_drafts(self):
        self._generate(_suite("P0"))
        r = client.get("/drafts/sess-1")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["total"], 1)
        self.assertEqual(body["drafts"][0]["status"], "pending")
        self.assertEqual(body["drafts"][0]["high_risk_ids"], ["TC-001"])


if __name__ == "__main__":
    unittest.main()
