"""11.3 人工确认节点单测：草稿状态机 + 高风险判定（零 API）。"""
import tempfile
import unittest
from pathlib import Path

from app.confirm import (
    DraftAction, DraftConflict, DraftStatus, DraftStore, detect_high_risk,
)
from app.schemas.case import Priority, TestCase, TestSuite


def case(cid, priority="P1"):
    return TestCase(
        case_id=cid, title=f"用例{cid}", steps=["打开设备"],
        expected_results=["成功"], priority=Priority(priority), requirement_ref="REQ-001",
    )


def suite(*cases):
    return TestSuite(requirement="验证灯光控制", cases=list(cases))


class TestHighRisk(unittest.TestCase):
    def test_only_p0_triggers(self):
        s = suite(case("TC-001", "P0"), case("TC-002", "P1"), case("TC-003", "P0"))
        self.assertEqual(detect_high_risk(s), ["TC-001", "TC-003"])

    def test_no_p0_no_confirmation(self):
        self.assertEqual(detect_high_risk(suite(case("TC-001", "P1"))), [])


class TestDraftStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = DraftStore(Path(self.tmp.name) / "drafts.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_create_snapshot_high_risk(self):
        d = self.store.create(requirement="验证灯光", suite=suite(case("TC-001", "P0")))
        self.assertEqual(d.status, DraftStatus.PENDING)
        self.assertEqual(d.high_risk_ids, ["TC-001"])
        self.assertIsNone(d.final_suite)
        self.assertEqual(len(self.store), 1)

    def test_approve_final_equals_draft(self):
        s = suite(case("TC-001", "P0"))
        d = self.store.create(requirement="验证灯光", suite=s)
        done = self.store.decide(d.draft_id, DraftAction.APPROVE, note="OK")
        self.assertEqual(done.status, DraftStatus.APPROVED)
        self.assertEqual(done.final_suite, s)
        self.assertEqual(done.decision_note, "OK")
        self.assertIsNotNone(done.decided_at)

    def test_reject_no_final(self):
        d = self.store.create(requirement="验证灯光", suite=suite(case("TC-001", "P0")))
        done = self.store.decide(d.draft_id, DraftAction.REJECT)
        self.assertEqual(done.status, DraftStatus.REJECTED)
        self.assertIsNone(done.final_suite)

    def test_edit_uses_edited_suite(self):
        d = self.store.create(requirement="验证灯光", suite=suite(case("TC-001", "P0")))
        edited = suite(case("TC-001", "P0"), case("TC-002", "P2"))
        done = self.store.decide(d.draft_id, DraftAction.EDIT, edited_suite=edited)
        self.assertEqual(done.status, DraftStatus.APPROVED)
        self.assertEqual(len(done.final_suite.cases), 2)
        self.assertEqual(done.suite, suite(case("TC-001", "P0")))  # 草稿快照不变

    def test_edit_without_suite_rejected(self):
        d = self.store.create(requirement="验证灯光", suite=suite(case("TC-001", "P0")))
        with self.assertRaises(DraftConflict):
            self.store.decide(d.draft_id, DraftAction.EDIT)

    def test_double_decide_conflict(self):
        d = self.store.create(requirement="验证灯光", suite=suite(case("TC-001", "P0")))
        self.store.decide(d.draft_id, DraftAction.APPROVE)
        with self.assertRaises(DraftConflict):
            self.store.decide(d.draft_id, DraftAction.REJECT)

    def test_unknown_draft_conflict(self):
        with self.assertRaises(DraftConflict):
            self.store.decide("no-such-id", DraftAction.APPROVE)

    def test_persistence_across_restart(self):
        d = self.store.create(
            requirement="验证灯光", suite=suite(case("TC-001", "P0")), session_id="s1",
        )
        self.store.decide(d.draft_id, DraftAction.APPROVE)
        reloaded = DraftStore(Path(self.tmp.name) / "drafts.json")
        self.assertEqual(reloaded.get(d.draft_id).status, DraftStatus.APPROVED)

    def test_pending_for_session(self):
        d1 = self.store.create(
            requirement="r1", suite=suite(case("TC-001", "P0")), session_id="s1",
        )
        self.store.create(
            requirement="r2", suite=suite(case("TC-002", "P0")), session_id="s2",
        )
        self.assertEqual(self.store.pending_for_session("s1").draft_id, d1.draft_id)
        self.assertEqual(len(self.store.list_by_session("s1")), 1)
        self.store.decide(d1.draft_id, DraftAction.APPROVE)
        self.assertIsNone(self.store.pending_for_session("s1"))


if __name__ == "__main__":
    unittest.main()
