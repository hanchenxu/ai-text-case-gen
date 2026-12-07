"""9.4 恢复用例单测：把刚删的用例原样加回来。

覆盖：
1. is_restore_intent 意图识别（含误报防护：正常需求不命中）
2. find_restorable_cases 纯函数（指定 ID / 最近删除 / 幂等 / 无历史）
3. restore_case 确定性恢复（原样内容 + restore 事件 + 不调 LLM）
4. API 恢复分支（命中恢复 / 未命中诊断 / history 可见 restore 事件）
5. 端到端三轮：删除 → 恢复 → 历史查询
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.changes import (
    ChangeEvent, SessionRecord, diff_suites, find_restorable_cases, is_restore_intent,
)
from app.generate import restore_case
from app.main import app
from app.memory import SessionStore
from app.schemas.case import TestCase, TestSuite


def _case(cid, title):
    return TestCase(
        case_id=cid, title=title, preconditions=["设备在线"],
        steps=[f"执行{cid}"], expected_results=[f"{cid}响应"],
        priority="P1", requirement_ref="REQ-001",
    )


def _suite(*cases, requirement="验证客厅灯光控制"):
    return TestSuite(requirement=requirement, cases=list(cases))


TS = "2026-12-03T16:00:00+08:00"


def _record_with_delete(deleted_case, remaining_cases=()):
    """构造一个「刚删除了 deleted_case」的会话记录。"""
    before = _suite(deleted_case, *remaining_cases)
    after = _suite(*remaining_cases) if remaining_cases else _suite(_case("TC-001", "保留"))
    events = diff_suites(before, after, requirement="删除第2条", ts=TS)
    return SessionRecord(current=after, history=events, seq=len(events))


class TestRestoreIntent(unittest.TestCase):
    def test_hits_common_phrases(self):
        for req in ["把刚删的加回来", "恢复 TC-007", "撤销删除 TC-002", "还原 TC-003"]:
            with self.subTest(req=req):
                self.assertTrue(is_restore_intent(req))

    def test_miss_without_delete_signal(self):
        # 有恢复动词但没有「删」也没有 case_id → 可能是正常需求（如恢复出厂设置），
        # 不命中；「还原第3条」也无法定位到 case_id，同样不命中（明确边界）。
        for req in ["验证设备恢复出厂设置", "验证灯光开关控制", "第3条再细化一下", "还原第3条"]:
            with self.subTest(req=req):
                self.assertFalse(is_restore_intent(req))

    def test_hit_with_case_id_even_without_delete_word(self):
        self.assertTrue(is_restore_intent("恢复 TC-007"))


class TestFindRestorableCases(unittest.TestCase):
    def test_none_record_returns_empty(self):
        self.assertEqual(find_restorable_cases(None, "把刚删的加回来"), [])

    def test_finds_latest_delete_before(self):
        target = _case("TC-007", "定时开关控制")
        record = _record_with_delete(target)
        found = find_restorable_cases(record, "把刚删的加回来")
        self.assertEqual([c.case_id for c in found], ["TC-007"])
        self.assertEqual(found[0].title, "定时开关控制")
        self.assertEqual(found[0].steps, ["执行TC-007"])  # 原样，未重新生成

    def test_specified_id_filters(self):
        target = _case("TC-007", "定时开关")
        other = _case("TC-008", "另一个")
        before = _suite(target, other)
        after = _suite(_case("TC-001", "保留"))
        events = diff_suites(before, after, requirement="删除两条", ts=TS)
        record = SessionRecord(current=after, history=events, seq=len(events))
        found = find_restorable_cases(record, "把 TC-008 加回来")
        self.assertEqual([c.case_id for c in found], ["TC-008"])

    def test_idempotent_skips_already_present(self):
        target = _case("TC-007", "定时开关")
        # current 里已经有 TC-007 → 不该再加
        record = SessionRecord(
            current=_suite(_case("TC-001", "保留"), target),
            history=[ChangeEvent(
                seq=1, ts=TS, action="delete", case_id="TC-007",
                before=target, after=None,
            )],
            seq=1,
        )
        self.assertEqual(find_restorable_cases(record, "把刚删的加回来"), [])

    def test_no_delete_history_returns_empty(self):
        record = SessionRecord(current=_suite(_case("TC-001", "1")), history=[], seq=0)
        self.assertEqual(find_restorable_cases(record, "把刚删的加回来"), [])

    def test_picks_most_recent_delete_of_same_id(self):
        old = _case("TC-007", "旧版本")
        new = _case("TC-007", "新版本")
        record = SessionRecord(
            current=_suite(_case("TC-001", "保留")),
            history=[
                ChangeEvent(seq=1, ts=TS, action="delete", case_id="TC-007", before=old),
                ChangeEvent(seq=2, ts="2026-12-03T17:00:00+08:00",
                            action="delete", case_id="TC-007", before=new),
            ],
            seq=2,
        )
        found = find_restorable_cases(record, "把刚删的加回来")
        self.assertEqual(found[0].title, "新版本")


class TestRestoreCase(unittest.TestCase):
    def test_appends_original_case_and_emits_restore_event(self):
        suite = _suite(_case("TC-001", "保留"))
        target = _case("TC-007", "定时开关")
        merged, events = restore_case(suite, [target], "把刚删的加回来", seq_start=5)
        self.assertEqual([c.case_id for c in merged.cases], ["TC-001", "TC-007"])
        self.assertEqual(merged.cases[1].steps, ["执行TC-007"])  # 原样
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].action, "restore")
        self.assertEqual(events[0].seq, 5)
        self.assertIsNone(events[0].before)
        self.assertEqual(events[0].after.title, "定时开关")

    def test_empty_cases_noop(self):
        suite = _suite(_case("TC-001", "保留"))
        merged, events = restore_case(suite, [], "恢复")
        self.assertEqual(len(merged.cases), 1)
        self.assertEqual(events, [])


class TestRestoreAPI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = SessionStore(Path(self.tmp.name) / "sessions.json")

    def tearDown(self):
        self.tmp.cleanup()

    def _client_with_store(self):
        client = TestClient(app)
        return client

    def test_api_restores_and_records_event(self):
        target = _case("TC-007", "定时开关")
        record = _record_with_delete(target)
        # 先写进 store（保留历史）
        self.store.append_events("S-1", record.current, record.history)

        client = TestClient(app)
        # mock 掉 LLM 工厂：恢复分支不该碰它们，碰了就说明走错路
        with patch("app.main.session_store", self.store), \
             patch("app.main.generate_suite", side_effect=AssertionError("恢复不该调生成链路")), \
             patch("app.main._client", side_effect=AssertionError("恢复不该构造 client")), \
             patch("app.main._model", side_effect=AssertionError("恢复不该读 model")):
            r = client.post("/generate", json={
                "requirement": "把刚删的加回来", "session_id": "S-1",
            })
            # history 端点也用同一个 store（否则查的是全局单例）
            hist = client.get("/sessions/S-1/history")

        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["restored_case_ids"], ["TC-007"])
        self.assertEqual(len(data["suite"]["cases"]), 2)
        self.assertEqual(data["suite"]["cases"][1]["title"], "定时开关")

        # history 端点能看到 restore 事件
        actions = [e["action"] for e in hist.json()["events"]]
        self.assertIn("restore", actions)
        restore_event = next(e for e in hist.json()["events"] if e["action"] == "restore")
        self.assertEqual(restore_event["after"]["case_id"], "TC-007")

    def test_api_restore_miss_returns_diagnostic(self):
        # 有会话但没删过东西
        self.store.append_events("S-2", _suite(_case("TC-001", "1")), [])
        client = TestClient(app)
        with patch("app.main.session_store", self.store), \
             patch("app.main.generate_suite", side_effect=AssertionError("未命中也不该调 LLM")):
            r = client.post("/generate", json={
                "requirement": "把刚删的加回来", "session_id": "S-2",
            })
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["restore_miss"])
        self.assertEqual(len(r.json()["suite"]["cases"]), 1)

    def test_api_restore_without_session_returns_400(self):
        client = TestClient(app)
        r = client.post("/generate", json={"requirement": "把刚删的加回来"})
        self.assertEqual(r.status_code, 400)

    def test_end_to_end_delete_then_restore(self):
        """三轮：初始 → 删除 TC-007 → 恢复 → 查历史，全程无 LLM。"""
        all_cases = _suite(_case("TC-001", "开灯"), _case("TC-007", "定时开关"))
        deleted = _suite(_case("TC-001", "开灯"))
        events = diff_suites(all_cases, deleted, requirement="删除第2条", ts=TS)
        self.store.append_events("E2E", deleted, events)

        client = TestClient(app)
        with patch("app.main.session_store", self.store), \
             patch("app.main.generate_suite", side_effect=AssertionError("不该调 LLM")):
            r = client.post("/generate", json={
                "requirement": "把刚删的 TC-007 加回来", "session_id": "E2E",
            })
            hist = client.get("/sessions/E2E/history")

        self.assertEqual(len(r.json()["suite"]["cases"]), 2)
        self.assertEqual(r.json()["restored_case_ids"], ["TC-007"])
        self.assertEqual(hist.json()["total"], 2)  # 1 delete + 1 restore
        self.assertEqual(hist.json()["events"][-1]["action"], "restore")


if __name__ == "__main__":
    unittest.main()
