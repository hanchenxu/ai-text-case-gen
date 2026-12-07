"""C 方案：变更历史单测。

覆盖四层：
1. diff 引擎（增删改、首轮、同内容无事件）
2. 动作声明解析与剥离
3. SessionStore 历史追加 + 旧格式升级 + 时间过滤
4. API history 端点（结构化 JSON，可断言）
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.changes import (
    ChangeEvent, SessionRecord, diff_suites,
    parse_delete_actions, strip_action_lines,
)
from app.generate import merge_suites
from app.memory import SessionStore
from app.schemas.case import TestCase, TestSuite


def _case(cid, title):
    return TestCase(
        case_id=cid, title=title, preconditions=[],
        steps=["执行操作"], expected_results=["系统响应"],
        priority="P1", requirement_ref="REQ-001",
    )


def _suite(*cases, requirement="原始需求"):
    return TestSuite(requirement=requirement, cases=list(cases))


TS = "2026-12-03T10:00:00+08:00"


class TestDiffSuites(unittest.TestCase):
    def test_add_event(self):
        prev = _suite(_case("TC-001", "标题1"))
        cur = _suite(_case("TC-001", "标题1"), _case("TC-002", "新增"))
        events = diff_suites(prev, cur, requirement="加一条", ts=TS)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].action, "add")
        self.assertEqual(events[0].case_id, "TC-002")
        self.assertIsNone(events[0].before)
        self.assertEqual(events[0].after.title, "新增")
        self.assertEqual(events[0].requirement, "加一条")

    def test_delete_event_carries_full_before(self):
        """删除事件必须带完整 before，供「把刚删的加回来」使用。"""
        prev = _suite(_case("TC-001", "标题1"), _case("TC-007", "定时开关"))
        cur = _suite(_case("TC-001", "标题1"))
        events = diff_suites(prev, cur, ts=TS)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].action, "delete")
        self.assertEqual(events[0].case_id, "TC-007")
        self.assertIsNone(events[0].after)
        self.assertEqual(events[0].before.title, "定时开关")
        self.assertEqual(events[0].before.steps, ["执行操作"])

    def test_update_event_carries_both(self):
        prev = _suite(_case("TC-003", "原始"))
        cur = _suite(_case("TC-003", "细化"))
        events = diff_suites(prev, cur, ts=TS)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].action, "update")
        self.assertEqual(events[0].before.title, "原始")
        self.assertEqual(events[0].after.title, "细化")

    def test_identical_suites_produce_no_events(self):
        suite = _suite(_case("TC-001", "标题1"))
        self.assertEqual(diff_suites(suite, suite, ts=TS), [])

    def test_first_round_records_all_as_add(self):
        cur = _suite(_case("TC-001", "1"), _case("TC-002", "2"))
        events = diff_suites(None, cur, ts=TS)
        self.assertEqual([e.action for e in events], ["add", "add"])

    def test_seq_starts_from_given(self):
        prev = _suite(_case("TC-001", "1"))
        cur = _suite(_case("TC-001", "1改"))
        events = diff_suites(prev, cur, ts=TS, seq_start=5)
        self.assertEqual(events[0].seq, 5)

    def test_mixed_actions_order(self):
        """先 delete（按旧顺序），再 add/update（按新顺序）——可预测。"""
        prev = _suite(_case("TC-001", "1"), _case("TC-002", "2"), _case("TC-003", "3"))
        cur = _suite(_case("TC-001", "1改"), _case("TC-004", "4"))
        events = diff_suites(prev, cur, ts=TS)
        self.assertEqual(
            [(e.action, e.case_id) for e in events],
            [("delete", "TC-002"), ("delete", "TC-003"),
             ("update", "TC-001"), ("add", "TC-004")],
        )


class TestActionParsing(unittest.TestCase):
    def test_parse_delete_single_and_multiple(self):
        self.assertEqual(
            parse_delete_actions("【操作】删除 TC-007\n以下是用例..."), {"TC-007"}
        )
        self.assertEqual(
            parse_delete_actions("【操作】删除 TC-007, TC-008\n正文"), {"TC-007", "TC-008"}
        )

    def test_no_false_positive_from_case_title(self):
        """用例标题里含「删除」不算指令——只认【操作】标记。"""
        self.assertEqual(parse_delete_actions("TC-001 验证系统拒绝删除操作"), set())

    def test_strip_action_lines(self):
        raw = "【操作】删除 TC-007\nTC-001 验证开关\n步骤：点击"
        cleaned = strip_action_lines(raw)
        self.assertNotIn("【操作】", cleaned)
        self.assertIn("TC-001 验证开关", cleaned)

    def test_merge_with_delete_ids(self):
        prev = _suite(_case("TC-001", "1"), _case("TC-007", "定时"))
        cur = _suite(_case("TC-001", "1"))  # 模型没输出 TC-007
        merged = merge_suites(prev, cur, delete_ids={"TC-007"})
        self.assertEqual([c.case_id for c in merged.cases], ["TC-001"])

    def test_delete_wins_even_if_model_still_outputs_it(self):
        """声明删除优先：模型又输出了被删 ID 也要剔除。"""
        prev = _suite(_case("TC-001", "1"), _case("TC-007", "定时"))
        cur = _suite(_case("TC-001", "1"), _case("TC-007", "定时"))
        merged = merge_suites(prev, cur, delete_ids={"TC-007"})
        self.assertEqual([c.case_id for c in merged.cases], ["TC-001"])

    def test_no_delete_ids_preserves_old_behavior(self):
        """不传 delete_ids 时与 9.3 完全一致（旧调用方零影响）。"""
        prev = _suite(_case("TC-001", "1"), _case("TC-007", "定时"))
        cur = _suite(_case("TC-001", "1"))
        merged = merge_suites(prev, cur)
        self.assertEqual([c.case_id for c in merged.cases], ["TC-001", "TC-007"])


class TestSessionStoreHistory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "sessions.json"
        self.store = SessionStore(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_append_events_assigns_seq_and_updates_current(self):
        self.store.set("s1", _suite(_case("TC-001", "1")))
        ev = ChangeEvent(seq=99, ts=TS, action="add", case_id="TC-002", after=_case("TC-002", "2"))
        self.store.append_events("s1", _suite(_case("TC-001", "1"), _case("TC-002", "2")), [ev])
        record = self.store.get_record("s1")
        self.assertEqual(record.seq, 1)
        self.assertEqual(record.history[0].seq, 1)  # store 重新分配，忽略传入的 99
        self.assertEqual(len(record.current.cases), 2)

    def test_history_filtered_by_time_window(self):
        self.store.set("s1", _suite(_case("TC-001", "1")))
        early = ChangeEvent(seq=1, ts="2026-12-03T08:00:00+08:00",
                            action="add", case_id="TC-001")
        late = ChangeEvent(seq=2, ts="2026-12-03T14:00:00+08:00",
                           action="delete", case_id="TC-002")
        self.store.append_events("s1", _suite(_case("TC-001", "1")), [early, late])

        morning = self.store.get_history("s1", since="2026-12-03T00:00:00+08:00",
                                         until="2026-12-03T12:00:00+08:00")
        self.assertEqual([e.case_id for e in morning], ["TC-001"])
        all_events = self.store.get_history("s1")
        self.assertEqual(len(all_events), 2)

    def test_old_format_upgraded_on_load(self):
        """旧 sessions.json（value 直接是 TestSuite）能自动升级。"""
        old_payload = {"old-s1": _suite(_case("TC-001", "1")).model_dump(mode="json")}
        self.path.write_text(json.dumps(old_payload, ensure_ascii=False), encoding="utf-8")
        revived = SessionStore(self.path)
        self.assertEqual(revived.get("old-s1").cases[0].case_id, "TC-001")
        self.assertEqual(revived.get_record("old-s1").history, [])

    def test_restart_recovers_history(self):
        self.store.set("s1", _suite(_case("TC-001", "1")))
        ev = ChangeEvent(seq=1, ts=TS, action="add", case_id="TC-001")
        self.store.append_events("s1", _suite(_case("TC-001", "1")), [ev])
        revived = SessionStore(self.path)
        self.assertEqual(len(revived.get_history("s1")), 1)
        self.assertEqual(revived.get_history("s1")[0].action, "add")


class TestHistoryEndpoint(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "sessions.json"
        self.store = SessionStore(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_get_history_returns_structured_json(self):
        self.store.set("api-s1", _suite(_case("TC-001", "1")))
        ev = ChangeEvent(seq=1, ts=TS, action="delete", case_id="TC-007",
                         before=_case("TC-007", "定时"))
        self.store.append_events("api-s1", _suite(_case("TC-001", "1")), [ev])

        from app.main import app
        client = TestClient(app)
        with patch("app.main.session_store", self.store):
            resp = client.get("/sessions/api-s1/history")

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["session_id"], "api-s1")
        self.assertEqual(data["total"], 1)
        self.assertEqual(data["events"][0]["action"], "delete")
        self.assertEqual(data["events"][0]["before"]["title"], "定时")

    def test_history_unknown_session_returns_empty(self):
        from app.main import app
        client = TestClient(app)
        with patch("app.main.session_store", self.store):
            resp = client.get("/sessions/no-such/history")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["total"], 0)


if __name__ == "__main__":
    unittest.main()
