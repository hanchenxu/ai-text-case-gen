""" 修复：确定性合并（方案 A）单测。

背景：实测 glm-4-flash 在「第3条细化」时只输出细化那 1 条，
其余用例被丢——靠 prompt 让模型「保留其余」不可靠。
merge_suites 用代码保证：同 ID 覆盖、其余保留、新 ID 追加。
"""
import unittest
from unittest.mock import MagicMock, patch

from app.generate import GenerateResult, merge_suites
from app.schemas.case import TestCase, TestSuite


def _case(cid, title):
    return TestCase(
        case_id=cid, title=title, preconditions=[],
        steps=["执行操作"], expected_results=["系统响应"],
        priority="P1", requirement_ref="REQ-001",
    )


def _suite(*cases, requirement="原始需求"):
    return TestSuite(requirement=requirement, cases=list(cases))


class TestMergeSuites(unittest.TestCase):
    def test_same_id_current_overrides(self):
        """细化的那条用本轮版本，其余原样保留。"""
        prev = _suite(_case("TC-001", "标题1"), _case("TC-002", "标题2"), _case("TC-003", "标题3"))
        cur = _suite(_case("TC-003", "标题3细化"), requirement="第3条再细化")
        merged = merge_suites(prev, cur)
        self.assertEqual(len(merged.cases), 3)
        self.assertEqual([c.case_id for c in merged.cases], ["TC-001", "TC-002", "TC-003"])
        self.assertEqual(merged.cases[2].title, "标题3细化")
        self.assertEqual(merged.cases[0].title, "标题1")   # 其余没被丢

    def test_new_id_appended(self):
        prev = _suite(_case("TC-001", "标题1"))
        cur = _suite(_case("TC-002", "新增用例"))
        merged = merge_suites(prev, cur)
        self.assertEqual([c.case_id for c in merged.cases], ["TC-001", "TC-002"])

    def test_keeps_previous_order(self):
        prev = _suite(_case("TC-005", "5"), _case("TC-001", "1"), _case("TC-003", "3"))
        cur = _suite(_case("TC-001", "1细化"), _case("TC-009", "9"))
        merged = merge_suites(prev, cur)
        self.assertEqual(
            [c.case_id for c in merged.cases],
            ["TC-005", "TC-001", "TC-003", "TC-009"],
        )

    def test_uses_current_requirement(self):
        prev = _suite(_case("TC-001", "1"), requirement="原始需求")
        cur = _suite(_case("TC-001", "1细化"), requirement="第1条细化")
        self.assertEqual(merge_suites(prev, cur).requirement, "第1条细化")

    def test_mixed_override_and_new(self):
        """混合场景：部分同 ID 覆盖、部分新 ID 追加、部分上一轮保留。"""
        prev = _suite(_case("TC-001", "1"), _case("TC-002", "2"), _case("TC-003", "3"))
        cur = _suite(_case("TC-002", "2细化"), _case("TC-004", "4新增"))
        merged = merge_suites(prev, cur)
        self.assertEqual([c.case_id for c in merged.cases], ["TC-001", "TC-002", "TC-003", "TC-004"])
        self.assertEqual(merged.cases[1].title, "2细化")   # 覆盖
        self.assertEqual(merged.cases[0].title, "1")       # 保留
        self.assertEqual(merged.cases[3].title, "4新增")   # 追加

    def test_delete_only_ignores_current_rewrites(self):
        """纯删除：LLM 在删除轮顺手重写其余用例，一律不采纳。"""
        prev = _suite(
            _case("TC-001", "原版1"), _case("TC-002", "原版2"), _case("TC-003", "原版3"),
        )
        # LLM 输出：删了 TC-002，但把 TC-001/003 也重写了，还新增了 TC-009
        cur = _suite(
            _case("TC-001", "被LLM改写1"), _case("TC-003", "被LLM改写3"),
            _case("TC-009", "LLM顺手加的"),
        )
        merged = merge_suites(prev, cur, delete_ids={"TC-002"})
        self.assertEqual([c.case_id for c in merged.cases], ["TC-001", "TC-003"])
        self.assertEqual(merged.cases[0].title, "原版1")   # 不是「被LLM改写1」
        self.assertEqual(merged.cases[1].title, "原版3")   # 不是「被LLM改写3」

    def test_delete_only_keeps_previous_requirement(self):
        """纯删除的 requirement 也用上一轮的，不采纳 current。"""
        prev = _suite(_case("TC-001", "1"), _case("TC-002", "2"), requirement="原始需求")
        cur = _suite(_case("TC-001", "1改写"), requirement="第2条删掉")
        merged = merge_suites(prev, cur, delete_ids={"TC-002"})
        self.assertEqual(merged.requirement, "原始需求")

    def test_delete_only_when_llm_still_outputs_deleted_id(self):
        """模型声明删除却仍在输出里带着该 ID——以声明为准剔除。"""
        prev = _suite(_case("TC-001", "1"), _case("TC-002", "2"))
        cur = _suite(_case("TC-001", "1改写"), _case("TC-002", "2还在"))  # 没真删
        merged = merge_suites(prev, cur, delete_ids={"TC-002"})
        self.assertEqual([c.case_id for c in merged.cases], ["TC-001"])
        self.assertEqual(merged.cases[0].title, "1")


class TestMergeInPipeline(unittest.TestCase):
    def test_generate_suite_merges_when_previous_given(self):
        """共享链路里：LLM 只回 1 条，最终返回仍是完整集。"""
        from app import generate as gen_mod

        prev = _suite(_case("TC-001", "1"), _case("TC-002", "2"), _case("TC-003", "3"))
        llm_only = _suite(_case("TC-003", "3细化"))
        fake_agent = MagicMock()
        fake_agent.run.return_value = MagicMock(
            converged=True, answer="用例文本", steps=2, tool_calls_count=1, trace=[],
        )
        with patch.object(gen_mod, "ReActAgent", return_value=fake_agent), \
             patch.object(gen_mod, "guard_answer", return_value=MagicMock(degraded=False)), \
             patch.object(gen_mod, "structure_suite", return_value=(llm_only, {"attempts": 1})):
            result = gen_mod.generate_suite(
                client=MagicMock(), model="test", requirement="第3条再细化一下",
                previous_suite=prev,
            )
        self.assertEqual(len(result.suite.cases), 3)   # 没被 LLM 偷懒丢掉
        self.assertEqual(result.suite.cases[2].title, "3细化")

    def test_delete_declaration_preserves_other_cases_verbatim(self):
        """共享链路：模型声明删 TC-002，即使结构化输出改写了其余用例也不采纳。"""
        from app import generate as gen_mod

        prev = _suite(
            _case("TC-001", "原版1"), _case("TC-002", "原版2"), _case("TC-003", "原版3"),
        )
        llm_out = _suite(
            _case("TC-001", "被改写1"), _case("TC-003", "被改写3"),
        )
        fake_agent = MagicMock()
        fake_agent.run.return_value = MagicMock(
            converged=True,
            answer="【操作】删除 TC-002\n用例文本",  # 删除声明 + 正文
            steps=2, tool_calls_count=0, trace=[],
        )
        with patch.object(gen_mod, "ReActAgent", return_value=fake_agent), \
             patch.object(gen_mod, "guard_answer", return_value=MagicMock(degraded=False)), \
             patch.object(gen_mod, "structure_suite", return_value=(llm_out, {"attempts": 1})):
            result = gen_mod.generate_suite(
                client=MagicMock(), model="test", requirement="请删除第2条亮度调节用例",
                previous_suite=prev,
            )
        self.assertEqual([c.case_id for c in result.suite.cases], ["TC-001", "TC-003"])
        self.assertEqual(result.suite.cases[0].title, "原版1")   # 原样，没被改写
        self.assertEqual(result.suite.cases[1].title, "原版3")
        # diff 只应有 1 条 delete，没有假 update
        self.assertEqual([e.action for e in result.change_events], ["delete"])

    def test_logger_called_at_each_step(self):
        """传入 logger 时，关键步骤都打点（用 mock 断言调用次数）。"""
        from app import generate as gen_mod

        prev = _suite(_case("TC-001", "1"))
        cur = _suite(_case("TC-001", "1细化"))
        fake_agent = MagicMock()
        fake_agent.run.return_value = MagicMock(
            converged=True, answer="用例文本", steps=1, tool_calls_count=0, trace=[],
        )
        logger = MagicMock()
        with patch.object(gen_mod, "ReActAgent", return_value=fake_agent), \
             patch.object(gen_mod, "guard_answer", return_value=MagicMock(degraded=False)), \
             patch.object(gen_mod, "structure_suite", return_value=(cur, {"attempts": 1})):
            gen_mod.generate_suite(
                client=MagicMock(), model="test", requirement="第1条再细化一下",
                previous_suite=prev, logger=logger,
            )
        steps = [call.args[0] for call in logger.step.call_args_list]
        self.assertIn("1", steps)   # 入口参数
        self.assertIn("2", steps)   # 入口护栏
        self.assertIn("3", steps)   # question
        self.assertIn("4", steps)   # ReAct
        self.assertIn("5", steps)   # 出口护栏
        self.assertIn("6", steps)   # 结构化
        self.assertIn("7", steps)   # 合并
        self.assertIn("8", steps)   # 完成
        logger.section.assert_called_once()


if __name__ == "__main__":
    unittest.main()
