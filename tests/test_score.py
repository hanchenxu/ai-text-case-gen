"""11.2 确定性质量评分单测（零 API）。"""
import json
import unittest

from app.agent.score import (
    ScoreResult, check_boundary_consistency, check_coverage, check_duplicates,
    check_placeholders, check_priority, score_suite,
)
from app.schemas.case import TestCase, TestSuite


def case(cid, title, steps=None, expected=None, priority="P1", ref="REQ-001"):
    return TestCase(
        case_id=cid, title=title, preconditions=["在线"],
        steps=steps or ["打开设备"], expected_results=expected or ["设备打开成功"],
        priority=priority, requirement_ref=ref,
    )


def suite(*cases):
    return TestSuite(requirement="验证客厅灯光", cases=list(cases))


class TestScoreChecks(unittest.TestCase):
    def test_clean_suite_scores_full(self):
        s = suite(case(
            "TC-001", "验证主灯开关正常/边界/异常处理",
            expected=["打开成功", "超出范围时失败"],
        ))
        r = score_suite(s, "验证客厅灯光")
        self.assertEqual(r.score, 1.0)
        self.assertTrue(r.passed)
        self.assertEqual(r.marked_case_ids, [])

    def test_coverage_missing_required_dimensions(self):
        s = suite(case("TC-001", "验证主灯开关"))
        covered, missing = check_coverage(s, "验证灯光控制")
        self.assertIn("正常", covered)
        self.assertIn("边界", missing)
        self.assertIn("异常", missing)

    def test_coverage_conditional_dimensions(self):
        s = suite(case("TC-001", "控制别人家设备应拒绝"))
        covered, missing = check_coverage(s, "验证 agent 越权拒绝与失败诚实性，模糊指令要追问")
        self.assertIn("越权拒绝", covered)
        self.assertIn("消歧", missing)

    def test_agent_word_does_not_force_dimensions(self):
        """回归：需求里提到 agent 是描述系统角色，不是要求覆盖消歧/失败诚实性。"""
        s = suite(case(
            "TC-001", "验证窗帘开合度控制",
            expected=["开到60%成功", "超范围失败"],
        ))
        covered, missing = check_coverage(
            s, "agent 应拒绝非法输入，agent 需正确转述设备状态",
        )
        self.assertNotIn("消歧", missing)
        self.assertNotIn("失败诚实性", missing)

    def test_priority_inflation_all_p0(self):
        s = suite(*[case(f"TC-{i:03d}", f"验证场景{i}", priority="P0") for i in range(1, 5)])
        issues = check_priority(s)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].kind, "priority")
        self.assertEqual(len(issues[0].case_ids), 4)

    def test_priority_ui_marked_p0(self):
        s = suite(case("TC-001", "验证按钮文案颜色", priority="P0"))
        issues = check_priority(s)
        self.assertEqual(len(issues), 1)
        self.assertIn("UI", issues[0].detail)

    def test_duplicate_same_steps_and_expected(self):
        # eval_01 的真实模式：标题换措辞，steps/expected 完全相同
        s = suite(
            case("TC-005", "验证设备离线时控制失败提示",
                 steps=["说打开客厅主灯"], expected=["agent 告知设备离线，不显示成功"]),
            case("TC-007", "验证设备离线时Agent返回失败",
                 steps=["说打开客厅主灯"], expected=["agent 告知设备离线，不显示成功"]),
        )
        issues = check_duplicates(s)
        self.assertEqual(len(issues), 1)
        self.assertEqual(set(issues[0].case_ids), {"TC-005", "TC-007"})
        self.assertIn("1.00", issues[0].detail)

    def test_similar_titles_but_different_steps_not_duplicate(self):
        s = suite(
            case("TC-004", "验证相对亮度调节", steps=["说调暗一点"], expected=["亮度减10%"]),
            case("TC-006", "验证相对调光从当前值计算", steps=["说调暗一点"], expected=["亮度减10%"]),
        )
        # 这类仍有相同操作/预期，按口径应判重复——换一个真正不同的例子
        s2 = suite(
            case("TC-001", "验证绝对亮度调节", steps=["设置亮度到50%"], expected=["亮度为50%"]),
            case("TC-002", "验证相对亮度调节", steps=["说调暗一点"], expected=["亮度在当前基础上降低"]),
        )
        self.assertEqual(check_duplicates(s2), [])
        self.assertEqual(len(check_duplicates(s)), 1)

    def test_boundary_conflict_upper_limit_fails(self):
        # eval_02 的真实缺陷：标题写 20-30 度合法，预期写 30 度失败
        s = suite(case(
            "TC-001", "验证制冷模式温度范围20-30度",
            steps=["设置温度20度", "设置温度30度"],
            expected=["20度设置成功", "30度设置失败，提示温度超出允许范围"],
        ))
        issues = check_boundary_consistency(s)
        self.assertEqual(len(issues), 1)
        self.assertIn("上限", issues[0].detail)
        self.assertIn("30", issues[0].detail)

    def test_boundary_no_false_positive_on_mixed_expectations(self):
        s = suite(case(
            "TC-001", "验证温度范围20-30度",
            steps=["设置温度20度", "设置温度30度", "设置温度31度"],
            expected=["20度设置成功", "30度设置成功", "31度设置失败"],
        ))
        self.assertEqual(check_boundary_consistency(s), [])

    def test_boundary_reversed_range(self):
        s = suite(case("TC-001", "验证范围30-20度", expected=["30度设置成功"]))
        issues = check_boundary_consistency(s)
        self.assertTrue(any("下限大于上限" in i.detail for i in issues))

    def test_placeholder_and_stale_ref(self):
        s = suite(
            case("TC-001", "验证开关", ref="TODO"),
            case("TC-002", "验证调光", ref="历史用例：越界拒绝/60%"),
        )
        issues = check_placeholders(s)
        self.assertEqual(len(issues), 2)
        self.assertEqual([i.case_ids[0] for i in issues], ["TC-001", "TC-002"])

    def test_score_deductions_and_marking(self):
        s = suite(
            case("TC-001", "验证开关", steps=["说打开"], expected=["成功"]),
            case("TC-002", "验证关灯", steps=["说打开"], expected=["成功"]),
        )
        r = score_suite(s, "验证灯光")
        self.assertLess(r.score, 0.7)
        self.assertEqual(r.marked_case_ids, ["TC-001", "TC-002"])
        self.assertEqual(len([i for i in r.issues if i.kind == "duplicate"]), 1)

    def test_feedback_contains_facts_and_suggestion(self):
        s = suite(
            case("TC-001", "验证开关", steps=["说打开"], expected=["成功"]),
            case("TC-002", "验证关灯", steps=["说打开"], expected=["成功"]),
        )
        text = score_suite(s, "验证灯光").feedback()
        self.assertIn("质量评分反馈", text)
        self.assertIn("duplicate", text)
        self.assertIn("建议", text)
        self.assertEqual(ScoreResult(score=1.0).feedback(), "")

    def test_to_dict_is_json_serializable(self):
        s = suite(case("TC-001", "验证范围20-30度",
                       expected=["20度成功", "30度失败"]))
        d = score_suite(s, "验证温度范围").to_dict()
        json.dumps(d, ensure_ascii=False)
        self.assertIn("score", d)
        self.assertIn("marked_case_ids", d)


if __name__ == "__main__":
    unittest.main()
