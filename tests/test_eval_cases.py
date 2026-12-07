"""评测集结构单测：不调 API，只校验 50 条数据契约。"""
from __future__ import annotations

import copy
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "validate_cases_15_1", ROOT / "eval" / "validate_cases.py"
)
assert _spec and _spec.loader
validator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(validator)


class EvalCasesTest(unittest.TestCase):
    def setUp(self):
        self.data = validator.load_data()

    def test_real_cases_valid(self):
        self.assertEqual(validator.validate(self.data), [])

    def test_rejects_wrong_count(self):
        data = copy.deepcopy(self.data)
        data["cases"] = data["cases"][:-1]
        errors = validator.validate(data)
        self.assertTrue(any("用例总数应为 50" in e for e in errors))

    def test_rejects_duplicate_ids(self):
        data = copy.deepcopy(self.data)
        data["cases"][-1]["id"] = data["cases"][0]["id"]
        errors = validator.validate(data)
        self.assertTrue(any("id 重复" in e for e in errors))

    def test_rejects_missing_expected_case_points(self):
        data = copy.deepcopy(self.data)
        data["cases"][10].pop("expected_case_points")
        errors = validator.validate(data)
        self.assertTrue(any("eval_11: 缺 expected_case_points" in e for e in errors))

    def test_rejects_empty_point(self):
        data = copy.deepcopy(self.data)
        data["cases"][10]["expected_case_points"] = ["有效点", "  "]
        errors = validator.validate(data)
        self.assertTrue(any("含空项" in e for e in errors))

    def test_rejects_tools_for_ambiguity_and_adversarial(self):
        data = copy.deepcopy(self.data)
        for case in data["cases"]:
            if case["type"] in ("ambiguity", "adversarial"):
                case["expected_tools"] = ["get_api_doc"]
                break
        errors = validator.validate(data)
        self.assertTrue(any("护栏先拦截" in e for e in errors))

    def test_rejects_wrong_distribution(self):
        data = copy.deepcopy(self.data)
        data["cases"][-1]["type"] = "normal"
        errors = validator.validate(data)
        self.assertTrue(any("类型分布应为" in e for e in errors))

    def test_empty_requirement_only_allowed_for_eval_06(self):
        data = copy.deepcopy(self.data)
        other = next(c for c in data["cases"] if c["id"] == "eval_11")
        other["requirement"] = ""
        errors = validator.validate(data)
        self.assertTrue(any("eval_11: inline requirement 为空" in e for e in errors))
        # eval_06 的空需求是合法样本
        self.assertFalse(any("eval_06: inline requirement 为空" in e for e in errors))

    def test_rejects_unknown_tool(self):
        data = copy.deepcopy(self.data)
        data["cases"][10]["expected_tools"] = ["search_nothing"]
        errors = validator.validate(data)
        self.assertTrue(any("含未知工具" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
