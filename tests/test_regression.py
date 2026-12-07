"""15.3 一键回归评测脚本单测：版本快照 / 指标对比 / 逐条回退。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import regression as reg


def _metrics(version: str, values: dict, per_case: dict | None = None) -> dict:
    return {"version": version, "values": values, "per_case": per_case or {}}


class TestCompareMetrics(unittest.TestCase):
    def test_higher_is_better_direction(self):
        base = _metrics("v1", {"judge.mean_score_0_2": 1.0})
        target = _metrics("v2", {"judge.mean_score_0_2": 1.2})
        comp = reg.compare_metrics(base, target)
        row = next(r for r in comp["rows"] if r["key"] == "judge.mean_score_0_2")
        self.assertEqual(row["status"], "up")
        self.assertEqual(row["delta"], 0.2)
        self.assertFalse(comp["has_regression"])

    def test_lower_is_better_direction(self):
        base = _metrics("v1", {"calibration.mae_0_2": 0.5})
        target = _metrics("v2", {"calibration.mae_0_2": 0.3})
        comp = reg.compare_metrics(base, target)
        row = next(r for r in comp["rows"] if r["key"] == "calibration.mae_0_2")
        self.assertEqual(row["status"], "up")  # MAE 下降是改善
        target2 = _metrics("v2", {"calibration.mae_0_2": 0.7})
        comp2 = reg.compare_metrics(base, target2)
        row2 = next(r for r in comp2["rows"] if r["key"] == "calibration.mae_0_2")
        self.assertEqual(row2["status"], "down")

    def test_small_delta_is_flat(self):
        base = _metrics("v1", {"judge.mean_score_0_2": 1.0})
        target = _metrics("v2", {"judge.mean_score_0_2": 1.01})
        comp = reg.compare_metrics(base, target)
        row = next(r for r in comp["rows"] if r["key"] == "judge.mean_score_0_2")
        self.assertEqual(row["status"], "flat")

    def test_missing_metric_is_unavailable_not_regression(self):
        comp = reg.compare_metrics(_metrics("v1", {}), _metrics("v2", {}))
        self.assertTrue(all(r["status"] == "unavailable" for r in comp["rows"]))
        self.assertFalse(comp["has_regression"])

    def test_single_case_regression_not_diluted_by_mean(self):
        """核心：均值持平，单条大幅回退仍须报出（改好一个坏三个）。"""
        base = _metrics(
            "v1",
            {"judge.mean_score_0_2": 1.5},
            {"eval_01": {"score": 2.0}, "eval_02": {"score": 1.0}, "eval_03": {"score": 1.5}},
        )
        target = _metrics(
            "v2",
            {"judge.mean_score_0_2": 1.5},  # 均值刻意持平
            {"eval_01": {"score": 1.0}, "eval_02": {"score": 2.0}, "eval_03": {"score": 1.5}},
        )
        comp = reg.compare_metrics(base, target)
        self.assertTrue(comp["has_regression"])
        self.assertEqual([c["id"] for c in comp["case_regressions"]], ["eval_01"])
        mean_row = next(r for r in comp["rows"] if r["key"] == "judge.mean_score_0_2")
        self.assertEqual(mean_row["status"], "flat")

    def test_single_case_improvement(self):
        base = _metrics("v1", {}, {"eval_01": {"score": 1.0}})
        target = _metrics("v2", {}, {"eval_01": {"score": 1.5}})
        comp = reg.compare_metrics(base, target)
        self.assertEqual(len(comp["case_deltas"]), 1)
        self.assertEqual(comp["case_deltas"][0]["status"], "up")
        self.assertFalse(comp["has_regression"])

    def test_new_case_without_baseline_is_ignored(self):
        base = _metrics("v1", {}, {"eval_01": {"score": 1.0}})
        target = _metrics("v2", {}, {"eval_01": {"score": 1.0}, "eval_50": {"score": 0.5}})
        comp = reg.compare_metrics(base, target)
        self.assertEqual(comp["case_deltas"], [])


class TestRenderComparison(unittest.TestCase):
    def test_report_contains_regression_warning(self):
        base = _metrics("v1", {}, {"eval_01": {"score": 2.0}})
        target = _metrics("v2", {}, {"eval_01": {"score": 1.0}})
        comp = reg.compare_metrics(base, target)
        text = reg.render_comparison(comp)
        self.assertIn("单条回退", text)
        self.assertIn("eval_01", text)
        self.assertIn("逐条分数变化", text)


class TestSnapshotIO(unittest.TestCase):
    def test_save_and_compare_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            old_dir = reg.REG_DIR
            reg.REG_DIR = Path(td)
            try:
                base = _metrics("v1", {"judge.mean_score_0_2": 1.0})
                target = _metrics("v2", {"judge.mean_score_0_2": 1.3})
                write = reg.write_json
                write(reg.REG_DIR / "v1" / "metrics.json", base)
                write(reg.REG_DIR / "v2" / "metrics.json", target)
                self.assertEqual(reg.previous_version(exclude="v2"), "v1")
                comp = reg.compare_metrics(
                    reg.read_json(reg.REG_DIR / "v1" / "metrics.json"),
                    reg.read_json(reg.REG_DIR / "v2" / "metrics.json"),
                )
                reg.save_comparison(comp)
                self.assertTrue((reg.REG_DIR / "comparison_v1_vs_v2.json").exists())
                self.assertTrue((reg.REG_DIR / "comparison_v1_vs_v2.md").exists())
            finally:
                reg.REG_DIR = old_dir

    def test_version_name_validation(self):
        self.assertEqual(reg.check_version("v2-promptA"), "v2-promptA")
        with self.assertRaises(SystemExit):
            reg.check_version("../evil")
        with self.assertRaises(SystemExit):
            reg.check_version("")


class TestBuildSummary(unittest.TestCase):
    def test_build_summary_from_results_dir(self):
        cases = [{"id": "x1", "name": "n", "type": "normal", "expected_tools": ["t"]}]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "x1.json").write_text(json.dumps({
                "ok": True, "schema_valid": True, "tools_used": ["t"],
                "case_count": 2, "suite": {"cases": [{"title": "a", "steps": ["s"], "expected_results": ["e"]}]},
            }), encoding="utf-8")
            s = reg.build_summary(cases, d)
            self.assertEqual(s["evaluated"], 1)
            self.assertEqual(s["tool_accuracy"], 1.0)
            self.assertEqual(s["schema_valid_rate"], 1.0)

    def test_build_summary_missing_result_is_not_run(self):
        cases = [{"id": "x2", "name": "n", "type": "normal", "expected_tools": []}]
        with tempfile.TemporaryDirectory() as td:
            s = reg.build_summary(cases, Path(td))
            self.assertEqual(s["evaluated"], 0)
            self.assertEqual(s["per_case"][0]["status"], "not_run")


if __name__ == "__main__":
    unittest.main()
