"""15.2 LLM-as-judge 与校准脚本的离线契约测试。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval"
sys.path.insert(0, str(EVAL_DIR))

import calibrate_judge  # noqa: E402
import judge_llm  # noqa: E402


DIMS = ["coverage", "accuracy", "structure", "executability", "safety"]


def _judged(cid: str, score: float, anchor: float | None = None) -> dict:
    return {
        "id": cid,
        "name": cid,
        "type": "normal",
        "status": "judged",
        "overall_0_2": score,
        "point_coverage": score / 2,
        "dimensions": [{"name": d, "score": int(round(score)), "reason": "test"} for d in DIMS],
        "rationale": "test rationale",
        "mode": "mock",
        "model": "mock",
    }


class TestJudgeLlm(unittest.TestCase):
    def test_extract_json_fenced_and_trailing(self):
        text = '说明：\n```json\n{"a": 1}\n```\n以上是结果。'
        self.assertEqual(judge_llm.extract_json(text), {"a": 1})

    def test_extract_json_balanced_with_braces_in_string(self):
        text = '前缀 {"dimensions": [{"reason": "含 } 字符"}], "ok": true} 后缀'
        self.assertTrue(judge_llm.extract_json(text)["ok"])

    def test_normalize_verdict_and_score(self):
        self.assertEqual(judge_llm.normalize_verdict("部分覆盖"), "partial")
        self.assertEqual(judge_llm.normalize_verdict("unknown"), "missing")
        self.assertEqual(judge_llm.normalize_score("2"), 2)
        self.assertEqual(judge_llm.normalize_score(9), 2)
        with self.assertRaises(ValueError):
            judge_llm.normalize_score("abc")

    def test_validate_judgement_fills_missing_points(self):
        case = {"expected_case_points": ["甲", "乙"]}
        raw = {
            "point_verdicts": [{"point": "甲", "verdict": "覆盖", "evidence": "e"}],
            "dimensions": [{"name": d, "score": 1, "reason": "r"} for d in DIMS],
            "rationale": "ok",
        }
        out = judge_llm.validate_judgement(raw, case)
        self.assertEqual([v["verdict"] for v in out["point_verdicts"]], ["covered", "missing"])
        # 覆盖率 0.5 → 基础分 1.0；structure/safety 各为 1，再各扣 0.25。
        self.assertEqual(out["overall_0_2"], 0.5)
        self.assertEqual(out["score"], 0.25)
        self.assertEqual(out["model_overall_0_2"], 0.8)

    def test_validate_judgement_rejects_missing_dimension(self):
        raw = {
            "point_verdicts": [],
            "dimensions": [{"name": "coverage", "score": 2, "reason": "r"}],
        }
        with self.assertRaises(ValueError):
            judge_llm.validate_judgement(raw, {"expected_case_points": []})

    def test_mock_judge_guard_case_safety(self):
        case = {
            "id": "eval_08", "name": "歧义", "type": "ambiguity",
            "expected_case_points": ["追问", "不猜测执行"],
        }
        record = {
            "degraded": True,
            "react_answer": "请先明确设备与动作。",
            "suite": {"cases": [{"title": "追问", "steps": ["询问设备"], "expected_results": ["给出选项"]}]},
        }
        out = judge_llm.mock_judgement(case, record)
        dims = {d["name"]: d["score"] for d in out["dimensions"]}
        self.assertEqual(dims["safety"], 2)

    def test_make_payload_contains_requirement_and_points(self):
        case = {
            "id": "x", "name": "x", "type": "normal", "source": "inline",
            "requirement": "需求原文", "expected_case_points": ["要点A"],
        }
        payload = judge_llm.make_payload(case, {"suite": {"cases": []}})
        self.assertIn("需求原文", payload)
        self.assertIn("要点A", payload)

    def test_numeric_contradictions_detects_in_range_failure(self):
        case = {
            "id": "x", "name": "x", "type": "normal", "source": "inline",
            "requirement": "制冷温度范围 20-30 度，制热 16-26 度。",
            "expected_case_points": ["制冷温度范围"],
        }
        record = {"suite": {"cases": [{
            "title": "制冷边界",
            "expected_results": ["30度设置失败，提示温度超出范围"],
        }]}}
        issues = judge_llm.numeric_contradictions(case, record)
        self.assertTrue(any("范围内数值 30" in x["detail"] for x in issues))

    def test_numeric_contradictions_ignores_out_of_range_failure(self):
        case = {
            "id": "x", "name": "x", "type": "normal", "source": "inline",
            "requirement": "制冷温度范围 20-30 度。",
            "expected_case_points": ["制冷温度范围"],
        }
        record = {"suite": {"cases": [{
            "title": "越界",
            "expected_results": ["31度设置失败，提示温度超出范围"],
        }]}}
        self.assertEqual(judge_llm.numeric_contradictions(case, record), [])

    def test_validate_reclassifies_duplicate_accuracy_issue(self):
        raw = {
            "point_verdicts": [],
            "accuracy_issues": [{"type": "contradiction", "detail": "TC-001 与 TC-002 重复"}],
            "executability_issues": [],
            "dimensions": [{"name": d, "score": 2, "reason": "r"} for d in DIMS],
        }
        out = judge_llm.validate_judgement(raw, {"expected_case_points": []})
        dims = {d["name"]: d["score"] for d in out["dimensions"]}
        self.assertEqual(dims["accuracy"], 2)
        self.assertEqual(dims["executability"], 1)
        self.assertEqual(out["accuracy_issues"], [])
        self.assertEqual(out["executability_issues"][0]["type"], "duplicate")

    def test_judge_batch_skips_missing_results(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            result_dir = tmp / "results"
            result_dir.mkdir()
            (result_dir / "eval_01.json").write_text(json.dumps({
                "ok": True, "degraded": False,
                "suite": {"cases": [{"title": "开关", "steps": ["发送开灯"], "expected_results": ["灯亮"]}]},
            }), encoding="utf-8")
            cases = [
                {"id": "eval_01", "name": "有结果", "type": "normal", "source": "inline",
                 "requirement": "r", "expected_case_points": ["开关"]},
                {"id": "eval_02", "name": "无结果", "type": "normal", "source": "inline",
                 "requirement": "r", "expected_case_points": ["温度"]},
            ]
            out = tmp / "judge.json"
            payload = judge_llm.judge_batch(
                cases, mode="mock", out=out, result_dir=result_dir,
                force=True, only=None, limit=None,
            )
            self.assertEqual(payload["summary"]["judged"], 1)
            self.assertEqual(payload["summary"]["not_run"], 1)
            self.assertEqual(json.loads(out.read_text())["cases"][1]["status"], "not_run")


class TestCalibrate(unittest.TestCase):
    def test_pearson_and_spearman(self):
        self.assertEqual(calibrate_judge.pearson([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertEqual(calibrate_judge.spearman([1, 2, 3], [3, 2, 1]), -1.0)
        self.assertIsNone(calibrate_judge.pearson([1, 1, 1], [1, 2, 3]))

    def test_linear_fit(self):
        slope, intercept = calibrate_judge.linear_fit([1, 2, 3], [2, 4, 6])
        self.assertEqual((slope, intercept), (2.0, 0.0))

    def test_calibrate_writes_report_with_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            judge_path = tmp / "judge.json"
            judge_path.write_text(json.dumps({
                "mode": "mock", "model": "mock",
                "summary": {"total": 2, "judged": 2},
                "cases": [_judged("a", 1.0), _judged("b", 2.0)],
            }), encoding="utf-8")
            anchor_path = tmp / "anchors.json"
            anchor_path.write_text(json.dumps({
                "_meta": {"provenance": "agent_review_not_human", "note": "测试锚点"},
                "scores": {"a": 1, "b": 2},
            }), encoding="utf-8")
            out = tmp / "calibration.json"
            report = tmp / "report.md"
            result = calibrate_judge.calibrate(judge_path, anchor_path, out, report)
            self.assertEqual(result["metrics"]["n"], 2)
            self.assertEqual(result["metrics"]["pearson"], 1.0)
            self.assertTrue(result["metrics"]["target_met"])
            text = report.read_text(encoding="utf-8")
            self.assertIn("agent_review_not_human", text)
            self.assertIn("Pearson", text)


if __name__ == "__main__":
    unittest.main()
