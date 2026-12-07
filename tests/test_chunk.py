"""7.1 切分模块单测：注入脏数据，验证清洗逻辑不是摆设。

真实语料本身干净，所以必须用合成脏数据验证清洗分支——
这正是测试开发的本行：不依赖"数据恰好干净"来保证正确性。

运行：python -m unittest tests.test_chunk -v
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag.chunk import chunk_cases, clean_text, clean_list, clean_case  # noqa: E402


def basic_case(case_id="HC-001", **overrides):
    case = {
        "case_id": case_id,
        "module": "灯光控制",
        "title": "验证开关",
        "preconditions": ["设备在线"],
        "steps": ["点击开关"],
        "expected": ["状态切换"],
        "priority": "P0",
        "tags": ["灯光"],
    }
    case.update(overrides)
    return case


class TestCleanHelpers(unittest.TestCase):
    def test_clean_text_handles_none_and_whitespace(self):
        self.assertEqual(clean_text(None), "")
        self.assertEqual(clean_text("  空调  温度  "), "空调 温度")
        self.assertEqual(clean_text("a\t\nb"), "a b")

    def test_clean_list_dedups_and_drops_empty(self):
        self.assertEqual(clean_list(["灯", " 灯 ", "", None, "开关"]), ["灯", "开关"])
        self.assertEqual(clean_list("not a list"), [])
        self.assertEqual(clean_list(None), [])


class TestCleanCase(unittest.TestCase):
    def test_missing_case_id_is_rejected(self):
        case, issues = clean_case(basic_case(case_id="  "))
        self.assertIsNone(case)
        self.assertIn("missing_case_id", issues)

    def test_dirty_fields_are_reported_and_cleaned(self):
        case, issues = clean_case(basic_case(
            title="  验证  开关  ",
            priority="p1",
            tags=["灯光", "灯光", ""],
            steps=None,
        ))
        self.assertEqual(case["title"], "验证 开关")
        self.assertEqual(case["priority"], "P1")
        self.assertEqual(case["tags"], ["灯光"])
        self.assertEqual(case["steps"], [])
        self.assertTrue(any(i.startswith("not_list:steps") for i in issues))
        self.assertTrue(any("deduped_or_cleaned:tags" in i for i in issues))

    def test_bad_priority_flagged_not_crashed(self):
        case, issues = clean_case(basic_case(priority="紧急"))
        self.assertEqual(case["priority"], "")
        self.assertTrue(any(i.startswith("bad_priority") for i in issues))


class TestChunkCases(unittest.TestCase):
    def test_one_case_one_chunk_by_default(self):
        chunks, report = chunk_cases([basic_case("HC-001"), basic_case("HC-002")])
        self.assertEqual(report["chunk_count"], 2)
        self.assertEqual([c["chunk_id"] for c in chunks], ["HC-001", "HC-002"])
        self.assertEqual(report["issues"], {})

    def test_duplicate_case_id_skipped_with_trace(self):
        chunks, report = chunk_cases([basic_case("HC-001"), basic_case("HC-001", title="重复")])
        self.assertEqual(len(chunks), 1)
        self.assertEqual(len(report["skipped"]), 1)
        self.assertIn("duplicate_case_id", report["skipped"][0]["reason"])

    def test_missing_case_id_and_valid_case_coexist(self):
        chunks, report = chunk_cases([basic_case("  "), basic_case("HC-002")])
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["chunk_id"], "HC-002")
        self.assertEqual(report["input_count"], 2)
        self.assertEqual(report["unique_case_ids"], 1)

    def test_metadata_is_chroma_friendly(self):
        chunks, _ = chunk_cases([basic_case(tags=["灯光", "边界"])])
        meta = chunks[0]["metadata"]
        self.assertIsInstance(meta["tags"], str)
        self.assertEqual(meta["tags"], "灯光,边界")
        for value in meta.values():
            self.assertIsInstance(value, (str, int, float, bool))

    def test_group_size_three_merges_for_strategy_compare(self):
        cases = [basic_case(f"HC-{i:03d}") for i in range(1, 8)]
        chunks, report = chunk_cases(cases, group_size=3)
        self.assertEqual(report["chunk_count"], 3)
        self.assertEqual([c["chunk_id"] for c in chunks], ["HC-001+3", "HC-004+3", "HC-007+3"])
        self.assertEqual(chunks[0]["metadata"]["n_cases"], 3)
        self.assertIn("HC-001", chunks[0]["metadata"]["case_ids"])

    def test_group_size_zero_rejected(self):
        with self.assertRaises(ValueError):
            chunk_cases([basic_case()], group_size=0)

    def test_chunk_ids_are_stable_for_upsert(self):
        cases = [basic_case("HC-001"), basic_case("HC-002")]
        a, _ = chunk_cases(cases)
        b, _ = chunk_cases(list(reversed(cases)))
        self.assertEqual({c["chunk_id"] for c in a}, {c["chunk_id"] for c in b})


if __name__ == "__main__":
    unittest.main(verbosity=2)
