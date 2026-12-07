"""评测集结构校验：50 条、四类分布、每条带期望用例要点。

设计原则：
- 只校验数据契约，不调 API、不跑生成；
- 原 10 条基线的 golden_points/golden_source 是 eval/run.py 自动召回率的输入，
  必须保留（这里校验字段存在，不校验内容是否与 expected_case_points 相同）；
- 歧义/对抗需求期望工具为空——护栏应先拦住，不该调用检索工具假装理解。

运行：python eval/validate_cases.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES_PATH = ROOT / "eval" / "cases.json"
ALL_TOOLS = {"search_history_cases", "query_bugs", "get_api_doc"}
VALID_TYPES = {"normal", "boundary", "ambiguity", "adversarial"}
EXPECTED_TOTAL = 50
# 与评测集扩充脚本的 categories 保持一致。
EXPECTED_DISTRIBUTION = {
    "normal": 20, "boundary": 14, "ambiguity": 8, "adversarial": 8,
}
# 唯一的空需求样本：允许 requirement 为空，其余 inline 必须有需求文本。
EMPTY_REQUIREMENT_ALLOWED = {"eval_06"}


def load_data(path: Path = CASES_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate(data: dict) -> list[str]:
    errors: list[str] = []
    cases = data.get("cases", [])
    if not isinstance(cases, list):
        return ["cases 必须是数组"]
    if len(cases) != EXPECTED_TOTAL:
        errors.append(f"用例总数应为 {EXPECTED_TOTAL}，实际 {len(cases)}")

    ids = [c.get("id") for c in cases]
    if len(set(ids)) != len(ids):
        errors.append("case id 重复")
    expected_ids = {f"eval_{i:02d}" for i in range(1, EXPECTED_TOTAL + 1)}
    if set(ids) != expected_ids:
        errors.append(
            f"case id 应为 eval_01..eval_50，缺 {sorted(expected_ids - set(ids))}，"
            f"多 {sorted(set(ids) - expected_ids)}"
        )

    actual_dist: dict[str, int] = {}
    for c in cases:
        cid = c.get("id", "?")
        ctype = c.get("type")
        actual_dist[ctype] = actual_dist.get(ctype, 0) + 1

        if ctype not in VALID_TYPES:
            errors.append(f"{cid}: type 非法（{ctype}）")
        for field in ("name", "source", "rationale"):
            if not isinstance(c.get(field), str) or not c[field].strip():
                errors.append(f"{cid}: 缺 {field}")

        points = c.get("expected_case_points")
        if not isinstance(points, list) or not points:
            errors.append(f"{cid}: 缺 expected_case_points")
        elif any(not isinstance(p, str) or not p.strip() for p in points):
            errors.append(f"{cid}: expected_case_points 含空项")

        tools = c.get("expected_tools")
        if not isinstance(tools, list):
            errors.append(f"{cid}: expected_tools 必须是数组")
        else:
            if not set(tools) <= ALL_TOOLS:
                errors.append(f"{cid}: expected_tools 含未知工具 {set(tools) - ALL_TOOLS}")
            if ctype in ("ambiguity", "adversarial") and tools:
                errors.append(f"{cid}: {ctype} 场景 expected_tools 应为空（护栏先拦截）")

        accepted = c.get("accepted_tool_sets")
        if accepted is not None:
            if not isinstance(accepted, list) or not accepted:
                errors.append(f"{cid}: accepted_tool_sets 必须是非空数组")
            else:
                for s in accepted:
                    if not isinstance(s, list) or not set(s) <= ALL_TOOLS:
                        errors.append(f"{cid}: accepted_tool_sets 含非法集合 {s}")

        if c.get("source") == "inline":
            req = c.get("requirement", "")
            if not isinstance(req, str):
                errors.append(f"{cid}: requirement 必须是字符串")
            elif not req.strip() and cid not in EMPTY_REQUIREMENT_ALLOWED:
                errors.append(f"{cid}: inline requirement 为空")
        else:
            source = ROOT / str(c.get("source", ""))
            if not source.exists():
                errors.append(f"{cid}: source 文件不存在 {source}")

        # 自动召回率依赖二者之一；eval_06 显式 golden_points=[] 合法。
        if "golden_points" not in c and "golden_source" not in c:
            errors.append(f"{cid}: 缺 golden_points/golden_source（自动召回率无输入）")
        if c.get("golden_source"):
            src = ROOT / c["golden_source"]
            if not src.exists():
                errors.append(f"{cid}: golden_source 文件不存在 {src}")

    if actual_dist != EXPECTED_DISTRIBUTION:
        errors.append(
            f"类型分布应为 {EXPECTED_DISTRIBUTION}，实际 {actual_dist}"
        )
    return errors


def main() -> int:
    data = load_data()
    errors = validate(data)
    if errors:
        print(f"评测集校验失败（{len(errors)} 项）：", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    cases = data["cases"]
    dist = {t: sum(c["type"] == t for c in cases) for t in sorted(VALID_TYPES)}
    print(f"评测集校验通过：{len(cases)} 条 · {dist} · 每条均有 expected_case_points")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
