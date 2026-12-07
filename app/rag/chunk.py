"""：历史用例的清洗与切分。

把 data/corpus/history_cases.json 切成一条用例一个 chunk，供 灌入 Chroma。

chunk 结构（两段）：
  text     —— 用于 embedding 的纯文本，把 title/模块/前置/步骤/预期/标签拼在一起
  metadata —— 用于过滤与溯源的结构化字段（module/priority/tags/case_id/source）

设计决策（测试开发视角）：
1. 用 case_id 直接当 chunk_id：增量灌入时同 ID 覆盖，天然幂等，7.2 无需去重逻辑。
2. 清洗要"留痕"：脏数据不静默丢弃，统计脏字段数量写进报告，可观测。
3. 切分策略留接缝：group_size 参数默认 1（一条一 chunk），对比切分策略时传 3 即可合并。
4. 不依赖第三方库：只用标准库，数据准备阶段保持轻。
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "data" / "corpus" / "history_cases.json"

VALID_PRIORITIES = {"P0", "P1", "P2", "P3"}


def clean_text(value: Any) -> str:
    """把任意值收敛成干净单行文本：None → ''，折叠空白，去首尾空格。"""
    if value is None:
        return ""
    text = str(value).strip()
    return re.sub(r"\s+", " ", text)


def clean_list(value: Any) -> list[str]:
    """列表字段清洗：逐项 clean_text，丢空项，保序去重。"""
    if not isinstance(value, list):
        return []
    seen: set[str] = set()
    result = []
    for item in value:
        text = clean_text(item)
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result


def clean_case(raw: dict) -> tuple[dict | None, list[str]]:
    """清洗单条用例。返回 (清洗后的用例, 脏字段问题列表)。

    case_id 缺失或清洗后为空 → 返回 (None, 问题列表)，由调用方决定跳过。
    脏数据不修改原值，全部返回新 dict。
    """
    issues: list[str] = []
    case_id = clean_text(raw.get("case_id"))
    if not case_id:
        issues.append("missing_case_id")
        return None, issues

    for field in ("title", "module", "priority"):
        if clean_text(raw.get(field)) != str(raw.get(field) or "").strip():
            issues.append(f"normalized:{field}")

    for field in ("preconditions", "steps", "expected", "tags"):
        value = raw.get(field)
        if not isinstance(value, list):
            issues.append(f"not_list:{field}")
        elif clean_list(value) != [clean_text(v) for v in value if clean_text(v)]:
            issues.append(f"deduped_or_cleaned:{field}")

    priority = clean_text(raw.get("priority")).upper()
    if priority and priority not in VALID_PRIORITIES:
        issues.append(f"bad_priority:{priority}")

    return {
        "case_id": case_id,
        "module": clean_text(raw.get("module")),
        "title": clean_text(raw.get("title")),
        "preconditions": clean_list(raw.get("preconditions")),
        "steps": clean_list(raw.get("steps")),
        "expected": clean_list(raw.get("expected")),
        "priority": priority if priority in VALID_PRIORITIES else "",
        "tags": clean_list(raw.get("tags")),
    }, issues


def build_text(case: dict) -> str:
    """把一条用例拼成 embedding 文本。

    顺序按"检索价值"排：标题 > 模块标签 > 步骤 > 预期 > 前置。
    每段带中文前缀，让向量和人工阅读都能区分字段含义。
    """
    parts = [f"[{case['case_id']}] {case['title']}"]
    parts.append(f"模块：{case['module']} | 优先级：{case['priority']}")
    if case["steps"]:
        parts.append("步骤：" + "；".join(case["steps"]))
    if case["expected"]:
        parts.append("预期：" + "；".join(case["expected"]))
    if case["preconditions"]:
        parts.append("前置条件：" + "；".join(case["preconditions"]))
    if case["tags"]:
        parts.append("标签：" + "、".join(case["tags"]))
    return "\n".join(p for p in parts if p)


def build_metadata(case: dict, source: str) -> dict:
    """构造扁平 metadata：Chroma 只接受 str/int/float/bool，list 要转字符串。"""
    return {
        "case_id": case["case_id"],
        "module": case["module"],
        "priority": case["priority"],
        "tags": ",".join(case["tags"]),
        "source": source,
        "n_steps": len(case["steps"]),
        "n_expected": len(case["expected"]),
    }


def chunk_cases(
    raw_cases: list[dict],
    source: str = "data/corpus/history_cases.json",
    group_size: int = 1,
) -> tuple[list[dict], dict]:
    """切分主入口。

    group_size=1：一条用例一个 chunk（验收口径）。
    group_size=N：N 条用例合并一个 chunk（对比切分策略用），chunk_id 用首条 case_id + '+N'。
    返回 (chunks, report)，report 记录脏数据与跳过原因，不静默吞掉问题。
    """
    if group_size < 1:
        raise ValueError(f"group_size 必须 >= 1，收到 {group_size}")

    chunks: list[dict] = []
    issue_counter: Counter[str] = Counter()
    skipped: list[dict] = []
    seen_ids: set[str] = set()
    cleaned: list[dict] = []

    for idx, raw in enumerate(raw_cases):
        case, issues = clean_case(raw)
        for issue in issues:
            issue_counter[issue] += 1
        if case is None:
            skipped.append({"index": idx, "reason": "missing_case_id"})
            continue
        if case["case_id"] in seen_ids:
            skipped.append({"index": idx, "reason": f"duplicate_case_id:{case['case_id']}"})
            continue
        seen_ids.add(case["case_id"])
        cleaned.append(case)

    for start in range(0, len(cleaned), group_size):
        group = cleaned[start:start + group_size]
        if group_size == 1:
            case = group[0]
            chunks.append({
                "chunk_id": case["case_id"],
                "text": build_text(case),
                "metadata": build_metadata(case, source),
            })
        else:
            parts = [build_text(case) for case in group]
            chunks.append({
                "chunk_id": f"{group[0]['case_id']}+{group_size}",
                "text": "\n\n---\n\n".join(parts),
                "metadata": {
                    "case_ids": ",".join(c["case_id"] for c in group),
                    "modules": ",".join(sorted({c["module"] for c in group if c["module"]})),
                    "priorities": ",".join(sorted({c["priority"] for c in group if c["priority"]})),
                    "source": source,
                    "n_cases": len(group),
                },
            })

    report = {
        "input_count": len(raw_cases),
        "chunk_count": len(chunks),
        "group_size": group_size,
        "skipped": skipped,
        "issues": dict(issue_counter),
        "unique_case_ids": len(seen_ids),
    }
    return chunks, report


def load_raw_cases(path: Path = DEFAULT_SOURCE) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["cases"]


def write_chunks(chunks: list[dict], out_path: Path) -> None:
    """写成 JSONL：一行一个 chunk，ingest 脚本 可流式读取、逐条 upsert。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
