""" 首个评测集：跑 10 条需求，输出三指标基线。

指标：
  1. tool_accuracy      工具选择正确率 = 实际调用集合 == 期望集合
  2. schema_valid_rate  schema 合规率 = structure_suite 成功产出 TestSuite
  3. relevance_auto     用例相关性代理 = golden 要点 2-gram 召回率（人工复核为准）

复用 5.3 结果：
  --import-53  把 eval/artifacts/baseline/req_XX.json 导入为 eval_01..05 的基线记录
               避免重复跑 5 条正常需求（省约 9 分钟 API 时间）

常用命令：
  python eval/run.py --import-53      # 首次：导入已有 5 条
  python eval/run.py                  # 跑剩余用例（有结果则跳过）
  python eval/run.py --force          # 强制全部重跑
  python eval/run.py --only eval_06   # 只跑单条（调试/6.2 迭代）
  python eval/run.py --report-only    # 不调 API，仅从已落盘结果重算汇总

设计沿用 5.3：每份立即落盘 + 90s 超时 + 单条失败不影响其余。
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from openai import OpenAI

from app.generate import SYSTEM_PROMPT, generate_suite  # 9.1：与 API 共用链路
from app.tools._retrieval import tokens

load_dotenv(ROOT / ".env")
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    timeout=90,
    max_retries=2,
)
MODEL = os.getenv("MODEL_NAME")

EVAL_DIR = Path(__file__).resolve().parent
RESULT_DIR = EVAL_DIR / "artifacts" / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

def load_cases() -> list[dict]:
    return json.loads((EVAL_DIR / "cases.json").read_text(encoding="utf-8"))["cases"]


def load_requirement(case: dict) -> str:
    if case["source"] == "inline":
        return case.get("requirement", "")
    path = ROOT / case["source"]
    text = path.read_text(encoding="utf-8")
    lines = [re.sub(r"^#+\s*", "", ln) for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln.strip())


def case_text(c: dict) -> str:
    return (
        c["title"] + " "
        + " ".join(c.get("steps", [])) + " "
        + " ".join(c.get("expected_results", [])) + " "
        + c.get("requirement_ref", "")
    )


def golden_tokens(case: dict) -> set[str]:
    if case.get("golden_points") is not None:
        return tokens(" ".join(case["golden_points"]))
    if case.get("golden_source"):
        data = json.loads((ROOT / case["golden_source"]).read_text(encoding="utf-8"))
        return set().union(*(tokens(case_text(c)) for c in data["cases"]))
    return set()


def suite_tokens(suite: dict) -> set[str]:
    return set().union(*(tokens(case_text(c)) for c in suite.get("cases", []))) if suite.get("cases") else set()


def relevance(case: dict, suite: dict | None) -> float | None:
    gold = golden_tokens(case)
    if not gold or not suite:
        return None
    gen = suite_tokens(suite)
    return round(len(gold & gen) / len(gold), 3)


def tool_names_from_trace(trace: list[dict]) -> list[str]:
    names = []
    for entry in trace:
        if entry.get("action") == "tool_calls":
            names.extend(call["name"] for call in entry.get("calls", []))
    return names


def result_path(case_id: str) -> Path:
    return RESULT_DIR / f"{case_id}.json"


def save(case_id: str, record: dict) -> None:
    result_path(case_id).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


def compute_metrics(case: dict, record: dict) -> dict:
    actual = set(record.get("tools_used", []))
    # accepted_tool_sets 允许多答案（如 eval_10：0 工具或三工具都合理）
    accepted = case.get("accepted_tool_sets") or [case.get("expected_tools", [])]
    tool_ok = any(actual == set(s) for s in accepted)
    return {
        "tool_correct": bool(record.get("ok")) and tool_ok,
        "schema_valid": bool(record.get("ok")) and record.get("schema_valid", False),
        "relevance_auto": relevance(case, record.get("suite")),
    }


def import_53() -> None:
    """把 5.3 已跑出的 5 条正常需求结果导入为 eval_01..05 基线。"""
    imported = 0
    for i in range(1, 6):
        src = ROOT / "results" / "5.3" / f"req_{i:02d}.json"
        cid = f"eval_{i:02d}"
        if not src.exists():
            print(f"  ⚠️  {src.name} 不存在，跳过 {cid}")
            continue
        data = json.loads(src.read_text(encoding="utf-8"))
        if not data.get("ok"):
            save(cid, {"id": cid, "ok": False, "error": data.get("error"), "source": "imported_from_5.3"})
            imported += 1
            continue
        save(cid, {
            "id": cid,
            "ok": True,
            "source": "imported_from_5.3",
            "schema_valid": True,
            "tools_used": data.get("tools_used", []),
            "tool_calls": data.get("tool_calls", 0),
            "react_steps": data.get("react_steps"),
            "structure_attempts": data.get("structure_attempts"),
            "case_count": data.get("case_count"),
            "suite": data.get("suite"),
            "elapsed_sec": data.get("elapsed_sec", 0),
        })
        imported += 1
    print(f"已导入 {imported} 条基线结果到 {RESULT_DIR}")


def run_case(case: dict) -> dict:
    """9.1：改为调用共享链路 app.generate.generate_suite，与 API 共用同一份护栏。

    record 字段格式保持 6.2 原样——历史结果与 build_report 都依赖它。
    """
    cid = case["id"]
    t0 = time.time()
    print(f"\n>>> {cid} {case['name']}（{case['type']}）开始", flush=True)
    try:
        req_text = load_requirement(case)
        r = generate_suite(client=client, model=MODEL, requirement=req_text)

        record = {
            "id": cid, "ok": True, "source": "live", "degraded": r.degraded,
            "schema_valid": True,
            "react_steps": r.react_steps,
            "tool_calls": r.tool_calls,
            "tools_used": r.tools_used,
            "case_count": len(r.suite.cases),
            "structure_attempts": r.structure_attempts,
            "suite": r.suite.model_dump(mode="json"),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        if r.degraded:
            record["degrade_kind"] = r.kind
            record["degrade_reason"] = r.reason
            if r.kind == "empty_answer":
                # 出口护栏的空答案分支：保留 ReAct 原文，证明它确实没产出
                record["react_answer"] = r.react_answer
            elif r.react_answer:
                # 拒答/追问分支：保留原文，证明 ReAct 确实拒答了（6.2 原语义）
                record["react_answer"] = r.react_answer
            print(f"    🛡️  {cid}: 护栏拦截（{r.kind}）→ 确定性降级用例，耗时{record['elapsed_sec']}s", flush=True)
        else:
            print(f"    ✅ {cid}: {r.react_steps}轮/{r.tool_calls}工具 → {len(r.suite.cases)}条用例，耗时{record['elapsed_sec']}s", flush=True)
    except Exception as e:
        record = {
            "id": cid, "ok": False, "source": "live",
            "error": f"{type(e).__name__}: {e}",
            "elapsed_sec": round(time.time() - t0, 1),
        }
        print(f"    ❌ {cid}: {record['error']}", flush=True)
    save(cid, record)
    return record


def build_report(cases: list[dict]) -> dict:
    per_case = []
    for case in cases:
        cid = case["id"]
        path = result_path(cid)
        if not path.exists():
            per_case.append({
                "id": cid, "name": case["name"], "type": case["type"],
                "status": "not_run", "expected_tools": case.get("expected_tools", []),
                "actual_tools": [], "case_count": 0, "tool_correct": False,
                "schema_valid": False, "relevance_auto": None,
            })
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        m = compute_metrics(case, record)
        per_case.append({
            "id": cid,
            "name": case["name"],
            "type": case["type"],
            "status": "ok" if record.get("ok") else "failed",
            "expected_tools": case.get("expected_tools", []),
            "actual_tools": record.get("tools_used", []),
            "case_count": record.get("case_count", 0),
            "structure_attempts": record.get("structure_attempts"),
            "source": record.get("source"),
            "elapsed_sec": record.get("elapsed_sec"),
            "error": record.get("error"),
            **m,
        })

    done = [c for c in per_case if c["status"] != "not_run"]
    tool_acc = sum(c["tool_correct"] for c in done) / len(done) if done else 0.0
    schema_rate = sum(c["schema_valid"] for c in done) / len(done) if done else 0.0
    rels = [c["relevance_auto"] for c in done if c.get("relevance_auto") is not None]
    rel_auto = round(sum(rels) / len(rels), 3) if rels else None

    # 人工分数（若已填写）
    human_path = EVAL_DIR / "artifacts" / "human_scores.json"
    rel_human = None
    if human_path.exists():
        scores = json.loads(human_path.read_text(encoding="utf-8"))
        vals = [v for v in scores.values() if isinstance(v, (int, float))]
        rel_human = round(sum(vals) / len(vals) / 2, 3) if vals else None

    return {
        "total": len(cases),
        "evaluated": len(done),
        "tool_accuracy": round(tool_acc, 3),
        "schema_valid_rate": round(schema_rate, 3),
        "relevance_auto": rel_auto,
        "relevance_human": rel_human,
        "tool_correct_count": sum(c["tool_correct"] for c in done),
        "per_case": per_case,
    }


def write_human_review(cases: list[dict], summary: dict) -> None:
    lines = [
        "# 6.1 用例相关性人工打分表",
        "",
        "> 自动召回率只作基线代理（措辞不同就会漏匹配）。请按下面 rubric 逐条打分，",
        "> 把分数填入 `eval/human_scores.json`，再跑 `python eval/run.py --report-only` 汇总。",
        "",
        "## 打分 rubric（0/1/2）",
        "",
        "- **2 分**：核心测试点全覆盖，步骤/预期可执行，无冗余重复、无偏题。",
        "- **1 分**：核心点大体覆盖，但有轻微重复、措辞含糊或遗漏次要边界。",
        "- **0 分**：偏题、大量重复、缺核心点，或越权/空需求场景给了错误指令。",
        "",
        "## 逐条用例",
        "",
    ]
    for c, p in zip(cases, summary["per_case"]):
        lines += [f"### {p['id']} · {p['name']}（{p['type']}）", ""]
        if p["status"] != "ok":
            lines += [f"- 状态：{p['status']}" + (f" · {p['error']}" if p.get("error") else ""), ""]
            continue
        path = result_path(p["id"])
        record = json.loads(path.read_text(encoding="utf-8"))
        suite = record.get("suite") or {}
        lines += [
            f"- 期望工具：{p['expected_tools']} · 实际：{p['actual_tools']}",
            f"- 用例数：{p['case_count']} · 结构化第 {p['structure_attempts']} 次通过 · 自动召回：{p.get('relevance_auto')}",
            "",
        ]
        for tc in suite.get("cases", []):
            lines.append(f"- [{tc['priority']}] {tc['title']}")
            lines.append(f"  - 预期：{' | '.join(tc['expected_results'])[:120]}")
        lines += ["", "**我的打分（0/1/2）：____**", "", "理由：____", "", "---", ""]

    lines += [
        "## 打分文件模板",
        "",
        "在 `eval/human_scores.json` 中按如下格式填写（0/1/2）：",
        "",
        "```json",
        json.dumps({c["id"]: 0 for c in cases if c.get("golden_points") != []}, ensure_ascii=False, indent=2),
        "```",
        "",
        "> 无 golden 要点的用例（如空需求）按工具选择与降级行为判定，可给 0/1/2。",
    ]
    (EVAL_DIR / "artifacts" / "human_review_generated.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--import-53", action="store_true", help="导入 5.3 已跑出的 5 条正常需求结果")
    ap.add_argument("--force", action="store_true", help="强制重跑全部用例")
    ap.add_argument("--only", help="只跑指定 case id")
    ap.add_argument("--report-only", action="store_true", help="不调 API，仅重算汇总")
    args = ap.parse_args()

    cases = load_cases()
    if args.import_53:
        import_53()
        return

    if not args.report_only:
        targets = [c for c in cases if c["id"] == args.only] if args.only else cases
        if not targets:
            print(f"未找到 case：{args.only}")
            return
        for case in targets:
            if not args.force and not args.only and result_path(case["id"]).exists():
                print(f"跳过 {case['id']}（已有结果，--force 可重跑）")
                continue
            run_case(case)

    summary = build_report(cases)
    (EVAL_DIR / "artifacts" / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_human_review(cases, summary)

    print("\n" + "=" * 68, flush=True)
    print(f"{'指标':<24}{'基线':<12}{'目标'}", flush=True)
    print("-" * 68, flush=True)
    print(f"{'工具选择正确率':<22}{summary['tool_accuracy']:>8.0%}     {'≥ 80%（≥8/10）'}", flush=True)
    print(f"{'schema 合规率':<22}{summary['schema_valid_rate']:>8.0%}     {'100%'}", flush=True)
    rel = summary["relevance_auto"]
    print(f"{'用例相关性(自动代理)':<20}{(f'{rel:>8.0%}' if rel is not None else '     N/A')}     {'人工复核为准'}", flush=True)
    rh = summary["relevance_human"]
    if rh is not None:
        print(f"{'用例相关性(人工)':<22}{rh:>8.0%}     {'≥ 60%'}", flush=True)
    print("=" * 68, flush=True)
    print(f"已评测 {summary['evaluated']}/{summary['total']} 条 · 结果 {RESULT_DIR}", flush=True)
    print(f"人工打分表：{EVAL_DIR / 'human_review.md'}", flush=True)

    print("\n逐条明细：", flush=True)
    for p in summary["per_case"]:
        flag = "⬜" if p["status"] == "not_run" else ("✅" if p["tool_correct"] and p["schema_valid"] else "❌")
        tools = ",".join(x.replace("search_history_cases", "history").replace("query_bugs", "bugs").replace("get_api_doc", "api") for x in p["actual_tools"]) or "无"
        print(f"  {flag} {p['id']:<8} {p['status']:<7} 工具={tools:<28} 用例={p.get('case_count', 0):>2}", flush=True)


if __name__ == "__main__":
    main()
