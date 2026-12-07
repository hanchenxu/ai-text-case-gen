"""：生产检索管线达标验证 —— 用 rag_search() 跑 8.3 的 20 条独立 query。

与 8.3 的分工（关键区别，别混淆）：
  8.3 eval/retrieval_eval.py  离线脚本自己组装 embedding/BM25/rerank，对比三策略；
  本脚本                     调 app.rag.search.rag_search() —— 9.1 接进 Agent 工具的
                             真实生产路径（含缓存/环境变量/降级）。8.3 的 100% 不能
                             自动外推到生产路径，必须实测。

为什么还要跑一次 use_rerank=False：
  仅看生产 top3 命中率只知道"结果对不对"，不知道"错了是哪一环"。
  对照粗检（无 rerank）后可以把 bad case 归因到：
    - 召回失败：目标连粗检 top10 都没有（向量/BM25 没召回）
    - 精排挤掉：粗检 top3 命中、rerank 后反而不中（rerank 伤害）
    - 排序靠后：目标在粗检 top10 但不在 top3（需更大 pool 或调融合）
  两次调用共享同一个 provider/reranker 实例，不重复初始化。

用法：
  .venv/bin/python eval/production_retrieval_eval.py

产物：
  eval/artifacts/retrieval/production_retrieval_eval.json  机器可读，可回归对比
  eval/artifacts/retrieval/production_retrieval_eval.md    人读报告 + bad case 归因
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.rag.search import SearchResult, rag_search  # noqa: E402

CASES_FILE = ROOT / "eval" / "retrieval_cases.json"
OUT_DIR = ROOT / "results" / "10.1"
TARGET_HIT3 = 0.80  # 10.1 验收线：命中率@3 ≥ 80%
TOP_K = 10          # 取 top10：top3 算指标，top4-10 用于归因（生产默认 top_k=3）
EVAL_TOP_K = 3      # 9.1 只把 top3 喂给 Agent，所以主指标看 top3


def hit(result_ids: list[str], relevant: set[str]) -> bool:
    """top-k 中任一命中即算命中（与 8.3 完全相同的口径，保证数字可比）。"""
    return bool(set(result_ids) & relevant)


def rate(hits: list[bool]) -> float:
    return round(sum(hits) / len(hits), 4) if hits else 0.0


def ids_of(result: SearchResult) -> list[str]:
    return [h["chunk_id"] for h in result.hits]


def attribute(rec: dict) -> str:
    """bad case 归因：用生产 rerank 结果与粗检对照，判定失败在哪一环。"""
    if rec["hit3"]:
        return "命中"
    prod10 = rec["prod_top10"]
    coarse3 = rec["coarse_top3"]
    coarse10 = rec["coarse_top10"]
    if rec["rerank_degraded"]:
        return "rerank 降级（退回粗检，生产不可用）"
    if hit(coarse3, set(rec["relevant_ids"])):
        return "精排挤掉（粗检 top3 命中，rerank 后丢失）"
    if hit(coarse10, set(rec["relevant_ids"])):
        return "排序靠后（粗检 top10 有，但不在 top3）"
    if hit(prod10, set(rec["relevant_ids"])):
        return "精排救回但不足（生产 top10 有，top3 无）"
    return "召回失败（粗检与 rerank 的 top10 都没有目标）"


def evaluate(
    cases: list[dict],
    search_fn: Callable[..., SearchResult],
    top_k: int = TOP_K,
) -> tuple[list[dict], dict]:
    """纯计算核心：注入 search_fn，便于单测 mock，不依赖真实 API。"""
    records: list[dict] = []
    for case in cases:
        q = case["query"]
        relevant = set(case["relevant_ids"])
        prod = search_fn(q, top_k=top_k)
        coarse = search_fn(q, top_k=top_k, use_rerank=False)

        prod_ids = ids_of(prod)
        coarse_ids = ids_of(coarse)
        rec = {
            "id": case["id"],
            "query": q,
            "relevant_ids": case["relevant_ids"],
            "intent": case["intent"],
            "module": case["module"],
            "n_relevant": len(relevant),
            "prod_top3": prod_ids[:EVAL_TOP_K],
            "prod_top10": prod_ids,
            "coarse_top3": coarse_ids[:EVAL_TOP_K],
            "coarse_top10": coarse_ids,
            "strategy": prod.strategy,
            "rerank_applied": prod.rerank_applied,
            "rerank_degraded": prod.rerank_degraded,
            "vector_count": prod.vector_count,
            "hit1": hit(prod_ids[:1], relevant),
            "hit3": hit(prod_ids[:EVAL_TOP_K], relevant),
            "coarse_hit3": hit(coarse_ids[:EVAL_TOP_K], relevant),
        }
        rec["attribution"] = attribute(rec)
        records.append(rec)

    by_intent: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        by_intent[r["intent"]].append(r["hit3"])
    summary = {
        "total": len(records),
        "hit@1": rate([r["hit1"] for r in records]),
        "hit@3": rate([r["hit3"] for r in records]),
        "coarse_hit@3": rate([r["coarse_hit3"] for r in records]),
        "hit@3_single": rate([r["hit3"] for r in records if r["n_relevant"] == 1]),
        "hit@3_multi": rate([r["hit3"] for r in records if r["n_relevant"] > 1]),
        "hit@3_by_intent": {k: rate(v) for k, v in sorted(by_intent.items())},
        "rerank_applied_n": sum(r["rerank_applied"] for r in records),
        "rerank_degraded_n": sum(r["rerank_degraded"] for r in records),
        "strategies": dict(defaultdict(int, {s: sum(r["strategy"] == s for r in records) for s in {
            r["strategy"] for r in records
        }})),
        "attribution_counts": dict(defaultdict(int, {
            a: sum(r["attribution"] == a for r in records)
            for a in {r["attribution"] for r in records}
        })),
        "pass_target": rate([r["hit3"] for r in records]) >= TARGET_HIT3,
    }
    return records, summary


def fmt(v: float) -> str:
    return f"{v:.0%}"


def write_report(records: list[dict], summary: dict) -> str:
    lines = [
        "# 10.1 生产检索管线达标验证",
        "",
        "## 一、口径（与 8.3 可比）",
        "",
        "- 评测集：复用 `eval/retrieval_cases.json` 的 20 条独立 query，**未重造**。",
        "- 检索路径：`app.rag.search.rag_search()` —— 9.1 接进 Agent 工具的生产路径，",
        "  不是离线脚本自己组装的三策略。",
        "- 命中率@k：top-k 中含任一 `relevant_ids` 即命中；主指标 @3（Agent 只吃 top3）。",
        "- 归因：同时跑一次 `use_rerank=False` 粗检作对照，定位失败环节。",
        "",
        "## 二、结果",
        "",
        f"- 命中率@3：**{fmt(summary['hit@3'])}**（{int(summary['hit@3'] * summary['total'])}/{summary['total']}，验收线 ≥ {fmt(TARGET_HIT3)}）→ "
        + ("✅ 达标" if summary["pass_target"] else "❌ 未达标"),
        f"- 命中率@1：{fmt(summary['hit@1'])}；粗检（无 rerank）@3：{fmt(summary['coarse_hit@3'])}",
        f"- 单用例 @3：{fmt(summary['hit@3_single'])}；多用例 @3：{fmt(summary['hit@3_multi'])}",
        f"- rerank 实际生效：{summary['rerank_applied_n']}/{summary['total']}；降级：{summary['rerank_degraded_n']}/{summary['total']}",
        f"- 策略分布：{summary['strategies']}",
        "",
        "| 意图 | 命中率@3 |",
        "|---|---|",
    ]
    for intent, v in summary["hit@3_by_intent"].items():
        lines.append(f"| {intent} | {fmt(v)} |")

    lines += ["", "## 三、bad case 归因", "", "| 归因 | 条数 |", "|---|---|"]
    for a, n in sorted(summary["attribution_counts"].items(), key=lambda x: -x[1]):
        lines.append(f"| {a} | {n} |")

    bad = [r for r in records if not r["hit3"]]
    lines += ["", f"未命中 {len(bad)} 条，明细：", ""]
    if not bad:
        lines.append("- 无（20 条全部命中）")
    for r in bad:
        lines += [
            f"- **{r['id']}** `{r['intent']}` {r['query']}",
            f"  - 期望：{r['relevant_ids']}",
            f"  - 生产 top3：{r['prod_top3']}",
            f"  - 粗检 top3：{r['coarse_top3']}",
            f"  - 归因：**{r['attribution']}**",
        ]
    lines += ["", "## 四、逐条明细", "", "| ID | 意图 | @1 | @3 | 粗检@3 | 策略 | rerank | 归因 |", "|---|---|---|---|---|---|---|---|"]
    for r in records:
        lines.append(
            f"| {r['id']} | {r['intent']} | {'✅' if r['hit1'] else '❌'} | "
            f"{'✅' if r['hit3'] else '❌'} | {'✅' if r['coarse_hit3'] else '❌'} | "
            f"{r['strategy']} | {'应用' if r['rerank_applied'] else ('降级' if r['rerank_degraded'] else '未用')} | "
            f"{r['attribution']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-rerank", action="store_true", help="生产管线关闭 rerank（测降级路径）")
    args = ap.parse_args()
    if args.no_rerank:
        os.environ["USE_RERANK"] = "0"

    data = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    cases = data["cases"]

    print(f"生产检索评测：{len(cases)} 条 query（rag_search，top_k={TOP_K}）")
    print(f"当前 USE_RERANK={os.getenv('USE_RERANK', '<unset → 默认开>')}")
    records, summary = evaluate(cases, rag_search)
    for i, r in enumerate(records, 1):
        flag = "✅" if r["hit3"] else "❌"
        print(f"[{i:2d}/{len(records)}] {r['id']} @3={flag} {r['attribution']}  {r['query']}")
    print(f"\n命中率@3 = {fmt(summary['hit@3'])}  @1 = {fmt(summary['hit@1'])}  "
          f"验收线 ≥ {fmt(TARGET_HIT3)} → {'达标' if summary['pass_target'] else '未达标'}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "task": "10.1",
        "path": "production rag_search",
        "cases_file": str(CASES_FILE.relative_to(ROOT)),
        "top_k": EVAL_TOP_K,
        "target_hit3": TARGET_HIT3,
        "summary": summary,
        "records": records,
    }
    (OUT_DIR / "production_retrieval_eval.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "production_retrieval_eval.md").write_text(
        write_report(records, summary), encoding="utf-8"
    )
    print(f"产物：{OUT_DIR.relative_to(ROOT)}/production_retrieval_eval.{{json,md}}")


if __name__ == "__main__":
    main()
