"""：检索评测集驱动器 —— 把"我觉得准"变成可复现的命中率@3。

用法：
  .venv/bin/python eval/retrieval_eval.py              # 全策略（向量/混合/混合+rerank）
  .venv/bin/python eval/retrieval_eval.py --no-rerank  # 跳过 rerank（省 API 调用）

产物：
  eval/artifacts/retrieval/retrieval_eval.json  机器可读，可回归对比
  eval/artifacts/retrieval/retrieval_eval.md    人读报告

指标定义：
  命中率@k = 检索结果 top-k 中包含任一 relevant_ids 的 query 占比（k=1,3）
  主指标是命中率@3（9.1 会把 top-3 喂给 Agent，top2/top3 算召回成功）
  辅助看 top1 命中率——8.1 的教训是 top3 命中会掩盖 top1 错误

分层统计（测试开发视角）：
  - 单用例 query（relevant_ids 长度=1）与多用例 query 分开算，避免标注多条抬高整体指标
  - 按 intent 分组，定位哪类意图是弱项
  - 记录 rerank margin，检验 8.2 发现的"低 margin = 低置信"是否可泛化
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.rag.hybrid import BM25, hybrid_search  # noqa: E402
from app.rag.ingest import (  # noqa: E402
    DEFAULT_CHUNKS, get_provider, load_chunks, query as vector_query,
)
from app.rag.rerank import rerank_documents  # noqa: E402
from app.rag.rerank import get_reranker  # noqa: E402

CASES_FILE = ROOT / "eval" / "retrieval_cases.json"
OUT_DIR = ROOT / "results" / "8.3"
RERANK_MODEL = "siliconflow:BAAI/bge-reranker-v2-m3"
STRATEGIES = ("vector", "hybrid", "hybrid_rerank")


def hit(result_ids: list[str], relevant: set[str]) -> bool:
    """top-k 中任一命中即算命中（命中率@k 的标准定义）。"""
    return bool(set(result_ids) & relevant)


def rate(hits: list[bool]) -> float:
    return round(sum(hits) / len(hits), 4) if hits else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-rerank", action="store_true", help="跳过 rerank 策略")
    args = ap.parse_args()

    data = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    cases = data["cases"]
    chunks = load_chunks(DEFAULT_CHUNKS)
    text_by_id = {c["chunk_id"]: c["text"] for c in chunks}
    meta_by_id = {c["chunk_id"]: c["metadata"] for c in chunks}
    index = BM25().fit(chunks)

    print("初始化 embedding provider（硅基流动 BAAI/bge-m3）...")
    provider = get_provider()
    reranker = None
    if not args.no_rerank:
        print(f"初始化 reranker（{RERANK_MODEL}）...")
        reranker = get_reranker(RERANK_MODEL)

    records: list[dict] = []
    for i, case in enumerate(cases, 1):
        q = case["query"]
        relevant = set(case["relevant_ids"])
        # 一次向量检索取 top-10，同时供纯向量 top3 与混合粗检使用
        vec10 = vector_query(q, provider, top_k=10)["results"]
        coarse = hybrid_search(q, vec10, index, text_by_id, meta_by_id, top_k=10)

        top: dict[str, list[str]] = {
            "vector": [r["chunk_id"] for r in vec10[:3]],
            "hybrid": [r["chunk_id"] for r in coarse[:3]],
        }
        margins: dict[str, float] = {}
        if reranker:
            refined = rerank_documents(q, coarse, provider=reranker, top_n=3)
            top["hybrid_rerank"] = [r["chunk_id"] for r in refined]
            if len(refined) >= 2:
                margins["hybrid_rerank"] = round(refined[0]["score"] - refined[1]["score"], 4)

        rec = {
            "id": case["id"],
            "query": q,
            "relevant_ids": case["relevant_ids"],
            "intent": case["intent"],
            "module": case["module"],
            "n_relevant": len(relevant),
            "top": top,
            "hit1": {s: hit(top[s][:1], relevant) for s in top},
            "hit3": {s: hit(top[s], relevant) for s in top},
            "margin": margins,
        }
        records.append(rec)
        flags = " ".join(f"{s}={'✅' if rec['hit3'][s] else '❌'}" for s in top)
        print(f"[{i:2d}/20] {case['id']} {flags}  {q}")

    # ---- 汇总 ----
    strategies = [s for s in STRATEGIES if s in records[0]["top"]]
    summary: dict = {"total": len(records), "by_strategy": {}}
    for s in strategies:
        summary["by_strategy"][s] = {
            "hit@1": rate([r["hit1"][s] for r in records]),
            "hit@3": rate([r["hit3"][s] for r in records]),
        }
        single = [r for r in records if r["n_relevant"] == 1]
        multi = [r for r in records if r["n_relevant"] > 1]
        summary["by_strategy"][s]["hit@3_single"] = rate([r["hit3"][s] for r in single])
        summary["by_strategy"][s]["hit@3_multi"] = rate([r["hit3"][s] for r in multi])
        by_intent: dict[str, list[bool]] = defaultdict(list)
        for r in records:
            by_intent[r["intent"]].append(r["hit3"][s])
        summary["by_strategy"][s]["hit@3_by_intent"] = {
            k: rate(v) for k, v in sorted(by_intent.items())
        }

    # 低 margin 与命中的关系（检验 8.2 的信号能否泛化）
    if "hybrid_rerank" in strategies:
        low = [r for r in records if r["margin"].get("hybrid_rerank", 1) < 0.2]
        summary["low_margin"] = {
            "threshold": 0.2,
            "n_low": len(low),
            "n_low_hit3": sum(r["hit3"]["hybrid_rerank"] for r in low),
            "low_cases": [
                {"id": r["id"], "margin": r["margin"]["hybrid_rerank"],
                 "hit3": r["hit3"]["hybrid_rerank"]} for r in low
            ],
        }

    payload = {
        "meta": data["meta"],
        "summary": summary,
        "records": records,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "retrieval_eval.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- Markdown 报告 ----
    lines = [
        "# 8.3 检索评测集：命中率@3 基线",
        "",
        f"> 评测集：`eval/retrieval_cases.json`（{len(records)} 条 query，覆盖 24 条用例）；",
        "> 检索底库：`history_cases_sf`（硅基流动 bge-m3，24 chunk）；",
        f"> 精排：`{RERANK_MODEL}`（未启用 rerank 时此项缺失）。",
        "",
        "## 一、主指标：命中率@3",
        "",
        "| 策略 | 命中率@3 | 命中率@1 | 单用例@3 | 多用例@3 |",
        "|---|---|---|---|---|",
    ]
    for s in strategies:
        d = summary["by_strategy"][s]
        lines.append(
            f"| {s} | **{d['hit@3']:.0%}** | {d['hit@1']:.0%} | "
            f"{d['hit@3_single']:.0%} | {d['hit@3_multi']:.0%} |"
        )
    lines += [
        "",
        "> 命中率@k：top-k 中含任一 relevant_id 即命中。单用例/多用例分开列，避免多条标注抬高整体。",
        "",
        "## 二、按意图分组（命中率@3）",
        "",
        "| 意图 | " + " | ".join(strategies) + " |",
        "|---|---|" + "---|" * len(strategies),
    ]
    intents = sorted({r["intent"] for r in records})
    for intent in intents:
        cells = [f"{summary['by_strategy'][s]['hit@3_by_intent'][intent]:.0%}" for s in strategies]
        lines.append(f"| {intent} | " + " | ".join(cells) + " |")

    lines += ["", "## 三、未命中明细（最强策略）", ""]
    best = max(strategies, key=lambda s: summary["by_strategy"][s]["hit@3"])
    misses = [r for r in records if not r["hit3"][best]]
    if misses:
        for r in misses:
            lines.append(
                f"- **{r['id']}** `{r['intent']}` {r['query']} "
                f"→ 期望 {','.join(r['relevant_ids'])}，实得 top3 {','.join(r['top'][best])}"
            )
    else:
        lines.append(f"- 无。{best} 在 20 条 query 上全部命中。")

    if "low_margin" in summary:
        lm = summary["low_margin"]
        lines += [
            "",
            "## 四、低置信度信号（rerank margin < 0.2）",
            "",
            f"- 低 margin query：{lm['n_low']} 条，其中命中 {lm['n_low_hit3']} 条。",
            "- " + "；".join(
                f"{c['id']} margin={c['margin']} hit3={'✅' if c['hit3'] else '❌'}"
                for c in lm["low_cases"]
            ) if lm["low_cases"] else "- 无。",
        ]

    lines += [
        "",
        "## 五、结论",
        "",
        "（运行后人工填写）",
        "",
    ]
    (OUT_DIR / "retrieval_eval.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\n命中率@3：")
    for s in strategies:
        d = summary["by_strategy"][s]
        print(f"  {s:16s} {d['hit@3']:.0%}  (top1 {d['hit@1']:.0%})")
    print(f"报告：{(OUT_DIR / 'retrieval_eval.md').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
