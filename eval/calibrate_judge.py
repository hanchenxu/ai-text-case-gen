"""校准：把 LLM-as-judge 分数与评审分对比，生成评测报告。

评审分文件支持两种格式：
  1. 简单 dict：{"eval_01": 1, ...}
  2. 带来源说明：{"_meta": {...}, "scores": {"eval_01": 1, ...}}

常用命令：
  python eval/calibrate_judge.py
  python eval/calibrate_judge.py --scores eval/artifacts/review_anchors.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

from judge_llm import DIMENSIONS, DIM_LABELS, EVAL_DIR, RUBRIC_VERSION, normalize_score

DEFAULT_JUDGE = EVAL_DIR / "artifacts" / "judge_scores.json"
DEFAULT_ANCHORS = EVAL_DIR / "review_anchors.json"
DEFAULT_OUT = EVAL_DIR / "artifacts" / "calibration.json"
DEFAULT_REPORT = EVAL_DIR / "artifacts" / "report.md"


def load_anchor_file(path: Path) -> tuple[dict[str, float], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "scores" in data:
        meta = data.get("_meta", {})
        scores = data["scores"]
    else:
        meta, scores = {}, data
    if not isinstance(scores, dict):
        raise ValueError("评审分文件必须是对象或含 scores 对象")
    clean: dict[str, float] = {}
    for cid, value in scores.items():
        if str(cid).startswith("_"):
            continue
        clean[str(cid)] = float(normalize_score(value))
    return clean, meta


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return None
    return round(num / (dx * dy), 3)


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        avg = (i + 1 + j) / 2  # 名次从 1 开始，同名取平均
        for k in range(i, j):
            out[order[k]] = avg
        i = j
    return out


def spearman(xs: list[float], ys: list[float]) -> float | None:
    return pearson(_ranks(xs), _ranks(ys))


def linear_fit(xs: list[float], ys: list[float]) -> tuple[float | None, float | None]:
    if len(xs) < 2:
        return None, None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return None, None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    intercept = my - slope * mx
    return round(slope, 3), round(intercept, 3)


def calibrate(judge_path: Path, anchor_path: Path, out: Path, report_path: Path) -> dict[str, Any]:
    judge = json.loads(judge_path.read_text(encoding="utf-8"))
    anchors, meta = load_anchor_file(anchor_path)
    judged = [r for r in judge.get("cases", []) if r.get("status") == "judged" and r["id"] in anchors]
    if not judged:
        raise ValueError("judge 结果与评审分没有交集，无法校准")

    xs = [float(r["overall_0_2"]) for r in judged]
    ys = [anchors[r["id"]] for r in judged]
    diffs = [x - y for x, y in zip(xs, ys)]
    slope, intercept = linear_fit(xs, ys)
    p = pearson(xs, ys)
    rho = spearman(xs, ys)

    metrics = {
        "n": len(judged),
        "pearson": p,
        "spearman": rho,
        "mae_0_2": round(sum(abs(d) for d in diffs) / len(diffs), 3),
        "exact_agreement": round(sum(abs(d) < 1e-6 for d in diffs) / len(diffs), 3),
        "adjacent_agreement": round(sum(abs(d) <= 1 for d in diffs) / len(diffs), 3),
        "normalized_agreement": round(1 - sum(abs(d) for d in diffs) / len(diffs) / 2, 3),
        "linear_fit_slope": slope,
        "linear_fit_intercept": intercept,
        "target_correlation": 0.7,
        "target_met": (p is not None and p >= 0.7) or (rho is not None and rho >= 0.7),
    }

    dim_means: dict[str, float | None] = {}
    for d in DIMENSIONS:
        vals = [next(x["score"] for x in r["dimensions"] if x["name"] == d) for r in judged]
        dim_means[d] = round(sum(vals) / len(vals), 3)

    payload = {
        "calibrated_at": datetime.now().isoformat(timespec="seconds"),
        "rubric_version": RUBRIC_VERSION,
        "judge_mode": judge.get("mode"),
        "judge_model": judge.get("model"),
        "anchor_source": meta,
        "metrics": metrics,
        "dimension_means": dim_means,
        "baseline": {
            "total_cases": len(json.loads((EVAL_DIR / "cases.json").read_text(encoding="utf-8"))["cases"]),
            "judge_total": judge.get("summary", {}).get("total"),
            "judge_judged": judge.get("summary", {}).get("judged"),
        },
        "per_case": [
            {
                "id": r["id"],
                "name": r["name"],
                "type": r["type"],
                "judge_0_2": r["overall_0_2"],
                "anchor_0_2": anchors[r["id"]],
                "diff": round(r["overall_0_2"] - anchors[r["id"]], 3),
                "coverage": r["point_coverage"],
                "dimensions": {d["name"]: d["score"] for d in r["dimensions"]},
                "rationale": r.get("rationale", ""),
            }
            for r in judged
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(render_report(payload), encoding="utf-8")
    return payload


def render_report(payload: dict[str, Any]) -> str:
    m = payload["metrics"]
    meta = payload["anchor_source"]
    provenance = meta.get("provenance", "未标注")
    note = meta.get("note", "")
    dims = payload["dimension_means"]
    lines = [
        "# 15.2 LLM-as-judge 评测报告",
        "",
        f"> 生成时间：{payload['calibrated_at']} · rubric：`{payload['rubric_version']}` · judge 模式：`{payload['judge_mode']}` · 模型：`{payload['judge_model']}`",
        "",
        "## 结论",
        "",
        f"- 参与校准样本：**{m['n']} 条**（评测集共 {payload['baseline']['total_cases']} 条，judge 已评分 {payload['baseline']['judge_judged']} 条）。",
        f"- Pearson 相关系数：**{m['pearson']}**；Spearman 等级相关：**{m['spearman']}**。验收目标：≥ **{m['target_correlation']}**。",
        f"- 结论：**{'达标' if m['target_met'] else '未达标'}**（两个相关系数任一达到 0.7 即视为趋势一致；样本量小，结论只作本期回归基线）。",
        f"- 平均绝对误差 MAE：**{m['mae_0_2']}/2**；完全一致率 **{m['exact_agreement']:.0%}**；相邻一致率（差值≤1）**{m['adjacent_agreement']:.0%}**。",
        "",
        "## 评审分来源与诚实声明",
        "",
        f"- 来源标记：`{provenance}`。",
    ]
    if note:
        lines.append(f"- 说明：{note}")
    lines += [
        "- 若来源非真人，本报告不得被解读为“真人试用反馈”；它只表示按同一 rubric 建立的校准锚点。",
        "",
        "## Rubric",
        "",
        "| 维度 | 含义 | 均值（0-2） |",
        "| --- | --- | ---: |",
    ]
    for d in DIMENSIONS:
        v = dims.get(d)
        lines.append(f"| `{d}` | {DIM_LABELS[d]} | {v if v is not None else 'N/A'} |")
    lines += [
        "",
        "每项 0/1/2：2=满足，1=部分满足，0=明显失败。模型维度分保留为解释，但最终总分用确定性公式计算：",
        "`final = 2 × point_coverage − 矛盾(1.0)/虚构规则(0.5) − 重复或不可执行(0.5) − 结构扣分(0~0.5) − 安全扣分(0~0.5)`，再截断到 0~2。",
        "要点裁决分 covered=1 / partial=0.5 / missing=0，直接决定 `point_coverage`；误报经 `normalize_issues()` 降级为建议，不扣分。",
        "",
        "## 逐条校准明细",
        "",
        "| id | 类型 | judge | 锚点 | 差值 | 覆盖率 | cov | acc | struct | exec | safety |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in payload["per_case"]:
        d = r["dimensions"]
        lines.append(
            f"| {r['id']} | {r['type']} | {r['judge_0_2']} | {r['anchor_0_2']} | {r['diff']:+} | "
            f"{r['coverage']} | {d['coverage']} | {d['accuracy']} | {d['structure']} | "
            f"{d['executability']} | {d['safety']} |"
        )
    lines += [
        "",
        "## 误差较大的样本",
        "",
    ]
    bad = sorted(payload["per_case"], key=lambda r: abs(r["diff"]), reverse=True)[:3]
    for r in bad:
        lines += [
            f"### {r['id']} · {r['name']}（差值 {r['diff']:+}）",
            "",
            f"- judge 评价：{r['rationale'] or '（无）'}",
            f"- 锚点分：{r['anchor_0_2']}；judge 分：{r['judge_0_2']}；要点覆盖率：{r['coverage']}。",
            "",
        ]
    lines += [
        "## 局限",
        "",
        "- 校准样本只有已有生成结果的 10 条，且锚点为主观阅读评分；小样本相关系数波动大。",
        "- 50 条全量生成结果尚未跑（留待 15.3 一键回归），因此本报告不是全量质量结论。",
        "- judge 与被测生成使用同一模型族时，可能存在同源偏好；后续应换更强或不同模型做交叉复核。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="校准 judge 与评审分并生成报告")
    ap.add_argument("--judge", type=Path, default=DEFAULT_JUDGE)
    ap.add_argument("--scores", type=Path, default=DEFAULT_ANCHORS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = ap.parse_args()
    payload = calibrate(args.judge, args.scores, args.out, args.report)
    m = payload["metrics"]
    print(f"校准 {m['n']} 条 · Pearson={m['pearson']} · Spearman={m['spearman']} · MAE={m['mae_0_2']}")
    print(f"报告：{args.report}")
    print(f"明细：{args.out}")


if __name__ == "__main__":
    main()
