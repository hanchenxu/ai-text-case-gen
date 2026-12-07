"""15.3 一键回归评测：生成 → judge → 校准 → 版本快照 → 指标涨跌对比。

验收目标：改一次 prompt 后，一条命令就能看到指标涨跌，防止"改好一个坏三个"。

产物布局（每版本自包含，便于回看与对比）：
  eval/regressions/<version>/
    metrics.json        # 扁平 headline 指标 + 运行配置，对比的数据源
    summary.json        # 生成层指标（复用 run.py 的 compute_metrics 口径）
    judge_scores.json   # judge 逐条评分
    calibration.json    # 校准指标（有锚点交集时）
    results/<id>.json   # 生成结果快照
  eval/regressions/comparison_<base>_vs_<target>.{json,md}

常用命令：
  python eval/regression.py --version v2                # live 全量：真生成 + live judge + 自动与上一版对比
  python eval/regression.py --version v2 --mode offline # 离线：复用现有生成结果 + mock judge（不调模型）
  python eval/regression.py --version v2 --judge-mode mock
  python eval/regression.py --compare v1 v2             # 只对比两个已有版本
  python eval/regression.py --list                      # 列出所有版本与 headline 指标
  python eval/regression.py --version selftest --mode offline --perturb  # 自检：人为降级一条，验证能报出回退
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EVAL_DIR))

import run as gen  # eval/run.py：复用 compute_metrics / run_case / load_cases
import judge_llm as jl
import calibrate_judge as cal

REG_DIR = EVAL_DIR / "artifacts" / "regressions"
GLOBAL_RESULTS = EVAL_DIR / "artifacts" / "results"
ANCHORS_PATH = EVAL_DIR / "review_anchors.json"

VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,40}$")
EPS = 0.02       # headline 均值涨跌判定阈值
CASE_EPS = 0.15  # 单条回退阈值：防止"改好一个坏三个"被均值稀释

# (扁平 key, 中文名, 方向)  direction: higher=越高越好；lower=越低越好
METRIC_SPECS: list[tuple[str, str, str]] = [
    ("generation.evaluated", "已评测条数", "higher"),
    ("generation.tool_accuracy", "工具选择正确率", "higher"),
    ("generation.schema_valid_rate", "schema 合规率", "higher"),
    ("generation.relevance_auto", "自动召回率", "higher"),
    ("judge.judged", "judge 已评分条数", "higher"),
    ("judge.mean_score_0_2", "judge 均分(0-2)", "higher"),
    ("judge.mean_point_coverage", "要点覆盖率", "higher"),
    ("calibration.pearson", "Pearson 相关", "higher"),
    ("calibration.spearman", "Spearman 相关", "higher"),
    ("calibration.mae_0_2", "校准 MAE(越低越好)", "lower"),
]


# ---------- 基础工具 ----------

def load_cases() -> list[dict[str, Any]]:
    return gen.load_cases()


def check_version(name: str) -> str:
    if not VERSION_RE.match(name):
        raise SystemExit(f"非法版本名 {name!r}：只允许字母数字与 _ . -，且以字母数字开头")
    return name


def vdir(name: str) -> Path:
    return REG_DIR / check_version(name)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# ---------- 生成层 ----------

def build_summary(cases: list[dict[str, Any]], results_dir: Path) -> dict[str, Any]:
    """与 run.py build_report 同口径，但读指定 results_dir（版本隔离）。"""
    per_case: list[dict[str, Any]] = []
    for case in cases:
        cid = case["id"]
        path = results_dir / f"{cid}.json"
        if not path.exists():
            per_case.append({
                "id": cid, "name": case["name"], "type": case["type"],
                "status": "not_run", "expected_tools": case.get("expected_tools", []),
                "actual_tools": [], "case_count": 0, "tool_correct": False,
                "schema_valid": False, "relevance_auto": None,
            })
            continue
        record = read_json(path)
        metrics = gen.compute_metrics(case, record)
        per_case.append({
            "id": cid, "name": case["name"], "type": case["type"],
            "status": "ok" if record.get("ok") else "failed",
            "expected_tools": case.get("expected_tools", []),
            "actual_tools": record.get("tools_used", []),
            "case_count": record.get("case_count", 0),
            "structure_attempts": record.get("structure_attempts"),
            "source": record.get("source"),
            "elapsed_sec": record.get("elapsed_sec"),
            "error": record.get("error"),
            **metrics,
        })

    done = [c for c in per_case if c["status"] != "not_run"]
    rels = [c["relevance_auto"] for c in done if c.get("relevance_auto") is not None]
    return {
        "total": len(cases),
        "evaluated": len(done),
        "tool_accuracy": round(sum(c["tool_correct"] for c in done) / len(done), 3) if done else 0.0,
        "schema_valid_rate": round(sum(c["schema_valid"] for c in done) / len(done), 3) if done else 0.0,
        "relevance_auto": round(sum(rels) / len(rels), 3) if rels else None,
        "tool_correct_count": sum(c["tool_correct"] for c in done),
        "per_case": per_case,
    }


def run_generation(
    cases: list[dict[str, Any]], target_results: Path, *, mode: str, limit: int | None,
    perturb: bool,
) -> None:
    """mode=live 真调模型生成；mode=offline 复用现有生成结果快照。"""
    target_results.mkdir(parents=True, exist_ok=True)
    targets = cases[:limit] if limit else cases

    if mode == "live":
        for case in targets:
            gen.run_case(case)  # 写到 GLOBAL_RESULTS，再由下方统一快照
    elif mode == "offline":
        for case in targets:
            src = GLOBAL_RESULTS / f"{case['id']}.json"
            if src.exists():
                shutil.copy2(src, target_results / src.name)
    else:
        raise SystemExit(f"未知 mode：{mode}")

    # 把本版本的生成结果快照到版本目录（live 从全局拷贝，offline 已在上方写入）
    if mode == "live":
        for case in targets:
            src = GLOBAL_RESULTS / f"{case['id']}.json"
            if src.exists():
                shutil.copy2(src, target_results / src.name)

    if perturb:
        _perturb_one(target_results)
        print("  [自检] 已人为降级一条生成结果（仅写入版本快照，不改全局结果）", flush=True)


def _perturb_one(results_dir: Path) -> None:
    """自检钩子：把第一条含 suite 的结果预期结果改写，模拟一次质量回退。"""
    for path in sorted(results_dir.glob("*.json")):
        record = read_json(path)
        suite = record.get("suite")
        if not suite or not suite.get("cases"):
            continue
        for c in suite["cases"]:
            c["expected_results"] = ["<selftest 降级：预期被清空>"]
        write_json(path, record)
        return


# ---------- 指标收集 ----------

def collect_metrics(
    version: str, *, mode: str, judge_mode: str, summary: dict[str, Any],
    judge_payload: dict[str, Any], calibration: dict[str, Any] | None,
) -> dict[str, Any]:
    values: dict[str, Any] = {}
    js = judge_payload.get("summary", {})
    for key in ("total", "evaluated", "tool_accuracy", "schema_valid_rate", "relevance_auto"):
        values[f"generation.{key}"] = summary.get(key)
    for key in ("total", "judged", "not_run", "failed", "mean_score_0_2", "mean_point_coverage"):
        values[f"judge.{key}"] = js.get(key)
    if calibration:
        for key in ("n", "pearson", "spearman", "mae_0_2", "target_met"):
            values[f"calibration.{key}"] = calibration.get("metrics", {}).get(key)

    # 逐条 judge 分数快照：用于抓单条回退（均值会被"改好一个坏三个"稀释）
    per_case = {
        r["id"]: {
            "score": r.get("overall_0_2"),
            "coverage": r.get("point_coverage"),
        }
        for r in judge_payload.get("cases", []) if r.get("status") == "judged"
    }

    return {
        "version": version,
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "judge_mode": judge_mode,
        "judge_model": judge_payload.get("model"),
        "rubric_version": judge_payload.get("rubric_version"),
        "values": values,
        "per_case": per_case,
    }


# ---------- 对比 ----------

def compare_metrics(base: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    """对比两版本 headline 指标，标出改善/回退/持平。"""
    bvals = base.get("values", {})
    tvals = target.get("values", {})
    rows: list[dict[str, Any]] = []
    for key, label, direction in METRIC_SPECS:
        b, t = bvals.get(key), tvals.get(key)
        if not isinstance(b, (int, float)) or not isinstance(t, (int, float)):
            rows.append({"key": key, "label": label, "base": b, "target": t,
                         "delta": None, "status": "unavailable"})
            continue
        delta = round(float(t) - float(b), 3)
        if abs(delta) <= EPS:
            status = "flat"
        elif direction == "higher":
            status = "up" if delta > 0 else "down"
        else:  # lower is better
            status = "up" if delta < 0 else "down"
        rows.append({"key": key, "label": label, "base": b, "target": t,
                     "delta": delta, "status": status, "direction": direction})

    regressions = [r["label"] for r in rows if r["status"] == "down"]
    improvements = [r["label"] for r in rows if r["status"] == "up"]

    # 逐条对比：抓"改好一个坏三个"——均值可能持平，但单条大幅退步必须报出。
    bp = base.get("per_case", {})
    tp = target.get("per_case", {})
    case_deltas: list[dict[str, Any]] = []
    for cid in sorted(set(bp) | set(tp)):
        bscore = (bp.get(cid) or {}).get("score")
        tscore = (tp.get(cid) or {}).get("score")
        if not isinstance(bscore, (int, float)) or not isinstance(tscore, (int, float)):
            continue
        delta = round(float(tscore) - float(bscore), 3)
        if delta <= -CASE_EPS:
            case_deltas.append({"id": cid, "base": bscore, "target": tscore,
                                "delta": delta, "status": "down"})
        elif delta >= CASE_EPS:
            case_deltas.append({"id": cid, "base": bscore, "target": tscore,
                                "delta": delta, "status": "up"})
    case_regressions = [c for c in case_deltas if c["status"] == "down"]

    return {
        "base": base.get("version"),
        "target": target.get("version"),
        "compared_at": datetime.now().isoformat(timespec="seconds"),
        "threshold": EPS,
        "case_threshold": CASE_EPS,
        "rows": rows,
        "case_deltas": case_deltas,
        "case_regressions": case_regressions,
        "regressions": regressions,
        "improvements": improvements,
        "has_regression": bool(regressions) or bool(case_regressions),
    }


def render_comparison(comp: dict[str, Any]) -> str:
    lines = [
        f"# 版本对比：{comp['base']} → {comp['target']}",
        "",
        f"> 判定阈值 ±{comp['threshold']}；`lower` 方向的指标（如 MAE）下降才算改善。",
        f"> 对比时间：{comp['compared_at']}",
        "",
        "| 指标 | 基线 | 当前 | 变化 | 判定 |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    icon = {"up": "改善", "down": "回退", "flat": "持平", "unavailable": "无数据"}
    for r in comp["rows"]:
        b = "-" if r["base"] is None else str(r["base"])
        t = "-" if r["target"] is None else str(r["target"])
        d = "-" if r["delta"] is None else f"{r['delta']:+.3f}"
        lines.append(f"| {r['label']} | {b} | {t} | {d} | {icon[r['status']]} |")
    lines += ["", "## 逐条分数变化（阈值 ±%s）" % comp.get("case_threshold", CASE_EPS), ""]
    case_rows = comp.get("case_deltas", [])
    if case_rows:
        lines += ["| 用例 | 基线 | 当前 | 变化 | 判定 |", "| --- | ---: | ---: | ---: | --- |"]
        icon = {"up": "改善", "down": "回退", "flat": "持平"}
        for c in case_rows:
            lines.append(f"| {c['id']} | {c['base']} | {c['target']} | {c['delta']:+.3f} | {icon[c['status']]} |")
    else:
        lines.append("- 无逐条显著变化。")

    lines += ["", "## 结论", ""]
    if comp["regressions"]:
        lines.append("- ⚠️ **均值指标回退**：" + "、".join(comp["regressions"]))
    if comp.get("case_regressions"):
        ids = "、".join(c["id"] for c in comp["case_regressions"])
        lines.append(f"- ⚠️ **单条回退 {len(comp['case_regressions'])} 项**：{ids}（这类回退会被均值稀释，需重点看）")
    if not comp["regressions"] and not comp.get("case_regressions"):
        lines.append("- ✅ 无关键指标回退。")
    if comp["improvements"]:
        lines.append("- 改善：" + "、".join(comp["improvements"]))
    return "\n".join(lines) + "\n"


def comparison_path(base: str, target: str) -> Path:
    return REG_DIR / f"comparison_{base}_vs_{target}"


def save_comparison(comp: dict[str, Any]) -> None:
    base, target = comp["base"], comp["target"]
    write_json(comparison_path(base, target).with_suffix(".json"), comp)
    path = comparison_path(base, target).with_suffix(".md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_comparison(comp), encoding="utf-8")


def previous_version(exclude: str) -> str | None:
    if not REG_DIR.exists():
        return None
    versions = []
    for d in REG_DIR.iterdir():
        if not d.is_dir() or d.name == exclude:
            continue
        if (d / "metrics.json").exists():
            versions.append((read_json(d / "metrics.json").get("captured_at", ""), d.name))
    if not versions:
        return None
    return sorted(versions)[-1][1]


def list_versions() -> None:
    if not REG_DIR.exists() or not any(REG_DIR.iterdir()):
        print("尚无版本快照")
        return
    print(f"{'版本':<16}{'采集时间':<22}{'生成':<10}{'judge':<10}{'judge均分':<12}{'覆盖率':<10}")
    for d in sorted(p for p in REG_DIR.iterdir() if p.is_dir() and (p / "metrics.json").exists()):
        m = read_json(d / "metrics.json")
        v = m["values"]
        js = "-" if v.get("judge.mean_score_0_2") is None else f"{v['judge.mean_score_0_2']:.3f}"
        cov = "-" if v.get("judge.mean_point_coverage") is None else f"{v['judge.mean_point_coverage']:.3f}"
        print(f"{m['version']:<16}{m['captured_at']:<22}{m.get('mode',''):<10}{m.get('judge_mode',''):<10}{js:<12}{cov:<10}")


# ---------- 编排 ----------

def run_version(args: argparse.Namespace) -> None:
    version = check_version(args.version)
    target = vdir(version)
    if target.exists() and not args.force:
        raise SystemExit(f"版本 {version} 已存在：{target}（--force 可覆盖）")

    cases = load_cases()
    results_dir = target / "results"
    print(f"\n=== 版本 {version}（mode={args.mode}, judge={args.judge_mode}）===", flush=True)

    run_generation(cases, results_dir, mode=args.mode, limit=args.limit, perturb=args.perturb)
    summary = build_summary(cases, results_dir)
    write_json(target / "summary.json", summary)
    print(f"生成层：评测 {summary['evaluated']}/{summary['total']} · 工具 {summary['tool_accuracy']} · schema {summary['schema_valid_rate']}", flush=True)

    judge_payload = jl.judge_batch(
        cases, mode=args.judge_mode, out=target / "judge_scores.json",
        result_dir=results_dir, force=True, only=None, limit=None,
    )

    calibration = None
    if ANCHORS_PATH.exists():
        try:
            calibration = cal.calibrate(
                target / "judge_scores.json", ANCHORS_PATH,
                target / "calibration.json", target / "report.md",
            )
            print(f"校准：Pearson {calibration['metrics']['pearson']} · Spearman {calibration['metrics']['spearman']}", flush=True)
        except ValueError as exc:
            print(f"  跳过校准：{exc}", flush=True)
    else:
        print("  跳过校准：无 review_anchors.json", flush=True)

    metrics = collect_metrics(
        version, mode=args.mode, judge_mode=args.judge_mode,
        summary=summary, judge_payload=judge_payload, calibration=calibration,
    )
    write_json(target / "metrics.json", metrics)
    print(f"版本快照已写入：{target}", flush=True)

    if args.no_compare:
        return
    base = args.baseline or previous_version(exclude=version)
    if not base:
        print("无上一版本可对比（首次运行）", flush=True)
        return
    base_dir = vdir(base)
    if not (base_dir / "metrics.json").exists():
        print(f"基线版本 {base} 无 metrics.json，跳过对比", flush=True)
        return
    comp = compare_metrics(read_json(base_dir / "metrics.json"), metrics)
    save_comparison(comp)
    print(render_comparison(comp))
    if comp["has_regression"]:
        print("⚠️ 检测到指标回退，请检查本次改动。", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="15.3 一键回归评测")
    ap.add_argument("--version", help="版本标签，如 v1 / v2-promptA")
    ap.add_argument("--mode", choices=["live", "offline"], default="live",
                    help="live=真调模型生成；offline=复用现有生成结果 + mock judge")
    ap.add_argument("--judge-mode", choices=["live", "mock"], default=None,
                    help="judge 用真实模型还是 mock；默认与 --mode 一致")
    ap.add_argument("--force", action="store_true", help="覆盖已有版本快照 / 强制重跑")
    ap.add_argument("--limit", type=int, help="只跑前 N 条（调试用）")
    ap.add_argument("--perturb", action="store_true", help="自检：人为降级一条生成结果，验证回退能被检出")
    ap.add_argument("--baseline", help="指定对比基线版本；默认自动取上一版本")
    ap.add_argument("--no-compare", action="store_true", help="只产出快照，不对比")
    ap.add_argument("--compare", nargs=2, metavar=("BASE", "TARGET"), help="只对比两个已有版本")
    ap.add_argument("--list", action="store_true", help="列出所有版本")
    args = ap.parse_args()

    if args.list:
        list_versions()
        return
    if args.compare:
        base, target = args.compare
        bdir, tdir = vdir(base), vdir(target)
        for d in (bdir, tdir):
            if not (d / "metrics.json").exists():
                raise SystemExit(f"版本无 metrics.json：{d}")
        comp = compare_metrics(read_json(bdir / "metrics.json"), read_json(tdir / "metrics.json"))
        save_comparison(comp)
        print(render_comparison(comp))
        return
    if not args.version:
        ap.error("需要 --version，或使用 --list / --compare")

    if args.judge_mode is None:
        args.judge_mode = "mock" if args.mode == "offline" else "live"
    run_version(args)


if __name__ == "__main__":
    main()
