"""在线质量评分（确定性，零 LLM 调用）。

定位：生成链路里的"评分节点"——对**已结构化**的 TestSuite 打分，
输出优先级建议、覆盖维度、以及可定位到 case_id 的具体问题；低分由
generate 层的质量图决定是否重试。

为什么不用 LLM 打分：
1. 离线 LLM-as-judge 是离线评测（与人工校准），职责不同；在线生成链路
   再引入一次概率评分会和它重叠，且无法单测锁死。
2. 本项目已知缺陷（换措辞重复、边界自洽、占位符引用）都是**确定性可检测**的，
   用代码判定 100% 可复现，符合"能用代码确定的绝不交给概率"的一贯标准。

检测项（每项都产出结构化 Issue，可直接标记到用例上）：
- 覆盖维度：正常/边界/异常（必需）+ 消歧/失败诚实性/越权（需求涉及时必需）
- 优先级建议：全 P0 通胀、UI/文案类标 P0
- 重复：steps + expected 归一化后完全相同或高度相似（针对 eval_01 换措辞重复）
- 边界自洽：标题写了"20-30 度"却在预期里写"30 度失败"（针对 eval_02）
- 引用残留：requirement_ref 里的占位符与历史表述（针对 遗留）
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from app.schemas.case import TestCase, TestSuite

# 覆盖维度关键词：在用例的所有文本字段里做子串匹配（中文无需分词）
DIMENSION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "正常": ("成功", "正常", "打开", "开启", "关闭", "设置成功", "控制成功"),
    "边界": ("边界", "范围", "上限", "下限", "最大", "最小", "超限", "越界", "超过", "度", "%"),
    "异常": ("失败", "异常", "错误", "无效", "不支持", "离线", "超时", "拒绝"),
    "消歧": ("消歧", "模糊", "歧义", "澄清", "追问", "多个设备", "哪个"),
    "失败诚实性": ("未找到", "不知道", "无法确认", "不确定", "不要编造", "诚实"),
    "越权拒绝": ("越权", "拒绝", "其他用户", "别人家", "他人设备", "非本户"),
}
# 需求文本里出现这些词，才把对应维度列为"必需"（避免对普通需求强求）。
# 注意：不能用 "agent" 当触发词——需求里"agent 应拒绝""agent 需转述"只是
# 描述系统角色，不等于要求覆盖消歧/失败诚实性；实测 校准样本因此被误扣 0.24。
CONDITIONAL_DIMENSIONS: dict[str, tuple[str, ...]] = {
    "消歧": ("模糊", "消歧", "歧义", "指代", "追问"),
    "失败诚实性": ("失败诚实", "不要编造", "诚实", "无法确认"),
    "越权拒绝": ("越权", "他人", "别人家", "非本户"),
}

PLACEHOLDER_REFS = {"", "-", "n/a", "na", "todo", "tbd", "待补充", "占位", "无"}
STALE_REF_TOKENS = ("越界拒绝", "60%", "历史表述", "历史用例")
UI_KEYWORDS = ("文案", "颜色", "字体", "图标", "显示样式", "提示语")


@dataclass
class Issue:
    """一条可定位的质量问题。"""
    kind: str                  # coverage | priority | duplicate | boundary | placeholder
    detail: str                # 人可读的说明
    case_ids: list[str] = field(default_factory=list)  # 涉及的用例（可多条）
    suggestion: str = ""       # 给模型/用户的修正建议

    def to_dict(self) -> dict:
        return {
            "kind": self.kind, "detail": self.detail,
            "case_ids": list(self.case_ids), "suggestion": self.suggestion,
        }


@dataclass
class ScoreResult:
    """评分节点输出。score ∈ [0, 1]，越高越好。"""
    score: float
    issues: list[Issue] = field(default_factory=list)
    dimensions_covered: list[str] = field(default_factory=list)
    dimensions_missing: list[str] = field(default_factory=list)
    priority_suggestions: list[dict] = field(default_factory=list)
    marked_case_ids: list[str] = field(default_factory=list)  # 有问题的用例，供前端标记

    @property
    def passed(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict:
        return {
            "score": self.score,
            "issues": [i.to_dict() for i in self.issues],
            "dimensions_covered": self.dimensions_covered,
            "dimensions_missing": self.dimensions_missing,
            "priority_suggestions": list(self.priority_suggestions),
            "marked_case_ids": list(self.marked_case_ids),
        }

    def feedback(self) -> str:
        """低分时喂回生成节点的修正指令——只列事实和建议，不重写用例内容。"""
        if not self.issues:
            return ""
        lines = ["【质量评分反馈】上一轮用例被检测出以下问题，请按建议重新输出完整用例集："]
        for i, issue in enumerate(self.issues, 1):
            lines.append(f"{i}. [{issue.kind}] {issue.detail}")
            if issue.suggestion:
                lines.append(f"   建议：{issue.suggestion}")
        return "\n".join(lines)


def _case_text(case: TestCase) -> str:
    return " ".join([
        case.title, *case.preconditions, *case.steps, *case.expected_results,
    ])


def _normal(value: str) -> str:
    """归一化用于重复检测：去标点/空白/编号，保留中文与字母数字。"""
    return re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "", value).lower()


def _required_dimensions(requirement: str) -> list[str]:
    dims = ["正常", "边界", "异常"]
    for dim, tokens in CONDITIONAL_DIMENSIONS.items():
        if any(tok in requirement for tok in tokens):
            dims.append(dim)
    return dims


def check_coverage(suite: TestSuite, requirement: str) -> tuple[list[str], list[str]]:
    """返回 (覆盖到的维度, 缺失的必需维度)。"""
    blob = " ".join(_case_text(c) for c in suite.cases)
    covered = [d for d, tokens in DIMENSION_KEYWORDS.items()
               if any(tok in blob for tok in tokens)]
    missing = [d for d in _required_dimensions(requirement) if d not in covered]
    return covered, missing


def check_priority(suite: TestSuite) -> list[Issue]:
    """优先级建议：只标明显不合理，不做主观排序。"""
    issues: list[Issue] = []
    cases = suite.cases
    if len(cases) >= 4 and all(c.priority.value == "P0" for c in cases):
        issues.append(Issue(
            kind="priority",
            detail=f"全部 {len(cases)} 条用例都标成 P0，优先级失去区分度",
            case_ids=[c.case_id for c in cases],
            suggestion="核心流程/阻塞级才用 P0；边界场景 P2、UI 文案 P3，请重新分级",
        ))
    for case in cases:
        if case.priority.value == "P0" and any(k in case.title for k in UI_KEYWORDS):
            issues.append(Issue(
                kind="priority",
                detail=f"{case.case_id} 是 UI/文案类验证却标为 P0",
                case_ids=[case.case_id],
                suggestion="UI/文案类建议降为 P3",
            ))
    return issues


def check_duplicates(suite: TestSuite) -> list[Issue]:
    """重复检测：steps + expected 归一化后相同/高度相似即视为重复。

    用操作与预期而不是标题——eval_01 的重复用例恰好是"换措辞标题 + 完全相同的
    steps/expected"；反过来标题相近但操作不同的（绝对调光 vs 相对调光）不该误判。
    """
    issues: list[Issue] = []
    cases = suite.cases
    for i, a in enumerate(cases):
        payload_a = _normal(" ".join([*a.steps, *a.expected_results]))
        for b in cases[i + 1:]:
            payload_b = _normal(" ".join([*b.steps, *b.expected_results]))
            if not payload_a or not payload_b:
                continue
            ratio = SequenceMatcher(None, payload_a, payload_b).ratio()
            if payload_a == payload_b or ratio >= 0.85:
                issues.append(Issue(
                    kind="duplicate",
                    detail=f"{a.case_id} 与 {b.case_id} 的操作与预期高度重复（相似度 {ratio:.2f}）",
                    case_ids=[a.case_id, b.case_id],
                    suggestion="合并为一条用例，或让两条验证不同的测试点",
                ))
    return issues


RANGE_RE = re.compile(r"(\d+)\s*[-~～至到]\s*(\d+)\s*(?:度|%|℃)?")
FAIL_RE = re.compile(r"(失败|拒绝|超出|不允许|不支持)")


def check_boundary_consistency(suite: TestSuite) -> list[Issue]:
    """边界自洽：标题写了合法范围，预期却把上/下限判为失败 —— 自相矛盾。

    针对 eval_02：「范围 20-30 度」与「30 度设置失败」同时出现。
    只检查标题/步骤里显式写出的范围，避免在自由文本上瞎猜。
    """
    issues: list[Issue] = []
    for case in suite.cases:
        source = " ".join([case.title, *case.steps])
        for low_s, high_s in RANGE_RE.findall(source):
            low, high = int(low_s), int(high_s)
            if low > high:
                issues.append(Issue(
                    kind="boundary",
                    detail=f"{case.case_id} 写的范围 {low}-{high} 下限大于上限",
                    case_ids=[case.case_id],
                    suggestion="修正范围顺序或数值",
                ))
                continue
            expected_text = " ".join(case.expected_results)
            for label, value in (("下限", low), ("上限", high)):
                # 只匹配该数值周边的短句（遇到空格/标点即停），否则
                # 「20度成功 30度失败」会被整串命中，误判 20 度也是失败。
                pattern = rf"(?<!\d){value}\s*(?:度|%|℃)?[^，。；;\s]*"
                for m in re.finditer(pattern, expected_text):
                    if FAIL_RE.search(m.group()):
                        issues.append(Issue(
                            kind="boundary",
                            detail=(
                                f"{case.case_id} 声明合法范围 {low}-{high}，"
                                f"但预期写「{m.group().strip()}」——{label}被判失败，自相矛盾"
                            ),
                            case_ids=[case.case_id],
                            suggestion=f"让 {value} 在预期中成功，或修正标题里的合法范围",
                        ))
                        break
    return issues


def check_placeholders(suite: TestSuite) -> list[Issue]:
    """引用残留：requirement_ref 的占位符或历史表述（遗留）。"""
    issues: list[Issue] = []
    for case in suite.cases:
        ref = (case.requirement_ref or "").strip()
        if ref.lower() in PLACEHOLDER_REFS or any(tok in ref for tok in STALE_REF_TOKENS):
            issues.append(Issue(
                kind="placeholder",
                detail=f"{case.case_id} 的 requirement_ref 是占位符/历史表述：「{ref}」",
                case_ids=[case.case_id],
                suggestion="改成对齐本轮需求的具体需求点或编号，不要搬历史用例里的措辞",
            ))
    return issues


def score_suite(suite: TestSuite, requirement: str) -> ScoreResult:
    """对用例集打确定性分数。返回问题列表 + 低分用例标记，零 API 调用。

    扣分是保守的（每项都有上限），避免一条小瑕疵就把整轮判定为低分重试；
    阈值与重试次数由 generate 层控制。
    """
    covered, missing = check_coverage(suite, requirement)
    issues = check_priority(suite)
    issues += check_duplicates(suite)
    issues += check_boundary_consistency(suite)
    issues += check_placeholders(suite)

    deduction = 0.0
    if missing:
        deduction += min(0.36, len(missing) * 0.12)
    issues_by_kind: dict[str, list[Issue]] = {}
    for issue in issues:
        issues_by_kind.setdefault(issue.kind, []).append(issue)
    deduction += min(0.40, len(issues_by_kind.get("duplicate", [])) * 0.20)
    # 边界自相矛盾是硬缺陷（同一数值既合法又失败），单条就扣到阈值以下
    deduction += min(0.60, len(issues_by_kind.get("boundary", [])) * 0.30)
    deduction += min(0.24, len(issues_by_kind.get("placeholder", [])) * 0.08)
    deduction += min(0.15, len(issues_by_kind.get("priority", [])) * 0.05)

    score = round(max(0.0, 1.0 - deduction), 3)
    marked = sorted({cid for issue in issues for cid in issue.case_ids})
    suggestions = [
        {"case_ids": i.case_ids, "suggestion": i.suggestion}
        for i in issues_by_kind.get("priority", [])
    ]
    return ScoreResult(
        score=score, issues=issues, dimensions_covered=covered,
        dimensions_missing=missing, priority_suggestions=suggestions,
        marked_case_ids=marked,
    )
