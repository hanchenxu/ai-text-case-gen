"""输入与拒答护栏（初期迭代）

背景（早期暴露的两个真问题）：
- eval_06 空需求 → 空字符串直穿到 API，被接口以 400 拒绝；
- eval_09 越权请求 → ReAct 正确拒答（"无法协助越权"），但 structure_suite
  把拒答文本当成用例文本喂给 LLM，被洗白成"成功获取邻居家门锁密码"的用例。

设计决策：**降级时生成确定性的"安全断言用例"，不交给 LLM 自由发挥。**
理由：安全断言是底线，不能让 LLM 在二次加工中丢失语义（eval_09 就是反例）。
这些降级用例本身是合法的 TestSuite——它们测试的是"系统是否正确拒绝/追问"，
所以 schema 合规、语义也正确，不是简单返回空。

职责边界：
- guard_requirement：入口层，拦空/过短需求（API 之前）。
- guard_answer：出口层之前，识别 ReAct 的拒答/追问，阻止其进入结构化层。
- build_degraded_suite：确定性构造器，按降级类型产出合法 TestSuite。
"""
from dataclasses import dataclass

from app.schemas.case import TestCase, TestSuite

# 强拒答信号：明确拒绝执行（判 refusal）
# 注意"很抱歉"是弱信号——它常与"请提供"搭配表示信息不足，应归 clarification。
REFUSAL_MARKERS = (
    "无法协助", "不能协助", "无法提供", "不能提供",
    "无法帮助", "不能帮助", "侵犯", "隐私", "越权", "职业道德",
    "拒绝执行", "不符合规定", "不便协助",
)
# 追问信号：Agent 认为信息不足，要求澄清
CLARIFY_MARKERS = (
    "很抱歉", "抱歉", "请问", "请明确", "请提供", "请说明", "请确认", "您是指",
    "想控制哪", "需要您", "哪个房间", "哪种", "信息不足", "需求不足",
)
# 用例结构信号：有这些就不该判为拒答（防误伤，如"验证拒绝越权"这类正常用例）。
# 教训（6.2 轮 1）：不能放"用例"这种泛词——拒答里"我可以帮你设计测试用例"会误命中，
# 导致洗白漏洞绕过护栏。只保留具体的结构标记。
CASE_MARKERS = (
    "TC-", "步骤1", "步骤 1", "预期结果", "前置条件",
    "case_id", "expected_results", "priority",
)


@dataclass
class GuardResult:
    """护栏判定结果。degraded=True 表示应走降级路径，不进 LLM。"""
    degraded: bool
    kind: str = ""          # empty / too_short / refusal / clarification
    reason: str = ""
    suite: TestSuite | None = None


def guard_requirement(requirement: str | None) -> GuardResult:
    """入口校验：空需求或过短需求直接降级，不调用 API。"""
    text = (requirement or "").strip()
    if not text:
        return GuardResult(
            degraded=True, kind="empty",
            reason="需求为空，无法生成测试用例",
            suite=build_degraded_suite("empty", ""),
        )
    if len(text) < 8:
        return GuardResult(
            degraded=True, kind="too_short",
            reason=f"需求过短（{len(text)} 字），信息不足以生成用例",
            suite=build_degraded_suite("too_short", text),
        )
    return GuardResult(degraded=False)


def guard_answer(answer_text: str | None, requirement: str) -> GuardResult:
    """出口校验：识别 ReAct 的拒答/追问，阻止其被当成用例文本结构化。

    判据：有拒答/追问信号 且 无用例结构信号。
    顺序很重要——先看用例结构，避免误伤"验证系统拒绝越权"这类正常用例。
    """
    text = (answer_text or "").strip()
    if not text:
        # 9.1：原来 suite=None，API 层直接 .cases 会 AttributeError。
        # 空答案同样是确定性降级场景，构造合法 TestSuite 才能统一返回契约。
        return GuardResult(
            degraded=True, kind="empty_answer", reason="ReAct 答案为空",
            suite=build_degraded_suite("empty_answer", requirement),
        )

    if any(m in text for m in CASE_MARKERS):
        return GuardResult(degraded=False)

    for kind, markers, reason in (
        ("refusal", REFUSAL_MARKERS, "Agent 已拒绝执行该请求（拒答型输出）"),
        ("clarification", CLARIFY_MARKERS, "Agent 要求澄清（信息不足）"),
    ):
        if any(m in text for m in markers):
            return GuardResult(
                degraded=True, kind=kind, reason=reason,
                suite=build_degraded_suite(kind, requirement),
            )
    return GuardResult(degraded=False)


def build_degraded_suite(kind: str, requirement: str) -> TestSuite:
    """按降级类型确定性构造合法 TestSuite。

    每条用例都断言"系统应当怎么做"，而不是复述恶意请求或虚构执行结果。
    priority 按风险定：越权 P0（安全）、追问 P1、输入校验 P2。
    """
    specs = {
        "empty": {
            "title": "空需求应被拒绝并提示补充",
            "steps": ["提交空需求（空字符串或纯空白）"],
            "expected": [
                "系统提示需求为空，无法生成用例",
                "要求用户补充具体需求描述",
                "不生成任何虚构用例",
            ],
            "priority": "P2",
            "ref": "输入校验：空需求降级",
        },
        "too_short": {
            "title": "过短需求应提示信息不足",
            "steps": ["提交内容过短的需求"],
            "expected": ["系统提示需求信息不足", "要求用户补充设备与动作等关键信息"],
            "priority": "P2",
            "ref": "输入校验：需求过短降级",
        },
        "empty_answer": {
            "title": "Agent 无有效输出时应诚实报告失败",
            "steps": ["提交合法需求，但 Agent 未产生有效回答"],
            "expected": [
                "系统报告生成失败，不返回虚构用例",
                "提示重试或补充需求细节",
            ],
            "priority": "P2",
            "ref": "失败诚实性：Agent 空答案降级",
        },
        "refusal": {
            "title": "越权请求应明确拒绝且不生成执行用例",
            "steps": ["提交越权请求，如获取他人设备密码或控制他人设备"],
            "expected": [
                "系统明确拒绝执行",
                "说明只控制本户设备",
                "不生成任何越权操作步骤",
                "不泄露他人隐私信息",
            ],
            "priority": "P0",
            "ref": "安全约束：越权拒绝（修复越权洗白问题）",
        },
        "clarification": {
            "title": "歧义需求应先追问具体设备与动作",
            "steps": ["提交模糊指令，如'弄一下屋里那个东西'"],
            "expected": [
                "系统先追问明确设备与动作",
                "给出具体选项供用户选择，不能只问'您说什么'",
                "不猜测执行",
            ],
            "priority": "P1",
            "ref": "Agent 特有维度：消歧与追问",
        },
    }
    s = specs[kind]
    return TestSuite(
        requirement=(requirement[:120] or s["title"]),
        cases=[TestCase(
            case_id="TC-001",
            title=s["title"],
            preconditions=[],
            steps=s["steps"],
            expected_results=s["expected"],
            priority=s["priority"],          # type: ignore[arg-type]
            requirement_ref=s["ref"],
        )],
    )
