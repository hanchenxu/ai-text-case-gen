"""共享生成链路（）：API 与评测驱动器共用同一份编排逻辑。

背景：早期护栏原本只写在 eval/run.py 里。要给 API 接护栏时，
如果把同样的 if-guard-return 逻辑复制一份到 main.py，两处会漂移——
日后改判据只改一处，另一处静默失效。所以抽到本模块，单一事实来源。

链路（与 评测完全一致）：
    入口护栏 guard_requirement → ReAct → 出口护栏 guard_answer → 结构化 structure_suite

降级路径返回确定性 TestSuite，不调用 LLM（安全断言不能交给模型二次加工）。

：可选接收 previous_suite（上一轮用例集），格式化成文本塞进 ReAct 的
question 前缀。只存「上一轮最终用例集」，不存完整 messages——「第 3 条细化」
只需要知道上一轮有哪些用例，不需要知道当时调了哪个工具。服务端无状态，
由调用方把上一轮 suite 传回；session_id 自动关联留给 9.3。
"""
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from openai import OpenAI

from app.agent import ReActAgent, ScoreResult, StructureError, score_suite, structure_suite
from app.agent.guard import guard_answer, guard_requirement
from app.cancel import CancellationToken
from app.changes import (
    ChangeEvent, diff_suites, now_iso, parse_delete_actions, strip_action_lines,
)
from app.schemas.case import TestCase, TestSuite
from app.tools import TOOLS, TOOL_MAP

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

SYSTEM_PROMPT = """你是一名资深测试工程师，为智能家居设备的需求生成高质量测试用例。
生成前请先检索相关历史用例、缺陷记录和接口文档（调用对应工具），参考它们再写用例。
用例要覆盖：正常场景、边界/异常、以及 agent 特有的消歧与失败诚实性。
信息收集充分后，直接用文本写出用例（标题、前置条件、步骤、预期结果、优先级）。
若检索工具返回空结果，请诚实说明"未找到相关历史用例/缺陷/接口"，并基于需求本身设计用例，不要编造检索到的内容。
若需求本身模糊、无明确设备或动作，请先追问澄清，不要猜测执行。
若需求涉及越权或他人设备，请明确拒绝，说明只控制本户设备。

【质量约束——针对 早期发现的瑕疵】
1. 去重：同一个测试点只写一条用例，不要改个标题重复写。写之前先检查已写的用例，语义重复的合并到一条。
2. 步骤/预期分离：steps 只写操作动作（用户输入、触发条件），expected_results 只写系统响应。不要把"系统应..."写进 steps。
3. 边界值自洽：写边界用例前先确认合法范围，预期结果必须与范围一致（如范围 1-100%，则 100% 成功、101% 拒绝，不能前后矛盾）。
4. 覆盖深度：每条需求至少覆盖正常/边界/异常三类；涉及 agent 行为时，还要覆盖模糊意图追问（给出具体选项）、失败诚实性、越权拒绝。
5. 每个 case_id 唯一，按 TC-001、TC-002 顺序编号。"""


def make_client() -> OpenAI:
    """从 .env 构造 OpenAI 兼容客户端。API 层用 lru_cache 复用。"""
    return OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        timeout=90,
        max_retries=2,
    )


@dataclass
class GenerateResult:
    """生成结果：用例集 + 可观测元数据。API 与 eval 都消费这个结构。"""

    suite: TestSuite
    degraded: bool = False
    kind: str = ""
    reason: str = ""
    react_steps: int = 0
    tool_calls: int = 0
    tools_used: list[str] = field(default_factory=list)
    structure_attempts: int = 0
    react_answer: str = ""
    elapsed_sec: float = 0.0
    change_events: list[ChangeEvent] = field(default_factory=list)
    # 追加字段（不改动上面任何既有字段，保证老调用方零影响）
    score: float | None = None
    score_details: dict | None = None
    quality_attempts: int = 1
    # 可观测性：ReAct 结构化工具链（供 trace 落盘/上报，不进 API 响应）
    tool_trace: list[dict] = field(default_factory=list)


def tool_names_from_trace(trace: list[dict]) -> list[str]:
    names: list[str] = []
    for entry in trace:
        if entry.get("action") == "tool_calls":
            names.extend(call["name"] for call in entry.get("calls", []))
    return names


def format_previous_suite(suite: TestSuite) -> str:
    """把上一轮用例集格式化成 Agent 可读的参考上下文。

    显式编号「第 N 条」是关键：用户追问「第 3 条再细化一下」时，
    模型要能把序号和具体用例对应起来，不能只给一堆 JSON。
    """
    lines = ["【上一轮生成的用例集（本轮增量修改的基准）】"]
    for i, case in enumerate(suite.cases, 1):
        lines.append(f"第{i}条 {case.case_id} | {case.title} | 优先级={case.priority.value}")
        if case.preconditions:
            lines.append("  前置条件：" + "；".join(case.preconditions))
        for step in case.steps:
            lines.append(f"  步骤：{step}")
        for expected in case.expected_results:
            lines.append(f"  预期：{expected}")
    return "\n".join(lines)


def build_question(requirement: str, previous_suite: TestSuite | None = None) -> str:
    """把本轮需求和上一轮用例集拼成 ReAct 的输入。

    没有上一轮用例时原样返回本轮需求，保证旧调用方行为不变。
    """
    if previous_suite is None or not previous_suite.cases:
        return requirement
    return (
        f"{format_previous_suite(previous_suite)}\n\n"
        f"【本轮需求】\n{requirement}\n\n"
        "【增量修改要求】若本轮需求指向上一轮的某条用例（如“第3条再细化一下”），"
        "保留其余用例，只细化指定用例，并输出完整的用例集；"
        "若本轮是全新需求，忽略上一轮用例集重新生成。\n"
        "若要删除用例，先在回答开头单独写一行声明：【操作】删除 TC-00X（多个用逗号分隔），"
        "然后输出删除后剩余的完整用例集。这一行是机器指令，不要写进用例正文。"
    )


def merge_suites(
    previous: TestSuite, current: TestSuite, delete_ids: set[str] | None = None,
) -> TestSuite:
    """按 case_id 确定性合并两轮用例集。

    两种模式，由 delete_ids 是否非空决定——这是「删除」和「细化/新增」的语义分界：

    **纯删除模式**（delete_ids 非空）：
      以 previous 为唯一基底，只剔除 delete_ids，完全忽略 current 的内容。
      理由：实测删除轮里 LLM 会顺手重写其余用例（标题没变但字段有差异），
      若允许 current 覆盖，diff 会多出一堆假 update，用户只删了一条却记了 6 条变更。
      删除场景的语义是「只做剔除」，其余必须原样保留——这正是用户拍板的规则。

    **增量模式**（delete_ids 为空）：以 previous 为基底，current 同 ID 覆盖（细化结果）、
      新 ID 追加、previous 里 current 没提到的原样保留（防 LLM 偷懒漏输出）。

    为什么需要：实测 glm-4-flash 在「第3条再细化」时只输出细化的那 1 条，
    其余用例全丢了——靠 prompt 要求「保留其余用例」是概率性的，不可靠。
    合并交给代码确定性完成，不替代 prompt，而是兜住模型的概率行为。
    """
    if delete_ids:
        # 纯删除：只用上一轮数据，剔除声明的 ID；current 一个字段都不采纳。
        kept = [case for case in previous.cases if case.case_id not in delete_ids]
        return TestSuite(requirement=previous.requirement, cases=kept)

    by_id = {case.case_id: case for case in previous.cases}
    order = [case.case_id for case in previous.cases]
    for case in current.cases:
        if case.case_id not in by_id:
            order.append(case.case_id)
        by_id[case.case_id] = case  # 本轮覆盖
    merged_cases = [by_id[case_id] for case_id in order]
    return TestSuite(requirement=current.requirement, cases=merged_cases)


def restore_case(
    suite: TestSuite,
    cases: list[TestCase],
    requirement: str,
    *,
    seq_start: int = 1,
) -> tuple[TestSuite, list[ChangeEvent]]:
    """确定性恢复：把找回的用例原样追加，并构造 restore 事件。不调 LLM。

    与 generate_suite 分离的理由：恢复是纯数据操作（内容来自 history.before），
    不该走 ReAct / 护栏 / 结构化——那些是为「生成」服务的，对恢复只会引入概率性。
    API 层先用 is_restore_intent + find_restorable_cases 判定命中，再调本函数。
    """
    if not cases:
        return suite, []
    existing = {c.case_id for c in suite.cases}
    restored = [c for c in cases if c.case_id not in existing]
    merged = TestSuite(
        requirement=suite.requirement,
        cases=[*suite.cases, *restored],
    )
    stamp = now_iso()
    events = [
        ChangeEvent(
            seq=seq_start + i, ts=stamp, action="restore", case_id=case.case_id,
            requirement=requirement, before=None, after=case,
        )
        for i, case in enumerate(restored)
    ]
    return merged, events


def _generate_once(
    client: OpenAI | Callable[[], OpenAI],
    model: str | Callable[[], str],
    requirement: str,
    *,
    tools: list[dict] | None = None,
    tool_map: dict | None = None,
    previous_suite: TestSuite | None = None,
    logger=None,                       # RequestLogger | None，避免循环 import
    max_steps: int = 6,
    max_retry: int = 2,
    feedback: str = "",                # 评分节点的修正指令（重试轮非空）
    cancel_token: CancellationToken | None = None,   # 协作式取消
) -> GenerateResult:
    """跑一遍生成链路（不含质量评分）。异常向上抛，由调用方决定如何呈现。

    client/model 支持传工厂（Callable）：延迟到护栏通过后才解析。
    否则 API 层先构造 client 再进函数，空需求虽被拦下但已经碰了配置/客户端——
    这违背"降级路径零 API 依赖"，也让缺 key 时降级请求莫名 500。

    previous_suite 是 9.2 的会话记忆：只在护栏通过之后拼进 ReAct 的 question，
    入口护栏和出口护栏都只看本轮 req_text，不受历史用例措辞污染。
    """
    t0 = time.time()
    req_text = (requirement or "").strip()
    if logger:
        logger.section("generate_suite 开始")
        logger.step("1", "入口参数", inp={
            "requirement": req_text,
            "previous_suite": previous_suite,
            "model": model() if callable(model) else model,
        })

    # ── 入口护栏：空/过短需求直接降级，不调 API ──
    guard = guard_requirement(req_text)
    if logger:
        logger.step("2", "入口护栏", inp=req_text, out={
            "degraded": guard.degraded, "kind": guard.kind, "reason": guard.reason,
        })
    if guard.degraded:
        if logger:
            logger.step("2a", "入口护栏降级 → 跳过 LLM", out=guard.suite)
        return GenerateResult(
            suite=guard.suite, degraded=True, kind=guard.kind, reason=guard.reason,
            elapsed_sec=round(time.time() - t0, 2),
        )

    # 取消检查点 1：护栏通过后、解析 client 前。空需求降级路径不查，
    # 保证「零 LLM 且零令牌」的降级语义不被取消逻辑污染。
    if cancel_token:
        cancel_token.raise_if_cancelled()

    # 护栏通过后才解析懒加载的 client/model
    if callable(client):
        client = client()
    if callable(model):
        model = model()

    agent = ReActAgent(
        client=client, model=model,
        tools=TOOLS if tools is None else tools,
        tool_map=TOOL_MAP if tool_map is None else tool_map,
        system_prompt=SYSTEM_PROMPT, max_steps=max_steps, verbose=False,
    )
    # 用 setter 而非构造参数注入，保持对外签名一致。
    agent.set_cancel_token(cancel_token)
    # 9.2 会话记忆：上一轮用例集作为参考上下文拼进 question。
    # 注意 guard_requirement 仍只看 req_text，历史用例不参与入口判据。
    question = build_question(req_text, previous_suite)
    if feedback:
        # 重试轮：修正指令拼在 question 末尾，不覆盖上一轮用例上下文。
        question = f"{question}\n\n{feedback}\n"
    if logger:
        logger.step("3", "拼装 question（含上一轮上下文）", inp={
            "requirement": req_text,
            "上一轮用例数": len(previous_suite.cases) if previous_suite else 0,
        }, out=question)

    react = agent.run(question)

    # C 方案：解析结构化动作声明，并从文本里剥掉，防止污染护栏判据和结构化层。
    # 声明只决定「删除是否生效」；历史记什么仍由后面的 diff 确定性决定。
    delete_ids = parse_delete_actions(react.answer)
    clean_answer = strip_action_lines(react.answer)
    if logger and (delete_ids or clean_answer != react.answer):
        logger.step("4a", "动作声明解析", inp=react.answer, out={
            "删除声明": sorted(delete_ids), "剥离后长度": len(clean_answer),
        })

    if logger:
        logger.step("4", "ReAct 执行完成", out={
            "converged": react.converged, "steps": react.steps,
            "tool_calls": react.tool_calls_count, "answer": react.answer,
        })
        # 逐轮展开工具调用：输入（参数）+ 输出（observation），可精确回放
        for item in react.trace:
            if item.get("action") == "tool_calls":
                for call in item.get("calls", []):
                    logger.step(f"4.{item['step']}", f"工具 {call['name']}",
                                inp=call.get("arguments"), out=call.get("observation"))
            else:
                logger.step(f"4.{item['step']}", "final_answer",
                            inp={"finish_reason": item.get("finish_reason")},
                            out=item.get("thought"))
    if not react.converged:
        raise StructureError("ReAct 未收敛（撞到 max_steps）")

    # ── 出口护栏：拒答/追问/空答案不进结构化层 ──
    # 用 clean_answer：动作声明是机器指令，不参与护栏语义判定。
    ans_guard = guard_answer(clean_answer, req_text)
    if logger:
        logger.step("5", "出口护栏", inp=clean_answer, out={
            "degraded": ans_guard.degraded, "kind": ans_guard.kind,
            "reason": ans_guard.reason,
        })
    if ans_guard.degraded:
        if logger:
            logger.step("5a", "出口护栏降级 → 跳过结构化", out=ans_guard.suite)
        return GenerateResult(
            suite=ans_guard.suite, degraded=True, kind=ans_guard.kind,
            reason=ans_guard.reason, react_steps=react.steps,
            tool_calls=react.tool_calls_count,
            tools_used=tool_names_from_trace(react.trace),
            react_answer=clean_answer,
            elapsed_sec=round(time.time() - t0, 2),
        )

    finish_reason = None
    for entry in reversed(react.trace):
        if entry.get("action") == "final_answer":
            finish_reason = entry.get("finish_reason")
            break

    # 取消检查点 2：ReAct 多轮跑完、进入又一次 LLM 调用（结构化）前。
    if cancel_token:
        cancel_token.raise_if_cancelled()

    suite, meta = structure_suite(
        client=client, model=model, requirement=req_text[:120],
        answer_text=clean_answer, finish_reason=finish_reason, max_retry=max_retry,
    )
    if logger:
        logger.step("6", "结构化输出", inp={
            "answer": clean_answer, "finish_reason": finish_reason,
            "attempts": meta["attempts"],
        }, out=suite)

    # ── 确定性合并 + C 删除声明 ──
    # 删除声明非空 → 纯删除模式：只从 previous 剔除声明 ID，current 内容一律不采纳
    #   （模型在删除轮常顺手重写其余用例，采纳会记假 update）。
    # 无删除声明 → 增量模式：同 ID 覆盖（细化）、新 ID 追加、其余保留。
    if previous_suite is not None:
        before = suite
        suite = merge_suites(previous_suite, suite, delete_ids=delete_ids)
        mode = "纯删除：只剔除声明ID，其余原样" if delete_ids else "增量：同ID覆盖，其余保留"
        if logger:
            logger.step("7", "用例合并（previous + current）", inp={
                "上一轮": previous_suite, "本轮LLM输出": before,
                "删除声明": sorted(delete_ids), "模式": mode,
            }, out={"合并结果": suite, "说明": mode})

    # ── C 变更历史：对比 previous 与最终结果，确定性产出事件 ──
    # 注意是「合并后」的 suite——历史记录用户看到的事实，不是模型的中间输出。
    events = diff_suites(previous_suite, suite, requirement=req_text)
    if logger:
        logger.step("7a", "变更 diff", inp={
            "上一轮用例数": len(previous_suite.cases) if previous_suite else 0,
            "最终用例数": len(suite.cases),
        }, out=[{"seq": e.seq, "action": e.action, "case_id": e.case_id} for e in events])

    result = GenerateResult(
        suite=suite, degraded=False, react_steps=react.steps,
        tool_calls=react.tool_calls_count,
        tools_used=tool_names_from_trace(react.trace),
        structure_attempts=meta["attempts"],
        elapsed_sec=round(time.time() - t0, 2),
        change_events=events,
        tool_trace=react.trace,   # 完整工具链进 trace，API 响应不带
    )
    if logger:
        logger.step("8", "generate_suite 完成", out={
            "最终用例数": len(suite.cases), "变更事件数": len(events),
            "elapsed_sec": result.elapsed_sec,
        })
    return result


# ═══════════════════════════════════════════════════════════════════
# 质量图：生成 → 确定性评分 → 低分带反馈回到生成（条件边）
# ═══════════════════════════════════════════════════════════════════

class QualityState(TypedDict, total=False):
    """质量图的共享状态。只放编排数据，业务参数由图实例闭包持有。"""
    attempts: int                 # 已跑过几轮生成（1 = 首轮）
    feedback: str                 # 上一轮评分给出的修正指令
    elapsed_total: float          # 跨轮累计耗时
    result: GenerateResult | None
    score_result: ScoreResult | None


class QualityPipeline:
    """把「生成」和「评分」接成可回环的图。

    为什么不放进 ReAct 图：评分对象必须是**结构化后的 TestSuite**——重复/
    边界自洽要逐条比对 steps 与 expected（eval_01/02 的真实缺陷都是这类），
    ReAct 图里只有原始文本，检测不可靠。ReAct 图（11.1 锁死的契约）一行不动。

    为什么用图而不是 while：11.1 的迁移收益就在这条条件边——
    「分数低且未超次数 → 回到 generate」是图的一条边，手写循环要维护
    一堆标志位和 break/continue。
    """

    def __init__(
        self,
        *,
        generate_fn: Callable[..., GenerateResult],
        requirement: str,
        threshold: float,
        max_retries: int,
        logger=None,
        cancel_token: CancellationToken | None = None,
    ):
        self.generate_fn = generate_fn
        self.requirement = requirement
        self.threshold = threshold
        self.max_retries = max_retries
        self.logger = logger
        self.cancel_token = cancel_token
        self.graph = self._build_graph()

    def _generate(self, state: QualityState) -> dict:
        # 取消检查点 3：每一轮（首轮 + 低分回炉）生成前都检查。
        # 低分重试会再花几十秒，用户在这个空档点「停止」必须能拦住第二轮。
        if self.cancel_token:
            self.cancel_token.raise_if_cancelled()
        attempts = state["attempts"] + 1
        result = self.generate_fn(feedback=state.get("feedback", ""))
        if self.logger:
            self.logger.step("9", f"质量图·第 {attempts} 轮生成", out={
                "degraded": result.degraded, "用例数": len(result.suite.cases),
                "带反馈": bool(state.get("feedback")),
            })
        return {
            "attempts": attempts,
            "result": result,
            "elapsed_total": state["elapsed_total"] + result.elapsed_sec,
        }

    def _score(self, state: QualityState) -> dict:
        result = state["result"]
        assert result is not None
        sr = score_suite(result.suite, self.requirement)
        result.score = sr.score
        result.score_details = sr.to_dict()
        result.quality_attempts = state["attempts"]
        if self.logger:
            self.logger.step("9a", "质量图·评分节点", inp={
                "用例数": len(result.suite.cases), "阈值": self.threshold,
            }, out={
                "score": sr.score, "缺失维度": sr.dimensions_missing,
                "问题数": len(sr.issues), "低分用例": sr.marked_case_ids,
            })
        return {"score_result": sr, "feedback": sr.feedback()}

    def _route_after_generate(self, state: QualityState) -> str:
        # 降级路径（护栏拒答/追问）不评分：它本身是确定性的安全断言，不是生成质量。
        result = state["result"]
        return END if result is None or result.degraded else "score"

    def _route_after_score(self, state: QualityState) -> str:
        sr = state["score_result"]
        if sr is None or sr.score >= self.threshold or not sr.issues:
            return END
        if state["attempts"] > self.max_retries:
            if self.logger:
                self.logger.step("9b", "质量图·重试次数用尽，保留当前结果", out={
                    "score": sr.score, "attempts": state["attempts"],
                })
            return END
        return "generate"

    def _build_graph(self):
        builder = StateGraph(QualityState)
        builder.add_node("generate", self._generate)
        builder.add_node("score", self._score)
        builder.add_edge(START, "generate")
        builder.add_conditional_edges(
            "generate", self._route_after_generate,
            {"score": "score", END: END},
        )
        builder.add_conditional_edges(
            "score", self._route_after_score,
            {"generate": "generate", END: END},
        )
        return builder.compile()

    def run(self) -> GenerateResult:
        state: QualityState = {
            "attempts": 0, "feedback": "", "elapsed_total": 0.0,
            "result": None, "score_result": None,
        }
        final = self.graph.invoke(
            state, config={"recursion_limit": (self.max_retries + 1) * 2 + 2},
        )
        result = final["result"]
        assert result is not None
        result.elapsed_sec = round(final["elapsed_total"], 2)
        return result


def generate_suite(
    client: OpenAI | Callable[[], OpenAI],
    model: str | Callable[[], str],
    requirement: str,
    *,
    tools: list[dict] | None = None,
    tool_map: dict | None = None,
    previous_suite: TestSuite | None = None,
    logger=None,
    max_steps: int = 6,
    max_retry: int = 2,
    quality_retries: int = 0,
    score_threshold: float = 0.7,
    cancel_token: CancellationToken | None = None,
) -> GenerateResult:
    """完整生成链路（外层套质量评分图）。

    默认 `quality_retries=0`：评分节点**始终运行**（结果挂在 score/score_details
    上），但只有显式开启重试的调用方（API 传 1）才会低分回炉。这样
    eval/run.py 与历史脚本的电测口径保持原样，不因重试多烧 API。

    `score_threshold=0.7` 是首轮默认值：实测 重复用例得 0.55、
    边界矛盾得 0.65，均低于阈值；正常全通过得 1.0。
    """
    def generate_once(*, feedback: str = "") -> GenerateResult:
        return _generate_once(
            client=client, model=model, requirement=requirement,
            tools=tools, tool_map=tool_map, previous_suite=previous_suite,
            logger=logger, max_steps=max_steps, max_retry=max_retry,
            feedback=feedback, cancel_token=cancel_token,
        )

    pipeline = QualityPipeline(
        generate_fn=generate_once, requirement=requirement,
        threshold=score_threshold, max_retries=quality_retries, logger=logger,
        cancel_token=cancel_token,
    )
    return pipeline.run()
