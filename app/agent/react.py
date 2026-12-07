"""手写 ReAct 循环 —— 核心，不用任何框架。

ReAct = Reasoning + Acting，循环结构：
    Thought（模型内部完成）→ Action(tool_calls) → Observation(role=tool 回填) → 再决策 ... → Final Answer

与任务 「固定两轮」的本质区别：
    早期版本：第 2 轮不传 tools，强制模型收敛出最终答案（写死的两轮）。
    4.1：**每一轮都传 tools**，由模型自己决定"继续调工具"还是"收敛回答"——这才是真正的 Agent。
         收敛判据：模型返回的 message 没有 tool_calls（finish_reason=stop）。

防失控：max_steps 上限，达到就强制停止（对应 1.4 学的「停止条件」）。
"""
import json
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import OpenAI

from app.cancel import CancellationToken


@dataclass
class ReActResult:
    """一次 ReAct 运行的完整结果。"""
    answer: str                          # 最终答案（收敛时）或强制停止提示
    messages: list                       # 完整 messages 轨迹（dict + SDK 消息对象）
    steps: int                           # 实际 LLM 调用轮数
    tool_calls_count: int                # 总共触发了几次工具调用
    converged: bool                      # 是否自然收敛（False = 撞到 max_steps）
    trace: list[dict] = field(default_factory=list)  # 每一步的结构化记录（推理链日志用）


class ReActAgentLegacy:
    """手写 ReAct Agent（原实现，保留供对照与回滚）。

    注意：本类逐字保留手写 for 循环实现，不做任何行为改动。
    新代码请用 `ReActAgent`（LangGraph 状态图版，契约完全相同）。

    设计要点：
    - tools 和 tool_map 分离：tools 是给模型看的 schema，tool_map 是"工具名→真实函数"的映射。
      补充工具时，只需往这两个里各加一项，本类不用改。
    - 每轮都传 tools，让模型自主决策——这是 ReAct 与固定工作流的分水岭。
    """

    def __init__(
        self,
        client: OpenAI,
        model: str,
        tools: list[dict],
        tool_map: dict[str, callable],
        system_prompt: str,
        max_steps: int = 6,
        verbose: bool = True,
    ):
        self.client = client
        self.model = model
        self.tools = tools
        self.tool_map = tool_map
        self.system_prompt = system_prompt
        self.max_steps = max_steps      # 停止条件：防止无限循环烧 token
        self.verbose = verbose

    def _log(self, step: int, tag: str, text: str):
        if self.verbose:
            print(f"[{step:02d}] {tag}: {text}")

    def run(self, question: str) -> ReActResult:
        """跑一个 ReAct 循环直到收敛或撞到步数上限。"""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": question},
        ]
        trace: list[dict] = []
        tool_calls_count = 0

        for step in range(1, self.max_steps + 1):
            # ---- 每一轮都带 tools：模型每轮都能选择"继续调"或"收敛" ----
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self.tools,
                tool_choice="auto",
                temperature=0,
            )
            msg = resp.choices[0].message
            finish_reason = resp.choices[0].finish_reason

            # assistant 消息原样入列（哪怕 content 为空、只有 tool_calls）
            messages.append(msg)

            # ---- 收敛判据：没有 tool_calls = 模型决定用文本回答 ----
            if not msg.tool_calls:
                self._log(step, "FINAL", f"finish_reason={finish_reason} → 收敛")
                trace.append({
                    "step": step,
                    "action": "final_answer",
                    "finish_reason": finish_reason,
                    "thought": msg.content,
                })
                return ReActResult(
                    answer=msg.content or "",
                    messages=messages,
                    steps=step,
                    tool_calls_count=tool_calls_count,
                    converged=True,
                    trace=trace,
                )

            # ---- 有 tool_calls：逐个执行 + 回填 ----
            self._log(
                step, "ACTION",
                f"finish_reason={finish_reason} → "
                + ", ".join(f"{tc.function.name}({tc.function.arguments})" for tc in msg.tool_calls),
            )
            trace.append({
                "step": step,
                "action": "tool_calls",
                "finish_reason": finish_reason,
                "calls": [],
            })

            for tc in msg.tool_calls:
                tool_calls_count += 1
                # 第二道防线：解析参数也可能失败（模型传了非法 JSON 字符串）
                try:
                    args = json.loads(tc.function.arguments)   # 早期教训：arguments 是 JSON 字符串
                except (json.JSONDecodeError, TypeError) as e:
                    args = {}
                    self._log(step, "WARN", f"工具参数解析失败，按空参数处理：{e}")

                func = self.tool_map.get(tc.function.name)
                if func is None:
                    result = {"error": f"未知工具：{tc.function.name}"}
                    self._log(step, "WARN", f"未知工具 {tc.function.name}")
                else:
                    # 5.2 异常隔离：工具抛异常不让整个 Agent 崩，回填错误让模型继续
                    try:
                        result = func(**args)              # 执行真实工具函数
                    except Exception as e:
                        result = {"error": f"工具 {tc.function.name} 执行失败：{e}"}
                        self._log(step, "WARN", f"工具异常已隔离：{type(e).__name__}: {e}")
                result_str = json.dumps(result, ensure_ascii=False, indent=2)

                self._log(step, "OBSERVE", f"{tc.function.name} → {len(result_str)} 字符结果")

                # tool_call_id 与请求的 id 严格配对（早期教训）
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_str,
                })
                trace[-1]["calls"].append({
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": args,
                    "observation": result,
                })

        # ---- 撞到上限：强制停止，诚实告知未收敛 ----
        self._log(self.max_steps, "STOP", f"达到 max_steps={self.max_steps}，强制停止（未收敛）")
        return ReActResult(
            answer=f"[达到最大步数 {self.max_steps}，未收敛]",
            messages=messages,
            steps=self.max_steps,
            tool_calls_count=tool_calls_count,
            converged=False,
            trace=trace,
        )


# ═══════════════════════════════════════════════════════════════════
# 11.1 LangGraph 状态图版 —— 对外契约与手写版完全一致，只换循环内核
# ═══════════════════════════════════════════════════════════════════

class ReActState(TypedDict, total=False):
    """图的共享状态；字段与 ReActResult 一一对应，额外留出下周的扩展位。"""
    messages: list[Any]                        # 完整消息轨迹（assistant 消息为 SDK 对象，原样保留）
    trace: list[dict]                          # 结构化轨迹（逐字段对齐手写版）
    steps: int                                 # 实际 LLM 调用轮数
    tool_calls_count: int                      # 累计工具调用次数
    converged: bool                            # 是否自然收敛
    answer: str                                # 收敛时的最终答案
    # ↓ 评分与人工确认预留字段：默认 None，当前不改变任何行为
    score: float | None
    pending_confirmation: dict | None


class ReActAgent:
    """LangGraph 状态图版 ReAct Agent（默认实现）。

    对外契约与 `ReActAgentLegacy` **完全相同**：构造签名、``run(question) -> ReActResult``、
    `ReActResult` 六个字段、trace 的 dict 结构一字不改。差别仅在循环引擎：
    手写 `for` 循环 → `StateGraph` 的条件路由。

    这样 `generate.py` / `trace_logger.py` / `eval/run.py` / 6 个历史脚本全部零改动，
    回归面收窄到本文件。图的循环节点为 评分重试、人工确认预留。
    """

    def __init__(
        self,
        client: OpenAI,
        model: str,
        tools: list[dict],
        tool_map: dict[str, callable],
        system_prompt: str,
        max_steps: int = 6,
        verbose: bool = True,
    ):
        self.client = client
        self.model = model
        self.tools = tools
        self.tool_map = tool_map
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.verbose = verbose
        # 不用构造参数注入——11.1 锁死了与手写版完全一致的签名。
        # 用 setter 注入取消令牌，A/B 契约（构造签名 + run 签名）一字不改。
        self.cancel_token: CancellationToken | None = None
        self.graph = self._build_graph()

    def set_cancel_token(self, token: CancellationToken | None) -> None:
        """注入取消令牌（不进构造签名，保护对外契约）。"""
        self.cancel_token = token

    def _log(self, step: int, tag: str, text: str):
        if self.verbose:
            print(f"[{step:02d}] {tag}: {text}")

    # ── 节点 1：调用 LLM，原样入列 assistant 消息，写收敛/动作 trace ──
    def _call_model(self, state: ReActState) -> dict:
        # 取消检查点：每轮 LLM 调用前。这是最细粒度——一次 ReAct 最多 6 轮，
        # 用户点「停止」后最晚在下一轮入口生效，不会白烧后续 5 次模型调用。
        if self.cancel_token:
            self.cancel_token.raise_if_cancelled()
        step = state["steps"] + 1
        # 行为 1：每轮都传 tools（ReAct 与固定工作流的分水岭）
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=state["messages"],
            tools=self.tools,
            tool_choice="auto",
            temperature=0,
        )
        msg = resp.choices[0].message
        finish_reason = resp.choices[0].finish_reason

        # assistant 消息原样入列（哪怕 content 为空、只有 tool_calls）
        messages = state["messages"] + [msg]
        trace = list(state["trace"])

        # 行为 2：收敛判据 = 无 tool_calls（不改，否则 0 工具的基线会漂移）
        if not msg.tool_calls:
            self._log(step, "FINAL", f"finish_reason={finish_reason} → 收敛")
            trace.append({
                "step": step,
                "action": "final_answer",
                "finish_reason": finish_reason,
                "thought": msg.content,
            })
            return {
                "messages": messages, "trace": trace, "steps": step,
                "tool_calls_count": state["tool_calls_count"],
                "converged": True, "answer": msg.content or "",
            }

        self._log(
            step, "ACTION",
            f"finish_reason={finish_reason} → "
            + ", ".join(f"{tc.function.name}({tc.function.arguments})" for tc in msg.tool_calls),
        )
        trace.append({
            "step": step,
            "action": "tool_calls",
            "finish_reason": finish_reason,
            "calls": [],
        })
        return {
            "messages": messages, "trace": trace, "steps": step,
            "tool_calls_count": state["tool_calls_count"],
            "converged": False, "answer": "",
        }

    # ── 节点 2：逐个执行工具、异常隔离、回填 tool 消息、写 trace ──
    def _execute_tools(self, state: ReActState) -> dict:
        # 取消检查点：LLM 已返回 tool_calls、即将执行真实工具前再查一次。
        # 模型调用期间用户点停止 → 回来这里就能拦住，不再触发检索/外部副作用。
        if self.cancel_token:
            self.cancel_token.raise_if_cancelled()
        msg = state["messages"][-1]           # 上一节点刚入列的 assistant 消息
        messages = list(state["messages"])
        # 拷贝 trace 末尾的 calls 列表，避免节点间共享可变引用
        trace = [dict(item) for item in state["trace"]]
        if trace and trace[-1]["action"] == "tool_calls":
            trace[-1] = {**trace[-1], "calls": list(trace[-1]["calls"])}
        tool_calls_count = state["tool_calls_count"]
        step = state["steps"]

        for tc in msg.tool_calls:
            tool_calls_count += 1
            # 行为 3：非法 JSON 参数 → 空参数（第二道防线）
            try:
                args = json.loads(tc.function.arguments)   # arguments 是 JSON 字符串
            except (json.JSONDecodeError, TypeError) as e:
                args = {}
                self._log(step, "WARN", f"工具参数解析失败，按空参数处理：{e}")

            func = self.tool_map.get(tc.function.name)
            if func is None:
                result = {"error": f"未知工具：{tc.function.name}"}
                self._log(step, "WARN", f"未知工具 {tc.function.name}")
            else:
                # 行为 4：工具异常隔离 → 回填 error 让模型继续
                try:
                    result = func(**args)
                except Exception as e:
                    result = {"error": f"工具 {tc.function.name} 执行失败：{e}"}
                    self._log(step, "WARN", f"工具异常已隔离：{type(e).__name__}: {e}")
            result_str = json.dumps(result, ensure_ascii=False, indent=2)

            self._log(step, "OBSERVE", f"{tc.function.name} → {len(result_str)} 字符结果")

            # 行为 5：tool_call_id 严格配对（早期教训）
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result_str,
            })
            trace[-1]["calls"].append({
                "id": tc.id,
                "name": tc.function.name,
                "arguments": args,
                "observation": result,
            })
        return {
            "messages": messages, "trace": trace,
            "tool_calls_count": tool_calls_count,
        }

    # ── 条件边：与手写版 `if not msg.tool_calls` + max_steps 一一对应 ──
    def _route_after_model(self, state: ReActState) -> str:
        return END if state["converged"] else "execute_tools"

    def _route_after_tools(self, state: ReActState) -> str:
        # 撞上限：工具已回填完（与手写版一致），强制 END 标未收敛
        return END if state["steps"] >= self.max_steps else "call_model"

    def _build_graph(self):
        builder = StateGraph(ReActState)
        builder.add_node("call_model", self._call_model)
        builder.add_node("execute_tools", self._execute_tools)
        builder.add_edge(START, "call_model")
        builder.add_conditional_edges(
            "call_model", self._route_after_model,
            {"execute_tools": "execute_tools", END: END},
        )
        builder.add_conditional_edges(
            "execute_tools", self._route_after_tools,
            {"call_model": "call_model", END: END},
        )
        return builder.compile()

    def run(self, question: str) -> ReActResult:
        """跑状态图直到收敛或撞上限；把最终 state 转回 ReActResult（契约落点）。"""
        state: ReActState = {
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": question},
            ],
            "trace": [],
            "steps": 0,
            "tool_calls_count": 0,
            "converged": False,
            "answer": "",
            "score": None,
            "pending_confirmation": None,
        }
        # recursion_limit 只防图本身死循环；真正的停步判据仍是 state 里的 steps
        final = self.graph.invoke(state, config={"recursion_limit": self.max_steps * 2 + 2})

        if not final["converged"]:
            self._log(self.max_steps, "STOP",
                      f"达到 max_steps={self.max_steps}，强制停止（未收敛）")
        return ReActResult(
            answer=(final["answer"] if final["converged"]
                    else f"[达到最大步数 {self.max_steps}，未收敛]"),
            messages=final["messages"],
            steps=final["steps"],
            tool_calls_count=final["tool_calls_count"],
            converged=final["converged"],
            trace=final["trace"],
        )
