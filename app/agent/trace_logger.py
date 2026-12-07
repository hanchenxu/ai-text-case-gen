"""：ReAct 推理链日志渲染器。

职责单一：把 ReActResult.trace（结构化数据）渲染成"人能完整回放的推理链"。
不改 ReActAgent 循环——预留的 trace 字段就是给这里用的。

关于 Thought 的诚实原则：
    function calling 模式下，模型调工具时 content=None（实测确认），没有显式思维链。
    因此本模块不伪造 Thought 原文，而是：
      - 有真实 content（收敛那一步）→ 原样记录
      - 无 content（工具调用那几步）→ 标注为 [推断]，根据 Action 反推决策意图
    这样回放时不会把"我们猜的"误当"模型说的"——这是测试开发该有的严谨。
"""
import json
from datetime import datetime
from pathlib import Path

from .react import ReActResult


class TraceLogger:
    """把 ReAct 运行结果渲染成可落盘、可回放的推理链。"""

    def __init__(self, log_dir: str | Path):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _infer_thought(call: dict) -> str:
        """根据工具调用反推决策意图（明确是推断，不是模型原文）。"""
        name = call["name"]
        args = call["arguments"]
        query = args.get("query") or json.dumps(args, ensure_ascii=False)
        return f"信息不足，需要检索「{query}」——推断调用 {name}"

    def render(self, result: ReActResult, question: str, model: str) -> str:
        """渲染成 Markdown 格式的完整推理链。"""
        lines = [
            "# ReAct 推理链回放",
            "",
            f"- 时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"- 模型：{model}",
            f"- 需求：{question}",
            f"- 结果：{'✅ 自然收敛' if result.converged else '❌ 达到步数上限未收敛'}",
            f"- LLM 调用轮数：{result.steps} · 工具调用次数：{result.tool_calls_count}",
            "",
            "---",
            "",
        ]

        for item in result.trace:
            step = item["step"]
            if item["action"] == "tool_calls":
                lines.append(f"## Step {step} · Action → Observation")
                lines.append("")
                for call in item["calls"]:
                    lines.append(f"- **Thought** `[推断]`：{self._infer_thought(call)}")
                    lines.append(
                        f"- **Action**：`{call['name']}({json.dumps(call['arguments'], ensure_ascii=False)})`"
                    )
                    obs = call["observation"]
                    obs_preview = json.dumps(obs, ensure_ascii=False)
                    if len(obs_preview) > 300:
                        obs_preview = obs_preview[:300] + " ..."
                    lines.append(f"- **Observation**：{obs_preview}")
                    lines.append("")
            else:  # final_answer
                lines.append(f"## Step {step} · Final Answer")
                lines.append("")
                lines.append("- **Thought** `[原文]`：模型决定不再调用工具，输出最终答案")
                lines.append("")
                lines.append("```text")
                lines.append(item["thought"] or "(空)")
                lines.append("```")
                lines.append("")

        return "\n".join(lines)

    def save(self, content: str, filename: str | None = None) -> Path:
        """落盘到 logs/，返回文件路径。"""
        if filename is None:
            filename = f"trace_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        path = self.log_dir / filename
        path.write_text(content, encoding="utf-8")
        return path

    def print_console(self, result: ReActResult):
        """控制台打印带标签的推理链（Thought/Action/Observation）。"""
        print("=" * 60)
        print("推理链回放（Thought / Action / Observation）")
        print("=" * 60)
        for item in result.trace:
            step = item["step"]
            if item["action"] == "tool_calls":
                for call in item["calls"]:
                    print(f"[{step:02d}] Thought   [推断]: {self._infer_thought(call)}")
                    print(
                        f"[{step:02d}] Action   : "
                        f"{call['name']}({json.dumps(call['arguments'], ensure_ascii=False)})"
                    )
                    n = len(call["observation"]) if isinstance(call["observation"], list) else 1
                    print(f"[{step:02d}] Observation: 返回 {n} 条结果")
            else:
                print(f"[{step:02d}] Thought   [原文]: 不再调用工具，输出最终答案")
                print(f"[{step:02d}] Final Answer: {len(item['thought'] or '')} 字符")
