"""结构化输出层（）

职责：把 ReAct 收敛后的文本答案，转成严格符合 TestSuite schema 的 JSON。

设计要点：
1. 用 response_format=json_object 保证「输出是合法 JSON」，
   再在 prompt 里内联完整字段模板保证「字段结构正确」。
   —— 实测 glm-4-flash：json_schema 参数被静默忽略（返回 Markdown），
      只有 json_object + 内联模板能稳定通过 model_validate。
2. 校验失败时把 Pydantic 的错误喂回模型让它自我修正（retry）——
   这是「evaluator-optimizer」模式在结构化输出上的小应用（呼应 1.4）。
3. 显式检查异常收敛（finish_reason=length/content_filter），
   不把被截断的半截话当成功结果——这是 4.x 笔记里留的护栏。
4. 完全独立于 react.py：ReAct 负责「检索 + 决策」，本层负责「出口格式化」。
"""
import json

from openai import OpenAI
from pydantic import ValidationError

from app.schemas.case import TestSuite

# 内联结构模板：字段、类型、枚举、示例一次给全。
# 关键：不能只传 Pydantic 的 model_json_schema()——里面有 $ref/$defs，
# 兼容接口处理不了，实测会退化成自由文本。
STRUCTURE_SYSTEM = """你是测试用例结构化助手。你的唯一任务：把用户给的用例文本，转换成一个 JSON 对象并原样输出。

严格要求：
- 只输出一个合法 JSON 对象，不要任何解释文字，不要 markdown 代码块（不要 ```）。
- JSON 结构必须严格如下（字段名一个都不能改、不能少）：
{
  "requirement": "需求摘要字符串",
  "cases": [
    {
      "case_id": "TC-001",
      "title": "用例标题，一句话说清验证点",
      "preconditions": ["前置条件1", "前置条件2"],
      "steps": ["步骤1", "步骤2"],
      "expected_results": ["预期结果1"],
      "priority": "P1",
      "requirement_ref": "关联的需求点或编号"
    }
  ]
}
- cases 至少 1 条；steps 和 expected_results 各至少 1 项。
- priority 只能是 P0、P1、P2、P3 四个值之一，绝对不能输出中文。
  如果原文用例写的是中文优先级，按此映射转换：高→P1、中→P2、低→P3、核心/阻塞→P0。
- preconditions 可以是空数组 []。
- 保留用户文本里的用例内容，不要自己重写或删减用例（唯一例外：priority 按上面的规则映射成 P 级）。"""


class StructureError(Exception):
    """结构化输出失败（重试后仍不合规）。"""


def structure_suite(
    client: OpenAI,
    model: str,
    requirement: str,
    answer_text: str,
    finish_reason: str | None = None,
    max_retry: int = 2,
    verbose: bool = False,
) -> tuple[TestSuite, dict]:
    """把文本答案转成 TestSuite。

    Args:
        client/model: OpenAI 兼容客户端与模型名。
        requirement: 原始需求文本（写入 TestSuite.requirement）。
        answer_text: ReAct 收敛后的文本答案（用例内容来源）。
        finish_reason: 收敛轮的 finish_reason，用于异常收敛检测。
        max_retry: 校验失败后的自我修正次数。
        verbose: 是否打印重试过程。

    Returns:
        (suite, meta) —— suite 是校验通过的 TestSuite；
        meta 记录尝试次数、是否异常收敛等，供评测用。

    Raises:
        StructureError: 重试耗尽仍无法产出合规 JSON；或异常收敛且文本为空。
    """
    meta = {"attempts": 0, "abnormal_convergence": False, "finish_reason": finish_reason}

    # 护栏：被截断/被拦截的收敛，不算成功结果（4.x 笔记的漏洞修复）
    if finish_reason in ("length", "content_filter"):
        meta["abnormal_convergence"] = True
        if not answer_text or not answer_text.strip():
            raise StructureError(
                f"异常收敛（finish_reason={finish_reason}）且无有效文本，无法结构化"
            )
        # 有半截文本但仍标记异常：让调用方知道这是降级结果

    if not answer_text or not answer_text.strip():
        raise StructureError("收敛答案为空，无法结构化")

    user_msg = (
        f"需求：\n{requirement}\n\n"
        f"请把以下用例文本转换成规定的 JSON 结构：\n\n{answer_text}"
    )
    messages = [
        {"role": "system", "content": STRUCTURE_SYSTEM},
        {"role": "user", "content": user_msg},
    ]

    last_error = ""
    for attempt in range(1, max_retry + 2):
        meta["attempts"] = attempt
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0,
        )
        raw = resp.choices[0].message.content or ""

        try:
            data = json.loads(raw)   # json_object 保证是合法 JSON，但仍防御性解析
            suite = TestSuite.model_validate(data)
            if verbose and attempt > 1:
                print(f"[结构化] 第 {attempt} 次尝试校验通过（前 {attempt-1} 次失败）")
            return suite, meta
        except (json.JSONDecodeError, ValidationError) as e:
            last_error = str(e)
            if verbose:
                print(f"[结构化] 第 {attempt} 次失败：{last_error[:120]}")
            # 把错误喂回模型，让它自我修正（evaluator-optimizer 的小应用）
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": (
                    "你上次的输出校验未通过，错误如下：\n"
                    f"{last_error[:800]}\n\n"
                    "请严格按规定的 JSON 结构重新输出，只输出一个 JSON 对象。"
                ),
            })

    raise StructureError(f"重试 {max_retry} 次后仍不合规：{last_error[:200]}")
