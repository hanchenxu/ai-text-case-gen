"""故障重试与降级到简单 prompt（）。

设计原则（与项目一贯的确定性风格一致）：
- **零侵入**：不改动 generate.py / agent/* 任何代码，只在 API 外层包一层。
  eval/run.py 与历史脚本仍直接调 generate_suite，口径完全不变。
- **默认关闭**：`generate_with_fallback(..., fallback=False)` 时纯粹转发，
  异常原样抛给调用方（由 main.py 的 classify_error 转结构化错误）。
  只有 API 显式 `fallback=True` 才启用兜底。
- **只对可恢复故障兜底**：限流/超时/连接/上游 5xx/非法 JSON/未收敛 → 重试；
  鉴权/配置/参数错误 → 直接抛（重试无意义，是配置问题）。
- **降级 = 简单 prompt**：ReAct 多轮 + 工具检索都失败时，退化为「一次直答」：
  不带工具、不要让模型决策，直接要求输出用例文本，再复用同一个 structure_suite
  转成 TestSuite。牺牲检索增强，换一个「能用」的结果，而不是白屏。
- **全程可观测**：每次重试/降级用 logger.step 打点，SSE 流能看到兜底过程。

失败顺序：主链路（含质量图）→ 重试一轮 → 简单 prompt 降级 → 仍失败则抛最后一个异常。
"""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from app.agent import StructureError, structure_suite
from app.cancel import CancellationToken, GenerationCancelled
from app.errors import ErrorKind, classify_error
from app.generate import GenerateResult
from app.schemas.case import TestSuite

# 可重试的故障类别：瞬时性的，重试/降级有机会恢复。
_RETRYABLE = {
    ErrorKind.RATE_LIMIT,
    ErrorKind.TIMEOUT,
    ErrorKind.CONNECTION,
    ErrorKind.SERVER,
    ErrorKind.INVALID_JSON,
    ErrorKind.NOT_CONVERGED,
}

# 简单 prompt：不带工具，直接产出用例文本。SYSTEM_PROMPT 里的检索约束在这里
# 刻意去掉——降级场景优先「有结果」，不要求检索增强。
_SIMPLE_SYSTEM = """你是资深测试工程师。根据用户需求直接写出测试用例，不要调用任何工具。
每条用例写清楚：标题、前置条件、操作步骤、预期结果、优先级（P0/P1/P2/P3）。
覆盖正常场景、边界、异常；涉及 agent 行为时覆盖模糊指令追问、失败诚实性、越权拒绝。
按 TC-001、TC-002 顺序编号，至少 1 条。"""


def _simple_generate(
    client: Callable[[], Any] | Any,
    model: Callable[[], str] | str,
    requirement: str,
    *,
    logger=None,
) -> GenerateResult:
    """降级路径：一次直答 + 复用结构化工序，产出可用 TestSuite。"""
    t0 = time.time()
    c = client() if callable(client) else client
    m = model() if callable(model) else model

    resp = c.chat.completions.create(
        model=m,
        messages=[
            {"role": "system", "content": _SIMPLE_SYSTEM},
            {"role": "user", "content": requirement},
        ],
        temperature=0,
    )
    raw = resp.choices[0].message.content or ""
    if not raw.strip():
        raise StructureError("简单 prompt 降级返回空答案")

    suite, meta = structure_suite(
        client=c, model=m, requirement=requirement[:120],
        answer_text=raw, max_retry=1,
    )
    if logger:
        logger.step("F2", "降级：简单 prompt 直答成功", out={
            "用例数": len(suite.cases), "结构化尝试": meta["attempts"],
        })
    return GenerateResult(
        suite=suite, degraded=True, kind="simple_fallback",
        reason="ReAct 主链路失败，已降级为简单 prompt 直答",
        structure_attempts=meta["attempts"],
        elapsed_sec=round(time.time() - t0, 2),
    )


def generate_with_fallback(
    generate_fn: Callable[[], GenerateResult],
    *,
    client: Callable[[], Any] | Any,
    model: Callable[[], str] | str,
    requirement: str,
    fallback: bool = False,
    retries: int = 1,
    logger=None,
    cancel_token: CancellationToken | None = None,
) -> GenerateResult:
    """包装生成链路，按故障类别重试/降级。

    Args:
        generate_fn: 主链路 callable（API 传入绑定了全部参数的 generate_suite）。
        client/model: 延迟工厂或实例，降级直答时用。
        requirement: 需求原文。
        fallback: False（默认）→ 纯转发，零行为变化；True → 启用兜底。
        retries: 简单重试次数（不含降级），默认 1。
        logger: 可选 RequestLogger，兜底过程打点。

    Raises:
        最后一个异常（重试与降级都失败，或故障不可恢复）。
    """
    if not fallback:
        # 默认路径也要先查一次取消——API 传了 token 但没开 fallback 时
        # 仍应可取消，不能因为「纯转发」把取消信号吞掉。
        if cancel_token:
            cancel_token.raise_if_cancelled()
        return generate_fn()

    last_exc: BaseException | None = None
    for attempt in range(1, retries + 2):   # 首轮 + retries 次重试
        # 取消检查点：每次重试前。取消优先于任何故障分类——
        # 用户在限流等待期点停止，不该再触发第二轮或降级。
        if cancel_token:
            cancel_token.raise_if_cancelled()
        try:
            return generate_fn()
        except GenerationCancelled:
            raise              # 用户取消：不是故障，绝不重试、绝不降级
        except Exception as exc:
            last_exc = exc
            info = classify_error(exc)
            if info.kind not in _RETRYABLE:
                if logger:
                    logger.step("F", f"故障不可恢复（{info.kind.value}），直接报错", out=info.to_dict())
                raise   # 配置/鉴权/参数问题，重试无意义
            if attempt <= retries:
                if logger:
                    logger.step("F", f"故障可恢复（{info.kind.value}），简单重试 {attempt}/{retries}", out=info.to_dict())
                continue

    # 重试耗尽 → 降级到简单 prompt（最后一次兜底）
    if cancel_token:
        cancel_token.raise_if_cancelled()
    if logger:
        logger.step("F1", f"重试耗尽（{classify_error(last_exc).kind.value}），降级到简单 prompt")
    try:
        return _simple_generate(client, model, requirement, logger=logger)
    except Exception:
        raise   # 降级也失败：抛降级异常，由 main.py 统一分类
