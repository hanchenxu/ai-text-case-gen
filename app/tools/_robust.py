"""工具鲁棒性公共层（）。

对应任务清单的三条要求：
1. 空参数兜底 —— ensure_query()
2. 查不到/异常返回空列表 —— safe_call()
3. 超时重试 —— retry()（本地 JSON 阶段默认关闭，接远程检索时启用）

设计原则：工具层只负责「不崩溃 + 返回空结果」；如何向用户表达"未找到"
交给 Agent 层的 system prompt——分层，工具不越权替模型说话。

为什么三个防护放在公共层而不是每个工具各写一份：
和 _retrieval.py 同理，改一处三个工具同时受益，避免"改了这个忘了那个"。
"""
from __future__ import annotations

import functools
import logging
import time
from collections.abc import Callable

logger = logging.getLogger(__name__)


def ensure_query(value: object) -> str | None:
    """参数归一化：None / 非字符串 / 纯空白 → None。

    为什么单独做这一步（两个真实坑，早期体检复现过）：
    - None.lower() 抛 AttributeError，穿透 ReAct 循环让 Agent 崩溃；
    - 空串在 get_api_doc 里 `"" in api_name` 恒为 True，会误召回全部接口。
    """
    if not isinstance(value, str):
        return None
    q = value.strip()
    return q or None


def safe_call(empty_factory: Callable[[], object]):
    """异常兜底装饰器：工具内部任何异常都降级为空结果，不让它穿透 Agent。

    empty_factory 传工厂（list / dict）而非固定值，避免可变对象共享引用。
    返回空列表而不是抛异常的理由：模型拿到 [] 还能继续推理并说"未找到"；
    抛异常则整个 ReAct 循环中断，Agent 直接崩。
    """

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                logger.warning(
                    "[tool:%s] 执行失败，降级为空结果: %s: %s",
                    fn.__name__,
                    type(e).__name__,
                    e,
                )
                return empty_factory()

        return wrapper

    return deco


def retry(times: int = 2, delay: float = 0.2, backoff: float = 2.0):
    """瞬态故障重试（超时 / 限流），指数退避。

    本地 JSON 检索没有"超时"概念，故 times=0 默认不启用——这是 1.4 的
    "只在复杂度被证明能改善结果时才加"：机制备好，有真实远程调用再打开。
    重试耗尽后抛异常，由外层 safe_call 兜底为空结果。
    """

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(times + 1):
                try:
                    return fn(*args, **kwargs)
                except Exception as e:
                    if attempt >= times:
                        raise
                    wait = delay * (backoff ** attempt)
                    logger.info(
                        "[tool:%s] 第 %d 次失败（%s），%.1fs 后重试",
                        fn.__name__,
                        attempt + 1,
                        type(e).__name__,
                        wait,
                    )
                    time.sleep(wait)

        return wrapper

    return deco
