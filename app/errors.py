"""统一故障分类与友好错误响应（）。

背景：此前，限流/超时/认证失败/非法 JSON 全被 main.py 一句
`500 生成失败：{异常类型}: {信息}` 兜底——前端既看不懂，也判断不了
「能不能重试」，更做不到「注入故障时给用户明确提示」。

本模块只做一件事：把任意异常映射成**确定的** FailureInfo：
    - kind：故障类别（枚举，前端可据此分支）
    - http_status：HTTP 状态码（429/504/502/500...）
    - user_message：面向人的中文提示（不暴露堆栈）
    - retryable：是否建议重试（前端据此决定是否显示「重试」按钮）
    - detail：技术细节（保留异常类型名，兼容既有 500 单测）

设计原则：
- 零 API：纯 isinstance 判断，可单测、可故障注入。
- 单一事实来源：普通端点与 SSE error 事件共用同一份分类，口径不漂移。
- 不吞配置错误：缺 key / MODEL_NAME 仍是 500（部署问题，不是「稍后重试」能解决的）。
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ErrorKind(str, Enum):
    """故障类别。值是稳定的 wire 格式，前端按此分支。"""

    RATE_LIMIT = "rate_limit"           # 模型限流 → 429，可重试
    TIMEOUT = "timeout"                 # 超时 → 504，可重试
    CONNECTION = "connection"           # 连接失败 → 503，可重试
    AUTH = "auth"                       # 鉴权失败 → 500，不可重试（配置问题）
    BAD_REQUEST = "bad_request"         # 上游请求被拒 → 502，不可重试
    SERVER = "server"                   # 上游服务错误 → 502，可重试
    INVALID_JSON = "invalid_json"       # 模型输出非法 JSON → 502，可重试
    NOT_CONVERGED = "not_converged"     # ReAct 未收敛 → 502，可重试
    CONFIG = "config"                   # 本地配置缺失 → 500，不可重试
    VALIDATION = "validation"           # 请求参数错误 → 400，不可重试
    CANCELLED = "cancelled"             # 用户主动取消 → 499，不可重试（不是故障）
    UNKNOWN = "unknown"                 # 未知异常 → 500，不可重试（保守）


@dataclass(frozen=True)
class FailureInfo:
    """一次故障的分类结果。不可变，便于跨端点复用。"""

    kind: ErrorKind
    http_status: int
    user_message: str
    retryable: bool
    detail: str = ""

    def detail_text(self) -> str:
        """给 HTTPException.detail 用的字符串：保留异常类型名（兼容旧测试）。"""
        return f"{self.user_message}（{self.detail}）" if self.detail else self.user_message

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.kind.value,
            "message": self.user_message,
            "retryable": self.retryable,
            "detail": self.detail,
            "http_status": self.http_status,
        }


class ErrorResponse(BaseModel):
    """结构化错误响应体（普通端点 detail 与 SSE error 事件共用）。"""

    code: ErrorKind = Field(..., description="故障类别，前端按此分支")
    message: str = Field(..., description="面向用户的中文提示，不含堆栈")
    retryable: bool = Field(..., description="是否建议重试")
    detail: str = Field(default="", description="技术细节（含异常类型名）")
    http_status: int = Field(default=500, description="对应 HTTP 状态码")
    rid: str = Field(default="", description="request_id，便于对齐服务端日志")


def classify_error(exc: BaseException, *, rid: str = "") -> FailureInfo:
    """把异常分类成确定的 FailureInfo。未知异常保守归 UNKNOWN（不伪装成可重试）。

    用 isinstance 而非匹配错误文本：SDK 异常类型稳定，文本会变。
    openai 为延迟依赖（只有真调用才 import），这里按需导入。
    """
    from openai import (
        APIConnectionError,
        APIStatusError,
        APITimeoutError,
        AuthenticationError,
        BadRequestError,
        RateLimitError,
    )

    from app.agent import StructureError
    from app.cancel import GenerationCancelled

    name = type(exc).__name__
    detail = f"{name}: {exc}" if str(exc) else name

    # 取消不是故障：499（客户端关闭请求），不可重试、不算 5xx。
    # 必须排在 StructureError / RuntimeError 之前，避免被误分类成可回炉的故障。
    if isinstance(exc, GenerationCancelled):
        return FailureInfo(ErrorKind.CANCELLED, 499,
                           "生成已取消", False, detail)

    # 顺序要紧：APITimeoutError 是 APIConnectionError 的子类，先判更具体的
    if isinstance(exc, RateLimitError):
        return FailureInfo(ErrorKind.RATE_LIMIT, 429,
                           "模型服务繁忙，请稍后重试", True, detail)
    if isinstance(exc, APITimeoutError):
        return FailureInfo(ErrorKind.TIMEOUT, 504,
                           "模型响应超时，请稍后重试", True, detail)
    if isinstance(exc, APIConnectionError):
        return FailureInfo(ErrorKind.CONNECTION, 503,
                           "无法连接模型服务，请检查网络后重试", True, detail)
    if isinstance(exc, AuthenticationError):
        return FailureInfo(ErrorKind.AUTH, 500,
                           "模型服务鉴权失败，请联系管理员检查配置", False, detail)
    if isinstance(exc, BadRequestError):
        return FailureInfo(ErrorKind.BAD_REQUEST, 502,
                           "上游模型拒绝了本次请求，请调整需求描述", False, detail)
    if isinstance(exc, APIStatusError):
        # 5xx 上游服务错误可能瞬时，给可重试；4xx 其它情况保守不可重试
        status = getattr(exc, "status_code", 500) or 500
        retryable = status >= 500
        return FailureInfo(ErrorKind.SERVER, 502,
                           "模型服务暂时不可用，请稍后重试" if retryable
                           else "模型服务返回错误，请调整需求描述",
                           retryable, detail)

    # StructureError：结构化重试耗尽 / ReAct 未收敛 / 输出为空
    if isinstance(exc, StructureError):
        text = str(exc)
        if "未收敛" in text or "max_steps" in text:
            return FailureInfo(ErrorKind.NOT_CONVERGED, 502,
                               "生成过程未能正常结束，请简化需求后重试", True, detail)
        return FailureInfo(ErrorKind.INVALID_JSON, 502,
                           "模型输出格式异常，请稍后重试", True, detail)

    # 本地配置问题：不可重试
    if isinstance(exc, RuntimeError):
        return FailureInfo(ErrorKind.CONFIG, 500,
                           "服务配置异常，请联系管理员", False, detail)

    if isinstance(exc, ValueError):
        return FailureInfo(ErrorKind.UNKNOWN, 500,
                           "生成结果校验失败，请稍后重试", False, detail)

    return FailureInfo(ErrorKind.UNKNOWN, 500,
                       "生成失败，请稍后重试", False, detail)


def error_response(exc: BaseException, *, rid: str = "") -> ErrorResponse:
    """异常 → 结构化响应体（供 HTTPException.detail 与 SSE error 共用）。"""
    info = classify_error(exc, rid=rid)
    return ErrorResponse(**info.to_dict(), rid=rid)
