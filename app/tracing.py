"""可观测性：结构化 trace 采集 + 本地落盘 + 可选 Langfuse 上报。

设计约束（为什么这样分层）：
- 不改 ReActAgent / structure_suite 的构造签名或调用签名——对外契约保持一致，
  11.2/11.3 的追加字段也都是有先例的「末尾可选字段」。这里用**client 代理**采集
  token/耗时：openai SDK 的 `.chat.completions.create` 调用方式不变，代理只拦截
  返回值里的 usage，对生成链路零侵入（连 fallback 的 simple prompt 也自动覆盖）。
- Langfuse 是**可选**的：没配公钥/私钥就不上报；密钥齐全时默认开启
  （显式 LANGFUSE_ENABLED=false 可关闭），地址兼容 LANGFUSE_HOST / LANGFUSE_BASE_URL。
  当前上报走 Langfuse v4 的 OTLP/HTTP（/api/public/otel/v1/traces），因为旧的
  /api/public/ingestion 已于 2026-11-16 被 Langfuse Cloud 移除 trace/observation 事件。
  不强依赖 SDK（requirements 已带 opentelemetry 基础包，但这里直接构造 OTLP JSON），
  避免环境没装 langfuse 时导入就炸。失败只记错误、绝不影响生成响应。
- 本地 JSONL/JSON 落盘是**一定发生**的基线：哪怕没配 Langfuse，也能打开
  logs/traces/<rid>.json 看到一次生成的完整链路（模型/token/耗时/工具/评分）。

诚实标注：
- 阶段名（react / structure / simple_fallback）由请求形态推断（有 tools / 有
  response_format / 都没有），不是模型自报，字段 level="inferred"。
- 供应商若未返回 usage，记 0 并置 usage_available=false，不猜数字。
- LLM 的 messages / 回复会截断到 4000 字符后写入 generation span 的 input/output，
  方便在面板里调试 prompt；这也意味着提示词与工具回灌内容会出内网，涉密场景需脱敏。
- 序列化前用 _to_plain 把 SDK 对象结构化，保留 role 字段，避免 Langfuse Messages
  视图把 assistant 历史消息错认成 User（曾因 default=str 变成 Python repr）。
- 工具调用没有单独计时，span 时间由「第 N 次 LLM 结束 → 第 N+1 次 LLM 开始」推算，
  所以顺序与耗时是近似值，但不会再错误地排在 LLM 前面。
- 真实 Langfuse 面板需要用户自己的 PUBLIC_KEY/SECRET_KEY；未配置时只落本地。
  payload 由假 server 单测验证；真实面板联调见 docs/observability.md。
"""
from __future__ import annotations

import base64
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.observability import brief

ROOT = Path(__file__).resolve().parent.parent
TRACE_DIR = ROOT / "logs" / "traces"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _iso_to_nano(value: Any) -> int:
    """ISO 8601 → OTLP 的 UnixNano（字符串）。解析失败返回 0，由调用方兜底。"""
    if not value:
        return 0
    try:
        text = str(value).replace("Z", "+00:00")
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1_000_000_000)
    except (TypeError, ValueError, OverflowError):
        return 0


def _attr(key: str, value: str, *, int_value: bool = False) -> dict[str, Any]:
    """OTLP attribute：字符串默认 stringValue，token 数用 intValue。"""
    if int_value:
        try:
            return {"key": key, "value": {"intValue": str(int(float(value or 0)))}}
        except (TypeError, ValueError):
            return {"key": key, "value": {"intValue": "0"}}
    return {"key": key, "value": {"stringValue": str(value)}}


def _otlp_span(
    *, trace_id: str, span_id: str, parent_id: str | None,
    name: str, start: str, end: str, attributes: list[dict],
) -> dict[str, Any]:
    """构造一个最小可用 OTLP span。trace_id 保持采集器原始 32 位 hex。"""
    return {
        "traceId": trace_id,
        "spanId": span_id,
        "parentSpanId": parent_id or "",
        "name": name,
        "kind": 1,
        "startTimeUnixNano": str(start),
        "endTimeUnixNano": str(end),
        "status": {"code": 1},
        "attributes": attributes,
    }


def _usage_of(resp: Any) -> tuple[int, int, int, bool]:
    """从 OpenAI 兼容响应里取 (prompt, completion, total, available)。"""
    usage = getattr(resp, "usage", None)
    if usage is None:
        return 0, 0, 0, False

    def pick(*names: str) -> int:
        for name in names:
            value = getattr(usage, name, None)
            if value is not None:
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return 0
        return 0

    prompt = pick("prompt_tokens", "input_tokens")
    completion = pick("completion_tokens", "output_tokens")
    total = pick("total_tokens") or (prompt + completion)
    return prompt, completion, total, True


# prompt / 回复可能很长（尤其带工具结果），统一截断后再落盘和上报。
MAX_IO_CHARS = 4000


def _to_plain(value: Any) -> Any:
    """递归把 OpenAI SDK 对象转成带 role 等字段的标准 dict/list。

    直接用 json.dumps(default=str) 会把 pydantic/dataclass 消息压成 Python repr
    字符串（如 ``ChatCompletionMessage(role='assistant', ...)``），JSON 层面丢掉
    role 字段；Langfuse 的 Messages 视图只看结构化 role，于是把 assistant 历史
    消息错认成 User。这里先把对象结构化，再交给 _clip 序列化。
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_plain(v) for v in value]
    # pydantic v2 / v1
    dump = getattr(value, "model_dump", None) or getattr(value, "dict", None)
    if callable(dump):
        try:
            return _to_plain(dump())
        except (TypeError, ValueError):
            pass
    # dataclass / 普通对象
    obj_dict = getattr(value, "__dict__", None)
    if isinstance(obj_dict, dict) and obj_dict:
        return _to_plain(obj_dict)
    return str(value)


def _clip(value: Any, limit: int = MAX_IO_CHARS) -> str:
    """把任意值转成截断后的 JSON；SDK 对象先结构化，转换失败也不抛异常。"""
    plain = _to_plain(value)
    try:
        text = json.dumps(plain, ensure_ascii=False)
    except (TypeError, ValueError):
        text = str(plain)
    return text[:limit] + ("...[truncated]" if len(text) > limit else "")


def _input_of(kwargs: dict[str, Any]) -> str:
    """LLM 调用输入：OpenAI messages（含 system / 历史 / 工具回灌）。"""
    messages = kwargs.get("messages")
    return _clip(messages) if messages else ""


def _output_of(resp: Any) -> str:
    """LLM 调用输出：纯文本优先；有 tool_calls 时把结构化调用也带上。"""
    choices = getattr(resp, "choices", None) or []
    if not choices:
        return ""
    choice = choices[0]
    msg = getattr(choice, "message", None)
    content = getattr(msg, "content", None)
    tool_calls = getattr(msg, "tool_calls", None)
    if content is not None and not tool_calls:
        return _clip(content)
    parts: dict[str, Any] = {}
    if content is not None:
        parts["content"] = content
    if tool_calls:
        parts["tool_calls"] = tool_calls
    if not parts:
        text = getattr(choice, "text", None)
        if text is not None:
            parts["content"] = text
    return _clip(parts) if parts else ""


# ─────────────────────────── 采集器 ───────────────────────────

@dataclass
class TraceCollector:
    """单次请求的 trace 采集器。每个请求 new 一个，随 rid 贯穿。

    不直接依赖 GenerateResult（避免循环 import），attach_result 用 duck typing。
    """

    rid: str
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    started_at: str = field(default_factory=_now)
    _t0: float = field(default_factory=time.perf_counter, repr=False)
    llm_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    model: str | None = None
    result: Any = None
    status: str = "running"
    error: str | None = None
    finished_at: str | None = None

    def record_llm_call(
        self,
        *,
        model: str | None,
        phase: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        latency_sec: float,
        usage_available: bool,
        error: str | None = None,
        input_text: str = "",
        output_text: str = "",
    ) -> None:
        if model and not self.model:
            self.model = model
        self.llm_calls.append({
            "index": len(self.llm_calls) + 1,
            "phase": phase,
            "phase_level": "inferred",
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "usage_available": usage_available,
            "latency_sec": round(latency_sec, 3),
            "error": error,
            "input": input_text,
            "output": output_text,
            "at": _now(),
        })

    def attach_tool_trace(self, trace: list[dict] | None) -> None:
        """把 ReAct 的结构化 trace 转成可回放的工具链（observation 做摘要）。"""
        for item in trace or []:
            if item.get("action") != "tool_calls":
                continue
            for call in item.get("calls", []):
                self.tool_calls.append({
                    "step": item.get("step"),
                    "name": call.get("name"),
                    "arguments": brief(call.get("arguments")),
                    "observation": brief(call.get("observation")),
                })

    def attach_result(self, result: Any) -> None:
        self.result = result
        if result is not None:
            model = getattr(result, "model", None)
            if model and not self.model:
                self.model = model
            if not self.tool_calls:
                self.attach_tool_trace(getattr(result, "tool_trace", None))

    def build(self, req: Any = None) -> dict[str, Any]:
        """组装最终记录。所有字段都来自真实采集，缺失就留空/0 并标注。"""
        result = self.result
        prompt_total = sum(c["prompt_tokens"] for c in self.llm_calls)
        completion_total = sum(c["completion_tokens"] for c in self.llm_calls)
        req_dump: dict[str, Any] = {}
        if req is not None:
            req_dump = {
                "requirement": brief(getattr(req, "requirement", ""), 500),
                "session_id": getattr(req, "session_id", None),
                "need_confirmation": getattr(req, "need_confirmation", False),
            }
        return {
            "trace_id": self.trace_id,
            "rid": self.rid,
            "status": self.status,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at or _now(),
            "elapsed_sec": round(time.perf_counter() - self._t0, 3),
            "request": req_dump,
            "model": self.model,
            "usage": {
                "prompt_tokens": prompt_total,
                "completion_tokens": completion_total,
                "total_tokens": prompt_total + completion_total,
                "calls": len(self.llm_calls),
                "usage_available": bool(self.llm_calls)
                and all(c["usage_available"] for c in self.llm_calls),
            },
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "tools_used": getattr(result, "tools_used", []) if result else [],
            "react_steps": getattr(result, "react_steps", 0) if result else 0,
            "quality_attempts": getattr(result, "quality_attempts", 0) if result else 0,
            "score": getattr(result, "score", None) if result else None,
            "score_details": brief(getattr(result, "score_details", None), 600) if result else None,
            "degraded": getattr(result, "degraded", False) if result else False,
            "needs_confirmation": False,  # 由 main 在组装响应时覆写（状态机信息不在 result 里）
            "draft_id": None,
            "schema_version": "trace-1.0",
        }


# ─────────────────────── client 代理：零侵入采集 ───────────────────────

class _CompletionsProxy:
    """拦截 create：记录 usage/耗时/错误，其余行为与真实 client 完全一致。"""

    def __init__(self, inner: Any, collector: TraceCollector):
        self._inner = inner
        self._collector = collector

    def create(self, *args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        resp = None
        error: str | None = None
        try:
            resp = self._inner.create(*args, **kwargs)
            return resp
        except Exception as exc:  # noqa: BLE001 - 采集失败不能吞掉原异常
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            # 阶段由请求形态推断：有 response_format=结构化；有 tools=ReAct；都没有=简单降级。
            if kwargs.get("response_format"):
                phase = "structure"
            elif kwargs.get("tools"):
                phase = "react"
            else:
                phase = "simple_fallback"
            prompt, completion, total, available = _usage_of(resp)
            self._collector.record_llm_call(
                model=kwargs.get("model"), phase=phase,
                prompt_tokens=prompt, completion_tokens=completion,
                total_tokens=total, latency_sec=time.perf_counter() - t0,
                usage_available=available, error=error,
                input_text=_input_of(kwargs), output_text=_output_of(resp),
            )


class _ChatProxy:
    def __init__(self, inner: Any, collector: TraceCollector):
        self.completions = _CompletionsProxy(inner.completions, collector)


class TracingClient:
    """OpenAI client 代理：只替换 `.chat`，其他属性原样委托。"""

    def __init__(self, inner: Any, collector: TraceCollector):
        self._inner = inner
        self.chat = _ChatProxy(inner.chat, collector)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def wrap_client(client: Any, collector: TraceCollector) -> TracingClient:
    return TracingClient(client, collector)


# ─────────────────────── 本地落盘 ───────────────────────

class TraceStore:
    """本地 trace 存储：一份 rid 一个 JSON，原子写，读回可按 rid 查。"""

    def __init__(self, directory: str | Path | None = None):
        self.dir = Path(directory) if directory else TRACE_DIR

    def save(self, record: dict[str, Any]) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / f"{record['rid']}.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tmp.replace(path)
        return path

    def get(self, rid: str) -> dict[str, Any] | None:
        path = self.dir / f"{rid}.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def list(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.dir.exists():
            return []
        files = sorted(self.dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        out = []
        for path in files[:limit]:
            try:
                out.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return out


# ─────────────────────── Langfuse 上报（可选） ───────────────────────

class LangfusePublisher:
    """Langfuse Ingestion API 上报器。默认关闭；失败静默降级，不影响主链路。"""

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        host: str | None = None,
        public_key: str | None = None,
        secret_key: str | None = None,
        timeout: float = 3.0,
    ):
        # 注意用 `is not None`：显式传空串是"故意不给 key"（单测/禁用场景），
        # 不能因为 .env 里有真 key 就被悄悄替换掉。
        self.public_key = public_key if public_key is not None else os.getenv("LANGFUSE_PUBLIC_KEY", "")
        self.secret_key = secret_key if secret_key is not None else os.getenv("LANGFUSE_SECRET_KEY", "")
        # 兼容官方 SDK 常见的 BASE_URL 命名；两都没配才回落到公有云默认地址。
        configured_host = (
            host
            if host is not None
            else os.getenv("LANGFUSE_HOST")
            or os.getenv("LANGFUSE_BASE_URL")
            or "https://cloud.langfuse.com"
        )
        self.host = configured_host.rstrip("/")
        # 显式 LANGFUSE_ENABLED 优先；没写时，只要密钥齐全就默认开启，
        # 避免用户按 SDK 习惯只配 3 个变量却以为已经接上了。
        default_enabled = "true" if (self.public_key and self.secret_key) else "false"
        self.enabled = (
            enabled if enabled is not None
            else os.getenv("LANGFUSE_ENABLED", default_enabled).lower() in ("1", "true", "yes")
        )
        self.timeout = timeout

    def readiness(self) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "ready": False, "reason": "LANGFUSE_ENABLED 未开启"}
        if not (self.public_key and self.secret_key):
            return {"enabled": True, "ready": False, "reason": "缺少 LANGFUSE_PUBLIC_KEY/SECRET_KEY"}
        return {"enabled": True, "ready": True, "reason": ""}

    @staticmethod
    def build_events(record: dict[str, Any]) -> dict[str, Any]:
        """把本地 trace 转成 Langfuse v4 的 OTLP/HTTP JSON payload。

        v4 数据模型是 observations-first：没有独立的 trace-create 事件，trace 是由
        相同 traceId 的一组 span 聚合出来的。所以：
        - root span（type=chain）承载需求原文/会话/状态等 trace 级上下文；
        - 每次 LLM 调用一个 generation span，带 model/usage/耗时；
        - 每次工具调用一个 tool span；
        - trace 级属性（name/session/metadata/rid）传播到每个 span，保证按 session 可过滤。

        分数**不**放进 OTLP span：Langfuse v4 要求 score 走独立 REST API，见 build_score。
        """
        tid = record["trace_id"]
        req = record.get("request", {})
        stamps = LangfusePublisher._span_times(record)

        def attrs(common: list[dict], extra: list[dict]) -> list[dict]:
            return common + extra

        trace_attrs = [
            _attr("langfuse.trace.name", "testcase-generate"),
            _attr("langfuse.session.id", str(req.get("session_id") or record.get("rid") or "unknown")),
            _attr("langfuse.trace.metadata.rid", str(record.get("rid") or "")),
            _attr("langfuse.trace.metadata.status", str(record.get("status") or "")),
            _attr("langfuse.trace.metadata.degraded", str(bool(record.get("degraded")))),
            _attr("langfuse.environment", os.getenv("LANGFUSE_ENVIRONMENT", "development")),
        ]

        spans: list[dict[str, Any]] = []
        root_id = uuid.uuid4().hex[:16]
        root_start, root_end = stamps["start"], stamps["end"]
        spans.append(_otlp_span(
            trace_id=tid, span_id=root_id, parent_id=None,
            name="testcase-generate", start=root_start, end=root_end,
            attributes=attrs(trace_attrs, [
                _attr("langfuse.observation.type", "chain"),
                _attr("langfuse.observation.input", json.dumps(req.get("requirement") or "", ensure_ascii=False)),
                _attr("langfuse.observation.output", json.dumps({
                    "status": record.get("status"), "score": record.get("score"),
                    "needs_confirmation": record.get("needs_confirmation"),
                }, ensure_ascii=False)),
                _attr("langfuse.observation.metadata.model", str(record.get("model") or "")),
                _attr("langfuse.observation.metadata.elapsed_sec", str(record.get("elapsed_sec") or 0)),
                _attr("langfuse.observation.metadata.error", str(record.get("error") or "")),
            ]),
        ))

        llm_windows: list[tuple[str, str]] = []
        for call in record.get("llm_calls", []):
            start, end = LangfusePublisher._call_times(call, root_start, root_end)
            llm_windows.append((start, end))
            spans.append(_otlp_span(
                trace_id=tid, span_id=uuid.uuid4().hex[:16], parent_id=root_id,
                name=f"llm:{call.get('phase') or 'unknown'}", start=start, end=end,
                attributes=attrs(trace_attrs, [
                    _attr("langfuse.observation.type", "generation"),
                    _attr("langfuse.observation.input", str(call.get("input") or "")),
                    _attr("langfuse.observation.output", str(call.get("output") or "")),
                    _attr("langfuse.observation.model.name", str(call.get("model") or "")),
                    _attr("gen_ai.request.model", str(call.get("model") or "")),
                    _attr("langfuse.observation.usage_details", json.dumps({
                        "input": call.get("prompt_tokens", 0),
                        "output": call.get("completion_tokens", 0),
                        "total": call.get("total_tokens", 0),
                    }, ensure_ascii=False)),
                    _attr("gen_ai.usage.input_tokens", str(call.get("prompt_tokens", 0)), int_value=True),
                    _attr("gen_ai.usage.output_tokens", str(call.get("completion_tokens", 0)), int_value=True),
                    _attr("gen_ai.usage.total_tokens", str(call.get("total_tokens", 0)), int_value=True),
                    _attr("langfuse.observation.metadata.phase_level", str(call.get("phase_level") or "")),
                    _attr("langfuse.observation.metadata.usage_available", str(bool(call.get("usage_available")))),
                    _attr("langfuse.observation.metadata.latency_sec", str(call.get("latency_sec") or 0)),
                    _attr("langfuse.observation.status_message", str(call.get("error") or "")),
                ]),
            ))

        for idx, tool in enumerate(record.get("tool_calls", [])):
            # 工具发生在第 step 次 ReAct 调用之后、下一次调用之前。
            # 之前把 start=end=root_start 写死，导致 UI 把所有工具排到 LLM 前面且没有耗时。
            try:
                step = int(tool.get("step"))
            except (TypeError, ValueError):
                step = idx + 1
            if llm_windows:
                i = max(0, min(step - 1, len(llm_windows) - 1))
                start = llm_windows[i][1]
                end = llm_windows[i + 1][0] if i + 1 < len(llm_windows) else root_end
            else:
                start = end = root_start
            if int(end) <= int(start):
                end = str(int(start) + 1_000_000)
            spans.append(_otlp_span(
                trace_id=tid, span_id=uuid.uuid4().hex[:16], parent_id=root_id,
                name=f"tool:{tool.get('name') or 'unknown'}", start=start, end=end,
                attributes=attrs(trace_attrs, [
                    _attr("langfuse.observation.type", "tool"),
                    _attr("langfuse.observation.input", json.dumps(tool.get("arguments"), ensure_ascii=False)),
                    _attr("langfuse.observation.output", json.dumps(tool.get("observation"), ensure_ascii=False)),
                    _attr("langfuse.observation.metadata.step", str(tool.get("step") or "")),
                ]),
            ))

        return {"resourceSpans": [{
            "resource": {"attributes": [
                _attr("service.name", "ai-text-case-gen"),
                _attr("service.version", "16.2"),
            ]},
            "scopeSpans": [{
                "scope": {"name": "app.tracing", "version": "17.2"},
                "spans": spans,
            }],
        }]}

    @staticmethod
    def build_score(record: dict[str, Any]) -> dict[str, Any] | None:
        """质量分走 Langfuse 独立 Scores API（v4 后不再接受 score-create ingestion 事件）。"""
        if record.get("score") is None:
            return None
        try:
            value = float(record["score"])
        except (TypeError, ValueError):
            return None
        body: dict[str, Any] = {
            "traceId": record["trace_id"],
            "name": "quality_score",
            "value": value,
        }
        observation_id = record.get("root_observation_id")
        if observation_id:
            body["observationId"] = observation_id
        comment = brief(record.get("score_details"), 200)
        if comment:
            body["comment"] = comment
        return body

    @staticmethod
    def _span_times(record: dict[str, Any]) -> dict[str, str]:
        start = _iso_to_nano(record.get("started_at"))
        end = _iso_to_nano(record.get("finished_at"))
        return {"start": start, "end": end if end > start else start + 1_000_000}

    @staticmethod
    def _call_times(call: dict[str, Any], fallback_start: str, fallback_end: str) -> tuple[str, str]:
        """`at` 是调用结束时记的时间戳，所以要把 latency 往回推得到 start。"""
        end = _iso_to_nano(call.get("at")) or _iso_to_nano(fallback_end)
        try:
            latency_ns = int(float(call.get("latency_sec") or 0) * 1_000_000_000)
        except (TypeError, ValueError):
            latency_ns = 0
        start = end - latency_ns if latency_ns > 0 else end
        floor = _iso_to_nano(fallback_start)
        if start < floor:
            start = floor or start
        if end <= start:
            end = start + 1_000_000
        return str(start), str(end)

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        token = base64.b64encode(
            f"{self.public_key}:{self.secret_key}".encode("utf-8")
        ).decode("ascii")
        request = Request(
            f"{self.host}{path}",
            data=body,
            headers={
                "Authorization": f"Basic {token}",
                "Content-Type": "application/json",
                # v4 实时通道必须带；否则 ingestion 可能延迟最多 10 分钟。
                "x-langfuse-ingestion-version": "4",
            },
            method="POST",
        )
        with urlopen(request, timeout=self.timeout) as response:
            return {
                "status": getattr(response, "status", None),
                "body": response.read(512).decode("utf-8", errors="replace")[:200],
            }

    def publish(self, record: dict[str, Any]) -> dict[str, Any]:
        """上报 OTLP trace + 独立 score；任何失败只返回结果字典，不抛异常。"""
        ready = self.readiness()
        if not ready["ready"]:
            return {"enabled": ready["enabled"], "sent": False, "reason": ready["reason"]}

        result: dict[str, Any] = {"enabled": True, "sent": False}
        try:
            payload = self.build_events(record)
            spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
            # 把 root span id 回写给 score（build_events 内部生成，这里反查保证一致）。
            root = next((s for s in spans if s.get("parentSpanId") in (None, "", "0" * 16)), None)
            if root:
                record["root_observation_id"] = root["spanId"]
            response = self._post("/api/public/otel/v1/traces", payload)
            result.update({
                "sent": True,
                "protocol": "otlp-v4",
                "status": response["status"],
                "spans": len(spans),
                "response": response["body"],
            })
        except (HTTPError, URLError, TimeoutError, ValueError, OSError) as exc:
            result["trace_error"] = f"{type(exc).__name__}: {exc}"
            return result

        score = self.build_score(record)
        if score is not None:
            try:
                response = self._post("/api/public/scores", score)
                result["score_sent"] = True
                result["score_status"] = response["status"]
            except (HTTPError, URLError, TimeoutError, ValueError, OSError) as exc:
                # trace 已成功、score 失败：单独记，不影响 sent=True。
                result["score_error"] = f"{type(exc).__name__}: {exc}"
        return result


# ─────────────────────── 收口：落盘 + 上报 ───────────────────────

def finalize_trace(
    collector: TraceCollector,
    req: Any,
    *,
    status: str = "ok",
    error: str | None = None,
    publisher: LangfusePublisher | None = None,
    store: TraceStore | None = None,
    response: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """统一收口：状态写回采集器 → 本地落盘 → 可选 Langfuse 上报。

    返回落盘后的完整记录（含 langfuse 上报结果），便于端点/脚本验收。
    """
    collector.status = status
    collector.error = error
    collector.finished_at = _now()
    record = collector.build(req)
    if response:
        record["needs_confirmation"] = bool(response.get("needs_confirmation"))
        record["draft_id"] = response.get("draft_id")
    # 上报与落盘都是"增强不是主链路"：任何失败只记在记录里，绝不让一次成功
    # 的生成因为写 trace 而 500。这与项目里 session/draft 存储的容错口径一致。
    try:
        record["langfuse"] = (publisher or LangfusePublisher()).publish(record)
    except Exception as exc:  # noqa: BLE001
        record["langfuse"] = {"enabled": True, "sent": False, "reason": f"unexpected: {type(exc).__name__}: {exc}"}
    try:
        record["trace_path"] = str((store or TraceStore()).save(record))
    except Exception as exc:  # noqa: BLE001
        record["trace_path"] = None
        record["trace_save_error"] = f"{type(exc).__name__}: {exc}"
    return record
