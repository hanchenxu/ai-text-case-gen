"""FastAPI 服务（ 护栏接入 API；会话记忆持久化）。

设计决策：
- 生成链路复用 app.generate.generate_suite，与 eval/run.py 共用同一份护栏逻辑。
- 护栏降级不是错误：返回 HTTP 200 + degraded=true + 确定性 TestSuite。
  理由：降级用例本身是合法的"系统应拒绝/追问"断言，调用方需要正常消费。
- 客户端与模型在启动时读一次 .env，避免每个请求重复构造。
- 9.3：session_id 让服务端按 ID 找回上一轮用例集，不再要求客户端自己搬整坨 suite。
  显式 previous_suite 仍优先（兼容 9.2 调用方）；存储失败不影响生成链路。
"""
import contextvars
import logging
import os
import threading
import uuid
from functools import lru_cache

logger = logging.getLogger(__name__)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.cancel import CancellationToken, GenerationCancelled, cancel_registry
from app.changes import (
    ChangeEvent, diff_suites, find_restorable_cases, is_restore_intent,
)
from app.confirm import (
    DraftAction, DraftConflict, DraftStatus, detect_high_risk, draft_store,
)
from app.errors import classify_error, error_response
from app.fallback import generate_with_fallback
from app.generate import GenerateResult, generate_suite, make_client, restore_case
from app.memory import session_store
from app.observability import RequestLogger
from app.schemas.case import TestSuite
from app.stream import EventBus, StreamEvent
from app.tracing import (
    LangfusePublisher, TraceCollector, TraceStore, finalize_trace, wrap_client,
)

# 用 ContextVar 传递采集器，而不是给 _run_generate 加参数。
# 理由：tests/test_cancel.py 等既有测试 patch 了 `_run_generate`，其假函数签名
# 只有 (req, trace, cancel_token=None)。多传一个 collector 会让 mock 抛 TypeError，
# 破坏十余个既有用例。ContextVar 对调用方完全透明，签名保持原样。
_current_collector: contextvars.ContextVar[TraceCollector | None] = contextvars.ContextVar(
    "current_trace_collector", default=None
)

# 12.2 API 契约：metadata 让 /docs 与 /openapi.json 自描述；tags 给端点分组。
# 这些只影响文档呈现，不改变任何路由行为。
tags_metadata = [
    {"name": "健康", "description": "服务存活探针，不依赖模型。"},
    {"name": "生成", "description": "需求 → 结构化用例。含护栏降级、增量合并、质量评分；可选流式与人工确认。"},
    {"name": "人工确认", "description": "草稿状态机：P0 用例先出草稿，approve/edit/reject 定稿或驳回。"},
    {"name": "取消", "description": "协作式取消：按 SSE 事件里的 rid 停止正在进行的流式生成。"},
    {"name": "会话", "description": "会话变更历史查询（9.3/9.4），确定性事件、不调 LLM。"},
]

app = FastAPI(
    title="测试用例生成 Agent API",
    version="1.0.0",
    description=(
        "从 PRD 需求生成结构化测试用例的 Agent 服务。\n\n"
        "**核心链路**：入口护栏 → ReAct 检索 → 出口护栏 → 结构化 → 质量评分（低分回炉一轮）。\n\n"
        "**关键语义**：\n"
        "- 护栏降级返回 HTTP 200 + `degraded=true` + 确定性安全用例，不是错误。\n"
        "- `session_id` 复用可恢复上一轮用例；删除/恢复是纯数据操作，不调 LLM。\n"
        "- `need_confirmation=true` 且含 P0 时暂停定稿，返回 `draft_id`，由 `/confirm` 拍板。\n"
        "- 故障（限流/超时/非法 JSON）返回结构化错误体 `code/message/retryable`，见各端点 responses。\n\n"
        "完整契约与 curl 流程见 `docs/api.md`。"
    ),
    openapi_tags=tags_metadata,
)

# 13.x 前端联调：Vite dev server 默认 5173，浏览器同源策略会挡住对 8000 的请求。
# 允许的来源走环境变量（逗号分隔），默认只放行本机开发地址；生产部署应显式配置。
# expose_headers 必须列出 X-Error-* / X-Request-Id，否则浏览器 JS 读不到错误信号。
_origins = [
    o.strip() for o in os.getenv(
        "CORS_ALLOW_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
    expose_headers=["X-Error-Code", "X-Retryable", "X-Request-Id"],
)


class GenerateRequest(BaseModel):
    requirement: str = Field(..., description="待生成测试用例的需求描述")
    session_id: str | None = Field(
        default=None,
        description="会话 ID（9.3）。带同一个 ID 重发即可恢复上一轮用例集，无需客户端自己搬 suite。",
    )
    previous_suite: TestSuite | None = Field(
        default=None,
        description="上一轮用例集（9.2 兼容口）。显式传入时优先于 session_id 查出的记忆。",
    )
    need_confirmation: bool = Field(
        default=False,
        description="人工确认开关。开启后若草稿含 P0 用例，则暂停定稿、返回 draft_id，等 /confirm 拍板；默认 false 老行为不变。",
    )


class HistoryResponse(BaseModel):
    session_id: str
    events: list[ChangeEvent]
    total: int


class GenerateResponse(BaseModel):
    suite: TestSuite
    session_id: str | None = Field(default=None, description="回显会话 ID，便于客户端续聊")
    degraded: bool = Field(default=False, description="是否走了护栏降级路径")
    kind: str = Field(default="", description="降级类型：empty/too_short/refusal/clarification/empty_answer")
    reason: str = Field(default="", description="降级原因，正常路径为空")
    react_steps: int = 0
    tool_calls: int = 0
    tools_used: list[str] = Field(default_factory=list)
    structure_attempts: int = 0
    elapsed_sec: float = 0.0
    restored_case_ids: list[str] = Field(
        default_factory=list, description="本轮从历史恢复的用例 ID（恢复操作专有）"
    )
    restore_miss: bool = Field(
        default=False, description="识别出恢复意图但历史里找不到可恢复项"
    )
    # 11.2 质量评分（末尾追加，老字段与老调用方零影响）
    score: float | None = Field(default=None, description="质量评分 0-1，越高越好")
    score_details: dict | None = Field(
        default=None, description="评分明细：覆盖维度/问题列表/低分用例 ID"
    )
    quality_attempts: int = Field(
        default=1, description="质量图跑了几轮生成（>1 说明低分重试过）"
    )
    # 11.3 人工确认（末尾追加，老调用方零影响）
    needs_confirmation: bool = Field(
        default=False, description="是否因含高风险(P0)用例而暂停定稿、等待人工确认"
    )
    draft_id: str | None = Field(
        default=None, description="待确认草稿 ID；needs_confirmation=true 时用于 /confirm"
    )
    high_risk_ids: list[str] = Field(
        default_factory=list, description="触发确认的高风险用例 ID（P0）"
    )


@lru_cache(maxsize=1)
def _client():
    return make_client()


@lru_cache(maxsize=1)
def _model() -> str:
    model = os.getenv("MODEL_NAME")
    if not model:
        raise RuntimeError("MODEL_NAME 未在 .env 中配置")
    return model


@lru_cache(maxsize=1)
def _trace_store() -> TraceStore:
    return TraceStore()


@app.get(
    "/health", tags=["健康"], summary="服务存活探针",
    description="返回 `{\"status\":\"ok\"}`。不依赖模型与存储，用于容器健康检查。",
)
def health():
    return {"status": "ok"}


@app.post(
    "/generate", response_model=GenerateResponse, tags=["生成"],
    summary="同步生成测试用例",
    description=(
        "把需求文本转成结构化用例集。完整链路：入口护栏 → ReAct 检索工具 → "
        "出口护栏 → 结构化 → 质量评分（低分带反馈回炉一轮）。\n\n"
        "- **降级不是错误**：空/过短/拒答/追问返回 HTTP 200 + `degraded=true`。\n"
        "- **会话续聊**：传 `session_id` 恢复上一轮用例；需求里写「删除/加回」走确定性数据操作。\n"
        "- **人工确认**：`need_confirmation=true` 且产出 P0 时暂停，返回 `draft_id`，用例不写会话历史，待 `/confirm` 定稿。\n"
        "- **流式版**：`/generate/stream` 用同一套逻辑，实时推过程事件。"
    ),
    responses={
        200: {"description": "生成成功（含护栏降级，`degraded` 字段区分）"},
        400: {"description": "识别出恢复意图但会话无可恢复项"},
        429: {"description": "模型限流，可稍后重试（`code=rate_limit`）"},
        502: {"description": "模型输出非法 JSON 或未收敛，可重试"},
        500: {"description": "配置错误或未知故障（`retryable=false`）"},
    },
)
def generate(req: GenerateRequest):
    """生成测试用例。入口/出口护栏自动生效，降级时返回确定性安全用例。"""
    rid = uuid.uuid4().hex
    trace = RequestLogger(rid)
    collector = TraceCollector(rid=trace.rid)
    ctx_token = _current_collector.set(collector)
    response: GenerateResponse | None = None
    status, error = "ok", None
    try:
        response = _run_generate(req, trace)
        return response
    except Exception as exc:
        status, error = "error", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _current_collector.reset(ctx_token)
        # 成功/失败都落 trace。finalize 内部吞掉落盘与上报异常，
        # 这里再兜一层，保证 trace 故障绝不改变生成链路的返回值/异常。
        try:
            finalize_trace(
                collector, req, status=status, error=error,
                response=response.model_dump(mode="json") if response else None,
            )
        except Exception:  # noqa: BLE001
            logger.exception("[trace] 落盘失败（不影响本次生成）")


def _as_http_error(info, rid: str) -> HTTPException:
    """FailureInfo → HTTPException（12.3）。

    detail 用字符串（保留异常类型名，兼容老客户端与旧单测），结构化字段放响应头：
    X-Error-Code / X-Retryable / X-Request-Id。前端读 code 决定提示与是否重试。
    """
    return HTTPException(
        status_code=info.http_status,
        detail=info.detail_text(),
        headers={
            "X-Error-Code": info.kind.value,
            "X-Retryable": "true" if info.retryable else "false",
            "X-Request-Id": rid,
        },
    )


def _run_generate(
    req: GenerateRequest, trace: RequestLogger, cancel_token=None,
) -> GenerateResponse:
    """生成主逻辑（/generate 与 /generate/stream 共用，避免两处漂移）。

    trace 由调用方传入：普通请求用默认 RequestLogger，流式请求用带 SSE sink 的。
    cancel_token（12.4）：仅流式请求传；普通 /generate 传 None，行为完全不变。
    trace 采集器经 ContextVar 注入（见 `_current_collector`），函数签名不变，
    因此既有 patch 本函数的测试零影响。
    """
    collector = _current_collector.get()
    trace.section("POST /generate")
    trace.step("A", "HTTP 请求进入", inp={
        "requirement": req.requirement,
        "session_id": req.session_id,
        "显式previous_suite": req.previous_suite,
    })

    # 取上一轮记忆：显式 previous_suite 优先，否则按 session_id 查。
    # 存储层只读内存，不会抛；即使查不到也只是 None，不影响生成。
    previous = req.previous_suite
    source = "显式传回" if previous is not None else "无"
    if previous is None and req.session_id:
        previous = session_store.get(req.session_id)
        source = f"session_id={req.session_id}" if previous else f"session_id={req.session_id}（未命中）"
    trace.step("B", "读取上一轮记忆", out={
        "来源": source, "上一轮用例": previous,
    })

    # ── 恢复分支（）：把刚删的用例加回来 ──
    # 纯数据操作：内容从 history 的 delete.before 原样取回，不调 LLM、不走护栏。
    # 放在正常生成之前拦截——恢复不需要模型理解意图，也不该被模型重新生成。
    if is_restore_intent(req.requirement):
        record = session_store.get_record(req.session_id)
        found = find_restorable_cases(record, req.requirement)
        ids = [c.case_id for c in found]
        trace.step("R", "恢复意图命中", inp={
            "requirement": req.requirement, "session_id": req.session_id,
        }, out={"找到可恢复用例": ids})
        if found and record:
            merged, events = restore_case(
                record.current, found, req.requirement,
                seq_start=record.seq + 1,
            )
            try:
                session_store.append_events(req.session_id, merged, events)
                trace.step("R2", "恢复已写回", out={"用例": merged, "事件": events})
            except Exception as exc:
                logger.warning("[restore] 恢复写回失败：%s: %s", type(exc).__name__, exc)
                trace.step("R2", "恢复写回失败（不影响本次响应）", out=str(exc))
            trace.step("D", "HTTP 响应（确定性恢复）", out={"恢复用例": ids})
            return GenerateResponse(
                suite=merged, session_id=req.session_id,
                restored_case_ids=ids,
            )
        # 识别到意图但历史里没有可恢复项：不调 LLM、不让模型瞎猜。
        # 有当前用例集就原样返回 + restore_miss 诊断（调用方可提示"没有可恢复的删除"）；
        # 连会话记录都没有则明确 400——撤销一个不存在的操作是客户端错误。
        current = record.current if record else previous
        if current is None:
            raise HTTPException(
                status_code=400,
                detail="识别到恢复意图，但当前会话没有可恢复的删除记录",
            )
        trace.step("D", "HTTP 响应（恢复未命中）", out={"restore_miss": True})
        return GenerateResponse(
            suite=current, session_id=req.session_id, restore_miss=True,
        )

    try:
        # 传工厂而非实例：护栏通过后才真正构造 client / 读 MODEL_NAME。
        # 这样空需求降级路径零 API 依赖，缺 key 也不会让降级请求 500。
        # 12.3：包一层故障兜底。正常路径零开销（fallback=True 时首轮就是原 generate_suite）；
        # 限流/超时/非法 JSON 等瞬时故障重试一轮，仍失败则降级简单 prompt。
        # 配置/鉴权类故障不重试，直接抛给下方 classify_error。
        # 有 collector 时把 client 工厂包一层代理，拦截 usage/耗时；
        #       无 collector（老调用方/测试）时原样传 _client，零行为变化。
        traced_client = (lambda: wrap_client(_client(), collector)) if collector else _client

        def _generate() -> GenerateResult:
            return generate_suite(
                client=traced_client, model=_model, requirement=req.requirement,
                previous_suite=previous, logger=trace,
                quality_retries=1,   # 11.2：低分（<0.7）带反馈重试一轮
                cancel_token=cancel_token,   # None 时零影响
            )

        result: GenerateResult = generate_with_fallback(
            _generate, client=traced_client, model=_model, requirement=req.requirement,
            fallback=True, retries=1, logger=trace,
            cancel_token=cancel_token,
        )
        if collector:
            collector.attach_result(result)
    except GenerationCancelled:
        # 用户取消不是故障：原样抛出，让 SSE 推 cancelled 事件（而非 error）。
        # 绝不能落进下面的 classify_error —— 那会变成 499 错误响应。
        trace.step("X", "生成已取消（协作式检查点命中）")
        raise
    except Exception as e:
        # 统一故障分类：限流 429 / 超时 504 / 非法 JSON 502 / 配置 500……
        # detail 保留异常类型名（detail_text），既有 500 单测不变；结构化信号
        # 通过响应头给前端（见 generate 的 wrapper 与 SSE 的 error 事件）。
        info = classify_error(e)
        trace.step("E", f"生成失败（{info.kind.value}）", out=info.to_dict())
        raise _as_http_error(info, trace.rid) from e

    # ── 人工确认暂停点 ──
    # 开关开启 + 草稿含 P0 时：把本轮产物存成草稿，暂不写会话正式历史，
    # 等 /confirm 拍板后才定稿（这就是「在确认节点暂停并恢复」）。
    # 降级套件不走确认——它本身是确定性安全断言，不需要人工放行。
    high_risk = detect_high_risk(result.suite)
    needs_confirmation = bool(req.need_confirmation and high_risk and not result.degraded)
    draft_id: str | None = None
    if needs_confirmation:
        draft = draft_store.create(
            requirement=req.requirement, suite=result.suite,
            session_id=req.session_id,
        )
        draft_id = draft.draft_id
        trace.step("H", "人工确认暂停：草稿已存，未写正式历史", out={
            "draft_id": draft_id, "高风险用例": high_risk,
        })
    else:
        # 写回记忆 + C 追加变更历史：降级 suite 也要写，否则服务端记住的和
        # 调用方看到的会不一致。存储是增强不是主链路：内部落盘失败已吞，
        # 这里再兜一层，防 store 整体故障让一次成功的生成返回 500。
        if req.session_id:
            try:
                session_store.append_events(req.session_id, result.suite, result.change_events)
                trace.step("C", "写回会话记忆与变更历史", out={
                    "session_id": req.session_id, "落盘用例": result.suite,
                    "本轮事件数": len(result.change_events),
                })
            except Exception as exc:
                logger.warning("[session] 记忆写入失败，不影响本次响应：%s: %s", type(exc).__name__, exc)
                trace.step("C", "写回会话失败（不影响响应）", out=str(exc))

    trace.step("D", "HTTP 响应", out={
        "degraded": result.degraded, "kind": result.kind,
        "用例数": len(result.suite.cases), "elapsed_sec": result.elapsed_sec,
        "needs_confirmation": needs_confirmation, "draft_id": draft_id,
    })
    return GenerateResponse(
        suite=result.suite, session_id=req.session_id,
        degraded=result.degraded, kind=result.kind,
        reason=result.reason, react_steps=result.react_steps,
        tool_calls=result.tool_calls, tools_used=result.tools_used,
        structure_attempts=result.structure_attempts,
        elapsed_sec=result.elapsed_sec,
        score=result.score, score_details=result.score_details,
        quality_attempts=result.quality_attempts,
        needs_confirmation=needs_confirmation, draft_id=draft_id,
        high_risk_ids=high_risk if needs_confirmation else [],
    )


@app.post(
    "/generate/stream", tags=["生成"],
    summary="流式生成（SSE 过程事件）",
    description=(
        "与 `/generate` 共用生成逻辑，差别只在传输：后台线程跑生成，前台用 "
        "`StreamingResponse` 实时推 SSE 事件。\n\n"
        "**事件序列**：`start` → `step*`（入口/护栏/工具调用/评分/确认）→ "
        "`result`（成功，带完整 GenerateResponse）或 `error`（失败）→ 流结束。"
        "空闲超过 15s 推 `ping` 保活。\n\n"
        "每条事件格式：`event: <phase>` + `data: <json>`，空行分隔。"
        "`error` 事件的 data 含 `code/message/retryable/http_status`，前端据此提示与决定重试。"
    ),
    responses={
        200: {"description": "text/event-stream 事件流（HTTP 层恒 200，故障以 error 事件呈现）"},
    },
)
def generate_stream(req: GenerateRequest):
    """SSE 流式生成（12.1）：实时推过程事件，结构化完成后推 result。

    与 /generate 共用 _run_generate，行为完全一致（含护栏、恢复、确认暂停）。
    差别只在传输：后台线程跑生成、主线程逐个推事件，前端能看到进度。
    SSE 事件：start → step* → result（成功）/ error（失败）/ cancelled（取消）→ 流结束。

    rid 同时作为取消凭据——前端从任一事件拿到 rid 后调 `POST /cancel`。
    这里用 8 位短 ID（与 RequestLogger.rid 一致），保证事件里的 rid 与注册表的键相同。
    """
    rid = uuid.uuid4().hex[:8]
    bus = EventBus()
    token = CancellationToken(rid)
    cancel_registry.register(token)

    def produce():
        # 带 sink 的 logger：每个 trace.step 同源推事件
        trace = RequestLogger(rid, sink=bus)
        collector = TraceCollector(rid=trace.rid)
        ctx_token = _current_collector.set(collector)
        response: GenerateResponse | None = None
        status, error = "ok", None
        bus.emit(StreamEvent(phase="start", title="生成开始", rid=trace.rid))
        try:
            resp = _run_generate(req, trace, cancel_token=token)
            response = resp
            bus.emit(StreamEvent(phase="result", title="生成完成", out=resp.model_dump(mode="json"), rid=trace.rid))
        except GenerationCancelled:
            # 用户取消：独立事件，不伪装成 error（前端不该显示「失败/重试」）。
            status, error = "cancelled", "用户请求停止生成"
            bus.emit(StreamEvent(phase="cancelled", title="生成已取消",
                                 out={"rid": rid, "message": "生成已按用户请求停止，未写入会话历史"},
                                 rid=trace.rid))
        except HTTPException as exc:
            # _run_generate 已把故障转成 HTTPException，结构化信号在 headers 里。
            # 还原出来，让 SSE error 事件与 /generate 的响应口径一致。
            status, error = "error", f"{type(exc).__name__}: {exc.detail}"
            headers = exc.headers or {}
            bus.emit(StreamEvent(phase="error", title="请求错误", out={
                "status_code": exc.status_code, "http_status": exc.status_code,
                "detail": exc.detail,
                "code": headers.get("X-Error-Code", "request_error"),
                "message": str(exc.detail),
                "retryable": headers.get("X-Retryable", "false").lower() == "true",
            }, rid=trace.rid))
        except Exception as exc:
            # 12.3：SSE 故障也走同一套分类，前端拿到 code/retryable 决定提示与重试
            status, error = "error", f"{type(exc).__name__}: {exc}"
            err = error_response(exc, rid=trace.rid)
            bus.emit(StreamEvent(phase="error", title="生成失败", out=err.model_dump(mode="json"), rid=trace.rid))
        finally:
            _current_collector.reset(ctx_token)
            # 取消/失败/成功都落 trace，rid 与 SSE 事件一致，可直接按 rid 查。
            try:
                finalize_trace(
                    collector, req, status=status, error=error,
                    response=response.model_dump(mode="json") if response else None,
                )
            except Exception:  # noqa: BLE001
                logger.exception("[trace] 落盘失败（不影响本次生成）")
            # 先注销令牌（此后 /cancel 返 404，语义正确：请求已结束），
            # 再关流。顺序反了会出现「流已结束但仍可取消」的幽灵窗口。
            cancel_registry.unregister(rid)
            bus.close()

    threading.Thread(target=produce, daemon=True).start()

    def event_gen():
        try:
            for event in bus.events():
                yield event.to_sse()
        except GeneratorExit:
            # 客户端关页面/断网 → Starlette 关闭生成器，触发 GeneratorExit。
            # 主动取消后台生成，避免用户走了模型还在烧钱、还在写会话历史。
            token.cancel()
            raise

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # 禁 Nginx 缓冲，保证实时到达
            "Connection": "keep-alive",
        },
    )


class CancelRequest(BaseModel):
    rid: str = Field(..., description="SSE 事件里的 rid（start/step/result/cancelled 均携带）")


class CancelResponse(BaseModel):
    rid: str
    cancelled: bool = Field(..., description="本次调用是否首次触发取消（重复调用为 false）")
    message: str = Field(..., description="面向前端的中文提示")


@app.post(
    "/cancel", response_model=CancelResponse, tags=["取消"],
    summary="停止正在进行的流式生成",
    description=(
        "按 `/generate/stream` 事件中的 `rid` 触发协作式取消。\n\n"
        "**语义**：后台线程在下一个检查点（每轮 LLM 调用前、工具执行前、"
        "质量回炉前、重试前）抛 `GenerationCancelled`，SSE 推 `cancelled` 事件后收尾。"
        "**不会**写会话历史、不会创建草稿、不算失败（不是 error 事件）。\n\n"
        "**边界**：这是一次网络往返内的协作式信号，不能抢占正在进行的单次模型 HTTP 调用；"
        "两次检查点之间（一次模型调用内部）无法中断。重复取消幂等，"
        "生成已结束时 rid 从注册表注销，再调用返回 404。"
    ),
    responses={
        200: {"description": "取消信号已送达"},
        404: {"description": "rid 不存在或生成已结束"},
    },
)
def cancel_generation(req: CancelRequest) -> CancelResponse:
    """按 rid 找到流式生成的令牌并触发取消。"""
    token = cancel_registry.get(req.rid)
    if token is None:
        raise HTTPException(
            status_code=404,
            detail=f"生成请求不存在或已结束：{req.rid}",
        )
    first = token.cancel()   # 幂等：重复调用返回 False，但仍算成功响应
    return CancelResponse(
        rid=req.rid,
        cancelled=first,
        message="已请求停止生成，将在下一个检查点生效" if first else "该请求此前已取消",
    )


class ConfirmRequest(BaseModel):
    draft_id: str = Field(..., description="待确认草稿 ID（来自 /generate 响应的 draft_id）")
    action: DraftAction = Field(
        ..., description="approve=原样定稿 / reject=丢弃 / edit=按 edited_suite 定稿"
    )
    edited_suite: TestSuite | None = Field(
        default=None, description="action=edit 时必填：人工修改后的用例集"
    )
    note: str = Field(default="", description="确认备注，写入草稿记录")


class ConfirmResponse(BaseModel):
    draft_id: str
    status: DraftStatus
    session_id: str | None = None
    suite: TestSuite | None = Field(
        default=None, description="定稿用例集；reject 时为 None"
    )
    change_events: int = Field(
        default=0, description="本次定稿写入会话历史的变更事件数"
    )


class DraftBrief(BaseModel):
    draft_id: str
    session_id: str | None
    status: DraftStatus
    high_risk_ids: list[str]
    created_at: str
    decided_at: str | None


class DraftListResponse(BaseModel):
    session_id: str
    drafts: list[DraftBrief]
    total: int


@app.post(
    "/confirm", response_model=ConfirmResponse, tags=["人工确认"],
    summary="确认草稿（定稿 / 驳回 / 改后通过）",
    description=(
        "对 `/generate`（`need_confirmation=true`）产出的草稿拍板。**纯状态流转，不调 LLM**。\n\n"
        "- `approve`：草稿原样定稿；`edit`：按 `edited_suite` 定稿；`reject`：丢弃，不动会话。\n"
        "- 定稿时以草稿创建时的会话用例集为基准做 diff，把 add/delete/update 事件写回会话历史。\n"
        "- 草稿终态不可再改，重复确认返回 409。\n\n"
        "**错误码**：404 草稿不存在 / 400 edit 缺 `edited_suite` / 409 已定稿或非法流转。"
    ),
    responses={
        200: {"description": "确认成功，返回定稿结果与写入的事件数"},
        400: {"description": "action=edit 但未提供 edited_suite"},
        404: {"description": "草稿不存在"},
        409: {"description": "草稿已定稿，不可重复确认"},
    },
)
def confirm(req: ConfirmRequest):
    """人工确认（11.3）：把草稿定稿或驳回。纯状态流转，不调 LLM。

    approve/edit 定稿后写回会话历史（以草稿创建时的会话当前用例集为基准做 diff）；
    reject 只把草稿标记为 rejected，不改动会话。重复确认返回 409。
    """
    draft = draft_store.get(req.draft_id)
    if draft is None:
        raise HTTPException(status_code=404, detail=f"草稿不存在：{req.draft_id}")
    # 参数错误（400）与状态冲突（409）分开：edit 没带用例集是请求缺参数，
    # 不是「重复确认」这类状态冲突。状态机层仍保留同名校验作兜底。
    if req.action == DraftAction.EDIT and req.edited_suite is None:
        raise HTTPException(status_code=400, detail="改后通过（edit）必须提供 edited_suite")

    try:
        done = draft_store.decide(
            req.draft_id, req.action, edited_suite=req.edited_suite, note=req.note,
        )
    except DraftConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    event_count = 0
    if done.status == DraftStatus.APPROVED and done.final_suite is not None:
        sid = done.session_id
        if sid:
            previous = session_store.get(sid)
            events = diff_suites(
                previous, done.final_suite,
                requirement=done.requirement,
            )
            try:
                session_store.append_events(sid, done.final_suite, events)
                event_count = len(events)
            except Exception as exc:
                logger.warning("[confirm] 定稿写回失败：%s: %s", type(exc).__name__, exc)

    return ConfirmResponse(
        draft_id=done.draft_id, status=done.status, session_id=done.session_id,
        suite=done.final_suite, change_events=event_count,
    )


@app.get(
    "/drafts/{session_id}", response_model=DraftListResponse, tags=["人工确认"],
    summary="查询会话的草稿列表",
    description="返回该会话所有草稿的摘要（ID/状态/高风险用例/时间）。纯数据查询，不调 LLM。",
)
def list_drafts(session_id: str):
    """查询某会话的草稿列表（11.3）。纯数据查询，用于前端展示待确认项。"""
    drafts = draft_store.list_by_session(session_id)
    return DraftListResponse(
        session_id=session_id,
        drafts=[
            DraftBrief(
                draft_id=d.draft_id, session_id=d.session_id, status=d.status,
                high_risk_ids=d.high_risk_ids, created_at=d.created_at,
                decided_at=d.decided_at,
            )
            for d in drafts
        ],
        total=len(drafts),
    )


@app.get(
    "/sessions/{session_id}/history", response_model=HistoryResponse, tags=["会话"],
    summary="查询会话变更历史",
    description=(
        "返回该会话的确定性变更事件（add/delete/update/restore，含 before/after），"
        "按 seq 升序。可用 `since`/`until` 传 ISO 8601 时间戳过滤（字典序即时间序）。"
        "纯数据查询，不调 LLM。"
    ),
)
def session_history(
    session_id: str,
    since: str | None = None,
    until: str | None = None,
):
    """查询会话变更历史。纯数据查询，不调 LLM，结果可断言。

    since/until 用 ISO 8601 时间戳（如 2026-12-03T00:00:00+08:00），
    ISO 格式字典序即时间序，直接字符串比较即可。
    """
    events = session_store.get_history(session_id, since=since, until=until)
    return HistoryResponse(session_id=session_id, events=events, total=len(events))


@app.get(
    "/traces/{rid}", tags=["健康"],
    summary="查询单次生成的完整 trace（16.1）",
    description=(
        "按 SSE 事件或错误响应里的 `rid` 取一次生成的完整链路：模型、token、"
        "每次 LLM 调用耗时、工具链、质量评分、状态与 Langfuse 上报结果。\n\n"
        "**数据来源**：本地 `logs/traces/<rid>.json`；未命中返回 404。"
        "普通 `/generate` 的 rid 在 X-Request-Id 响应头，SSE 在 start 事件里。"
    ),
    responses={200: {"description": "完整 trace JSON"}, 404: {"description": "rid 不存在"}},
)
def get_trace(rid: str):
    record = _trace_store().get(rid)
    if record is None:
        raise HTTPException(status_code=404, detail=f"trace 不存在：{rid}")
    return record


@app.get(
    "/traces", tags=["健康"],
    summary="列出最近 trace（16.1）",
    description="按落盘时间倒序返回最近 N 条 trace 摘要（不含 tool_calls 明细）。",
)
def list_traces(limit: int = 20):
    store = _trace_store()
    records = store.list(limit=limit)
    return {
        "total": len(records),
        "traces": [
            {
                "rid": r.get("rid"), "status": r.get("status"),
                "model": r.get("model"), "elapsed_sec": r.get("elapsed_sec"),
                "score": r.get("score"), "started_at": r.get("started_at"),
                "langfuse": r.get("langfuse"),
            }
            for r in records
        ],
    }
