# API 契约

基础地址 `http://127.0.0.1:8000`。交互式文档在 `/docs`，机器可读契约在 `/openapi.json`。

## 端点

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/health` | 健康检查，返回 `{"status":"ok"}` |
| POST | `/generate` | 同步生成用例 |
| POST | `/generate/stream` | SSE 流式生成，推过程事件 |
| POST | `/cancel` | 按 rid 取消流式生成 |
| POST | `/confirm` | 草稿定稿 / 编辑 / 驳回 |
| GET | `/drafts/{session_id}` | 查某会话的待确认草稿 |
| GET | `/sessions/{session_id}/history` | 查会话变更历史（支持 `since` / `until`） |
| GET | `/traces/{rid}` | 查单次生成的完整 trace |
| GET | `/traces` | 列最近 trace |

## 生成请求

```json
{
  "requirement": "智能灯亮度 1-100%，测试边界",
  "session_id": "demo-01",
  "previous_suite": null,
  "need_confirmation": false,
  "temperature": 0.2,
  "fallback": false
}
```

- `session_id`：带同一个 ID 重发即可恢复上一轮用例集，无需客户端搬整坨 suite。
- `previous_suite`：显式传入时优先于 `session_id` 查出的记忆（兼容旧调用方）。
- `need_confirmation`：开启后若草稿含 P0 用例，暂停定稿、返回 `draft_id`。
- `fallback`：开启故障兜底包装，默认关闭（评测口径不变）。

## 生成响应

```json
{
  "rid": "4f0c523c",
  "status": "ok",
  "cases": [],
  "score": 0.95,
  "score_details": {},
  "quality_attempts": 0,
  "degraded": false,
  "draft_id": null,
  "elapsed_sec": 56.6
}
```

`score` 为五维确定性评分，`quality_attempts` 为回炉次数，`degraded=true` 表示走了降级路径。

## SSE 事件

`POST /generate/stream` 返回 `text/event-stream`，帧格式：

```
event: start
data: {"rid":"...","phase":"start"}

event: step
data: {"rid":"...","phase":"step","payload":{...}}
```

事件类型：

| 事件 | 含义 |
| --- | --- |
| `start` | 生成开始，携带 rid（同时作为取消凭据） |
| `step` | 过程进度（工具调用、评分、回炉等） |
| `result` | 生成完成，携带完整结果 |
| `error` | 故障，携带 `code` 与 `retryable` |
| `cancelled` | 用户取消，非错误，前端不应显示「失败/重试」 |
| `ping` | 15 秒心跳，保持连接 |

> 前端用 `fetch + ReadableStream` 手解析 SSE——`EventSource` 不支持 POST。业务体在 `data.out` 层级。

## 错误分类

| 类别 | HTTP | `retryable` | 处理 |
| --- | --- | --- | --- |
| 限流 | 429 | true | 重试一轮；仍失败则降级 |
| 超时 | 504 | true | 同上 |
| 上游错误 | 502 | true | 同上 |
| 非法 JSON | 502 | true | 结构化重试；仍失败则降级 |
| 鉴权失败 | 401 / 403 | false | 直接报错 |
| 参数非法 | 400 | false | 直接报错 |
| 配置缺失 | 500 | false | 直接报错 |
| 用户取消 | 499 | false | 独立 `cancelled` 事件，不算故障 |

错误响应统一结构：

```json
{"code": "rate_limited", "message": "模型服务限流，请稍后重试", "retryable": true}
```
