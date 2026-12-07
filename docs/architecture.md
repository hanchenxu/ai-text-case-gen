# 架构说明

## 分层

| 层 | 模块 | 职责 |
| --- | --- | --- |
| 接入 | `web/`、`scripts/` | React + TS + antd 前端；语料灌入与 canary 脚本 |
| API | `app/main.py` | 生成、流式、取消、确认、会话查询、trace 查询 |
| 横切 | `stream.py`、`cancel.py`、`errors.py`、`fallback.py`、`confirm.py`、`memory.py` | 事件总线、协作式取消、错误分类、重试降级、草稿、会话记忆 |
| 生成引擎 | `generate.py`、`agent/react.py`、`agent/score.py`、`agent/structured.py`、`agent/guard.py`、`changes.py` | 质量图、ReAct 图、五维评分、结构化、护栏、变更 diff |
| 工具与数据 | `tools/`、`rag/` | 三个业务工具 + 共享检索计分/鲁棒性；RAG 五段管线 |
| 可观测与评测 | `tracing.py`、`eval/` | 结构化 trace、Langfuse 上报、评测闭环 |

## 一次生成的执行顺序

1. 请求进入 `/generate` 或 `/generate/stream`，解析 `session_id` / `previous_suite`。
2. 入口护栏：空需求、过短需求、越权需求直接返回确定性降级 suite，零 LLM 调用。
3. 进入**质量图**的 `generate` 节点——注意这是「生成」动作，不是「评分」动作。
4. `generate` 内部跑 **ReAct 图**：`call_model ↔ execute_tools` 循环，模型自主选工具（最多 6 步）。
5. 出口护栏 + 结构化：模型拒答/追问则跳过结构化；否则 `structured.py` 转 TestSuite JSON。
6. 与上一轮用例合并，`changes.py` 生成增删改事件。
7. 进入质量图的 `score` 节点：五维确定性评分。
8. 不达标则通过条件边带 feedback 回到 `generate` 重生成，受 `max_retries` 限制。
9. 若含 P0 用例且开启确认，存草稿不写历史，等 `/confirm` 定稿或驳回。
10. 写回会话记忆 + trace 落盘（成功/失败/取消都落），可选上报 Langfuse。

## 两张状态图为什么分开

ReAct 图只产出自由文本，逐条查重和边界自洽检测不可靠；评分必须基于结构化后的 `TestSuite`。
所以 `generate` 负责生成（复用原生成链路），`score` 负责判断，两者用 LangGraph 条件边连接成回炉环。
ReAct 图本身保留手写版 `ReActAgentLegacy` 供对照与回滚，对外契约与图版完全一致。

## 取消与降级

**取消是协作式的**：`POST /cancel` 只设置 `Event`，生成线程跑到下一个检查点才抛 `GenerationCancelled`。
检查点共 8 处，分布在 `fallback.py`（重试前/降级前/恢复分支）、`generate.py`（护栏后/结构化前/每轮回炉前）、
`react.py`（每轮 LLM 前/工具执行前）。取消不写会话历史、不建草稿、不伪装成 error，SSE 推独立 `cancelled` 事件。

**降级有四类出口**：

1. 确定性恢复：识别「加回来」意图，从 history 取回，零 LLM。
2. 入口降级：护栏判定空/越权需求，返回带 kind/reason 的 suite。
3. 重试后降级：可恢复故障（429/504/502/非法 JSON）重试一轮仍失败，落到简单 prompt 直答。
4. 出口降级：模型拒答/追问/空答案，跳过结构化。

配置/鉴权/参数类故障不重试，直接转成 HTTP 错误 + `code` + `retryable` 标志。
`GenerationCancelled` 在 `fallback.py` 单独捕获并原样抛出，不重试、不降级、不算 5xx。
