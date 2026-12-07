# 可观测性

## 本地 trace

每次生成（成功 / 失败 / 取消）都会落一份 `logs/traces/<rid>.json`，内容含：

- `record`：需求原文、状态、评分、降级标记
- `llm_calls`：每次模型调用的阶段、模型、token 用量、耗时、错误，以及截断到 4000 字符的 messages / 回复
- `tool_calls`：工具名、参数、返回结果、步骤号
- `langfuse`：上报状态与 span 数

查询：`GET /traces/{rid}` 或 `GET /traces`。

## Langfuse 上报

`app/tracing.py` 用 OTLP/HTTP 上报到 Langfuse v4：

| 配置项 | 说明 | 默认 |
| --- | --- | --- |
| `LANGFUSE_BASE_URL`（或 `LANGFUSE_HOST`） | 按注册区域选择 | `https://cloud.langfuse.com` |
| `LANGFUSE_PUBLIC_KEY` | `pk-lf-...` | 空 |
| `LANGFUSE_SECRET_KEY` | `sk-lf-...` | 空 |
| `LANGFUSE_ENABLED` | 显式关闭上报 | 密钥齐全时默认开启 |
| `LANGFUSE_ENVIRONMENT` | 映射到 `langfuse.environment` | `development` |

v4 走 `/api/public/otel/v1/traces` + header `x-langfuse-ingestion-version: 4`；score 走 `/api/public/scores`。
旧版 `/api/public/ingestion`、`/api/public/observations`、`/api/public/scores`（读）已下线，
回读用 v2 observations / v3 scores。

## span 结构

一次生成产生 9 个 span：1 个 root CHAIN + 5 个 GENERATION + 3 个 TOOL。
trace 级属性（session / rid / status / environment）传播到每个 span，便于按 session 过滤。

- **root**：需求原文、状态评分摘要
- **GENERATION**：model、token 双写（`gen_ai.usage.*` 与 `langfuse.observation.usage_details`）、耗时、截断后的 input/output
- **TOOL**：工具参数与结果

SDK 消息对象在序列化前先递归转成带 `role` 字段的标准 dict，避免 Langfuse Messages 视图把 assistant 消息错认成 User。

## canary

```bash
python scripts/langfuse_canary.py
```

发一条带唯一 tag 的 canary trace，上报后用 v2/v3 接口回读，验证 span 层级、generation、tool、
token usage 与 score 是否都到位。脚本会打印可搜索的 tag。

## 已知边界

- LLM 的 messages 与回复（含工具回灌内容）截断到 4000 字符后上报；涉密需求先脱敏或选自托管。
- 工具 span 的 start/end 按相邻 LLM 间隙推算，能看到顺序和近似耗时，但不是工具真实执行时间。
- 模型名落在 metadata 的 `attributes.langfuse.observation.model.name`，Langfuse 原生 Model 列可能为空。
