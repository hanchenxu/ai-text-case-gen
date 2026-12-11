# 测试用例生成 Agent（ai-text-case-gen）

从一段 PRD / 需求文本自动生成**结构化测试用例**的智能体。Agent 会自主检索历史用例、历史缺陷与接口文档，输出带优先级、步骤与预期结果的 JSON，供人工审阅后落库。

## 能力一览

- **自主检索**：基于 Function Calling 的 ReAct 循环，由模型自己决定查历史用例、接口文档还是历史缺陷（最多 6 步，防失控）。
- **生产级 RAG**：切分 → 向量化 → Chroma → BM25 混合 RRF → rerank 精排；失败自动降级为关键词检索。
- **质量闭环**：生成后用五维确定性评分（覆盖 / 优先级 / 归一化去重 / 边界自洽 / 占位符残留），低分带反馈回炉重生成。
- **人工确认**：含 P0 用例时先出草稿，用户 approve / edit / reject 后才写回会话历史。
- **流式输出**：`POST /generate/stream` 推过程事件（start / step / result / error / ping），15 秒心跳，支持协作式取消与断连自动停止。
- **会话记忆与变更历史**：按 `session_id` 找回上一轮用例，记录增删改事件，支持「删除后恢复」。
- **可观测与评测**：结构化 trace 落本地 + 可选上报 Langfuse；50 条评测集 + LLM-as-judge + 校准 + 逐条回归对比。

## 容器化部署（推荐）

```bash
cp .env.example .env && vi .env       # 填模型与 embedding 凭据
htpasswd -bc deploy/.htpasswd tcgen '你的密码'
docker compose up -d --build
curl http://127.0.0.1:8080/health
```

浏览器访问 `http://127.0.0.1:8080`。镜像使用精简依赖（移除未使用的本地模型生态），
密钥经 `env_file` 注入、数据走命名卷，完整说明见 [`docs/container-deployment.md`](docs/container-deployment.md)。

## 本地开发

```bash
# 1. 环境
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. 配置（复制模板后填入你自己的 key）
cp .env.example .env
# 编辑 .env：OPENAI_API_KEY / OPENAI_BASE_URL / MODEL_NAME
# 若用 RAG，还需 SILICONFLOW_API_KEY

# 3. 灌入检索语料（首次）
python scripts/ingest_chroma.py ingest

# 4. 起服务
uvicorn app.main:app --reload
curl http://127.0.0.1:8000/health   # {"status":"ok"}
```

前端：

```bash
cd web
npm install
npm run dev        # 默认 http://localhost:5173
```

## 一次生成

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"requirement":"智能灯亮度 1-100%，测试边界","session_id":"demo-01"}'
```

响应含 `cases`、`score`、`score_details`、`quality_attempts` 与 `rid`。拿 `rid` 可以：

```bash
curl http://127.0.0.1:8000/traces/<rid>              # 完整 trace
curl http://127.0.0.1:8000/sessions/demo-01/history  # 变更历史
```

流式与取消：

```bash
curl -N -X POST http://127.0.0.1:8000/generate/stream \
  -H 'Content-Type: application/json' \
  -d '{"requirement":"智能灯亮度 1-100%，测试边界","session_id":"demo-02"}'
# 从任一事件里拿到 rid 后：
curl -X POST http://127.0.0.1:8000/cancel -H 'Content-Type: application/json' -d '{"rid":"<rid>"}'
```

## 目录结构

| 路径 | 用途 |
| --- | --- |
| `app/main.py` | FastAPI 入口与全部端点（生成、流式、取消、确认、查询、trace） |
| `app/generate.py` | 共享生成链路与质量图（generate ↔ score 回炉） |
| `app/agent/` | ReAct 图（`react.py`）、确定性评分（`score.py`）、结构化（`structured.py`）、护栏（`guard.py`）、确认状态机（`confirm.py`）、推理链日志（`trace_logger.py`） |
| `app/rag/` | 切分、Chroma 灌入、混合检索、rerank、生产检索管线 |
| `app/tools/` | 三个业务工具与共享的检索计分 / 鲁棒性层 |
| `app/stream.py` / `cancel.py` / `errors.py` / `fallback.py` | 事件总线、协作式取消、故障分类、重试降级 |
| `app/memory.py` / `changes.py` / `tracing.py` | 会话记忆、变更历史、结构化 trace 与 Langfuse 上报 |
| `web/` | React + TypeScript + antd 前端（SSE 进度 / 编辑 / 确认 / 导出 / 取消） |
| `eval/` | 50 条评测集、LLM-as-judge、校准与一键回归脚本 |
| `scripts/` | 语料灌入、Langfuse canary 两个运维脚本 |
| `deploy/` | 容器网关配置与入口脚本、nginx / systemd / 生产环境变量模板 |
| `Dockerfile` / `compose.yaml` / `.dockerignore` | 多阶段镜像与单机容器编排 |
| `requirements.runtime.txt` | 容器用精简依赖清单 |

## 配置

| 变量 | 用途 | 默认 |
| --- | --- | --- |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `MODEL_NAME` | 兼容 OpenAI 协议的模型服务（已验证 glm-4-flash） | 必填 |
| `SILICONFLOW_API_KEY` | embedding 与 rerank（硅基流动） | 用 RAG 时必填 |
| `CORS_ALLOW_ORIGINS` | 前端跨域来源 | `http://localhost:5173,http://127.0.0.1:5173` |
| `LANGFUSE_BASE_URL` / `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | Langfuse v4 OTLP 上报 | 留空则只落本地 |
| `LANGFUSE_ENABLED` | 显式关闭上报 | 密钥齐全时默认开启 |

> `LANGFUSE_HOST` 也可作为 `BASE_URL` 的别名。密钥为空或显式 `LANGFUSE_ENABLED=false` 时，生成链路完全不受影响。

## 评测

```bash
# 50 条全量回归（真实生成 + live judge + 校准 + 版本快照 + 对比）
python eval/regression.py --version v2 --mode live --judge-mode live --baseline v1

# 只有生成结果时，重算 judge
python eval/judge_llm.py --rescore

# 校准（需评审锚点文件）
python eval/calibrate_judge.py --scores eval/review_anchors.json
```

评测集分布：normal 20 / boundary 14 / ambiguity 8 / adversarial 8，每条带 `expected_case_points`。judge 用 5 维 rubric，总分由确定性公式给出，模型维度只作解释。回归脚本会逐条对比分数，避免「改好一个坏三个」被均值稀释。

## 部署

见 [`deploy/`](deploy/)：nginx 反向代理 + Basic Auth、systemd 单元、生产环境变量模板。内网试生产建议同源托管前端与 API，并关闭 CORS 放行。

## 文档

- [`docs/architecture.md`](docs/architecture.md) — 分层架构与两张状态图
- [`docs/api.md`](docs/api.md) — HTTP 接口契约与错误码
- [`docs/deployment.md`](docs/deployment.md) — 内网试生产部署步骤
- [`docs/evaluation.md`](docs/evaluation.md) — 评测集、judge rubric 与回归方法
- [`docs/observability.md`](docs/observability.md) — trace 结构与 Langfuse 接入

## 已知边界

- 自动召回率只是代理指标，措辞不同会漏匹配；语义质量以 judge + 人工校准为准。
- 去重与边界自洽当前是**在线检测 + 低分标记 + 重试反馈**，不擅自改写用例内容。
- LLM 的 messages 与回复会截断到 4000 字符后写入 trace；涉密需求请先脱敏或选自托管。
- 工具 span 的耗时按相邻 LLM 间隙推算，不是工具真实执行时间；精确耗时需在工具层单独埋点。
