# 容器化部署

单机企业级部署形态：Nginx 网关 + FastAPI 服务，密钥与数据完全隔离于镜像之外。

## 架构

```
浏览器 ──HTTP(8080)──> gateway (nginx:alpine)
                          ├─ 静态前端 /usr/share/nginx/html
                          ├─ Basic Auth + 限流
                          └─ /api/* ──> api (python:3.13-slim, 单 worker)
                                          ├─ 命名卷：chroma / sessions / drafts / logs
                                          └─ 外部：LLM / embedding / Langfuse
```

**为什么单 worker 单副本**：会话、草稿、取消令牌都是进程内内存 + 原子落盘的单例。
多进程或多副本会导致状态不一致。扩容前需先把这三者迁移到共享存储（Redis/DB）。

## 前置条件

- Docker 29+ 与 Docker Compose v2.40+
- 可用的模型服务与 embedding 服务凭据
- 端口 8080 未被占用（只绑定 127.0.0.1，不对局域网暴露）

## 首次部署

1. 配置环境变量：
   ```bash
   cp .env.example .env
   vi .env
   ```
   至少填写 `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`MODEL_NAME`、`SILICONFLOW_API_KEY`。
   需要可观测时再填 `LANGFUSE_*` 三个变量。

2. 配置网关密码（不会进镜像）：
   ```bash
   htpasswd -bc deploy/.htpasswd tcgen '你的密码'
   ```

3. 构建并启动：
   ```bash
   docker compose up -d --build
   ```

4. 验证：
   ```bash
   docker compose ps
   curl http://127.0.0.1:8080/health
   ```
   浏览器打开 `http://127.0.0.1:8080`，输入第 2 步设置的用户名密码。

## 数据持久化

四个命名卷保存运行时状态，`docker compose down` 不会删除：

| 卷 | 内容 |
| --- | --- |
| `tcgen-chroma` | Chroma 向量库（首次启动自动灌入 `data/chunks`） |
| `tcgen-sessions` | 会话历史 |
| `tcgen-drafts` | 待确认草稿 |
| `tcgen-logs` | API 日志与 trace |

首次启动时若向量库为空，入口脚本会尝试灌入基线语料；失败则降级为关键词检索，
不阻断服务。手动重试：
```bash
docker compose exec api python scripts/ingest_chroma.py ingest
```

彻底重置（**会清空所有历史数据**）：
```bash
docker compose down -v
```

## 密钥隔离

- `.env` 通过 `env_file` 注入容器环境变量，`.dockerignore` 与 `.gitignore` 双重排除。
- `deploy/.htpasswd` 以只读卷挂载到网关，不进镜像也不进 git。
- 镜像内只有代码与静态资源，没有任何凭据。

## 运维

```bash
docker compose logs -f api          # 查看 API 日志
docker compose logs -f gateway      # 查看网关日志
docker compose restart api          # 重启服务（数据不丢）
docker compose down                 # 停止但不删数据
docker compose up -d --build        # 重新构建并启动
```

健康检查：网关与 API 都配置了 `HEALTHCHECK`，API 未就绪时网关不会启动。

## 已知边界

- 单 worker 单副本，不适合多实例负载均衡。
- Basic Auth 适合内网试用；对外暴露应换成企业 SSO 或反向代理认证。
- `LANGFUSE_ENVIRONMENT` 固定为 `production`，与本地开发的 `development` 区分。
