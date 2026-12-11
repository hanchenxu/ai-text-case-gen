# 内网试生产部署

以下是最省事的单机方案：同源托管前端与 API，nginx 做反向代理 + Basic Auth，systemd 管进程。

## 1. 准备目录

```bash
sudo useradd -r -s /usr/sbin/nologin tcgen
sudo mkdir -p /opt/ai-text-case-gen
sudo cp -r <项目目录>/. /opt/ai-text-case-gen/
sudo chown -R tcgen:tcgen /opt/ai-text-case-gen
```

## 2. Python 环境

```bash
sudo -u tcgen python3.13 -m venv /opt/ai-text-case-gen/.venv
sudo -u tcgen /opt/ai-text-case-gen/.venv/bin/pip install -r /opt/ai-text-case-gen/requirements.txt
```

## 3. 配置

```bash
sudo -u tcgen cp /opt/ai-text-case-gen/deploy/env.prod.example /opt/ai-text-case-gen/.env
sudo -u tcgen chmod 600 /opt/ai-text-case-gen/.env
sudo -u tcgen vi /opt/ai-text-case-gen/.env
```

必填：`OPENAI_API_KEY` / `OPENAI_BASE_URL` / `MODEL_NAME`，用 RAG 还需 `SILICONFLOW_API_KEY`。
`.env` 已在 `.gitignore` 中，不要提交到仓库。systemd 的 `EnvironmentFile` 与本文件二选一即可。

## 4. 前端构建

```bash
cd /opt/ai-text-case-gen/web
sudo -u tcgen npm install
sudo -u tcgen npm run build      # 产出 web/dist/
```

同源部署时不需要配 `CORS_ALLOW_ORIGINS`；若前端单独域名访问，改成前端域名。

## 5. systemd

```bash
sudo cp deploy/tcgen.service.example /etc/systemd/system/tcgen.service
sudo systemctl daemon-reload
sudo systemctl enable --now tcgen
sudo systemctl status tcgen
```

## 6. nginx

```bash
sudo cp deploy/nginx.conf.example /etc/nginx/sites-available/tcgen
sudo ln -s /etc/nginx/sites-available/tcgen /etc/nginx/sites-enabled/
sudo htpasswd -c /etc/nginx/.htpasswd <用户名>
sudo nginx -t && sudo systemctl reload nginx
```

## 7. 验证

```bash
curl -u <用户名> http://<内网地址>/health      # {"status":"ok"}
curl -u <用户名> http://<内网地址>/docs        # OpenAPI 文档
```

在前端页面跑一次生成 → 确认 → 导出，再查 `/traces/{rid}` 确认 trace 落盘。

## 上线前置条件

- 模型服务与 embedding/rerank 服务的额度与限流策略已确认。
- 语料已灌入 Chroma（`python scripts/ingest_chroma.py ingest`）。
- 日志目录 `logs/` 可写，且有清理策略（trace 文件按 rid 落盘）。
- 若上报 Langfuse，确认区域 host 与 key 匹配；涉密需求先脱敏或选自托管。
- Basic Auth 仅作内网最小保护；对外暴露需接公司统一认证。
