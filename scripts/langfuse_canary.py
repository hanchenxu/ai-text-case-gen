"""17.2 Langfuse 真实接入 canary 验证。

用法（拿到 key 配好 .env 后）：
  .venv/bin/python scripts/langfuse_canary.py

做两件事：
1. 发一条带唯一 tag 的 canary trace（root span + generation + tool span + score），
   走与生产完全相同的 LangfusePublisher。
2. 用 Langfuse Observations API v2 / Scores API v3 回读，验证 span 层级、usage、score 都到位。
   注意：v1 的 /api/public/observations 与 /api/public/scores 已被 Cloud 于 2026-11-16 移除。

不通过时返回非零退出码，逐条打印失败原因。不依赖 langfuse SDK。
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from app.tracing import LangfusePublisher  # noqa: E402


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _auth() -> str:
    token = base64.b64encode(
        f"{os.getenv('LANGFUSE_PUBLIC_KEY', '')}:{os.getenv('LANGFUSE_SECRET_KEY', '')}".encode()
    ).decode("ascii")
    return f"Basic {token}"


def _get(path: str) -> dict:
    host = (
        os.getenv("LANGFUSE_HOST")
        or os.getenv("LANGFUSE_BASE_URL")
        or "https://cloud.langfuse.com"
    ).rstrip("/")
    request = Request(f"{host}{path}", headers={"Authorization": _auth()})
    with urlopen(request, timeout=10) as response:
        return json.loads(response.read())


def main() -> int:
    pub = LangfusePublisher()
    ready = pub.readiness()
    print("[1/3] 配置检查:", ready)
    if not ready["ready"]:
        print("✗ 未就绪：请先在 .env 配好 LANGFUSE_ENABLED / PUBLIC_KEY / SECRET_KEY")
        return 1

    canary = f"tcgen-canary-{uuid.uuid4().hex[:8]}"
    rid = f"canary-{uuid.uuid4().hex[:8]}"
    stamp = _now()
    record = {
        "trace_id": uuid.uuid4().hex,
        "rid": rid,
        "status": "ok",
        "error": None,
        "started_at": stamp,
        "finished_at": stamp,
        "elapsed_sec": 0.5,
        "request": {"requirement": "canary: 验证智能灯亮度边界", "session_id": canary},
        "model": "canary-model",
        "score": 0.95,
        "score_details": {"canary": True},
        "degraded": False,
        "needs_confirmation": False,
        "llm_calls": [{
            "index": 1, "phase": "react", "phase_level": "inferred",
            "model": "canary-model", "prompt_tokens": 11, "completion_tokens": 7,
            "total_tokens": 18, "usage_available": True, "latency_sec": 0.4,
            "error": None, "at": stamp,
        }],
        "tool_calls": [{
            "step": 1, "name": "canary_tool",
            "arguments": '{"q":"canary"}', "observation": "[ok]",
        }],
    }

    print("[2/3] 上报 canary:", canary)
    result = pub.publish(record)
    print("   ", json.dumps(result, ensure_ascii=False))
    if not result.get("sent"):
        print("✗ 上报失败：", result.get("trace_error") or result.get("reason"))
        return 1

    print("[3/3] 等待异步处理并回读（最多 60 秒）...")
    observations: list[dict] = []
    for attempt in range(20):
        time.sleep(3)
        try:
            data = _get(
                f"/api/public/v2/observations?traceId={record['trace_id']}"
                "&limit=50&fields=core,basic,usage"
            )
            observations = data.get("data", [])
        except (HTTPError, URLError, ValueError) as exc:
            print(f"    第 {attempt + 1} 次回读失败：{type(exc).__name__}: {exc}")
            continue
        if observations:
            break
    if not observations:
        print("✗ 回读不到 observation：可能是区域 host 不对，或事件还在处理中")
        return 1

    names = [o.get("name") for o in observations]
    types = [o.get("type") for o in observations]
    print("     observations:", names, types)

    failures: list[str] = []
    if "testcase-generate" not in names:
        failures.append("缺少 root observation")
    if not any(n and n.startswith("llm:") for n in names):
        failures.append("缺少 generation observation")
    if not any(n and n.startswith("tool:") for n in names):
        failures.append("缺少 tool observation")
    generations = [o for o in observations if o.get("type") == "GENERATION"]
    if not generations:
        failures.append("LLM span 未识别为 GENERATION")
    elif generations[0].get("totalUsage") != 18:
        # v2 用 totalUsage / inputUsage / outputUsage，不再是 v1 的 usage.total
        failures.append(f"token usage 不对：{generations[0].get('totalUsage')}")

    try:
        scores = _get(f"/api/public/v3/scores?traceId={record['trace_id']}&limit=10").get("data", [])
        if not any(float(s.get("value", 0)) == 0.95 for s in scores):
            failures.append("quality_score 未回读到 0.95")
    except (HTTPError, URLError, ValueError) as exc:
        failures.append(f"score 回读失败：{type(exc).__name__}: {exc}")

    if failures:
        print("✗ 验证失败：")
        for f in failures:
            print("  -", f)
        return 1

    print("✓ canary 全部通过：trace 层级、generation、tool span、token usage、score 均正确")
    print(f"  在 Langfuse UI 搜索：{canary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
