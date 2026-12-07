"""API 调用链路日志（9.3 可观测性补充）。

设计：
- 每个请求一个 RequestLogger，带 8 位 request_id，并发时也能追踪单次请求。
- 每步记录「步骤名 + 输入摘要 + 输出摘要」，长文本自动截断，避免刷屏。
- 同时写 logs/api_trace.log（文件）和 stderr（uvicorn 控制台）。
- 诚实原则：只做截断/摘要，不改写原始文本含义；工具调用的输入输出原样取自 trace。

logs/ 已在 .gitignore 中（日志不进版本库）。
"""
import json
import logging
import sys
from pathlib import Path
from typing import Any

from app.schemas.case import TestSuite

ROOT = Path(__file__).resolve().parent.parent
LOG_FILE = ROOT / "logs" / "api_trace.log"

_logger = logging.getLogger("api_trace")
_logger.setLevel(logging.INFO)
_logger.propagate = False  # 不冒泡到 uvicorn root，避免重复打印


def configure() -> None:
    """幂等配置 handler：重复调用不会叠加。"""
    if _logger.handlers:
        return
    fmt = logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S")
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(fmt)
    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(fmt)
    _logger.addHandler(file_handler)
    _logger.addHandler(stream_handler)


def brief(value: Any, limit: int = 240) -> str:
    """把任意值压成一行摘要，长文本截断。

    对嵌套结构递归处理：dict/list 里的 TestSuite 也压成「N条: TC-xxx」，
    否则 json.dumps(default=str) 会把 Pydantic 对象摊成一长串 repr。
    """
    if value is None:
        return "(无)"
    if isinstance(value, str):
        flat = value.replace("\n", "\\n")
        return flat if len(flat) <= limit else flat[:limit] + f" ...(共{len(value)}字)"
    if isinstance(value, TestSuite):
        ids = [case.case_id for case in value.cases]
        preview = ", ".join(ids[:8]) + ("..." if len(ids) > 8 else "")
        return f"TestSuite({len(ids)}条: {preview})"
    if isinstance(value, dict):
        compact = {k: _compact_item(v) for k, v in value.items()}
        text = json.dumps(compact, ensure_ascii=False, default=str)
    elif isinstance(value, (list, tuple)):
        text = json.dumps([_compact_item(v) for v in value], ensure_ascii=False, default=str)
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = repr(value)
    return text if len(text) <= limit else text[:limit] + " ..."


def _compact_item(value: Any) -> Any:
    """递归摘要辅助：TestSuite → 短字符串，其余递归或原样。"""
    if isinstance(value, TestSuite):
        ids = [case.case_id for case in value.cases]
        preview = ", ".join(ids[:8]) + ("..." if len(ids) > 8 else "")
        return f"TestSuite({len(ids)}条: {preview})"
    if isinstance(value, dict):
        return {k: _compact_item(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_compact_item(v) for v in value]
    if isinstance(value, str) and len(value) > 120:
        return value[:120] + f" ...(共{len(value)}字)"
    return value


class RequestLogger:
    """单次请求的链路记录器。每个请求 new 一个，用 rid 区分。"""

    def __init__(self, request_id: str, sink=None):
        """sink 为 12.1 SSE 事件总线（可选）。默认 None → 老行为一字不变。"""
        configure()
        self.rid = request_id[:8]
        self.sink = sink

    def step(self, n: str, title: str, inp: Any = None, out: Any = None) -> None:
        """记一步：标题 + 可选输入 + 可选输出。"""
        _logger.info("[%s] [%s] %s", self.rid, n, title)
        if inp is not None:
            _logger.info("[%s]        IN : %s", self.rid, brief(inp))
        if out is not None:
            _logger.info("[%s]        OUT: %s", self.rid, brief(out))
        # 12.1：同一份数据推给 SSE 总线，日志与流同源，不另造口径。
        if self.sink is not None:
            self.sink.emit_step(
                n, title,
                brief(inp) if inp is not None else "",
                brief(out) if out is not None else None,
                self.rid,
            )

    def section(self, title: str) -> None:
        """打一条分节线，便于在长日志里定位一次请求。"""
        _logger.info("──────── [%s] %s ────────", self.rid, title)
