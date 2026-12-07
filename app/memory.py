""" + C：会话记忆存储（内存 dict + 落盘 JSON + 变更历史）。

设计：
- 内存 dict 为主，get/set O(1)；每次写入后原子落盘（临时文件 + os.replace），
  避免进程被杀时留下半截 JSON。
- 进程启动时 load 一次，服务重启后带同一 session_id 能恢复上下文。
- 文件损坏/权限问题不抛给 API：记 warning 后退化为纯内存（延续 降级风格）。
- 线程安全：FastAPI 同步端点跑在线程池，set 可能并发，用 RLock 保护。

C 方案演进：底层从「只存 TestSuite」升级为「存 SessionRecord（current + history）」。
对外 get()/set() 签名保持不变（兼容 调用方与单测），新增：
- get_record()：取完整会话记录
- append_events()：把本轮 diff 事件追加到历史并更新 current
- get_history()：按时间窗过滤事件（history 端点用）

旧格式兼容：读到没有 "current" 键的旧 sessions.json 时，
自动包装成 SessionRecord(current=旧 suite, history=[])。
"""
import json
import logging
import os
import threading
from pathlib import Path

from app.changes import ChangeEvent, SessionRecord
from app.schemas.case import TestSuite

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STORE_PATH = ROOT / "data" / "sessions" / "sessions.json"


class SessionStore:
    """按 session_id 存会话记录（当前用例集 + 变更历史）。可注入 path 便于单测。"""

    def __init__(self, path: str | Path = DEFAULT_STORE_PATH):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._data: dict[str, SessionRecord] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            records: dict[str, SessionRecord] = {}
            upgraded = 0
            for sid, payload in raw.items():
                if "current" in payload:
                    records[sid] = SessionRecord.model_validate(payload)
                else:
                    # 旧格式：payload 本身就是 TestSuite dict
                    records[sid] = SessionRecord(current=TestSuite.model_validate(payload))
                    upgraded += 1
            self._data = records
            logger.info(
                "[session] 已从 %s 恢复 %d 个会话（旧格式升级 %d 个）",
                self.path, len(self._data), upgraded,
            )
        except Exception as exc:
            logger.warning(
                "[session] 会话文件读取失败，退化为纯内存：%s: %s", type(exc).__name__, exc
            )

    # ── 兼容 既有接口 ──────────────────────────────────

    def get(self, session_id: str | None) -> TestSuite | None:
        """按 ID 取上一轮用例集；无 ID / 无记录返回 None。"""
        if not session_id:
            return None
        with self._lock:
            record = self._data.get(session_id)
            return record.current if record else None

    def set(self, session_id: str, suite: TestSuite) -> None:
        """写入当前用例集（保留已有 history）。兼容 调用方。"""
        with self._lock:
            existing = self._data.get(session_id)
            self._data[session_id] = SessionRecord(
                current=suite,
                history=existing.history if existing else [],
                seq=existing.seq if existing else 0,
            )
            self._flush_locked()

    # ── C 方案新增接口 ──────────────────────────────────────

    def get_record(self, session_id: str | None) -> SessionRecord | None:
        """取完整会话记录（当前用例集 + 变更历史）。"""
        if not session_id:
            return None
        with self._lock:
            record = self._data.get(session_id)
            return record.model_copy(deep=True) if record else None

    def append_events(self, session_id: str, suite: TestSuite, events: list[ChangeEvent]) -> None:
        """写回当前用例集并把本轮事件追加到历史。seq 由 store 统一分配。"""
        if not session_id:
            return
        with self._lock:
            existing = self._data.get(session_id)
            next_seq = (existing.seq if existing else 0) + 1
            numbered = []
            for event in events:
                numbered.append(event.model_copy(update={"seq": next_seq}))
                next_seq += 1
            history = (existing.history if existing else []) + numbered
            self._data[session_id] = SessionRecord(
                current=suite, history=history, seq=next_seq - 1,
            )
            self._flush_locked()

    def get_history(
        self, session_id: str | None,
        since: str | None = None, until: str | None = None,
    ) -> list[ChangeEvent]:
        """按 ISO 时间戳字符串过滤事件（ISO 格式字典序即时间序）。"""
        if not session_id:
            return []
        with self._lock:
            record = self._data.get(session_id)
            if not record:
                return []
            events = record.history
            if since:
                events = [e for e in events if e.ts >= since]
            if until:
                events = [e for e in events if e.ts <= until]
            return [e.model_copy(deep=True) for e in events]

    def _flush_locked(self) -> None:
        """先写临时文件再 rename，避免写一半被中断产生损坏 JSON。"""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            payload = {sid: r.model_dump(mode="json") for sid, r in self._data.items()}
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception as exc:
            logger.warning(
                "[session] 会话落盘失败，本次进程内仍可用：%s: %s", type(exc).__name__, exc
            )

    def clear(self) -> None:
        """清空内存并同步落盘。主要给单测用。"""
        with self._lock:
            self._data.clear()
            self._flush_locked()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


# 进程级单例：API 层共用；单测可注入 SessionStore(临时路径) 替换。
session_store = SessionStore()
