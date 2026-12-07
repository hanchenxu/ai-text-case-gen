"""：人工确认节点（HITL 雏形）——草稿状态机 + 草稿存储。

设计原则（延续 9.3/）：
- 确认是**确定性的状态流转**，不调 LLM：草稿内容来自生成结果，
  「通过/驳回/改后通过」只改变状态与最终用例集，不重新生成。
- 与 session_store 同构：内存 dict 为主 + 原子落盘，进程重启后草稿仍在；
  存储失败不抛给 API（降级为纯内存），延续既有降级风格。
- 状态机只有一个方向：pending → approved | rejected，终态不可再改，
  重复确认抛 DraftConflict（API 层翻 409）——保证「确认一次就是一次」。

为什么不在 ReAct 图里用 LangGraph 真 interrupt：
  真 interrupt 会把同步 HTTP 请求挂住、依赖 checkpointer 持久化图状态，
  与本项目「同步 /generate + 无状态 eval」的契约冲突。这里把「暂停」建模成
  **草稿未定稿**——生成结束即返回草稿，会话正式历史保持不变；「恢复」建模成
  /confirm 定稿。语义等价、可单测、且不改任何既有调用方（need_confirmation 默认关）。

高风险判定：含 P0 用例即需确认（P0 = 核心流程/阻塞级，误生成代价最高）。
"""
import json
import logging
import os
import threading
import uuid
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field

from app.changes import now_iso
from app.schemas.case import TestSuite

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DRAFT_PATH = ROOT / "data" / "drafts" / "drafts.json"


class DraftStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class DraftAction(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    EDIT = "edit"


class Draft(BaseModel):
    """一份待人工确认的用例集草稿。"""

    draft_id: str
    session_id: str | None = None
    requirement: str
    suite: TestSuite = Field(description="生成得到的草稿用例集（暂停点快照）")
    high_risk_ids: list[str] = Field(default_factory=list, description="触发确认的 P0 用例 ID")
    status: DraftStatus = DraftStatus.PENDING
    created_at: str = Field(default_factory=now_iso)
    decided_at: str | None = None
    decision_note: str = ""
    final_suite: TestSuite | None = Field(
        default=None, description="定稿用例集：approve=草稿原样；edit=人工改后；reject=None"
    )


class DraftConflict(Exception):
    """草稿不存在 / 已定稿 / edit 缺用例集——非法流转，API 层翻 409/400。"""


def detect_high_risk(suite: TestSuite) -> list[str]:
    """返回需要人工确认的高风险用例 ID（当前口径：P0）。

    只认 P0 不认 P1——门禁要少而准，若把 P1 也算进去几乎每轮都会暂停，
    反而让确认节点失去意义。口径集中在此函数，日后要加规则只改一处。
    """
    return [c.case_id for c in suite.cases if c.priority.value == "P0"]


def new_draft_id() -> str:
    return uuid.uuid4().hex[:12]


class DraftStore:
    """按 draft_id 存草稿（内存 dict + 落盘 JSON）。可注入 path 便于单测。"""

    def __init__(self, path: str | Path = DEFAULT_DRAFT_PATH):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._data: dict[str, Draft] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self._data = {did: Draft.model_validate(payload) for did, payload in raw.items()}
            logger.info("[draft] 已从 %s 恢复 %d 份草稿", self.path, len(self._data))
        except Exception as exc:
            logger.warning(
                "[draft] 草稿文件读取失败，退化为纯内存：%s: %s", type(exc).__name__, exc
            )

    def create(
        self,
        *,
        requirement: str,
        suite: TestSuite,
        session_id: str | None = None,
        draft_id: str | None = None,
    ) -> Draft:
        """生成完成后建草稿。高风险 ID 在此刻算好并固化（快照）。"""
        did = draft_id or new_draft_id()
        with self._lock:
            if did in self._data:
                raise DraftConflict(f"草稿 ID 已存在：{did}")
            draft = Draft(
                draft_id=did, session_id=session_id, requirement=requirement,
                suite=suite, high_risk_ids=detect_high_risk(suite),
            )
            self._data[did] = draft
            self._flush_locked()
            return draft.model_copy(deep=True)

    def get(self, draft_id: str | None) -> Draft | None:
        if not draft_id:
            return None
        with self._lock:
            draft = self._data.get(draft_id)
            return draft.model_copy(deep=True) if draft else None

    def list_by_session(self, session_id: str | None) -> list[Draft]:
        if not session_id:
            return []
        with self._lock:
            return [
                d.model_copy(deep=True)
                for d in self._data.values() if d.session_id == session_id
            ]

    def pending_for_session(self, session_id: str | None) -> Draft | None:
        """取该会话最近一份待确认草稿（同会话同时只允许一份 pending）。"""
        if not session_id:
            return None
        with self._lock:
            pending = [
                d for d in self._data.values()
                if d.session_id == session_id and d.status == DraftStatus.PENDING
            ]
            if not pending:
                return None
            newest = max(pending, key=lambda d: d.created_at)
            return newest.model_copy(deep=True)

    def decide(
        self,
        draft_id: str,
        action: DraftAction,
        *,
        edited_suite: TestSuite | None = None,
        note: str = "",
    ) -> Draft:
        """终态流转：pending → approved/rejected。幂等保护：非 pending 直接拒绝。

        返回定稿后的草稿（含 final_suite），调用方据此写会话历史。
        """
        with self._lock:
            draft = self._data.get(draft_id)
            if draft is None:
                raise DraftConflict(f"草稿不存在：{draft_id}")
            if draft.status != DraftStatus.PENDING:
                raise DraftConflict(
                    f"草稿 {draft_id} 已定稿为 {draft.status.value}，不可重复确认"
                )
            if action == DraftAction.EDIT and edited_suite is None:
                raise DraftConflict("改后通过（edit）必须提供 edited_suite")

            if action == DraftAction.APPROVE:
                final = draft.suite
                status = DraftStatus.APPROVED
            elif action == DraftAction.REJECT:
                final = None
                status = DraftStatus.REJECTED
            else:
                final = edited_suite
                status = DraftStatus.APPROVED

            updated = draft.model_copy(update={
                "status": status,
                "decided_at": now_iso(),
                "decision_note": note,
                "final_suite": final,
            })
            self._data[draft_id] = updated
            self._flush_locked()
            return updated.model_copy(deep=True)

    def _flush_locked(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            payload = {did: d.model_dump(mode="json") for did, d in self._data.items()}
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception as exc:
            logger.warning(
                "[draft] 草稿落盘失败，本次进程内仍可用：%s: %s", type(exc).__name__, exc
            )

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._flush_locked()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


# 进程级单例：API 层共用；单测可注入 DraftStore(临时路径) 替换。
draft_store = DraftStore()
