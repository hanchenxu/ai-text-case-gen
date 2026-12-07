"""任务 C：变更历史——确定性 diff + 变更事件。

设计原则（延续 9.1/9.3）：
- 历史反映「实际发生了什么」，由代码对比前后两个用例集得出，不信任模型自称。
- 模型的结构化动作声明（【操作】删除 TC-xxx）只用于「让删除真正生效」，
  不用于写历史——避免模型漏标/错标污染可追溯数据。
- 纯函数、无副作用、可单测：给定前后两集，永远产出同样的事件。

为什么这样分层：
  「删除是否生效」需要意图信号（模型声明），这是概率性的；
  「历史记了什么」必须确定，所以用 diff。
  两者分开，概率性只影响操作，不影响事实记录。
"""
import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.case import TestCase, TestSuite

# 模型在回答开头声明的删除操作，如：【操作】删除 TC-007, TC-008
_DELETE_RE = re.compile(r"【操作】\s*删除\s*([^\n]+)")
_CASE_ID_RE = re.compile(r"TC-\d+")


class ChangeEvent(BaseModel):
    """一次用例集变更的原子记录。"""

    seq: int = Field(..., description="会话内全局递增序号")
    ts: str = Field(..., description="ISO 8601 时间戳，用于按时间过滤")
    action: Literal["add", "delete", "update", "restore"]
    case_id: str
    requirement: str = Field(default="", description="触发本次变更的用户原话")
    before: TestCase | None = Field(default=None, description="变更前；add 时为 None")
    after: TestCase | None = Field(default=None, description="变更后；delete 时为 None")


class SessionRecord(BaseModel):
    """一个会话的完整状态：当前用例集 + 变更流水。"""

    current: TestSuite
    history: list[ChangeEvent] = Field(default_factory=list)
    seq: int = Field(default=0, description="已分配的最大事件序号")


def now_iso() -> str:
    """带时区的秒级时间戳；ISO 格式字典序即时间序，便于字符串过滤。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse_delete_actions(answer: str | None) -> set[str]:
    """从 Agent 回答里提取显式删除声明的 case_id。

    只认约定格式「【操作】删除 ...」，普通叙述里的「删除」不算——
    防止把「验证系统拒绝删除操作」这类用例标题误当成删除指令。
    """
    ids: set[str] = set()
    for match in _DELETE_RE.finditer(answer or ""):
        ids.update(_CASE_ID_RE.findall(match.group(1)))
    return ids


def strip_action_lines(answer: str | None) -> str:
    """剥掉动作声明行，避免结构化层把它塞进用例正文。"""
    if not answer:
        return ""
    return "\n".join(
        line for line in answer.splitlines() if "【操作】" not in line
    ).strip()


# ── 恢复（把刚删的加回来）─────────────────────────────────────
# 恢复是纯数据操作：内容直接取 history 里 delete 事件的 before，
# 不调 LLM、不重新生成——保证「加回来」是原样还原，而非模型复述。

_RESTORE_VERBS = ("加回", "恢复", "还原", "撤销", "撤回", "放回")


def is_restore_intent(requirement: str | None) -> bool:
    """判断本轮需求是否是「把删掉的用例加回来」。

    两个条件同时满足才算（防止「验证设备恢复出厂设置」这类正常需求被误拦截）：
      1. 含恢复类动词（加回/恢复/还原/撤销/撤回/放回）
      2. 含「删」字 或 明确引用了 case_id（TC-xxx）

    这只是第一道闸；第二道闸是 find_restorable_cases 必须真的找到可恢复项。
    两道都过才走确定性恢复分支，否则退回正常生成链路。
    """
    text = (requirement or "").strip()
    if not any(verb in text for verb in _RESTORE_VERBS):
        return False
    return "删" in text or bool(_CASE_ID_RE.search(text))


def find_restorable_cases(
    record: SessionRecord | None,
    requirement: str,
) -> list[TestCase]:
    """从 history 的 delete 事件里找回用例，原样返回（不重新生成）。

    规则：
    - requirement 引用了 case_id → 只找这些 ID；否则找最近一次删除的
    - 每个 ID 取 history 里最后一次 delete 事件的 before（最新鲜的版本）
    - 已在 current 里的 ID 跳过（幂等，避免重复添加）
    - 找不到任何可恢复项 → 返回空列表，API 层返回 restore_miss 诊断，不调 LLM

    注意这里读的是「历史事实」而非模型声明：delete 事件由 diff 确定性产出，
    所以 before 一定是用户当时看到的那条用例原样。
    """
    if record is None or not record.history:
        return []
    requested = set(_CASE_ID_RE.findall(requirement or ""))

    # 倒序扫 history：同一 ID 只记第一次遇到的 delete（即最近一次删除）
    latest_deleted: dict[str, TestCase] = {}
    for event in reversed(record.history):
        if event.action == "delete" and event.before:
            if requested and event.case_id not in requested:
                continue
            if event.case_id not in latest_deleted:
                latest_deleted[event.case_id] = event.before

    if not requested:
        # 无指定 ID：只恢复最近删的那一条（对应「把刚删的加回来」）
        if latest_deleted:
            first_id = next(
                e.case_id for e in reversed(record.history)
                if e.action == "delete" and e.before
            )
            latest_deleted = {first_id: latest_deleted[first_id]}

    current_ids = {c.case_id for c in record.current.cases}
    return [case for cid, case in latest_deleted.items() if cid not in current_ids]


def diff_suites(
    previous: TestSuite | None,
    current: TestSuite,
    *,
    requirement: str = "",
    ts: str | None = None,
    seq_start: int = 1,
) -> list[ChangeEvent]:
    """对比前后用例集，产出变更事件。纯函数。

    三条规则：
    - previous 有、current 没有 → delete（带完整 before，供「加回来」使用）
    - current 有、previous 没有 → add（带完整 after）
    - 同 ID 内容不同 → update（before/after 都带）

    previous 为 None 时，第一轮整体记为 add——这样「今天做了什么」能查到起点。
    """
    before_map = {c.case_id: c for c in previous.cases} if previous else {}
    after_map = {c.case_id: c for c in current.cases}
    stamp = ts or now_iso()
    events: list[ChangeEvent] = []
    seq = seq_start

    for cid, case in before_map.items():
        if cid not in after_map:
            events.append(ChangeEvent(
                seq=seq, ts=stamp, action="delete", case_id=cid,
                requirement=requirement, before=case, after=None,
            ))
            seq += 1

    for cid, case in after_map.items():
        old = before_map.get(cid)
        if old is None:
            events.append(ChangeEvent(
                seq=seq, ts=stamp, action="add", case_id=cid,
                requirement=requirement, before=None, after=case,
            ))
            seq += 1
        elif old.model_dump() != case.model_dump():
            events.append(ChangeEvent(
                seq=seq, ts=stamp, action="update", case_id=cid,
                requirement=requirement, before=old, after=case,
            ))
            seq += 1

    return events
