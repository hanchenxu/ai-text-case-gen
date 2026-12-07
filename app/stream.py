"""：SSE 流式输出——过程事件总线。

设计决策（与用户对齐后采用「过程事件流」而非「真 token 流」）：
- 生成链路的产物是**结构化后的 TestSuite**，ReAct 中间文本不是用例本身，
  逐 token 推文本对前端没意义。这里推的是**生成过程的结构化事件**
  （入口/护栏/工具调用/评分/确认/完成），用例在结构化完成后随 result 一次性给出。
- 事件来自 RequestLogger.step 的同一份数据，不另造一套——日志与流同源，
  避免两处口径漂移。
- 线程安全：生成在后台线程跑（同步链路），SSE 在主线程读队列；queue.Queue
  天然线程安全。客户端断开时后台线程仍可跑完（daemon），结果被丢弃即可。
- 心跳：生成可能耗时数十秒，SSE 长时间无数据会被代理/浏览器断开，
  队列空时推 ping 事件保活。

SSE 格式：每行 `event: <phase>` + `data: <json>`，空行分隔（标准 SSE）。
"""
from __future__ import annotations

import json
import queue
import threading
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StreamEvent:
    """一条 SSE 事件。phase 决定前端如何处理。"""

    phase: str                      # start | step | result | error | ping
    n: str = ""                     # 步骤号（step 事件用，对应 logger.step 的 n）
    title: str = ""                 # 步骤标题
    inp: str = ""                   # 输入摘要（已由 brief() 压过）
    out: Any = None                 # 输出摘要或完整结果
    rid: str = ""                   # request_id，并发时区分单次请求

    def to_dict(self) -> dict:
        return {
            "phase": self.phase, "n": self.n, "title": self.title,
            "inp": self.inp, "out": self.out, "rid": self.rid,
        }

    def to_sse(self) -> str:
        payload = json.dumps(self.to_dict(), ensure_ascii=False)
        return f"event: {self.phase}\ndata: {payload}\n\n"


class EventBus:
    """一次性事件总线：一个生成请求对应一个实例。"""

    _DONE = object()

    def __init__(self, *, heartbeat_sec: float = 15.0):
        self._q: queue.Queue = queue.Queue()
        self._heartbeat = heartbeat_sec
        self._closed = False
        # 保护「检查 _closed + 入队」这个复合操作的原子性。
        # queue.Queue 自身线程安全，但两件事分开做有 TOCTOU 窗口：
        #   emit 刚查完 _closed=False → close 置 True 并入队 DONE → emit 才 put
        #   → 事件排在哨兵之后，消费者遇 DONE 就 return，事件被静默丢弃。
        # 用同一把锁把「查标志 + 入队」包起来，close 与 emit 串行化：
        # 要么事件在 DONE 之前入队（正常消费），要么 emit 看到已关闭直接跳过。
        self._lock = threading.Lock()

    def emit(self, event: StreamEvent) -> None:
        with self._lock:
            if not self._closed:
                self._q.put(event)

    def emit_step(self, n: str, title: str, inp: Any, out: Any, rid: str) -> None:
        """把 RequestLogger.step 的参数转成事件。摘要在调用方用 brief() 做。"""
        self.emit(StreamEvent(
            phase="step", n=n, title=title, inp=inp, out=out, rid=rid,
        ))

    def close(self) -> None:
        """推结束哨兵；之后 emit 无效。幂等——重复调用不会再推哨兵。"""
        with self._lock:
            if not self._closed:
                self._closed = True
                self._q.put(self._DONE)

    def events(self):
        """迭代事件直到 close()。队列空时发 ping 保活。"""
        while True:
            try:
                item = self._q.get(timeout=self._heartbeat)
            except queue.Empty:
                yield StreamEvent(phase="ping")
                continue
            if item is self._DONE:
                return
            yield item
