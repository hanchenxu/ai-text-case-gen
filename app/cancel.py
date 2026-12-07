"""协作式取消令牌（追加）。

设计要点：
- **协作式而非抢占式**：Python 线程不能被安全地强杀，令牌只提供一个
  「已请求取消」的信号；生成链路在若干**检查点**主动检查并抛异常退出。
  两次检查之间（尤其是一次 LLM 网络调用内部）无法中断，这是明确边界。
- **一次性**：token 与一个 SSE 请求的 rid 绑定，取消后不可撤销。
- **幂等**：重复 cancel 不改状态、不重复抛；注册表按 rid 查找，线程安全。
- **零侵入**：所有新参数默认 None；不传令牌的调用方（eval、历史脚本、
  普通 /generate）行为与 完全一致。
"""
from __future__ import annotations

import threading


class GenerationCancelled(Exception):
    """用户主动取消生成。不是故障——不重试、不算 5xx、不写会话历史。"""

    def __init__(self, rid: str = "", message: str = "生成已取消"):
        self.rid = rid
        super().__init__(message)


class CancellationToken:
    """单次请求共享的取消信号。threading.Event 保证跨线程可见性。

    `cancel()` 的返回值表示「本次调用是否首次触发取消」——用于 API 层
    区分「刚取消成功」和「本来就取消了」，两者都算成功响应。
    """

    def __init__(self, rid: str = ""):
        self.rid = rid
        self._event = threading.Event()
        self._lock = threading.Lock()   # 保护「判重 + set」的原子性

    def cancel(self) -> bool:
        """触发取消。幂等：首次返回 True，之后返回 False。"""
        with self._lock:
            first = not self._event.is_set()
            self._event.set()
            return first

    @property
    def cancelled(self) -> bool:
        """是否已请求取消（供条件判断，不抛异常）。"""
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        """检查点：已取消则抛 GenerationCancelled，中断当前链路。"""
        if self._event.is_set():
            raise GenerationCancelled(self.rid)


class CancelRegistry:
    """rid → token 注册表。

    SSE 端点创建 token 后注册；`POST /cancel` 按 rid 找到 token 触发取消；
    生成线程在 finally 里注销。用锁保护 dict，因为 HTTP 取消请求与
    后台生成线程并发访问。
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._tokens: dict[str, CancellationToken] = {}

    def register(self, token: CancellationToken) -> None:
        with self._lock:
            self._tokens[token.rid] = token

    def get(self, rid: str) -> CancellationToken | None:
        with self._lock:
            return self._tokens.get(rid)

    def unregister(self, rid: str) -> CancellationToken | None:
        with self._lock:
            return self._tokens.pop(rid, None)

    def cancel(self, rid: str) -> bool:
        """取消指定 rid；返回 (found, first_time) 中的 first_time。

        找不到返回 False——API 层据此返回 404（请求已结束或 rid 错误）。
        """
        token = self.get(rid)
        return token.cancel() if token is not None else False

    def has(self, rid: str) -> bool:
        with self._lock:
            return rid in self._tokens


# 进程级单例：与 session_store / draft_store 同构。
cancel_registry = CancelRegistry()
