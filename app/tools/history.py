""" → 9.1：第一个业务工具 search_history_cases。

9.1 改造：内部从"关键词计分"换成 RAG 检索链路
（硅基流动 embedding → 混合检索 → rerank），但**工具签名、schema、返回结构完全不变**——
Agent 侧的 function calling 契约不能因为后端升级而改，否则模型调用方式要重调。

降级路径（测开视角：外部依赖必须有失败兜底）：
  RAG 异常（API 限流/超时/库损坏）→ 自动退回原关键词检索，返回真实历史用例而非空列表。
  这样 Agent 仍能工作，只是检索质量降级；日志记 warning 供排障。

包含两部分：
  1. search_history_cases(query) —— 真正执行的 Python 函数
  2. SEARCH_HISTORY_CASES_TOOL   —— 给模型看的 OpenAI function schema
"""
import json
import logging
from functools import lru_cache
from pathlib import Path

from app.rag.search import rag_search
from ._retrieval import score_fields, tokens as _tokens
from ._robust import ensure_query, retry, safe_call

logger = logging.getLogger(__name__)

# 项目根目录：本文件在 app/tools/ 下，往上两级
ROOT = Path(__file__).resolve().parent.parent.parent
CORPUS_PATH = ROOT / "data" / "corpus" / "history_cases.json"

TOP_K = 3  # 只返回最相关的 3 条——2.3 清单定的「输出小而准」原则；8.3 也以 @3 为主指标


def _load_cases() -> list[dict]:
    with open(CORPUS_PATH, encoding="utf-8") as f:
        return json.load(f)["cases"]


@lru_cache(maxsize=1)
def _case_by_id() -> dict[str, dict]:
    """chunk_id (=case_id) → 原始用例，用于把 RAG 结果还原成工具返回结构。"""
    return {c["case_id"]: c for c in _load_cases()}


def _score(query: str, case: dict) -> float:
    """关键词计分：标题权重最高，tags 次之，步骤/预期兜底。

    9.1 后仅作为 RAG 失败时的降级路径保留；4.3 时下沉到 _retrieval.score_fields。
    """
    return score_fields(
        query,
        [
            (case.get("title", ""), 3.0),
            (" ".join(case.get("tags", [])), 2.0),
            (case.get("module", ""), 1.0),
            (" ".join(case.get("steps", [])) + " " + " ".join(case.get("expected", [])), 0.5),
        ],
    )


def _keyword_search(query: str) -> list[dict]:
    """原实现：本地 JSON 关键词检索，RAG 失败时的确定性降级。"""
    cases = _load_cases()
    ranked = sorted(
        ((_score(query, c), c) for c in cases),
        key=lambda x: x[0],
        reverse=True,
    )
    return [
        {
            "case_id": c["case_id"],
            "title": c["title"],
            "steps": c["steps"],
            "expected": c["expected"],
        }
        for score, c in ranked[:TOP_K]
        if score > 0
    ]


def _format_rag_hits(hits: list[dict]) -> list[dict]:
    """RAG chunk → 工具返回结构。字段从原始语料取，不用 chunk.text 猜。"""
    by_id = _case_by_id()
    out = []
    for hit in hits:
        cid = hit["chunk_id"]
        case = by_id.get(cid)
        if case:
            out.append({
                "case_id": case["case_id"],
                "title": case["title"],
                "steps": case["steps"],
                "expected": case["expected"],
            })
        else:
            # 合并 chunk（如 HC-001+3）不在原始语料里：给出可追溯的最小信息，不静默丢结果
            logger.warning("[tool:search_history_cases] chunk %s 不在原始语料中，用 text 兜底", cid)
            out.append({
                "case_id": cid,
                "title": hit.get("text", "").splitlines()[0] if hit.get("text") else cid,
                "steps": [],
                "expected": [],
            })
    return out


@safe_call(empty_factory=list)
@retry(times=1, delay=0.2)  # 远程链路：1 次重试兜瞬态故障；RAG 内部已做 rerank 降级
def search_history_cases(query: str) -> list[dict]:
    """检索与 query 相似的历史测试用例，返回 Top-K。

    给 Agent 调用的工具函数。返回结构刻意精简：只保留
    case_id / title / steps / expected，避免塞满上下文。

    鲁棒性：空参数 → []；RAG 异常 → 关键词降级；任何未预期异常 → []（safe_call 兜底）。
    """
    q = ensure_query(query)
    if q is None:
        return []

    try:
        result = rag_search(q, top_k=TOP_K)
        if result.hits:
            # 工具契约固定 top-3：即便生产管线的 top_k 配置被改大也不破环 Agent 上下文预算
            return _format_rag_hits(result.hits[:TOP_K])
        logger.info("[tool:search_history_cases] RAG 无命中，尝试关键词检索")
    except Exception as exc:
        logger.warning(
            "[tool:search_history_cases] RAG 检索失败，降级为关键词检索：%s: %s",
            type(exc).__name__, exc,
        )
    return _keyword_search(q)


# ---- 给模型看的 schema ----
# 呼应 3.1 血泪教训：只保留一个必需参数 query，不加 top_k 之类可选参数，
# 否则模型会纠结「用户没说要几条」而拒绝调用。Top-K 在代码里固定。
SEARCH_HISTORY_CASES_TOOL = {
    "type": "function",
    "function": {
        "name": "search_history_cases",
        "description": (
            "检索与需求相似的历史测试用例。当需要参考以往测过什么、"
            "复用相似场景的用例、或查看某类功能的历史覆盖情况时使用。"
            "传入需求描述或关键词即可，例如'空调温度边界'、'离家模式部分设备离线'。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "要检索的需求描述或关键词，用自然语言概括即可",
                }
            },
            "required": ["query"],
        },
    },
}
