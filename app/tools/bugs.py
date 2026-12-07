"""：工具 query_bugs —— 检索相关历史缺陷。

从 data/corpus/bugs.json 检索。复用 _retrieval 的加权计分（和 history 共用一套）。
特别设计：status='已修复未回归' 的缺陷额外加权——2.3 清单指出这类缺陷最有价值，
它们对应的场景容易复发，Agent 命中后应重点覆盖。
"""
import json
from pathlib import Path

from ._retrieval import score_fields
from ._robust import ensure_query, retry, safe_call

ROOT = Path(__file__).resolve().parent.parent.parent
CORPUS_PATH = ROOT / "data" / "corpus" / "bugs.json"

TOP_K = 3


def _load_bugs() -> list[dict]:
    with open(CORPUS_PATH, encoding="utf-8") as f:
        return json.load(f)["bugs"]


def _score(query: str, bug: dict) -> float:
    """关键词 + 模块 + 描述加权计分，已修复未回归的缺陷额外加权。"""
    base = score_fields(
        query,
        [
            (bug.get("title", ""), 3.0),
            (" ".join(bug.get("keywords", [])), 2.0),
            (bug.get("module", ""), 1.0),
            (bug.get("description", ""), 0.5),
        ],
    )
    if base > 0 and bug.get("status") == "已修复未回归":
        base *= 1.5   # 易复发缺陷优先召回
    return base


@safe_call(empty_factory=list)
@retry(times=2, delay=0.1)  # 同上：本地无超时，重试框架备用
def query_bugs(keyword: str) -> list[dict]:
    """检索与功能点相关的历史缺陷，返回 Top-K。

    输出精简：只留 bug_id/title/severity/status/description——
    让 Agent 能看到"这个场景出过什么 bug、严重度、是否已回归"。

    5.2 鲁棒性：空参数 → []；任何异常 → []（由装饰器兜底）。
    """
    q = ensure_query(keyword)
    if q is None:
        return []
    bugs = _load_bugs()
    ranked = sorted(
        ((_score(q, b), b) for b in bugs),
        key=lambda x: x[0],
        reverse=True,
    )
    return [
        {
            "bug_id": b["bug_id"],
            "title": b["title"],
            "severity": b["severity"],
            "status": b["status"],
            "description": b["description"],
        }
        for score, b in ranked[:TOP_K]
        if score > 0
    ]


# ---- 给模型看的 schema ----
# 早期教训：只留一个必需参数 keyword，不加 top_k/severity 等可选参数。
QUERY_BUGS_TOOL = {
    "type": "function",
    "function": {
        "name": "query_bugs",
        "description": (
            "检索与功能点相关的历史缺陷。当需要了解某类功能历史上出过什么 bug、"
            "哪些场景容易复发时使用。特别是为需求设计测试用例时，"
            "查一下相关缺陷能帮你覆盖那些'以前踩过的坑'。"
            "传入功能点关键词，例如'离家模式 部分失败'、'空调 温度 谎报成功'。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "keyword": {
                    "type": "string",
                    "description": "要查询的功能点关键词或需求描述",
                }
            },
            "required": ["keyword"],
        },
    },
}
