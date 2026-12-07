"""：工具 get_api_doc —— 查询接口定义。

从 data/corpus/api_docs.json 查询。按 数据契约，接口文档用关键词匹配即可
（静态资料、字段少、需要精确，不需要语义检索）。
"""
import json
from pathlib import Path

from ._retrieval import tokens
from ._robust import ensure_query, retry, safe_call

ROOT = Path(__file__).resolve().parent.parent.parent
CORPUS_PATH = ROOT / "data" / "corpus" / "api_docs.json"


def _load_apis() -> list[dict]:
    with open(CORPUS_PATH, encoding="utf-8") as f:
        return json.load(f)["apis"]


@safe_call(empty_factory=list)
@retry(times=2, delay=0.1)  # 同上：本地无超时，重试框架备用
def get_api_doc(keyword: str) -> list[dict]:
    """按关键词查询接口定义，返回匹配的接口（最多 3 条）。

    先按 api_name 精确包含匹配，再按 keywords/description 的 2-gram 覆盖率补充。
    查不到返回空列表（配合 system prompt 让 Agent 知道"没有这个接口"）。

    5.2 鲁棒性：空参数 → []（修掉空串恒匹配 bug）；任何异常 → []（装饰器兜底）。
    """
    q = ensure_query(keyword)
    if q is None:
        return []
    apis = _load_apis()
    kw = q.lower()

    # 第一轮：接口名精确包含（最强信号）
    exact = [a for a in apis if kw in a["api_name"].lower() or kw in a["path"].lower()]
    if exact:
        return [_slim(a) for a in exact[:3]]

    # 第二轮：关键词/描述的 2-gram 覆盖率
    q_tokens = tokens(q)

    def coverage(api: dict) -> float:
        text = " ".join(api.get("keywords", [])) + " " + api.get("description", "")
        t = tokens(text)
        return len(q_tokens & t) / len(q_tokens) if q_tokens else 0.0

    ranked = sorted(
        ((coverage(a), a) for a in apis),
        key=lambda x: x[0],
        reverse=True,
    )
    return [_slim(a) for score, a in ranked[:3] if score > 0]


def _slim(api: dict) -> dict:
    """输出精简：去掉内部 keywords，只留 Agent 需要的接口定义。"""
    return {
        "api_name": api["api_name"],
        "method": api["method"],
        "path": api["path"],
        "description": api["description"],
        "params": api["params"],
        "response": api["response"],
    }


# ---- 给模型看的 schema ----
GET_API_DOC_TOOL = {
    "type": "function",
    "function": {
        "name": "get_api_doc",
        "description": (
            "查询某个功能对应的接口定义（method、path、参数、响应码）。"
            "当需要了解接口支持哪些参数、参数取值范围、错误码时使用——"
            "例如想知道空调温度的范围、离家模式的失败码，就查这个工具。"
            "传入功能名或接口关键词，例如'控制空调'、'触发场景模式'。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "keyword": {
                    "type": "string",
                    "description": "功能名或接口关键词",
                }
            },
            "required": ["keyword"],
        },
    },
}
