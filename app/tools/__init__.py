"""工具包：每个工具一个模块，导出「执行函数」+「给模型的 schema 定义」两部分。

三个工具齐备：
- search_history_cases：查历史用例
- query_bugs：查历史缺陷
- get_api_doc：查接口定义
"""
from app.tools.history import SEARCH_HISTORY_CASES_TOOL, search_history_cases
from app.tools.bugs import QUERY_BUGS_TOOL, query_bugs
from app.tools.api_docs import GET_API_DOC_TOOL, get_api_doc

TOOLS = [SEARCH_HISTORY_CASES_TOOL, QUERY_BUGS_TOOL, GET_API_DOC_TOOL]
TOOL_MAP = {
    "search_history_cases": search_history_cases,
    "query_bugs": query_bugs,
    "get_api_doc": get_api_doc,
}

__all__ = [
    "search_history_cases", "SEARCH_HISTORY_CASES_TOOL",
    "query_bugs", "QUERY_BUGS_TOOL",
    "get_api_doc", "GET_API_DOC_TOOL",
    "TOOLS", "TOOL_MAP",
]
