"""共享检索原语 —— 中文 2-gram + 加权覆盖率计分。

history.py 里已经有这套逻辑；4.3 加 query_bugs 时要复用，
所以把它抽到这里，避免两个工具各写一份（改一处忘了改另一处）。

接入向量 RAG 时，只需替换 _score 的实现，两个工具同时受益——
这就是把公共逻辑下沉的价值。
"""
import re


def tokens(text: str) -> set[str]:
    """中文按连续汉字切 2-gram，混合提取英文数字词。
    例：'空调温度边界' -> {'空调','调温','温度','度边','边界'}。
    """
    text = text.lower()
    han = re.findall(r"[\u4e00-\u9fff]+", text)
    grams: set[str] = set()
    for seg in han:
        if len(seg) == 1:
            grams.add(seg)
        else:
            grams.update(seg[i:i + 2] for i in range(len(seg) - 1))
    grams.update(re.findall(r"[a-z0-9]+", text))
    return grams


def score_fields(query: str, fields: list[tuple[str, float]]) -> float:
    """通用加权计分。

    fields: [(字段文本, 权重), ...]，如 [("验证制冷温度范围", 3.0), ("空调 温度", 2.0)]。
    返回 query 对这些字段的加权覆盖率之和。

    权重设计原则：短而精的字段（标题/关键词）权重大，长而杂的字段（正文）权重小。
    """
    q = tokens(query)
    if not q:
        return 0.0

    total = 0.0
    for text, weight in fields:
        t = tokens(text)
        coverage = len(q & t) / len(q) if q else 0.0   # 分母是 query 词数 = 覆盖率视角
        total += weight * coverage
    return total
