"""：向量检索 + BM25 关键词检索的混合检索。

为什么需要 BM25（来自 早期 bad case）：
  query「开合度设置超过100会怎样」纯向量 top1=HC-009（0-100 正常设置），
  期望 HC-010（越界被拒绝）。语义模型被「0-100」数字带偏，
  对「越界/拒绝」这类细粒度差异不敏感。BM25 的字面命中信号正好补这一块。

设计决策（测试开发视角）：
1. 不装 rank_bm25/jieba：24 条语料，BM25 公式 50 行可手写，单测可控；
   中文沿用 已验证的 2-gram 分词，不引入新依赖。
2. 融合用 RRF（Reciprocal Rank Fusion）而非加权分数：
   向量 distance 与 BM25 score 量纲完全不同，直接加权需要 min-max 归一化，
   归一化对极值脆弱。RRF 只用排名（1/(k+rank)），天然绕开尺度问题。
3. 两路各自多召回（top_k*2）再融合，给融合阶段足够候选。

运行：
  .venv/bin/python scripts/ingest_chroma.py（配套检索示例）
"""
from __future__ import annotations

import math
import re
from collections import Counter


def tokenize(text: str) -> list[str]:
    """中文连续汉字切 2-gram，混提英文/数字词。返回 list 保留词频（BM25 需要 tf）。
    与 app/tools/_retrieval.py 的 tokens() 同思路，但这里不去重。
    """
    text = text.lower()
    tokens: list[str] = []
    for seg in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(seg) == 1:
            tokens.append(seg)
        else:
            tokens.extend(seg[i:i + 2] for i in range(len(seg) - 1))
    tokens.extend(re.findall(r"[a-z0-9]+", text))
    return tokens


# 数值边界意图词：命中任一即认为用户在问"超范围/被拒绝"而非"正常设置"。
BOUNDARY_HINTS = ("超过", "超出", "大于", "小于", "高于", "低于", "越界", "上限", "下限", "非法", "不合法")
# 扩展词来自边界类用例的高频表述（越界/拒绝/边界/异常/范围），用于补字面鸿沟。
BOUNDARY_EXPANSION = "越界 拒绝 边界 异常 范围"


def expand_query(query: str) -> tuple[str, list[str]]:
    """意图驱动的 query 扩展（通用规则，不针对某条 case）。

    query 出现边界词时追加一族边界同义词，缓解"超过100" vs "越界被拒绝"的词汇失配。
    返回 (扩展后 query, 命中的意图词)；无意图时原样返回，不影响其他 4 个 query。
    """
    hits = [h for h in BOUNDARY_HINTS if h in query]
    if not hits:
        return query, []
    return f"{query} {BOUNDARY_EXPANSION}", hits


class BM25:
    """Okapi BM25（k1=1.5, b=0.75），标准库实现，可单测。

    fit() 建索引，search() 返回按分数降序的 [(chunk_id, score)]。
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._docs: list[list[str]] = []
        self._ids: list[str] = []
        self._df: Counter[str] = Counter()
        self._avgdl = 0.0

    def fit(self, chunks: list[dict]) -> "BM25":
        self._ids = [c["chunk_id"] for c in chunks]
        self._docs = [tokenize(c["text"]) for c in chunks]
        n = len(self._docs)
        if n == 0:
            return self
        self._df = Counter()
        for toks in self._docs:
            self._df.update(set(toks))
        self._avgdl = sum(len(d) for d in self._docs) / n
        return self

    def _idf(self, term: str) -> float:
        # BM25+ 变体：+1 保证 IDF 恒正，避免罕见词负分
        n = len(self._docs)
        return math.log((n - self._df[term] + 0.5) / (self._df[term] + 0.5) + 1.0)

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        q_terms = tokenize(query)
        if not q_terms or not self._docs:
            return []
        scores: list[tuple[str, float]] = []
        for chunk_id, toks in zip(self._ids, self._docs):
            tf = Counter(toks)
            dl = len(toks)
            score = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
                score += self._idf(term) * (f * (self.k1 + 1)) / denom
            if score > 0:
                scores.append((chunk_id, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = 60, weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """RRF 融合多路排名。rankings 每路是 chunk_id 的降序列表。
    分数 = Σ weight_i/(k + rank)，rank 从 1 起。k=60 是论文常用值。

    weights 让边界意图 query 给 BM25 路更高权重（实测 2.0 足够把 HC-010 顶到 top1）；
    默认等权，不影响普通 query。
    """
    weights = weights or [1.0] * len(rankings)
    fused: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, chunk_id in enumerate(ranking, 1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + weight / (k + rank)
    # 同分时按 chunk_id 兜底排序：避免结果依赖字典插入顺序（不确定性是检索的大敌）
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))


def hybrid_search(
    query: str,
    vector_results: list[dict],
    bm25_index: BM25,
    text_by_id: dict[str, str],
    metadata_by_id: dict[str, dict],
    top_k: int = 5,
) -> list[dict]:
    """融合向量检索结果（已按距离升序）与 BM25 检索结果。

    vector_results: ingest.query() 的 results（含 chunk_id/distance/text/metadata）。
    返回项在原结果基础上加 rrf_score / vector_rank / bm25_rank，
    只在 BM25 路出现的 chunk 用向量库里的 text/metadata 补齐（保证输出结构统一）。
    """
    pool = max(top_k * 2, 10)
    vec_ids = [r["chunk_id"] for r in vector_results[:pool]]
    expanded_query, boundary_hits = expand_query(query)
    bm25_hits = bm25_index.search(expanded_query, top_k=pool)
    bm25_ids = [cid for cid, _ in bm25_hits]
    bm25_scores = dict(bm25_hits)

    # 边界意图：BM25 权重 2.0（字面信号对数值边界更可靠）；普通 query 等权
    weights = [1.0, 2.0] if boundary_hits else [1.0, 1.0]
    fused = reciprocal_rank_fusion([vec_ids, bm25_ids], weights=weights)
    vec_rank = {cid: i for i, cid in enumerate(vec_ids, 1)}
    bm25_rank = {cid: i for i, cid in enumerate(bm25_ids, 1)}

    out = []
    for cid, score in fused[:top_k]:
        item = {
            "chunk_id": cid,
            "text": text_by_id[cid],
            "metadata": metadata_by_id[cid],
            "rrf_score": round(score, 6),
            "boundary_intent": boundary_hits,
            "vector_rank": vec_rank.get(cid),
            "bm25_rank": bm25_rank.get(cid),
            "bm25_score": round(bm25_scores[cid], 4) if cid in bm25_scores else None,
        }
        # 向量距离仅在该 chunk 来自向量路时有意义
        for r in vector_results:
            if r["chunk_id"] == cid:
                item["distance"] = r["distance"]
                break
        out.append(item)
    return out
