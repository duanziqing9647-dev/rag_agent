"""
BM25 关键词倒排索引与打分（纯算法模块）

本模块只负责"算"，不依赖 Qdrant / LLM，可独立单元测试：
  - tokenize：中文用 jieba 搜索引擎模式分词（长词二次切分，提升召回），英文小写化
  - BM25Index：内存倒排索引 + BM25 打分，负责关键词通道的召回与排序

注意：多路召回如何融合（RRF）属于"混合召回器"的职责，
      放在 retrievers/hybrid_retriever.py，不在本算法模块内。

BM25 打分由三部分构成：
  1) IDF：词越稀有，权重越高（"余弦"高于"检索"）
  2) 词频饱和项：词出现越多越相关，但有上限，防止堆词作弊
  3) 长度归一化：长文档更容易碰巧命中，给予惩罚
"""
import math
import re
from collections import defaultdict
from typing import Dict, Hashable, List, Sequence, Tuple

import jieba

# chunk 的稳定标识：离线库是整数 point id，动态文档是 uuid 字符串，统一用可哈希类型
DocId = Hashable

# 保留"含字母/数字/中文"的词，过滤纯标点、纯空白的切分结果
_KEEP_PATTERN = re.compile(r"[0-9a-z\u4e00-\u9fff]")


def tokenize(text: str) -> List[str]:
    """把文本切成供 BM25 使用的词项列表。

    - 中文：jieba 搜索引擎模式（cut_for_search），对长词二次细粒度切分，
      如"检索质量评估" -> [检索, 质量, 评估, 检索质量, 质量评估]，召回更充分；
    - 英文：统一小写；
    - 去掉空白与纯标点词项。
    """
    if not text:
        return []
    tokens: List[str] = []
    for raw in jieba.cut_for_search(text):
        word = raw.strip().lower()
        if word and _KEEP_PATTERN.search(word):
            tokens.append(word)
    return tokens


class BM25Index:
    """内存倒排索引 + BM25 打分。

    建索引（build）时只做统计，不做任何模型调用；查询（search）时：
      先查倒排表取"含任一查询词"的候选 chunk（召回），
      再仅对候选套用 BM25 公式打分排序。
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        # k1：词频饱和速度，越大词频带来的增益越慢封顶（业界常用 1.2~2.0）
        # b：长度归一化强度，0=完全不惩罚长文档，1=完全按长度惩罚（业界常用 0.75）
        self.k1 = k1
        self.b = b
        self.postings: Dict[str, Dict[DocId, int]] = {}  # 词 -> {chunk_id: 词频tf}
        self.doc_len: Dict[DocId, int] = {}               # chunk_id -> 该 chunk 词项总数
        self.avgdl: float = 0.0                            # 平均文档长度

    def build(self, docs: Sequence[Tuple[DocId, str]]) -> None:
        """从 (chunk_id, 文本) 列表构建倒排索引（一次性，重建即全量刷新）。"""
        self.postings = defaultdict(dict)
        self.doc_len = {}
        total_len = 0
        for doc_id, text in docs:
            tokens = tokenize(text)
            self.doc_len[doc_id] = len(tokens)
            total_len += len(tokens)
            # 统计该 chunk 内每个词的词频
            tf: Dict[str, int] = defaultdict(int)
            for word in tokens:
                tf[word] += 1
            for word, count in tf.items():
                self.postings[word][doc_id] = count
        n_docs = len(self.doc_len)
        self.avgdl = (total_len / n_docs) if n_docs else 0.0

    def _idf(self, term: str) -> float:
        """计算单个词的 IDF（BM25+ 形式，恒为非负，常见词不会得到负权重）。"""
        n_docs = len(self.doc_len)
        doc_freq = len(self.postings.get(term, {}))  # 含该词的文档数
        # +1 保证常见词（doc_freq 接近 n_docs）权重仍非负且单调：越稀有越高
        return math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))

    def search(self, query: str, top_n: int) -> List[Tuple[DocId, float]]:
        """对查询做关键词召回 + BM25 打分，返回 [(chunk_id, 分数)]，按分降序截断 top_n。"""
        query_terms = tokenize(query)
        if not query_terms or not self.doc_len:
            return []

        # 第 1 步：查倒排表，取"含任一查询词"的候选 chunk（这是召回，避免全库扫描）
        scores: Dict[DocId, float] = defaultdict(float)
        for term in set(query_terms):
            postings = self.postings.get(term)
            if not postings:
                continue  # 倒排表里没有的词，无法召回任何 chunk
            idf = self._idf(term)
            for doc_id, tf in postings.items():
                # 第 2 步：BM25 单项得分 = IDF × 饱和词频 × 长度归一化
                len_norm = 1.0 - self.b + self.b * (self.doc_len[doc_id] / (self.avgdl or 1.0))
                saturated_tf = (tf * (self.k1 + 1.0)) / (tf + self.k1 * len_norm)
                scores[doc_id] += idf * saturated_tf

        # 第 3 步：按分降序，分数相同按 chunk_id 稳定排序，取 top_n
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], str(kv[0])))
        return ranked[:top_n] if top_n and top_n > 0 else ranked
