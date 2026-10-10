"""召回器统一接口：所有召回策略（向量 / BM25 / 混合）都实现同一个 retrieve 方法。"""
from abc import ABC, abstractmethod
from typing import List

from core.bm25_index import DocId  # 复用 chunk id 的类型别名（int point id 或 uuid 字符串）


class BaseRetriever(ABC):
    """召回器接口：输入问题，返回按相关性排好序的 chunk id 列表。

    只返回 id、不返回正文——正文由上层（RAGTool）统一回 Qdrant 取，
    这样各召回器之间、以及 RRF 融合之间，都能用同一套 id 对齐。
    """

    @abstractmethod
    def retrieve(self, query: str, top_n: int) -> List[DocId]:
        """检索 query，返回至多 top_n 个 chunk id（按该路相关性从高到低）。"""
        raise NotImplementedError
