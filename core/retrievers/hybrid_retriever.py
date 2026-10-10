"""混合召回器：并行走"向量 + BM25"两路召回，用 RRF 按名次融合成一路 id 列表。

RRF 只看每个 chunk 在各路结果里的名次，不看各路原始分数
（向量余弦分与 BM25 分量纲不同、不可直接相加）：
    score(id) = Σ 1 / (c + rank)
两路都靠前的 chunk 得分最高（共识），只一路靠前也能保留（互补召回）。

依赖注入：向量召回器、BM25 召回器都从外部传入，本类只负责编排与融合，
        因此可注入两个假召回器，不连库即可单测融合逻辑。
"""
from collections import defaultdict
from typing import Dict, List, Sequence

from core.bm25_index import DocId
from utils.logger import get_logger

from .base import BaseRetriever

logger = get_logger(__name__)


def _rrf_fuse(rank_lists: Sequence[Sequence[DocId]], top_k: int,
              c: int = 60) -> List[DocId]:
    """倒数排名融合。

    :param rank_lists: 多路召回各自的 chunk_id 有序列表（已按该路相关性排序）
    :param top_k: 最终返回的 id 数量
    :param c: RRF 常数，越大名次间差距越平缓（业界默认 60）
    """
    scores: Dict[DocId, float] = defaultdict(float)
    first_seen: Dict[DocId, int] = {}  # 首次出现次序，用于同分时稳定排序
    order = 0
    for ranked in rank_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] += 1.0 / (c + rank)
            if doc_id not in first_seen:
                first_seen[doc_id] = order
                order += 1

    fused = sorted(scores.keys(),
                   key=lambda doc_id: (-scores[doc_id], first_seen[doc_id]))
    return fused[:top_k] if top_k and top_k > 0 else fused


class HybridRetriever(BaseRetriever):
    """向量 + BM25 混合召回。retrieve 让两路各取 recall_n 个候选，RRF 融合后截到 top_n。"""

    def __init__(self,
                 vector_retriever: BaseRetriever,
                 bm25_retriever: BaseRetriever,
                 recall_n: int = 10,
                 rrf_c: int = 60):
        """
        :param vector_retriever: 向量召回器（注入）
        :param bm25_retriever: BM25 召回器（注入）
        :param recall_n: 每路初召回候选数（融合池大小，业界常用 10）
        :param rrf_c: RRF 常数
        """
        self._vector = vector_retriever
        self._bm25 = bm25_retriever
        self._recall_n = recall_n
        self._rrf_c = rrf_c

    def retrieve(self, query: str, top_n: int) -> List[DocId]:
        # 向量是主力通道：它失败（集合缺失/维度错误）应直接上抛，不吞错
        vector_ids = self._vector.retrieve(query, self._recall_n)
        # BM25 是附加通道：它若运行期失败，退化为纯向量结果（截断到 top_n），保证检索不崩
        try:
            bm25_ids = self._bm25.retrieve(query, self._recall_n)
        except Exception as e:
            logger.warning(f"BM25 召回失败，本次查询退化为纯向量: {e}")
            return vector_ids[:top_n]
        # RRF 融合后只保留上层要的 top_n 个
        return _rrf_fuse([vector_ids, bm25_ids], top_n, self._rrf_c)
