"""BM25 关键词召回器：初始化时从 Qdrant 全量读出 chunk 文本，在内存建 BM25 倒排索引；
检索时按关键词相关性返回 chunk id 列表。

依赖注入：复用外部传入的同一个 QdrantClient（与向量通道共用，避免本地模式多 client 锁冲突）。
索引文本用 payload 的 content（含【章节：…】前缀），与向量通道 embedding 输入保持一致，
章节标题作为高价值关键词一并纳入倒排表。
"""
from typing import List, Optional

from core.bm25_index import BM25Index, DocId
from utils.exceptions import RetrievalError
from utils.logger import get_logger

from .base import BaseRetriever

logger = get_logger(__name__)


class BM25Retriever(BaseRetriever):
    """BM25 关键词召回通道。retrieve 只返回 point id，不取正文。"""

    def __init__(self,
                 client,
                 collection_name: str,
                 index: Optional[BM25Index] = None,
                 page_size: int = 256):
        """
        :param client: 已构造好的 QdrantClient（注入复用）
        :param collection_name: 检索的集合名
        :param index: 可选的已建好 BM25Index（测试可直接注入假索引）；不传则从库中全量构建
        :param page_size: scroll 翻页时每页拉取的点数
        """
        self._client = client
        self._collection_name = collection_name
        self._page_size = page_size
        # 注入了 index 就直接用（便于单测）；否则从 Qdrant 全量读出 chunk 建内存索引
        self._index = index if index is not None else self._build_index()

    def _build_index(self) -> BM25Index:
        """scroll 全量读取 (point.id, content)，构建内存 BM25 倒排索引。"""
        docs = []
        offset = None
        try:
            while True:
                points, next_offset = self._client.scroll(
                    collection_name=self._collection_name,
                    limit=self._page_size,
                    with_vectors=False,
                    offset=offset,
                )
                for point in points:
                    content = (point.payload or {}).get("content", "")
                    if content:  # 空正文不入索引
                        docs.append((point.id, content))
                if next_offset is None:
                    break
                offset = next_offset
        except Exception as e:
            raise RetrievalError(
                f"构建 BM25 索引失败，请检查知识库是否损坏 / 集合名是否正确。\n"
                f"原始错误: {e}"
            )

        index = BM25Index()
        index.build(docs)
        logger.info(f"BM25 索引构建完成，共 {len(docs)} 个 chunk，集合: {self._collection_name}")
        return index

    def retrieve(self, query: str, top_n: int) -> List[DocId]:
        # BM25Index.search 返回 [(id, 分数)]，召回器只保留 id（名次即 BM25 相关性序）
        return [doc_id for doc_id, _score in self._index.search(query, top_n)]
