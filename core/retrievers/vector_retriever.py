"""向量召回器：把问题向量化后在 Qdrant 做近邻检索，返回按语义相关性排好序的 chunk id 列表。

依赖注入：Qdrant client 与向量化函数都从外部传入，本类不创建重资源，
        因此可注入假 client / 假 embedder 做不连库的单元测试。
"""
from typing import Callable, List

from core.bm25_index import DocId
from core.rag_engine import get_embedding
from utils.exceptions import RetrievalError
from utils.logger import get_logger

from .base import BaseRetriever

logger = get_logger(__name__)


class VectorRetriever(BaseRetriever):
    """向量召回通道。retrieve 只返回 point id（保持 query_points 的相关序），不取正文。"""

    def __init__(self,
                 client,
                 collection_name: str,
                 embedder: Callable[[str], List[float]] = get_embedding):
        """
        :param client: 已构造好的 QdrantClient（注入复用，避免同进程多 client 锁冲突）
        :param collection_name: 检索的集合名
        :param embedder: 文本 -> 向量的函数；默认用真实 embedding，测试可替换为假函数
        """
        self._client = client
        self._collection_name = collection_name
        self._embedder = embedder

    def retrieve(self, query: str, top_n: int) -> List[DocId]:
        # 1) 问题向量化
        query_vec = self._embedder(query)

        # 2) 向量近邻检索；异常翻译成与原 RAGTool 一致的友好错误（方案甲）
        try:
            hits = self._client.query_points(
                collection_name=self._collection_name,
                query=query_vec,
                limit=top_n,
            ).points
        except ValueError as e:
            msg = str(e).lower()
            if "not found" in msg or "does not exist" in msg:
                raise RetrievalError(
                    f"知识库集合 '{self._collection_name}' 不存在，请检查：\n"
                    f"1. 是否已运行 build_knowledge_base.py 构建知识库\n"
                    f"2. 集合名称是否正确\n"
                    f"原始错误: {e}"
                )
            elif "dimension" in msg:
                raise RetrievalError(
                    f"查询向量维度与知识库不匹配，请检查：\n"
                    f"1. Embedding 模型是否更改\n"
                    f"2. 是否需要重新构建知识库\n"
                    f"原始错误: {e}"
                )
            raise RetrievalError(f"向量查询失败: {e}")
        except Exception as e:
            raise RetrievalError(
                f"知识库查询失败，请检查：\n"
                f"1. 知识库是否损坏\n"
                f"2. 是否需要重新构建\n"
                f"原始错误: {e}"
            )

        # 3) 只取 id，保留向量相关性从高到低的名次（正文由上层统一回库取）
        return [hit.id for hit in hits]
