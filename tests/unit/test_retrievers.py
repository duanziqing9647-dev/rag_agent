"""
测试 core/retrievers/ - 统一接口与三种召回器

全部使用假依赖（假 client / 假召回器 / 假索引），不连 Qdrant、不调 embedding。
"""
import pytest
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from core.retrievers.base import BaseRetriever
from core.retrievers.vector_retriever import VectorRetriever
from core.retrievers.bm25_retriever import BM25Retriever
from core.retrievers.hybrid_retriever import HybridRetriever, _rrf_fuse
from utils.exceptions import RetrievalError


# ============ 测试用假对象 ============

class _Hit:
    def __init__(self, point_id):
        self.id = point_id


class _Resp:
    def __init__(self, ids):
        self.points = [_Hit(i) for i in ids]


class _FakeQdrantClient:
    """假 Qdrant：记录调用参数，按脚本返回 query_points / scroll。"""

    def __init__(self, query_ids=None, query_exc=None, scroll_pages=None, scroll_exc=None):
        self._query_ids = query_ids or []
        self._query_exc = query_exc
        self._scroll_pages = scroll_pages
        self._scroll_exc = scroll_exc
        self._page_idx = 0
        self.query_kwargs = None

    def query_points(self, collection_name, query, limit):
        self.query_kwargs = (collection_name, query, limit)
        if self._query_exc:
            raise self._query_exc
        return _Resp(self._query_ids[:limit])

    def scroll(self, collection_name, limit, with_vectors, offset):
        if self._scroll_exc:
            raise self._scroll_exc
        page = self._scroll_pages[self._page_idx]
        self._page_idx += 1
        return page


class _Point:
    def __init__(self, point_id, content):
        self.id = point_id
        self.payload = {"content": content} if content is not None else {}


class _StaticIndex:
    """可控的假 BM25Index：search 返回固定 (id, 分) 列表。"""

    def __init__(self, ranked):
        self._ranked = ranked
        self.last_top_n = None

    def search(self, query, top_n):
        self.last_top_n = top_n
        return self._ranked[:top_n]


class _ListRetriever(BaseRetriever):
    """返回固定 id 列表的假召回器，并记录收到的 top_n。"""

    def __init__(self, ids):
        self._ids = ids
        self.calls = []

    def retrieve(self, query, top_n):
        self.calls.append(top_n)
        return self._ids[:top_n]


class _BoomRetriever(BaseRetriever):
    def __init__(self, exc):
        self._exc = exc

    def retrieve(self, query, top_n):
        raise self._exc


# ============ BaseRetriever 接口契约 ============

@pytest.mark.unit
class TestBaseContract:
    def test_cannot_instantiate_base(self):
        """抽象基类自身不可实例化"""
        with pytest.raises(TypeError):
            BaseRetriever()

    def test_subclass_without_retrieve_rejected(self):
        """子类不实现 retrieve，实例化即报错"""
        class Bad(BaseRetriever):
            pass
        with pytest.raises(TypeError):
            Bad()


# ============ VectorRetriever ============

@pytest.mark.unit
class TestVectorRetriever:
    def test_returns_ids_in_order_and_passes_args(self):
        """返回 id 保序，limit 与注入向量正确透传"""
        client = _FakeQdrantClient(query_ids=[5, 18, 9, 22])
        vr = VectorRetriever(client, "col_x", embedder=lambda q: [0.1, 0.2])
        ids = vr.retrieve("问题", 3)
        assert ids == [5, 18, 9]
        # collection / 向量 / limit 透传
        assert client.query_kwargs == ("col_x", [0.1, 0.2], 3)

    def test_is_base_retriever(self):
        vr = VectorRetriever(_FakeQdrantClient(), "c", embedder=lambda q: [])
        assert isinstance(vr, BaseRetriever)

    def test_collection_missing_raises_retrieval_error(self):
        vr = VectorRetriever(
            _FakeQdrantClient(query_exc=ValueError("collection does not exist")),
            "c", embedder=lambda q: [1])
        with pytest.raises(RetrievalError) as ei:
            vr.retrieve("q", 2)
        assert "不存在" in str(ei.value)

    def test_dimension_mismatch_raises_retrieval_error(self):
        vr = VectorRetriever(
            _FakeQdrantClient(query_exc=ValueError("dimension mismatch 768 vs 1024")),
            "c", embedder=lambda q: [1])
        with pytest.raises(RetrievalError) as ei:
            vr.retrieve("q", 2)
        assert "维度" in str(ei.value)


# ============ BM25Retriever ============

@pytest.mark.unit
class TestBM25Retriever:
    def test_injected_index_returns_only_ids(self):
        """注入假索引：retrieve 只取 id、丢掉分数、保序"""
        r = BM25Retriever(client=None, collection_name="c",
                          index=_StaticIndex([(18, 4.6), (9, 3.1), (5, 1.0)]))
        assert r.retrieve("q", 2) == [18, 9]

    def test_build_from_scroll_paginates_and_filters_empty(self):
        """从 scroll 翻页建索引：两页合并、空正文 chunk 不入索引、可被关键词命中"""
        pages = [
            ([_Point(0, "检索 质量 评估 指标"), _Point(1, "")], "off1"),
            ([_Point(2, "工具 设计 原则")], None),
        ]
        r = BM25Retriever(_FakeQdrantClient(scroll_pages=pages), "col", page_size=2)
        # 含"工具"的只有 chunk2
        assert r.retrieve("工具 设计 原则", 3)[0] == 2
        # chunk1 正文为空，不应被任何词召回
        assert 1 not in r.retrieve("检索", 5)

    def test_scroll_failure_raises_retrieval_error(self):
        with pytest.raises(RetrievalError):
            BM25Retriever(_FakeQdrantClient(scroll_exc=RuntimeError("boom")), "c")

    def test_is_base_retriever(self):
        r = BM25Retriever(client=None, collection_name="c", index=_StaticIndex([]))
        assert isinstance(r, BaseRetriever)


# ============ HybridRetriever + RRF ============

@pytest.mark.unit
class TestRrfFuse:
    def test_consensus_wins_and_single_channel_kept(self):
        """两路都靠前的夺冠，只一路有的也保留，按 top_k 截断"""
        out = _rrf_fuse([[5, 18, 9], [18, 17, 9]], 3)
        assert out[0] == 18                 # 共识
        assert len(out) == 3
        assert set(out) <= {5, 18, 9, 17}  # 单路候选也在候选集中

    def test_known_small_case(self):
        assert _rrf_fuse([[1, 3, 0, 2], [3, 2, 0]], 3) == [3, 2, 0]

    def test_empty_lists(self):
        assert _rrf_fuse([[], []], 3) == []


@pytest.mark.unit
class TestHybridRetriever:
    def test_two_channels_called_with_recall_n_and_fused(self):
        """两路各取 recall_n，融合后截 top_n"""
        v = _ListRetriever([5, 18, 9, 7])
        b = _ListRetriever([18, 17, 9, 2])
        h = HybridRetriever(v, b, recall_n=4, rrf_c=60)
        out = h.retrieve("q", 3)
        assert v.calls == [4] and b.calls == [4]   # 初召回数透传
        assert out[0] == 18                         # 共识者夺冠
        assert len(out) == 3                        # 截到 top_n

    def test_bm25_failure_falls_back_to_vector(self):
        """BM25 运行期失败：退化为纯向量结果，不抛错"""
        v = _ListRetriever([7, 8, 9])
        h = HybridRetriever(v, _BoomRetriever(RuntimeError("bm25 down")), recall_n=3)
        assert h.retrieve("q", 2) == [7, 8]

    def test_vector_failure_propagates(self):
        """主力向量失败：异常必须上抛，不被降级吞掉"""
        h = HybridRetriever(_BoomRetriever(RetrievalError("集合不存在")),
                            _ListRetriever([1, 2]), recall_n=3)
        with pytest.raises(RetrievalError):
            h.retrieve("q", 2)

    def test_is_base_retriever(self):
        h = HybridRetriever(_ListRetriever([]), _ListRetriever([]))
        assert isinstance(h, BaseRetriever)
