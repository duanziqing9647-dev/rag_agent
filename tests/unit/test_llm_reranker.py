"""
测试 core/retrievers/llm_reranker.py - LLM 重排序召回器

全部假依赖（假内层召回器 / 假 Qdrant / 假 LLM），不连库、不调真实模型、不花钱。
"""
import pytest
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from core.retrievers.base import BaseRetriever
from core.retrievers.llm_reranker import (
    RerankingRetriever, _build_prompt, _parse_ranking,
)
from utils.exceptions import RetrievalError


# ============ 测试用假对象 ============

class _ListRetriever(BaseRetriever):
    """返回固定 id 列表，并记录每次被要求的 top_n（用于断言粗排取了多少候选）。"""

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


class _Record:
    def __init__(self, point_id, content):
        self.id = point_id
        self.payload = {"content": content}


class _FakeClient:
    """假 Qdrant：retrieve 按 id 回正文，可配置抛错。"""

    def __init__(self, contents_by_id=None, exc=None):
        self._contents = contents_by_id or {}
        self._exc = exc
        self.last_ids = None

    def retrieve(self, collection_name, ids, with_payload, with_vectors):
        self.last_ids = list(ids)
        if self._exc:
            raise self._exc
        return [_Record(i, self._contents.get(i, f"正文{i}")) for i in ids]


class _FakeLLM:
    """假 LLM：返回固定文本，记录调用次数与收到的 prompt。"""

    def __init__(self, response):
        self._response = response
        self.calls = 0
        self.last_messages = None

    def chat(self, messages, temperature=0):
        self.calls += 1
        self.last_messages = messages
        return self._response


class _BoomLLM:
    def __init__(self, exc):
        self._exc = exc

    def chat(self, messages, temperature=0):
        raise self._exc


# ============ _parse_ranking 健壮解析 ============

@pytest.mark.unit
class TestParseRanking:
    def test_normal_json(self):
        assert _parse_ranking('{"ranked": [3, 1, 2]}', 3) == [3, 1, 2]

    def test_tolerates_markdown_fence_and_prose(self):
        """带 ```json 代码块标记和前后废话，仍能抠出 JSON"""
        text = '好的，结果如下：\n```json\n{"ranked": [2, 1]}\n```\n以上。'
        assert _parse_ranking(text, 2) == [2, 1]

    def test_dedup_repeated_numbers(self):
        """重复编号只保留首次出现"""
        assert _parse_ranking('{"ranked": [2, 2, 1]}', 3)[:2] == [2, 1]

    def test_missing_numbers_appended_in_original_order(self):
        """LLM 漏掉的编号按原顺序补到尾部，长度恒为 n"""
        out = _parse_ranking('{"ranked": [3]}', 4)
        assert out[0] == 3
        assert sorted(out) == [1, 2, 3, 4]      # 四个齐全
        assert out[1:] == [1, 2, 4]             # 缺失的按原序补齐

    def test_out_of_range_filtered(self):
        """越界编号被过滤，其余保留"""
        out = _parse_ranking('{"ranked": [5, 0, 2, 1]}', 2)
        assert sorted(out) == [1, 2]
        assert out[0] == 2

    def test_bool_not_treated_as_number(self):
        """True 不能被当成编号 1（bool 是 int 子类的坑）"""
        out = _parse_ranking('{"ranked": [true, 2]}', 2)
        assert out[0] == 2 and 1 in out

    def test_garbage_returns_original_order(self):
        """完全无法解析 -> 原顺序 [1..n]，不抛错"""
        assert _parse_ranking("我无法判断这些片段", 3) == [1, 2, 3]

    def test_broken_json_returns_original_order(self):
        assert _parse_ranking('{"ranked": [1, 2', 3) == [1, 2, 3]


# ============ _build_prompt ============

@pytest.mark.unit
class TestBuildPrompt:
    def test_contains_query_numbering_and_all_texts(self):
        p = _build_prompt("什么是 RAG？",
                          [(1, 10, "第一段"), (2, 11, "第二段")], max_chars=300)
        assert "什么是 RAG？" in p
        assert "[1] 第一段" in p and "[2] 第二段" in p
        assert "2" in p                       # 提示词告知总数 n=2

    def test_truncates_long_chunk(self):
        p = _build_prompt("q", [(1, 0, "字" * 500)], max_chars=10)
        assert "[1] " + "字" * 10 + "…" in p
        assert "字" * 500 not in p

    def test_newlines_flattened(self):
        p = _build_prompt("q", [(1, 0, "第一行\n第二行\r\n第三行")], max_chars=300)
        assert "\n第二行" not in p.split("候选片段：", 1)[1]


# ============ RerankingRetriever.retrieve ============

@pytest.mark.unit
class TestRerankingRetriever:
    def test_skips_llm_when_candidates_not_more_than_topn(self):
        """候选数 <= top_n：直接返回，不调 LLM（省钱）"""
        inner = _ListRetriever([7, 8])
        llm = _FakeLLM('{"ranked": [2, 1]}')
        r = RerankingRetriever(inner, _FakeClient(), "col", llm, candidate_n=10)
        assert r.retrieve("q", 3) == [7, 8]
        assert llm.calls == 0

    def test_normal_rerank_reorders_ids(self):
        """正常精排：LLM 给的编号顺序正确映射回内层 id"""
        inner = _ListRetriever([10, 11, 12, 13])     # 编号1->id10 ... 编号4->id13
        client = _FakeClient({i: f"正文{i}" for i in range(10, 14)})
        llm = _FakeLLM('{"ranked": [4, 2, 3, 1]}')  # 最相关是编号4=id13
        r = RerankingRetriever(inner, client, "col", llm, candidate_n=4)
        assert r.retrieve("q", 3) == [13, 11, 12]
        # 内层按 candidate_n(=4) 取候选
        assert inner.calls == [4]

    def test_top1_anchor_keeps_rerank_top1_and_fills_recall_order(self):
        """重排把 id13 顶到第一；其余槽位回填召回原序 [10,11,12,13]"""
        inner = _ListRetriever([10, 11, 12, 13])
        client = _FakeClient({i: f"正文{i}" for i in range(10, 14)})
        llm = _FakeLLM('{"ranked": [4, 3, 2, 1]}')
        r = RerankingRetriever(inner, client, "col", llm,
                               candidate_n=4, top1_anchor=True)

        assert r.retrieve("q", 3) == [13, 10, 11]
        assert llm.calls == 1

    def test_top1_anchor_top_n_1(self):
        inner = _ListRetriever([10, 11, 12, 13])
        llm = _FakeLLM('{"ranked": [4, 3, 2, 1]}')
        r = RerankingRetriever(inner, _FakeClient({i: f"正文{i}" for i in range(10, 14)}),
                               "col", llm, candidate_n=4, top1_anchor=True)

        assert r.retrieve("q", 1) == [13]

    def test_top1_anchor_fallback_excludes_footer(self):
        """回填顺序应使用页脚过滤后的候选，不能把页脚又填回来"""
        inner = _ListRetriever([1, 2, 3, 4])
        client = _FakeClient({1: '（完）【编辑：某】', 2: '答案A', 3: '答案B', 4: '答案C'})
        llm = _FakeLLM('{"ranked": [1, 2, 3]}')
        r = RerankingRetriever(inner, client, "col", llm, candidate_n=4,
                               filter_footers=True, top1_anchor=True)

        # 过滤后候选顺序 [2,3,4]，重排 identity 后榜首为 2，其余回填 3、4
        assert r.retrieve("q", 2) == [2, 3]

    def test_inner_called_with_at_least_top_n(self):
        """candidate_n 小于 top_n 时，粗排至少取 top_n 个"""
        inner = _ListRetriever([1, 2, 3, 4, 5])
        llm = _FakeLLM('{"ranked": [1, 2, 3, 4, 5]}')
        r = RerankingRetriever(inner, _FakeClient(), "col", llm, candidate_n=2)
        r.retrieve("q", 4)
        assert inner.calls == [4]

    def test_llm_failure_falls_back_to_original_order(self):
        """LLM 调用异常：退回内层原序，不抛错"""
        inner = _ListRetriever([10, 11, 12, 13])
        r = RerankingRetriever(inner, _FakeClient(), "col",
                               _BoomLLM(RuntimeError("rate limit")), candidate_n=4)
        assert r.retrieve("q", 3) == [10, 11, 12]

    def test_client_failure_falls_back_to_original_order(self):
        """回库取正文异常：同样退回原序"""
        inner = _ListRetriever([10, 11, 12, 13])
        client = _FakeClient(exc=RuntimeError("db down"))
        r = RerankingRetriever(inner, client, "col",
                               _FakeLLM('{"ranked":[1,2,3,4]}'), candidate_n=4)
        assert r.retrieve("q", 3) == [10, 11, 12]

    def test_unparseable_llm_output_falls_back(self):
        """LLM 返回废话导致解析失败：经补齐后等价原序，截 top_n"""
        inner = _ListRetriever([10, 11, 12, 13])
        r = RerankingRetriever(inner, _FakeClient(), "col",
                               _FakeLLM("抱歉我无法判断"), candidate_n=4)
        assert r.retrieve("q", 2) == [10, 11]

    def test_empty_candidates(self):
        """内层一个候选都没有：直接返回空，不调 LLM"""
        inner = _ListRetriever([])
        llm = _FakeLLM('{"ranked": []}')
        r = RerankingRetriever(inner, _FakeClient(), "col", llm)
        assert r.retrieve("q", 3) == []
        assert llm.calls == 0

    def test_is_base_retriever(self):
        r = RerankingRetriever(_ListRetriever([]), _FakeClient(), "c", _FakeLLM("{}"))
        assert isinstance(r, BaseRetriever)

@pytest.mark.unit
def test_optional_footer_filter_preserves_short_answers_and_maps_ranking():
    inner = _ListRetriever([1, 2, 3, 4])
    client = _FakeClient({1: '（完）【编辑：张三】', 2: '答案是 42。', 3: '这是正文。', 4: '正文（完）【编辑：李四】'})
    llm = _FakeLLM('{"ranked": [3, 1, 2]}')
    reranker = RerankingRetriever(inner, client, 'col', llm, candidate_n=4, filter_footers=True)
    assert reranker.retrieve('q', 2) == [4, 2]
    prompt = llm.last_messages[0]['content']
    assert '[1] 答案是 42。' in prompt
    assert '[3] 正文（完）【编辑：李四】' in prompt
    assert '[1] （完）' not in prompt

@pytest.mark.unit
def test_footer_filter_keeps_available_valid_candidates_without_llm():
    inner = _ListRetriever([1, 2, 3])
    client = _FakeClient({1: '(完)【编辑：某某】', 2: '有效答案', 3: '另一条答案'})
    llm = _FakeLLM('{}')
    reranker = RerankingRetriever(inner, client, 'col', llm, candidate_n=3, filter_footers=True)
    assert reranker.retrieve('q', 2) == [2, 3]
    assert llm.calls == 0

@pytest.mark.unit
def test_footer_filter_runs_even_when_candidate_count_is_small():
    reranker = RerankingRetriever(_ListRetriever([1, 2]), _FakeClient({1: '（完）【编辑：某】', 2: '有用答案'}), 'col', _FakeLLM('{}'), filter_footers=True)
    assert reranker.retrieve('q', 3) == [2]
