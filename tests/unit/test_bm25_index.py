"""
测试 core/bm25_index.py - 中文分词、内存倒排索引与 BM25 打分

纯算法测试：不连 Qdrant、不调 embedding / LLM。
为避免依赖 jieba 对具体句子的切分结果，文档用"受控重复词"构造，
让排序差异稳定地来自词频与稀有度，而非具体切词。
"""
import pytest
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from core.bm25_index import tokenize, BM25Index


@pytest.mark.unit
class TestTokenize:
    """测试 tokenize 分词与清洗"""

    def test_english_lowercased(self):
        """英文统一小写"""
        tokens = tokenize("RAG ReAct")
        assert "rag" in tokens and "react" in tokens
        assert all(t == t.lower() for t in tokens)

    def test_punctuation_filtered(self):
        """纯标点 / 全角逗号被过滤，但汉字与英文保留"""
        tokens = tokenize("评估，RAG。--")
        assert "评估" in tokens
        assert "rag" in tokens
        assert "，" not in tokens and "。" not in tokens and "--" not in tokens

    def test_empty_input(self):
        """空字符串返回空列表"""
        assert tokenize("") == []

    def test_search_mode_keeps_subwords(self):
        """搜索引擎模式：长词与其细粒度子词都应保留（提升召回）"""
        tokens = tokenize("检索质量评估")
        # 细粒度词存在（不强制断言长词形态，聚焦"子词被保留"这一检索诉求）
        assert "检索" in tokens and "评估" in tokens


@pytest.mark.unit
class TestBM25IndexBuild:
    """测试索引构建"""

    def test_build_stats(self):
        """build 后 doc_len / avgdl 统计正确"""
        idx = BM25Index()
        # 文档0：苹果 重复4次（4个词）；文档1：香蕉 橘子 各1次（2个词）
        idx.build([(0, "苹果 苹果 苹果 苹果"), (1, "香蕉 橘子")])
        assert idx.doc_len == {0: 4, 1: 2}
        assert idx.avgdl == 3.0

    def test_rebuild_resets_index(self):
        """重复 build 应全量刷新，不残留旧文档"""
        idx = BM25Index()
        idx.build([(0, "苹果 苹果")])
        idx.build([(1, "香蕉 香蕉")])
        # 旧文档 0 不应再被召回
        assert idx.search("苹果", 5) == []
        assert idx.search("香蕉", 5)[0][0] == 1

    def test_empty_corpus_avgdl_zero(self):
        """空库不报错，平均长度为 0"""
        idx = BM25Index()
        idx.build([])
        assert idx.avgdl == 0.0
        assert idx.search("苹果", 5) == []


@pytest.mark.unit
class TestBM25IndexSearch:
    """测试 BM25 召回与排序"""

    def test_term_frequency_ranks_higher(self):
        """同一词出现次数更多的文档排更前"""
        idx = BM25Index()
        idx.build([
            (0, "苹果 香蕉 橘子 葡萄"),          # 苹果 1 次
            (1, "苹果 苹果 苹果 苹果"),          # 苹果 4 次
        ])
        ranked = idx.search("苹果", 2)
        assert ranked[0][0] == 1
        assert [doc_id for doc_id, _ in ranked] == [1, 0]

    def test_rare_term_outranks_common(self):
        """含稀有词的文档，在查询该稀有词时胜出"""
        idx = BM25Index()
        idx.build([
            (0, "检索 检索 检索 检索"),          # 常见：查询里的"检索"只命中它
            (1, "余弦 检索 检索 检索"),          # 含稀有词"余弦"
        ])
        # 查"余弦"：只有文档1含该词
        ranked = idx.search("余弦", 2)
        assert ranked[0][0] == 1

    def test_top_n_truncation(self):
        """top_n 截断生效"""
        idx = BM25Index()
        idx.build([(i, f"苹果 苹果 苹果 苹果") for i in range(5)])
        assert len(idx.search("苹果", 3)) == 3

    def test_unknown_term_returns_empty(self):
        """查询词全库都没有时返回空"""
        idx = BM25Index()
        idx.build([(0, "苹果 苹果"), (1, "香蕉 香蕉")])
        assert idx.search("不存在的词", 3) == []

    def test_returns_id_score_pairs_desc(self):
        """返回 (id, 分数) 且分数降序、非负"""
        idx = BM25Index()
        idx.build([(0, "苹果 香蕉"), (1, "苹果 苹果 苹果")])
        ranked = idx.search("苹果", 2)
        scores = [s for _, s in ranked]
        assert scores == sorted(scores, reverse=True)
        assert all(s >= 0 for s in scores)
