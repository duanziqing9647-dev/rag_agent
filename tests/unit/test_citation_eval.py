"""答案级溯源评估指标测试：编号有效率 + 引用归因准确率"""
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from core.evaluator.judge import (attribution, citation_stats, extract_citation_ids,
                                  split_claim_sentences, support_scores)


CITATIONS = [
    {"index": 1, "doc": "a.md", "section": "RAG", "content": "RAG 是检索增强生成。"},
    {"index": 2, "doc": "b.md", "section": "向量库", "content": "向量库用于相似度检索。"},
]


class FakeClient:
    """固定返回指定打分文本的假 LLM"""

    def __init__(self, reply: str):
        self.reply = reply
        self.prompts = []

    def generate(self, prompt, temperature=0):
        self.prompts.append(prompt)
        return self.reply


@pytest.mark.unit
class TestCitationStats:
    def test_valid_and_invalid_ids(self):
        stats = citation_stats("RAG 很常用 [1]。向量库用于检索 [2][9]。", CITATIONS)
        assert stats["cited_ids"] == [1, 2, 9]
        assert stats["valid_ids"] == [1, 2]
        assert stats["invalid_ids"] == [9]
        assert stats["valid_citation_rate"] == pytest.approx(2 / 3)

    def test_no_citation_scores_zero(self):
        stats = citation_stats("这是一段没有引用的答案。", CITATIONS)
        assert stats["cited_ids"] == []
        assert stats["valid_citation_rate"] == 0.0

    def test_markdown_link_and_chinese_brackets(self):
        # [1](url) 是链接不是引用；【2】是合法引用
        assert extract_citation_ids("见链接 [1](https://x) 和【2】") == [2]


@pytest.mark.unit
class TestSplitClaimSentences:
    def test_citation_after_period_joins_previous_sentence(self):
        # 模型写成"结论。[1]"，[1] 不能单独成句
        sentences = split_claim_sentences("RAG 很常用。[1]\n向量库用于检索。[2]")
        assert sentences[0].strip().endswith("[1]")
        assert "RAG 很常用" in sentences[0]
        assert "向量库用于检索" in sentences[1]
        assert len(sentences) == 2

    def test_leading_citation_moves_to_previous_sentence(self):
        # "…token。[1]不同模型…"：编号属于上一句，不能留在下一句开头
        sentences = split_claim_sentences(
            "LLM的上下文窗口是指最大token数量。[1]不同模型的大小不同。[1]")
        assert len(sentences) == 2
        assert sentences[0].strip().startswith("LLM")
        assert sentences[0].strip().endswith("[1]")
        assert not sentences[1].strip().startswith("[1]")
        assert sentences[1].strip().endswith("[1]")

    def test_inline_citation_stays_in_sentence(self):
        sentences = split_claim_sentences("RAG 很常用 [1]。下一句。")
        assert len(sentences) == 2
        assert "[1]" in sentences[0]


@pytest.mark.unit
class TestSupportScores:
    """确定性支撑度：不调 LLM，同一输入结果固定"""

    def test_verbatim_sentence_scores_high(self):
        result = support_scores("RAG 是检索增强生成。", CITATIONS)
        assert result["total"] == 0  # 句子没有引用编号，不参与判断

    def test_supported_and_unsupported_pairs(self):
        answer = ("向量库用于相似度检索 [2]。今天天气很好，适合出去散步 [1]。")
        result = support_scores(answer, CITATIONS)
        assert result["total"] == 2
        by_cid = {p["citation"]: p for p in result["pairs"]}
        assert by_cid[2]["coverage"] > 0.8
        assert by_cid[1]["coverage"] < 0.3
        assert 0.3 < result["score"] < 0.6
        assert result["supported_rate"] == pytest.approx(0.5)

    def test_invalid_citation_counted(self):
        result = support_scores("RAG 很常用 [9]。", CITATIONS)
        assert result["invalid_pairs"] == 1
        assert result["pairs"] == []

    def test_code_fence_and_lead_in_excluded(self):
        """代码块和引导句不计入支撑度分母"""
        answer = ("方法如下：\n```python\nprint('x')\n```\n向量库用于相似度检索 [2]。")
        result = support_scores(answer, CITATIONS)
        assert result["total"] == 1
        assert result["pairs"][0]["citation"] == 2
        assert result["pairs"][0]["coverage"] > 0.8

    def test_same_input_same_score(self):
        answer = "RAG 是检索增强生成 [1]。"
        assert support_scores(answer, CITATIONS)["score"] == support_scores(answer, CITATIONS)["score"]


@pytest.mark.unit
class TestAttribution:
    def test_per_citation_pair_accuracy(self):
        client = FakeClient("1:1\n2:0")
        result = attribution(
            "什么是 RAG？",
            "RAG 很常用 [1]。向量库用于检索 [2]。",
            CITATIONS,
            client,
        )
        assert result["total"] == 2
        assert result["supported"] == 1
        assert result["accuracy"] == pytest.approx(0.5)
        assert result["unparsed"] == 0

    def test_invalid_citation_counts_as_unsupported_without_llm(self):
        class Boom:
            def generate(self, *a, **k):
                raise AssertionError("无效编号不应送 LLM")

        result = attribution("问题", "这句话引用了不存在的来源 [9]。", [], Boom())
        assert result["total"] == 1
        assert result["supported"] == 0
        assert result["accuracy"] == 0.0
        assert result["invalid_pairs"] == 1

    def test_no_citation_returns_zero(self):
        result = attribution("问题", "没有引用。", CITATIONS, FakeClient("1:1"))
        assert result["total"] == 0
        assert result["accuracy"] == 0.0

    def test_unparsed_judge_output_marks_zero(self):
        result = attribution("问题", "RAG 很常用 [1]。", CITATIONS, FakeClient("无法判断"))
        assert result["total"] == 1
        assert result["supported"] == 0
        assert result["unparsed"] == 1
