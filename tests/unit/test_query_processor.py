"""
测试 core/query_processor.py - 意图分类与问题分解
"""
import os
import sys
from unittest.mock import Mock

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from core.query_processor import QueryProcessor, INTENTS


@pytest.fixture
def qp():
    """QueryProcessor 实例（Mock LLM）"""
    llm = Mock()
    return QueryProcessor(llm, max_sub_questions=3)


@pytest.mark.unit
class TestClassify:
    """意图分类测试"""

    def test_classify_factual_query(self, qp):
        qp.llm.chat.return_value = "factual_query"
        assert qp.classify("什么是 RAG？") == "factual_query"

    def test_classify_comparison(self, qp):
        qp.llm.chat.return_value = "comparison"
        assert qp.classify("A 和 B 有什么区别？") == "comparison"

    def test_classify_chitchat_with_punctuation(self, qp):
        # LLM 输出带标点也能宽松匹配
        qp.llm.chat.return_value = "chitchat。"
        assert qp.classify("你好呀") == "chitchat"

    def test_classify_llm_failure_falls_back(self, qp):
        # LLM 抛异常时兜底为 factual_query
        qp.llm.chat.side_effect = TimeoutError("timeout")
        assert qp.classify("问题") == "factual_query"

    def test_classify_unrecognized_output_falls_back(self, qp):
        # LLM 返回乱码时兜底为 factual_query
        qp.llm.chat.return_value = "我不知道你在说什么"
        assert qp.classify("问题") == "factual_query"


@pytest.mark.unit
class TestDecompose:
    """问题分解测试"""

    def test_decompose_chitchat_returns_original(self, qp):
        # 闲聊不分解，也不调用 LLM
        result = qp.decompose("你好", "chitchat")
        assert result == ["你好"]
        qp.llm.chat.assert_not_called()

    def test_decompose_single_question(self, qp):
        # 单点问题返回单元素列表
        qp.llm.chat.return_value = '["什么是 RAG？"]'
        assert qp.decompose("什么是 RAG？", "factual_query") == ["什么是 RAG？"]

    def test_decompose_complex_question(self, qp):
        # 复合问题拆成多个子问题
        qp.llm.chat.return_value = '["RAG 的优点", "RAG 的缺点"]'
        assert qp.decompose("RAG 的优缺点？", "comparison") == ["RAG 的优点", "RAG 的缺点"]

    def test_decompose_json_fence_parsing(self, qp):
        # 处理 ```json 围栏包裹的输出
        qp.llm.chat.return_value = '```json\n["优点", "缺点"]\n```'
        assert qp.decompose("RAG 的优缺点？", "factual_query") == ["优点", "缺点"]

    def test_decompose_truncates_to_max(self, qp):
        # 超出 max_sub_questions 的子问题被裁剪
        qp.llm.chat.return_value = '["1", "2", "3", "4", "5"]'
        assert qp.decompose("复杂问题", "factual_query") == ["1", "2", "3"]

    def test_decompose_invalid_json_falls_back(self, qp):
        # LLM 返回非 JSON 时退回原问题
        qp.llm.chat.return_value = "不能拆"
        assert qp.decompose("RAG 的优缺点？", "factual_query") == ["RAG 的优缺点？"]

    def test_decompose_llm_failure_falls_back(self, qp):
        # LLM 抛异常时退回原问题
        qp.llm.chat.side_effect = ConnectionError("fail")
        assert qp.decompose("RAG 的优缺点？", "factual_query") == ["RAG 的优缺点？"]
