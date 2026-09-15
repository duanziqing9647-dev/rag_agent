"""
SlidingWindowContext 单元测试

覆盖：抽象基类契约强制、滑动窗口淘汰、clear、格式化内容
纯逻辑测试，无外部依赖
"""
import pytest

from core.context_manager import BaseContextStrategy, SlidingWindowContext


def test_base_class_cannot_be_instantiated():
    """抽象基类是契约不是实现，直接实例化必须报错"""
    with pytest.raises(TypeError):
        BaseContextStrategy()


def test_subclass_missing_abstract_methods_cannot_instantiate():
    """漏写任何一个抽象方法，实例化时就暴露（而不是运行时才炸）"""

    class IncompleteStrategy(BaseContextStrategy):
        def add(self, question, answer):
            pass
        # 故意漏掉 get_context 和 clear

    with pytest.raises(TypeError):
        IncompleteStrategy()


def test_empty_context_returns_empty_string():
    """空记忆：初始状态没有历史，返回空串"""
    ctx = SlidingWindowContext()
    assert ctx.get_context() == ""


def test_context_after_adding_one_turn():
    """记录一轮问答后，历史里包含问题、回答和标题说明"""
    ctx = SlidingWindowContext()
    ctx.add("RAG是什么?", "RAG是检索增强生成")
    context = ctx.get_context()
    assert "用户: RAG是什么?" in context
    assert "回答: RAG是检索增强生成" in context
    # 历史块自带标题说明（告诉 LLM 这只是参考）
    assert "对话历史" in context


def test_window_evicts_oldest_when_full():
    """窗口满后最旧一轮被自动挤掉"""
    ctx = SlidingWindowContext(window_size=3)
    for i in range(4):
        ctx.add(f"问题{i}", f"答案{i}")
    context = ctx.get_context()
    assert "问题3" in context        # 最新一轮保留
    assert "问题0" not in context    # 最旧一轮被挤掉
    assert context.count("用户:") == 3  # 窗口内恰好 3 轮，不多不少


def test_clear_empties_context():
    """清空后历史归零"""
    ctx = SlidingWindowContext()
    ctx.add("问题", "答案")
    ctx.clear()
    assert ctx.get_context() == ""
