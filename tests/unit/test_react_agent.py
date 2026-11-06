import os
import sys
from unittest.mock import Mock, patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from agent.react_agent import ReActAgent

@pytest.fixture
def agent():
    return ReActAgent(Mock(), Mock(), max_iterations=2)

@pytest.mark.unit
class TestReActAgent:
    def test_init_preserves_dependencies_and_empty_history(self):
        llm, tools = Mock(), Mock()
        current = ReActAgent(llm, tools, max_iterations=3)
        assert current.llm is llm
        assert current.tools is tools
        assert current.max_iterations == 3
        assert current.history == []

    def test_parse_action_with_json_input(self, agent):
        result = agent._parse_action("Thought: 查询\nAction: search\nAction Input: {\"query\": \"RAG\"}")
        assert result == {"tool": "search", "args": {"query": "RAG"}}

    def test_parse_action_without_input_uses_empty_dict(self, agent):
        assert agent._parse_action("Action: current_time") == {"tool": "current_time", "args": {}}

    def test_parse_action_invalid_json_returns_error(self, agent):
        result = agent._parse_action("Action: search\nAction Input: {query: RAG}")
        assert result["tool"] == "search"
        assert result["args"] is None
        assert "JSON格式错误" in result["error"]

    def test_parse_action_without_action_returns_none(self, agent):
        assert agent._parse_action("Final Answer: 已完成") is None

    def test_parse_action_with_json_fence(self, agent):
        # 支持 ```json 围栏包裹的 Action Input
        text = "Thought: 查询\nAction: search\nAction Input: ```json\n{\"query\": \"RAG\"}\n```"
        assert agent._parse_action(text) == {"tool": "search", "args": {"query": "RAG"}}

    def test_parse_action_nested_action_input_unwraps(self, agent):
        # 模型输出套层结构 {"Action":..., "Action Input": {...}} 时提取内层参数
        text = ("Action: search\nAction Input: "
                "{\"Action\": \"search\", \"Action Input\": {\"query\": \"RAG\"}}")
        assert agent._parse_action(text) == {"tool": "search", "args": {"query": "RAG"}}

    def test_parse_action_ignores_trailing_noise(self, agent):
        # Action Input 后跟随多余文本（如复读示例）时，只解析首个完整 JSON
        text = ("Action: search\nAction Input: {\"query\": \"RAG\"}\n"
                "[系统执行工具，返回 Observation: 无关内容]")
        assert agent._parse_action(text) == {"tool": "search", "args": {"query": "RAG"}}

    def test_parse_final_answer(self, agent):
        assert agent._parse_final_answer("Thought: 总结\nFinal Answer:  最终结果  ") == "最终结果"

    def test_prompt_requires_numbered_citations(self, agent):
        """Prompt 需要明确要求答案使用 Observation 里的 [n] 编号"""
        agent.tools.get_tool_descriptions.return_value = "工具名称: knowledge_base"
        prompt = agent._build_initial_prompt("什么是 RAG")
        assert "来源编号" in prompt
        assert "[1]" in prompt
        assert "不得自造编号" in prompt

    @patch("agent.react_agent.logger")
    def test_run_returns_final_answer_without_tool_call(self, logger, agent):
        agent.llm.generate.return_value = "Thought: 已知答案\nFinal Answer: 这是答案"
        agent.tools.get_tool_descriptions.return_value = "没有可用工具"
        result = agent.run("问题")
        assert result == "这是答案"
        agent.llm.generate.assert_called_once()
        agent.tools.execute.assert_not_called()

    @patch("agent.react_agent.logger")
    def test_run_executes_action_then_returns_answer(self, logger, agent):
        agent.llm.generate.side_effect = [
            "Thought: 查询\nAction: search\nAction Input: {\"query\": \"RAG\"}",
            "Thought: 总结\nFinal Answer: 基于检索结果的答案",
        ]
        agent.tools.get_tool_descriptions.return_value = "工具名称: search"
        agent.tools.execute.return_value = "检索内容"
        result = agent.run("什么是 RAG")
        assert result == "基于检索结果的答案"
        agent.tools.execute.assert_called_once_with("search", {"query": "RAG"})
        assert "Observation: 检索内容\n" in agent.history

    @patch("agent.react_agent.logger")
    def test_run_stops_at_max_iterations(self, logger, agent):
        agent.llm.generate.return_value = "Thought: 还需要继续"
        agent.tools.get_tool_descriptions.return_value = "没有可用工具"
        result = agent.run("无法完成的问题")
        assert result == "抱歉，我无法在限定步骤内完成任务。"
        assert agent.llm.generate.call_count == 2
    
    # ============ 边界情况测试 ============
    
    @patch("agent.react_agent.logger")
    def test_tool_loop_detection(self, logger, agent):
        """测试工具调用死循环检测"""
        # 模拟同一个工具被重复调用
        agent.llm.generate.return_value = "Action: search\nAction Input: {\"query\": \"test\"}"
        agent.tools.get_tool_descriptions.return_value = "search tool"
        agent.tools.execute.return_value = "result"
        
        result = agent.run("问题")
        
        # 应该在 max_iterations 后停止
        assert result == "抱歉，我无法在限定步骤内完成任务。"
        assert agent.llm.generate.call_count == 2
    
    @patch("agent.react_agent.logger")
    def test_llm_returns_malformed_response(self, logger, agent):
        """测试 LLM 返回格式错乱的响应"""
        agent.llm.generate.return_value = "随机文本没有任何格式"
        agent.tools.get_tool_descriptions.return_value = "tools"
        
        result = agent.run("问题")
        
        # 应该在迭代限制后返回失败消息
        assert "无法在限定步骤内完成任务" in result
    
    @patch("agent.react_agent.logger")
    def test_tool_returns_large_result(self, logger, agent):
        """测试工具返回超大结果"""
        large_result = "x" * 100000  # 100KB 文本
        agent.llm.generate.side_effect = [
            "Action: search\nAction Input: {\"query\": \"test\"}",
            "Final Answer: 完成"
        ]
        agent.tools.get_tool_descriptions.return_value = "search"
        agent.tools.execute.return_value = large_result
        
        result = agent.run("问题")
        
        # 应该能处理大结果并完成
        assert result == "完成"
        # 大结果应该在Observation中
        assert any(large_result in h for h in agent.history)
    
    @patch("agent.react_agent.logger")
    def test_empty_query_handling(self, logger, agent):
        """测试空查询输入"""
        agent.llm.generate.return_value = "Final Answer: 无法回答空问题"
        agent.tools.get_tool_descriptions.return_value = "tools"
        
        result = agent.run("")
        
        # 应该有返回值（不崩溃）
        assert isinstance(result, str)
    
    @patch("agent.react_agent.logger")
    def test_tool_execution_failure_handling(self, logger, agent):
        """测试工具执行失败的处理"""
        agent.llm.generate.side_effect = [
            "Action: search\nAction Input: {\"query\": \"test\"}",
            "Final Answer: 工具失败，无法完成"
        ]
        agent.tools.get_tool_descriptions.return_value = "search"
        agent.tools.execute.side_effect = Exception("工具执行失败")
        
        # 应该捕获异常并继续
        result = agent.run("问题")
        
        # 检查结果是否有效
        assert isinstance(result, str)
        # 检查是否有错误信息被记录到 history
        assert any("错误" in h or "失败" in h for h in agent.history)


# ============ Query 处理器集成测试 ============

@pytest.mark.unit
class TestQueryProcessorIntegration:
    @patch("agent.react_agent.logger")
    def test_chitchat_intent_skips_retrieval(self, logger, mock_query_processor, make_react_agent):
        """闲聊意图：不触发任何检索，直接返回闲聊应答"""
        llm = Mock()
        mock_query_processor.classify.return_value = "chitchat"
        agent = make_react_agent(llm, mock_query_processor)

        result = agent.run("你好")

        assert result == llm.generate.return_value
        agent.tools.execute.assert_not_called()
        mock_query_processor.decompose.assert_not_called()
        mock_query_processor.rewrite.assert_not_called()

    @patch("agent.react_agent.logger")
    def test_rewritten_query_injected_into_prompt(self, logger, mock_query_processor, make_react_agent):
        """查询改写：改写词注入【推荐检索查询】并用于检索"""
        llm = Mock()
        mock_query_processor.classify.return_value = "factual_query"
        mock_query_processor.decompose.return_value = ["什么是 RAG"]
        mock_query_processor.rewrite.return_value = ["RAG 的定义", "RAG 的工作原理"]
        agent = make_react_agent(llm, mock_query_processor)

        llm.generate.side_effect = [
            'Thought: 查询\nAction: knowledge_base\nAction Input: {"query": "RAG 的定义"}',
            "Thought: 总结\nFinal Answer: 基于检索结果的答案",
        ]
        agent.tools.execute.return_value = "RAG 相关内容"

        result = agent.run("中标知识库查询")

        assert result == "基于检索结果的答案"
        # 改写词注入到首轮完整上下文（initial_prompt），而非 self.history
        first_context = llm.generate.call_args_list[0][0][0]
        assert "【推荐检索查询】" in first_context
        assert "RAG 的定义" in first_context
        agent.tools.execute.assert_called_once_with("knowledge_base", {"query": "RAG 的定义"})


# ============ 多轮对话记忆集成测试 ============

@pytest.mark.unit
class TestContextIntegration:
    @patch("agent.react_agent.logger")
    def test_multi_turn_history_injected_into_prompt(self, logger, mock_query_processor, make_react_agent):
        """多轮对话：上一轮问答被注入到本轮 Prompt"""
        from core.context_manager import SlidingWindowContext
        cm = SlidingWindowContext(window_size=5)
        cm.add("什么是RAG", "RAG是检索增强生成")

        llm = Mock()
        # 本用例只验证记忆注入，故关掉意图/改写，避免多变量干扰
        mock_query_processor.intent_enabled = False
        mock_query_processor.decomposition_enabled = False
        mock_query_processor.rewrite_enabled = False
        agent = make_react_agent(llm, mock_query_processor)
        agent.context_manager = cm

        llm.generate.side_effect = ["Thought: 总结\nFinal Answer: 基于历史与库的回答"]
        agent.tools.get_tool_descriptions.return_value = "search"

        result = agent.run("RAG有什么应用")

        first_context = llm.generate.call_args_list[0][0][0]
        assert result == "基于历史与库的回答"
        assert "【对话历史】" in first_context
        assert "什么是RAG" in first_context
        assert "RAG是检索增强生成" in first_context
