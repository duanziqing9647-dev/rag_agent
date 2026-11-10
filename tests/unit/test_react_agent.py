import os
import sys
from unittest.mock import Mock, patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from agent.react_agent import ReActAgent, _strip_citation_marks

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

    def test_prompt_says_no_manual_citation(self, agent):
        """LLM 不再需要主动写来源编号，溯源由后置步骤完成"""
        agent.tools.get_tool_descriptions.return_value = "工具名称: knowledge_base"
        prompt = agent._build_initial_prompt("什么是 RAG")
        assert "不需要写来源编号" in prompt
        assert "不得自造编号" not in prompt

    def test_history_citation_marks_are_stripped(self, agent):
        """历史/长期记忆里的旧编号不能进入本轮 Prompt"""
        assert _strip_citation_marks("旧答案 [1][2] 和【3】") == "旧答案  和"
        agent.tools.get_tool_descriptions.return_value = "工具名称: knowledge_base"
        prompt = agent._build_initial_prompt(
            "问题", history="旧答案 [1][2]", memory_block="旧记忆【3】")
        assert "旧答案 [1][2]" not in prompt
        assert "旧记忆【3】" not in prompt
        assert "旧答案" in prompt and "旧记忆" in prompt

    def test_parse_action_treats_action_final_answer_as_no_action(self, agent):
        """模型把最终答案写成 Action: Final Answer 时，不应误当工具执行"""
        text = ("Thought: 可以直接回答\n"
                "Action: Final Answer\n"
                "Action Input: {\"query\": \"RAG\"}\n"
                "Final Answer: 这是最终答案")
        assert agent._parse_action(text) is None
        assert agent._parse_final_answer(text) == "这是最终答案"

        # 更常见的一种：Action 和 Final Answer 写在同一行
        inline = "Thought: 可以直接回答\nAction: Final Answer: 这是内联最终答案"
        assert agent._parse_action(inline) is None
        assert agent._parse_final_answer(inline) == "这是内联最终答案"

    @patch("agent.react_agent.logger")
    def test_run_returns_final_answer_without_tool_call(self, logger, agent):
        agent.llm.generate.return_value = "Thought: 已知答案\nFinal Answer: 这是答案"
        agent.tools.get_tool_descriptions.return_value = "没有可用工具"
        result = agent.run("问题")
        assert result == "这是答案"
        agent.llm.generate.assert_called_once()
        agent.tools.execute.assert_not_called()

    def test_parse_action_ignores_action_inside_code_fence(self, agent):
        """代码示例里的 Action: xxx 不能当工具调用"""
        text = ("Thought: 参考下面的实现\n```python\n"
                "response = 'Action: {action}'\n"
                "Action: web_search\nAction Input: {\"query\": \"x\"}\n```\n"
                "这段代码展示了 ReAct 的循环。")
        assert agent._parse_action(text) is None

    def test_parse_action_uses_first_action_outside_fence(self, agent):
        """围栏外存在真实 Action 时，取它而不是代码里的示例"""
        text = ("```\nAction: web_search\n```\n"
                "Action: knowledge_base\nAction Input: {\"query\": \"RAG\"}")
        assert agent._parse_action(text) == {"tool": "knowledge_base",
                                            "args": {"query": "RAG"}}

    def test_parse_final_answer_ignores_code_fence(self, agent):
        """代码示例里的 Final Answer 属于演示，不能当本题答案"""
        text = ("```\nThought: 示例问题\n"
                "Final Answer: 2024 年图灵奖获得者是谁\n```\n"
                "这段是 ReAct 示例。")
        assert agent._parse_final_answer(text) is None

    @patch("agent.react_agent.logger")
    def test_ungrounded_answer_is_rejected(self, logger, agent):
        """答案与问题和检索资料都无重合时，视为跑偏，不返回该答案"""
        agent.llm.generate.side_effect = [
            'Action: knowledge_base\nAction Input: {"query": "ReAct 核心循环"}',
            "Final Answer: 2024 年图灵奖获得者是 Avi Wigderson。",
        ]
        agent.tools.get_tool_descriptions.return_value = "knowledge_base"
        agent.tools.execute.return_value = (
            "文档: 03_ReAct_paradigm.md | 章节: ReAct 的核心循环\n"
            "ReAct 循环由 Thought、Action、Observation 三个阶段组成。")

        result = agent.run("ReAct 的核心循环包含哪几个阶段？")

        assert result == "抱歉，我无法在限定步骤内完成任务。"
        assert agent.llm.generate.call_count == 2

    @patch("agent.react_agent.logger")
    def test_final_answer_wins_over_action_in_same_response(self, logger, agent):
        """同一条输出里既有 Action 又有 Final Answer 时，直接采用答案，不再执行工具"""
        agent.llm.generate.return_value = (
            "Thought: 已经有足够信息\n"
            "Action: knowledge_base\n"
            "Action Input: {\"query\": \"RAG\"}\n"
            "Final Answer: RAG 的最终答案")
        agent.tools.get_tool_descriptions.return_value = "工具名称: knowledge_base"

        result = agent.run("什么是 RAG")

        assert result == "RAG 的最终答案"
        agent.tools.execute.assert_not_called()
        assert agent.llm.generate.call_count == 1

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

    @patch("agent.react_agent.logger")
    def test_max_iterations_with_evidence_still_returns_fallback(self, logger, agent):
        """有 Observation 但没形成 Final Answer 时，必须明确失败，不能强行拼答案"""
        agent.llm.generate.side_effect = [
            'Action: knowledge_base\nAction Input: {"query": "RAG"}',
            'Action: knowledge_base\nAction Input: {"query": "RAG"}',
        ]
        agent.tools.get_tool_descriptions.return_value = "knowledge_base"
        agent.tools.execute.return_value = "文档: rag.md | 章节: 定义\nRAG 结合检索与生成。"

        result = agent.run("什么是 RAG")

        assert result == "抱歉，我无法在限定步骤内完成任务。"
        assert agent.llm.generate.call_count == 2
    
    # ============ 边界情况测试 ============
    
    @patch("agent.react_agent.logger")
    def test_last_iteration_prompt_requires_final_answer(self, logger, agent):
        """最后一轮必须提示模型直接输出 Final Answer"""
        agent.llm.generate.return_value = "Thought: 还需要继续"
        agent.tools.get_tool_descriptions.return_value = "没有可用工具"
        agent.run("无法完成的问题")

        last_prompt = agent.llm.generate.call_args_list[-1][0][0]
        assert "【最后一轮】" in last_prompt
        assert "Final Answer" in last_prompt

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
    def test_duplicate_action_skips_execution_and_hints_final_answer(self, logger, agent):
        """重复 (工具, 参数) 只执行一次，后续注入收尾提示"""
        agent.max_iterations = 3
        agent.llm.generate.side_effect = [
            'Action: search\nAction Input: {"query": "RAG"}',
            'Action: search\nAction Input: {"query": "RAG"}',
            "Final Answer: RAG 结合检索与生成",
        ]
        agent.tools.get_tool_descriptions.return_value = "search"
        agent.tools.execute.return_value = "文档: rag.md | 章节: 定义\nRAG 结合检索与生成"

        result = agent.run("什么是 RAG")

        assert result == "RAG 结合检索与生成"
        agent.tools.execute.assert_called_once_with("search", {"query": "RAG"})
        assert any("本轮已调用过" in item for item in agent.history)

    @patch("agent.react_agent.logger")
    def test_different_args_are_not_treated_as_duplicate(self, logger, agent):
        """参数不同则是正常的新检索，不应被拦截"""
        agent.llm.generate.side_effect = [
            'Action: search\nAction Input: {"query": "RAG 定义"}',
            'Action: search\nAction Input: {"query": "RAG 优势"}',
            "Final Answer: RAG 的定义和优势",
        ]
        agent.tools.get_tool_descriptions.return_value = "search"
        agent.tools.execute.return_value = "检索结果"

        agent.run("RAG 是什么")

        assert agent.tools.execute.call_count == 2
    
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


def test_agent_passes_only_current_successful_knowledge_evidence_to_memory():
    llm, tools, memory = Mock(), Mock(), Mock()
    llm.generate.side_effect = [
        'Action: knowledge_base\nAction Input: {"query": "RAG"}',
        'Final Answer: RAG 是检索增强生成',
        'Final Answer: 无需检索的回答',
    ]
    tools.execute.return_value = '文档: rag.md | 章节: 定义\nRAG 结合检索与生成。'
    agent = ReActAgent(llm, tools, long_term_memory=memory)
    agent.run('什么是 RAG')
    assert 'RAG 结合检索与生成' in memory.maybe_store.call_args.kwargs['evidence']
    agent.run('另一个问题')
    assert memory.maybe_store.call_args.kwargs['evidence'] == ''


@pytest.mark.parametrize('result', ['知识库中没有找到相关信息', '查询输入有误: 无效查询'])
def test_unsuccessful_retrieval_is_not_evidence(result):
    llm, tools, memory = Mock(), Mock(), Mock()
    memory.retrieve.return_value = []
    llm.generate.side_effect = [
        'Action: knowledge_base\nAction Input: {"query": "RAG"}',
        'Final Answer: 无法回答',
    ]
    tools.execute.return_value = result
    agent = ReActAgent(llm, tools, long_term_memory=memory)
    assert agent.run('问题') == '无法回答'
    assert memory.maybe_store.call_args.kwargs['evidence'] == ''
