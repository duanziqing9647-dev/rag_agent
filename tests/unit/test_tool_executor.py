"""测试 agent/tool_executor.py 的工具注册和正常执行功能。"""
import os
import sys

from unittest.mock import patch

import pytest

# 测试文件位于 tests/unit/，需要把项目根目录加入模块搜索路径，才能导入 agent 包。
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from agent.tool_executor import ToolExecutor
from utils.exceptions import ToolExecutionError, ToolNotFoundError, ToolTimeoutError


@pytest.mark.unit
class TestToolExecutorRegister:
    """验证工具注册后，名称、参数定义和描述信息是否正确保存。"""

    def test_register_tool_and_list_name(self):
        """注册一个工具后，工具名称应出现在工具列表中。"""
        executor = ToolExecutor()
        executor.register(
            "search",
            lambda query: query,
            "搜索信息",
            {"query": "关键词"},
        )

        # list_tools 是对外提供的查询接口，不应要求调用方直接读取内部字典。
        assert executor.list_tools() == ["search"]

    def test_register_without_parameters_uses_empty_schema(self):
        """未提供参数定义时，应使用空字典作为默认参数结构。"""
        executor = ToolExecutor()
        executor.register("clock", lambda: "现在", "获取时间")

        # 空参数结构可以让后续生成工具描述时保持统一的数据格式。
        assert executor.tools["clock"]["parameters"] == {}

    def test_register_multiple_tools_preserves_order(self):
        """注册多个工具后，工具列表应保持注册顺序。"""
        executor = ToolExecutor()
        executor.register("first", lambda: "第一个", "第一个工具")
        executor.register("second", lambda: "第二个", "第二个工具")

        # 工具顺序会影响展示结果，因此这里验证完整列表，而不仅是数量。
        assert executor.list_tools() == ["first", "second"]

    def test_descriptions_contain_metadata(self):
        """工具描述应包含名称、功能描述和参数定义，供 Agent 生成 Prompt。"""
        executor = ToolExecutor()
        executor.register(
            "search",
            lambda query: query,
            "搜索信息",
            {"query": "搜索关键词"},
        )

        descriptions = executor.get_tool_descriptions()

        # 描述文本是给上层 Agent 使用的，因此验证三个关键元数据都没有丢失。
        assert "工具名称: search" in descriptions
        assert "功能描述: 搜索信息" in descriptions
        assert "query" in descriptions

    def test_descriptions_without_tools(self):
        """没有注册工具时，应返回明确提示，而不是返回空字符串。"""
        assert ToolExecutor().get_tool_descriptions() == "没有可用工具"


@pytest.mark.unit
class TestToolExecutorExecute:
    """验证工具执行的正常路径和结果格式转换。"""

    def test_execute_with_dict_arguments(self):
        """字典参数应以关键字参数形式传给工具函数。"""
        executor = ToolExecutor()
        executor.register("search", lambda query: f"结果：{query}", "搜索信息")

        result = executor.execute("search", {"query": "RAG"})

        # 这个断言同时验证了工具查找成功、参数传递方式正确和字符串结果原样返回。
        assert result == "结果：RAG"

    def test_execute_with_single_value_argument(self):
        """非字典参数应作为单个位置参数传给工具函数。"""
        executor = ToolExecutor()
        executor.register("search", lambda query: f"结果：{query}", "搜索信息")

        result = executor.execute("search", "RAG")

        assert result == "结果：RAG"

    def test_execute_converts_non_string_result_to_json(self):
        """工具返回非字符串时，执行器应转换为可传递的 JSON 文本。"""
        executor = ToolExecutor()
        executor.register("search", lambda query: {"query": query, "count": 1}, "搜索信息")

        result = executor.execute("search", {"query": "RAG"})

        # JSON 文本适合继续交给 Agent 或 LLM 处理；ensure_ascii=False 保留中文可读性。
        assert '"query": "RAG"' in result
        assert '"count": 1' in result


@pytest.mark.unit
class TestToolExecutorErrors:
    """验证工具执行失败时，执行器是否转换为约定的异常类型。"""

    def test_execute_unknown_tool_raises_not_found_error(self):
        """执行未注册工具时，应抛出 ToolNotFoundError。"""
        executor = ToolExecutor()

        with pytest.raises(ToolNotFoundError) as error_info:
            executor.execute("missing", {})

        # 错误上下文用于帮助 Agent 或日志系统定位请求和可用工具。
        assert error_info.value.context["tool_name"] == "missing"
        assert error_info.value.context["available_tools"] == []

    @patch("utils.retry.time.sleep")
    def test_execute_argument_error_is_wrapped(self, mock_sleep):
        """工具参数不匹配时，应转换为 ToolExecutionError。"""
        executor = ToolExecutor()
        executor.register("search", lambda query: query, "搜索信息")

        with pytest.raises(ToolExecutionError) as error_info:
            executor.execute("search", {"wrong": "RAG"})

        # execute 使用重试装饰器；这里只验证异常类型和上下文，不让测试真实等待。
        assert error_info.value.context["tool_name"] == "search"
        assert error_info.value.context["provided_args"] == {"wrong": "RAG"}
        assert mock_sleep.call_count == 3

    def test_execute_timeout_is_wrapped_without_retry(self):
        """工具超时时，应转换为 ToolTimeoutError，且不触发 ToolExecutionError 重试。"""
        executor = ToolExecutor()
        executor.register("slow", lambda: (_ for _ in ()).throw(TimeoutError()), "慢工具")

        with pytest.raises(ToolTimeoutError) as error_info:
            executor.execute("slow", {})

        assert error_info.value.context["tool_name"] == "slow"
        assert error_info.value.context["args"] == {}

    @patch("utils.retry.time.sleep")
    def test_execute_unexpected_error_is_wrapped_and_retried(self, mock_sleep):
        """工具抛出未预期异常时，应包装为 ToolExecutionError 并触发重试。"""
        executor = ToolExecutor()

        def broken_tool(query):
            raise RuntimeError("下游服务异常")

        executor.register("broken", broken_tool, "会失败的工具")

        with pytest.raises(ToolExecutionError) as error_info:
            executor.execute("broken", {"query": "RAG"})

        # 对外暴露统一的工具异常，同时保留原始异常类型帮助定位根因。
        assert "下游服务异常" in str(error_info.value)
        assert error_info.value.context["tool_name"] == "broken"
        assert error_info.value.context["error_type"] == "RuntimeError"

        # ToolExecutionError 属于重试范围，因此初次执行后还会重试3次。
        assert mock_sleep.call_count == 3


@pytest.mark.unit
class TestToolExecutorBoundaryConditions:
    """边界条件测试 - 参数类型错误、必填参数缺失等"""
    
    @patch("utils.retry.time.sleep")
    def test_execute_with_wrong_parameter_type(self, mock_sleep):
        """传递错误类型的参数应该抛出 ToolExecutionError"""
        executor = ToolExecutor()
        executor.register("calculate", lambda x, y: x + y, "计算")
        
        with pytest.raises(ToolExecutionError):
            # 传递字符串给期望数字的参数
            executor.execute("calculate", {"x": "not_a_number", "y": 5})
    
    @patch("utils.retry.time.sleep")
    def test_execute_with_missing_required_parameter(self, mock_sleep):
        """缺少必填参数应该抛出 ToolExecutionError"""
        executor = ToolExecutor()
        executor.register("search", lambda query: f"结果：{query}", "搜索")
        
        with pytest.raises(ToolExecutionError):
            # 缺少 query 参数
            executor.execute("search", {})
    
    def test_execute_with_extra_parameters(self):
        """额外的参数应该被忽略，不影响执行"""
        executor = ToolExecutor()
        executor.register("search", lambda query: f"结果：{query}", "搜索")
        
        # 传递额外的参数
        result = executor.execute("search", {"query": "RAG", "extra": "ignored"})
        assert result == "结果：RAG"
    
    def test_execute_with_none_arguments(self):
        """参数为 None 应该被当作空字典处理"""
        executor = ToolExecutor()
        executor.register("get_time", lambda: "12:00", "获取时间")
        
        result = executor.execute("get_time", None)
        assert result == "12:00"
    
    @patch("utils.retry.time.sleep")
    def test_execute_tool_returns_very_large_result(self, mock_sleep):
        """工具返回超大结果应该能正常序列化"""
        executor = ToolExecutor()
        large_data = {"data": "x" * 100000}  # 100KB 数据
        executor.register("large", lambda: large_data, "大数据工具")
        
        result = executor.execute("large", {})
        assert len(result) > 100000
        assert '"data"' in result
