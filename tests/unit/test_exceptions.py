"""
测试 utils/exceptions.py - 异常处理
"""
import pytest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from utils.exceptions import (
    AgentRAGException,
    ConfigException,
    LLMException,
    LLMConnectionError,
    LLMRateLimitError,
    LLMResponseError,
    RAGException,
    EmbeddingError,
    VectorStoreError,
    RetrievalError,
    ToolException,
    ToolNotFoundError,
    ToolExecutionError,
    ToolTimeoutError,
    ValidationException,
    InvalidQueryError,
    InputTooLongError
)


@pytest.mark.unit
class TestExceptionHierarchy:
    """测试异常层次结构"""
    
    def test_base_exception(self):
        """测试基础异常"""
        exc = AgentRAGException("测试异常")
        assert str(exc) == "测试异常"
        assert isinstance(exc, Exception)
    
    def test_config_exception_inheritance(self):
        """测试ConfigException继承关系"""
        exc = ConfigException("配置错误")
        assert isinstance(exc, AgentRAGException)
    
    def test_llm_exception_inheritance(self):
        """测试LLMException继承关系"""
        exc = LLMException("LLM错误")
        assert isinstance(exc, AgentRAGException)
    
    def test_llm_connection_error_inheritance(self):
        """测试LLMConnectionError继承关系"""
        exc = LLMConnectionError("连接错误")
        assert isinstance(exc, LLMException)
        assert isinstance(exc, AgentRAGException)
    
    def test_embedding_error_inheritance(self):
        """测试EmbeddingError继承关系"""
        exc = EmbeddingError("嵌入错误")
        assert isinstance(exc, RAGException)
        assert isinstance(exc, AgentRAGException)
    
    def test_vector_store_error_inheritance(self):
        """测试VectorStoreError继承关系"""
        exc = VectorStoreError("向量库错误")
        assert isinstance(exc, RAGException)
        assert isinstance(exc, AgentRAGException)
    
    def test_tool_execution_error_inheritance(self):
        """测试ToolExecutionError继承关系"""
        exc = ToolExecutionError("工具执行错误")
        assert isinstance(exc, ToolException)
        assert isinstance(exc, AgentRAGException)
    
    def test_validation_exception_inheritance(self):
        """测试ValidationException继承关系"""
        exc = ValidationException("验证错误")
        assert isinstance(exc, AgentRAGException)
    
    def test_invalid_query_error_inheritance(self):
        """测试InvalidQueryError继承关系"""
        exc = InvalidQueryError("无效查询")
        assert isinstance(exc, ValidationException)


@pytest.mark.unit
class TestExceptionContext:
    """测试异常上下文"""
    
    def test_exception_with_context(self):
        """测试带上下文的异常"""
        exc = LLMException("API调用失败", context={"model": "gpt-4", "attempt": 3})
        assert "API调用失败" in str(exc)
        assert exc.context['model'] == "gpt-4"
        assert exc.context['attempt'] == 3
    
    def test_exception_without_context(self):
        """测试不带上下文的异常"""
        exc = ValidationException("参数无效")
        assert exc.context == {}
    
    def test_exception_error_code(self):
        """测试错误码"""
        exc = LLMException("测试", error_code="LLM_001")
        assert exc.error_code == "LLM_001"
    
    def test_exception_default_error_code(self):
        """测试默认错误码（类名）"""
        exc = ToolExecutionError("测试")
        assert exc.error_code == "ToolExecutionError"
    
    def test_exception_to_dict(self):
        """测试异常转换为字典"""
        exc = EmbeddingError("向量化失败", context={"text_length": 1000})
        result = exc.to_dict()
        
        assert result['message'] == "向量化失败"
        assert result['error_code'] == "EmbeddingError"
        assert result['context']['text_length'] == 1000
        assert 'timestamp' in result


@pytest.mark.unit
class TestExceptionRaising:
    """测试异常抛出"""
    
    def test_raise_config_exception(self):
        """测试抛出ConfigException"""
        with pytest.raises(ConfigException) as exc_info:
            raise ConfigException("配置文件不存在")
        assert "配置文件不存在" in str(exc_info.value)
    
    def test_raise_llm_rate_limit_error(self):
        """测试抛出LLMRateLimitError"""
        with pytest.raises(LLMRateLimitError) as exc_info:
            raise LLMRateLimitError("超过速率限制")
        assert "超过速率限制" in str(exc_info.value)
    
    def test_raise_tool_not_found_error(self):
        """测试抛出ToolNotFoundError"""
        with pytest.raises(ToolNotFoundError) as exc_info:
            raise ToolNotFoundError("工具未找到: search_web")
        assert "工具未找到" in str(exc_info.value)
    
    def test_raise_retrieval_error(self):
        """测试抛出RetrievalError"""
        with pytest.raises(RetrievalError) as exc_info:
            raise RetrievalError("检索失败")
        assert "检索失败" in str(exc_info.value)


@pytest.mark.unit
class TestExceptionCatching:
    """测试异常捕获"""
    
    def test_catch_base_exception(self):
        """测试捕获基础异常可以捕获所有子异常"""
        with pytest.raises(AgentRAGException):
            raise LLMException("测试")
        
        with pytest.raises(AgentRAGException):
            raise VectorStoreError("测试")
        
        with pytest.raises(AgentRAGException):
            raise ToolTimeoutError("测试")
    
    def test_catch_specific_exception(self):
        """测试捕获特定异常"""
        try:
            raise EmbeddingError("嵌入失败")
        except EmbeddingError as e:
            assert "嵌入失败" in str(e)
        except AgentRAGException:
            pytest.fail("应该捕获EmbeddingError而不是基类")
    
    def test_catch_llm_exceptions(self):
        """测试捕获LLM系列异常"""
        with pytest.raises(LLMException):
            raise LLMConnectionError("连接失败")
        
        with pytest.raises(LLMException):
            raise LLMRateLimitError("速率限制")


@pytest.mark.unit
class TestExceptionMessages:
    """测试异常消息"""
    
    def test_empty_message(self):
        """测试空消息"""
        exc = AgentRAGException("")
        assert str(exc) == ""
    
    def test_chinese_message(self):
        """测试中文消息"""
        exc = InvalidQueryError("输入参数不能为空")
        assert "输入参数不能为空" in str(exc)
    
    def test_english_message(self):
        """测试英文消息"""
        exc = ToolTimeoutError("Timeout after 30 seconds")
        assert "Timeout after 30 seconds" in str(exc)
    
    def test_multiline_message(self):
        """测试多行消息"""
        message = """配置错误:
        - 缺少api_key
        - model字段无效"""
        exc = ConfigException(message)
        assert "缺少api_key" in str(exc)
        assert "model字段无效" in str(exc)
