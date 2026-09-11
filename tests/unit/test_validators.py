"""
测试 utils/validators.py
"""
import pytest
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from utils.validators import validate_query, validate_response, InputValidator
from utils.exceptions import (
    InvalidQueryError, 
    InputTooLongError,
    ValidationException
)


@pytest.mark.unit
class TestValidateQueryFunction:
    """测试 validate_query() 便捷函数"""
    
    def test_normal_query(self):
        """正常查询应该通过"""
        result = validate_query("什么是Python?")
        assert result == "什么是Python?"
    
    def test_query_with_spaces(self):
        """带首尾空格的查询应该被清理"""
        result = validate_query("  什么是RAG?  ")
        assert result == "什么是RAG?"
    
    def test_empty_query(self):
        """空查询应该抛出 InvalidQueryError"""
        with pytest.raises(InvalidQueryError):
            validate_query("")
    
    def test_whitespace_only(self):
        """只有空格的查询应该抛出异常"""
        with pytest.raises(InvalidQueryError):
            validate_query("   ")
    
    def test_too_long_query(self):
        """超长查询应该抛出 InputTooLongError"""
        long_query = "a" * 10001
        with pytest.raises(InputTooLongError):
            validate_query(long_query)
    
    def test_custom_max_length(self):
        """测试自定义长度限制"""
        # 自定义100字符限制
        result = validate_query("a" * 100, max_length=100)
        assert len(result) == 100
        
        # 超过自定义限制应该失败
        with pytest.raises(InputTooLongError):
            validate_query("a" * 101, max_length=100)
    
    def test_xss_attack(self):
        """XSS攻击应该被拒绝"""
        with pytest.raises(InvalidQueryError):
            validate_query("<script>alert('xss')</script>")
    
    def test_javascript_protocol(self):
        """JavaScript协议应该被拒绝"""
        with pytest.raises(InvalidQueryError):
            validate_query("javascript:alert(1)")
    
    def test_non_string_input(self):
        """非字符串输入应该抛出异常"""
        with pytest.raises(InvalidQueryError):
            validate_query(123)
        
        with pytest.raises(InvalidQueryError):
            validate_query(None)
    
    def test_valid_queries_with_fixture(self, sample_valid_queries):
        """使用 fixture 测试多个有效查询"""
        for query in sample_valid_queries:
            result = validate_query(query)
            assert isinstance(result, str)
            assert len(result) > 0
    
    def test_invalid_queries_with_fixture(self, sample_invalid_queries):
        """使用 fixture 测试多个无效查询"""
        for query in sample_invalid_queries:
            with pytest.raises((InvalidQueryError, InputTooLongError)):
                validate_query(query)


@pytest.mark.unit
class TestValidateResponseFunction:
    """测试 validate_response() 便捷函数"""
    
    def test_normal_response(self):
        """正常响应应该通过"""
        result = validate_response("这是一个回答")
        assert result == "这是一个回答"
    
    def test_response_with_spaces(self):
        """带空格的响应应该被清理"""
        result = validate_response("  回答内容  ")
        assert result == "回答内容"
    
    def test_empty_response(self):
        """空响应应该抛出异常"""
        with pytest.raises(ValidationException):
            validate_response("")
    
    def test_whitespace_only_response(self):
        """只有空格的响应应该抛出异常"""
        with pytest.raises(ValidationException):
            validate_response("   ")
    
    def test_non_string_response(self):
        """非字符串响应应该抛出异常"""
        with pytest.raises(ValidationException):
            validate_response(123)
        
        with pytest.raises(ValidationException):
            validate_response(None)
        
        with pytest.raises(ValidationException):
            validate_response([])

