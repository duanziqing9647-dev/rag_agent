"""
输入验证模块

提供统一的运行时输入验证功能,包括查询验证、响应验证等。
使用项目自定义异常系统进行错误处理。

注意: 配置验证由 core/config_manager.py 的 Pydantic 模型处理,不在此模块。
"""

import re
from typing import Any

from .exceptions import (
    InvalidQueryError,
    InputTooLongError,
    ValidationException
)


class InputValidator:
    """运行时输入验证器类"""
    
    def __init__(self, max_query_length: int = 10000):
        """
        初始化验证器
        
        Args:
            max_query_length: 查询最大长度限制
        """
        self.max_query_length = max_query_length
        
        # XSS和注入攻击检测模式
        self.dangerous_patterns = [
            r'<script[^>]*>.*?</script>',  # Script标签
            r'javascript:',                 # JavaScript协议
            r'on\w+\s*=',                  # 事件处理器
            r'eval\s*\(',                  # eval函数
            r'exec\s*\(',                  # exec函数
            r'<iframe[^>]*>',              # iframe标签
        ]
    
    def validate_query(self, query: str) -> str:
        """
        验证查询输入
        
        Args:
            query: 用户查询字符串
            
        Returns:
            str: 清理后的查询字符串
            
        Raises:
            InvalidQueryError: 查询验证失败
        """
        # 1. 类型检查
        if not isinstance(query, str):
            raise InvalidQueryError(
                f"查询必须是字符串类型,当前类型: {type(query).__name__}"
            )
        
        # 2. 空值检查
        if not query or not query.strip():
            raise InvalidQueryError("查询不能为空")
        
        # 3. 长度检查
        if len(query) > self.max_query_length:
            raise InputTooLongError(
                f"查询长度超过限制: {len(query)} > {self.max_query_length}"
            )
        
        # 4. 安全性检查 - 检测潜在的XSS和注入攻击
        query_lower = query.lower()
        for pattern in self.dangerous_patterns:
            if re.search(pattern, query_lower, re.IGNORECASE):
                raise InvalidQueryError(
                    "查询包含潜在危险内容,已被拒绝"
                )
        
        # 5. 标准化 - 去除首尾空格
        cleaned_query = query.strip()
        
        return cleaned_query
    
    def validate_response(self, response: Any) -> str:
        """
        验证响应内容
        
        Args:
            response: 响应内容
            
        Returns:
            str: 验证后的响应字符串
            
        Raises:
            ValidationException: 验证失败
        """
        if not isinstance(response, str):
            raise ValidationException(
                f"响应必须是字符串类型,当前类型: {type(response).__name__}"
            )
        
        if not response or not response.strip():
            raise ValidationException("响应内容不能为空")
        
        return response.strip()


# 全局验证器实例
_default_validator = InputValidator()


def validate_query(query: str, max_length: int = 10000) -> str:
    """
    便捷函数: 验证查询输入
    
    Args:
        query: 查询字符串
        max_length: 最大长度限制
        
    Returns:
        str: 清理后的查询字符串
        
    Raises:
       InvalidQueryError: 验证失败
    """
    # 如果是默认长度，使用全局实例（避免重复创建）
    if max_length == 10000:
        return _default_validator.validate_query(query)
    
    # 自定义长度时才创建新实例
    validator = InputValidator(max_query_length=max_length)
    return validator.validate_query(query)


def validate_response(response: Any) -> str:
    """
    便捷函数: 验证响应内容
    
    Args:
        response: 响应内容
        
    Returns:
        str: 验证后的响应字符串
        
    Raises:
        ValidationException: 验证失败
    """
    return _default_validator.validate_response(response)
