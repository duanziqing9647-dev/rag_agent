"""
自定义异常类模块

提供分层的异常体系，每个异常携带错误上下文便于调试和追踪
"""

import time
from typing import Any, Dict, Optional
from utils.logger import get_logger

logger = get_logger(__name__)


class AgentRAGException(Exception):
    """
    RAG Agent 基础异常类
    
    所有自定义异常的基类，自动记录错误上下文到日志
    
    Attributes:
        error_code: 错误码，用于程序化处理
        timestamp: 错误发生时间戳
        context: 错误相关的上下文信息字典
    """
    
    def __init__(
        self,
        message: str,
        error_code: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None
    ):
        super().__init__(message) #调用父类初始化，设置 args，异常能被正确打印
        self.message = message
        self.error_code = error_code or self.__class__.__name__ #没有就用类名
        self.timestamp = time.time()
        self.context = context or {}
        
        # 自动记录异常到日志
        logger.error(
            f"[{self.error_code}] {message}",
            extra={
                "error_code": self.error_code,
                "timestamp": self.timestamp,
                "context": self.context
            }
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """将异常转换为字典格式，便于序列化"""
        return {
            "error_code": self.error_code,
            "message": self.message,
            "timestamp": self.timestamp,
            "context": self.context
        }


# ============================================================================
# LLM 相关异常
# ============================================================================

class LLMException(AgentRAGException):
    """LLM 模块基础异常"""
    pass


class LLMConnectionError(LLMException):
    """LLM 连接失败（网络问题、服务不可用等）"""
    pass


class LLMRateLimitError(LLMException):
    """LLM API 速率限制"""
    pass


class LLMResponseError(LLMException):
    """LLM 响应格式错误或解析失败"""
    pass


# ============================================================================
# RAG 相关异常
# ============================================================================

class RAGException(AgentRAGException):
    """RAG 模块基础异常"""
    pass


class EmbeddingError(RAGException):
    """文本向量化失败"""
    pass


class VectorStoreError(RAGException):
    """向量数据库操作失败"""
    pass


class RetrievalError(RAGException):
    """知识检索失败"""
    pass


# ============================================================================
# Tool 相关异常
# ============================================================================

class ToolException(AgentRAGException):
    """工具模块基础异常"""
    pass


class ToolNotFoundError(ToolException):
    """工具不存在"""
    pass


class ToolExecutionError(ToolException):
    """工具执行失败"""
    pass


class ToolTimeoutError(ToolException):
    """工具执行超时"""
    pass


# ============================================================================
# 配置相关异常
# ============================================================================

class ConfigException(AgentRAGException):
    """配置相关异常（文件缺失、格式错误等）"""
    pass
