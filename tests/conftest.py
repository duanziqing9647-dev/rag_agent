"""
pytest 全局配置和共享 fixture
"""
import pytest
from unittest.mock import Mock, MagicMock
import tempfile
import os
import yaml
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.config_manager import reset_config


@pytest.fixture(autouse=True)
def reset_config_manager():
    """在每个测试前后重置ConfigManager（自动应用于所有测试）"""
    reset_config()
    yield
    reset_config()


@pytest.fixture
def temp_dir():
    """临时目录 fixture - 测试文件操作时用"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir
        # 测试结束自动删除


@pytest.fixture
def temp_config_file(temp_dir):
    """临时配置文件 fixture - 测试配置加载时用"""
    config_data = {
        "llm": {
            "provider": "openai",
            "model": "test-model",
            "api_key": "${LLM_API_KEY}",  # 支持环境变量覆盖
            "base_url": "http://test.com",
            "temperature": "${LLM_TEMPERATURE}",  # 支持环境变量覆盖
            "max_tokens": 2000,
            "timeout": 30,
            "retry_attempts": 3
        },
        "rag": {
            "embedding_model": "test-embed",
            "storage_path": "./test_storage",
            "collection_name": "test_collection",
            "chunk_size": 512,
            "chunk_overlap": 50,
            "top_k": "${RAG_TOP_K}",  # 支持环境变量覆盖
            "min_score": 0.5
        },
        "agent": {
            "max_iterations": 5,
            "enable_tools": ["knowledge_base"]
        },
        "logging": {
            "level": "INFO",
            "file_path": f"{temp_dir}/test.log",
            "max_file_size": "10MB",
            "backup_count": 5,
            "console_output": True
        },
        "performance": {
            "enable_cache": False,
            "enable_metrics": True
        },
        "retry": {
            "llm": {
                "max_retries": 3,
                "initial_delay": 1.0,
                "backoff_factor": 2.0
            },
            "vector_store": {
                "max_retries": 3,
                "initial_delay": 1.0,
                "backoff_factor": 2.0
            },
            "tool": {
                "max_retries": 3,
                "initial_delay": 1.0,
                "backoff_factor": 2.0
            }
        }
    }
    
    # 设置默认环境变量值以避免测试中缺失
    os.environ.setdefault("LLM_API_KEY", "test-key")
    os.environ.setdefault("LLM_TEMPERATURE", "0.7")
    os.environ.setdefault("RAG_TOP_K", "3")
    
    config_path = os.path.join(temp_dir, "config.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(config_data, f)
    
    return config_path


@pytest.fixture
def mock_qdrant_client():
    """假的 Qdrant 客户端 - 测试 RAG 时用"""
    client = MagicMock()
    
    # 设置默认返回值（模拟查询成功）
    mock_points = [
        Mock(payload={
            "content": "Python是一种编程语言",
            "heading_path": "第1章 > Python简介",
            "start": 0,
            "end": 100
        }),
        Mock(payload={
            "content": "Python语法简洁",
            "heading_path": "第2章 > Python特点",
            "start": 100,
            "end": 200
        })
    ]
    
    client.query_points.return_value.points = mock_points
    return client


@pytest.fixture
def mock_llm_client():
    """假的 LLM 客户端 - 测试 Agent 时用"""
    client = Mock()
    client.generate.return_value = "这是测试回答"
    return client


@pytest.fixture
def sample_valid_queries():
    """有效的查询示例"""
    return [
        "什么是Python?",
        "如何学习RAG?",
        "Agent是什么？"
    ]


@pytest.fixture
def sample_invalid_queries():
    """无效的查询示例"""
    return [
        "",                           # 空字符串
        "   ",                        # 只有空格
        "a" * 10001,                  # 超长
        "<script>alert()</script>",   # XSS攻击
    ]


@pytest.fixture
def sample_chunks():
    """示例文档分块 - 测试向量化时用"""
    return [
        {
            "content": "Python是一种高级编程语言",
            "heading_path": "第1章 > Python简介",
            "start": 0,
            "end": 50
        },
        {
            "content": "Python支持多种编程范式",
            "heading_path": "第1章 > Python特点",
            "start": 50,
            "end": 100
        }
    ]
