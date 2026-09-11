"""
pytest 全局配置和共享 fixture
"""
import pytest
from unittest.mock import Mock, MagicMock
import tempfile
import os


@pytest.fixture
def temp_dir():
    """临时目录 fixture - 测试文件操作时用"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir
        # 测试结束自动删除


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
