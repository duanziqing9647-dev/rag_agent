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
from core import document_manager as dm
from core.document_manager import DocumentManager
from agent.react_agent import ReActAgent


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
        "query": {
            "intent_enabled": True,
            "decomposition_enabled": True,
            "rewrite_enabled": True,
            "max_sub_questions": 3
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
    # 召回阶段 query_points 给出带 id 的点；取数阶段 client.retrieve 按 id 回查同一批记录
    mock_points = [
        Mock(id=0, payload={
            "content": "Python是一种编程语言",
            "heading_path": "第1章 > Python简介",
            "start": 0,
            "end": 100
        }),
        Mock(id=1, payload={
            "content": "Python语法简洁",
            "heading_path": "第2章 > Python特点",
            "start": 100,
            "end": 200
        })
    ]
    
    client.query_points.return_value.points = mock_points
    client.retrieve.return_value = mock_points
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
def mock_query_processor():
    """意图分类/问题分解/查询改写 Mock（三个开关默认开启）"""
    qp = Mock()
    qp.intent_enabled = True
    qp.decomposition_enabled = True
    qp.rewrite_enabled = True
    return qp


@pytest.fixture
def make_react_agent():
    """工厂函数：构造注入了 query_processor 的 ReActAgent"""
    def _make(llm, query_processor, max_iterations=2):
        agent = ReActAgent(llm, Mock(), max_iterations=max_iterations,
                           query_processor=query_processor)
        agent.tools.get_tool_descriptions.return_value = "知识库检索工具"
        return agent
    return _make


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


@pytest.fixture
def doc_env(tmp_path, monkeypatch):
    """
    DocumentManager 测试环境：把外部依赖全部指向测试环境
    ① 注册表路径 → tmp（_lock_path 由它派生，锁文件也自动进 tmp，不污染真实 data/）
    ② embedding → 假向量（不调 Ollama）
    ③ Qdrant 客户端 → MagicMock（不真开向量库）
    ④ load_document → 固定文本（不真解析文件）
    """
    registry_path = tmp_path / "doc_registry.json"
    monkeypatch.setattr(dm, "_get_registry_path", lambda: registry_path)

    def fake_embed(text):
        return [0.1, 0.2, 0.3]
    monkeypatch.setattr(dm, "get_embedding", fake_embed)

    client = MagicMock()
    # sync_directory 会先查集合是否存在；默认按"集合已存在"走增量分支
    collection = Mock()
    collection.name = "test_col"
    client.get_collections.return_value.collections = [collection]
    monkeypatch.setattr(dm, "get_qdrant_client", lambda *a, **k: client)

    def fake_load(path):
        return "# 第一章 概述\n\n这是测试文档内容，用于验证增量添加流程。"
    monkeypatch.setattr(dm, "load_document", fake_load)

    manager = DocumentManager(storage_path=str(tmp_path / "storage"),
                              collection_name="test_col")
    return manager, client, registry_path


@pytest.fixture
def sample_doc(tmp_path):
    """真实存在的样例文档（add 前有存在性检查，必须真建文件）"""
    f = tmp_path / "sample.md"
    f.write_text("# 标题\n\n内容", encoding="utf-8")
    return str(f)


@pytest.fixture
def seed_registry():
    """返回一个往注册表预置记录的辅助函数（模拟"已添加过"的状态）"""
    def _seed(file_path, content_hash="abc123", chunk_count=3, **extra):
        entry = {
            "path": os.path.abspath(file_path),
            "content_hash": content_hash,
            "chunk_count": chunk_count,
            "added_at": "2026-09-14T10:00:00",
        }
        entry.update(extra)
        dm._save_registry({dm._hash_path(file_path): entry})
    return _seed
