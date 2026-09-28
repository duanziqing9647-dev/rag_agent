"""
测试 core/rag_engine.py - RAG 核心引擎
"""
import pytest
import os
import sys
from unittest.mock import Mock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from core.rag_engine import (
    load_document,
    get_embedding,
    get_qdrant_client,
    split_by_headings,
    chunk_by_tokens,
    build_prompt,
    _is_cjk,
    _approx_token_len
)
from utils.exceptions import EmbeddingError, VectorStoreError


@pytest.mark.unit
class TestDocumentLoading:
    """测试文档加载"""
    
    def test_load_nonexistent_file(self):
        """测试加载不存在的文件"""
        with pytest.raises(FileNotFoundError) as exc_info:
            load_document("/nonexistent/file.txt")
        assert "文件不存在" in str(exc_info.value)
    
    def test_load_text_file(self, temp_dir):
        """测试加载文本文件"""
        file_path = os.path.join(temp_dir, "test.txt")
        content = "这是测试内容"
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        result = load_document(file_path)
        assert content in result


@pytest.mark.unit
class TestEmbedding:
    """测试Embedding功能"""
    
    @patch('core.rag_engine.ollama.embed')
    @patch('core.rag_engine.get_config')
    def test_get_embedding_success(self, mock_get_config, mock_embed):
        """测试成功获取Embedding"""
        mock_config = Mock()
        mock_config.rag.embedding_model = "nomic-embed-text"
        mock_get_config.return_value = mock_config
        
        mock_embed.return_value = {"embeddings": [[0.1, 0.2, 0.3]]}
        
        result = get_embedding("测试文本")
        assert result == [0.1, 0.2, 0.3]
    
    @patch('time.sleep')
    @patch('core.rag_engine.ollama.embed')
    @patch('core.rag_engine.get_config')
    def test_get_embedding_connection_error(self, mock_get_config, mock_embed, mock_sleep):
        """测试Ollama连接失败"""
        mock_config = Mock()
        mock_config.rag.embedding_model = "nomic-embed-text"
        mock_get_config.return_value = mock_config
        
        mock_embed.side_effect = ConnectionError("连接拒绝")
        
        with pytest.raises(EmbeddingError) as exc_info:
            get_embedding("测试文本")
        assert "无法连接到 Ollama 服务" in str(exc_info.value)
    
    @patch('time.sleep')
    @patch('core.rag_engine.ollama.embed')
    @patch('core.rag_engine.get_config')
    def test_get_embedding_model_not_found(self, mock_get_config, mock_embed, mock_sleep):
        """测试模型未找到"""
        mock_config = Mock()
        mock_config.rag.embedding_model = "unknown-model"
        mock_get_config.return_value = mock_config
        
        mock_embed.side_effect = KeyError("embeddings")
        
        with pytest.raises(EmbeddingError) as exc_info:
            get_embedding("测试文本")
        assert "不可用" in str(exc_info.value)


@pytest.mark.unit
class TestVectorStore:
    """测试向量库"""
    
    @patch('core.rag_engine.QdrantClient')
    @patch('core.rag_engine.get_config')
    def test_get_client_success(self, mock_get_config, mock_qdrant):
        """测试成功创建客户端"""
        mock_config = Mock()
        mock_config.rag.storage_path = "./test_storage"
        mock_get_config.return_value = mock_config
        
        mock_qdrant.return_value = Mock()
        
        client = get_qdrant_client()
        assert client is not None
    
    @patch('time.sleep')
    @patch('core.rag_engine.QdrantClient')
    @patch('core.rag_engine.get_config')
    def test_get_client_permission_error(self, mock_get_config, mock_qdrant, mock_sleep):
        """测试权限错误"""
        mock_config = Mock()
        mock_config.rag.storage_path = "./no_permission"
        mock_get_config.return_value = mock_config
        
        mock_qdrant.side_effect = PermissionError("权限不足")
        
        with pytest.raises(VectorStoreError) as exc_info:
            get_qdrant_client()
        assert "无法访问 Qdrant 存储目录" in str(exc_info.value)


@pytest.mark.unit
class TestDocumentSplitting:
    """测试文档分割"""
    
    def test_split_by_headings(self):
        """测试按标题分割"""
        text = """# 第一章
第一章内容

## 1.1 小节
小节内容"""
        
        result = split_by_headings(text)
        assert len(result) > 0
        assert any("第一章内容" in r["content"] for r in result)
    
    def test_split_empty_text(self):
        """测试空文本"""
        result = split_by_headings("")
        assert len(result) == 1
    
    def test_chunk_by_tokens(self):
        """测试Token分块"""
        paragraphs = [
            {"content": "段落1", "heading_path": None, "start": 0, "end": 10},
            {"content": "段落2", "heading_path": None, "start": 10, "end": 20}
        ]
        
        result = chunk_by_tokens(paragraphs, chunk_tokens=100, overlap_tokens=10)
        assert len(result) > 0


@pytest.mark.unit
class TestTokenEstimation:
    """测试Token估算"""
    
    def test_cjk_detection(self):
        """测试中文检测"""
        assert _is_cjk("中") is True
        assert _is_cjk("a") is False
    
    def test_token_length_chinese(self):
        """测试中文Token计算"""
        text = "中文测试"
        length = _approx_token_len(text)
        assert length == 4
    
    def test_token_length_english(self):
        """测试英文Token计算"""
        text = "hello world test"
        length = _approx_token_len(text)
        assert length == 3


@pytest.mark.unit
class TestPromptBuilding:
    """测试Prompt构建"""
    
    def test_build_prompt(self):
        """测试构建Prompt"""
        query = "什么是RAG?"
        contexts = ["RAG是检索增强生成"]
        
        prompt = build_prompt(query, contexts)
        
        assert "什么是RAG?" in prompt
        assert "RAG是检索增强生成" in prompt
