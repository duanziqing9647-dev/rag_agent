import os
import sys
from unittest.mock import patch
import pytest
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from core.llm_client import OllamaClient, create_llm_client

@pytest.mark.unit
class TestOllamaClient:
    @patch("core.llm_client.ollama", create=True)
    def test_generate_returns_response(self, mock_ollama):
        mock_ollama.generate.return_value = {"response": "生成结果"}
        client = OllamaClient("test-model")
        client.ollama = mock_ollama
        assert client.generate("问题", temperature=0.2) == "生成结果"
        mock_ollama.generate.assert_called_once_with(model="test-model", prompt="问题", stream=False, options={"temperature": 0.2})

    @patch("core.llm_client.ollama", create=True)
    def test_generate_stream_concatenates_chunks(self, mock_ollama):
        mock_ollama.generate.return_value = [{"response": "第一段"}, {"response": "第二段"}]
        client = OllamaClient("test-model")
        client.ollama = mock_ollama
        assert client.generate("问题", stream=True) == "第一段第二段"

    @patch("core.llm_client.ollama", create=True)
    def test_chat_returns_message_content(self, mock_ollama):
        mock_ollama.chat.return_value = {"message": {"content": "聊天结果"}}
        client = OllamaClient("test-model")
        client.ollama = mock_ollama
        assert client.chat([{"role": "user", "content": "你好"}]) == "聊天结果"

@pytest.mark.unit
class TestCreateLLMClient:
    @patch("core.llm_client.OllamaClient")
    def test_create_ollama_client(self, mock_client):
        create_llm_client("ollama", model="qwen")
        mock_client.assert_called_once_with(model="qwen")

    def test_unsupported_provider_raises_value_error(self):
        with pytest.raises(ValueError, match="不支持的 provider"):
            create_llm_client("unknown")
