import os
import sys
from unittest.mock import patch, Mock, MagicMock
import pytest
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from core.llm_client import OllamaClient, OpenAIClient, create_llm_client
from utils.exceptions import LLMConnectionError, LLMRateLimitError

@pytest.mark.unit
class TestOllamaClient:
    @patch("core.llm_client.ollama", create=True)
    def test_generate_returns_response(self, mock_ollama):
        mock_ollama.Client.return_value = mock_ollama  # self.client 也是同一个 mock
        mock_ollama.generate.return_value = {"response": "生成结果"}
        client = OllamaClient("test-model")
        assert client.generate("问题", temperature=0.2) == "生成结果"
        mock_ollama.generate.assert_called_once_with(model="test-model", prompt="问题", stream=False, options={"temperature": 0.2, "num_ctx": 8192})

    @patch("core.llm_client.ollama", create=True)
    def test_generate_stream_concatenates_chunks(self, mock_ollama):
        mock_ollama.Client.return_value = mock_ollama
        mock_ollama.generate.return_value = [{"response": "第一段"}, {"response": "第二段"}]
        client = OllamaClient("test-model")
        assert client.generate("问题", stream=True) == "第一段第二段"

    @patch("core.llm_client.ollama", create=True)
    def test_chat_returns_message_content(self, mock_ollama):
        mock_ollama.Client.return_value = mock_ollama
        mock_ollama.chat.return_value = {"message": {"content": "聊天结果"}}
        client = OllamaClient("test-model")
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


@pytest.mark.unit
class TestOpenAIClient:
    """测试 OpenAI 客户端（使用 Mock 模拟 API 调用）"""
    
    @patch("core.llm_client.get_config")
    @patch("openai.OpenAI")  # 直接 Mock openai 包的 OpenAI 类
    def test_init_success(self, mock_openai_class, mock_get_config):
        """测试初始化成功"""
        # 模拟配置
        mock_config = Mock()
        mock_config.llm.model = "gpt-4o-mini"
        mock_config.llm.api_key = "test-key"
        mock_config.llm.base_url = "https://api.openai.com"
        mock_config.llm.timeout = 30
        mock_get_config.return_value = mock_config
        
        # 创建客户端
        client = OpenAIClient()
        
        # 验证调用
        mock_openai_class.assert_called_once_with(
            api_key="test-key",
            base_url="https://api.openai.com",
            timeout=30
        )
        assert client.model == "gpt-4o-mini"
    
    @patch("core.llm_client.get_config")
    @patch("openai.OpenAI")
    def test_chat_returns_message(self, mock_openai_class, mock_get_config):
        """测试 chat 方法返回正确内容"""
        # 模拟配置
        mock_config = Mock()
        mock_config.llm.model = "gpt-4o-mini"
        mock_config.llm.api_key = "test-key"
        mock_config.llm.base_url = "https://api.openai.com"
        mock_config.llm.timeout = 30
        mock_get_config.return_value = mock_config
        
        # 模拟 OpenAI API 响应
        mock_openai_instance = MagicMock()
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="这是AI的回答"))]
        mock_openai_instance.chat.completions.create.return_value = mock_response
        mock_openai_class.return_value = mock_openai_instance
        
        # 创建客户端并调用
        client = OpenAIClient()
        messages = [{"role": "user", "content": "你好"}]
        result = client.chat(messages, temperature=0.7)
        
        # 验证结果
        assert result == "这是AI的回答"
        # 验证实际调用参数（实际代码传的是 stream=False）
        mock_openai_instance.chat.completions.create.assert_called_once_with(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.7,
            stream=False
        )
    
    @patch("core.llm_client.get_config")
    @patch("openai.OpenAI")
    def test_generate_calls_chat(self, mock_openai_class, mock_get_config):
        """测试 generate 方法会调用 chat"""
        # 模拟配置
        mock_config = Mock()
        mock_config.llm.model = "gpt-4o-mini"
        mock_config.llm.api_key = "test-key"
        mock_config.llm.base_url = "https://api.openai.com"
        mock_config.llm.timeout = 30
        mock_config.llm.max_tokens = 2000
        mock_get_config.return_value = mock_config
        
        # 模拟 OpenAI API 响应
        mock_openai_instance = MagicMock()
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="生成的答案"))]
        mock_openai_instance.chat.completions.create.return_value = mock_response
        mock_openai_class.return_value = mock_openai_instance
        
        # 创建客户端并调用
        client = OpenAIClient()
        result = client.generate("测试问题", temperature=0.5)
        
        # 验证结果
        assert result == "生成的答案"
        # 验证调用了 chat API（generate 内部会将 prompt 转换为 messages）
        call_args = mock_openai_instance.chat.completions.create.call_args
        assert call_args[1]["messages"] == [{"role": "user", "content": "测试问题"}]
        assert call_args[1]["temperature"] == 0.5
    
    @patch("core.llm_client.get_config")
    @patch("openai.OpenAI")
    def test_chat_stream_concatenates_chunks(self, mock_openai_class, mock_get_config):
        """测试流式输出会拼接所有块"""
        # 模拟配置
        mock_config = Mock()
        mock_config.llm.model = "gpt-4o-mini"
        mock_config.llm.api_key = "test-key"
        mock_config.llm.base_url = "https://api.openai.com"
        mock_config.llm.timeout = 30
        mock_config.llm.max_tokens = 2000
        mock_get_config.return_value = mock_config
        
        # 模拟流式响应
        mock_openai_instance = MagicMock()
        mock_chunk1 = Mock()
        mock_chunk1.choices = [Mock(delta=Mock(content="第一"))]
        mock_chunk2 = Mock()
        mock_chunk2.choices = [Mock(delta=Mock(content="第二"))]
        mock_chunk3 = Mock()
        mock_chunk3.choices = [Mock(delta=Mock(content=None))]  # 最后一个块没有内容
        
        mock_openai_instance.chat.completions.create.return_value = [
            mock_chunk1, mock_chunk2, mock_chunk3
        ]
        mock_openai_class.return_value = mock_openai_instance
        
        # 创建客户端并调用
        client = OpenAIClient()
        result = client.chat([{"role": "user", "content": "你好"}], stream=True)
        
        # 验证结果拼接正确
        assert result == "第一第二"


