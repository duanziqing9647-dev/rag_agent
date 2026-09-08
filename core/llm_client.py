"""
LLM 客户端模块
支持多种后端：OpenAI API / Ollama 本地模型
通过环境变量或初始化参数切换
"""
import os
from typing import Optional, Literal
from abc import ABC, abstractmethod
from .config_manager import get_config
from ..utils.logger import get_logger

# 获取日志记录器
logger = get_logger(__name__)

# 导入 OpenAI 异常类型（在实际使用时才导入，避免未安装时报错）
try:
    from openai import APITimeoutError, RateLimitError, AuthenticationError, APIConnectionError, APIStatusError
except ImportError:
    # 如果 OpenAI 未安装，定义占位符（后续使用时会在 __init__ 中检查）
    APITimeoutError = None
    RateLimitError = None
    AuthenticationError = None
    APIConnectionError = None
    APIStatusError = None


# ============ 抽象基类 ============
class BaseLLMClient(ABC):
    """LLM 客户端抽象基类"""
    
    @abstractmethod
    def generate(self, prompt: str, stream: bool = False, temperature: float = 0) -> str:
        """
        生成回答（接受纯文本 prompt）
        :param prompt: 提示词字符串
        :param stream: 是否流式输出
        :param temperature: 温度参数（控制随机性，0=确定性，1=创造性）
        :return: 生成的文本
        """
        pass
    
    @abstractmethod
    def chat(self, messages: list, stream: bool = False, temperature: float = 0) -> str:
        """
        Chat API 调用（接受消息列表）
        :param messages: 消息列表，格式: [{"role": "user", "content": "..."}]
        :param stream: 是否流式输出
        :param temperature: 温度参数（控制随机性，0=确定性，1=创造性）
        :return: 生成的文本
        """
        pass


# ============ OpenAI 实现 ============
class OpenAIClient(BaseLLMClient):
    """OpenAI API 客户端（支持 OpenAI / 兼容接口）"""
    
    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None, 
                 base_url: Optional[str] = None, timeout: Optional[int] = None):
        """
        :param model: 模型名称（不指定则从配置读取）
        :param api_key: API Key（不指定则从配置读取）
        :param base_url: API Base URL（用于兼容接口，如 DeepSeek）
        :param timeout: 超时时间（秒，不指定则从配置读取）
        """
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("请安装 openai: pip install openai")
        
        # 从配置文件获取默认值
        config = get_config()
        
        # 参数优先级：传入参数 > 配置文件
        self.model = model or config.llm.model
        
        try:
            self.client = OpenAI(
                api_key=api_key or config.llm.api_key,
                base_url=base_url or config.llm.base_url,
                timeout=timeout or config.llm.timeout
            )
        except Exception as e:
            # OpenAI库初始化失败（密钥缺失、配置错误等）
            raise ValueError(
                f"LLM 客户端初始化失败: {e}\n"
                "请检查：\n"
                "1. .env 文件中是否设置了 LLM_API_KEY\n"
                "2. API密钥是否有效"
            )
    
    def generate(self, prompt: str, stream: bool = False, temperature: float = 0) -> str:
        """使用 Chat API 实现 generate"""
        messages = [{"role": "user", "content": prompt}]
        return self.chat(messages, stream, temperature)
    
    def chat(self, messages: list, stream: bool = False, temperature: float = 0) -> str:
        """
        Chat API 调用
        :param messages: 消息列表
        :param stream: 是否流式输出
        :param temperature: 温度参数（0-1）
        """
        if stream:
            return self._chat_stream(messages, temperature)
        
        # 使用 OpenAI 自带的异常类型进行精确错误处理
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                stream=False
            )
            return response.choices[0].message.content
        except APITimeoutError as e:
            # 超时错误：转换成通用的 TimeoutError
            raise TimeoutError(f"LLM 调用超时（超时时间: {self.client.timeout}秒），请稍后重试")
        except RateLimitError as e:
            # 限流错误：提示用户等待
            raise RuntimeError("API 调用频率超限，请稍后重试（建议等待 60 秒）")
        except AuthenticationError as e:
            # 认证失败：提示检查配置
            raise ValueError(
                "API 认证失败，请检查：\n"
                "1. LLM_API_KEY 环境变量是否设置\n"
                "2. API Key 是否正确\n"
                "3. 账户是否欠费或过期"
            )
        except APIConnectionError as e:
            # 网络连接错误：提示检查网络和配置
            raise ConnectionError(
                f"无法连接到 API 服务（{self.client.base_url}），请检查：\n"
                "1. 网络连接是否正常\n"
                "2. LLM_BASE_URL 是否配置正确\n"
                "3. 是否需要配置代理"
            )
        except APIStatusError as e:
            # API 状态错误（4xx/5xx）：展示服务端返回的具体错误
            raise RuntimeError(
                f"API 返回错误（状态码: {e.status_code}）：{e.message}\n"
                f"请求 ID: {e.request_id}"
            )
        except Exception as e:
            # 其他错误继续向上抛（后续逐步处理）
            raise
    
    def _chat_stream(self, messages: list, temperature: float = 0) -> str:
        """流式调用"""
        logger.info(f"正在调用 {self.model} 模型（流式输出）")
        print("✅ 大语言模型响应:")  # 流式输出提示保留在控制台
        full_response = ""
        
        # 使用 OpenAI 自带的异常类型进行精确错误处理
        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                stream=True
            )
            
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    print(content, end="", flush=True)
                    full_response += content
            print()
            return full_response
        except APITimeoutError as e:
            print()  # 保持流式输出格式整洁
            logger.error(f"LLM调用超时: {e}")
            raise TimeoutError(f"LLM 调用超时（超时时间: {self.client.timeout}秒），请稍后重试")
        except RateLimitError as e:
            print()
            logger.error(f"API限流: {e}")
            raise RuntimeError("API 调用频率超限，请稍后重试（建议等待 60 秒）")
        except AuthenticationError as e:
            print()
            logger.error(f"API认证失败: {e}")
            raise ValueError(
                "API 认证失败，请检查:\n"
                "1. LLM_API_KEY 环境变量是否设置\n"
                "2. API Key 是否正确\n"
                "3. 账户是否欠费或过期"
            )
        except APIConnectionError as e:
            print()
            logger.error(f"API连接失败: {e}")
            raise ConnectionError(
                f"无法连接到 API 服务（{self.client.base_url}），请检查:\n"
                "1. 网络连接是否正常\n"
                "2. LLM_BASE_URL 是否配置正确\n"
                "3. 是否需要配置代理"
            )
        except APIStatusError as e:
            print()
            logger.error(f"API状态错误: status={e.status_code}, request_id={e.request_id}")
            raise RuntimeError(
                f"API 返回错误（状态码: {e.status_code}）：{e.message}\n"
                f"请求 ID: {e.request_id}"
            )
        except Exception as e:
            print()
            logger.error(f"LLM调用未知错误: {e}")
            raise


# ============ Ollama 实现 ============
class OllamaClient(BaseLLMClient):
    """Ollama 本地模型客户端"""
    
    def __init__(self, model: str = "deepseek-r1:7b"):
        """
        :param model: Ollama 模型名称
        """
        # 绕过代理访问本地 Ollama
        os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
        
        try:
            import ollama
            self.ollama = ollama
        except ImportError:
            raise ImportError("请安装 ollama: pip install ollama")
        
        self.model = model
    
    def generate(self, prompt: str, stream: bool = False, temperature: float = 0) -> str:
        """生成回答"""
        if stream:
            return self._generate_stream(prompt, temperature)
        
        resp = self.ollama.generate(
            model=self.model, 
            prompt=prompt, 
            stream=False,
            options={"temperature": temperature}
        )
        return resp["response"]
    
    def _generate_stream(self, prompt: str, temperature: float = 0) -> str:
        """流式生成"""
        full_response = ""
        for chunk in self.ollama.generate(
            model=self.model, 
            prompt=prompt, 
            stream=True,
            options={"temperature": temperature}
        ):
            content = chunk.get("response", "")
            print(content, end="", flush=True)
            full_response += content
        print()
        return full_response
    
    def chat(self, messages: list, stream: bool = False, temperature: float = 0) -> str:
        """Chat API 调用"""
        if stream:
            return self._chat_stream(messages, temperature)
        
        resp = self.ollama.chat(
            model=self.model, 
            messages=messages, 
            stream=False,
            options={"temperature": temperature}
        )
        return resp["message"]["content"]
    
    def _chat_stream(self, messages: list, temperature: float = 0) -> str:
        """流式 Chat"""
        full_response = ""
        for chunk in self.ollama.chat(
            model=self.model, 
            messages=messages, 
            stream=True,
            options={"temperature": temperature}
        ):
            content = chunk["message"]["content"]
            print(content, end="", flush=True)
            full_response += content
        print()
        return full_response


# ============ 工厂函数 ============
def create_llm_client(
    provider: Literal["openai", "ollama"] = "openai",
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None
) -> BaseLLMClient:
    """
    创建 LLM 客户端（工厂模式）
    
    :param provider: 后端类型 ("openai" 或 "ollama")
    :param model: 模型名称（不指定则使用默认值）
    :param api_key: API Key（仅 openai）
    :param base_url: API Base URL（仅 openai，用于兼容接口）
    :return: LLM 客户端实例
    
    示例：
        # OpenAI GPT-4
        client = create_llm_client("openai", model="gpt-4o-mini")
        
        # DeepSeek API（OpenAI 兼容）
        client = create_llm_client(
            "openai",
            model="deepseek-chat",
            base_url="https://api.deepseek.com"
        )
        
        # Ollama 本地模型
        client = create_llm_client("ollama", model="qwen:7b")
    """
    provider = provider.lower()
    
    if provider == "openai":
        model = model or "gpt-4o-mini"
        return OpenAIClient(model=model, api_key=api_key, base_url=base_url)
    
    elif provider == "ollama":
        model = model or "deepseek-r1:7b"
        return OllamaClient(model=model)
    
    else:
        raise ValueError(f"不支持的 provider: {provider}，请使用 'openai' 或 'ollama'")


# ============ 向后兼容 ============
LLMClient = OllamaClient  # 保持向后兼容
