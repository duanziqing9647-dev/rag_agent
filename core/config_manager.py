"""
配置管理模块
负责加载、校验和管理系统配置
"""
import os
import re
from pathlib import Path
from typing import Optional, List
from pydantic import BaseModel, Field
import yaml
from dotenv import load_dotenv
from utils.logger import get_logger

logger = get_logger(__name__)


# ============ 配置数据模型（使用 Pydantic） ============

class LLMConfig(BaseModel):
    """LLM 配置"""
    provider: str = "openai"
    model: str = "deepseek-v4-pro"
    api_key: str
    base_url: str
    temperature: float = 0.7
    max_tokens: int = 2000
    timeout: int = 30
    retry_attempts: int = 3


class RAGConfig(BaseModel):
    """RAG 配置"""
    embedding_model: str = "nomic-embed-text"
    storage_path: str = "./qdrant_storage"
    collection_name: str = "rag_collection"
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k: int = 3
    min_score: float = 0.5


class AgentConfig(BaseModel):
    """Agent 配置"""
    max_iterations: int = 5
    enable_tools: List[str] = Field(default_factory=lambda: ["knowledge_base"])


class LoggingConfig(BaseModel):
    """日志配置"""
    level: str = "INFO"
    file_path: str = "./logs/agent_rag.log"
    max_file_size: str = "10MB"
    backup_count: int = 5
    console_output: bool = True


class PerformanceConfig(BaseModel):
    """性能配置"""
    enable_cache: bool = False
    enable_metrics: bool = True


class RetryStrategyConfig(BaseModel):
    """单个重试策略配置"""
    max_retries: int = 3
    initial_delay: float = 1.0
    backoff_factor: float = 2.0


class RetryConfig(BaseModel):
    """重试策略配置"""
    llm: RetryStrategyConfig
    vector_store: RetryStrategyConfig
    tool: RetryStrategyConfig


class AppConfig(BaseModel):
    """应用总配置"""
    llm: LLMConfig
    rag: RAGConfig
    agent: AgentConfig
    logging: LoggingConfig
    performance: PerformanceConfig
    retry: RetryConfig


# ============ 配置加载器 ============

class ConfigManager:
    """配置管理器（单例模式）"""
    
    # 类变量：用于存储唯一的 ConfigManager 实例（单例模式的核心）
    # 初始值为 None，第一次创建时会被赋值，之后所有调用都返回这个实例
    _instance: Optional['ConfigManager'] = None
    _config: Optional[AppConfig] = None
    
    def __new__(cls):
        """重写对象创建方法以实现单例模式
        
        __new__ 在 __init__ 之前被调用，负责创建对象实例
        这里通过检查 _instance 是否已存在来确保只创建一个实例
        """
        if cls._instance is None:
            # 第一次创建：调用父类 object 的 __new__ 方法创建实例，并保存到 _instance
            cls._instance = super().__new__(cls)
        # 返回保存的实例（第一次是新创建的，之后都是同一个）
        return cls._instance
    
    def __init__(self):
        """初始化配置管理器"""
        if self._config is None:
            self._load_config()
    
    def _load_config(self):
        """加载配置文件"""
        # 1. 加载环境变量
        load_dotenv()
        
        # 2. 确定配置文件路径
        config_path = self._get_config_path()
        
        if not config_path.exists():
            raise FileNotFoundError(
                f"配置文件不存在: {config_path}\n"
                f"请确保 config/config.yaml 文件存在"
            )
        
        # 3. 读取 YAML 文件
        with open(config_path, 'r', encoding='utf-8') as f:
            yaml_data = yaml.safe_load(f) #会得到 Python 字典
        
        # 4. 替换环境变量占位符
        yaml_data = self._replace_env_vars(yaml_data)
        
        # 5. 使用 Pydantic 校验并创建配置对象
        try:
            self._config = AppConfig(**yaml_data)
        except Exception as e:
            raise ValueError(f"配置文件格式错误: {e}")
    
    def _get_config_path(self) -> Path:
        """获取配置文件路径"""
        # 从当前文件位置向上查找项目根目录
        current_file = Path(__file__)
        project_root = current_file.parent.parent  # agent_rag/
        config_path = project_root / "config" / "config.yaml" #pathlib的特殊用法
        return config_path
    
    def _replace_env_vars(self, data):
        """递归替换配置中的环境变量占位符"""
        if isinstance(data, dict):     # 如果是字典
            return {k: self._replace_env_vars(v) for k, v in data.items()}   # 递归处理每个值
        elif isinstance(data, list):
            return [self._replace_env_vars(item) for item in data]
        elif isinstance(data, str):
            # 替换 ${VAR_NAME} 格式的环境变量
            pattern = r'\$\{([^}]+)\}'
            matches = re.findall(pattern, data)
            for var_name in matches:
                env_value = os.getenv(var_name)
                if env_value is None:
                    raise ValueError(
                        f"环境变量 {var_name} 未设置\n"
                        f"请在 .env 文件中添加: {var_name}=your_value"
                    )
                data = data.replace(f'${{{var_name}}}', env_value)
            return data
        else:
            return data
    
    @property  #把方法伪装成属性，调用的时候不用加括号
    def config(self) -> AppConfig:
        """获取配置对象"""
        return self._config


# ============ 全局配置获取函数 ============

_config_manager: Optional[ConfigManager] = None


def get_config() -> AppConfig:
    """
    获取全局配置对象（单例模式）
    
    使用示例：
        from core.config_manager import get_config
        config = get_config()
        print(config.llm.model)
    """
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager.config
