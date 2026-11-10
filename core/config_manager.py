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
from utils.exceptions import ConfigException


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


class ChunkFallbackConfig(BaseModel):
    """超大段落兜底切分配置（单个段落自身超过 chunk_size 时，用滑动窗口切开）"""
    enabled: bool = True                      # 总开关；false 则保持"只合并不拆"的旧行为
    prefer_sentence_boundary: bool = True     # true=切点优先回退到句末标点；false=纯硬切


class RAGConfig(BaseModel):
    """RAG 配置"""
    embedding_model: str = "bge-m3"
    storage_path: str = "./qdrant_storage"
    # 集合名默认值保持通用名；实际线上集合由 config.yaml 指定（当前 rag_collection_bgem3）
    collection_name: str = "rag_collection"
    chunk_size: int = 300
    chunk_overlap: int = 50
    top_k: int = 3
    min_score: float = 0.5
    hybrid_enabled: bool = True         # 混合召回总开关；true=向量+BM25 经 RRF 融合（默认），false=纯向量
    hybrid_recall_n: int = 10           # 混合模式下每路初召回候选数（融合池大小）
    rerank_enabled: bool = True         # LLM 重排序开关；实测 MRR 0.517→0.867、未命中 8/20→1/20，默认开
    rerank_model: str = "deepseek-chat" # 重排专用模型：高频结构化判断，须用非推理快模型（推理模型单题可达 125s 必超时）
    rerank_candidate_n: int = 10        # 重排前先召回多少候选送 LLM
    rerank_max_chunk_chars: int = 300   # 每个候选片段送入 LLM 时的最大字符数（控制上下文与费用）
    rerank_top1_anchor: bool = True     # 只采纳重排榜首，其余槽位回填召回原序（A/B：CRUD R@3 0.850→0.884、技术 0.684→0.711，默认开）
    split_fallback: ChunkFallbackConfig = Field(default_factory=ChunkFallbackConfig)
    # ============ 长期记忆（第三层记忆）配置 ============
    long_term_memory_enabled: bool = True       # 长期记忆总开关；false=不入库也不检索
    memory_collection_name: str = "rag_memory"  # 长期记忆独立集合名（与知识库隔离）
    memory_quality_threshold: float = 4.0        # LLM 质量评分达到此值才入库（1-5，默认4）
    memory_similarity_threshold: float = 0.85    # 去重相似度阈值，超过视为重复问题并更新
    memory_top_k: int = 3                         # 检索历史记忆时返回的条数


class ContextConfig(BaseModel):
    """上下文（短期记忆）配置"""
    window_size: int = 5    # 滑动窗口保留的最近问答轮数


class AgentConfig(BaseModel):
    """Agent 配置"""
    max_iterations: int = 5
    enable_tools: List[str] = Field(default_factory=lambda: ["knowledge_base"])


class QueryConfig(BaseModel):
    """Query 处理配置"""
    intent_enabled: bool = True
    decomposition_enabled: bool = True
    rewrite_enabled: bool = True
    max_sub_questions: int = 3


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
    context: ContextConfig = Field(default_factory=ContextConfig)
    agent: AgentConfig
    query: QueryConfig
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
    _config_path: Optional[str] = None
    _initialized: bool = False
    
    def __new__(cls, config_path: Optional[str] = None):
        """重写对象创建方法以实现单例模式
        
        __new__ 在 __init__ 之前被调用，负责创建对象实例
        这里通过检查 _instance 是否已存在来确保只创建一个实例
        """
        if cls._instance is None:
            # 第一次创建：调用父类 object 的 __new__ 方法创建实例，并保存到 _instance
            cls._instance = super().__new__(cls)
        # 返回保存的实例（第一次是新创建的，之后都是同一个）
        return cls._instance
    
    def __init__(self, config_path: Optional[str] = None):
        """初始化配置管理器
        
        Args:
            config_path: 配置文件路径，如果不提供则使用默认路径
        """
        # 如果提供了配置文件路径，重置配置状态以加载新配置（用于测试）
        if config_path is not None:
            self._config = None
            self._config_path = config_path
            self._initialized = False
        
        # 只在未初始化时加载配置
        if not self._initialized and self._config is None:
            self._load_config()
    
    def _load_config(self):
        """加载配置文件"""
        # 1. 加载环境变量
        load_dotenv()
        
        # 2. 确定配置文件路径
        config_path = self._get_config_path()
        
        if not Path(config_path).exists():
            raise ConfigException(
                f"配置文件不存在: {config_path}\n"
                f"请确保 config/config.yaml 文件存在"
            )
        
        # 3. 读取 YAML 文件
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                yaml_data = yaml.safe_load(f) #会得到 Python 字典
        except yaml.YAMLError as e:
            raise ConfigException(f"配置文件格式错误: {e}")
        
        # 4. 替换环境变量占位符
        yaml_data = self._replace_env_vars(yaml_data)
        
        # 5. 使用 Pydantic 校验并创建配置对象
        try:
            self._config = AppConfig(**yaml_data)
            self._initialized = True
        except Exception as e:
            raise ConfigException(f"配置校验失败: {e}")
    
    def _get_config_path(self) -> Path:
        """获取配置文件路径"""
        # 如果指定了配置文件路径，使用指定的路径
        if self._config_path is not None:
            return Path(self._config_path)
        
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
    
    def __getattr__(self, name: str):
        """代理属性访问到_config对象
        
        这样可以直接访问 config.llm 而不是 config.config.llm
        """
        if name.startswith('_'):
            # 避免无限递归，以_开头的属性直接调用父类
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        
        if self._config is not None and hasattr(self._config, name):
            return getattr(self._config, name)
        
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


# ============ 全局配置获取函数 ============

_config_manager: Optional[ConfigManager] = None


def get_config(config_path: Optional[str] = None) -> AppConfig:
    """
    获取全局配置对象（单例模式）
    
    Args:
        config_path: 可选的配置文件路径，如果提供则使用指定路径加载配置
    
    使用示例：
        from core.config_manager import get_config
        config = get_config()
        print(config.llm.model)
        
        # 或者在测试中指定配置文件
        config = get_config('/path/to/test_config.yaml')
    """
    global _config_manager
    if config_path is not None:
        # 如果提供了配置文件路径，重置单例以加载新配置
        _config_manager = ConfigManager(config_path)
    elif _config_manager is None:
        _config_manager = ConfigManager()
    
    if _config_manager.config is None:
        raise ConfigException("配置未初始化，请先调用 get_config() 或 ConfigManager()")
    
    return _config_manager.config


def reset_config() -> None:
    """
    重置全局配置（仅用于测试）
    
    在测试中使用此函数重置ConfigManager单例状态
    """
    global _config_manager
    ConfigManager._instance = None
    ConfigManager._config = None
    ConfigManager._config_path = None
    ConfigManager._initialized = False
    _config_manager = None
