"""
测试 core/config_manager.py - 配置管理
"""
import pytest
import os
import sys
import yaml
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from core.config_manager import ConfigManager, get_config
from utils.exceptions import ConfigException


@pytest.mark.unit
class TestConfigLoading:
    """测试配置加载"""
    
    def test_load_valid_config(self, temp_config_file):
        """测试加载有效配置"""
        config = ConfigManager(temp_config_file)
        assert config.llm.provider == "openai"
        assert config.llm.model == "test-model"
        assert config.rag.chunk_size == 512
    
    def test_load_nonexistent_config(self):
        """测试加载不存在的配置文件"""
        with pytest.raises(ConfigException) as exc_info:
            ConfigManager("/nonexistent/config.yaml")
        assert "配置文件不存在" in str(exc_info.value)
    
    def test_load_invalid_yaml(self, temp_dir):
        """测试加载无效的YAML"""
        invalid_yaml = os.path.join(temp_dir, "invalid.yaml")
        with open(invalid_yaml, 'w') as f:
            f.write("invalid: yaml: content: [")
        
        with pytest.raises(ConfigException) as exc_info:
            ConfigManager(invalid_yaml)
        assert "配置文件格式错误" in str(exc_info.value)


@pytest.mark.unit
class TestConfigValidation:
    """测试配置校验"""
    
    def test_missing_required_field(self, temp_dir):
        """测试缺少必需字段"""
        config_path = os.path.join(temp_dir, "incomplete.yaml")
        incomplete_config = {
            "llm": {"provider": "openai"}
            # 缺少其他必需字段
        }
        with open(config_path, 'w') as f:
            yaml.dump(incomplete_config, f)
        
        with pytest.raises(ConfigException) as exc_info:
            ConfigManager(config_path)
        assert "配置校验失败" in str(exc_info.value)
    
    def test_invalid_value_type(self, temp_dir):
        """测试无效的值类型"""
        config_path = os.path.join(temp_dir, "wrong_type.yaml")
        wrong_type_config = {
            "llm": {
                "provider": "openai",
                "model": "test",
                "temperature": "not_a_number"  # 应该是float
            }
        }
        with open(config_path, 'w') as f:
            yaml.dump(wrong_type_config, f)
        
        with pytest.raises(ConfigException):
            ConfigManager(config_path)


@pytest.mark.unit
class TestEnvironmentOverride:
    """测试环境变量覆盖"""
    
    @patch.dict(os.environ, {"LLM_API_KEY": "env_key"})
    def test_env_override_api_key(self, temp_config_file):
        """测试环境变量覆盖API Key"""
        config = ConfigManager(temp_config_file)
        assert config.llm.api_key == "env_key"
    
    @patch.dict(os.environ, {"LLM_TEMPERATURE": "0.9"})
    def test_env_override_temperature(self, temp_config_file):
        """测试环境变量覆盖temperature"""
        config = ConfigManager(temp_config_file)
        assert config.llm.temperature == 0.9
    
    @patch.dict(os.environ, {"RAG_TOP_K": "5"})
    def test_env_override_top_k(self, temp_config_file):
        """测试环境变量覆盖top_k"""
        config = ConfigManager(temp_config_file)
        assert config.rag.top_k == 5


@pytest.mark.unit
class TestSingletonPattern:
    """测试单例模式"""
    
    def test_get_config_singleton(self, temp_config_file):
        """测试get_config返回单例"""
        config1 = get_config(temp_config_file)
        config2 = get_config()
        assert config1 is config2
    
    def test_get_config_loads_default_config(self):
        """测试get_config在没有参数时加载默认配置"""
        # reset_config在conftest中会自动调用，所以这里测试从头加载
        config = get_config()
        # 如果默认配置存在，应该成功加载
        assert config is not None
        assert config.llm is not None
        assert config.llm.provider is not None


@pytest.mark.unit
class TestConfigAccess:
    """测试配置访问"""
    
    def test_nested_access(self, temp_config_file):
        """测试嵌套属性访问"""
        config = ConfigManager(temp_config_file)
        assert config.retry.llm.max_retries == 3
        assert config.retry.llm.backoff_factor == 2.0
    
    def test_default_values(self, temp_config_file):
        """测试默认值"""
        config = ConfigManager(temp_config_file)
        # 检查是否有默认值（这些字段有defaults）
        assert hasattr(config.llm, 'temperature')
        assert hasattr(config.rag, 'chunk_size')
        # 验证默认值存在
        assert config.llm.temperature > 0
        assert config.rag.chunk_size > 0
