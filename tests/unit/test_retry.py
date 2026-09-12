"""
测试 utils/retry.py - 重试装饰器
"""
import pytest
import sys
import os
from unittest.mock import Mock, patch, call

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from utils.retry import retry_on_failure


@pytest.mark.unit
class TestRetryOnFailure:
    """测试 retry_on_failure 装饰器"""
    
    @patch('utils.retry.time.sleep')
    def test_success_on_first_attempt(self, mock_sleep):
        """测试：首次调用成功，不触发重试"""
        # 创建一个总是成功的函数
        mock_func = Mock(return_value="成功结果")
        
        @retry_on_failure(max_retries=3)
        def stable_func():
            return mock_func()
        
        # 执行
        result = stable_func()
        
        # 验证
        assert result == "成功结果"
        assert mock_func.call_count == 1  # 只调用1次
        assert mock_sleep.call_count == 0  # 没有延迟
    
    @patch('utils.retry.time.sleep')
    def test_success_after_one_retry(self, mock_sleep):
        """测试：第2次调用成功（重试1次）"""
        # 创建一个"失败1次后成功"的函数
        mock_func = Mock(side_effect=[
            ValueError("第1次失败"),
            "第2次成功"
        ])
        
        @retry_on_failure(max_retries=3, delay=1.0)
        def unstable_func():
            return mock_func()
        
        # 执行
        result = unstable_func()
        
        # 验证
        assert result == "第2次成功"
        assert mock_func.call_count == 2  # 调用2次
        assert mock_sleep.call_count == 1  # 延迟1次
        mock_sleep.assert_called_once_with(1.0)  # 延迟1秒
    
    @patch('utils.retry.time.sleep')
    def test_all_attempts_fail(self, mock_sleep):
        """测试：达到最大重试次数后仍失败，抛出最后的异常"""
        # 创建一个总是失败的函数
        mock_func = Mock(side_effect=ValueError("持续失败"))
        
        @retry_on_failure(max_retries=2, delay=0.5)
        def always_fail():
            return mock_func()
        
        # 执行并验证抛出异常
        with pytest.raises(ValueError) as exc_info:
            always_fail()
        
        assert "持续失败" in str(exc_info.value)
        assert mock_func.call_count == 3  # 初次调用 + 2次重试 = 3次
        assert mock_sleep.call_count == 2  # 延迟2次
    
    @patch('utils.retry.time.sleep')
    def test_exponential_backoff(self, mock_sleep):
        """测试：指数退避延迟计算正确"""
        mock_func = Mock(side_effect=[
            ValueError("失败1"),
            ValueError("失败2"),
            ValueError("失败3"),
            "成功"
        ])
        
        @retry_on_failure(max_retries=3, delay=1.0, backoff=3.0)
        def func_with_backoff():
            return mock_func()
        
        # 执行
        result = func_with_backoff()
        
        # 验证延迟序列：1.0, 3.0, 9.0
        assert result == "成功"
        calls = mock_sleep.call_args_list
        assert calls[0] == call(1.0)   # delay
        assert calls[1] == call(3.0)   # delay * backoff
        assert calls[2] == call(9.0)   # delay * backoff^2
    
    @patch('utils.retry.time.sleep')
    def test_zero_retries(self, mock_sleep):
        """测试：max_retries=0 时，失败后不重试"""
        mock_func = Mock(side_effect=ValueError("失败"))
        
        @retry_on_failure(max_retries=0)
        def no_retry_func():
            return mock_func()
        
        # 执行并验证
        with pytest.raises(ValueError):
            no_retry_func()
        
        assert mock_func.call_count == 1  # 只调用1次
        assert mock_sleep.call_count == 0  # 没有延迟
