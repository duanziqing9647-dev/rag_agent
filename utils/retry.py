"""
重试装饰器模块 - 自动重试机制
"""

import time
import functools
from typing import Callable, Tuple, Type
from utils.logger import get_logger

logger = get_logger(__name__)


def retry_on_failure(
    max_retries: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: Tuple[Type[Exception], ...] = (Exception,)
) -> Callable:
    """
    自动重试装饰器
    
    Args:
        max_retries: 最大重试次数
        delay: 初始延迟时间（秒）
        backoff: 退避倍数
        exceptions: 触发重试的异常类型
    """
    
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            current_delay = delay
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                
                except exceptions as e:
                    
                    if attempt >= max_retries:
                        logger.error(
                            f"函数 {func.__name__} 重试 {max_retries} 次后失败",
                            extra={"function": func.__name__, "exception": str(e)}
                        )
                        raise #单独使用：重新抛出当前 except 块正在处理的异常
                    
                    logger.warning(
                        f"函数 {func.__name__} 第 {attempt + 1} 次失败，"
                        f"{current_delay:.2f}秒后重试",
                        extra={"attempt": attempt + 1, "delay": current_delay}
                    )
                    
                    time.sleep(current_delay)
                    current_delay *= backoff
        
        return wrapper
    
    return decorator

