"""
日志系统模块
提供统一的日志配置，支持控制台和文件双输出
"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def _parse_size(size_str: str) -> int:
    """
    解析文件大小字符串（如 "10MB"）为字节数
    
    参数:
        size_str: 大小字符串，如 "10MB", "1GB"
    
    返回:
        对应的字节数
    
    示例:
        "10MB" → 10 * 1024 * 1024 = 10485760
    """
    # 去掉空格，转大写
    size_str = size_str.strip().upper()
    
    # 单位映射表：单位名 → 倍数
    units = {
        'KB': 1024,           # 1KB = 1024字节
        'MB': 1024 ** 2,      # 1MB = 1024 * 1024字节
        'GB': 1024 ** 3,      # 1GB = 1024^3字节
    }
    
    # 遍历每个单位，看字符串是否以它结尾
    for unit, multiplier in units.items():
        if size_str.endswith(unit):
            # 提取数字部分（去掉单位）
            number_part = size_str[:-len(unit)]
            # 转成整数，乘以倍数
            return int(number_part) * multiplier
    
    # 如果没单位，直接返回整数
    return int(size_str)


def get_logger(name: str = "agent_rag") -> logging.Logger:
    """
    获取配置好的日志记录器（单例模式）
    
    参数:
        name: 日志记录器名称（默认 "agent_rag"）
    
    返回:
        配置好的 Logger 对象
    
    功能:
        1. 同时输出到控制台和文件
        2. 控制台格式简洁：INFO - 消息内容
        3. 文件格式详细：时间 - 名称 - 级别 - 消息
        4. 文件自动滚动（大小超限时自动切换）
    
    使用示例:
        logger = get_logger()
        logger.info("程序启动成功")
        logger.error("连接失败")
    """
    # 1: 获取或创建记录器
    # getLogger(name) 是单例：同名永远返回同一个对象
    logger = logging.getLogger(name)
    
    # 2: 检查是否已配置过
    # handlers 是列表，存放所有输出通道
    # 如果有内容，说明之前配置过了，直接返回
    if logger.handlers:
        return logger
    
    # 3: 读取配置文件 (延迟导入避免循环依赖)
    from core.config_manager import get_config
    config = get_config()
    log_config = config.logging  

    # 4: 设置日志级别
    logger.setLevel(log_config.level)
    
    # 5: 创建控制台输出通道
    # StreamHandler() 会把日志输出到屏幕（标准输出）
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_config.level)
    
    # 6: 设置控制台格式
    # %(levelname)s → 级别名（INFO/ERROR等）
    # %(message)s → 你写的消息内容
    # 效果：INFO - 配置加载成功
    console_formatter = logging.Formatter('%(levelname)s - %(message)s')
    console_handler.setFormatter(console_formatter)
    
    # 7: 创建文件输出通道（带滚动）
    # 先确保日志目录存在
    log_path = Path(log_config.file_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 解析文件大小限制（"10MB" → 10485760字节）
    max_bytes = _parse_size(log_config.max_file_size)
    
    # RotatingFileHandler 功能：
    # - 写入文件
    # - 文件达到 maxBytes 时，重命名为 .1，创建新文件
    # - 只保留最新的 backupCount 个文件
    file_handler = RotatingFileHandler(
        log_config.file_path,              # 文件路径
        maxBytes=max_bytes,                # 单文件最大大小
        backupCount=log_config.backup_count  # 保留几个历史文件
    )
    file_handler.setLevel(log_config.level)
    
    # 8: 设置文件格式
    # 效果：2024-01-15 10:30:25 - agent_rag - INFO - 配置加载成功
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(file_formatter)
    
    # 9: 把通道添加到记录器
    # 一个记录器可以有多个通道，日志会发送到所有通道
    if log_config.console_output:  # 如果配置允许控制台输出
        logger.addHandler(console_handler)
    logger.addHandler(file_handler)  # 总是输出到文件
    
    return logger
