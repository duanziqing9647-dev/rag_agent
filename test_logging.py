#!/usr/bin/env python3
"""测试日志系统"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from utils.logger import get_logger
from core.config_manager import get_config

def test_logger():
    print("="*60)
    print("日志系统测试")
    print("="*60)
    
    # 1. 测试获取logger
    print("\n1. 测试获取logger...")
    logger = get_logger(__name__)
    print("   ✓ Logger创建成功")
    
    # 2. 测试不同级别的日志
    print("\n2. 测试日志输出...")
    logger.debug("DEBUG级别日志 - 调试信息")
    logger.info("INFO级别日志 - 一般信息")
    logger.warning("WARNING级别日志 - 警告信息")
    logger.error("ERROR级别日志 - 错误信息")
    print("   ✓ 各级别日志已输出")
    
    # 3. 检查日志配置
    print("\n3. 检查日志配置...")
    config = get_config()
    log_config = config.logging
    log_file = Path(log_config.file_path)
    
    print(f"   日志级别: {log_config.level}")
    print(f"   日志文件: {log_config.file_path}")
    
    # 4. 检查日志文件
    print("\n4. 检查日志文件...")
    if log_file.exists():
        file_size = log_file.stat().st_size
        print(f"   ✓ 日志文件已创建: {log_file}")
        print(f"   ✓ 当前大小: {file_size} 字节")
        
        with open(log_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            print(f"   ✓ 总行数: {len(lines)}")
            if lines:
                print("\n   最后3行:")
                for line in lines[-3:]:
                    print(f"   {line.rstrip()}")
    else:
        print(f"   ✗ 日志文件不存在")
    
    print("\n" + "="*60)
    print("测试完成！")
    print("="*60)

if __name__ == "__main__":
    test_logger()
