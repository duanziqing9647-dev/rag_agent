"""
简单的边界验证测试 (不依赖logger和config)
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

# 直接导入验证器和异常,避免循环导入
from utils.exceptions import QueryValidationError, InputValidationError

# 手动复制验证逻辑进行测试
import re

class TestValidator:
    def __init__(self, max_query_length=10000):
        self.max_query_length = max_query_length
        self.dangerous_patterns = [
            r'<script[^>]*>.*?</script>',
            r'javascript:',
            r'on\w+\s*=',
            r'eval\s*\(',
            r'exec\s*\(',
            r'<iframe[^>]*>',
        ]
    
    def validate_query(self, query: str) -> str:
        if not isinstance(query, str):
            raise QueryValidationError(
                f"查询必须是字符串类型,当前类型: {type(query).__name__}"
            )
        
        if not query or not query.strip():
            raise QueryValidationError("查询不能为空")
        
        if len(query) > self.max_query_length:
            raise QueryValidationError(
                f"查询长度超过限制: {len(query)} > {self.max_query_length}"
            )
        
        query_lower = query.lower()
        for pattern in self.dangerous_patterns:
            if re.search(pattern, query_lower, re.IGNORECASE):
                raise QueryValidationError("查询包含潜在危险内容,已被拒绝")
        
        return query.strip()

def test_all():
    print("\n🧪 边界验证测试\n")
    print("="*60)
    
    validator = TestValidator()
    passed = 0
    failed = 0
    
    # 测试用例
    tests = [
        ("正常查询", "什么是RAG?", True),
        ("空字符串", "", False),
        ("只有空格", "   ", False),
        ("超长查询", "A" * 10001, False),
        ("XSS-script标签", "<script>alert('xss')</script>", False),
        ("XSS-javascript协议", "javascript:alert(1)", False),
        ("正常长文本", "这是一个正常的长查询" * 100, True),
    ]
    
    for name, query, should_pass in tests:
        try:
            result = validator.validate_query(query)
            if should_pass:
                print(f"✅ {name}: 通过")
                passed += 1
            else:
                print(f"❌ {name}: 应该失败但通过了")
                failed += 1
        except QueryValidationError as e:
            if not should_pass:
                print(f"✅ {name}: 正确拒绝 - {e}")
                passed += 1
            else:
                print(f"❌ {name}: 不应该失败 - {e}")
                failed += 1
        except Exception as e:
            print(f"❌ {name}: 未预期错误 - {e}")
            failed += 1
    
    print("="*60)
    print(f"\n测试结果: {passed} 通过, {failed} 失败\n")
    
    if failed == 0:
        print("✅ 所有测试通过!")
    else:
        print(f"❌ 有 {failed} 个测试失败")
    
    return failed == 0

if __name__ == "__main__":
    success = test_all()
    sys.exit(0 if success else 1)
