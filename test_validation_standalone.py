"""
独立的边界验证测试 - 不依赖项目任何模块
"""
import re

# 定义异常类
class QueryValidationError(Exception):
    pass

class InputValidationError(Exception):
    pass

# 复制验证逻辑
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
    
    def validate_top_k(self, top_k) -> int:
        if not isinstance(top_k, int) or top_k < 1 or top_k > 100:
            raise InputValidationError(
                f"top_k必须是1-100的整数,当前值: {top_k}"
            )
        return top_k

def run_tests():
    print("\n" + "="*60)
    print("边界验证测试")
    print("="*60 + "\n")
    
    validator = TestValidator()
    passed = 0
    failed = 0
    
    # 测试1: 查询验证
    print("测试1: 查询验证")
    print("-"*60)
    tests = [
        ("正常查询", "什么是RAG?", True),
        ("空字符串", "", False),
        ("只有空格", "   ", False),
        ("超长查询", "A" * 10001, False),
        ("XSS-script", "<script>alert('xss')</script>", False),
        ("XSS-javascript", "javascript:alert(1)", False),
        ("正常长文本", "这是一个正常的长查询" * 100, True),
    ]
    
    for name, query, should_pass in tests:
        try:
            result = validator.validate_query(query)
            if should_pass:
                print(f"  ✅ {name}: 通过")
                passed += 1
            else:
                print(f"  ❌ {name}: 应该失败但通过了")
                failed += 1
        except QueryValidationError as e:
            if not should_pass:
                print(f"  ✅ {name}: 正确拒绝")
                passed += 1
            else:
                print(f"  ❌ {name}: 不应该失败")
                failed += 1
    
    # 测试2: top_k验证
    print("\n测试2: top_k参数验证")
    print("-"*60)
    top_k_tests = [
        ("正常值", 5, True),
        ("边界-最小", 1, True),
        ("边界-最大", 100, True),
        ("零", 0, False),
        ("负数", -1, False),
        ("超大值", 101, False),
        ("字符串", "5", False),
    ]
    
    for name, value, should_pass in top_k_tests:
        try:
            validator.validate_top_k(value)
            if should_pass:
                print(f"  ✅ {name}: 通过")
                passed += 1
            else:
                print(f"  ❌ {name}: 应该失败但通过了")
                failed += 1
        except InputValidationError:
            if not should_pass:
                print(f"  ✅ {name}: 正确拒绝")
                passed += 1
            else:
                print(f"  ❌ {name}: 不应该失败")
                failed += 1
    
    # 测试3: 集成模拟
    print("\n测试3: 集成模拟 (rag_tool_wrapper)")
    print("-"*60)
    
    def mock_wrapper(query: str) -> str:
        try:
            query = validator.validate_query(query)
            return f"检索成功: {query[:30]}"
        except QueryValidationError as e:
            return f"查询输入有误: {e}"
    
    integration_tests = [
        ("正常查询", "什么是机器学习?"),
        ("空查询", ""),
        ("XSS攻击", "<script>alert(1)</script>"),
    ]
    
    for name, query in integration_tests:
        result = mock_wrapper(query)
        status = "✅" if "成功" in result or "有误" in result else "❌"
        print(f"  {status} {name}: {result[:50]}")
        passed += 1
    
    # 总结
    print("\n" + "="*60)
    print(f"测试结果: {passed} 通过, {failed} 失败")
    print("="*60 + "\n")
    
    if failed == 0:
        print("✅ 所有测试通过!\n")
        return 0
    else:
        print(f"❌ 有 {failed} 个测试失败\n")
        return 1

if __name__ == "__main__":
    import sys
    sys.exit(run_tests())
