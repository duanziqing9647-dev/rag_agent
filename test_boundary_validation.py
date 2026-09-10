"""
边界验证测试脚本
测试输入验证器和异常处理链路
"""
import sys
import os

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(__file__))

from utils.validators import validate_query, InputValidator
from utils.exceptions import QueryValidationError, InputValidationError


def test_query_validation():
    """测试查询验证功能"""
    print("=" * 60)
    print("测试 1: 查询验证功能")
    print("=" * 60)
    
    validator = InputValidator()
    
    # 测试用例
    test_cases = [
        ("正常查询", "什么是RAG?", True),
        ("空字符串", "", False),
        ("只有空格", "   ", False),
        ("超长查询", "A" * 10001, False),
        ("XSS攻击", "<script>alert('xss')</script>", False),
        ("JavaScript协议", "javascript:alert(1)", False),
        ("正常长文本", "这是一个正常的长查询" * 100, True),
    ]
    
    for name, query, should_pass in test_cases:
        try:
            result = validator.validate_query(query)
            if should_pass:
                print(f"✅ {name}: 通过 (长度: {len(result)})")
            else:
                print(f"❌ {name}: 应该失败但通过了")
        except QueryValidationError as e:
            if not should_pass:
                print(f"✅ {name}: 正确拒绝 - {e}")
            else:
                print(f"❌ {name}: 不应该失败 - {e}")
        except Exception as e:
            print(f"❌ {name}: 未预期异常 - {type(e).__name__}: {e}")
    
    print()


def test_response_validation():
    """测试响应验证功能"""
    print("=" * 60)
    print("测试 2: 响应验证功能")
    print("=" * 60)
    
    validator = InputValidator()
    
    test_cases = [
        ("正常响应", "这是一个正常的响应", True),
        ("空字符串", "", False),
        ("只有空格", "   ", False),
        ("数字类型", 123, False),
        ("None", None, False),
    ]
    
    for name, response, should_pass in test_cases:
        try:
            result = validator.validate_response(response)
            if should_pass:
                print(f"✅ {name}: 通过")
            else:
                print(f"❌ {name}: 应该失败但通过了")
        except InputValidationError as e:
            if not should_pass:
                print(f"✅ {name}: 正确拒绝 - {e}")
            else:
                print(f"❌ {name}: 不应该失败 - {e}")
        except Exception as e:
            print(f"❌ {name}: 未预期异常 - {type(e).__name__}: {e}")
    
    print()


def test_top_k_validation():
    """测试 top_k 参数验证"""
    print("=" * 60)
    print("测试 3: top_k 参数验证")
    print("=" * 60)
    
    # 模拟验证逻辑
    test_cases = [
        ("正常值", 5, True),
        ("边界值-最小", 1, True),
        ("边界值-最大", 100, True),
        ("零", 0, False),
        ("负数", -1, False),
        ("超大值", 101, False),
        ("字符串", "5", False),
        ("浮点数", 5.5, False),
    ]
    
    for name, top_k, should_pass in test_cases:
        try:
            # 验证逻辑
            if not isinstance(top_k, int) or top_k < 1 or top_k > 100:
                raise InputValidationError(
                    f"top_k必须是1-100的整数,当前值: {top_k}"
                )
            if should_pass:
                print(f"✅ {name}: 通过 (top_k={top_k})")
            else:
                print(f"❌ {name}: 应该失败但通过了")
        except InputValidationError as e:
            if not should_pass:
                print(f"✅ {name}: 正确拒绝 - {e}")
            else:
                print(f"❌ {name}: 不应该失败 - {e}")
    
    print()


def test_convenience_function():
    """测试便捷函数"""
    print("=" * 60)
    print("测试 4: 便捷函数")
    print("=" * 60)
    
    try:
        result = validate_query("正常查询")
        print(f"✅ validate_query()函数工作正常: '{result}'")
    except Exception as e:
        print(f"❌ validate_query()函数失败: {e}")
    
    try:
        result = validate_query("")
        print(f"❌ validate_query()应该拒绝空查询")
    except QueryValidationError as e:
        print(f"✅ validate_query()正确拒绝空查询: {e}")
    
    print()


def test_integration():
    """集成测试: 测试完整的调用链"""
    print("=" * 60)
    print("测试 5: 集成测试 (模拟 rag_tool_wrapper)")
    print("=" * 60)
    
    def mock_rag_tool_wrapper(query: str) -> str:
        """模拟 main.py 中的 rag_tool_wrapper"""
        try:
            # 验证查询
            query = validate_query(query)
            # 模拟检索成功
            return f"检索成功: {query}"
        except QueryValidationError as e:
            return f"查询输入有误: {e}"
        except InputValidationError as e:
            return f"参数配置错误: {e}"
    
    test_cases = [
        ("正常查询", "什么是机器学习?"),
        ("空查询", ""),
        ("XSS攻击", "<script>alert('xss')</script>"),
    ]
    
    for name, query in test_cases:
        result = mock_rag_tool_wrapper(query)
        print(f"📝 {name}:")
        print(f"   输入: {query[:50] if query else '(空)'}")
        print(f"   输出: {result}")
        print()


if __name__ == "__main__":
    print("\n🧪 开始边界验证测试\n")
    
    try:
        test_query_validation()
        test_response_validation()
        test_top_k_validation()
        test_convenience_function()
        test_integration()
        
        print("=" * 60)
        print("✅ 所有测试完成!")
        print("=" * 60)
    
    except Exception as e:
        print(f"\n❌ 测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
