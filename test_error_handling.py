"""
错误处理测试脚本
"""
import os

print("=" * 60)
print("错误处理测试")
print("=" * 60)

# 测试1: 初始化错误 - API密钥无效
print("\n【测试1】API密钥缺失")
print("-" * 60)

original_key = os.environ.get("LLM_API_KEY")
if original_key:
    del os.environ["LLM_API_KEY"]

try:
    from core.llm_client import create_llm_client
    client = create_llm_client(provider="openai", model="test", api_key=None, base_url="http://test")
    print("❌ 失败：应该抛出异常")
except ValueError as e:
    print(f"✅ 成功: {e}")
finally:
    if original_key:
        os.environ["LLM_API_KEY"] = original_key

# 测试2: 知识库路径不存在
print("\n【测试2】知识库路径不存在")
print("-" * 60)

try:
    from tools.rag_tool import RAGTool
    rag = RAGTool(storage_path="/nonexistent/path", collection_name="test")
    print("❌ 失败：应该抛出异常")
except FileNotFoundError as e:
    print(f"✅ 成功: {e}")

# 测试3: 工具不存在
print("\n【测试3】工具不存在")
print("-" * 60)

from agent.tool_executor import ToolExecutor
executor = ToolExecutor()
executor.register("test_tool", lambda x: x, "测试", {"input": "输入"})

result = executor.execute("nonexistent_tool", {})
if "不存在" in result and "可用工具" in result:
    print(f"✅ 成功:\n{result}")
else:
    print(f"❌ 失败: {result}")

# 测试4: 参数错误
print("\n【测试4】工具参数错误")
print("-" * 60)

def strict_tool(req: str, num: int):
    return f"{req}-{num}"

executor.register("strict", strict_tool, "测试", {"req": "str", "num": "int"})
result = executor.execute("strict", {"req": "test"})

if "参数错误" in result and "期望的参数格式" in result:
    print(f"✅ 成功:\n{result}")
else:
    print(f"❌ 失败: {result}")

# 测试5: JSON解析错误
print("\n【测试5】JSON解析错误")
print("-" * 60)

from agent.react_agent import ReActAgent

class MockLLM:
    def generate(self, prompt, stream=False, temperature=0):
        return "dummy"

agent = ReActAgent(MockLLM(), executor, max_iterations=1)

# 错误JSON（单引号）
bad_json = "Action: test\nAction Input: {'key': 'value'}"
action = agent._parse_action(bad_json)

if action and "error" in action:
    print(f"✅ 成功检测错误: {action['error']}")
else:
    print(f"❌ 失败: {action}")

# 正确JSON（双引号）
good_json = 'Action: test\nAction Input: {"key": "value"}'
action2 = agent._parse_action(good_json)

if action2 and "error" not in action2:
    print(f"✅ 正确JSON成功: {action2}")
else:
    print(f"❌ 失败: {action2}")

print("\n" + "=" * 60)
print("测试完成")
print("=" * 60)
