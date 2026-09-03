# 工具（Tool）设计指南

## 什么是 Agent Tool

Agent Tool 是 Agent 系统与外部世界交互的接口。通过工具，Agent 可以：
- 获取外部信息（搜索、查询数据库）
- 执行操作（发送邮件、调用 API）
- 处理数据（计算、格式转换）

## 工具的基本结构

```python
class Tool:
    def __init__(self):
        self.name = "tool_name"
        self.description = "工具的功能描述，让 LLM 知道何时使用"
        self.parameters = {
            "type": "object",
            "properties": {
                "param1": {
                    "type": "string",
                    "description": "参数说明"
                }
            },
            "required": ["param1"]
        }
    
    def execute(self, **kwargs):
        """执行工具逻辑"""
        param1 = kwargs.get("param1")
        # 具体实现
        return result
```

## 设计原则

### 1. 单一职责

每个工具只做一件事，做好一件事。

**差**：
```python
def multi_purpose_tool(action, data):
    if action == "search":
        return search(data)
    elif action == "calculate":
        return calculate(data)
    elif action == "send_email":
        return send_email(data)
```

**好**：
```python
def search_tool(query):
    return search(query)

def calculator_tool(expression):
    return calculate(expression)

def email_tool(to, subject, body):
    return send_email(to, subject, body)
```

### 2. 清晰的描述

Description 是 LLM 决定是否使用工具的唯一依据，必须：
- 清晰说明工具的功能
- 明确适用场景
- 提供使用示例

**差**：
```python
description = "搜索工具"
```

**好**：
```python
description = """
在知识库中搜索技术文档。
适用于查询：技术概念、API 用法、最佳实践等。
示例：search_knowledge_base("什么是 RAG")
"""
```

### 3. 参数设计

#### 参数数量
- 参数越少越好，降低 LLM 出错概率
- 如果参数超过 3 个，考虑拆分成多个工具

#### 参数类型
优先使用简单类型：
- ✅ string, int, bool
- ❌ 复杂对象、嵌套结构

#### 默认值
为非必需参数提供合理默认值：
```python
def search_tool(query: str, top_k: int = 5, threshold: float = 0.7):
    pass
```

#### 参数验证
在工具内部验证参数：
```python
def calculator_tool(expression: str):
    if not expression or not isinstance(expression, str):
        return "错误：表达式不能为空"
    
    try:
        result = eval(expression)  # 实际使用时注意安全性
        return f"计算结果：{result}"
    except Exception as e:
        return f"计算失败：{str(e)}"
```

### 4. 错误处理

工具不应该抛出异常，而是返回友好的错误信息：

```python
def web_search(query: str):
    try:
        results = search_api.search(query)
        if not results:
            return "未找到相关结果，建议尝试其他关键词"
        return format_results(results)
    except ConnectionError:
        return "网络连接失败，请稍后重试"
    except Exception as e:
        return f"搜索失败：{str(e)}"
```

### 5. 输出格式

#### 结构化输出
如果工具返回多个信息，使用结构化格式：
```python
def get_weather(city: str):
    data = fetch_weather(city)
    return {
        "temperature": data["temp"],
        "humidity": data["humidity"],
        "condition": data["condition"],
        "formatted": f"{city}当前温度{data['temp']}°C，湿度{data['humidity']}%，{data['condition']}"
    }
```

#### 控制长度
避免返回过长内容：
```python
def search_knowledge_base(query: str, top_k: int = 3):
    results = vector_db.search(query, top_k=top_k)
    # 限制每个结果的长度
    formatted = []
    for r in results:
        content = r.content[:500] + "..." if len(r.content) > 500 else r.content
        formatted.append(f"[{r.source}]\n{content}")
    return "\n\n".join(formatted)
```

## 常见工具类型及实现

### 1. 搜索工具

```python
class SearchKnowledgeBaseTool:
    name = "search_knowledge_base"
    description = """
    在技术文档知识库中搜索相关内容。
    适用于查询技术概念、使用方法、最佳实践等。
    """
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索关键词或问题"
            }
        },
        "required": ["query"]
    }
    
    def execute(self, query: str):
        try:
            results = rag_engine.search_similar(query, top_k=3)
            if not results:
                return "知识库中未找到相关内容"
            
            formatted = []
            for i, doc in enumerate(results, 1):
                formatted.append(
                    f"【文档{i}】来源：{doc.metadata.get('source', 'unknown')}\n"
                    f"{doc.page_content[:300]}..."
                )
            return "\n\n".join(formatted)
        except Exception as e:
            return f"搜索失败：{str(e)}"
```

### 2. 计算工具

```python
class CalculatorTool:
    name = "calculator"
    description = """
    执行数学计算。
    支持基本运算（+、-、*、/）和常见函数（sqrt、sin、cos等）。
    示例：calculator("(123 + 456) * 2")
    """
    parameters = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "数学表达式"
            }
        },
        "required": ["expression"]
    }
    
    def execute(self, expression: str):
        import math
        import re
        
        # 安全性检查：只允许数字、运算符、math 函数
        allowed = r'^[\d\+\-\*\/\(\)\.\s,sqrt,sin,cos,tan,log,exp]+$'
        if not re.match(allowed, expression):
            return "错误：表达式包含不允许的字符"
        
        try:
            # 替换 math 函数
            safe_expr = expression
            for func in ['sqrt', 'sin', 'cos', 'tan', 'log', 'exp']:
                safe_expr = safe_expr.replace(func, f'math.{func}')
            
            result = eval(safe_expr, {"__builtins__": {}, "math": math})
            return f"计算结果：{result}"
        except Exception as e:
            return f"计算失败：{str(e)}"
```

### 3. API 调用工具

```python
class APICallTool:
    name = "call_api"
    description = """
    调用外部 API 获取数据。
    适用于查询实时信息、调用第三方服务等。
    """
    parameters = {
        "type": "object",
        "properties": {
            "endpoint": {
                "type": "string",
                "description": "API 端点"
            },
            "params": {
                "type": "object",
                "description": "请求参数"
            }
        },
        "required": ["endpoint"]
    }
    
    def execute(self, endpoint: str, params: dict = None):
        import requests
        
        try:
            response = requests.get(
                endpoint,
                params=params,
                timeout=10
            )
            response.raise_for_status()
            return response.json()
        except requests.Timeout:
            return "API 调用超时"
        except requests.RequestException as e:
            return f"API 调用失败：{str(e)}"
```

### 4. 时间工具

```python
class TimeTool:
    name = "get_current_time"
    description = "获取当前日期和时间"
    parameters = {"type": "object", "properties": {}}
    
    def execute(self):
        from datetime import datetime
        now = datetime.now()
        return now.strftime("%Y-%m-%d %H:%M:%S")
```

## 工具组合模式

### 顺序组合
一个工具的输出作为另一个工具的输入：
```
search("Python 教程") → get_document(doc_id) → summarize(content)
```

### 并行组合
同时调用多个工具，合并结果：
```
search_knowledge_base("RAG") + web_search("RAG 2024") → merge_results
```

### 条件组合
根据条件选择不同工具：
```
if query_type == "technical":
    use search_knowledge_base
else:
    use web_search
```

## 工具注册与管理

```python
class ToolRegistry:
    def __init__(self):
        self.tools = {}
    
    def register(self, tool_class):
        """注册工具"""
        tool = tool_class()
        self.tools[tool.name] = tool
    
    def get_tool(self, name):
        """获取工具"""
        return self.tools.get(name)
    
    def get_all_descriptions(self):
        """获取所有工具的描述（供 LLM 使用）"""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters
            }
            for tool in self.tools.values()
        ]
    
    def execute(self, tool_name, **kwargs):
        """执行工具"""
        tool = self.get_tool(tool_name)
        if not tool:
            return f"错误：工具 {tool_name} 不存在"
        return tool.execute(**kwargs)

# 使用示例
registry = ToolRegistry()
registry.register(SearchKnowledgeBaseTool)
registry.register(CalculatorTool)

result = registry.execute("search_knowledge_base", query="什么是 RAG")
```

## 测试工具

```python
import unittest

class TestSearchTool(unittest.TestCase):
    def setUp(self):
        self.tool = SearchKnowledgeBaseTool()
    
    def test_normal_query(self):
        result = self.tool.execute(query="RAG")
        self.assertIn("RAG", result)
    
    def test_empty_query(self):
        result = self.tool.execute(query="")
        self.assertIn("错误", result)
    
    def test_no_results(self):
        result = self.tool.execute(query="xyzabc不存在的词")
        self.assertIn("未找到", result)
```

## 最佳实践总结

1. **描述清晰**：让 LLM 准确理解工具用途
2. **参数简单**：减少 LLM 出错概率
3. **错误友好**：返回可理解的错误信息
4. **输出精炼**：避免过长输出消耗 token
5. **幂等性**：同样的输入应产生同样的输出
6. **安全性**：验证输入，防止注入攻击
7. **性能**：设置超时，避免阻塞
8. **可测试**：编写单元测试确保工具正确性
