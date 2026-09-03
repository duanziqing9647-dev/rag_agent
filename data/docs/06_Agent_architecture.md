# Agent 系统架构设计

## Agent 的核心组件

一个完整的 Agent 系统通常包含以下几个核心模块：

```
┌─────────────────────────────────────────┐
│           User Interface                │
└──────────────┬──────────────────────────┘
               │
┌──────────────▼──────────────────────────┐
│         Agent Controller                │
│  - 任务规划                              │
│  - 状态管理                              │
│  - 错误处理                              │
└──────────────┬──────────────────────────┘
               │
       ┌───────┴───────┐
       │               │
┌──────▼──────┐  ┌────▼──────┐
│  LLM Core   │  │   Memory  │
│  - 推理     │  │  - 短期   │
│  - 决策     │  │  - 长期   │
└──────┬──────┘  └───────────┘
       │
┌──────▼──────────────────────────────────┐
│           Tool Executor                 │
│  - 工具注册与管理                        │
│  - 参数解析与验证                        │
│  - 执行结果处理                          │
└──────┬──────────────────────────────────┘
       │
       ├─────────┬─────────┬─────────┐
       │         │         │         │
   ┌───▼───┐ ┌──▼───┐ ┌───▼───┐ ┌───▼───┐
   │Tool 1 │ │Tool 2│ │Tool 3 │ │  ...  │
   │(搜索) │ │(计算)│ │(API)  │ │       │
   └───────┘ └──────┘ └───────┘ └───────┘
```

## 1. Agent Controller（控制器）

负责整体流程控制和状态管理。

### 主要职责
- 接收用户输入，初始化任务
- 维护对话历史（conversation history）
- 控制 ReAct 循环的迭代次数
- 处理异常和超时
- 决定何时停止并返回最终答案

### 关键设计点
```python
class AgentController:
    def __init__(self, llm, tools, max_iterations=5):
        self.llm = llm
        self.tools = tools
        self.max_iterations = max_iterations
        self.history = []
    
    def run(self, user_input):
        self.history.append({"role": "user", "content": user_input})
        
        for i in range(self.max_iterations):
            # 调用 LLM 进行推理
            response = self.llm.chat(self.history)
            
            # 解析输出
            if self.is_final_answer(response):
                return response
            
            # 执行工具调用
            tool_result = self.execute_tool(response)
            
            # 将结果加入历史
            self.history.append({
                "role": "assistant",
                "content": response
            })
            self.history.append({
                "role": "system",
                "content": f"Observation: {tool_result}"
            })
        
        return "达到最大迭代次数，无法得出答案"
```

## 2. LLM Core（推理核心）

封装对 LLM API 的调用。

### 设计要点
- **抽象接口**：支持切换不同的 LLM（OpenAI、Claude、本地模型）
- **Prompt 管理**：系统 prompt、工具描述、示例等
- **参数配置**：temperature、max_tokens 等
- **重试机制**：处理 API 限流和网络错误
- **Token 计数**：监控成本

```python
class LLMClient:
    def __init__(self, model="gpt-4", temperature=0.7):
        self.model = model
        self.temperature = temperature
    
    def chat(self, messages, tools=None):
        response = openai.ChatCompletion.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            tools=tools  # Function calling
        )
        return response.choices[0].message
```

## 3. Tool Executor（工具执行器）

管理和执行各种工具。

### 工具注册
```python
class ToolExecutor:
    def __init__(self):
        self.tools = {}
    
    def register(self, name, function, description, parameters):
        self.tools[name] = {
            "function": function,
            "description": description,
            "parameters": parameters
        }
    
    def execute(self, tool_name, **kwargs):
        if tool_name not in self.tools:
            return f"错误：工具 {tool_name} 不存在"
        
        try:
            tool = self.tools[tool_name]
            result = tool["function"](**kwargs)
            return result
        except Exception as e:
            return f"工具执行失败：{str(e)}"
    
    def get_tool_descriptions(self):
        """生成供 LLM 使用的工具说明"""
        return [
            {
                "name": name,
                "description": info["description"],
                "parameters": info["parameters"]
            }
            for name, info in self.tools.items()
        ]
```

## 4. Memory（记忆模块）

### 短期记忆
对话历史，存储在 context window 内

```python
class ShortTermMemory:
    def __init__(self, max_tokens=4000):
        self.messages = []
        self.max_tokens = max_tokens
    
    def add(self, role, content):
        self.messages.append({"role": role, "content": content})
        self._trim_if_needed()
    
    def _trim_if_needed(self):
        """如果超出 token 限制，删除最早的消息"""
        while self.count_tokens() > self.max_tokens:
            self.messages.pop(0)
```

### 长期记忆
持久化存储，用于跨会话的知识保留

- **对话摘要**：定期总结对话，存储关键信息
- **用户画像**：记录用户偏好、常见问题
- **知识库**：向量数据库中的文档

## 5. Tools（工具集）

### 常见工具类型

#### 信息检索类
- `search_knowledge_base(query)`: 搜索内部知识库
- `web_search(query)`: 网络搜索
- `get_document(doc_id)`: 获取特定文档

#### 计算类
- `calculator(expression)`: 数学计算
- `code_interpreter(code)`: 执行代码

#### 外部集成类
- `send_email(to, subject, body)`: 发送邮件
- `query_database(sql)`: 查询数据库
- `call_api(url, method, params)`: 调用外部 API

#### 实用工具类
- `get_current_time()`: 获取当前时间
- `translate(text, target_lang)`: 翻译
- `summarize(text, max_length)`: 文本摘要

## 架构设计原则

### 1. 模块化
每个组件职责单一，低耦合

### 2. 可扩展
新增工具时，不需要修改核心代码

### 3. 错误处理
优雅处理工具失败、LLM 输出格式错误等情况

### 4. 可观测性
记录日志，监控每个步骤的执行

### 5. 成本控制
- 缓存常见查询
- 及时清理过长的 history
- 选择合适的模型

## 典型的执行流程

```
1. 用户输入 "什么是 RAG？"

2. Controller 将输入加入 history

3. Controller 调用 LLM Core
   Input: 
   - System Prompt（定义角色和任务）
   - Tools Description（可用工具列表）
   - History（包含用户问题）

4. LLM 输出：
   Thought: 我需要在知识库中搜索 RAG 相关信息
   Action: search_knowledge_base
   Action Input: {"query": "RAG"}

5. Controller 解析输出，提取 Action

6. Tool Executor 执行 search_knowledge_base("RAG")
   返回：[检索到的相关文档]

7. Controller 将结果作为 Observation 加入 history

8. 进入下一轮迭代，LLM 基于 Observation 继续推理

9. LLM 输出：
   Thought: 我已经获得了足够的信息
   Final Answer: RAG 是检索增强生成技术...

10. Controller 识别到 Final Answer，停止循环，返回结果给用户
```

## 优化方向

### 性能优化
- 并行执行多个工具调用
- 缓存 Embedding 结果
- 使用更快的本地模型处理简单任务

### 准确性优化
- 引入 Self-Reflection：LLM 评估自己的输出
- Multi-Agent：多个 Agent 协作，投票决策
- Critic Agent：专门的 Agent 负责检查其他 Agent 的输出

### 用户体验优化
- 流式输出（Streaming）
- 显示中间步骤的进度
- 支持打断和重新引导
