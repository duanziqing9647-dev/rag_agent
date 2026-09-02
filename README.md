# Agent RAG 系统

一个结合 RAG（检索增强生成）和 ReAct Agent 的智能问答系统。

## 项目结构

```
agent_rag/
├── core/                     # 核心模块
│   ├── __init__.py
│   ├── rag_engine.py         # RAG 核心引擎
│   └── llm_client.py         # LLM 客户端封装
│
├── tools/                    # 工具模块
│   ├── __init__.py
│   ├── search_tool.py        # 网页搜索工具
│   └── rag_tool.py           # RAG 知识库工具
│
├── agent/                    # Agent 逻辑
│   ├── __init__.py
│   ├── react_agent.py        # ReAct Agent 核心
│   └── tool_executor.py      # 工具执行器
│
├── data/                     # 数据目录
│   └── knowledge.txt         # 知识库文件
│
├── .env                      # 环境配置
├── main.py                   # 系统入口
├── requirements.txt          # 依赖列表
└── README.md                 # 项目文档
```

## 功能特性

1. **RAG 检索增强生成**
   - 文档自动分块（按标题层次）
   - 向量化存储（Qdrant 内存模式）
   - 语义检索（Top-K 相似度搜索）

2. **ReAct Agent**
   - Thought -> Action -> Observation 循环
   - 工具动态调用
   - 多轮推理能力

3. **工具系统**
   - 网页搜索（DuckDuckGo）
   - 知识库检索（本地向量库）
   - 可扩展的工具注册机制

## 安装依赖

```bash
pip install -r requirements.txt
```

## 配置

在项目根目录创建 `.env` 文件（如果已存在则跳过）：

```env
NO_PROXY=127.0.0.1,localhost
```

## 使用方法

```bash
python main.py
```

系统启动后，输入问题进行交互：

```
👤 请输入问题 (输入 'exit' 退出): 什么是 RAG？
```

Agent 会自动：
1. 分析问题
2. 选择合适的工具（搜索/知识库）
3. 调用工具获取信息
4. 综合结果给出答案

## 核心模块说明

### RAG Engine (`core/rag_engine.py`)
- 文档加载与分块
- 向量化与检索
- Prompt 构建

### LLM Client (`core/llm_client.py`)
- 封装 Ollama 调用
- 支持流式/非流式生成

### Tool Executor (`agent/tool_executor.py`)
- 工具注册与管理
- 统一的工具调用接口

### ReAct Agent (`agent/react_agent.py`)
- 实现 ReAct 推理循环
- 解析 Action 和 Final Answer

## 依赖说明

- **ollama**: 本地 LLM 推理
- **qdrant-client**: 向量数据库
- **markitdown**: 文档解析
- **duckduckgo-search**: 网页搜索
- **python-dotenv**: 环境变量管理

## 扩展指南

### 添加新工具

在 `main.py` 中注册新工具：

```python
def my_tool(param1: str) -> str:
    # 工具逻辑
    return result

executor.register(
    name="my_tool",
    func=my_tool,
    description="工具描述",
    parameters={"param1": "参数说明"}
)
```

### 更换 LLM 模型

修改 `main.py` 中的模型参数：

```python
llm = LLMClient(model="qwen:7b")  # 更换为其他模型
```

## License

MIT
