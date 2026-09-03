# ReAct 范式详解

## ReAct 是什么

ReAct（Reasoning and Acting）是 2022 年由 Yao 等人提出的 Agent 推理框架，核心思想是让 LLM 交替进行**推理（Reasoning）**和**行动（Acting）**。

论文：*ReAct: Synergizing Reasoning and Acting in Language Models*

## ReAct 的核心循环

```
Thought → Action → Observation → Thought → Action → ...
```

### 1. Thought（思考）
LLM 分析当前情况，思考下一步该做什么

### 2. Action（行动）
LLM 决定调用哪个工具（Tool），传入什么参数

### 3. Observation（观察）
工具执行返回的结果，由系统生成，不是 LLM 生成

### 4. 循环迭代
基于 Observation，LLM 进行下一轮 Thought，直到得出 Final Answer

## ReAct vs Chain-of-Thought (CoT)

| 特性 | Chain-of-Thought | ReAct |
|------|------------------|-------|
| 推理方式 | 纯思维链，内部推理 | 推理 + 外部工具调用 |
| 信息来源 | 仅模型内部知识 | 可获取外部实时信息 |
| 可验证性 | 难以验证推理正确性 | 通过工具结果验证 |
| 适用场景 | 逻辑推理、数学问题 | 需要查询、操作外部资源 |

## ReAct 的优势

1. **可解释性**：每一步的思考和行动都清晰可见
2. **容错能力**：通过多轮迭代，可以纠正错误的推理路径
3. **灵活性**：可以根据中间结果动态调整策略
4. **工具集成**：天然支持调用外部工具和 API

## ReAct 示例

**问题**：2024 年图灵奖获得者是谁？他们的主要贡献是什么？

```
Thought 1: 我需要查询 2024 年图灵奖的相关信息
Action 1: search_knowledge_base("2024 年图灵奖")
Observation 1: 未找到相关信息

Thought 2: 知识库中没有最新信息，我需要使用网络搜索
Action 2: web_search("2024 Turing Award winner")
Observation 2: Avi Wigderson 获得 2024 年图灵奖

Thought 3: 我需要进一步了解 Avi Wigderson 的贡献
Action 3: web_search("Avi Wigderson contributions computer science")
Observation 3: 他在计算复杂性理论、随机性和密码学等领域做出了重要贡献

Thought 4: 我已经获得了足够的信息
Final Answer: 2024 年图灵奖获得者是 Avi Wigderson。他的主要贡献...
```

## 实现 ReAct 的关键点

### 1. Prompt 设计
清晰定义 Thought/Action/Observation 的格式，让 LLM 理解循环机制

### 2. 解析输出
准确识别 LLM 输出中的 Action 和参数

### 3. 迭代控制
设置 max_iterations 防止死循环

### 4. 工具注册
让 LLM 知道有哪些工具可用，每个工具的功能和参数

## ReAct 的局限性

- **Token 消耗大**：多轮对话导致 context 快速增长
- **推理成本高**：每次 Thought 都需要调用 LLM
- **质量依赖模型**：弱模型可能无法有效执行 ReAct 循环
- **工具依赖**：如果工具不可靠，会影响整体效果
