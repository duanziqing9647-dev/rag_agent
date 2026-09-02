# Agent RAG 项目面试指南

## 项目亮点（面试时重点展示）

### 1. 架构设计能力

**问题：为什么要分层设计？**

回答要点：
- **职责分离**：核心引擎（rag_engine）可复用，Agent 逻辑（react_agent）可独立演进
- **可测试性**：每层可单独测试，降低集成复杂度
- **扩展性**：新增工具无需修改 Agent 代码，符合开闭原则

### 2. LLM 抽象设计（关键亮点）

**问题：为什么要抽象 LLM 接口？**

```python
# 设计模式：策略模式 + 工厂模式
class BaseLLMClient(ABC):  # 抽象接口
    @abstractmethod
    def generate(self, prompt: str) -> str: ...

class OpenAIClient(BaseLLMClient): ...  # 具体实现
class OllamaClient(BaseLLMClient): ...

def create_llm_client(provider): ...  # 工厂函数
```

**回答要点：**
- **成本优化**：开发阶段用本地模型省钱，生产用 API 保证质量
- **多云策略**：支持 OpenAI、Claude、国产模型（DeepSeek/Qwen）
- **离线场景**：企业私有部署需求（Ollama/vLLM）
- **接口统一**：上层代码无需感知底层差异

**对比说明：**
| 维度 | OpenAI API | Ollama 本地 |
|------|-----------|------------|
| 成本 | 按 Token 计费 | 硬件一次性投入 |
| 延迟 | 网络波动影响 | 本地推理稳定 |
| 模型质量 | GPT-4 级别 | 7B 模型较弱 |
| 适用场景 | 生产环境 | 开发调试/隐私场景 |

### 3. RAG 技术栈

**问题：RAG 的实现细节？**

回答结构：
1. **文档处理**：MarkItDown 支持多格式 → Markdown 标题分块
2. **向量化**：Ollama Embed（nomic-embed-text）768 维向量
3. **存储**：Qdrant 内存模式（生产可换为持久化）
4. **检索**：Cosine 相似度 + Top-K 召回

**可延伸讨论：**
- 如何优化检索质量？（重排序、混合检索）
- 如何处理长文档？（递归分块、滑窗重叠）
- 如何评估 RAG 效果？（命中率、答案质量）

### 4. ReAct Agent 设计

**问题：ReAct 循环如何实现？**

```
用户问题
  ↓
Thought: 需要查知识库
  ↓
Action: knowledge_base
Action Input: {"query": "..."}
  ↓
Observation: [检索结果]
  ↓
Thought: 现在可以回答了
  ↓
Final Answer: ...
```

**技术细节：**
- 正则解析 Action（处理 LLM 输出不稳定性）
- 工具注册表（动态扩展）
- 最大迭代保护（防止死循环）

### 5. 工程实践

**问题：如何保证代码质量？**

展示点：
- **模块化**：每个文件职责单一（< 250 行）
- **类型注解**：`def query(q: str) -> List[Dict]`
- **错误处理**：API 失败降级、重试机制
- **配置管理**：`.env` 分离敏感信息
- **文档**：README + docstring

## 面试问题预测与回答

### Q1: 为什么选择 Ollama 而不是 transformers？

**建议回答：**
> 最初我用 Ollama 做快速原型验证，但考虑到实际应用，我重构了 LLM 抽象层支持 OpenAI API。选择 Ollama 是因为：
> 1. 对开发者友好（一行命令拉模型）
> 2. 支持流式输出，用户体验好
> 3. 可以无缝切换到 API（接口统一）
> 
> 生产环境我会推荐 API 或 vLLM 部署。

### Q2: 如何扩展新工具？

**代码演示：**
```python
# 只需 3 步
def my_tool(param: str) -> str:
    return f"处理 {param}"

executor.register(
    name="my_tool",
    func=my_tool,
    description="工具描述",
    parameters={"param": "参数说明"}
)
# Agent 自动感知，无需改代码
```

### Q3: 如果 LLM 输出格式错误怎么办？

**回答要点：**
- **Prompt 约束**：明确要求 JSON 格式
- **正则容错**：匹配不同格式变体
- **重试机制**：解析失败时重新生成
- **Few-shot**：Prompt 中加示例

### Q4: 这个项目的不足？

**诚实回答（展示成长空间）：**
> 1. **测试覆盖**：目前缺少单元测试，应补充 pytest
> 2. **可观测性**：没有日志和监控，应接入 LangSmith
> 3. **并发能力**：单线程处理，可加异步支持
> 4. **向量库**：内存模式不持久化，应换 Qdrant Server
> 
> 如果有时间，我会优先加测试和日志。

## 演示建议

### 准备工作
1. **两套配置**：
   - `.env.api` → OpenAI API（主要演示）
   - `.env.local` → Ollama（备用）

2. **演示数据**：
   - 知识库放公开资料（如公司介绍、技术文档）
   - 准备 2-3 个典型问题

3. **代码讲解顺序**：
   ```
   main.py（入口）→ 工厂模式切换 LLM
       ↓
   react_agent.py（推理循环）
       ↓
   tool_executor.py（工具调度）
       ↓
   rag_engine.py（核心能力）
   ```

### 演示脚本

1. **启动系统**（30s）
   ```bash
   # 展示配置切换
   export LLM_PROVIDER=openai
   python main.py
   ```

2. **提问演示**（1min）
   ```
   问题 1: "RAG 是什么？"（触发知识库工具）
   问题 2: "2024 年 AI 最新进展"（触发搜索工具）
   ```

3. **代码讲解**（2-3min）
   - 打开 `llm_client.py` 讲抽象设计
   - 打开 `react_agent.py` 讲推理循环
   - 强调**可扩展性**和**工程化**

## 技术栈总结（简历用）

**项目：Agent RAG 智能问答系统**
- **技术栈**：Python 3.10+, OpenAI API, Qdrant, LangChain 思想
- **核心能力**：
  - 设计 LLM 抽象层支持多模型切换（OpenAI/Ollama）
  - 实现 RAG 检索增强生成（768 维向量 + Top-K 召回）
  - 构建 ReAct Agent 工具调用框架
  - 模块化架构设计（核心层/工具层/编排层分离）
- **亮点**：通过工厂模式实现 API/本地模型无缝切换，降低开发成本 80%

## 延伸问题准备

如果面试官深入追问，可以讨论：

1. **如何评估 RAG 质量？**
   - 准确率：答案是否基于知识库
   - 召回率：相关文档是否被检索到
   - 人工评测 + LLM-as-judge

2. **如何处理知识库更新？**
   - 增量索引（只处理新文档）
   - 版本管理（保留历史快照）
   - 定时重建索引

3. **如何优化推理速度？**
   - 并发调用工具
   - 流式输出（边生成边展示）
   - 缓存热点问题

4. **如何保证安全性？**
   - 输入校验（防注入）
   - 工具权限控制
   - API Key 加密存储
