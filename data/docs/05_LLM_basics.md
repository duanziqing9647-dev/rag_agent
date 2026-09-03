# 大语言模型（LLM）基础

## LLM 是什么

大语言模型（Large Language Model，LLM）是基于 Transformer 架构的深度学习模型，通过在海量文本数据上进行预训练，学习语言的统计规律和语义理解能力。

## 主流 LLM 对比

### GPT 系列（OpenAI）
- **GPT-3.5-turbo**：快速且经济，适合大多数应用
- **GPT-4**：推理能力更强，支持更长上下文
- **GPT-4-turbo**：性价比提升，128K 上下文窗口
- **GPT-4o**：多模态，支持图片、音频输入

### Claude 系列（Anthropic）
- **Claude 3 Haiku**：快速响应，适合简单任务
- **Claude 3 Sonnet**：平衡性能和成本
- **Claude 3 Opus**：最强推理能力
- **特点**：200K 上下文窗口，更安全的输出

### 开源模型
- **Llama 3**：Meta 开源，70B 参数版本性能接近 GPT-3.5
- **Qwen（通义千问）**：阿里云开源，中文能力强
- **ChatGLM**：智谱 AI 开源，支持中英双语
- **Mistral**：欧洲 AI 公司，高效的小参数模型

## 关键概念

### 1. Token
文本被切分成的基本单位。英文通常 1 个 token ≈ 4 个字符，中文 1 个汉字 ≈ 2-3 个 token

### 2. Context Window
模型一次能处理的最大 token 数量
- GPT-3.5-turbo: 16K tokens
- GPT-4-turbo: 128K tokens
- Claude 3: 200K tokens

### 3. Temperature
控制输出随机性的参数（0-2）
- **0**：完全确定，每次输出相同
- **0.7**：平衡创造性和一致性（默认值）
- **1.5+**：高创造性，但可能离题

### 4. Top-p（Nucleus Sampling）
控制生成时的词汇选择范围
- **0.1**：只考虑最可能的 10% 词汇
- **1.0**：考虑所有可能的词汇

### 5. Max Tokens
限制生成的最大长度

## LLM 的能力边界

### 擅长的任务
- ✅ 文本生成和改写
- ✅ 代码编写和调试
- ✅ 信息提取和总结
- ✅ 翻译
- ✅ 逻辑推理（中等复杂度）
- ✅ 创意写作

### 局限性
- ❌ 实时信息（知识截止日期后的事件）
- ❌ 精确计算（建议用工具）
- ❌ 可靠的事实性（可能"幻觉"）
- ❌ 长期记忆（仅限 context window）
- ❌ 主动学习（不会从对话中永久学习）

## 使用 LLM 的最佳实践

### 1. 清晰的指令
明确告诉模型你想要什么，而不是假设它知道

### 2. 提供示例
Few-shot learning 通常比纯指令效果更好

### 3. 迭代优化
如果第一次输出不满意，调整 prompt 重新尝试

### 4. 分解任务
复杂任务拆分成多个简单步骤

### 5. 验证输出
不要盲目信任 LLM 的输出，特别是事实性信息

### 6. 控制成本
- 使用更便宜的模型处理简单任务
- 缓存常见查询的结果
- 限制 max_tokens 避免过长输出

## 选择合适的模型

| 场景 | 推荐模型 | 理由 |
|------|---------|------|
| 简单客服机器人 | GPT-3.5-turbo / Claude Haiku | 快速且便宜 |
| 代码生成 | GPT-4 / Claude Opus | 推理能力强 |
| 长文档分析 | Claude 3 | 200K 上下文 |
| 私有部署 | Llama 3 / Qwen | 开源可控 |
| 中文优化 | Qwen / ChatGLM | 中文语料丰富 |

## API 调用示例

```python
from openai import OpenAI

client = OpenAI(api_key="your-key")

response = client.chat.completions.create(
    model="gpt-4",
    messages=[
        {"role": "system", "content": "你是一个技术助手"},
        {"role": "user", "content": "解释什么是 RAG"}
    ],
    temperature=0.7,
    max_tokens=500
)

print(response.choices[0].message.content)
```

## 成本估算

以 GPT-4 为例（价格可能变动）：
- **输入**：$0.03 / 1K tokens
- **输出**：$0.06 / 1K tokens

假设一次对话：
- 用户输入：100 tokens
- 系统 prompt + history：500 tokens
- 模型输出：300 tokens

成本 = (600 × 0.03 + 300 × 0.06) / 1000 = $0.036
