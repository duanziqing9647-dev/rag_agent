# Agent 系统评估方法

## 为什么需要评估

Agent 系统的效果很难通过单一指标衡量，需要从多个维度进行评估：
- **准确性**：答案是否正确
- **相关性**：答案是否切题
- **可靠性**：是否基于事实（避免幻觉）
- **效率**：响应速度和成本
- **用户体验**：交互是否流畅

## 评估维度

### 1. 检索质量评估

#### Recall@K（召回率）
前 K 个结果中包含相关文档的比例

```python
def recall_at_k(retrieved_docs, relevant_docs, k=5):
    """
    retrieved_docs: 检索到的文档 ID 列表
    relevant_docs: 相关文档 ID 集合
    """
    top_k = retrieved_docs[:k]
    hits = len(set(top_k) & set(relevant_docs))
    return hits / len(relevant_docs) if relevant_docs else 0

# 示例
retrieved = [1, 3, 5, 7, 9]
relevant = {3, 5, 11}
recall = recall_at_k(retrieved, relevant, k=5)  # 2/3 = 0.67
```

#### MRR（Mean Reciprocal Rank）
相关文档首次出现位置的倒数平均值

```python
def mrr(queries_results):
    """
    queries_results: [
        ([检索结果], [相关文档]),
        ...
    ]
    """
    reciprocal_ranks = []
    for retrieved, relevant in queries_results:
        for i, doc in enumerate(retrieved, 1):
            if doc in relevant:
                reciprocal_ranks.append(1 / i)
                break
        else:
            reciprocal_ranks.append(0)
    
    return sum(reciprocal_ranks) / len(reciprocal_ranks)

# 示例
results = [
    ([1, 3, 5], {3}),      # 相关文档在第 2 位，1/2
    ([2, 4, 6], {2}),      # 相关文档在第 1 位，1/1
    ([7, 8, 9], {10})      # 未找到相关文档，0
]
print(mrr(results))  # (0.5 + 1.0 + 0) / 3 = 0.5
```

#### NDCG（Normalized Discounted Cumulative Gain）
考虑排序位置和相关度的综合指标

```python
import numpy as np

def dcg(relevances):
    """计算 DCG"""
    return sum(rel / np.log2(i + 2) for i, rel in enumerate(relevances))

def ndcg(retrieved, relevance_scores, k=5):
    """
    retrieved: 检索到的文档 ID 列表
    relevance_scores: {doc_id: relevance_score} 相关度分数（如 0-3）
    """
    # 实际 DCG
    actual_relevances = [relevance_scores.get(doc, 0) for doc in retrieved[:k]]
    actual_dcg = dcg(actual_relevances)
    
    # 理想 DCG（按相关度降序排列）
    ideal_relevances = sorted(relevance_scores.values(), reverse=True)[:k]
    ideal_dcg = dcg(ideal_relevances)
    
    return actual_dcg / ideal_dcg if ideal_dcg > 0 else 0
```

### 2. 生成质量评估

#### Faithfulness（忠实度）
答案是否基于检索到的文档

```python
def evaluate_faithfulness(answer, retrieved_docs, llm):
    """使用 LLM 评估答案是否忠于文档"""
    prompt = f"""
    答案：{answer}
    
    参考文档：
    {retrieved_docs}
    
    请评估答案中的每个关键陈述是否能在文档中找到支持。
    给出 0-1 的分数：
    - 1.0：所有陈述都有文档支持
    - 0.5：部分陈述有支持，部分无法验证或错误
    - 0.0：答案完全不基于文档
    
    只返回数字分数。
    """
    
    score = llm.generate(prompt)
    return float(score.strip())
```

#### Relevance（相关性）
答案是否回答了用户问题

```python
def evaluate_relevance(query, answer, llm):
    """评估答案对问题的相关性"""
    prompt = f"""
    用户问题：{query}
    
    系统答案：{answer}
    
    请评估答案对问题的相关性（0-1）：
    - 1.0：完全回答了问题
    - 0.5：部分相关，但有偏离或不完整
    - 0.0：完全不相关
    
    只返回数字分数。
    """
    
    score = llm.generate(prompt)
    return float(score.strip())
```

#### BLEU / ROUGE
与参考答案的文本重叠度（适用于有标准答案的场景）

```python
from nltk.translate.bleu_score import sentence_bleu
from rouge import Rouge

def compute_bleu(reference, candidate):
    """计算 BLEU 分数"""
    reference_tokens = reference.split()
    candidate_tokens = candidate.split()
    return sentence_bleu([reference_tokens], candidate_tokens)

def compute_rouge(reference, candidate):
    """计算 ROUGE 分数"""
    rouge = Rouge()
    scores = rouge.get_scores(candidate, reference)[0]
    return scores['rouge-l']['f']  # ROUGE-L F1
```

### 3. Agent 行为评估

#### 工具选择准确性
Agent 是否选择了正确的工具

```python
def evaluate_tool_selection(agent_trace, expected_tools):
    """
    agent_trace: [("tool1", params), ("tool2", params), ...]
    expected_tools: ["tool1", "tool2"]
    """
    selected_tools = [action[0] for action in agent_trace]
    
    # 精确匹配
    if selected_tools == expected_tools:
        return 1.0
    
    # 部分匹配（包含了必要工具）
    necessary_tools = set(expected_tools)
    selected_set = set(selected_tools)
    
    if necessary_tools.issubset(selected_set):
        # 包含了所有必要工具，但可能有多余的
        penalty = len(selected_set - necessary_tools) * 0.1
        return max(0, 1.0 - penalty)
    
    # 缺少必要工具
    missing = necessary_tools - selected_set
    return 1.0 - (len(missing) / len(necessary_tools))
```

#### 推理路径评估
Thought 是否合理

```python
def evaluate_reasoning(thoughts, llm):
    """评估推理质量"""
    prompt = f"""
    以下是 Agent 的推理过程：
    
    {thoughts}
    
    请评估推理质量（0-1）：
    - 逻辑是否连贯
    - 是否有明确的目标导向
    - 是否有不必要的重复
    
    给出综合分数。
    """
    
    score = llm.generate(prompt)
    return float(score.strip())
```

#### 效率评估
迭代次数、Token 消耗、延迟

```python
class PerformanceMetrics:
    def __init__(self):
        self.total_queries = 0
        self.total_iterations = 0
        self.total_tokens = 0
        self.total_latency = 0
    
    def record_query(self, iterations, tokens, latency):
        self.total_queries += 1
        self.total_iterations += iterations
        self.total_tokens += tokens
        self.total_latency += latency
    
    def get_averages(self):
        if self.total_queries == 0:
            return {}
        
        return {
            "avg_iterations": self.total_iterations / self.total_queries,
            "avg_tokens": self.total_tokens / self.total_queries,
            "avg_latency": self.total_latency / self.total_queries,
            "total_cost": self.estimate_cost()
        }
    
    def estimate_cost(self):
        """估算成本（假设 GPT-4 价格）"""
        input_cost = (self.total_tokens * 0.7) * 0.03 / 1000
        output_cost = (self.total_tokens * 0.3) * 0.06 / 1000
        return input_cost + output_cost
```

## 构建评估数据集

### 1. 人工标注

创建测试集，包含：
- 用户查询
- 相关文档 ID
- 期望的工具序列
- 参考答案

```python
test_cases = [
    {
        "query": "什么是 RAG？",
        "relevant_docs": [1, 3, 5],
        "expected_tools": ["search_knowledge_base"],
        "reference_answer": "RAG（检索增强生成）是一种结合了信息检索和文本生成的 AI 技术..."
    },
    {
        "query": "计算 (123 + 456) * 2",
        "relevant_docs": [],
        "expected_tools": ["calculator"],
        "reference_answer": "1158"
    },
    # 更多测试用例...
]
```

### 2. 自动生成（基于 LLM）

```python
def generate_test_cases(documents, llm, num_cases=20):
    """基于文档自动生成测试用例"""
    test_cases = []
    
    for doc in random.sample(documents, num_cases):
        prompt = f"""
        基于以下文档生成一个用户可能提出的问题：
        
        {doc.content[:500]}
        
        问题应该：
        1. 可以通过这篇文档回答
        2. 自然、口语化
        3. 不要直接复制文档内容
        
        只返回问题。
        """
        
        query = llm.generate(prompt)
        test_cases.append({
            "query": query,
            "relevant_docs": [doc.id],
            "expected_tools": ["search_knowledge_base"]
        })
    
    return test_cases
```

## 端到端评估

```python
def evaluate_agent(agent, test_cases):
    """完整评估 Agent 性能"""
    results = {
        "retrieval_recall": [],
        "answer_faithfulness": [],
        "answer_relevance": [],
        "tool_selection_accuracy": [],
        "avg_iterations": [],
        "avg_latency": []
    }
    
    for case in test_cases:
        query = case["query"]
        relevant_docs = case["relevant_docs"]
        
        # 运行 Agent
        start_time = time.time()
        answer, trace = agent.run(query)
        latency = time.time() - start_time
        
        # 评估检索质量
        retrieved_docs = [step["retrieved_docs"] for step in trace if "retrieved_docs" in step]
        if retrieved_docs:
            recall = recall_at_k(retrieved_docs[0], relevant_docs)
            results["retrieval_recall"].append(recall)
        
        # 评估答案质量
        faithfulness = evaluate_faithfulness(answer, trace[-1]["context"], llm)
        relevance = evaluate_relevance(query, answer, llm)
        results["answer_faithfulness"].append(faithfulness)
        results["answer_relevance"].append(relevance)
        
        # 评估工具选择
        if "expected_tools" in case:
            tool_accuracy = evaluate_tool_selection(
                [(s["action"], s["params"]) for s in trace],
                case["expected_tools"]
            )
            results["tool_selection_accuracy"].append(tool_accuracy)
        
        # 性能指标
        results["avg_iterations"].append(len(trace))
        results["avg_latency"].append(latency)
    
    # 汇总
    summary = {
        metric: np.mean(values) if values else 0
        for metric, values in results.items()
    }
    
    return summary

# 使用示例
summary = evaluate_agent(agent, test_cases)
print(f"检索召回率: {summary['retrieval_recall']:.2f}")
print(f"答案忠实度: {summary['answer_faithfulness']:.2f}")
print(f"答案相关性: {summary['answer_relevance']:.2f}")
print(f"工具选择准确性: {summary['tool_selection_accuracy']:.2f}")
print(f"平均迭代次数: {summary['avg_iterations']:.1f}")
print(f"平均响应时间: {summary['avg_latency']:.2f}s")
```

## A/B 测试

```python
def ab_test(agent_a, agent_b, test_cases):
    """对比两个 Agent 版本"""
    results_a = evaluate_agent(agent_a, test_cases)
    results_b = evaluate_agent(agent_b, test_cases)
    
    comparison = {}
    for metric in results_a:
        diff = results_b[metric] - results_a[metric]
        pct_change = (diff / results_a[metric] * 100) if results_a[metric] != 0 else 0
        comparison[metric] = {
            "agent_a": results_a[metric],
            "agent_b": results_b[metric],
            "diff": diff,
            "pct_change": pct_change
        }
    
    return comparison
```

## 在线评估

### 用户反馈
```python
class UserFeedback:
    def __init__(self, db):
        self.db = db
    
    def record_feedback(self, query, answer, rating, comment=""):
        """记录用户评分（1-5 星）"""
        self.db.insert({
            "query": query,
            "answer": answer,
            "rating": rating,
            "comment": comment,
            "timestamp": datetime.now()
        })
    
    def get_avg_rating(self, days=7):
        """获取最近 N 天的平均评分"""
        cutoff = datetime.now() - timedelta(days=days)
        recent = self.db.query(timestamp__gte=cutoff)
        if not recent:
            return 0
        return sum(r["rating"] for r in recent) / len(recent)
```

### 隐式反馈
- 点击率（用户是否采纳答案）
- 重新提问率（用户是否需要重新问同一问题）
- 会话长度（对话轮次）

## 持续监控

```python
class AgentMonitor:
    def __init__(self):
        self.metrics = {
            "success_rate": [],
            "avg_latency": [],
            "error_rate": [],
            "user_satisfaction": []
        }
    
    def log_request(self, success, latency, error=None, satisfaction=None):
        self.metrics["success_rate"].append(1 if success else 0)
        self.metrics["avg_latency"].append(latency)
        self.metrics["error_rate"].append(1 if error else 0)
        if satisfaction:
            self.metrics["user_satisfaction"].append(satisfaction)
    
    def alert_if_degraded(self):
        """检测指标下降，触发告警"""
        recent_success = np.mean(self.metrics["success_rate"][-100:])
        if recent_success < 0.9:
            self.send_alert(f"成功率下降至 {recent_success:.1%}")
        
        recent_latency = np.mean(self.metrics["avg_latency"][-100:])
        if recent_latency > 5.0:
            self.send_alert(f"响应延迟增加至 {recent_latency:.1f}s")
```

## 最佳实践

1. **多维度评估**：不要只看单一指标
2. **分层评估**：检索、推理、生成分别评估
3. **真实场景测试**：测试集要反映真实用户查询分布
4. **持续评估**：定期重新评估，监控线上指标
5. **用户参与**：收集真实用户反馈
6. **对比基线**：与简单方案（如纯检索、纯 LLM）对比
7. **Bad Case 分析**：深入分析失败案例，找到改进方向
