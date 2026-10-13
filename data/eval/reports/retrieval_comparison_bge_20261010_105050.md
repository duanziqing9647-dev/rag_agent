# 检索模式对比报告（Day 11：混合召回 + LLM 重排序）

- 样本数：20，top_k=3，命中规则：文档+章节两级命中
- Embedding 模型：bge-m3（集合：rag_collection_bgem3）
- 数据生成时间：vector 2026-10-10 10:49:25 / hybrid 2026-10-10 10:49:30 / rerank 2026-10-10 10:50:16

## 一、汇总均值对比

| 模式 | Precision@K | Recall@K | MRR | nDCG@K | 未命中题数 |
|------|------------|----------|-----|--------|-----------|
| 纯向量（基线） | 0.250 | 0.600 | 0.500 | 0.526 | 8/20 |
| 混合召回（向量+BM25+RRF） | 0.300 | 0.800 | 0.658 | 0.694 | 4/20 |
| 混合+LLM重排 | 0.467 | 0.950 | 0.867 | 0.880 | 1/20 |

相对纯向量基线的增量（Δ）：

| 阶段 | ΔP@K | ΔR@K | ΔMRR | ΔnDCG@K |
|------|------|------|------|---------|
| 混合召回（向量+BM25+RRF） | +0.050 | +0.200 | +0.158 | +0.168 |
| 混合+LLM重排 | +0.217 | +0.350 | +0.367 | +0.354 |

## 二、逐条明细（第一命中排名，1=榜首命中，—=top3 未命中）

| # | 问题 | 纯向量 | 混合 | 混合+重排 |
|---|------|-------|------|-----------|
| 1 | RAG 能解决大语言模型的哪些问题？ | 1 | 1 | 1 |
| 2 | RAG 相比微调大模型的优势有哪些？ | 1 | 1 | 1 |
| 3 | 余弦相似度和欧氏距离有什么区别，分别适用于什么场… | 1 | 1 | 2 |
| 4 | 常用的向量检索优化策略有哪些？ | — | — | 3 |
| 5 | ReAct 的核心循环包含哪几个阶段？ | 1 | 1 | 1 |
| 6 | ReAct 相比 Chain-of-Though… | 1 | 1 | 1 |
| 7 | Prompt 设计有哪些核心原则？ | 2 | 1 | 1 |
| 8 | 常见的 Prompt 模式有哪些？ | 2 | 2 | 1 |
| 9 | LLM 的 Context Window 是什么… | — | — | 1 |
| 10 | LLM 有哪些已知的能力边界？ | 1 | 1 | 1 |
| 11 | Agent 系统的核心组件有哪些？ | 1 | 1 | 1 |
| 12 | Agent Controller 的职责是什么？ | 1 | 1 | 2 |
| 13 | RAG 系统在检索阶段有哪些优化方法？ | 2 | 2 | 1 |
| 14 | RAG 在生成阶段有哪些优化方向？ | — | 3 | 1 |
| 15 | Agent 工具设计的五大原则是什么？ | 2 | 1 | 1 |
| 16 | 设计 Agent 工具时参数设计需要注意哪些细节… | — | 3 | 1 |
| 17 | Agent 系统常见的错误类型有哪些？ | — | 2 | — |
| 18 | Agent 上下文管理有哪些策略？ | — | — | 1 |
| 19 | 评估 RAG 检索质量的常用指标有哪些？ | — | 1 | 1 |
| 20 | 评估 RAG 生成质量有哪些方法？ | — | — | 1 |

## 三、排名发生变化的题目（top3 命中文档对比）

### 3. 余弦相似度和欧氏距离有什么区别，分别适用于什么场景？

| 模式 | 第一命中排名 | top3 命中文档（按返回顺序） |
|------|-------------|------------------------------|
| 纯向量（基线） | 第 1 位 | 1. 01_RAG_introduction.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md<br>2. 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md<br>3. 04_prompt_engineering.md + 04_prompt_engineering.md + 04_prompt_engineering.md + 05_LLM_basics.md + 05_LLM_basics.md + 05_LLM_basics.md |
| 混合召回（向量+BM25+RRF） | 第 1 位 | 1. 01_RAG_introduction.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md<br>2. 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md<br>3. 07_RAG_optimization.md |
| 混合+LLM重排 | 第 2 位 | 1. 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md<br>2. 01_RAG_introduction.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md<br>3. 10_evaluation.md |

### 4. 常用的向量检索优化策略有哪些？

| 模式 | 第一命中排名 | top3 命中文档（按返回顺序） |
|------|-------------|------------------------------|
| 纯向量（基线） | 未命中 | 1. 07_RAG_optimization.md<br>2. 06_Agent_architecture.md + 06_Agent_architecture.md + 06_Agent_architecture.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md<br>3. 01_RAG_introduction.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md |
| 混合召回（向量+BM25+RRF） | 未命中 | 1. 06_Agent_architecture.md + 06_Agent_architecture.md + 06_Agent_architecture.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md<br>2. 01_RAG_introduction.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md<br>3. 07_RAG_optimization.md |
| 混合+LLM重排 | 第 3 位 | 1. 07_RAG_optimization.md<br>2. 07_RAG_optimization.md<br>3. 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 02_vector_retrieval.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md |

### 7. Prompt 设计有哪些核心原则？

| 模式 | 第一命中排名 | top3 命中文档（按返回顺序） |
|------|-------------|------------------------------|
| 纯向量（基线） | 第 2 位 | 1. 04_prompt_engineering.md<br>2. 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 04_prompt_engineering.md + 04_prompt_engineering.md + 04_prompt_engineering.md<br>3. 04_prompt_engineering.md |
| 混合召回（向量+BM25+RRF） | 第 1 位 | 1. 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 04_prompt_engineering.md + 04_prompt_engineering.md + 04_prompt_engineering.md<br>2. 04_prompt_engineering.md<br>3. 04_prompt_engineering.md |
| 混合+LLM重排 | 第 1 位 | 1. 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 04_prompt_engineering.md + 04_prompt_engineering.md + 04_prompt_engineering.md<br>2. 04_prompt_engineering.md<br>3. 04_prompt_engineering.md |

### 8. 常见的 Prompt 模式有哪些？

| 模式 | 第一命中排名 | top3 命中文档（按返回顺序） |
|------|-------------|------------------------------|
| 纯向量（基线） | 第 2 位 | 1. 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 04_prompt_engineering.md + 04_prompt_engineering.md + 04_prompt_engineering.md<br>2. 04_prompt_engineering.md<br>3. 04_prompt_engineering.md |
| 混合召回（向量+BM25+RRF） | 第 2 位 | 1. 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 04_prompt_engineering.md + 04_prompt_engineering.md + 04_prompt_engineering.md<br>2. 04_prompt_engineering.md<br>3. 04_prompt_engineering.md |
| 混合+LLM重排 | 第 1 位 | 1. 04_prompt_engineering.md<br>2. 04_prompt_engineering.md<br>3. 03_ReAct_paradigm.md |

### 9. LLM 的 Context Window 是什么？

| 模式 | 第一命中排名 | top3 命中文档（按返回顺序） |
|------|-------------|------------------------------|
| 纯向量（基线） | 未命中 | 1. 03_ReAct_paradigm.md<br>2. 07_RAG_optimization.md<br>3. 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 04_prompt_engineering.md + 04_prompt_engineering.md + 04_prompt_engineering.md |
| 混合召回（向量+BM25+RRF） | 未命中 | 1. 05_LLM_basics.md<br>2. 03_ReAct_paradigm.md<br>3. 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 04_prompt_engineering.md + 04_prompt_engineering.md + 04_prompt_engineering.md |
| 混合+LLM重排 | 第 1 位 | 1. 05_LLM_basics.md<br>2. 05_LLM_basics.md<br>3. 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 04_prompt_engineering.md + 04_prompt_engineering.md + 04_prompt_engineering.md |

### 12. Agent Controller 的职责是什么？

| 模式 | 第一命中排名 | top3 命中文档（按返回顺序） |
|------|-------------|------------------------------|
| 纯向量（基线） | 第 1 位 | 1. 05_LLM_basics.md + 06_Agent_architecture.md + 06_Agent_architecture.md + 06_Agent_architecture.md<br>2. 07_RAG_optimization.md + 07_RAG_optimization.md + 08_tool_design.md + 08_tool_design.md + 08_tool_design.md<br>3. 05_LLM_basics.md + 05_LLM_basics.md + 05_LLM_basics.md + 05_LLM_basics.md + 06_Agent_architecture.md |
| 混合召回（向量+BM25+RRF） | 第 1 位 | 1. 05_LLM_basics.md + 06_Agent_architecture.md + 06_Agent_architecture.md + 06_Agent_architecture.md<br>2. 06_Agent_architecture.md<br>3. 07_RAG_optimization.md + 07_RAG_optimization.md + 08_tool_design.md + 08_tool_design.md + 08_tool_design.md |
| 混合+LLM重排 | 第 2 位 | 1. 06_Agent_architecture.md<br>2. 05_LLM_basics.md + 06_Agent_architecture.md + 06_Agent_architecture.md + 06_Agent_architecture.md<br>3. 06_Agent_architecture.md |

### 13. RAG 系统在检索阶段有哪些优化方法？

| 模式 | 第一命中排名 | top3 命中文档（按返回顺序） |
|------|-------------|------------------------------|
| 纯向量（基线） | 第 2 位 | 1. 01_RAG_introduction.md<br>2. 06_Agent_architecture.md + 06_Agent_architecture.md + 06_Agent_architecture.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md<br>3. 06_Agent_architecture.md |
| 混合召回（向量+BM25+RRF） | 第 2 位 | 1. 01_RAG_introduction.md<br>2. 07_RAG_optimization.md<br>3. 06_Agent_architecture.md + 06_Agent_architecture.md + 06_Agent_architecture.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md |
| 混合+LLM重排 | 第 1 位 | 1. 07_RAG_optimization.md<br>2. 07_RAG_optimization.md<br>3. 06_Agent_architecture.md + 06_Agent_architecture.md + 06_Agent_architecture.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md |

### 14. RAG 在生成阶段有哪些优化方向？

| 模式 | 第一命中排名 | top3 命中文档（按返回顺序） |
|------|-------------|------------------------------|
| 纯向量（基线） | 未命中 | 1. 01_RAG_introduction.md<br>2. 06_Agent_architecture.md<br>3. 06_Agent_architecture.md + 06_Agent_architecture.md + 06_Agent_architecture.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md |
| 混合召回（向量+BM25+RRF） | 第 3 位 | 1. 01_RAG_introduction.md<br>2. 06_Agent_architecture.md<br>3. 07_RAG_optimization.md |
| 混合+LLM重排 | 第 1 位 | 1. 07_RAG_optimization.md<br>2. 07_RAG_optimization.md<br>3. 07_RAG_optimization.md |

### 15. Agent 工具设计的五大原则是什么？

| 模式 | 第一命中排名 | top3 命中文档（按返回顺序） |
|------|-------------|------------------------------|
| 纯向量（基线） | 第 2 位 | 1. 05_LLM_basics.md + 05_LLM_basics.md + 05_LLM_basics.md + 05_LLM_basics.md + 06_Agent_architecture.md<br>2. 07_RAG_optimization.md + 07_RAG_optimization.md + 08_tool_design.md + 08_tool_design.md + 08_tool_design.md<br>3. 05_LLM_basics.md + 06_Agent_architecture.md + 06_Agent_architecture.md + 06_Agent_architecture.md |
| 混合召回（向量+BM25+RRF） | 第 1 位 | 1. 07_RAG_optimization.md + 07_RAG_optimization.md + 08_tool_design.md + 08_tool_design.md + 08_tool_design.md<br>2. 05_LLM_basics.md + 05_LLM_basics.md + 05_LLM_basics.md + 05_LLM_basics.md + 06_Agent_architecture.md<br>3. 06_Agent_architecture.md |
| 混合+LLM重排 | 第 1 位 | 1. 08_tool_design.md<br>2. 06_Agent_architecture.md<br>3. 06_Agent_architecture.md |

### 16. 设计 Agent 工具时参数设计需要注意哪些细节？

| 模式 | 第一命中排名 | top3 命中文档（按返回顺序） |
|------|-------------|------------------------------|
| 纯向量（基线） | 未命中 | 1. 06_Agent_architecture.md<br>2. 06_Agent_architecture.md<br>3. 05_LLM_basics.md + 05_LLM_basics.md + 05_LLM_basics.md + 05_LLM_basics.md + 06_Agent_architecture.md |
| 混合召回（向量+BM25+RRF） | 第 3 位 | 1. 06_Agent_architecture.md<br>2. 06_Agent_architecture.md<br>3. 08_tool_design.md |
| 混合+LLM重排 | 第 1 位 | 1. 08_tool_design.md<br>2. 06_Agent_architecture.md<br>3. 04_prompt_engineering.md |

### 17. Agent 系统常见的错误类型有哪些？

| 模式 | 第一命中排名 | top3 命中文档（按返回顺序） |
|------|-------------|------------------------------|
| 纯向量（基线） | 未命中 | 1. 09_error_handling.md + 09_error_handling.md + 10_evaluation.md + 10_evaluation.md<br>2. 05_LLM_basics.md + 05_LLM_basics.md + 05_LLM_basics.md + 05_LLM_basics.md + 06_Agent_architecture.md<br>3. 09_error_handling.md |
| 混合召回（向量+BM25+RRF） | 第 2 位 | 1. 09_error_handling.md<br>2. 08_tool_design.md + 08_tool_design.md + 08_tool_design.md + 09_error_handling.md + 09_error_handling.md + 09_error_handling.md + 09_error_handling.md + 09_error_handling.md + 09_error_handling.md + 09_error_handling.md + 09_error_handling.md<br>3. 09_error_handling.md + 09_error_handling.md + 10_evaluation.md + 10_evaluation.md |
| 混合+LLM重排 | 未命中 | 1. 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 04_prompt_engineering.md + 04_prompt_engineering.md + 04_prompt_engineering.md<br>2. 06_Agent_architecture.md<br>3. 08_tool_design.md |

### 18. Agent 上下文管理有哪些策略？

| 模式 | 第一命中排名 | top3 命中文档（按返回顺序） |
|------|-------------|------------------------------|
| 纯向量（基线） | 未命中 | 1. 05_LLM_basics.md + 05_LLM_basics.md + 05_LLM_basics.md + 05_LLM_basics.md + 06_Agent_architecture.md<br>2. 05_LLM_basics.md + 06_Agent_architecture.md + 06_Agent_architecture.md + 06_Agent_architecture.md<br>3. 06_Agent_architecture.md |
| 混合召回（向量+BM25+RRF） | 未命中 | 1. 05_LLM_basics.md + 05_LLM_basics.md + 05_LLM_basics.md + 05_LLM_basics.md + 06_Agent_architecture.md<br>2. 05_LLM_basics.md + 06_Agent_architecture.md + 06_Agent_architecture.md + 06_Agent_architecture.md<br>3. 06_Agent_architecture.md + 06_Agent_architecture.md + 06_Agent_architecture.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md |
| 混合+LLM重排 | 第 1 位 | 1. 09_error_handling.md<br>2. 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 03_ReAct_paradigm.md + 04_prompt_engineering.md + 04_prompt_engineering.md + 04_prompt_engineering.md<br>3. 05_LLM_basics.md + 05_LLM_basics.md + 05_LLM_basics.md + 05_LLM_basics.md + 06_Agent_architecture.md |

### 19. 评估 RAG 检索质量的常用指标有哪些？

| 模式 | 第一命中排名 | top3 命中文档（按返回顺序） |
|------|-------------|------------------------------|
| 纯向量（基线） | 未命中 | 1. 01_RAG_introduction.md<br>2. 06_Agent_architecture.md + 06_Agent_architecture.md + 06_Agent_architecture.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md<br>3. 06_Agent_architecture.md |
| 混合召回（向量+BM25+RRF） | 第 1 位 | 1. 09_error_handling.md + 09_error_handling.md + 10_evaluation.md + 10_evaluation.md<br>2. 01_RAG_introduction.md<br>3. 06_Agent_architecture.md + 06_Agent_architecture.md + 06_Agent_architecture.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md |
| 混合+LLM重排 | 第 1 位 | 1. 10_evaluation.md<br>2. 10_evaluation.md<br>3. 09_error_handling.md + 09_error_handling.md + 10_evaluation.md + 10_evaluation.md |

### 20. 评估 RAG 生成质量有哪些方法？

| 模式 | 第一命中排名 | top3 命中文档（按返回顺序） |
|------|-------------|------------------------------|
| 纯向量（基线） | 未命中 | 1. 01_RAG_introduction.md<br>2. 10_evaluation.md<br>3. 06_Agent_architecture.md |
| 混合召回（向量+BM25+RRF） | 未命中 | 1. 01_RAG_introduction.md<br>2. 10_evaluation.md<br>3. 06_Agent_architecture.md + 06_Agent_architecture.md + 06_Agent_architecture.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md + 07_RAG_optimization.md |
| 混合+LLM重排 | 第 1 位 | 1. 10_evaluation.md<br>2. 10_evaluation.md<br>3. 09_error_handling.md + 09_error_handling.md + 10_evaluation.md + 10_evaluation.md |

## 四、解读指引

- Δ 为正且逐阶段放大：说明 BM25 补了关键词短板、LLM 重排进一步改善了榜首排序。
- 混合有提升、重排持平：候选池已够好或重排 prompt 判断不佳，需看第三节案例分析。
- 某题重排后反而退步：以第二节排名 + 第三节文档明细定位，必要时回调 prompt。