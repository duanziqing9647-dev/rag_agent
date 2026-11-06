# 页脚过滤验证（2026-11-03）

## CRUD-RAG 新闻检索

在 200 题、bge-m3、混合召回 + Qwen2.5:7b Listwise 重排、top_k=3 的设置下，对照原始重排结果和开启独立页脚过滤的结果。基线为 `retrieval_rerank_crud200.json`，新结果为 `../retrieval_rerank_footer_filtered.json`。

| 指标 | 基线 | 过滤 |
| --- | ---: | ---: |
| MRR | 0.8817 | 0.8817 |
| nDCG@3 | 0.8976 | 0.8976 |
| Recall@3 | 0.8500 | 0.8500 |
| Precision@3 | 0.4600 | 0.4600 |
| 未命中 | 9/200 | 9/200 |

被过滤候选数为 0。新结果记录的平均检索耗时为 1.891 秒/题；原始基线未记录耗时，因此不能比较延迟变化。无重排失败日志。

此前人工抽查的 ACM/光学问题中，`64fa9b31b82641eb8ecc0580_news3` 并非独立页脚：它以页脚及大量空白开头，但后面包含新闻正文。因此保守规则没有过滤它；整块删除会误删正文。该实验没有证明效果，应保持开关关闭。下一步可对页脚和多余空白做片段内清洗或改进切分，再重新检验，不能把假设写成结果。

命令：

```bash
.venv/bin/python scripts/run_retrieval_comparison.py --mode rerank --collection crud_rag_bench --test-set data/eval/crud_rag_test_set.json --tag footer_filtered --filter-footers
```

## 技术文档检索（初步）

40 题由已有 30 道有标注的单文档题与 10 道由原题组合而成的跨文档题组成，并非独立新标注。直接检索，不经过 Agent 的问题分解。模型、集合、top_k、候选数相同；不同模式顺序运行，耗时不是严格控制的性能测试。

| 指标 | 混合召回 | 混合 + 重排 | 重排 + 页脚过滤 |
| --- | ---: | ---: | ---: |
| MRR | 0.717 | 0.725 | 0.725 |
| Recall@3 | 0.738 | 0.775 | 0.775 |
| nDCG@3 | 0.744 | 0.754 | 0.754 |
| 未命中 | 7/40 | 6/40 | 6/40 |
| 平均耗时（秒/题） | 0.085 | 1.414 | 见结果 JSON |

分组：单文档 30 题的 MRR 0.739 → 0.722、Recall@3 0.833 → 0.867；跨文档组合 10 题的 MRR 0.650 → 0.733、Recall@3 0.450 → 0.500。每组样本小、组合题非独立，无法推断统计显著性或线上效果。两个重排结果一致，不构成过滤收益。详见 `../retrieval_hybrid_technical_hybrid.json`、`../retrieval_rerank_technical_rerank.json`、`../retrieval_rerank_technical_filtered.json`。

## Agent 端到端试跑（10 题）

相同 10 题分别运行混合召回与混合 + 重排：5 道已有单文档题、5 道组合跨文档题。每题新建 Agent，禁用跨题短期和长期记忆；仍使用查询理解。打分使用 Agent 实际工具调用获得的所有片段；生成和 Judge 均为本地 Qwen2.5:7b，存在同模型偏差。结果为初步试跑，不能推断统计显著性。

| 指标 | 混合召回 | 混合 + 重排 |
| --- | ---: | ---: |
| Faithfulness（LLM Judge） | 0.65 | 0.80 |
| Relevance（LLM Judge） | 0.65 | 0.80 |
| 实际工具证据的标注覆盖均值 | 0.65 | 0.70 |
| Agent 平均耗时（秒/题，不含评分） | 10.47 | 14.15 |
| 答案提及任一标注文档名 | 2/10 | 2/10 |
| 答案提及所有标注文档名 | 2/10 | 2/10 |
| 达到最大迭代次数并兜底 | 3/10 | 2/10 |

文档名统计为严格字符串匹配，不等于逐条验证引用正确；证据覆盖计算使用 Agent 所有工具调用的片段，而不是最终答案引用的覆盖。引用不完整、兜底、Judge 偏差和小样本均限制结论。答案、实际片段、逐题得分和耗时见 `../agent_pilot_hybrid.json`、`../agent_pilot_rerank.json`，评估集见 `../technical_agent_pilot.json`。

运行命令（依次运行以释放本地 Qdrant 锁）：

```bash
.venv/bin/python scripts/compare_agent_rerank.py --mode hybrid --output data/eval/agent_pilot_hybrid.json
.venv/bin/python scripts/compare_agent_rerank.py --mode rerank --output data/eval/agent_pilot_rerank.json
```
