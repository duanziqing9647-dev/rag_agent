# RAG 系统优化技巧

## RAG 的核心挑战

1. **检索质量**：能否检索到真正相关的文档
2. **上下文长度**：检索太多会超出 LLM context limit
3. **生成准确性**：LLM 是否基于检索内容作答
4. **响应速度**：检索 + 生成的总耗时
5. **成本控制**：向量存储 + LLM 调用成本

## 检索阶段优化

### 1. 文档切分策略（Chunking）

#### 固定长度切分
```python
def chunk_by_length(text, chunk_size=500, overlap=50):
    """按固定字符数切分"""
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i:i + chunk_size])
    return chunks
```

**优点**：简单、可预测  
**缺点**：可能破坏语义完整性

#### 按段落切分
```python
def chunk_by_paragraph(text):
    """按自然段落切分"""
    return text.split('\n\n')
```

**优点**：保持语义完整  
**缺点**：chunk 长度不均

#### 递归切分（推荐）
```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", "。", ".", " "]
)
chunks = splitter.split_text(text)
```

**优点**：兼顾语义完整性和长度控制

### 2. Metadata 增强

为每个 chunk 添加元数据：
```python
chunk_metadata = {
    "source": "doc_name.md",
    "section": "第三章",
    "title": "向量检索原理",
    "keywords": ["embedding", "similarity", "FAISS"],
    "chunk_index": 5,
    "total_chunks": 20
}
```

**好处**：
- 便于过滤和排序
- 可以在答案中引用具体章节
- 支持混合检索

### 3. 混合检索（Hybrid Retrieval）

结合向量检索和关键词检索：

```python
def hybrid_search(query, top_k=5):
    # 向量检索
    vector_results = vector_db.search(query, top_k=10)
    
    # BM25 关键词检索
    bm25_results = bm25_index.search(query, top_k=10)
    
    # 融合排序（RRF: Reciprocal Rank Fusion）
    final_results = rrf_merge(vector_results, bm25_results, top_k=top_k)
    return final_results
```

**适用场景**：
- 向量检索：语义相似性搜索
- BM25：精确关键词匹配（如代码、命令）

### 4. Query 改写

用 LLM 扩展和改写用户查询：

```python
def rewrite_query(original_query):
    prompt = f"""
    用户问题：{original_query}
    
    请生成 3 个语义相似但表述不同的问题，用于检索：
    1. [改写版本1]
    2. [改写版本2]
    3. [改写版本3]
    """
    return llm.generate(prompt)
```

**好处**：提升召回率，覆盖更多相关文档

### 5. Reranking（重排序）

先用快速模型召回候选集，再用精细模型重排：

```python
from sentence_transformers import CrossEncoder

# 召回阶段：用 embedding 检索 top 20
candidates = vector_db.search(query, top_k=20)

# 重排阶段：用 CrossEncoder 精排
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-12-v2')
pairs = [[query, doc.content] for doc in candidates]
scores = reranker.predict(pairs)

# 按新分数排序，取 top 5
final_docs = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)[:5]
```

## 生成阶段优化

### 1. Prompt 优化

#### 明确指示基于文档作答
```python
prompt = f"""
请基于以下检索到的文档回答用户问题。

【重要】：
- 答案必须基于提供的文档内容
- 如果文档中没有相关信息，明确说明"文档中未找到相关内容"
- 不要编造或推测

文档内容：
{retrieved_docs}

用户问题：{query}

回答：
"""
```

#### 引用来源
```python
prompt = f"""
回答格式：
1. 主要内容：[基于文档的回答]
2. 信息来源：[来自文档X的第Y段]

文档：
{docs_with_id}

问题：{query}
"""
```

### 2. 上下文压缩

如果检索到的文档太长，需要压缩：

#### 方法1：只取最相关片段
```python
def extract_relevant_sentences(doc, query, max_sentences=3):
    sentences = doc.split('。')
    scores = [compute_similarity(query, s) for s in sentences]
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:max_sentences]
    return '。'.join([sentences[i] for i in sorted(top_indices)])
```

#### 方法2：用 LLM 总结
```python
def compress_context(docs, query):
    prompt = f"""
    用户问题：{query}
    
    以下是检索到的文档，请提取与问题相关的关键信息：
    {docs}
    
    提取结果（保留原文关键句）：
    """
    return llm.generate(prompt)
```

### 3. 引用验证

生成答案后，检查是否真的基于文档：

```python
def verify_citation(answer, docs):
    prompt = f"""
    答案：{answer}
    
    参考文档：{docs}
    
    请验证答案中的每个关键陈述是否能在文档中找到支持。
    如果有无中生有的内容，请指出。
    """
    return llm.generate(prompt)
```

## 系统级优化

### 1. 缓存策略

```python
import hashlib
from functools import lru_cache

# 缓存 embedding
@lru_cache(maxsize=1000)
def get_embedding(text):
    key = hashlib.md5(text.encode()).hexdigest()
    if key in embedding_cache:
        return embedding_cache[key]
    emb = embedding_model.encode(text)
    embedding_cache[key] = emb
    return emb

# 缓存常见问题答案
@lru_cache(maxsize=100)
def get_answer(query):
    return rag_pipeline(query)
```

### 2. 异步处理

```python
import asyncio

async def async_rag(query):
    # 并行执行检索和 query 改写
    retrieval_task = asyncio.create_task(retrieve_docs(query))
    rewrite_task = asyncio.create_task(rewrite_query(query))
    
    docs = await retrieval_task
    rewritten_queries = await rewrite_task
    
    # 用改写的 query 再检索一轮
    additional_docs = await retrieve_docs(rewritten_queries[0])
    
    all_docs = merge_and_dedup(docs, additional_docs)
    answer = await generate_answer(query, all_docs)
    return answer
```

### 3. 批量处理

```python
# 批量 embedding
texts = [chunk.content for chunk in chunks]
embeddings = embedding_model.encode(texts, batch_size=32)

# 批量插入向量库
vector_db.upsert_batch(
    ids=[chunk.id for chunk in chunks],
    embeddings=embeddings,
    metadatas=[chunk.metadata for chunk in chunks]
)
```

## 评估指标

### 检索质量
- **Recall@K**：前 K 个结果中包含正确文档的比例
- **MRR（Mean Reciprocal Rank）**：正确文档出现位置的倒数平均值
- **NDCG（Normalized Discounted Cumulative Gain）**：考虑排序位置的综合指标

### 生成质量
- **BLEU / ROUGE**：与参考答案的重叠度
- **Faithfulness**：答案是否忠于文档（避免幻觉）
- **Relevance**：答案是否回答了用户问题

### 系统性能
- **Latency**：端到端响应时间
- **Throughput**：每秒处理请求数
- **Cost**：单次查询的成本（API 调用 + 向量存储）

## 常见问题与解决方案

### 问题1：检索到的文档不相关
**原因**：Query 和文档的 embedding 空间不匹配  
**解决**：
- 使用更好的 embedding 模型
- 微调 embedding 模型
- 引入 Query 改写

### 问题2：LLM 不基于文档作答（幻觉）
**原因**：Prompt 指令不够强  
**解决**：
- 强化 prompt 中的约束
- 使用 Few-shot 示例
- 引入后处理验证

### 问题3：响应太慢
**原因**：检索 + 生成串行执行  
**解决**：
- 使用更快的 embedding 模型
- 减少检索的 top_k
- 异步并行处理
- 引入缓存

### 问题4：上下文超长
**原因**：检索的文档太多或太长  
**解决**：
- 减小 chunk_size
- 降低 top_k
- 上下文压缩
- 使用支持更长 context 的模型
