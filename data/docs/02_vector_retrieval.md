# 向量检索技术

## 向量嵌入（Embedding）

向量嵌入是将文本转换为高维向量的过程。每个文本片段被转换为一个固定长度的数字向量，语义相似的文本在向量空间中距离更近。

### 常用的 Embedding 模型

- **OpenAI text-embedding-ada-002**：1536 维，性能优秀但需付费
- **sentence-transformers**：开源模型系列，如 `all-MiniLM-L6-v2`
- **BGE 系列**：智源研究院开源的中文 Embedding 模型
- **m3e-base**：Moka 开源的中文 Embedding 模型

## 向量相似度计算

常见的向量相似度度量方法：

### 余弦相似度（Cosine Similarity）
最常用的方法，计算两个向量夹角的余弦值：
```
similarity = (A · B) / (||A|| × ||B||)
```
值域 [-1, 1]，越接近 1 表示越相似

### 欧氏距离（Euclidean Distance）
计算向量空间中两点的直线距离：
```
distance = sqrt(Σ(ai - bi)²)
```
距离越小表示越相似

### 点积（Dot Product）
如果向量已归一化，点积等价于余弦相似度

## 向量数据库

专门用于存储和检索向量的数据库系统：

### 开源方案
- **FAISS**：Facebook 开源，高性能但仅支持内存
- **Milvus**：云原生向量数据库，支持分布式
- **Qdrant**：Rust 编写，易用且高性能
- **Chroma**：Python 原生，轻量级

### 云服务
- **Pinecone**：托管服务，开箱即用
- **Weaviate**：开源且有云服务
- **Zilliz Cloud**：Milvus 的云服务版本

## 检索策略优化

### 1. 混合检索（Hybrid Search）
结合向量检索和关键词检索（BM25），取长补短

### 2. 重排序（Reranking）
先用向量检索召回候选集，再用精细模型重新排序

### 3. 查询扩展（Query Expansion）
通过同义词、相关词扩展用户查询，提升召回率

### 4. 上下文窗口
检索到目标 chunk 后，包含其前后的 chunk，提供更完整的上下文
