"""
LongTermMemory 单元测试

不连真实 Qdrant / Ollama / LLM，全部用假依赖注入，验证核心逻辑：
- 集合自动创建
- 质量评分解析与阈值过滤
- 去重（高相似度更新而非新增）
- 低质量回答不覆盖高质量旧回答
- 检索结果排序与格式化
- 评分失败降级（不入库、不报错）
"""
import math
import pytest
from core.long_term_memory import LongTermMemory


# ---------- 假依赖 ----------

def _fake_embed(text: str):
    """基于文本生成定长向量，保证相同文本向量相同、不同文本向量有差异。

    用 hashlib 而非内置 hash()，避免 PYTHONHASHSEED 随机化导致测试偶发失败。
    """
    import hashlib
    h = int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)
    # 生成 8 维向量，不同文本向量夹角不同
    vec = [((h >> (i * 4)) & 0xFF) / 255.0 for i in range(8)]
    # 归一化为单位向量（余弦相似度直接做点积）
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


class FakeLLM:
    """假 LLM：generate 返回预设的分数字符串"""
    def __init__(self, score_text: str = "4"):
        self.score_text = score_text
        self.calls = []

    def generate(self, prompt, stream=False, temperature=0):
        self.calls.append(prompt)
        return self.score_text


class FakeQdrantClient:
    """极简内存版 Qdrant 客户端，仅实现 LongTermMemory 用到的接口。"""

    def __init__(self):
        self.collections = set()
        self.points = []  # list of dict: {id, vector, payload}

    def collection_exists(self, collection_name):
        return collection_name in self.collections

    def create_collection(self, collection_name, vectors_config):
        self.collections.add(collection_name)

    def query_points(self, collection_name, query, limit):
        scored = []
        for p in self.points:
            sim = _cosine(query, p["vector"])
            scored.append((sim, p))
        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:limit]

        class _Hit:
            def __init__(self, point, sim):
                self.id = point["id"]
                self.score = sim
                self.payload = point["payload"]

        class _Resp:
            def __init__(self, hits):
                self.points = hits

        return _Resp([_Hit(p, s) for s, p in top])

    def upsert(self, collection_name, points):
        ids = {p["id"] for p in self.points}
        for pt in points:
            if pt.id in ids:
                # 更新：替换旧的
                self.points = [p for p in self.points if p["id"] != pt.id]
            self.points.append({"id": pt.id, "vector": list(pt.vector), "payload": dict(pt.payload)})


# ---------- 测试 ----------

def test_init_creates_collection_if_missing():
    """首次初始化时自动创建集合"""
    client = FakeQdrantClient()
    assert not client.collection_exists("rag_memory")
    LongTermMemory(client=client, embedder=_fake_embed, llm_client=FakeLLM())
    assert client.collection_exists("rag_memory")


def test_init_skips_creation_if_exists():
    """集合已存在时不重复创建（不报错）"""
    client = FakeQdrantClient()
    client.collections.add("rag_memory")
    LongTermMemory(client=client, embedder=_fake_embed, llm_client=FakeLLM())
    # 不应抛异常，集合仍存在
    assert client.collection_exists("rag_memory")


def test_score_quality_parses_integer():
    """质量评分从 LLM 输出中提取整数"""
    mem = LongTermMemory(client=FakeQdrantClient(), embedder=_fake_embed,
                         llm_client=FakeLLM(score_text="5"))
    assert mem.score_quality("q", "a", "相关证据") == 5.0


def test_score_quality_clamps_to_1_5():
    """LLM 返回超出 1-5 的数字时被夹到区间内"""
    mem = LongTermMemory(client=FakeQdrantClient(), embedder=_fake_embed,
                         llm_client=FakeLLM(score_text="9"))
    assert mem.score_quality("q", "a", "相关证据") == 5.0
    mem2 = LongTermMemory(client=FakeQdrantClient(), embedder=_fake_embed,
                          llm_client=FakeLLM(score_text="0"))
    assert mem2.score_quality("q", "a", "相关证据") == 1.0


def test_score_quality_returns_0_on_parse_failure():
    """LLM 没返回数字时评分 0（不入库）"""
    mem = LongTermMemory(client=FakeQdrantClient(), embedder=_fake_embed,
                         llm_client=FakeLLM(score_text="无法评分"))
    assert mem.score_quality("q", "a", "相关证据") == 0.0


def test_score_quality_returns_0_without_llm():
    """未配置 LLM 时评分 0"""
    mem = LongTermMemory(client=FakeQdrantClient(), embedder=_fake_embed, llm_client=None)
    assert mem.score_quality("q", "a", "相关证据") == 0.0


def test_maybe_store_skips_below_threshold():
    """评分低于阈值不入库"""
    client = FakeQdrantClient()
    mem = LongTermMemory(client=client, embedder=_fake_embed,
                         llm_client=FakeLLM(score_text="2"), quality_threshold=4.0)
    stored = mem.maybe_store("什么是RAG", "RAG是检索增强生成", "相关证据")
    assert stored is False
    assert len(client.points) == 0


def test_maybe_store_inserts_above_threshold():
    """评分达阈值时入库新增一条"""
    client = FakeQdrantClient()
    mem = LongTermMemory(client=client, embedder=_fake_embed,
                         llm_client=FakeLLM(score_text="5"), quality_threshold=4.0)
    stored = mem.maybe_store("什么是RAG", "RAG是检索增强生成", "相关证据")
    assert stored is True
    assert len(client.points) == 1
    assert client.points[0]["payload"]["question"] == "什么是RAG"
    assert client.points[0]["payload"]["answer"] == "RAG是检索增强生成"
    assert client.points[0]["payload"]["quality_score"] == 5.0


def test_store_dedup_updates_existing():
    """语义重复的问题更新旧条目，不新增"""
    client = FakeQdrantClient()
    mem = LongTermMemory(client=client, embedder=_fake_embed, llm_client=FakeLLM(),
                         similarity_threshold=0.85)
    # 同一问题存两次 -> 应只有 1 条，且是更新
    mem.store("什么是RAG", "答案1", 4.0)
    mem.store("什么是RAG", "答案2", 5.0)
    assert len(client.points) == 1
    assert client.points[0]["payload"]["answer"] == "答案2"
    assert client.points[0]["payload"]["quality_score"] == 5.0


def test_store_low_score_does_not_override_high_score():
    """低质量新回答不覆盖已存在的高质量回答"""
    client = FakeQdrantClient()
    mem = LongTermMemory(client=client, embedder=_fake_embed, llm_client=FakeLLM(),
                         similarity_threshold=0.85)
    mem.store("什么是RAG", "高质量答案", 5.0)
    mem.store("什么是RAG", "低质量答案", 3.0)
    assert len(client.points) == 1
    assert client.points[0]["payload"]["answer"] == "高质量答案"
    assert client.points[0]["payload"]["quality_score"] == 5.0


def test_retrieve_returns_sorted_by_similarity():
    """检索结果按相似度降序返回"""
    client = FakeQdrantClient()
    mem = LongTermMemory(client=client, embedder=_fake_embed, llm_client=FakeLLM())
    mem.store("问题A", "答案A", 4.0)
    mem.store("完全不同的问题B", "答案B", 4.0)

    results = mem.retrieve("问题A", top_k=2)
    assert len(results) == 2
    # 第一条应该是与"问题A"最相似的（即它自己）
    assert results[0]["question"] == "问题A"
    assert results[0]["similarity"] >= results[1]["similarity"]


def test_retrieve_empty_when_no_memory():
    """空库检索返回空列表"""
    client = FakeQdrantClient()
    mem = LongTermMemory(client=client, embedder=_fake_embed, llm_client=FakeLLM())
    assert mem.retrieve("任意问题") == []


def test_format_results_empty():
    """空结果格式化返回提示语"""
    mem = LongTermMemory(client=FakeQdrantClient(), embedder=_fake_embed, llm_client=FakeLLM())
    assert mem.format_results([]) == "暂无相关历史记忆"


def test_format_results_contains_question_answer():
    """格式化结果包含问题、答案和相似度"""
    mem = LongTermMemory(client=FakeQdrantClient(), embedder=_fake_embed, llm_client=FakeLLM())
    text = mem.format_results([{
        "question": "什么是RAG", "answer": "检索增强生成",
        "quality_score": 5.0, "similarity": 0.92,
    }])
    assert "什么是RAG" in text
    assert "检索增强生成" in text
    assert "0.92" in text


def test_memory_requires_evidence_and_includes_it_in_judge_prompt():
    client = FakeQdrantClient()
    llm = FakeLLM('5')
    mem = LongTermMemory(client=client, embedder=_fake_embed, llm_client=llm)
    assert mem.maybe_store('问题', '答案', evidence='') is False
    assert not llm.calls and not client.points
    assert mem.maybe_store('问题', '答案', evidence='文档证据：RAG 结合检索与生成') is True
    assert '文档证据：RAG 结合检索与生成' in llm.calls[0]
    assert '证据' in llm.calls[0]
