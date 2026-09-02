"""
RAG 核心引擎模块
包含文档加载、分块、向量化、检索等核心功能
"""
import os
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
import ollama  # 仅用于 Embedding
from markitdown import MarkItDown
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from typing import List, Dict, TYPE_CHECKING

# TYPE_CHECKING 用于避免循环导入，同时保持类型提示
# 这个 if 块只在类型检查时执行（mypy/IDE），运行时不执行
# 因此 BaseLLMClient 只用于类型注解，不会真正导入，避免模块间耦合
if TYPE_CHECKING:
    from .llm_client import BaseLLMClient


# ============ 配置 ============
EMBED_MODEL = "nomic-embed-text"  # Embedding 模型（保持用 Ollama）


# ============ 文档加载 ============
_md_instance = None

def _get_markitdown_instance():
    """单例模式获取 MarkItDown 实例"""
    global _md_instance
    if _md_instance is None:
        _md_instance = MarkItDown()
    return _md_instance


def load_document(file_path: str) -> str:
    """
    加载文档并转换为文本
    :param file_path: 文档路径
    :return: 文本内容
    """
    print(f"📄 正在加载文件: {file_path}")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    try:
        md = _get_markitdown_instance()
        result = md.convert(file_path)
        return result.text_content or ""
    except Exception as e:
        print(f"⚠️  MarkItDown 转换失败，使用纯文本模式: {e}")
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as read_err:
            raise RuntimeError(f"文件读取失败: {read_err}")


# ============ 文档分块 ============
def split_by_headings(text: str) -> List[Dict]:
    """
    根据 Markdown 标题层次分割文档
    """
    lines = text.splitlines()
    heading_stack: List[str] = []
    paragraphs: List[Dict] = []
    buf: List[str] = []
    char_pos = 0

    def flush_buffer(end_pos: int):
        if not buf:
            return
        content = "\n".join(buf).strip()
        if not content:
            return
        paragraphs.append({
            "content": content,
            "heading_path": " > ".join(heading_stack) if heading_stack else None,
            "start": max(0, end_pos - len(content)),
            "end": end_pos,
        })

    for line in lines:
        if line.strip().startswith('#'):
            flush_buffer(char_pos)
            level = len(line) - len(line.lstrip('#'))
            title = line.lstrip('#').strip()
            if level <= 0:
                level = 1
            if level <= len(heading_stack):
                heading_stack = heading_stack[:level-1]
            heading_stack.append(title)
            char_pos += len(line) + 1
            continue
        
        if line.strip() == "":
            flush_buffer(char_pos)
            buf = []
        else:
            buf.append(line)
        char_pos += len(line) + 1
    
    flush_buffer(char_pos)
    
    if not paragraphs:
        paragraphs = [{"content": text, "heading_path": None, "start": 0, "end": len(text)}]
    
    return paragraphs


def _approx_token_len(text: str) -> int:
    """近似估计 Token 长度"""
    cjk = sum(1 for ch in text if _is_cjk(ch))
    non_cjk_tokens = len([t for t in text.split() if t])
    return cjk + non_cjk_tokens


def _is_cjk(ch: str) -> bool:
    """判断是否为 CJK 字符"""
    code = ord(ch)
    return (0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or
            0x20000 <= code <= 0x2A6DF or 0x2A700 <= code <= 0x2B73F or
            0x2B740 <= code <= 0x2B81F or 0x2B820 <= code <= 0x2CEAF or
            0xF900 <= code <= 0xFAFF)


def chunk_by_tokens(paragraphs: List[Dict], chunk_tokens: int, overlap_tokens: int) -> List[Dict]:
    """按 Token 数量合并段落为 Chunk"""
    chunks: List[Dict] = []
    cur: List[Dict] = []
    cur_tokens: int = 0
    i = 0
    
    while i < len(paragraphs):
        p = paragraphs[i]
        p_tokens = _approx_token_len(p["content"]) or 1

        if cur_tokens + p_tokens <= chunk_tokens or not cur:
            cur.append(p)
            cur_tokens += p_tokens
            i += 1
        else:
            content = "\n\n".join(x["content"] for x in cur)
            start = cur[0]["start"]
            end = cur[-1]["end"]
            heading_path = next((x["heading_path"] for x in reversed(cur) if x.get("heading_path")), None)
            
            chunks.append({"content": content, "start": start, "end": end, "heading_path": heading_path})

            if overlap_tokens > 0 and cur:
                kept: List[Dict] = []
                kept_tokens: int = 0
                for x in reversed(cur):
                    t = _approx_token_len(x["content"]) or 1
                    if kept_tokens + t > overlap_tokens:
                        break
                    kept_tokens += t
                    kept.append(x)
                cur = list(reversed(kept))
                cur_tokens = kept_tokens
            else:
                cur = []
                cur_tokens = 0
    
    if cur:
        content = "\n\n".join(x["content"] for x in cur)
        start = cur[0]["start"]
        end = cur[-1]["end"]
        heading_path = next((x["heading_path"] for x in reversed(cur) if x.get("heading_path")), None)
        chunks.append({"content": content, "start": start, "end": end, "heading_path": heading_path})
    
    return chunks


def prepare_for_embedding(chunks: List[Dict]) -> List[Dict]:
    """准备用于 Embedding 的文本（拼接章节标题）"""
    out = []
    for c in chunks:
        content = c["content"]
        if c.get("heading_path"):
            embed_text = f"【章节：{c['heading_path']}】\n{content}"
        else:
            embed_text = content
        meta = {"heading_path": c.get("heading_path"), "start": c["start"], "end": c["end"]}
        out.append({"text": embed_text, "meta": meta})
    return out


# ============ 向量化与检索 ============
def get_embedding(text: str) -> List[float]:
    """获取文本的 Embedding 向量"""
    resp = ollama.embed(model=EMBED_MODEL, input=text)
    return resp["embeddings"][0]


def build_vector_store(chunks: List[Dict], collection_name: str = "rag_collection") -> QdrantClient:
    """构建向量数据库（内存模式）"""
    client = QdrantClient(location=":memory:")
    client.create_collection(collection_name=collection_name,
                           vectors_config=VectorParams(size=768, distance=Distance.COSINE))
    
    points = []
    for idx, item in enumerate(chunks):
        text = item["text"]
        vec = get_embedding(text)
        meta = item["meta"]
        points.append(PointStruct(id=idx, vector=vec, payload={
            "content": text, "heading_path": meta["heading_path"],
            "start": meta["start"], "end": meta["end"]}))
    
    client.upsert(collection_name=collection_name, points=points)
    print(f"✅ 向量库构建完成，存入 {len(chunks)} 个 chunk")
    return client


def search_similar(client: QdrantClient, query: str, top_k: int = 3, collection_name: str = "rag_collection") -> List[Dict]:
    """检索最相似的文档片段"""
    query_vec = get_embedding(query)
    hits = client.query_points(collection_name=collection_name, query=query_vec, limit=top_k).points
    
    results = []
    for hit in hits:
        payload = hit.payload
        results.append({"content": payload["content"], "heading_path": payload["heading_path"],
                       "start": payload["start"], "end": payload["end"]})
    return results


# ============ Prompt 与生成 ============
def build_prompt(query: str, contexts: List[str]) -> str:
    """构建 RAG Prompt（平衡准确性和实用性）"""
    context_text = "\n\n".join(contexts)
    prompt = f"""你是一个专业的知识问答助手，基于提供的上下文信息回答用户问题。

回答原则：
1. 优先使用下面提供的上下文信息
2. 如果上下文信息完整，直接基于上下文回答
3. 如果上下文信息不完整但相关，可以：
   - 先说明"根据知识库内容"
   - 基于上下文给出核心答案
   - 必要时补充常识性解释（并说明这是补充）
4. 如果上下文完全不相关，明确说"知识库中没有找到相关信息"
5. 回答要准确、简洁、易懂

上下文信息：
{context_text}

用户问题：
{query}

请给出回答：
"""
    return prompt


def generate_answer(llm_client: "BaseLLMClient", prompt: str) -> str:
    """
    调用 LLM 生成答案
    :param llm_client: LLM 客户端（支持 OpenAI / Ollama 等）
    :param prompt: 构建好的提示词
    :return: 生成的答案文本
    """
    return llm_client.generate(prompt)
