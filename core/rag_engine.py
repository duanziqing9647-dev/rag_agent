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
from typing import List, Dict, TYPE_CHECKING, Optional
from .config_manager import get_config
from utils.logger import get_logger
from utils.exceptions import EmbeddingError, VectorStoreError
from utils.retry import retry_on_failure

# 获取日志记录器
logger = get_logger(__name__)

# 文档来源标题前缀：build_knowledge_base 合并文档时写入，rag_tool 提取来源时读取
# 两处必须一致，所以定义成共享常量，不要在各处各写一份
DOC_SOURCE_PREFIX = "文档来源: "

# TYPE_CHECKING 用于避免循环导入，同时保持类型提示
# 这个 if 块只在类型检查时执行（mypy/IDE），运行时不执行
# 因此 BaseLLMClient 只用于类型注解，不会真正导入，避免模块间耦合
if TYPE_CHECKING:
    from .llm_client import BaseLLMClient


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
    logger.info(f"正在加载文件: {file_path}")
    
    if not os.path.exists(file_path):
        logger.error(f"文件不存在: {file_path}")
        raise FileNotFoundError(f"文件不存在: {file_path}")

    try:
        md = _get_markitdown_instance()
        result = md.convert(file_path)
        logger.debug(f"文件加载成功: {file_path}, 内容长度: {len(result.text_content or '')}")
        return result.text_content or ""
    except Exception as e:
        logger.warning(f"MarkItDown转换失败，使用纯文本模式: {e}")
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as read_err:
            raise RuntimeError(f"文件读取失败: {read_err}")


# ============ 文档分块 ============
def split_by_headings(text: str) -> List[Dict]:
    """
    根据 Markdown 标题层次分割文档

    关键约定（文档来源前缀作为持久根，不被同级标题覆盖）：
      - `# 文档来源: xxx`（DOC_SOURCE_PREFIX）是文档边界根：遇到它时重置根与章节栈。
        文档内部任何层级标题都只改变"章节栈"，绝不替换掉文档来源根。
      - 真标题按 Markdown 规范识别：前导空格 <= 3 且不在代码围栏内。
        缩进代码块（>=4 空格）里的 `#` 注释、``` 代码围栏内的 `#` 注释，都当普通内容处理。
    """
    lines = text.splitlines()
    doc_source: List[str] = []    # 当前文档来源根，固定的一个元素，如 ["文档来源: 01_RAG_introduction.md"]
    section_stack: List[str] = [] # 本文档内的章节层级
    paragraphs: List[Dict] = []
    buf: List[str] = []
    char_pos = 0
    in_fence = False  # 是否处于 ``` 代码围栏内

    def flush_buffer(end_pos: int):
        if not buf:
            return
        content = "\n".join(buf).strip()
        if not content:
            return
        # 组合路径：文档来源根 + 当前章节层级
        stack = doc_source + section_stack
        paragraphs.append({
            "content": content,
            "heading_path": " > ".join(stack) if stack else None,
            "start": max(0, end_pos - len(content)),
            "end": end_pos,
        })

    for line in lines:
        stripped = line.strip()
        # 统计前导空格个数（Markdown 标题最多允许 3 个前导空格）
        indent = len(line) - len(line.lstrip(' '))

        # 代码围栏界线：以 ``` 开头的行翻转围栏状态，本身作为普通内容追加
        if stripped.startswith("```"):
            in_fence = not in_fence
            buf.append(line)
            char_pos += len(line) + 1
            continue

        # 在代码围栏内：任何 # 都不是标题，一律当内容
        if in_fence:
            if stripped == "":
                flush_buffer(char_pos)
                buf = []
            else:
                buf.append(line)
            char_pos += len(line) + 1
            continue

        # 缩进代码块（>=4 空格）内的 # 注释：不是标题，当内容
        if indent >= 4:
            if stripped == "":
                flush_buffer(char_pos)
                buf = []
            else:
                buf.append(line)
            char_pos += len(line) + 1
            continue

        # 真标题（围栏外 + 前导空格 <= 3 的 # 行）
        if stripped.startswith('#'):
            flush_buffer(char_pos)
            level = len(stripped) - len(stripped.lstrip('#'))
            title = stripped.lstrip('#').strip()
            if level <= 0:
                level = 1
            if title.startswith(DOC_SOURCE_PREFIX):
                # 文档边界：重置根与章节栈
                doc_source = [title]
                section_stack = []
            elif level <= 1:
                # level-1 标题只重置章节栈，保留文档来源根
                section_stack = [title]
            else:
                section_stack = section_stack[:level-1]
                section_stack.append(title)
            char_pos += len(line) + 1
            continue

        if stripped == "":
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
    cjk_count = sum(1 for ch in text if _is_cjk(ch))
    
    # 移除CJK字符后，计算剩余的非CJK token数量
    non_cjk_text = ''.join(ch for ch in text if not _is_cjk(ch))
    non_cjk_tokens = len([t for t in non_cjk_text.split() if t])
    
    return cjk_count + non_cjk_tokens


def _is_cjk(ch: str) -> bool:
    """判断是否为 CJK 字符"""
    code = ord(ch)
    return (0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or
            0x20000 <= code <= 0x2A6DF or 0x2A700 <= code <= 0x2B73F or
            0x2B740 <= code <= 0x2B81F or 0x2B820 <= code <= 0x2CEAF or
            0xF900 <= code <= 0xFAFF)


def _flatten_sections(paths: List[str]) -> List[str]:
    """合并段落的所有章节路径 → 去重、并移除被更具体路径覆盖的祖先路径，保留出现顺序。

    例如 ["文档:A", "文档:A > B", "文档:A > C"] → ["文档:A > B", "文档:A > C"]
    （"文档:A" 是另外两条路径的祖先前缀，粒度更粗，已被其子路径覆盖，故移除）
    """
    # 去重并保序
    order: List[str] = []
    seen = set()
    for p in paths:
        if p and p not in seen:
            seen.add(p)
            order.append(p)
    # 移除子路径：若某路径是另一路径的"严格前缀 +  > "，则它是子路径被丢弃
    out = []
    for p in order:
        is_sub = any(q != p and q.startswith(p + " > ") for q in order)
        if not is_sub:
            out.append(p)
    return out


# 句末标点与换行：滑动窗口优先在这些边界下刀，尽量不切断句子
_SENTENCE_ENDINGS = "。！？；\n.!?;"


def _split_oversized_paragraph(p: Dict, chunk_tokens: int, overlap_tokens: int,
                               prefer_sentence: bool) -> List[Dict]:
    """把单个"自身就超过预算"的段落，用 token 口径滑动窗口切成多个子段落。

    约定：
      - 子段落与父段落同构（content/heading_path/start/end）：heading_path 直接继承，
        start/end 按父段落 start 加字符偏移换算，章节归属不丢；
      - prefer_sentence=True 时，窗口到预算后在窗口内从后往前找最后一个句末标点或换行，
        在边界字符之后下刀；找不到才按预算位置硬切；
      - overlap_tokens 为相邻子段落的重叠 token 数；若回退重叠后窗口无法前进，则本轮放弃重叠，
        杜绝死循环。

    :param p: 父段落 {"content","heading_path","start","end"}
    :param chunk_tokens: 窗口大小（token 预算）
    :param overlap_tokens: 相邻子段落重叠 token 数
    :param prefer_sentence: 是否优先在句末边界切
    :return: 子段落列表
    """
    content = p["content"]
    base_start = p.get("start", 0)
    heading_path = p.get("heading_path")
    text_len = len(content)

    # 防御：重叠必须小于窗口，否则步进 <= 0 会无限循环
    if overlap_tokens < 0 or overlap_tokens >= chunk_tokens:
        overlap_tokens = 0

    def window_end(begin: int, budget: int) -> int:
        """从 begin 起累计约 budget 个 token，返回字符结束位置（非CJK单词整体包含，不劈单词）"""
        tokens = 0
        i = begin
        in_word = False  #是否正"走在一个英文单词里面"，中文用不到
        while i < text_len:
            ch = content[i]
            if _is_cjk(ch):
                if tokens >= budget:
                    break
                tokens += 1
                in_word = False
            elif ch.isspace():
                if tokens >= budget:
                    break
                in_word = False
            else:
                if not in_word:
                    if tokens >= budget:
                        break
                    tokens += 1
                    in_word = True
            i += 1
        return i

    def backtrack(end: int, overlap: int) -> int:
        """从 end 往回累计约 overlap 个 token，返回重叠区的字符起始位置（对齐单词边界）"""
        tokens = 0
        i = end
        while i > 0 and tokens < overlap:
            i -= 1
            ch = content[i]
            if _is_cjk(ch):
                tokens += 1
            elif ch.isspace():
                continue
            else:
                tokens += 1
                # 继续回到该单词的起始字符，保证下一个窗口从完整单词开始
                while i > 0 and not content[i - 1].isspace() and not _is_cjk(content[i - 1]):
                    i -= 1
        return i

    sub_paragraphs: List[Dict] = []
    start = 0
    while start < text_len:
        hard_end = window_end(start, chunk_tokens)

        cut_end = hard_end
        if prefer_sentence:
            # 在窗口 [start, hard_end) 内从后往前找最后一个句末边界，切点放在边界字符之后
            boundary = -1
            for idx in range(hard_end - 1, start - 1, -1):
                if content[idx] in _SENTENCE_ENDINGS:
                    boundary = idx
                    break
            if boundary >= start and boundary + 1 > start:
                cut_end = boundary + 1

        sub_paragraphs.append({
            "content": content[start:cut_end],
            "heading_path": heading_path,
            "start": base_start + start,
            "end": base_start + cut_end,
        })

        if cut_end >= text_len:
            break

        if overlap_tokens > 0:
            next_start = backtrack(cut_end, overlap_tokens)
            # 回退重叠后必须保证窗口前进，否则本轮放弃重叠
            start = next_start if next_start > start else cut_end
        else:
            start = cut_end

    return sub_paragraphs


def chunk_by_tokens(paragraphs: List[Dict], chunk_tokens: int, overlap_tokens: int) -> List[Dict]:
    """按 Token 数量合并段落为 Chunk"""
    # 兜底预处理：单个段落自身就超过预算时，先用滑动窗口切成子段落，避免一个 chunk 过大。
    # 关闭开关时 paragraphs 原样使用，完全保持旧行为。
    fallback_cfg = get_config().rag.split_fallback
    if fallback_cfg.enabled:
        normalized: List[Dict] = []
        for para in paragraphs:
            if _approx_token_len(para["content"]) > chunk_tokens:
                normalized.extend(_split_oversized_paragraph(
                    para, chunk_tokens, overlap_tokens,
                    fallback_cfg.prefer_sentence_boundary))
            else:
                normalized.append(para)
        paragraphs = normalized

    chunks: List[Dict] = []
    cur: List[Dict] = []
    cur_tokens: int = 0
    i = 0

    def emit(c: List[Dict]):
        """把当前段落列表合成一个 chunk"""
        content = "\n\n".join(x["content"] for x in c)
        start = c[0]["start"]
        end = c[-1]["end"]
        # 取最后一段的完整路径作为主 heading_path（回溯依赖保持原行为）
        heading_path = next((x["heading_path"] for x in reversed(c) if x.get("heading_path")), None)
        # 收集本 chunk 覆盖的所有章节路径（合并块中间章节不再丢失）
        sections = _flatten_sections([x["heading_path"] for x in c if x.get("heading_path")])
        return {"content": content, "start": start, "end": end,
                "heading_path": heading_path, "sections": sections}
    
    while i < len(paragraphs):
        p = paragraphs[i]
        p_tokens = _approx_token_len(p["content"]) or 1

        if cur_tokens + p_tokens <= chunk_tokens or not cur:
            cur.append(p)
            cur_tokens += p_tokens
            i += 1
        else:
            chunks.append(emit(cur))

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
        chunks.append(emit(cur))
    
    return chunks


def prepare_for_embedding(chunks: List[Dict]) -> List[Dict]:
    """准备用于 Embedding 的文本（拼接章节标题）

    历史尝试（2026-10-10 A/B，已否决）：曾把合并块 sections 的全部小节短标题拼进前缀，
    20 题实测有 7 题（8/10/13/14/15/16/19）目标块掉出 hybrid top10 候选池——多标题会稀释
    块的主题区分度，得不偿失；且目标题 3/12 在原方案下本就排第 1。故维持只拼主标题。
    """
    out = []
    for c in chunks:
        content = c["content"]
        if c.get("heading_path"):
            embed_text = f"【章节：{c['heading_path']}】\n{content}"
        else:
            embed_text = content
        meta = {"heading_path": c.get("heading_path"), "start": c["start"], "end": c["end"],
                "sections": c.get("sections", [])}
        out.append({"text": embed_text, "meta": meta})
    return out


# ============ 向量化与检索 ============
@retry_on_failure(exceptions=(EmbeddingError,))
def get_embedding(text: str, model: Optional[str] = None) -> List[float]:
    """获取文本的 Embedding 向量
    
    :param text: 文本内容
    :param model: Embedding 模型名称（不指定则从配置读取）
    :return: Embedding 向量
    """
    # 从配置文件获取默认模型
    config = get_config()
    embed_model = model or config.rag.embedding_model
    
    try:
        resp = ollama.embed(model=embed_model, input=text)
        return resp["embeddings"][0]
    except ConnectionError as e:
        # Ollama 服务连接失败
        raise EmbeddingError(
            f"无法连接到 Ollama 服务，请检查：\n"
            f"1. Ollama 是否已启动（运行 'ollama serve'）\n"
            f"2. 服务端口是否正常（默认 11434）",
            context={"model": embed_model, "error": str(e)}
        )
    except KeyError as e:
        # 模型未找到或响应格式错误
        raise EmbeddingError(
            f"Embedding 模型 '{embed_model}' 不可用，请检查：\n"
            f"1. 模型是否已下载（运行 'ollama pull {embed_model}'）\n"
            f"2. 模型名称是否正确",
            context={"model": embed_model, "error": str(e)}
        )
    except Exception as e:
        # 其他未知错误
        raise EmbeddingError(
            f"Embedding 生成失败: {e}",
            context={"model": embed_model}
        )


@retry_on_failure(exceptions=(VectorStoreError,))
def get_qdrant_client(storage_path: Optional[str] = None) -> QdrantClient:
    """获取 Qdrant 客户端（本地文件持久化）
    
    :param storage_path: 存储路径（不指定则从配置读取）
    """
    # 从配置文件获取默认路径
    config = get_config()
    storage_path = storage_path or config.rag.storage_path
    
    try:
        return QdrantClient(path=storage_path)
    except PermissionError as e:
        # 权限错误：无法读写存储目录
        raise VectorStoreError(
            f"无法访问 Qdrant 存储目录，请检查：\n"
            f"1. 目录是否有读写权限\n"
            f"2. 是否被其他进程锁定",
            context={"storage_path": storage_path, "error": str(e)}
        )
    except Exception as e:
        # 其他错误：存储损坏、格式错误等
        raise VectorStoreError(
            f"Qdrant 客户端初始化失败，请检查：\n"
            f"1. 存储目录是否损坏\n"
            f"2. 是否需要重新构建知识库（运行 build_knowledge_base.py）",
            context={"storage_path": storage_path, "error": str(e)}
        )


def build_vector_store(chunks: List[Dict], collection_name: Optional[str] = None, 
                      storage_path: Optional[str] = None, embed_model: Optional[str] = None) -> QdrantClient:
    """构建向量数据库（本地文件持久化）
    
    :param chunks: 文档分块列表
    :param collection_name: 集合名称（不指定则从配置读取）
    :param storage_path: 存储路径（不指定则从配置读取）
    :param embed_model: Embedding 模型名称（不指定则从配置读取）
    :return: Qdrant 客户端
    """
    # 从配置文件获取默认值
    config = get_config()
    collection_name = collection_name or config.rag.collection_name
    storage_path = storage_path or config.rag.storage_path
    
    client = get_qdrant_client(storage_path)
    
    # 如果集合已存在，先删除（重建模式）
    try:
        client.delete_collection(collection_name=collection_name)
        logger.info(f"删除旧集合: {collection_name}")
    except Exception:
        pass
    
    # 创建新集合
    # 维度不再硬编码：先用实际使用的 embedding 模型嵌入一句探测文本，
    # 以返回向量的真实长度建集合（nomic-embed-text=768，bge-m3=1024，换模型无需改代码）
    probe_vec = get_embedding("维度探测", model=embed_model)
    embed_dim = len(probe_vec)
    logger.info(f"Embedding 维度探测: 模型={embed_model or config.rag.embedding_model}，维度={embed_dim}")
    client.create_collection(collection_name=collection_name,
                           vectors_config=VectorParams(size=embed_dim, distance=Distance.COSINE))
    
    points = []
    for idx, item in enumerate(chunks):
        text = item["text"]
        vec = get_embedding(text, model=embed_model)
        meta = item["meta"]
        points.append(PointStruct(id=idx, vector=vec, payload={
            "content": text, "heading_path": meta["heading_path"],
            "start": meta["start"], "end": meta["end"],
            "sections": meta.get("sections", [])}))
    
    client.upsert(collection_name=collection_name, points=points)
    logger.info(f"向量库构建完成，存入 {len(chunks)} 个 chunk，存储路径: {storage_path}")
    return client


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
