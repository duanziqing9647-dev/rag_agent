import os
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
import ollama
from markitdown import MarkItDown
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from typing import List, Dict




# 全局复用实例，不要每次调用新建，和教程源码思路对齐
_md_instance = None

def _get_markitdown_instance():
    global _md_instance
    if _md_instance is None:
        _md_instance = MarkItDown()
    return _md_instance

def file_to_markitdown(file_path: str):
    if not os.path.exists(file_path):
        return ""

    try:
        md = _get_markitdown_instance()
        result = md.convert(file_path)
        return result.text_content or ""
    except Exception as e:
        # 转换失败，降级：直接以文本方式读取文件兜底
        print(f"[警告] markitdown转换失败，降级读取原始文本, error:{e}")
        try:
            with open(file_path,"r",encoding="utf-8") as f:
                return f.read()
        except:
            return ""

#封装一层“加载文档“，给外层接口，以便以后不用转markdown时在不用这个操作即可，而不用改file_to_markitdown的代码
def load_doc(file_path):
    print(f"正在加载文件：{file_path}")
    return file_to_markitdown(file_path)

#文档分块
def split_text(text: str, chunk_size: int = 150, overlap: int = 30) -> List[str]:
    """
    原生实现文本切分
    :param text: 原始长文本
    :param chunk_size: 每个块最大字符数
    :param overlap: 块与块之间重叠字符数，防止语义切断
    :return: 返回切好的文本块列表
    """
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end:]
        chunks.append(chunk)
        start = start + chunk_size - overlap
    return chunks

#优化：文档分块————>按标题分
def _split_paragraphs_with_headings(text: str) -> List[Dict]:
    """根据标题层次分割段落，保持语义完整性"""
    lines = text.splitlines()   # 把整个md文本按换行切割成一行一行列表
    heading_stack: List[str] = [] # 标题栈，保存当前生效的标题层级，例如 ["RAG","RAG流程"]
    paragraphs: List[Dict] = []   # 返回结果，存放所有段落字典
    buf: List[str] = []           # 缓冲区：攒普通正文行，还没打包成段落
    char_pos = 0                  # 字符全局偏移计数器，记录当前行在原始文本中字符位置

    def flush_buf(end_pos: int):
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

    #=====循环遍历每一行=======
    for raw in lines:
        if raw.strip().startswith('#'):
            #遇到标题

            #先把buf的内容提交到列表字典去
            flush_buf(char_pos)

            #计算标题level：# → level1；##→level2；###→level3
            level = len(raw) - len(raw.lstrip('#')) #lstrip(),去掉字符串左边的指定字符
            title = raw.lstrip('#').strip() # 去掉#号，拿到标题文字

            if level <= 0:
                level = 1
             # ✨栈核心逻辑：
            # 如果新标题层级 ≤ 当前栈长度：把栈裁剪到 level‑1，弹出上层旧标题
            if level <= len(heading_stack):
                #把标题栈里的层级变为当前层级小一层
                heading_stack = heading_stack[:level-1]
                heading_stack.append(title)

            # 更新字符偏移，+1代表换行符
            char_pos += len(raw) + 1
            continue # 标题行处理完毕，进入下一行循环

         # -----不是标题行：普通正文或者空行-----
        if raw.strip() == "":
            # 遇到空行：认为段落结束，flush缓冲区，清空buf
            flush_buf(char_pos)
            buf = []
        else:
            # 普通正文行，加入缓冲区累积
            buf.append(raw)
            char_pos += len(raw) + 1

    # 循环结束！把缓冲区剩余内容刷入段落
    flush_buf(char_pos)
    
    # 边界兜底：如果全文没有任何标题，返回一整个完整段落
    if not paragraphs:
        paragraphs = [{"content": text, "heading_path": None, "start": 0, "end": len(text)}]
    return paragraphs

#计算token前置工具
def _approx_token_len(text: str) -> int:
    """近似估计Token长度，支持中英文混合"""
    # CJK字符按1 token计算
    cjk = sum(1 for ch in text if _is_cjk(ch))
    # 其他字符按空白分词计算
    non_cjk_tokens = len([t for t in text.split() if t])
    return cjk + non_cjk_tokens

def _is_cjk(ch: str) -> bool:
    """判断是否为CJK字符"""
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF or  # CJK统一汉字
        0x3400 <= code <= 0x4DBF or  # CJK扩展A
        0x20000 <= code <= 0x2A6DF or # CJK扩展B
        0x2A700 <= code <= 0x2B73F or # CJK扩展C
        0x2B740 <= code <= 0x2B81F or # CJK扩展D
        0x2B820 <= code <= 0x2CEAF or # CJK扩展E
        0xF900 <= code <= 0xFAFF      # CJK兼容汉字
    )

#优化1：文档分块第二部分
#结合标题分块+用token分块
def _chunk_paragraphs(paragraphs: List[Dict], chunk_tokens: int, overlap_tokens: int) -> List[Dict]:
    chunks: List[Dict] = []
    cur: List[Dict] = [] #当前缓冲区：存放待合并的段落dict
    cur_tokens: int = 0  #缓冲区累计token
    i = 0
    
    while i < len(paragraphs):
        p = paragraphs[i]
        p_tokens = _approx_token_len(p["content"]) or 1

        # 还没超限：把段落加入缓冲区，i往前走
        if cur_tokens + p_tokens <= chunk_tokens or not cur:
            cur.append(p)
            cur_tokens += p_tokens
            i += 1

        else:
            # =========缓冲区满了，生成一个chunk=========
            content = "\n\n".join(x["content"] for x in cur)
            start = cur[0]["start"]
            end = cur[-1]["end"]
            # 从后往前找最近一个有效的heading_path，作为这个chunk的章节来源
            heading_path = next((x["heading_path"] for x in reversed(cur) if x.get("heading_path")), None)         

            chunks.append({
                "content": content,
                "start": start,
                "end": end,
                "heading_path": heading_path
            })

            # =========处理overlap重叠：倒着拿段落保留到下一轮缓冲区=========
            if overlap_tokens > 0 and cur:
                kept: List[Dict] = []
                kept_tokens: int = 0
                for x in reversed(cur):
                    t = _approx_token_len(x["content"]) or 1
                    if kept_tokens + t > overlap_tokens:
                        break
                    kept_tokens += t
                    kept.append(x)
                #最为下一轮cur的起始
                cur = list(reversed(kept))
                cur_tokens = kept_tokens

            else:
                cur = []
                cur_tokens = 0
            # 注意：i不 +=1！p这个段落还没处理，下一轮循环继续
    # 处理最后一个分块,在循环中最后一个分块还没有超过token，就没有触发保存，这里单独进行保存一下
    if cur:
        content = "\n\n".join(x["content"] for x in cur)
        start = cur[0]["start"]
        end = cur[-1]["end"]
        heading_path = next((x["heading_path"] for x in reversed(cur) if x.get("heading_path")), None)
        chunks.append({
            "content": content,
            "start": start,
            "end": end,
            "heading_path": heading_path,
        })
    return chunks



#存入向量模块
EMBED_MODEL = "nomic-embed-text"

#胶水层
def prepare_chunks_for_index(chunks: List[Dict]) -> List[Dict]:
    """
    输入：_chunk_paragraphs输出的chunk字典列表
    输出：字典列表，每个元素 {"text":"用于embedding的文本", "meta":元数据字典}
    """
    out = []
    for c in chunks:
        original_content = c["content"]
        # 向量化文本：把章节标题拼进去，提升检索
        if c.get("heading_path"):
            embed_text = f"【章节：{c['heading_path']}】\n{original_content}"
        else:
            embed_text = original_content

        meta_data = {
            "heading_path": c.get("heading_path"),
            "start": c["start"],
            "end": c["end"]
        }
        out.append({
            "text": embed_text,
            "meta": meta_data
        })
    return out
        
#调用 ollama 拿 embedding 向量
def get_embedding(text):
    resp = ollama.embed(model=EMBED_MODEL, input=text)
    # 返回是embeddings数组，取第0个
    return resp["embeddings"][0]
def build_qdrant_memory_store(chunks: List[Dict], collection_name="rag_demo"):
    """内存模式Qdrant，程序退出数据消失，适合学习"""
    # 创建内存向量库，程序关闭数据就没
    client = QdrantClient(location=":memory:")

    #创建向量集合
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=768, distance=Distance.COSINE)
    )

    #存入向量库
    points = []
    for idx, item in enumerate(chunks):
        chunk_text = item["text"]
        vec = get_embedding(chunk_text)
        meta = item["meta"]
        # 新版 qdrant-client 本地模式要求 PointStruct 对象，传 dict 会报错
        points.append(PointStruct(
            id=idx,
            vector=vec,
            payload={
                "content": chunk_text,
                "heading_path": meta["heading_path"],
                "start": meta["start"],
                "end": meta["end"]
            }
        ))
    client.upsert(collection_name=collection_name, points=points)
    print(f"✅向量库构建完成，存入 {len(chunks)} 个chunk")
    return client

def search_topk(client: QdrantClient, query: str, top_k=3, collection_name="rag_demo"):
    """用户问题向量化，检索最相似chunk"""
    query_vec = get_embedding(query)
    # 新版 qdrant-client 用 query_points 替代了 search
    hits = client.query_points(
        collection_name=collection_name,
        query=query_vec,
        limit=top_k
    ).points
    result_list = []
    for hit in hits:
        payload = hit.payload
        result_list.append({
            "content": payload["content"],
            "heading_path": payload["heading_path"],
            "start": payload["start"],
            "end": payload["end"] 
        })
    return result_list

#调用llm生成
LLM_MODEL = "deepseek-r1:7b"

#组装prompt
def build_rag_prompt(query: str, chunks: List[str]):
    """
    【第4课核心：prompt组装】
    把检索回来的上下文片段 + 用户问题，拼接成给大模型的提示词
    """
    context_text = "\n\n".join(chunks)
    prompt = f"""
    你是一个知识问答助手，下面是一些相关的上下文信息，请根据这些信息回答用户的问题。
    如果上下文中没有相关信息，请直接回答“抱歉，知识库中没有找到答案”，不要编造答案。
    
    上下文信息:
    {context_text}
    
    用户问题:
    {query}
    
    请给出简明扼要的回答:
    """
    return prompt

#调用ollama生成回答
def llm_generate(prompt: str):
    resp = ollama.generate(model=LLM_MODEL, prompt=prompt, stream=False)
    return resp["response"]

if __name__ == "__main__":
    #1. 加载文档
    text = load_doc("./knowledge.txt")
    print("文档加载完成")

    if not text.strip():
        print("文档内容为空，请检查文件路径")
        exit(1)

    #2. 文档分块
    chunks = split_text(text)

    #3. 创建向量库
    client = build_qdrant_memory_store(chunks)
    print("向量库创建完成，开始RAG问答演示")

    while True:
        query = input("请输入问题：")
        if not query.strip():
            continue
        if query.strip().lower() in ["exit", "quit"]:
            print("退出RAG问答演示")
            break
        result_chunks = search_topk(client, query)
        prompt = build_rag_prompt(query, result_chunks)
        answer = llm_generate(prompt)
        print(f"回答: {answer}")

