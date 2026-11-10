"""
RAG 知识库工具（在线推理模式）
从已构建的向量库中检索，不重复索引
"""
import math
import os
import re
from collections import Counter
from functools import partial

import jieba
from typing import List, Dict, Tuple, Optional
from qdrant_client import QdrantClient
from core.rag_engine import get_qdrant_client, get_embedding, DOC_SOURCE_PREFIX
from core.config_manager import get_config
from core.llm_client import create_llm_client
from core.retrievers.vector_retriever import VectorRetriever
from core.retrievers.bm25_retriever import BM25Retriever
from core.retrievers.hybrid_retriever import HybridRetriever
from core.retrievers.llm_reranker import RerankingRetriever
from utils.logger import get_logger
from utils.validators import validate_query
from utils.exceptions import InvalidQueryError, ValidationException, RetrievalError

# 获取日志记录器
logger = get_logger(__name__)

# 后置溯源用的句子切分与旧引用编号清理
_CITATION_MARK_RE = re.compile(r"\[(\d+)\](?!\()|【(\d+)】")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;\n])")
_EN_WORD_RE = re.compile(r"[A-Za-z0-9_]{2,}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")

# 明确失败/无答案的文本不给任何来源，避免把"抱歉"或"没找到"硬配成引用
_NO_ANSWER_MARKERS = (
    "抱歉，我无法在限定步骤内完成任务",
    "知识库中没有找到相关信息",
    "知识库中没有找到相关内容",
    "评估时执行失败",
)


def _text_terms(text: str) -> set:
    """提取中英文词项：英文/数字词 + 中文连续片段的双字组合"""
    terms = set(_EN_WORD_RE.findall(text.lower()))
    for chunk in _CJK_RUN_RE.findall(text):
        terms.update(chunk[i:i + 2] for i in range(len(chunk) - 1))
    return terms


def _has_lexical_overlap(sentence: str, content: str, min_shared: int = 2) -> bool:
    """句子与来源至少共享 min_shared 个词项，过滤明显无关的 embedding 高分句"""
    return len(_text_terms(sentence) & _text_terms(content)) >= min_shared


def _split_fenced_blocks(text: str) -> List[Tuple[bool, str]]:
    """按 ``` 围栏切成 (是否代码块, 文本) 片段，代码块原样保留、不参与溯源匹配"""
    blocks: List[Tuple[bool, str]] = []
    buf: List[str] = []
    in_fence = False
    for line in text.splitlines(keepends=True):
        if line.strip().startswith("```"):
            if in_fence:
                buf.append(line)
                blocks.append((True, "".join(buf)))
                buf = []
                in_fence = False
            else:
                if buf:
                    blocks.append((False, "".join(buf)))
                buf = [line]
                in_fence = True
            continue
        buf.append(line)
    if buf:
        blocks.append((in_fence, "".join(buf)))
    return blocks


def _tokenize(text: str) -> set:
    """jieba 分词后的有效词项（中文词 + 英文/数字词）"""
    tokens = set()
    for token in jieba.lcut(text.lower()):
        token = token.strip()
        if not token or re.fullmatch(r"[\W_]+", token):
            continue
        if len(token) >= 2 or re.fullmatch(r"[a-z0-9_]+", token):
            tokens.add(token)
    return tokens


def _extract_source(heading: str, source_file: str = None) -> Tuple[str, str]:
    """从检索结果中提取 (文档名, 章节路径)

    优先级：
    - heading_path 第一级是"文档来源: xxx"（离线文档）→ 取 xxx，并剥离文档名前缀
      （离线与动态文档现在都带 source_file，不能因为 source_file 存在就跳此前缀，
       否则章节里会混入"文档来源: xxx > "，导致章节命中判断失效）
    - 否则 source_file 存在（动态添加的文档）→ 取文件名 basename（绝对路径不外泄）
    """
    if heading and heading.startswith(DOC_SOURCE_PREFIX):
        parts = heading.split(" > ")
        name = parts[0][len(DOC_SOURCE_PREFIX):].strip()
        section = " > ".join(parts[1:])
        return name, section
    if source_file:
        return os.path.basename(source_file), heading
    return "未知文档", heading


def normalize_results(results: List[Dict]) -> List[Dict]:
    """把检索片段归一化成 metrics 需要的 {"doc", "section"}。

    一个 chunk 可能跨多个文档（token 合并时把上一文档尾部和下一文档头部拼进同一块），
    因此 doc 与 section 必须"成对"从每条完整章节路径里解析，不能只取主路径的 doc：
    sections 里每条路径都自带"文档来源: xxx"前缀，各自解析出各自的 doc。

    输出形态（_is_match 同时兼容标量与列表）：
    - 单文档 chunk：{"doc": "A.md", "section": "章节"}（多章节时 section 为列表，doc 标量广播）
    - 跨文档 chunk：{"doc": ["A.md", "B.md"], "section": ["A的章节", "B的章节"]}（两列表同长、按下标配对）
    """
    out = []
    for r in results:
        heading = r.get("heading_path")
        source_file = r.get("source_file")
        secs = r.get("sections") or []

        # 每条完整章节路径解析成 (doc, section) 配对并去重保序；无 sections 时退化为用主路径
        pairs = [_extract_source(s, source_file) for s in secs if s]
        if not pairs:
            pairs = [_extract_source(heading, source_file)]
        deduped = []
        for pair in pairs:
            if pair not in deduped:
                deduped.append(pair)

        docs = [d for d, _ in deduped]
        sections = [s for _, s in deduped]
        unique_docs = list(dict.fromkeys(docs))

        if len(unique_docs) == 1:
            # 单文档：doc 标量，section 单个标量 / 多个列表
            item = {"doc": unique_docs[0],
                    "section": sections[0] if len(sections) == 1 else sections}
        else:
            # 跨文档：doc 与 section 同为列表，按下标一一配对
            item = {"doc": docs, "section": sections}
        out.append(item)
    return out


class RAGTool:
    """RAG 知识库工具类（只读模式，持有单例 client）"""
    
    def __init__(self, storage_path: Optional[str] = None,
                 collection_name: Optional[str] = None,
                 hybrid_enabled: Optional[bool] = None, hybrid_recall_n: Optional[int] = None,
                 rerank_enabled: Optional[bool] = None, rerank_candidate_n: Optional[int] = None,
                 rerank_max_chunk_chars: Optional[int] = None,
                 rerank_top1_anchor: Optional[bool] = None,
                 embedding_model: Optional[str] = None, filter_footers: bool = False):
        """
        初始化 RAG 工具（只读模式）
        
        Args:
            storage_path: Qdrant 存储路径（离线构建时生成）或特殊路径如":memory:"。
                          None=跟随 config.yaml
            collection_name: 集合名称。None=跟随 config.yaml（换 embedding 模型时
                            必须连同集合一起切，维度不同不能混用）
            hybrid_enabled: 是否启用混合召回（向量+BM25+RRF）。None=跟随 config.yaml（默认）；
                            显式传 True/False 可覆盖配置（测试/特殊场景用）
            hybrid_recall_n: 混合模式每路初召回候选数。None=跟随 config.yaml
            rerank_enabled: 是否在召回后再用 LLM 精排。None=跟随 config.yaml（默认关）
            rerank_candidate_n: 重排前送 LLM 的候选数。None=跟随 config.yaml
            rerank_max_chunk_chars: 每个候选送 LLM 的最大字符数。None=跟随 config.yaml
            rerank_top1_anchor: 是否只采纳重排榜首、其余槽位回填召回原序。None=跟随 config.yaml
            embedding_model: 查询向量化用的 Embedding 模型。None=跟随 config.yaml；
                            A/B 实验时必须与构建该 collection 所用模型一致（维度不同会报错）
        """
        # 未显式指定时，默认从配置读取（业务入口无需逐个传参即跟随开关）
        rag_cfg = get_config().rag
        if hybrid_enabled is None:
            hybrid_enabled = rag_cfg.hybrid_enabled
        if hybrid_recall_n is None:
            hybrid_recall_n = rag_cfg.hybrid_recall_n
        if rerank_enabled is None:
            rerank_enabled = rag_cfg.rerank_enabled
        if rerank_candidate_n is None:
            rerank_candidate_n = rag_cfg.rerank_candidate_n
        if rerank_max_chunk_chars is None:
            rerank_max_chunk_chars = rag_cfg.rerank_max_chunk_chars
        if rerank_top1_anchor is None:
            rerank_top1_anchor = rag_cfg.rerank_top1_anchor
        # storage_path / collection_name 同样"None=跟随配置"：
        # 否则签名里写死的默认值会遮蔽 config.yaml，换模型只切了模型切不了集合
        if storage_path is None:
            storage_path = rag_cfg.storage_path
        if collection_name is None:
            collection_name = rag_cfg.collection_name

        self.storage_path = storage_path
        self.collection_name = collection_name
        
        # 检查存储路径是否存在（跳过特殊路径如":memory:"）
        import os
        if storage_path != ":memory:" and not os.path.exists(storage_path):
            raise FileNotFoundError(
                f"知识库存储路径不存在: {storage_path}\n"
                f"请先运行以下命令构建知识库：\n"
                f"  python build_knowledge_base.py"
            )
        
        # 创建并持有 client 单例
        self.client: QdrantClient = get_qdrant_client(storage_path)

        # 召回器装配（门面只持有统一接口 BaseRetriever，不关心底下是向量还是混合）：
        # 向量召回器始终具备；混合开关打开时再叠加 BM25，若 BM25 建索引失败则降级为纯向量。
        # embedding_model 显式指定时用 partial 绑定（A/B 实验）；否则传原函数，
        # 由 get_embedding 在每次调用时自行从 config 读模型名——线上行为不变
        embedder = partial(get_embedding, model=embedding_model) if embedding_model else get_embedding
        self._vector_retriever = VectorRetriever(self.client, collection_name, embedder)
        self.hybrid_enabled = hybrid_enabled
        if hybrid_enabled:
            try:
                bm25_retriever = BM25Retriever(self.client, collection_name)
                self._retriever = HybridRetriever(self._vector_retriever, bm25_retriever,
                                                  recall_n=hybrid_recall_n)
                logger.info(f"已启用混合召回（向量 + BM25 + RRF），每路初召回 {hybrid_recall_n}")
            except Exception as e:
                logger.warning(f"BM25 索引构建失败，降级为纯向量检索: {e}")
                self._retriever = self._vector_retriever
        else:
            self._retriever = self._vector_retriever

        # 可选第二阶段：在已装配好的召回器（向量/混合）外再套一层 LLM 精排。
        # 重排器初始化失败（如 LLM 密钥缺失）不影响检索，沿用未包装的召回器。
        self.rerank_enabled = rerank_enabled
        if rerank_enabled:
            try:
                llm_cfg = get_config().llm
                # 重排模型按 provider 自适应：
                # - API 模式（openai）：用独立快模型 deepseek-chat，避免推理模型超时
                # - 本地模式（ollama）：直接复用主模型，本地通常只部署一个模型
                rerank_model = rag_cfg.rerank_model if llm_cfg.provider == "openai" else llm_cfg.model
                llm = create_llm_client(
                    provider=llm_cfg.provider,
                    model=rerank_model,
                    api_key=llm_cfg.api_key,
                    base_url=llm_cfg.base_url,
                )
                self._retriever = RerankingRetriever(
                    self._retriever, self.client, collection_name, llm,
                    candidate_n=rerank_candidate_n,
                    max_chunk_chars=rerank_max_chunk_chars, filter_footers=filter_footers,
                    top1_anchor=rerank_top1_anchor,
                )
                logger.info(f"已启用 LLM 重排序（模型: {rerank_model}），候选池 {rerank_candidate_n} 个，"
                            f"每段最多 {rerank_max_chunk_chars} 字，"
                            f"只信榜首={'开' if rerank_top1_anchor else '关'}")
            except Exception as e:
                logger.warning(f"LLM 重排器初始化失败，沿用普通召回: {e}")

        # 引用编号表：同一次问答内同一 (文档, 章节) 复用同一编号，
        # Observation 里的 [n] 与展示层的「参考来源」按同一编号对齐
        self._citation_sources: List[Dict] = []
        self._citation_index: Dict[Tuple[str, str], int] = {}
        # 来源内容向量缓存（按引用编号），避免后置溯源时重复 embedding
        self._citation_vectors: Dict[int, List[float]] = {}

        logger.info(f"RAG工具初始化完成（只读模式），存储路径: {storage_path}, 集合: {collection_name}")

    def reset_citations(self) -> None:
        """开始新一轮问答前重置来源编号，保证 [1] 始终指向本轮第一个来源"""
        self._citation_sources = []
        self._citation_index = {}
        self._citation_vectors = {}

    def get_citations(self) -> List[Dict]:
        """返回本轮已登记的来源（按编号升序），供展示层打印参考来源"""
        return [dict(item) for item in self._citation_sources]

    def _register_citation(self, doc: str, sections: List[str], content: str) -> int:
        """按 chunk 登记来源并返回编号；同一 chunk（同文档 + 同章节集合）多次命中复用编号。

        一个 chunk 覆盖多个章节时只登记一条来源，事件后溯源再按句子在块内挑最贴近的章节；
        否则同一块会被拆成十几条"同内容不同章节"的来源，章节标签与内容对不上。
        """
        key = (doc, tuple(sections))
        index = self._citation_index.get(key)
        if index is None:
            index = len(self._citation_sources) + 1
            self._citation_index[key] = index
            self._citation_sources.append({
                "index": index,
                "doc": doc,
                "section": sections[0] if sections else "",
                "sections": sections,
                "content": content,
            })
        return index

    @staticmethod
    def _pick_section(sentence: str, sections: List[str]) -> str:
        """句内最贴近的章节：按标题词项与句子的重合度选，全不相交时退回主章节"""
        if not sections:
            return ""
        if len(sections) == 1:
            return sections[0]
        sentence_terms = _tokenize(sentence)
        best_section, best_score = sections[0], -1
        for section in sections:
            score = len(_tokenize(section) & sentence_terms)
            if score > best_score:
                best_section, best_score = section, score
        return best_section

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        """余弦相似度（向量已归一化与否都可计算）"""
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def _source_vector(self, source: Dict, max_chars: int = 500) -> Optional[List[float]]:
        """获取（并缓存）来源片段内容的向量"""
        index = source["index"]
        vector = self._citation_vectors.get(index)
        if vector is None:
            try:
                vector = get_embedding(str(source.get("content", ""))[:max_chars])
                self._citation_vectors[index] = vector
            except Exception as e:
                logger.warning(f"后置溯源：来源 [{index}] 向量化失败，跳过: {e}")
                return None
        return vector

    def annotate_answer(self, answer: str, threshold: float = 0.45,
                        margin: float = 0.0,
                        min_chars: int = 8) -> Tuple[str, Dict]:
        """后置溯源：按句子 embedding 相似度把答案句子匹配到本轮来源。

        不依赖 LLM 主动标注：先清掉答案里原有编号，再逐句匹配来源，
        匹配成功就在句末补 [n]；返回标注后的答案与句子级映射。

        :param threshold: 最佳来源相似度阈值，低于该值视为无来源
        :param margin: 最佳与次佳来源的最小分差；0 表示只取 top-1，不做分差限制
        :param min_chars: 过短句子（标点/标题残片）不强行匹配
        :return: (annotated_answer, {"sentences": [...], "total": n, "matched": n})
        """
        cleaned = _CITATION_MARK_RE.sub("", answer)
        # 去掉编号留下的空格，如 "生成 [1]。" → "生成。"
        cleaned = re.sub(r"\s+([。！？!?；;，,])", r"\1", cleaned)
        if any(marker in cleaned for marker in _NO_ANSWER_MARKERS):
            return cleaned, {"sentences": [], "total": 0, "matched": 0}
        sources = self._citation_sources
        if not sources:
            return cleaned, {"sentences": [], "total": 0, "matched": 0}

        source_data = []
        for source in sources:
            vector = self._source_vector(source)
            if vector is not None:
                source_data.append((source, vector,
                                    _tokenize(str(source.get("content", "")))))
        if not source_data:
            return cleaned, {"sentences": [], "total": 0, "matched": 0}

        # 以本轮来源为语料计算 IDF：让"幻觉/成本效益"等区分性词权重更高
        df = Counter()
        for _, _, tokens in source_data:
            df.update(tokens)
        n_sources = len(source_data)
        idf = {term: math.log((n_sources + 1) / (df[term] + 1)) + 1.0
               for term in df}

        parts = []
        records = []
        matched = 0
        total = 0
        for is_fenced, block in _split_fenced_blocks(cleaned):
            if is_fenced:
                # 代码块原样保留，既不匹配来源也不计入句子总数
                parts.append(block)
                continue
            for segment in _SENTENCE_SPLIT_RE.split(block):
                body = segment.rstrip()
                trailing = segment[len(body):]
                plain = body.strip()
                # 只对实质性句子匹配；纯符号、短标题残片保持原样
                if len(plain) < min_chars or not re.search(r"[\w\u4e00-\u9fff]", plain):
                    parts.append(segment)
                    continue
                # "具体来说，RAG 能够：" 这类引导句没有可溯源内容，不计入分母
                if plain.endswith(("：", ":")):
                    parts.append(segment)
                    continue
                total += 1
                try:
                    sentence_vector = get_embedding(plain)
                except Exception as e:
                    logger.warning(f"后置溯源：句子向量化失败，跳过该句: {e}")
                    parts.append(segment)
                    records.append({"sentence": plain, "citation": None, "score": 0.0})
                    continue

                sentence_tokens = _tokenize(plain)
                sentence_idf_total = (sum(idf.get(t, 1.0) for t in sentence_tokens)
                                      or 1.0)
                candidates = []
                for source, vec, tokens in source_data:
                    content = str(source.get("content", ""))
                    if not _has_lexical_overlap(plain, content):
                        continue
                    cosine = self._cosine_similarity(sentence_vector, vec)
                    shared = sentence_tokens & tokens
                    lexical_cov = sum(idf.get(t, 1.0) for t in shared) / sentence_idf_total
                    # embedding 语义 + IDF 词项覆盖，避免大纲句被泛化文本抢走
                    combined = 0.6 * cosine + 0.4 * lexical_cov
                    candidates.append((combined, cosine, source))
                if not candidates:
                    parts.append(segment)
                    records.append({"sentence": plain, "citation": None, "score": 0.0})
                    continue
                candidates.sort(key=lambda item: item[0], reverse=True)
                best_score, best_cosine, best_source = candidates[0]
                second_score = candidates[1][0] if len(candidates) > 1 else -1.0
                if (best_score >= threshold
                        and (second_score < 0 or best_score - second_score >= margin)):
                    section = self._pick_section(plain, best_source.get("sections", []))
                    parts.append(f"{body}[{best_source['index']}]{trailing}")
                    matched += 1
                    records.append({"sentence": plain, "citation": best_source["index"],
                                    "section": section,
                                    "doc": best_source["doc"],
                                    "score": round(best_score, 4),
                                    "cosine": round(best_cosine, 4)})
                else:
                    parts.append(segment)
                    records.append({"sentence": plain, "citation": None,
                                    "score": round(best_score, 4),
                                    "cosine": round(best_cosine, 4)})

        return "".join(parts), {"sentences": records, "total": total, "matched": matched}

    def query(self, question: str, top_k: int = 3) -> List[Dict]:
        """
        查询知识库
        
        Args:
            question: 用户问题
            top_k: 返回 Top K 个结果
        
        Returns:
            检索到的文档片段列表
            
        Raises:
            InvalidQueryError: 查询输入验证失败
            ValidationException: top_k 参数验证失败
        """
        # 1. 验证查询输入
        question = validate_query(question)
        logger.debug(f"查询验证通过: {question[:50]}...")
        
        # 2. 验证 top_k 参数
        if not isinstance(top_k, int) or top_k < 1 or top_k > 100:
            raise ValidationException(
                f"top_k必须是1-100的整数,当前值: {top_k}"
            )
        
        # 3. 召回：门面只向召回器要"排好序的 chunk id"，不关心底下是向量还是混合。
        #    混合模式下 BM25 若失败，由 HybridRetriever 内部自行退化为纯向量。
        ids = self._retriever.retrieve(question, top_k)

        if not ids:
            return []

        # 4. 按召回 id 的顺序回 Qdrant 取 payload（retrieve 返回顺序不保证，需手动按 ids 重排）
        try:
            records = self.client.retrieve(
                collection_name=self.collection_name,
                ids=list(ids),
                with_payload=True,
                with_vectors=False,
            )
        except Exception as e:
            raise RetrievalError(
                f"知识库取数失败，请检查知识库是否损坏 / 是否需要重新构建。\n"
                f"原始错误: {e}"
            )

        by_id = {record.id: record for record in records}
        results = []
        for chunk_id in ids:
            record = by_id.get(chunk_id)
            if record is None or not record.payload:
                continue
            payload = record.payload
            results.append({
                "content": payload["content"],
                "heading_path": payload["heading_path"],
                # 合并块覆盖的所有章节路径（供两级命中判断与逐章节溯源）
                "sections": payload.get("sections", []),
                "start": payload["start"],
                "end": payload["end"],
                # 文档绝对路径，供删除与动态文档来源解析
                "source_file": payload.get("source_file")
            })
        return results
    
    def format_results(self, results: List[Dict]) -> str:
        """
        格式化检索结果为文本
        
        Args:
            results: 检索结果列表
        
        Returns:
            格式化后的文本
        """
        if not results:
            return "知识库中没有找到相关信息"
        
        formatted = []
        for result in results:
            heading = result.get("heading_path", "未知章节")
            source_file = result.get("source_file")
            # 一个 chunk 可能覆盖多个章节：sections 逐条解析成 (文档, 章节) 并逐个登记编号；
            # 旧数据没有 sections 时回退到主 heading_path，行为与之前一致
            secs = result.get("sections") or []
            pairs = [_extract_source(s, source_file) for s in secs if s]
            if not pairs:
                pairs = [_extract_source(heading, source_file)]
            deduped = []
            for pair in pairs:
                if pair not in deduped:
                    deduped.append(pair)

            content = result["content"]
            # 编号只用于内部溯源与 CLI 展示，不发给 LLM：
            # 避免模型照抄/自造编号，也省掉 Prompt 里的引用规则和额外输出 token。
            # 一个 chunk 只登记一条来源（带全部章节），章节细粒度留给后置溯源按句挑选
            docs = list(dict.fromkeys(doc for doc, _ in deduped))
            self._register_citation(" / ".join(docs), [s for _, s in deduped], content)
            header_lines = [f"文档: {doc} | 章节: {section}"
                            for doc, section in deduped]
            if len(header_lines) > 1:
                header_lines.append("（以上来源同属下面这一段内容）")
            formatted.append("\n".join(header_lines) + f"\n{content}")

        return "\n\n".join(formatted)
