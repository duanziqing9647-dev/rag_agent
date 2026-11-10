"""
RAG 知识库工具（在线推理模式）
从已构建的向量库中检索，不重复索引
"""
import os
from functools import partial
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

        logger.info(f"RAG工具初始化完成（只读模式），存储路径: {storage_path}, 集合: {collection_name}")

    def reset_citations(self) -> None:
        """开始新一轮问答前重置来源编号，保证 [1] 始终指向本轮第一个来源"""
        self._citation_sources = []
        self._citation_index = {}

    def get_citations(self) -> List[Dict]:
        """返回本轮已登记的来源（按编号升序），供展示层打印参考来源"""
        return [dict(item) for item in self._citation_sources]

    def _register_citation(self, doc: str, section: str) -> int:
        """登记来源并返回编号；同一 (文档, 章节) 多次检索命中时复用原编号"""
        key = (doc, section)
        index = self._citation_index.get(key)
        if index is None:
            index = len(self._citation_sources) + 1
            self._citation_index[key] = index
            self._citation_sources.append({"index": index, "doc": doc, "section": section})
        return index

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
                # 合并块覆盖的所有章节路径（供两级命中判断），离线构建的文档才有
                "sections": payload.get("sections", []),
                "start": payload["start"],
                "end": payload["end"],
                # 动态添加的文档带 source_file（离线构建的没有），供答案溯源用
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
            # 溯源：文档名 + 章节路径，LLM 才能可靠地在答案里标注来源
            doc_name, section = _extract_source(heading, result.get("source_file"))
            content = result["content"]
            citation_id = self._register_citation(doc_name, section)
            formatted.append(f"[{citation_id}] 文档: {doc_name} | 章节: {section}\n{content}")

        return "\n\n".join(formatted)
