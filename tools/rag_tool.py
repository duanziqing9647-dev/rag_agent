"""
RAG 知识库工具
将 RAG 功能封装为 Agent 可调用的工具

封装思路：先初始化知识库-->再封装查询
"""
from typing import List, Dict, Optional
from qdrant_client import QdrantClient
from core.rag_engine import (
    load_document, split_by_headings, chunk_by_tokens,
    prepare_for_embedding, build_vector_store, search_similar
)


class RAGTool:
    """RAG 知识库工具类"""
    
    def __init__(self, knowledge_file: str, chunk_tokens: int = 300, overlap_tokens: int = 50):
        """
        初始化 RAG 工具
        :param knowledge_file: 知识库文件路径
        :param chunk_tokens: 每个 Chunk 的 Token 数
        :param overlap_tokens: Chunk 重叠的 Token 数
        """
        self.knowledge_file = knowledge_file
        self.chunk_tokens = chunk_tokens
        self.overlap_tokens = overlap_tokens
        self.client: Optional[QdrantClient] = None
        self.collection_name = "rag_collection"
        
        # 自动初始化
        self._initialize()
    
    def _initialize(self):
        """加载文档并构建向量库"""
        print(f"🚀 正在初始化 RAG 工具...")
        
        # 加载文档
        text = load_document(self.knowledge_file)
        
        # 分块
        paragraphs = split_by_headings(text)
        chunks = chunk_by_tokens(paragraphs, self.chunk_tokens, self.overlap_tokens)
        prepared = prepare_for_embedding(chunks)
        
        # 构建向量库
        self.client = build_vector_store(prepared, self.collection_name)
        
        print(f"✅ RAG 工具初始化完成")
    
    def query(self, question: str, top_k: int = 3) -> List[Dict]:
        """
        查询知识库
        :param question: 用户问题
        :param top_k: 返回 Top K 个结果
        :return: 检索到的文档片段列表
        """
        if not self.client:
            raise RuntimeError("RAG 工具未初始化")
        
        results = search_similar(self.client, question, top_k, self.collection_name)
        return results
    
    def format_results(self, results: List[Dict]) -> str:
        """
        格式化检索结果为文本
        :param results: 检索结果列表
        :return: 格式化后的文本
        """
        if not results:
            return "知识库中没有找到相关信息"
        
        formatted = []
        for idx, result in enumerate(results, 1):
            heading = result.get("heading_path", "未知章节")
            content = result["content"]
            formatted.append(f"[片段 {idx} - {heading}]\n{content}")
        
        return "\n\n".join(formatted)
