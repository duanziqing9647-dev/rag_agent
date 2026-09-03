"""
RAG 知识库工具（在线推理模式）
从已构建的向量库中检索，不重复索引
"""
from typing import List, Dict
from qdrant_client import QdrantClient
from core.rag_engine import get_qdrant_client, get_embedding


class RAGTool:
    """RAG 知识库工具类（只读模式，持有单例 client）"""
    
    def __init__(self, storage_path: str = "./qdrant_storage", collection_name: str = "rag_collection"):
        """
        初始化 RAG 工具（只读模式）
        
        Args:
            storage_path: Qdrant 存储路径（离线构建时生成）
            collection_name: 集合名称
        """
        self.storage_path = storage_path
        self.collection_name = collection_name
        
        # 创建并持有 client 单例
        self.client: QdrantClient = get_qdrant_client(storage_path)
        
        print(f"✅ RAG 工具初始化完成（只读模式）")
        print(f"   存储路径: {storage_path}")
        print(f"   集合名称: {collection_name}")
    
    def query(self, question: str, top_k: int = 3) -> List[Dict]:
        """
        查询知识库
        
        Args:
            question: 用户问题
            top_k: 返回 Top K 个结果
        
        Returns:
            检索到的文档片段列表
        """
        # 使用已持有的 client，避免重复创建
        query_vec = get_embedding(question)
        hits = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            limit=top_k
        ).points
        
        results = []
        for hit in hits:
            payload = hit.payload
            results.append({
                "content": payload["content"],
                "heading_path": payload["heading_path"],
                "start": payload["start"],
                "end": payload["end"]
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
        for idx, result in enumerate(results, 1):
            heading = result.get("heading_path", "未知章节")
            content = result["content"]
            formatted.append(f"[片段 {idx} - {heading}]\n{content}")
        
        return "\n\n".join(formatted)
