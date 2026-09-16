"""
RAG 知识库工具（在线推理模式）
从已构建的向量库中检索，不重复索引
"""
import os
from typing import List, Dict, Tuple
from qdrant_client import QdrantClient
from core.rag_engine import get_qdrant_client, get_embedding, DOC_SOURCE_PREFIX
from utils.logger import get_logger
from utils.validators import validate_query
from utils.exceptions import InvalidQueryError, ValidationException, RetrievalError

# 获取日志记录器
logger = get_logger(__name__)


def _extract_source(heading: str, source_file: str = None) -> Tuple[str, str]:
    """从检索结果中提取 (文档名, 章节路径)

    两条路径：
    - source_file 存在（动态添加的文档）→ 取文件名的 basename（绝对路径不外泄）
    - heading_path 第一级是"文档来源: xxx"（离线构建的文档）→ 取 xxx
    """
    if source_file:
        return os.path.basename(source_file), heading
    if heading.startswith(DOC_SOURCE_PREFIX):
        parts = heading.split(" > ")
        name = parts[0][len(DOC_SOURCE_PREFIX):]
        section = " > ".join(parts[1:])
        return name, section
    return "未知文档", heading


class RAGTool:
    """RAG 知识库工具类（只读模式，持有单例 client）"""
    
    def __init__(self, storage_path: str = "./qdrant_storage", collection_name: str = "rag_collection"):
        """
        初始化 RAG 工具（只读模式）
        
        Args:
            storage_path: Qdrant 存储路径（离线构建时生成）或特殊路径如":memory:"
            collection_name: 集合名称
        """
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
        
        logger.info(f"RAG工具初始化完成（只读模式），存储路径: {storage_path}, 集合: {collection_name}")
    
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
        
        # 3. 获取查询向量
        query_vec = get_embedding(question)
        
        try:
            # 使用已持有的 client，避免重复创建
            hits = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vec,
                limit=top_k
            ).points
        except ValueError as e:
            # 向量维度不匹配或集合不存在
            if "not found" in str(e).lower() or "does not exist" in str(e).lower():
                raise RetrievalError(
                    f"知识库集合 '{self.collection_name}' 不存在，请检查：\n"
                    f"1. 是否已运行 build_knowledge_base.py 构建知识库\n"
                    f"2. 集合名称是否正确\n"
                    f"原始错误: {e}"
                )
            elif "dimension" in str(e).lower():
                raise RetrievalError(
                    f"查询向量维度与知识库不匹配，请检查：\n"
                    f"1. Embedding 模型是否更改\n"
                    f"2. 是否需要重新构建知识库\n"
                    f"原始错误: {e}"
                )
            else:
                raise RetrievalError(f"向量查询失败: {e}")
        except Exception as e:
            # 其他查询错误
            raise RetrievalError(
                f"知识库查询失败，请检查：\n"
                f"1. 知识库是否损坏\n"
                f"2. 是否需要重新构建\n"
                f"原始错误: {e}"
            )
        
        results = []
        for hit in hits:
            payload = hit.payload
            results.append({
                "content": payload["content"],
                "heading_path": payload["heading_path"],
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
        for idx, result in enumerate(results, 1):
            heading = result.get("heading_path", "未知章节")
            # 溯源：文档名 + 章节路径，LLM 才能可靠地在答案里标注来源
            doc_name, section = _extract_source(heading, result.get("source_file"))
            content = result["content"]
            formatted.append(f"[片段 {idx} - 文档: {doc_name} | 章节: {section}]\n{content}")

        return "\n\n".join(formatted)
