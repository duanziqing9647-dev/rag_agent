#!/usr/bin/env python3
"""
构建知识库脚本（离线索引）
将 data/docs/ 下的文档合并、切片、向量化，持久化到 Qdrant
"""
import os
from pathlib import Path
from core.rag_engine import (
    load_document, split_by_headings, chunk_by_tokens,
    prepare_for_embedding, build_vector_store
)
from utils.logger import get_logger

# 获取日志记录器
logger = get_logger(__name__)


def merge_markdown_docs(docs_dir: str, output_file: str) -> str:
    """
    合并所有 markdown 文档为单个文件
    
    Args:
        docs_dir: 文档目录路径
        output_file: 输出文件路径
    
    Returns:
        合并后的文本内容
    """
    docs_path = Path(docs_dir)  # 把传入的字符串路径 docs_dir 转换成 Path 对象。 后续可以用 Path 对象的方法来操作路径
    
    if not docs_path.exists():
        logger.error(f"文档目录不存在: {docs_dir}")
        raise FileNotFoundError(f"文档目录不存在: {docs_dir}")
    
    # 获取所有 .md 文件，按文件名排序
    md_files = sorted(docs_path.glob("*.md")) # .glob("*.md") - 查找所有 .md 文件
    
    if not md_files:
        logger.error(f"在 {docs_dir} 中没有找到 .md 文件")
        raise FileNotFoundError(f"在 {docs_dir} 中没有找到 .md 文件")
    
    logger.info(f"找到 {len(md_files)} 个文档文件")
    for f in md_files:
        logger.debug(f"文档文件: {f.name}")
    
    # 合并所有文档内容
    knowledge_content = []
    
    for md_file in md_files:
        logger.info(f"读取文档: {md_file.name}")
        
        try:
            with open(md_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 添加文档分隔标记和元数据
            knowledge_content.append(f"# 文档来源: {md_file.name}")
            knowledge_content.append(content)
            knowledge_content.append("\n" + "="*80 + "\n")
            
        except Exception as e:
            logger.warning(f"读取 {md_file.name} 失败: {e}")
            continue
    
    # 写入输出文件
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    merged_text = "\n\n".join(knowledge_content)
    
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(merged_text)
        
        file_size_kb = output_path.stat().st_size / 1024
        logger.info(f"文档合并成功: {output_file}, 大小: {file_size_kb:.1f}KB")
        print(f"\n✅ 合并完成: {output_file} ({file_size_kb:.1f} KB)")
        
    except Exception as e:
        logger.error(f"写入文件失败: {e}")
        raise RuntimeError(f"写入文件失败: {e}")
    
    return merged_text


def build_vector_index(
    knowledge_file: str,
    storage_path: str = "./qdrant_storage",
    collection_name: str = "rag_collection",
    chunk_tokens: int = 300,
    overlap_tokens: int = 50
):
    """
    构建向量索引（离线）
    
    Args:
        knowledge_file: 知识库文件路径
        storage_path: Qdrant 存储路径
        collection_name: 集合名称
        chunk_tokens: 每个 Chunk 的 Token 数
        overlap_tokens: Chunk 重叠的 Token 数
    """
    logger.info("开始构建向量索引")
    print(f"\n{'='*80}")
    print("向量化索引构建")
    print(f"{'='*80}\n")
    
    # 1. 加载文档
    logger.info(f"加载文档: {knowledge_file}")
    text = load_document(knowledge_file)
    logger.debug(f"文档长度: {len(text)} 字符")
    
    # 2. 分块
    logger.info(f"文档分块 (chunk_tokens={chunk_tokens}, overlap={overlap_tokens})")
    paragraphs = split_by_headings(text)
    logger.debug(f"段落数: {len(paragraphs)}")
    
    chunks = chunk_by_tokens(paragraphs, chunk_tokens, overlap_tokens)
    logger.info(f"分块完成，Chunk数: {len(chunks)}")
    
    # 3. 准备 Embedding
    logger.info("准备 Embedding 数据")
    prepared = prepare_for_embedding(chunks)
    
    # 4. 构建向量库（持久化）
    logger.info(f"构建向量库: storage_path={storage_path}, collection_name={collection_name}")
    
    client = build_vector_store(
        prepared,
        collection_name=collection_name,
        storage_path=storage_path
    )
    
    logger.info("向量索引构建完成")
    print(f"\n{'='*80}")
    print("✅ 离线索引构建完成！")
    print(f"{'='*80}")


def main():
    """主函数"""
    script_dir = Path(__file__).parent
    docs_dir = script_dir / "data" / "docs"
    knowledge_file = script_dir / "data" / "knowledge.txt"
    storage_path = script_dir / "qdrant_storage"
    
    logger.info("启动知识库离线构建")
    print("="*80)
    print("知识库离线构建 - Agent RAG 系统")
    print("="*80)
    print(f"\n📂 文档目录: {docs_dir}")
    print(f"📄 合并文件: {knowledge_file}")
    print(f"💾 向量存储: {storage_path}\n")
    
    try:
        # 步骤 1：合并文档
        logger.info("步骤1: 合并markdown文档")
        merge_markdown_docs(str(docs_dir), str(knowledge_file))
        
        # 步骤 2：构建向量索引
        logger.info("步骤2: 构建向量索引")
        build_vector_index(
            knowledge_file=str(knowledge_file),
            storage_path=str(storage_path),
            collection_name="rag_collection",
            chunk_tokens=300,
            overlap_tokens=50
        )
        
        logger.info("知识库构建完成")
        print("\n" + "="*80)
        print("💡 运行 'python main.py' 启动 Agent 系统")
        print("="*80)
        
    except Exception as e:
        logger.error(f"构建失败: {e}", exc_info=True)
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
