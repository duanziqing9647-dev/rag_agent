#!/usr/bin/env python3
"""
构建/同步知识库脚本（离线文档增量同步）

逐个对比 data/docs/ 下 md 文件的内容哈希，只重建新增或变化的文件；
集合不删除，动态添加的文档也不受影响。

首次运行会自动清理旧版"多文件合并构建"留下的无 source_file 遗留点。
"""
from pathlib import Path
from typing import Optional

from core.rag_engine import ensure_collection
from core.document_manager import DocumentManager
from core.config_manager import get_config
from utils.logger import get_logger

# 获取日志记录器
logger = get_logger(__name__)


def sync_knowledge_base(docs_dir: str, storage_path: str, collection_name: str,
                        embed_model: Optional[str] = None, force: bool = False) -> dict:
    """确保集合存在，并把离线文档目录增量同步进知识库

    :param docs_dir: 离线文档目录（逐文件处理）
    :param storage_path: Qdrant 存储路径
    :param collection_name: 集合名称
    :param embed_model: Embedding 模型（None=跟随配置）
    :param force: True=忽略哈希与分块配置，强制重建目录内所有离线文档
    :return: 同步统计
    """
    ensure_collection(storage_path=storage_path, collection_name=collection_name,
                      embed_model=embed_model)
    manager = DocumentManager(storage_path=storage_path, collection_name=collection_name)
    return manager.sync_directory(docs_dir, force=force, embed_model=embed_model)


def main():
    """主函数"""
    import argparse
    # 默认值取 config.yaml，不带参数运行时行为与以前一致
    cfg = get_config().rag
    parser = argparse.ArgumentParser(
        description="增量同步离线文档到知识库（不删除集合，不影响动态添加的文档）")
    parser.add_argument("--collection", default=cfg.collection_name,
                        help=f"Qdrant 集合名（默认 {cfg.collection_name}）")
    parser.add_argument("--embed-model", default=cfg.embedding_model,
                        help=f"Embedding 模型名（默认 {cfg.embedding_model}）。"
                             f"换模型必须同时换 --collection，向量维度不同不能混用")
    parser.add_argument("--force", action="store_true",
                        help="忽略内容哈希与分块配置，强制重建目录内所有离线文档")
    args = parser.parse_args()

    script_dir = Path(__file__).parent
    docs_dir = script_dir / "data" / "docs"
    storage_path = script_dir / "qdrant_storage"

    logger.info("启动知识库增量同步")
    print("="*80)
    print("知识库增量同步 - Agent RAG 系统")
    print("="*80)
    print(f"\n📂 文档目录: {docs_dir}")
    print(f"💾 向量存储: {storage_path}")
    print(f"📦 集合名称: {args.collection}")
    print(f"🧮 Embedding 模型: {args.embed_model}")
    print(f"🔁 强制重建: {'是' if args.force else '否'}\n")

    try:
        stats = sync_knowledge_base(
            docs_dir=str(docs_dir),
            storage_path=str(storage_path),
            collection_name=args.collection,
            embed_model=args.embed_model,
            force=args.force,
        )
        print("\n" + "="*80)
        print(f"📦 同步完成：文件 {stats['files']} 个 | 新增 {stats['added']} | "
              f"更新 {stats['updated']} | 跳过 {stats['skipped']} | "
              f"移除 {stats['removed']} | 写入 {stats['chunks']} 个 chunk")
        print("="*80)
        print("\n💡 运行 'python main.py' 启动 Agent 系统")

    except Exception as e:
        logger.error(f"同步失败: {e}", exc_info=True)
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
