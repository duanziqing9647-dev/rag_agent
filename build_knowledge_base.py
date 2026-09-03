#!/usr/bin/env python3
"""
构建知识库脚本
将 data/docs/ 下的 markdown 文档合并成 knowledge.txt
"""
import os
from pathlib import Path


def build_knowledge_base(docs_dir: str, output_file: str):
    """
    读取所有 markdown 文档，合并成一个知识库文件
    
    Args:
        docs_dir: 文档目录路径
        output_file: 输出文件路径
    """

    # 把传入的字符串路径 docs_dir 转换成 Path 对象。 后续可以用 Path 对象的方法来操作路径
    docs_path = Path(docs_dir)

    
    if not docs_path.exists():
        print(f"❌ 错误：文档目录不存在: {docs_dir}")
        return
    
    # 获取所有 .md 文件，按文件名排序
    md_files = sorted(docs_path.glob("*.md")) # .glob("*.md") - 查找所有 .md 文件
    
    if not md_files:
        print(f"❌ 错误：在 {docs_dir} 中没有找到 .md 文件")
        return
    
    print(f"📚 找到 {len(md_files)} 个文档文件:")
    for f in md_files:
        print(f"   - {f.name}")
    
    # 合并所有文档内容
    knowledge_content = []
    
    for md_file in md_files:
        print(f"📖 读取: {md_file.name}")
        
        try:
            with open(md_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 添加文档分隔标记和元数据
            knowledge_content.append(f"# 文档来源: {md_file.name}")
            knowledge_content.append(content)
            knowledge_content.append("\n" + "="*80 + "\n")
            
        except Exception as e:
            print(f"⚠️  警告：读取 {md_file.name} 失败: {e}")
            continue
    
    # 写入输出文件
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("\n\n".join(knowledge_content))
        
        print(f"\n✅ 知识库构建成功!")
        print(f"📁 输出文件: {output_file}")
        print(f"📊 文件大小: {output_path.stat().st_size / 1024:.1f} KB")
        
    except Exception as e:
        print(f"\n❌ 错误：写入文件失败: {e}")


def main():
    """主函数"""
    # 获取项目根目录
    script_dir = Path(__file__).parent # __file__ - Python 的内置变量，表示当前脚本的绝对路径     Path(__file__).parent - 获取脚本所在的目录
    docs_dir = script_dir / "data" / "docs" # 拼接路径

    output_file = script_dir / "data" / "knowledge.txt"
    
    print("="*80)
    print("构建知识库 - Agent RAG 系统")
    print("="*80)
    print(f"\n📂 文档目录: {docs_dir}")
    print(f"📄 输出文件: {output_file}\n")
    
    build_knowledge_base(str(docs_dir), str(output_file))
    
    print("\n" + "="*80)
    print("💡 提示：现在可以运行 'python main.py' 来启动 Agent 系统")
    print("="*80)


if __name__ == "__main__":
    main()
