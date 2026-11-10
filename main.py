"""
Agent RAG 系统入口
整合 RAG 和 ReAct Agent
"""
import os
import time
from dotenv import load_dotenv
from core.config_manager import get_config
from core.llm_client import create_llm_client
from agent.tool_executor import ToolExecutor
from agent.react_agent import ReActAgent
from tools.rag_tool import RAGTool
from utils.logger import get_logger
from utils.exceptions import AgentRAGException, InvalidQueryError, ValidationException
from core.document_manager import DocumentManager
from core.context_manager import SlidingWindowContext
from core.query_processor import QueryProcessor
from core.long_term_memory import LongTermMemory

# 获取日志记录器
logger = get_logger(__name__)


def main():
    # 加载环境变量
    load_dotenv()

    # 加载配置
    try:
        config = get_config()
    except (FileNotFoundError, ValueError) as e:
        logger.error(f"配置加载失败: {e}")
        print(f"\n❌ 配置加载失败: {e}")
        print("💡 请检查 config/config.yaml 和 .env 文件")
        return

    # 记忆对象放菜单层：跨"退出聊天"存活（聊天退出只结束 run_chat，此对象不销毁），
    # 程序关闭才消失。将来换磁盘持久化策略，这里只改实现类名
    context_manager = SlidingWindowContext(window_size=config.context.window_size)

    # 主菜单：文档管理与聊天分离
    # 放在聊天初始化之前的原因：RAGTool 持有向量库独占锁，初始化后无法再操作文档
    while True:
        print(f"\n{'='*60}")
        print("📋 Agent RAG 系统")
        print("  1. 添加文档到知识库")
        print("  2. 管理已添加文档（查看 / 更新 / 移除）")
        print("  3. 进入聊天")
        print("  4. 退出")
        print(f"{'='*60}")
        try:
            choice = input("请选择 (1/2/3/4): ").strip()
        # 处理 Ctrl+C 中断
        except KeyboardInterrupt:
            print("\n👋 再见!")
            break

        if choice == "1":
            add_document_interactive()

        elif choice == "2":
            manage_documents_interactive()

        elif choice == "3":
            run_chat(config, context_manager)

        elif choice == "4":
            print("👋 再见!")
            break

        else:
            print("⚠️ 无效选择，请输入 1/2/3/4")


def add_document_interactive():
    """交互式添加文档（此时 RAGTool 未初始化，向量库锁空闲）"""
    while True:
        try:
            path = input("📄 文档路径（PDF/Markdown/TXT/Word，回车返回菜单）: ").strip()
        except KeyboardInterrupt:
            print()
            break
        if not path:
            break
        try:
            result = DocumentManager().add(path)
            print(f"✅ 已添加: {result['file']}（{result['chunk_count']} 个分块）")
        except AgentRAGException as e:
            # 事件走 logger（上屏 + 留痕）；DocumentManager 内部抛异常时未记日志，这里补记
            logger.warning(f"文档添加失败: {path} - {e}")


def manage_documents_interactive():
    """查看 / 更新 / 移除已添加文档（更新为整篇替换）"""
    while True:
        print(f"\n{'='*60}")
        print("📂 文档管理")
        print("  1. 查看已添加文档")
        print("  2. 更新文档（整篇替换）")
        print("  3. 移除文档")
        print("  4. 返回")
        print(f"{'='*60}")
        try:
            choice = input("请选择 (1/2/3/4): ").strip()
        except KeyboardInterrupt:
            print()
            return

        if choice == "1":
            docs = DocumentManager().list()
            if not docs:
                print("📭 暂无已登记文档")
                continue
            print(f"📚 共 {len(docs)} 篇：")
            for idx, doc in enumerate(docs, 1):
                origin_label = "离线" if doc.get("origin") == "offline" else "动态"
                print(f"  {idx}. [{origin_label}] {doc['path']}"
                      f"（{doc['chunk_count']} 个分块，添加于 {doc['added_at']}）")

        elif choice == "2":
            path = _prompt_document_path("🔄 要更新的文档路径（回车返回）: ")
            if not path:
                continue
            try:
                result = DocumentManager().update(path)
                print(f"✅ 已更新: {result['file']}"
                      f"（{result['previous_chunk_count']} → {result['chunk_count']} 个分块）")
            except AgentRAGException as e:
                logger.warning(f"文档更新失败: {path} - {e}")

        elif choice == "3":
            path = _prompt_document_path("🗑️ 要移除的文档路径（回车返回）: ")
            if not path:
                continue
            try:
                result = DocumentManager().remove(path)
                print(f"✅ 已移除: {result['file']}（{result['chunk_count']} 个分块）")
            except AgentRAGException as e:
                logger.warning(f"文档移除失败: {path} - {e}")

        elif choice == "4":
            return

        else:
            print("⚠️ 无效选择，请输入 1/2/3/4")


def _prompt_document_path(prompt: str) -> str:
    """读取文档路径，Ctrl+C 视为返回"""
    try:
        return input(prompt).strip()
    except KeyboardInterrupt:
        print()
        return ""


def run_chat(config, context_manager):
    """初始化组件并进入聊天循环（退出聊天后返回主菜单，记忆对象跨次保留）"""
    #性能测试：测试初始化启动系统的时间
    startup_start = time.perf_counter() #放一个初始打点

    # 初始化组件
    logger.info("开始初始化Agent RAG系统")
    print("🚀 正在初始化 Agent RAG 系统...\n")
    
    try:
        # 1. LLM 客户端（从配置读取）
        llm_config = config.llm
        
        llm = create_llm_client(
            provider=llm_config.provider,
            model=llm_config.model,
            api_key=llm_config.api_key,
            base_url=llm_config.base_url
        )
        logger.info(f"LLM客户端初始化完成: {llm_config.provider} - {llm_config.model}")
        
        # 2. 工具执行器
        executor = ToolExecutor()
        
        # 3. 注册 RAG 工具（从配置读取路径）
        rag_config = config.rag
        storage_path = os.path.join(os.path.dirname(__file__), rag_config.storage_path.lstrip('./'))
        rag_tool = RAGTool(storage_path=storage_path, collection_name=rag_config.collection_name)
        
        def rag_tool_wrapper(query: str) -> str:
            """RAG工具包装器,带输入验证和异常处理"""
            try:
                # 性能测试：测试 RAG 检索耗时
                search_start = time.perf_counter()
                
                results = rag_tool.query(query, top_k=rag_config.top_k)
                formatted = rag_tool.format_results(results)
                
                search_elapsed = time.perf_counter() - search_start
                logger.info(f"RAG检索耗时: {search_elapsed:.3f}秒")
                
                return formatted
            
            except InvalidQueryError as e:
                # 查询验证失败
                logger.warning(f"查询验证失败: {e}")
                return f"查询输入有误: {e}"
            
            except ValidationException as e:
                # 参数验证失败
                logger.error(f"参数验证失败: {e}")
                return f"参数配置错误: {e}"
        
        executor.register(
            name="knowledge_base",
            func=rag_tool_wrapper,
            description="从本地知识库中检索信息",
            parameters={"query": "查询问题（字符串）"}
        )

        # 3.5 长期记忆（第三层）：复用 RAGTool 的 Qdrant client，避免同进程双 client 文件锁
        # 不再注册为工具；改为每轮自动检索注入 prompt（确定性生效，不依赖 LLM 决策）
        long_term_memory = None
        if rag_config.long_term_memory_enabled:
            long_term_memory = LongTermMemory(
                client=rag_tool.client,
                collection_name=rag_config.memory_collection_name,
                llm_client=llm,
                quality_threshold=rag_config.memory_quality_threshold,
                similarity_threshold=rag_config.memory_similarity_threshold,
                top_k=rag_config.memory_top_k,
            )
            logger.info(f"长期记忆已启用: collection={rag_config.memory_collection_name}")

        # 4. 创建 Query 处理器（意图分类 + 问题分解 + 查询改写，复用同一个 LLM，开关从配置读取）
        query_processor = QueryProcessor(
            llm,
            max_sub_questions=config.query.max_sub_questions,
            intent_enabled=config.query.intent_enabled,
            decomposition_enabled=config.query.decomposition_enabled,
            rewrite_enabled=config.query.rewrite_enabled,
        )

        # 5. 创建 ReAct Agent（从配置读取参数，注入菜单层的记忆对象）
        agent = ReActAgent(llm, executor, max_iterations=config.agent.max_iterations,
                           context_manager=context_manager,
                           query_processor=query_processor,
                           long_term_memory=long_term_memory)
        
    except ValueError as e:
        logger.error(f"配置错误: {e}")
        print(f"\n❌ 配置错误: {e}")
        print("💡 请检查 .env 文件中的 API 配置")
        return
    
    except FileNotFoundError as e:
        logger.error(f"文件错误: {e}")
        print(f"\n❌ 文件错误: {e}")
        print("💡 请先运行 build_knowledge_base.py 构建知识库")
        return
    
    except (ConnectionError, RuntimeError) as e:
        logger.error(f"初始化失败: {e}")
        print(f"\n❌ 初始化失败: {e}")
        return
    
    logger.info("系统初始化完成")
    #系统初始化结束：添加打点记录时间
    startup_elapsed = time.perf_counter() - startup_start
    logger.info(f"系统启动耗时: {startup_elapsed:.2f}秒")
    
    logger.info(f"已加载工具: {executor.list_tools()}")
    print(f"\n{'='*60}\n")
    
    # 交互式问答
    chat_loop(agent, rag_tool)


def chat_loop(agent, rag_tool):
    """交互式问答循环（exit / Ctrl+C / 系统错误时返回主菜单）"""
    while True:
        try:
            user_input = input("👤 请输入问题 (输入 'exit' 退出): ").strip()

            if user_input.lower() in ["exit", "quit", "退出"]:
                logger.info("用户退出系统")
                print("👋 再见!")
                return

            if not user_input:
                continue

            # 运行 Agent
            # 性能测试：测试 Agent 推理耗时
            logger.info(f"用户提问: {user_input}")
            agent_start = time.perf_counter()

            # 每轮开始重置来源编号，保证答案里的 [n] 与本轮来源清单一一对应
            rag_tool.reset_citations()
            raw_answer = agent.run(user_input)
            # 后置溯源：不依赖模型主动标注，按句子 embedding 匹配来源并补 [n]
            answer, citation_map = rag_tool.annotate_answer(raw_answer)

            agent_elapsed = time.perf_counter() - agent_start

            logger.info(f"Agent推理耗时: {agent_elapsed:.2f}秒")
            sources = rag_tool.get_citations()
            sentences = citation_map.get("sentences", [])
            used_ids = {item["citation"] for item in sentences if item["citation"]}
            cited_sources = [s for s in sources if s["index"] in used_ids]
            print(f"\n{'='*60}")
            print(f"🎯 最终答案:\n{answer}")
            if sources:
                # 只把答案真正引用到的片段列为参考来源，避免"检索到就算来源"的误导
                if cited_sources:
                    print(f"\n📚 参考来源:")
                    for source in cited_sources:
                        source_label = source["doc"]
                        if source["section"]:
                            source_label += f" > {source['section']}"
                        print(f"  [{source['index']}] {source_label}")
                    unused = len(sources) - len(cited_sources)
                    if unused:
                        print(f"  （另有 {unused} 条检索片段未被答案引用，已省略）")
                else:
                    print(f"\n📚 本次检索到的来源（答案未形成引用）:")
                    for source in sources:
                        source_label = source["doc"]
                        if source["section"]:
                            source_label += f" > {source['section']}"
                        print(f"  [{source['index']}] {source_label}")

            if sentences:
                print(f"\n📎 答案-来源对应:")
                for idx, item in enumerate(sentences, 1):
                    if item["citation"]:
                        section = item.get("section") or ""
                        label = f"[{item['citation']}] {item.get('doc', '')}"
                        if section:
                            label += f" > {section}"
                        print(f"  {idx}. {label}（相似度 {item['score']:.2f}）")
                    else:
                        print(f"  {idx}. 未匹配到来源（最高相似度 {item['score']:.2f}）")
            print(f"{'='*60}\n")

        except KeyboardInterrupt:
            logger.info("用户中断程序")
            print("\n\n👋 再见!")
            return

        except RuntimeError as e:
            # LLM调用失败等系统性错误
            logger.error(f"系统错误: {e}")
            print(f"\n❌ 系统错误: {e}")
            return

        except Exception as e:
            # 其他未预期错误
            logger.error(f"未预期错误: {e}", exc_info=True)
            print(f"\n❌ 发生未预期错误: {e}")
            print("💡 如果问题持续，请检查系统日志\n")


if __name__ == "__main__":
    main()
