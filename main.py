"""
Agent RAG 系统入口
整合 RAG 和 ReAct Agent
"""
import os
import time
from dotenv import load_dotenv
from core.llm_client import create_llm_client
from agent.tool_executor import ToolExecutor
from agent.react_agent import ReActAgent
from tools.rag_tool import RAGTool


def main():
    #性能测试：测试初始化启动系统的时间
    startup_start = time.perf_counter() #放一个初始打点

    # 加载环境变量
    load_dotenv()
    
    # 初始化组件
    print("🚀 正在初始化 Agent RAG 系统...\n")
    
    try:
        # 1. LLM 客户端（可通过环境变量切换）
        provider = os.getenv("LLM_PROVIDER", "openai")  # 默认 API，可改为 ollama
        
        if provider == "openai":
            #获取环境变量
            model = os.getenv("LLM_MODEL") or os.getenv("LLM_MODEL_ID") or "deepseek-v4-pro"
            api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
            base_url = os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL")
            
            llm = create_llm_client(
                provider="openai",
                model=model,
                api_key=api_key,
                base_url=base_url
            )
            print(f"📡 使用 OpenAI API - 模型: {model}")
        else:
            # Ollama 本地模型
            model = os.getenv("LLM_MODEL") or os.getenv("LLM_MODEL_ID") or "deepseek-r1:7b"
            llm = create_llm_client(
                provider="ollama",
                model=model
            )
            print(f"🖥️  使用 Ollama 本地模型 - 模型: {model}")
        
        # 2. 工具执行器
        executor = ToolExecutor()
        
        # 3. 注册 RAG 工具（从已构建的向量库加载）
        storage_path = os.path.join(os.path.dirname(__file__), "qdrant_storage")
        rag_tool = RAGTool(storage_path=storage_path, collection_name="rag_collection")
        
        def rag_tool_wrapper(query: str) -> str:
            # 性能测试：测试 RAG 检索耗时
            search_start = time.perf_counter()
            
            results = rag_tool.query(query, top_k=3)
            formatted = rag_tool.format_results(results)
            
            search_elapsed = time.perf_counter() - search_start
            print(f"⏱️  [性能] RAG 检索耗时: {search_elapsed:.3f} 秒")
            
            return formatted
        
        executor.register(
            name="knowledge_base",
            func=rag_tool_wrapper,
            description="从本地知识库中检索信息",
            parameters={"query": "查询问题（字符串）"}
        )
        
        # 4. 创建 ReAct Agent
        agent = ReActAgent(llm, executor, max_iterations=5)
        
    except ValueError as e:
        print(f"\n❌ 配置错误: {e}")
        print("💡 请检查 .env 文件中的 API 配置")
        return
    
    except FileNotFoundError as e:
        print(f"\n❌ 文件错误: {e}")
        print("💡 请先运行 build_knowledge_base.py 构建知识库")
        return
    
    except (ConnectionError, RuntimeError) as e:
        print(f"\n❌ 初始化失败: {e}")
        return
    
    print("\n✅ 系统初始化完成！")
    #系统初始化结束：添加打点记录时间
    startup_elapsed = time.perf_counter() - startup_start
    print(f"⏱️  [性能] 系统启动耗时: {startup_elapsed:.2f} 秒")
    
    print(f"📚 已加载工具: {executor.list_tools()}")
    print(f"\n{'='*60}\n")
    
    # 交互式问答
    while True:
        try:
            user_input = input("👤 请输入问题 (输入 'exit' 退出): ").strip()
            
            if user_input.lower() in ["exit", "quit", "退出"]:
                print("👋 再见！")
                break
            
            if not user_input:
                continue
            
            # 运行 Agent
            # 性能测试：测试 Agent 推理耗时
            agent_start = time.perf_counter()
            
            answer = agent.run(user_input)
            
            agent_elapsed = time.perf_counter() - agent_start
            
            print(f"\n⏱️  [性能] Agent 推理耗时: {agent_elapsed:.2f} 秒")
            print(f"{'='*60}")
            print(f"🎯 最终答案:\n{answer}")
            print(f"{'='*60}\n")
        
        except KeyboardInterrupt:
            print("\n\n👋 再见！")
            break
        
        except RuntimeError as e:
            # LLM调用失败等系统性错误
            print(f"\n❌ 系统错误: {e}")
            return
        
        except Exception as e:
            # 其他未预期错误
            print(f"\n❌ 发生未预期错误: {e}")
            print("💡 如果问题持续，请检查系统日志\n")


if __name__ == "__main__":
    main()
