import os
from openai import OpenAI
from dotenv import load_dotenv
from serpapi import SerpApiClient
from typing import Dict, Any
import re
from rag_tool import rag_search  # 导入 RAG 工具

load_dotenv()

class HelloAgentsLLM:
    def __init__(self, model: str = None, api_key: str = None, base_url: str = None, timeout: int = None):
       
        self.model = model or os.getenv("LLM_MODEL_ID")
        self.api_key = api_key or os.getenv("LLM_API_KEY")
        self.base_url = base_url or os.getenv("LLM_BASE_URL")
        self.timeout = timeout or int(os.getenv("LLM_TIMEOUT", 60))# 都没有设置就默认60秒超时
        #前面为真就用前面，否则用后面的配置

        #检查配置是否全部设置
        #all()函数用于检查可迭代对象中的所有元素是否都为True，如果是，则返回True，否则返回False。
        if not all([self.model, self.api_key, self.base_url]):
            #配置不全则抛出异常
            raise ValueError("请确保在环境变量中设置了LLM_MODEL_ID、LLM_API_KEY和LLM_BASE_URL。")

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)

    def think(self, messages: list[dict[str, str]], temperature: float = 0):
        """
        调用大语言模型进行思考，并返回其响应。
        """
        print(f"🧠 正在调用 {self.model} 模型...")     

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            stream=True
        ) 

        #处理流式响应
        print("✅ 大语言模型响应成功:")
        collect_content = []
        try:
            for chunk in response:
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content or ""
                print(content, end="", flush=True)#在同一行内逐字符实时流式输出，不换行、不卡顿，立刻在控制台显示每一个片段。
                collect_content.append(content)

            print()
            return "".join(collect_content)
        except Exception as e:
            print(f"❌ 错误:执行大语言模型时出现问题 - {e}")
            return None


# # --- 测试客户端使用 ---
# if __name__ == '__main__':
#     try:
#         llmClient = HelloAgentsLLM()
        
#         exampleMessages = [
#             {"role": "system", "content": "You are a helpful assistant that writes Python code."},
#             {"role": "user", "content": "写一个快速排序算法"}
#         ]
        
#         print("--- 调用LLM ---")
#         responseText = llmClient.think(exampleMessages)
#         if responseText:
#             print("\n\n--- 完整模型响应 ---")
#             print(responseText)

#     except ValueError as e:
#         print(e)
       

def search(query: str) -> str:
    """
    一个基于SerpApi的实战网页搜索引擎工具。
    它会智能地解析搜索结果，优先返回直接答案或知识图谱信息。
    """
    print(f"🔍 正在执行 [SerpApi] 网页搜索: {query}")
    try:
        api_key = os.getenv("SERPAPI_API_KEY")
        if not api_key:
            return "错误:SERPAPI_API_KEY 未在 .env 文件中配置。"

        params = {
            "engine": "google",
            "q": query,
            "api_key": api_key,
            "gl": "cn",  # 国家代码
            "hl": "zh-cn", # 语言代码
        }
        
        client = SerpApiClient(params)
        results = client.get_dict()
        
        # 智能解析:优先寻找最直接的答案
        if "answer_box_list" in results:
            return "\n".join(results["answer_box_list"])
        if "answer_box" in results and "answer" in results["answer_box"]:
            return results["answer_box"]["answer"]
        if "knowledge_graph" in results and "description" in results["knowledge_graph"]:
            return results["knowledge_graph"]["description"]
        if "organic_results" in results and results["organic_results"]:
            # 如果没有直接答案，则返回前三个有机结果的摘要
            snippets = [
                f"[{i+1}] {res.get('title', '')}\n{res.get('snippet', '')}"
                for i, res in enumerate(results["organic_results"][:3])
            ]
            return "\n\n".join(snippets)
        
        return f"对不起，没有找到关于 '{query}' 的信息。"

    except Exception as e:
        return f"搜索时发生错误: {e}"

class ToolExecutor:
    """
    一个工具执行器，负责管理和执行工具。
    """
    def __init__(self):
        self.tools: Dict[str, Dict[str, Any]] = {}

    def registerTool(self, name: str, description: str, func: callable):
        """
        向工具箱中注册一个新工具。
        """
        if name in self.tools:
            print(f"警告:工具 '{name}' 已存在，将被覆盖。")
        self.tools[name] = {"description": description, "func": func}
        print(f"工具 '{name}' 已注册。")

    def getTool(self, name: str) -> callable:
        """
        根据名称获取一个工具的执行函数。
        """
        return self.tools.get(name, {}).get("func")

    def getAvailableTools(self) -> str:
        """
        获取所有可用工具的格式化描述字符串。
        """
        return "\n".join([
            f"- {name}: {info['description']}" 
            for name, info in self.tools.items()
        ])#列表推导式

# if __name__ == "__main__":
#     # 1. 初始化工具执行器
#     toolExecutor = ToolExecutor()

#     # 2. 注册我们的实战搜索工具
#     search_description = "一个网页搜索引擎。当你需要回答关于时事、事实以及在你的知识库中找不到的信息时，应使用此工具。"
#     toolExecutor.registerTool("Search", search_description, search)
    
#     # 3. 打印可用的工具
#     print("\n--- 可用的工具 ---")
#     print(toolExecutor.getAvailableTools())

#     # 4. 智能体的Action调用，这次我们问一个实时性的问题
#     print("\n--- 执行 Action: Search['英伟达最新的GPU型号是什么'] ---")
#     tool_name = "Search"
#     tool_input = "英伟达最新的GPU型号是什么"

#     tool_function = toolExecutor.getTool(tool_name)
#     if tool_function:
#         observation = tool_function(tool_input)
#         print("--- 观察 (Observation) ---")
#         print(observation)
#     else:
#         print(f"错误:未找到名为 '{tool_name}' 的工具。")


# ReAct 提示词模板
REACT_PROMPT_TEMPLATE = """
请注意，你是一个有能力调用外部工具的智能助手。

可用工具如下:
{tools}

请严格按照以下格式进行回应:

Thought: 你的思考过程，用于分析问题、拆解任务和规划下一步行动。
Action: 你决定采取的行动，必须是以下格式之一:
- `{{tool_name}}[{{tool_input}}]`:调用一个可用工具。
- `Finish[最终答案]`:当你认为已经获得最终答案时。
- 当你收集到足够的信息，能够回答用户的最终问题时，你必须在Action:字段后使用 Finish[最终答案] 来输出最终答案。

现在，请开始解决以下问题:
Question: {question}
History: {history}
"""
#{{变量名}}表示这是提示词中要替换的变量

class ReActAgent:
    def __init__(self, llm: HelloAgentsLLM, tool_executor: ToolExecutor, max_steps: int = 5):
        self.llm = llm
        self.tool_executor = tool_executor
        self.max_steps = max_steps
        self.history = []

    def run(self, question: str):
        """
        运行ReAct智能体来回答一个问题。
        """
        self.history = [] # 每次运行时重置历史记录
        current_step = 0

        while current_step < self.max_steps:
            current_step += 1
            print(f"--- 第 {current_step} 步 ---")

            # 1. 格式化提示词
            tools_desc = self.tool_executor.getAvailableTools()
            history_str = "\n".join(self.history)
            prompt = REACT_PROMPT_TEMPLATE.format(
                tools=tools_desc,
                question=question,
                history=history_str
            )

            # 2. 调用LLM进行思考
            messages = [{"role": "user", "content": prompt}]
            response_text = self.llm.think(messages=messages)
            
            if not response_text:
                print("错误:LLM未能返回有效响应。")
                break

            # 3. 解析LLM的输出
            thought, action = self._parse_output(response_text)
            if thought:
                print(f"思考: {thought}")
            if not action:
                print("警告:未能解析出有效的Action，流程终止")
                break

            # 4. 执行Action
            if action.startswith("Finish"):
                final_answer = re.match(r"Finish\[(.*)\]", action).group(1)
                print(f"任务完成，最终答案: {final_answer}")
                return final_answer  
            
            tool_name, tool_input = self._parse_action(action)
            if not tool_name or not tool_input:
                continue # 跳过无效的Action,让llm重新思考
            print(f"🎬 行动: {tool_name}[{tool_input}]")
            
            tool_function = self.tool_executor.getTool(tool_name)
            if not tool_function:
                observation = f"错误:未找到名为 '{tool_name}' 的工具。"
            else:
                observation = tool_function(tool_input) # 调用真实工具
                
            print(f"👀 观察: {observation}")
            
            # 将本轮的Action和Observation添加到历史记录中
            self.history.append(f"Action: {action}")
            self.history.append(f"Observation: {observation}")

        # 循环结束
        print("已达到最大步数，流程终止。")
        return None

    def _parse_output(self, text: str):
        """解析LLM的输出，提取Thought和Action。
        """
        # Thought: 匹配到 Action: 或文本末尾
        thought_match = re.search(r"Thought:\s*(.*?)(?=\nAction:|$)", text, re.DOTALL)
        #\s:任意空白字符（空格、制表符、回车）*:匹配零次或多次(忽略所有空白字符)
        #.:匹配任意字符（除了换行符）  ?:非贪婪匹配（最重要）
        #(?=xxx)：先行断言，只做判断、不消耗字符、不纳入匹配结果，用来规定「内容到这里就结束」
        #\nAction:：遇到换行 + Action: 就停止（下一段指令开始了） |:或  $：匹配文本末尾
        # text:要匹配的文本
        # re.DOTALL:.匹配字符串中的任意字符，包括换行符
        action_match = re.search(r"Action:\s*(.*?)$", text, re.DOTALL)
        thought = thought_match.group(1).strip() if thought_match else None
        action = action_match.group(1).strip() if action_match else None
        return thought, action

    def _parse_action(self, action: str):
        """解析Action字符串，提取工具名称和输入参数。
        """
        match = re.match(r"(\w+)\[(.*)\]", action) #match必须文本开头就能匹配成功，否则返回None，和search不一样，search是匹配任意位置
        if match:
            return match.group(1), match.group(2)
        return None, None


if __name__ == "__main__":
    llm = HelloAgentsLLM()
    tool_executor = ToolExecutor()
    
    # 注册网页搜索工具
    search_description = "一个网页搜索引擎。当你需要回答关于时事、最新信息、实时数据时使用此工具。"
    tool_executor.registerTool("Search", search_description, search)
    
    # 注册 RAG 知识库工具
    rag_description = "本地知识库检索工具。当你需要回答关于RAG技术、文档分块、向量检索、Embedding等专业知识时使用此工具。"
    tool_executor.registerTool("KnowledgeBase", rag_description, rag_search)
    
    print("✅ 所有工具注册完成\n")
    
    # 创建 ReAct Agent
    react_agent = ReActAgent(llm=llm, tool_executor=tool_executor)
    
    # 测试问题
    answer = react_agent.run(question="什么是RAG技术？它解决了什么问题？")
    print(f"\n{'='*60}")
    print(f"最终答案: {answer}")
    print(f"{'='*60}")