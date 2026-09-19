"""
ReAct Agent 核心逻辑
实现 Thought -> Action -> Observation 循环
"""
import re
from typing import List, Optional
from core.llm_client import BaseLLMClient
from core.context_manager import BaseContextStrategy
from core.query_processor import QueryProcessor
from agent.tool_executor import ToolExecutor
from utils.logger import get_logger

# 获取日志记录器
logger = get_logger(__name__)


class ReActAgent:
    """ReAct 智能体"""
    
    def __init__(self, llm_client: BaseLLMClient, tool_executor: ToolExecutor,
                 max_iterations: int = 5, context_manager: Optional[BaseContextStrategy] = None,
                 query_processor: Optional[QueryProcessor] = None):
        """
        初始化 ReAct Agent
        :param llm_client: LLM 客户端
        :param tool_executor: 工具执行器
        :param max_iterations: 最大迭代次数
        :param context_manager: 多轮对话记忆（不传则无记忆，默认行为不变）
        :param query_processor: 查询处理器（不传则无意图分类/问题分解，默认行为不变）
        """
        self.llm = llm_client
        self.tools = tool_executor
        self.max_iterations = max_iterations
        self.context_manager = context_manager
        self.query_processor = query_processor
        self.history = []  # 使用列表存储历史记录（单次 run 内的 ReAct 推理轨迹）
    
    def run(self, query: str) -> str:
        """
        运行 Agent
        :param query: 用户问题
        :return: 最终答案
        """
        logger.info(f"Agent开始处理任务: {query}")
        # 用户交互：显示任务开始
        print(f"\n{'='*60}")
        print(f"🤖 Agent 开始工作: {query}")
        print(f"{'='*60}\n")
        
        # 每次运行重置历史
        self.history = []
        
        # Query 预处理：意图分类 + 问题分解（未配置 query_processor 或开关关闭时行为与原来一致）
        sub_queries = [query]
        if self.query_processor:
            intent = None
            if self.query_processor.intent_enabled:
                intent = self.query_processor.classify(query)
                logger.info(f"意图识别结果: {intent}")
                if intent == "chitchat":
                    # 闲聊不触发检索，直接应答
                    logger.info("闲聊意图，跳过检索")
                    return self._reply_chitchat(query)
            if self.query_processor.decomposition_enabled:
                sub_queries = self.query_processor.decompose(query, intent or "factual_query")
        
        # 构建初始 Prompt（注入多轮对话历史，无记忆模块时为空串）
        history = self.context_manager.get_context() if self.context_manager else ""
        initial_prompt = self._build_initial_prompt(query, history, sub_queries)
        
        for iteration in range(1, self.max_iterations + 1):
            logger.debug(f"开始第 {iteration} 轮迭代")
            # 用户交互：显示迭代轮次
            print(f"\n--- 第 {iteration} 轮迭代 ---")
            
            # 拼接完整上下文：初始 Prompt + 历史记录
            full_context = initial_prompt + "\n".join(self.history)
            
            # LLM 生成（启用流式输出）
            # 用户交互：显示LLM开始输出
            print(f"\n🧠 LLM 输出:")
            try:
                response = self.llm.generate(full_context, stream=True)
            except (TimeoutError, ConnectionError, ValueError) as e:
                logger.error(f"LLM调用失败: {e}")
                # LLM调用失败，添加错误上下文后重新抛出
                raise RuntimeError(
                    f"Agent 在第 {iteration} 轮迭代时 LLM 调用失败: {e}"
                ) from e
            # 用户交互：换行结束流式输出
            print()
            
            # 解析 Action
            action = self._parse_action(response)
            
            if action is None:
                # 没有 Action，检查是否有 Final Answer
                final_answer = self._parse_final_answer(response)
                if final_answer:
                    logger.info("Agent完成任务")
                    self._remember(query, final_answer)
                    return final_answer
                else:
                    # 既没有 Action 也没有 Final Answer，引导继续
                    self.history.append(response)
                    self.history.append("\n请继续思考并执行下一步操作。\n")
                    continue
            
            # 检查是否有JSON解析错误、处理下层json格式错误抛出的异常
            if "error" in action:
                error_msg = (
                    f"❌ {action['error']}\n"
                    f"请检查 Action Input 的 JSON 格式：\n"
                    f"- 使用双引号（不是单引号）\n"
                    f"- 键和值都要用双引号包围\n"
                    f"- 检查逗号、冒号、括号是否匹配\n"
                    f"正确示例: {{\"query\": \"RAG技术\"}}"
                )
                logger.warning(f"输出解析错误: {action['error']}")
                self.history.append(response)
                self.history.append(f"Observation: {error_msg}\n")
                continue
            
            # 执行 Action
            logger.info(f"执行工具: {action['tool']}, 参数: {action['args']}")
            try:
                observation = self.tools.execute(action["tool"], action["args"])
                logger.info(f"工具执行结果: {observation[:200]}...")
            except Exception as e:
                # 捕获工具执行异常
                error_msg = f"工具执行错误: {str(e)}"
                logger.error(error_msg)
                observation = error_msg
            
            # 将本轮的 LLM 输出和 Observation 添加到历史
            self.history.append(response)
            self.history.append(f"Observation: {observation}\n")
        
        logger.warning(f"达到最大迭代次数 ({self.max_iterations})，Agent停止")
        fallback = "抱歉，我无法在限定步骤内完成任务。"
        self._remember(query, fallback)
        return fallback

    def _remember(self, question: str, answer: str) -> None:
        """记录一轮问答（无记忆模块时静默跳过）"""
        if self.context_manager:
            self.context_manager.add(question, answer)
    
    def _reply_chitchat(self, query: str) -> str:
        """闲聊应答：不触发检索，简短寒暄并引导用户询问技术问题"""
        prompt = f"""你是一个专业的技术文档问答 Agent。用户发来一句闲聊，请简短友好地回应，并引导用户询问技术文档相关的问题。

用户说：{query}

回应："""
        try:
            reply = self.llm.generate(prompt, stream=True, temperature=0.7)
        except (TimeoutError, ConnectionError, ValueError) as e:
            logger.error(f"闲聊应答 LLM 调用失败: {e}")
            return "你好！我是技术文档问答助手，可以问我关于 RAG、向量数据库等技术问题。"
        self._remember(query, reply)
        return reply
    
    def _build_initial_prompt(self, query: str, history: str = "", sub_queries: Optional[List[str]] = None) -> str:
        """构建初始 Prompt（history 为多轮对话历史，无历史时为空串；sub_queries 为拆分后的子问题）"""
        tool_descriptions = self.tools.get_tool_descriptions()

        # 有历史才插入【对话历史】块；无历史时 prompt 与原来一字不差
        history_block = f"\n{history}\n" if history else ""

        # 拆分成多个子问题时，注入【需覆盖的子问题】引导 Agent 逐一检索作答；单点问题不注入
        sub_queries_block = ""
        if sub_queries and len(sub_queries) > 1:
            items = "\n".join(f"{i}. {q}" for i, q in enumerate(sub_queries, 1))
            sub_queries_block = f"\n【需覆盖的子问题】\n{items}\n"

        prompt = f"""你是一个专业的技术文档问答 Agent，基于 ReAct 范式工作。

【可用工具】
{tool_descriptions}

【输出格式要求】（严格遵守）

每次输出必须是以下两种格式之一：

格式1 - 执行工具：
Thought: [你的思考过程]
Action: [工具名称]
Action Input: {{"参数名": "参数值"}}

格式2 - 给出最终答案：
Thought: [总结性思考]
Final Answer: [完整答案，需包含：1) 基于知识库的主要内容 2) 必要的补充说明 3) 信息来源标注]

【重要规则】
1. 每次只输出一个 Thought + 一个 Action（或 Final Answer）
2. 不要自己生成 Observation，系统会自动执行工具并返回结果
3. 看到 Observation 后，继续输出下一个 Thought + Action
4. 对于技术问题，必须先使用 knowledge_base 工具查询
5. Action Input 必须是合法的 JSON 格式
6. Final Answer 必须基于检索结果，并明确说明信息来源
7. 如果 Observation 显示"知识库中没有找到相关信息"，说明知识库没有相关内容：
   - 不得编造知识库内容
   - 先明确告知用户"知识库中没有找到相关内容"
   - 之后可以用你自身知识回答，但必须标注"（以下内容来自我自身知识，非知识库来源，仅供参考）"

【完整工作流示例】
第1次输出：
Thought: 需要查询知识库了解 RAG 技术
Action: knowledge_base
Action Input: {{"query": "RAG 技术"}}
[系统执行工具，返回 Observation: RAG 是检索增强生成技术，结合了检索和生成两个步骤...]

第2次输出：
Thought: 知识库返回了详细信息，我现在可以基于这些内容回答了
Final Answer: 根据知识库文档，RAG（Retrieval-Augmented Generation，检索增强生成）是一种结合信息检索和文本生成的技术。它的核心思想是先从知识库中检索相关文档，再基于这些文档生成答案，从而提高答案的准确性和可靠性。简单来说，就是"先查资料，再作答"。（信息来源：知识库文档）

{history_block}
{sub_queries_block}用户问题: {query}

开始工作:

Thought: """
        return prompt
    
    def _parse_action(self, text: str) -> Optional[dict]:
        """
        解析 Action 和 Action Input
        :param text: LLM 输出文本
        :return: {"tool": "工具名", "args": {...}} 或 None
        """
        # 匹配 Action 和 Action Input
        action_match = re.search(r'Action:\s*(.+?)(?:\n|$)', text, re.IGNORECASE)
        input_match = re.search(r'Action Input:\s*(\{.+\})', text, re.DOTALL | re.IGNORECASE)
        
        if not action_match:
            return None
        
        tool_name = action_match.group(1).strip()
        
        # 解析参数
        if input_match:
            try:
                import json
                args = json.loads(input_match.group(1))
            except json.JSONDecodeError as e:
                # JSON解析失败，返回错误信息
                return {
                    "tool": tool_name,
                    "args": None,
                    "error": f"JSON格式错误: {str(e)}"
                }
        else:
            args = {}
        
        return {"tool": tool_name, "args": args}
    
    def _parse_final_answer(self, text: str) -> Optional[str]:
        """
        解析 Final Answer
        :param text: LLM 输出文本
        :return: 最终答案或 None
        """
        match = re.search(r'Final Answer:\s*(.+)', text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return None
