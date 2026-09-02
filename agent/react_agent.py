"""
ReAct Agent 核心逻辑
实现 Thought -> Action -> Observation 循环
"""
import re
from typing import Optional
from core.llm_client import BaseLLMClient
from agent.tool_executor import ToolExecutor


class ReActAgent:
    """ReAct 智能体"""
    
    def __init__(self, llm_client: BaseLLMClient, tool_executor: ToolExecutor, max_iterations: int = 5):
        """
        初始化 ReAct Agent
        :param llm_client: LLM 客户端
        :param tool_executor: 工具执行器
        :param max_iterations: 最大迭代次数
        """
        self.llm = llm_client
        self.tools = tool_executor
        self.max_iterations = max_iterations
        self.history = []  # 使用列表存储历史记录
    
    def run(self, query: str) -> str:
        """
        运行 Agent
        :param query: 用户问题
        :return: 最终答案
        """
        print(f"\n{'='*60}")
        print(f"🤖 Agent 开始工作: {query}")
        print(f"{'='*60}\n")
        
        # 每次运行重置历史
        self.history = []
        
        # 构建初始 Prompt
        initial_prompt = self._build_initial_prompt(query)
        
        for iteration in range(1, self.max_iterations + 1):
            print(f"\n--- 第 {iteration} 轮迭代 ---")
            
            # 拼接完整上下文：初始 Prompt + 历史记录
            full_context = initial_prompt + "\n".join(self.history)
            
            # LLM 生成（启用流式输出）
            print(f"\n🧠 LLM 输出:")
            response = self.llm.generate(full_context, stream=True)
            print()  # 换行
            
            # 解析 Action
            action = self._parse_action(response)
            
            if action is None:
                # 没有 Action，检查是否有 Final Answer
                final_answer = self._parse_final_answer(response)
                if final_answer:
                    print(f"\n✅ Agent 完成任务")
                    return final_answer
                else:
                    # 既没有 Action 也没有 Final Answer，引导继续
                    self.history.append(response)
                    self.history.append("\n请继续思考并执行下一步操作。\n")
                    continue
            
            # 执行 Action
            print(f"🔧 执行工具: {action['tool']} - 参数: {action['args']}")
            observation = self.tools.execute(action["tool"], action["args"])
            print(f"📊 执行结果:\n{observation}\n")
            
            # 将本轮的 LLM 输出和 Observation 添加到历史
            self.history.append(response)
            self.history.append(f"Observation: {observation}\n")
        
        print(f"\n⚠️  达到最大迭代次数 ({self.max_iterations})，Agent 停止")
        return "抱歉，我无法在限定步骤内完成任务。"
    
    def _build_initial_prompt(self, query: str) -> str:
        """构建初始 Prompt"""
        tool_descriptions = self.tools.get_tool_descriptions()
        
        prompt = f"""你是一个严格的 ReAct 智能体，必须按照以下格式工作：

可用工具：
{tool_descriptions}

工作流程格式（必须严格遵守）：

Thought: 分析问题，决定下一步行动
Action: 工具名称
Action Input: {{"参数名": "参数值"}}
Observation: 工具返回的结果
... (可以重复 Thought/Action/Observation 循环)
Thought: 现在我有足够的信息回答问题了
Final Answer: 给出最终答案

执行规则：
1. 每次只能执行一个 Action
2. Action Input 必须是合法的 JSON 格式
3. 使用 "Final Answer:" 标记最终回答
4. 严格按照 Thought -> Action -> Action Input 的格式输出
5. 不要在 Action 和 Action Input 之间添加其他内容

用户问题: {query}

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
        input_match = re.search(r'Action Input:\s*(\{.+?\})', text, re.DOTALL | re.IGNORECASE)
        
        if not action_match:
            return None
        
        tool_name = action_match.group(1).strip()
        
        # 解析参数
        if input_match:
            try:
                import json
                args = json.loads(input_match.group(1))
            except:
                args = {}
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
