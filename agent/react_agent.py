"""
ReAct Agent 核心逻辑
实现 Thought -> Action -> Observation 循环
"""
import json
import re
from typing import List, Optional, Tuple
from core.llm_client import BaseLLMClient
from core.context_manager import BaseContextStrategy
from core.query_processor import QueryProcessor
from agent.tool_executor import ToolExecutor
from utils.logger import get_logger

# 获取日志记录器
logger = get_logger(__name__)

# 历史轮次/长期记忆里的 [n] 只属于当时那一轮，注入本轮前必须剥离，
# 否则模型会照搬旧编号，产生"引用了不存在的来源"
_CITATION_MARK_RE = re.compile(r"\[(\d+)\](?!\()|【(\d+)】")
# 判断答案是否跑偏用的中英文词项
_TERM_EN_RE = re.compile(r"[A-Za-z0-9_]{2,}")
_TERM_CJK_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


def _answer_terms(text: str) -> set:
    """答案/问题/资料的粗粒度词项：英文词 + 中文双字组合"""
    terms = {w.lower() for w in _TERM_EN_RE.findall(text)}
    for chunk in _TERM_CJK_RE.findall(text):
        terms.update(chunk[i:i + 2] for i in range(len(chunk) - 1))
    return terms


def _strip_citation_marks(text: str) -> str:
    """移除历史文本中的引用编号，避免旧编号跨轮污染"""
    if not isinstance(text, str):
        return ""
    return _CITATION_MARK_RE.sub("", text)


def _action_signature(action: dict) -> str:
    """生成 (工具, 参数) 指纹，用于识别重复调用；参数字符串先做 strip"""
    args = action.get("args")
    if isinstance(args, dict):
        normalized = {k: v.strip() if isinstance(v, str) else v for k, v in args.items()}
    elif isinstance(args, str):
        normalized = args.strip()
    else:
        normalized = args
    return f"{action.get('tool')}|{json.dumps(normalized, sort_keys=True, ensure_ascii=False)}"


class ReActAgent:
    """ReAct 智能体"""
    
    def __init__(self, llm_client: BaseLLMClient, tool_executor: ToolExecutor,
                 max_iterations: int = 5, context_manager: Optional[BaseContextStrategy] = None,
                 query_processor: Optional[QueryProcessor] = None,
                 long_term_memory=None):
        """
        初始化 ReAct Agent
        :param llm_client: LLM 客户端
        :param tool_executor: 工具执行器
        :param max_iterations: 最大迭代次数
        :param context_manager: 多轮对话记忆（不传则无记忆，默认行为不变）
        :param query_processor: 查询处理器（不传则无意图分类/问题分解/查询改写，默认行为不变）
        :param long_term_memory: 长期记忆（第三层，Qdrant 持久化；不传则不启用）
        """
        self.llm = llm_client
        self.tools = tool_executor
        self.max_iterations = max_iterations
        self.context_manager = context_manager
        self.query_processor = query_processor
        self.long_term_memory = long_term_memory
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
        evidence = []
        executed_actions = set()
        
        # 先取多轮对话历史：改写/分解需要靠它补全追问中的指代与省略，必须在预处理之前拿到
        history = self.context_manager.get_context() if self.context_manager else ""

        # Query 预处理：意图分类 + 问题分解 + 查询改写（未配置 query_processor 或开关关闭时行为与原来一致）
        sub_queries = [query]
        rewritten_queries = None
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
                sub_queries = self.query_processor.decompose(query, intent or "factual_query", history)
            if self.query_processor.rewrite_enabled:
                rewritten_queries = self.query_processor.rewrite(query, intent or "factual_query", history)

        # 构建初始 Prompt（注入多轮对话历史，无记忆模块时为空串）

        # 长期记忆（第三层）：每轮自动检索历史高质量问答并注入 prompt
        # 不交给 LLM 决策，由代码确定性执行；无长期记忆模块时为空串
        memory_block = ""
        if self.long_term_memory:
            try:
                mem_results = self.long_term_memory.retrieve(query)
                if mem_results:
                    memory_block = self.long_term_memory.format_results(mem_results)
                    logger.info(f"长期记忆命中 {len(mem_results)} 条，已注入 prompt")
            except Exception as e:
                logger.warning(f"长期记忆检索失败（已降级，不影响回答）: {e}")

        initial_prompt = self._build_initial_prompt(query, history, memory_block, sub_queries, rewritten_queries)
        
        for iteration in range(1, self.max_iterations + 1):
            logger.debug(f"开始第 {iteration} 轮迭代")
            # 用户交互：显示迭代轮次
            print(f"\n--- 第 {iteration} 轮迭代 ---")
            
            # 拼接完整上下文：初始 Prompt + 历史记录
            full_context = initial_prompt + "\n".join(self.history)
            # 最后一轮强制收尾：7B 模型常在最后一轮只写正常段落、不加 Final Answer 前缀，
            # 导致已经想好的答案被丢弃；这里明确要求它一次成型
            if iteration == self.max_iterations:
                full_context += ("\n【最后一轮】必须直接输出 Final Answer: <答案>，"
                                 "不要再调用工具，也不要输出代码示例。\n")
            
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
            
            # 优先认 Final Answer：模型可能在同一条输出里既写了 Action 又给了 Final Answer，
            # 若先解析 Action 就会执行工具、白白丢掉已经写好的答案
            final_answer = self._parse_final_answer(response)
            if final_answer:
                # 防跑偏：7B 模型有时会在最后一轮背出与本题无关的记忆答案（如"图灵奖"）。
                # 有检索资料时，答案必须与问题或资料有实质词项重合，否则不算完成
                if (evidence
                        and "知识库中没有找到" not in final_answer
                        and not self._is_grounded(final_answer, query, evidence)):
                    logger.warning("答案与问题/检索资料无实质重合，判定为跑偏，继续迭代")
                    self.history.append(response)
                    self.history.append(
                        "\n答案与已检索资料没有实质重合，疑似答非所问。"
                        "请只基于 Observation 回答本题，或说明知识库中没有相关内容。\n")
                    continue
                logger.info("Agent完成任务")
                self._remember(query, final_answer, "\n\n".join(evidence))
                return final_answer

            # 没有 Final Answer 时再解析 Action
            action = self._parse_action(response)

            if action is None:
                # 既没有 Action 也没有 Final Answer：明确指出格式问题，
                # 否则模型会继续"再查一次"，把剩余迭代耗在重复检索上
                self.history.append(response)
                self.history.append(
                    "\n格式错误：上一条输出既没有合法的 Action，也没有 Final Answer。\n"
                    "如果已经能回答，请只输出 `Final Answer: <答案>`；"
                    "如果确实还需要检索，请只输出一个 Action。\n"
                )
                continue
            
            # 检查是否有JSON解析错误、处理下层json格式错误抛出的异常
            if "error" in action:
                # 只保留 Action Input 之前的干净部分（Thought + Action），
                # 避免把解析失败的污染输出回灌上下文，造成模型模仿错误格式的滚雪球效应
                clean_prefix = response.split("Action Input:", 1)[0].strip()
                error_msg = (
                    f"❌ {action['error']}\n"
                    f"请检查 Action Input 的 JSON 格式：\n"
                    f"- 使用双引号（不是单引号）\n"
                    f"- 键和值都要用双引号包围\n"
                    f"- 不要使用 ```json 围栏，直接输出 JSON 对象\n"
                    f"- 不要复制示例内容或 Observation 文本\n"
                    f"正确示例: {{\"query\": \"RAG技术\"}}"
                )
                logger.warning(f"输出解析错误: {action['error']}")
                self.history.append(clean_prefix)
                self.history.append(f"Observation: {error_msg}\n")
                continue
            
            # 重复动作检测：同一 (工具, 参数) 重复调用只会拿到完全相同的 Observation，
            # 直接跳过执行并提示模型收尾，避免 4~5 轮都耗在同一个检索上
            signature = _action_signature(action)
            if signature in executed_actions:
                logger.warning(f"检测到重复动作，跳过执行: {signature[:80]}")
                self.history.append(response)
                self.history.append(
                    "Observation: 该工具与参数本轮已调用过，结果与上文完全相同。\n"
                    "不要重复调用，请直接基于已有 Observation 输出 Final Answer。\n")
                continue
            executed_actions.add(signature)

            # 执行 Action
            logger.info(f"执行工具: {action['tool']}, 参数: {action['args']}")
            try:
                observation = self.tools.execute(action["tool"], action["args"])
                logger.info(f"工具执行结果: {observation[:200]}...")
                if action["tool"] == "knowledge_base" and re.search(r"(?m)^文档: .+ \| 章节:", observation):
                    evidence.append(observation)
            except Exception as e:
                # 捕获工具执行异常
                error_msg = f"工具执行错误: {str(e)}"
                logger.error(error_msg)
                observation = error_msg
            
            # 将本轮的 LLM 输出和 Observation 添加到历史
            self.history.append(response)
            self.history.append(f"Observation: {observation}\n")
        
        logger.warning(f"达到最大迭代次数 ({self.max_iterations})，Agent停止")
        # 达到上限仍没有 Final Answer：明确告知失败，不用已有片段强行拼答案，
        # 否则 7B 模型容易把无关内容拼成看似合理的结论，用户无法分辨幻觉
        fallback = "抱歉，我无法在限定步骤内完成任务。"
        self._remember(query, fallback, evidence="\n\n".join(evidence))
        return fallback

    @staticmethod
    def _is_grounded(answer: str, question: str, evidence: List[str],
                     min_shared: int = 3) -> bool:
        """答案是否与问题或检索资料有实质词项重合（粗粒度跑偏检测）

        要求至少与问题共享一个词项：模型跑偏时常见的表现是背出与本题无关的
        记忆答案（如问 ReAct 却答图灵奖），这类答案与问题词项完全不相交。
        """
        answer_terms = _answer_terms(answer)
        if not answer_terms:
            return False
        question_terms = _answer_terms(question)
        if question_terms and not (answer_terms & question_terms):
            return False
        reference = set(question_terms)
        for item in evidence:
            reference |= _answer_terms(item)
        return len(answer_terms & reference) >= min_shared

    def _remember(self, question: str, answer: str, evidence: str = "") -> None:
        """记录一轮问答。

        - 短期记忆：存入 context_manager（滑动窗口，内存，会话级）
        - 长期记忆：存入 long_term_memory（Qdrant 持久化，跨会话）。
          内部会先经 LLM 质量评分，未达阈值的回答（含兜底/闲聊）自动不入库。
          评分失败/异常时静默降级，不影响回答主流程。
        """
        if self.context_manager:
            self.context_manager.add(question, answer)
        if self.long_term_memory:
            try:
                self.long_term_memory.maybe_store(question, answer, evidence=evidence)
            except Exception as e:
                logger.warning(f"长期记忆写入失败（已降级，不影响回答）: {e}")
    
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
    
    def _build_initial_prompt(self, query: str, history: str = "", memory_block: str = "",
                              sub_queries: Optional[List[str]] = None,
                              rewritten_queries: Optional[List[str]] = None) -> str:
        """构建初始 Prompt。

        :param history: 多轮对话历史（短期记忆）
        :param memory_block: 历史高质量问答（长期记忆，已格式化）；空串表示无命中
        :param sub_queries: 拆分后的子问题
        :param rewritten_queries: 改写后的专业检索词
        """
        tool_descriptions = self.tools.get_tool_descriptions()

        # 有历史才插入【对话历史】块；无历史时 prompt 与原来一字不差。
        # 历史答案里的 [n] 属于上一轮来源编号，必须先剥离，避免模型照搬
        history_block = f"\n{_strip_citation_marks(history)}\n" if history else ""

        # 有长期记忆才插入【历史记忆】块，引导 Agent 参考复用；同样剥离旧编号
        memory_section = (f"\n【历史记忆】\n{_strip_citation_marks(memory_block)}\n"
                          if memory_block else "")

        # 拆分成多个子问题时，注入【需覆盖的子问题】引导 Agent 逐一检索作答；单点问题不注入
        sub_queries_block = ""
        if sub_queries and len(sub_queries) > 1:
            items = "\n".join(f"{i}. {q}" for i, q in enumerate(sub_queries, 1))
            sub_queries_block = f"\n【需覆盖的子问题】\n{items}\n"

        # 有改写结果时注入【推荐检索查询】，引导 Agent 用专业表述检索；否则不注入
        rewrite_block = ""
        if rewritten_queries:
            items = "；".join(rewritten_queries)
            rewrite_block = f"\n【推荐检索查询】检索时优先使用以下专业表述作为 knowledge_base 的查询词：{items}\n"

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
Final Answer: [完整答案，需包含：1) 基于知识库的主要内容 2) 必要的补充说明；不需要写来源编号，系统会在回答后自动匹配来源]

【重要规则】
1. 每次只输出一个 Thought + 一个 Action（或 Final Answer）
2. 不要自己生成 Observation，系统会自动执行工具并返回结果
3. 看到 Observation 后，继续输出下一个 Thought + Action
4. 对于技术问题，必须先使用 knowledge_base 工具查询
5. Action Input 必须是合法的 JSON 格式
6. Final Answer 必须基于检索结果；答案不需要写来源编号，系统会在生成后自动匹配来源
7. 如果 Observation 显示"知识库中没有找到相关信息"，说明知识库没有相关内容：
   - 不得编造知识库内容
   - 先明确告知用户"知识库中没有找到相关内容"
   - 之后可以用你自身知识回答，但必须标注"（以下内容来自我自身知识，非知识库来源，仅供参考）"
8. 如果存在【推荐检索查询】，knowledge_base 的 Action Input 优先使用其中的专业表述，而不是直接使用用户的原始口语；若当前问题包含指代或省略（如"它""这个""第二个"），必须结合【对话历史】补全具体对象后再检索，不能直接使用指代不明的改写词
9. 最终答案只能写成 "Final Answer: ..."，不要写成 "Action: Final Answer"，也不要把答案放进 Action Input

【完整工作流示例】
第1次输出：
Thought: 需要查询知识库了解 RAG 技术
Action: knowledge_base
Action Input: {{"query": "RAG 技术"}}
[系统执行工具，返回 Observation: 文档: 01_RAG_introduction.md | 章节: RAG 概述 > 基本原理
RAG 是检索增强生成技术，结合了检索和生成两个步骤...]

第2次输出：
Thought: 知识库返回了详细信息，我现在可以基于这些内容回答了
Final Answer: 根据知识库文档，RAG（Retrieval-Augmented Generation，检索增强生成）是一种结合信息检索和文本生成的技术。它的核心思想是先从知识库中检索相关文档，再基于这些文档生成答案，从而提高答案的准确性和可靠性。简单来说，就是"先查资料，再作答"

{history_block}
{memory_section}
{sub_queries_block}{rewrite_block}用户问题: {query}

开始工作:

Thought: """
        return prompt
    
    @staticmethod
    def _fenced_ranges(text: str) -> List[Tuple[int, int]]:
        """返回 ``` 代码围栏覆盖的字符区间，用于忽略代码示例里的 Action"""
        ranges: List[Tuple[int, int]] = []
        start = None
        offset = 0
        for line in text.splitlines(keepends=True):
            if line.strip().startswith("```"):
                if start is None:
                    start = offset
                else:
                    ranges.append((start, offset + len(line)))
                    start = None
            offset += len(line)
        if start is not None:
            ranges.append((start, offset))
        return ranges

    def _parse_action(self, text: str) -> Optional[dict]:
        """
        解析 Action 和 Action Input
        :param text: LLM 输出文本
        :return: {"tool": "工具名", "args": {...}} 或 None
        """
        # 只看代码围栏之外的 Action：模型常在示例代码里写 Action: xxx，
        # 把它当工具执行会报"工具不存在"，白耗一轮迭代
        fenced = self._fenced_ranges(text)
        action_match = None
        action_end = 0
        for match in re.finditer(r'Action:\s*(.+?)(?:\n|$)', text, re.IGNORECASE):
            if not any(start <= match.start() < end for start, end in fenced):
                action_match = match
                action_end = match.end()
                break

        if not action_match:
            return None
        
        tool_name = action_match.group(1).strip()

        # 模型偶发把最终答案写成 "Action: Final Answer" 或 "Action: Final Answer: xxx"：
        # 这不是工具调用，返回 None 让上层继续解析真正的 "Final Answer: ..."，避免误执行工具后死循环
        if tool_name.lower().startswith(("final answer", "final_answer", "最终答案")):
            return None

        # 容错解析 Action Input（支持 ```json 围栏、逐字符找完整 JSON）；
        # 只从本 Action 之后找，避免抓到前文示例里的 Action Input
        args = self._extract_action_input(text[action_end:])
        if args is None:
            return {
                "tool": tool_name,
                "args": None,
                "error": "JSON格式错误: Action Input 不是合法的 JSON 对象，请检查引号与括号是否匹配"
            }
        # 容错：模型偶发输出 {"Action":..., "Action Input": {...}} 套层结构，提取内层参数
        if isinstance(args, dict) and "Action Input" in args and isinstance(args["Action Input"], dict):
            args = args["Action Input"]
        
        return {"tool": tool_name, "args": args}
    
    def _extract_action_input(self, text: str) -> Optional[dict]:
        """
        从 "Action Input:" 之后提取 JSON 对象
        - 支持 ```json 围栏包裹
        - 逐字符扫描定位完整 JSON，避免贪婪匹配把后续无关文本一并抓入
        :return: 解析出的 dict；文本中没有 Action Input 时返回 {}；有但解析失败返回 None
        """
        idx = text.lower().find("action input:")
        if idx == -1:
            return {}
        
        chunk = text[idx + len("action input:"):].strip()
        # 去掉 Markdown 围栏（```json / ```）
        if chunk.startswith("```"):
            chunk = chunk.strip("`").strip()
            if chunk.lower().startswith("json"):
                chunk = chunk[4:].strip()
        
        decoder = json.JSONDecoder()
        for i in range(len(chunk)):
            if chunk[i] != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(chunk[i:])
                return obj
            except json.JSONDecodeError:
                continue
        return None
    
    def _parse_final_answer(self, text: str) -> Optional[str]:
        """
        解析 Final Answer
        :param text: LLM 输出文本
        :return: 最终答案或 None
        """
        # 忽略代码围栏里的 Final Answer：模型常把"ReAct 示例"整段写在 ``` 里，
        # 里面的 Final Answer 是对示例问题的演示，不是本题答案
        fenced = self._fenced_ranges(text)
        for match in re.finditer(r'Final Answer:\s*(.+)', text, re.DOTALL | re.IGNORECASE):
            if not any(start <= match.start() < end for start, end in fenced):
                return match.group(1).strip()
        return None
