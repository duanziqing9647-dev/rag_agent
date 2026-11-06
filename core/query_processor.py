"""
Query 处理器模块
负责用户输入的意图分类与问题分解，供 ReAct Agent 在循环前做预处理
"""
import json
from typing import List

from core.llm_client import BaseLLMClient
from utils.logger import get_logger

# 获取日志记录器
logger = get_logger(__name__)

# 四类意图
INTENTS = ("factual_query", "comparison", "instruction", "chitchat")
# 解析失败时的安全默认值：宁可多检索，不丢正确路径
_DEFAULT_INTENT = "factual_query"


class QueryProcessor:
    """意图分类 + 问题分解"""

    def __init__(self, llm_client: BaseLLMClient, max_sub_questions: int = 3,
                 intent_enabled: bool = True, decomposition_enabled: bool = True,
                 rewrite_enabled: bool = True):
        self.llm = llm_client
        self.max_sub_questions = max_sub_questions
        self.intent_enabled = intent_enabled
        self.decomposition_enabled = decomposition_enabled
        self.rewrite_enabled = rewrite_enabled

    def classify(self, query: str) -> str:
        """判断查询意图，返回 4 类之一（失败兜底 factual_query）"""
        prompt = f"""你是一个查询意图分类器。判断用户问题的意图，只输出以下其中一个类别：

- factual_query：事实/知识查询（如"什么是RAG"）
- comparison：比较分析（如"A和B哪个更好"）
- instruction：操作指导（如"怎么配置环境"）
- chitchat：闲聊/寒暄（如"你好""谢谢"）

示例：
问题：什么是向量数据库？  → factual_query
问题：BM25 和向量检索有什么区别？  → comparison
问题：如何安装 Ollama？  → instruction
问题：你好呀。  → chitchat

现在判断：{query}
类别："""
        try:
            raw = self.llm.chat(
                [{"role": "user", "content": prompt}],
                stream=False,
                temperature=0,
            ).strip()
            result = self._match_intent(raw)
            logger.info(f"意图分类: {query[:30]}... -> {result}")
            return result
        except Exception as e:
            logger.warning(f"意图分类失败，兜底为 {_DEFAULT_INTENT}: {e}")
            return _DEFAULT_INTENT

    def decompose(self, query: str, intent: str, history: str = "") -> List[str]:
        """把复合问题拆成多个子问题；单点问题返回含原句的单元素列表

        :param history: 最近几轮对话历史，用于补全追问中的指代与省略；空串表示首轮
        """
        # 仅对需要检索的意图做分解；闲聊不进入
        if intent == "chitchat":
            return [query]
        history_block = self._history_block(history)
        prompt = f"""你是一个问题分解器。判断下面的问题是否能拆成多个独立检索的子问题。

规则：
- 如果当前问题包含代词（它/这个/那个/第二个等）或省略了主语，先结合【对话历史】还原具体对象，再拆解。
- 如果问题包含多个方面/需要回答多个要点，最多拆成 {self.max_sub_questions} 个子问题。
- 如果问题本身是单点问题，原样返回（结果只有一个元素）。
- 只输出 JSON 数组，不要任何额外文字。

示例：
问题：RAG 的优缺点是什么？  → ["RAG 的优点","RAG 的缺点"]
问题：什么是 RAG？  → ["什么是 RAG"]

{history_block}问题：{query}"""
        try:
            raw = self.llm.chat(
                [{"role": "user", "content": prompt}],
                stream=False,
                temperature=0,
            ).strip()
            sub_queries = self._parse_json_list(raw)
            logger.info(f"问题分解: {query[:20]}... -> {sub_queries}")
            return sub_queries
        except Exception as e:
            logger.warning(f"问题分解失败，退回原问题: {e}")
            return [query]

    def rewrite(self, query: str, intent: str, history: str = "") -> List[str]:
        """把用户问题改写成语义相同的专业检索词（单点问题也改写）；失败退回原句

        :param history: 最近几轮对话历史，用于补全追问中的指代与省略；空串表示首轮
        """
        # 闲聊不改写
        if intent == "chitchat":
            return [query]
        history_block = self._history_block(history)
        prompt = f"""你是一个查询改写专家。把用户的问题改写成语义相同、更利于知识库检索的专业查询词。

规则：
- 如果当前问题包含代词（它/这个/那个/第二个等）或省略了主语，必须先结合【对话历史】还原具体对象再改写，禁止输出"它的缺点"这类指代不明的查询词。
- 最多改写为 {self.max_sub_questions} 个专业查询词
- 即使用户问题是单点问题，也要改写成更专业、更明确的检索表述（口语转术语）
- 不要改变问题的核心语义
- 只输出 JSON 数组，不要任何额外文字

示例：
问题：rag是什么  → ["RAG 的定义","RAG 的工作原理"]
问题：向量数据库是啥  → ["向量数据库的概念","向量数据库的核心特性"]
问题：怎么把文档弄进知识库  → ["向知识库添加文档的方法"]

{history_block}问题：{query}"""
        try:
            raw = self.llm.chat(
                [{"role": "user", "content": prompt}],
                stream=False,
                temperature=0,
            ).strip()
            rewritten = self._parse_json_list(raw)
            logger.info(f"查询改写: {query[:20]}... -> {rewritten}")
            return rewritten
        except Exception as e:
            logger.warning(f"查询改写失败，退回原问题: {e}")
            return [query]

    # ---------- Prompt 辅助 ----------
    @staticmethod
    def _history_block(history: str) -> str:
        """把对话历史包装成 prompt 片段；空串返回空串，保证首轮 prompt 与原来一致"""
        if not history:
            return ""
        return f"""【对话历史】（仅用于补全当前问题的指代与省略，不要回答历史内容）
{history}

"""

    # ---------- 解析辅助 ----------
    def _match_intent(self, raw: str) -> str:
        """从 LLM 输出中提取合法意图，失败返回安全默认值"""
        text = raw.strip().strip("。").lower()
        for intent in INTENTS:
            if text == intent or intent in text:
                return intent
        logger.warning(f"未识别的意图输出: {raw!r}，使用 {_DEFAULT_INTENT}")
        return _DEFAULT_INTENT

    def _parse_json_list(self, raw: str) -> List[str]:
        """把 LLM 输出解析成字符串列表；失败抛异常由上层兜底"""
        text = raw.strip()
        # 去除 ```json 围栏
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:]
                text = text.lstrip()
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"期望 JSON 数组，得到: {type(data).__name__}")
        items = []
        for item in data:
            s = str(item).strip()
            if s:
                items.append(s)
        if not items:
            raise ValueError("子问题列表为空")
        # 裁剪到 max_sub_questions
        return items[: self.max_sub_questions]
