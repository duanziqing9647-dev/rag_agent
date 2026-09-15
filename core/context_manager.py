"""
上下文管理系统：记录对话上下文，注入到 Prompt 中

滑动窗口策略：保留最近 N 轮问答，注入到下一次提问的 Prompt 中。
抽象基类预留持久化演进口：将来换磁盘存储，调用方（ReActAgent）一行不改。
"""
from abc import ABC, abstractmethod
from collections import deque
from typing import Deque, List, Optional, Tuple


class BaseContextStrategy(ABC):
    """上下文管理策略抽象基类"""

    @abstractmethod
    def add(self, question: str, answer: str) -> None:
        """记录一轮问答"""

    @abstractmethod
    def get_context(self) -> str:
        """获取要注入 Prompt 的历史文本（无历史返回空串）"""

    @abstractmethod
    def clear(self) -> None:
        """清空记忆（新会话开始时调用）"""


class SlidingWindowContext(BaseContextStrategy):
    """滑动窗口实现：内存存储，deque 满自动丢最旧一轮"""

    def __init__(self, window_size: int = 5):
        self.window_size = window_size
        # deque(maxlen=N)：append 第 N+1 个时，最旧的自动被挤掉——滑动窗口语义天然成立
        self._turns: Deque[Tuple[str, str]] = deque(maxlen=window_size)

    def add(self, question: str, answer: str) -> None:
        self._turns.append((question, answer))

    def get_context(self) -> str:
        if not self._turns:
            return ""
        # 格式化成【对话历史】块，多轮之间空行分隔
        lines = [f"用户: {q}\n回答: {a}" for q, a in self._turns]
        return "【对话历史】（最近几轮，仅作上下文参考，不要重复回答历史内容）\n" + \
               "\n\n".join(lines)

    def clear(self) -> None:
        self._turns.clear()
