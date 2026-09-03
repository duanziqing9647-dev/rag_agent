# Agent 系统错误处理与容错

## Agent 系统的常见错误

### 1. LLM 输出格式错误
LLM 没有按照预期格式输出 Thought/Action/Final Answer

### 2. 工具调用失败
网络超时、API 限流、工具内部错误

### 3. 参数解析错误
LLM 传递的参数类型不正确、缺少必需参数

### 4. 上下文溢出
对话历史超过 context window 限制

### 5. 死循环
Agent 陷入重复调用相同工具的循环

### 6. 外部依赖不可用
向量数据库连接失败、LLM API 服务中断

## 错误处理策略

### 1. LLM 输出解析

#### 问题示例
```
Thought: 我需要搜索信息
Action: search_knowledge_base
Action Input: {"query": "RAG"  # 缺少右括号
```

#### 解决方案：宽容解析
```python
import re
import json

def parse_llm_output(output: str):
    """宽容解析 LLM 输出"""
    
    # 提取 Thought
    thought_match = re.search(r'Thought:\s*(.+?)(?=Action:|Final Answer:|$)', output, re.DOTALL)
    thought = thought_match.group(1).strip() if thought_match else ""
    
    # 检查是否为最终答案
    if "Final Answer:" in output:
        answer_match = re.search(r'Final Answer:\s*(.+)', output, re.DOTALL)
        return {
            "type": "final_answer",
            "thought": thought,
            "answer": answer_match.group(1).strip() if answer_match else ""
        }
    
    # 提取 Action
    action_match = re.search(r'Action:\s*(\w+)', output)
    if not action_match:
        return {
            "type": "error",
            "message": "未找到 Action"
        }
    
    action = action_match.group(1)
    
    # 提取 Action Input
    input_match = re.search(r'Action Input:\s*({.+?}|\[.+?\]|".+?"|.+?)(?=\n|$)', output, re.DOTALL)
    if not input_match:
        return {
            "type": "error",
            "message": "未找到 Action Input"
        }
    
    action_input_str = input_match.group(1).strip()
    
    # 尝试解析 JSON
    try:
        # 修复常见的 JSON 错误
        action_input_str = fix_json(action_input_str)
        action_input = json.loads(action_input_str)
    except json.JSONDecodeError:
        # 如果不是 JSON，尝试作为字符串处理
        action_input = {"input": action_input_str}
    
    return {
        "type": "action",
        "thought": thought,
        "action": action,
        "action_input": action_input
    }

def fix_json(s: str) -> str:
    """修复常见的 JSON 格式错误"""
    # 补全缺失的引号
    s = re.sub(r'(\w+):', r'"\1":', s)
    # 补全缺失的右括号
    if s.count('{') > s.count('}'):
        s += '}'
    if s.count('[') > s.count(']'):
        s += ']'
    return s
```

### 2. 工具执行错误

#### Timeout 处理
```python
import signal
from contextlib import contextmanager

@contextmanager
def timeout(seconds):
    """超时上下文管理器"""
    def timeout_handler(signum, frame):
        raise TimeoutError()
    
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)

def safe_execute_tool(tool, **kwargs):
    """安全执行工具，带超时和异常处理"""
    try:
        with timeout(30):  # 30 秒超时
            result = tool.execute(**kwargs)
        return {
            "success": True,
            "result": result
        }
    except TimeoutError:
        return {
            "success": False,
            "error": "工具执行超时（30秒）"
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"工具执行失败：{str(e)}"
        }
```

#### 重试机制
```python
import time
from functools import wraps

def retry(max_attempts=3, delay=1, backoff=2):
    """重试装饰器"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            attempt = 0
            current_delay = delay
            
            while attempt < max_attempts:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    attempt += 1
                    if attempt >= max_attempts:
                        raise
                    
                    print(f"第 {attempt} 次尝试失败：{str(e)}")
                    print(f"等待 {current_delay} 秒后重试...")
                    time.sleep(current_delay)
                    current_delay *= backoff
            
        return wrapper
    return decorator

@retry(max_attempts=3, delay=1, backoff=2)
def call_llm_api(messages):
    """调用 LLM API，支持重试"""
    return openai.ChatCompletion.create(
        model="gpt-4",
        messages=messages
    )
```

### 3. 上下文管理

#### 滑动窗口
```python
class ContextManager:
    def __init__(self, max_tokens=4000):
        self.max_tokens = max_tokens
        self.messages = []
        self.system_prompt = None
    
    def add_message(self, role, content):
        self.messages.append({"role": role, "content": content})
        self._trim_if_needed()
    
    def _trim_if_needed(self):
        """如果超出限制，删除最早的消息（保留 system prompt）"""
        while self._count_tokens() > self.max_tokens:
            # 保留第一条（system prompt）
            if len(self.messages) > 1:
                self.messages.pop(1)  # 删除最早的非 system 消息
            else:
                break
    
    def _count_tokens(self):
        """估算 token 数量"""
        # 简化计算：中文 1 字 ≈ 2 tokens，英文 1 字 ≈ 0.25 tokens
        total = 0
        for msg in self.messages:
            content = msg["content"]
            chinese = len(re.findall(r'[\u4e00-\u9fff]', content))
            english = len(content) - chinese
            total += chinese * 2 + english * 0.25
        return int(total)
```

#### 对话摘要
```python
def summarize_history(messages, llm):
    """当历史过长时，总结前面的对话"""
    if len(messages) < 5:
        return messages
    
    # 总结前面的消息
    to_summarize = messages[1:-2]  # 保留 system prompt 和最近 2 条
    
    summary_prompt = f"""
    请总结以下对话的关键信息：
    
    {format_messages(to_summarize)}
    
    总结要点（保留关键事实和结论）：
    """
    
    summary = llm.generate(summary_prompt)
    
    # 构造新的历史
    return [
        messages[0],  # system prompt
        {"role": "system", "content": f"之前的对话摘要：{summary}"},
        messages[-2],  # 倒数第二条
        messages[-1]   # 最后一条
    ]
```

### 4. 死循环检测

```python
class LoopDetector:
    def __init__(self, max_same_action=3):
        self.action_history = []
        self.max_same_action = max_same_action
    
    def add_action(self, action, params):
        """记录新的 action"""
        self.action_history.append({
            "action": action,
            "params": params
        })
    
    def is_loop(self):
        """检测是否陷入循环"""
        if len(self.action_history) < self.max_same_action:
            return False
        
        # 检查最近 N 次是否都是相同的 action
        recent = self.action_history[-self.max_same_action:]
        first_action = recent[0]["action"]
        
        if all(a["action"] == first_action for a in recent):
            return True
        
        # 检查是否在两个 action 之间反复切换
        if len(self.action_history) >= 4:
            if (self.action_history[-1]["action"] == self.action_history[-3]["action"] and
                self.action_history[-2]["action"] == self.action_history[-4]["action"]):
                return True
        
        return False
    
    def suggest_recovery(self):
        """建议恢复策略"""
        if not self.action_history:
            return "继续执行"
        
        last_action = self.action_history[-1]["action"]
        return f"检测到循环：重复调用 {last_action}。建议：尝试其他工具或直接给出答案。"
```

### 5. 优雅降级

```python
class AgentWithFallback:
    def __init__(self, llm, tools):
        self.llm = llm
        self.tools = tools
        self.loop_detector = LoopDetector()
    
    def run(self, query):
        try:
            # 正常 ReAct 流程
            return self._react_loop(query)
        except ContextOverflowError:
            # 上下文溢出：总结历史
            self._summarize_context()
            return self._react_loop(query)
        except LLMAPIError:
            # LLM API 失败：使用简单的基于规则的回退
            return self._rule_based_fallback(query)
        except Exception as e:
            # 其他错误：返回友好的错误信息
            return f"抱歉，系统遇到错误：{str(e)}。请稍后重试。"
    
    def _react_loop(self, query):
        for i in range(self.max_iterations):
            response = self.llm.chat(...)
            parsed = parse_llm_output(response)
            
            if parsed["type"] == "error":
                # 解析失败：提示 LLM 重新输出
                self._add_correction_prompt()
                continue
            
            if parsed["type"] == "final_answer":
                return parsed["answer"]
            
            # 检测循环
            self.loop_detector.add_action(
                parsed["action"],
                parsed["action_input"]
            )
            if self.loop_detector.is_loop():
                # 打断循环
                return self._force_answer()
            
            # 执行工具
            tool_result = safe_execute_tool(...)
            ...
    
    def _force_answer(self):
        """强制要求 LLM 基于当前信息给出答案"""
        prompt = """
        你已经多次调用相同的工具。
        请基于目前获得的信息，直接给出 Final Answer。
        如果信息不足，请说明哪些信息缺失。
        """
        return self.llm.generate(prompt)
    
    def _rule_based_fallback(self, query):
        """简单的规则回退"""
        # 尝试直接检索知识库
        results = self.rag_engine.search(query)
        if results:
            return f"根据知识库搜索：{results[0].content[:200]}..."
        return "抱歉，当前无法回答您的问题，请稍后重试。"
```

## 日志和监控

```python
import logging
from datetime import datetime

class AgentLogger:
    def __init__(self, log_file="agent.log"):
        logging.basicConfig(
            filename=log_file,
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger("Agent")
    
    def log_iteration(self, iteration, thought, action, result):
        """记录每次迭代"""
        self.logger.info(f"Iteration {iteration}")
        self.logger.info(f"Thought: {thought}")
        self.logger.info(f"Action: {action}")
        self.logger.info(f"Result: {result[:100]}...")
    
    def log_error(self, error_type, details):
        """记录错误"""
        self.logger.error(f"{error_type}: {details}")
    
    def log_metrics(self, query, latency, tokens_used, iterations):
        """记录性能指标"""
        self.logger.info(f"Query: {query}")
        self.logger.info(f"Latency: {latency}s")
        self.logger.info(f"Tokens: {tokens_used}")
        self.logger.info(f"Iterations: {iterations}")
```

## 最佳实践

1. **预期错误**：假设任何外部调用都可能失败
2. **宽容解析**：对 LLM 输出采用宽容解析策略
3. **快速失败**：遇到致命错误立即停止，避免浪费资源
4. **优雅降级**：提供多层回退方案
5. **详细日志**：记录每个步骤，便于调试
6. **用户友好**：错误信息要对用户友好，不要暴露技术细节
7. **监控告警**：关键指标（错误率、延迟）超过阈值时告警
