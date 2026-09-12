"""
工具执行器
负责工具的注册、调用和结果返回

设计原则：
- 工具是函数的封装，包含名称、描述、参数定义和执行逻辑
- 支持 JSON Schema 参数定义，方便 LLM 理解工具用法
- 统一错误处理，避免工具执行失败导致 Agent 崩溃
"""
from typing import Dict, Callable, Any, Optional
import json
from utils.logger import get_logger
from utils.exceptions import ToolNotFoundError, ToolExecutionError, ToolTimeoutError
from utils.retry import retry_on_failure

# 获取日志记录器
logger = get_logger(__name__)


class ToolExecutor:
    """工具执行器类"""
    
    def __init__(self):
        """初始化工具执行器"""
        self.tools: Dict[str, Dict] = {}
    
    def register(self, name: str, func: Callable, description: str, 
                 parameters: Optional[Dict] = None):
        """
        注册工具
        
        :param name: 工具名称（唯一标识）
        :param func: 工具函数（接受关键字参数，返回任意类型）
        :param description: 工具描述（告诉 LLM 这个工具的作用）
        :param parameters: 工具参数定义（JSON Schema 格式，可选），让 LLM 知道工具需要什么参数
        
        示例：
            def search(query: str) -> str:
                return f"搜索结果：{query}"
            
            executor.register(
                name="search",
                func=search,
                description="在互联网上搜索信息",
                parameters={"query": "搜索关键词（字符串）"}
            )
        """
        # 如果没有提供参数定义，默认为空
        if parameters is None:
            parameters = {}
        
        self.tools[name] = {
            "name": name,
            "function": func,
            "description": description,
            "parameters": parameters
        }
        logger.info(f"工具已注册: {name}")
    
    @retry_on_failure(exceptions=(ToolExecutionError,))
    def execute(self, tool_name: str, args: Any) -> str:
        """
        执行工具
        
        :param tool_name: 工具名称
        :param args: 工具参数（支持字典或单个值）
        :return: 执行结果（字符串）
        
        参数格式支持：
        - 字典: {"query": "什么是 RAG"}
        - 单个值: "什么是 RAG" (自动适配单参数工具)
        """
        # 检查工具是否存在
        if tool_name not in self.tools:
            available = ", ".join(self.tools.keys()) if self.tools else "无"
            raise ToolNotFoundError(
                f"工具 '{tool_name}' 不存在",
                context={
                    "tool_name": tool_name,
                    "available_tools": list(self.tools.keys())
                }
            )
        
        try:
            tool_info = self.tools[tool_name]
            func = tool_info["function"]
            
            # 处理 None 参数 - 将其转换为空字典
            if args is None:
                args = {}
            
            # 兼容处理：如果 args 不是字典，尝试自动适配
            if isinstance(args, dict):
                # 获取函数的参数签名，只传递函数实际需要的参数
                import inspect
                sig = inspect.signature(func)
                # 过滤args，只保留函数接受的参数
                filtered_args = {
                    k: v for k, v in args.items() 
                    if k in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD 
                        for p in sig.parameters.values()
                    )
                }
                result = func(**filtered_args)
            else:
                # 单参数工具（如 search(query)）
                result = func(args)
            
            # 将结果转为字符串
            if isinstance(result, str):
                return result
            else:
                return json.dumps(result, ensure_ascii=False, indent=2)
        
        except TypeError as e:
            tool_params = json.dumps(tool_info["parameters"], ensure_ascii=False, indent=2)
            raise ToolExecutionError(
                f"工具参数错误",
                context={
                    "tool_name": tool_name,
                    "expected_parameters": tool_info["parameters"],
                    "provided_args": args,
                    "error": str(e)
                }
            )
        except TimeoutError as e:
            raise ToolTimeoutError(
                f"工具执行超时",
                context={
                    "tool_name": tool_name,
                    "args": args
                }
            )
        except Exception as e:
            raise ToolExecutionError(
                f"工具执行失败: {str(e)}",
                context={
                    "tool_name": tool_name,
                    "args": args,
                    "error_type": type(e).__name__
                }
            )
    
    def get_tool_descriptions(self) -> str:
        """
        获取所有工具的描述（用于 Prompt）
        :return: 工具描述文本
        """
        if not self.tools:
            return "没有可用工具"
        
        descriptions = []
        for tool in self.tools.values():
            params_desc = json.dumps(tool["parameters"], ensure_ascii=False)
            descriptions.append(
                f"工具名称: {tool['name']}\n"
                f"功能描述: {tool['description']}\n"
                f"参数格式: {params_desc}"
            )
        
        return "\n\n".join(descriptions)
    
    def list_tools(self) -> list:
        """列出所有已注册的工具名称"""
        return list(self.tools.keys())
