"""
网页搜索工具
使用 DuckDuckGo 进行网页搜索
"""
from duckduckgo_search import DDGS
from typing import List, Dict


def search_web(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """
    执行网页搜索
    :param query: 搜索关键词
    :param max_results: 返回结果数量
    :return: 搜索结果列表
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        
        formatted_results = []
        for r in results:
            formatted_results.append({
                "title": r.get("title", ""),
                "body": r.get("body", ""),
                "href": r.get("href", "")
            })
        return formatted_results
    except Exception as e:
        print(f"⚠️  搜索失败: {e}")
        return []


def format_search_results(results: List[Dict[str, str]]) -> str:
    """
    格式化搜索结果为文本
    :param results: 搜索结果列表
    :return: 格式化后的文本
    """
    if not results:
        return "没有找到搜索结果"
    
    formatted = []
    for idx, result in enumerate(results, 1):
        formatted.append(f"{idx}. {result['title']}\n{result['body']}\n链接: {result['href']}")
    
    return "\n\n".join(formatted)
