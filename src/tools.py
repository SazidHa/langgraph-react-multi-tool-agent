import ast
import json
import math
import operator
import os
import re
from typing import Any

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from tavily import TavilyClient


@tool
def web_search(query: str) -> str:
    """Search the public web for current information, weather, or news."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return json.dumps({"error": "TAVILY_API_KEY is not configured."})

    response = TavilyClient(api_key=api_key).search(
        query=query,
        search_depth="advanced",
        max_results=5,
        include_answer=True,
    )
    results = [
        {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "content": item.get("content", ""),
            "published_date": item.get("published_date"),
        }
        for item in response.get("results", [])
    ]
    return json.dumps(
        {"answer": response.get("answer"), "results": results},
        ensure_ascii=False,
    )


@tool
def recommend_clothing(weather: str) -> str:
    """Recommend clothing from a supplied weather description or temperature."""
    text = weather.lower()
    match = re.search(r"(-?\d+(?:\.\d+)?)\s*°?\s*([cf])?", text)
    temperature_c = None
    if match:
        value = float(match.group(1))
        unit = (match.group(2) or "c").lower()
        temperature_c = (value - 32) * 5 / 9 if unit == "f" else value

    items: list[str] = []
    if any(word in text for word in ("rain", "shower", "storm", "wet")):
        items.append("a raincoat or umbrella and water-resistant shoes")
    if any(word in text for word in ("snow", "freezing")) or (
        temperature_c is not None and temperature_c <= 5
    ):
        items.append("a warm coat, layers, and closed shoes")
    elif temperature_c is not None and temperature_c >= 28:
        items.append("light clothing, a hat, sunscreen, and water")
    elif temperature_c is not None and temperature_c <= 15:
        items.append("a jumper or light jacket")
    else:
        items.append("comfortable layers and a light jacket if needed")

    return "Consider " + "; plus ".join(items) + "."


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        return _BINARY_OPERATORS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and not node.keywords
    ):
        return _FUNCTIONS[node.func.id](*[_evaluate(arg) for arg in node.args])
    raise ValueError("Unsupported expression")


@tool
def calculator(expression: str) -> str:
    """Safely calculate an arithmetic expression such as 0.15*250+sqrt(144)."""
    try:
        tree = ast.parse(expression, mode="eval")
        return str(_evaluate(tree))
    except (SyntaxError, TypeError, ValueError, ZeroDivisionError, OverflowError) as error:
        return f"Calculation error: {error}"


def build_news_summarizer(model: ChatOpenAI):
    """Create a tool that summarises raw news search results."""

    @tool
    def summarize_news(news_content: str) -> str:
        """Summarise up to three news articles from raw search-result content."""
        prompt = f"""Summarise up to three distinct news articles from the content below.
For each, give headline, publication date (or 'not available'), source, URL,
and two concise main points. Use only supplied content; do not invent facts.

CONTENT:
{news_content[:24000]}
"""
        return str(model.invoke(prompt).content)

    return summarize_news


def build_tools(model: ChatOpenAI) -> list[Any]:
    """Return all tools available to the agent."""
    return [web_search, recommend_clothing, calculator, build_news_summarizer(model)]
