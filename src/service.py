from langchain_core.messages import HumanMessage

from react_agent.graph import build_graph


def ask_agent(question: str) -> str:
    """Run one user question through the ReAct graph."""
    if not question.strip():
        raise ValueError("Question cannot be empty.")
    result = build_graph().invoke(
        {"messages": [HumanMessage(content=question.strip())]},
        config={"recursion_limit": 20},
    )
    return str(result["messages"][-1].content)
