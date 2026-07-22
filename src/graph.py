import json
from typing import Literal

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from react_agent.config import get_model
from react_agent.prompts import AGENT_PROMPT
from react_agent.state import AgentState
from react_agent.tools import build_tools


def build_graph():
    """Build and compile the ReAct workflow."""
    model = get_model()
    tools = build_tools(model)
    tools_by_name = {item.name: item for item in tools}
    agent_chain = AGENT_PROMPT | model.bind_tools(tools)

    def call_agent(state: AgentState) -> dict:
        response = agent_chain.invoke({"messages": state["messages"]})
        return {"messages": [response]}

    def call_tools(state: AgentState) -> dict:
        last_message = state["messages"][-1]
        if not isinstance(last_message, AIMessage):
            raise TypeError("Tool node expected an AIMessage.")

        outputs: list[ToolMessage] = []
        for call in last_message.tool_calls:
            tool_name = call["name"]
            if tool_name not in tools_by_name:
                result = {"error": f"Unknown tool: {tool_name}"}
            else:
                try:
                    result = tools_by_name[tool_name].invoke(call["args"])
                except Exception as error:
                    result = {"error": str(error)}
            content = result if isinstance(result, str) else json.dumps(result)
            outputs.append(
                ToolMessage(content=content, name=tool_name, tool_call_id=call["id"])
            )
        return {"messages": outputs}

    def route(state: AgentState) -> Literal["tools", "__end__"]:
        last_message = state["messages"][-1]
        return "tools" if isinstance(last_message, AIMessage) and last_message.tool_calls else END

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", call_agent)
    workflow.add_node("tools", call_tools)
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    workflow.add_edge("tools", "agent")
    return workflow.compile()
