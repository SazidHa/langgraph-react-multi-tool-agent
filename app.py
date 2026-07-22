# What is ReAct?
# ReAct stands for Reasoning + Acting. It's a framework that combines:

# Reasoning: The agent thinks through problems step by step, maintaining an internal dialogue about what it needs to do.
# Acting: The agent can use external tools (search engines, calculators, APIs) to gather information or perform actions.
# Observing: The agent processes the results from its actions and incorporates them into its reasoning.

# Requirements:
# !pip install -U langgraph langchain-openai# %%capture
# !pip install langgraph==0.3.34 langchain-openai==0.3.14 langchainhub==0.1.21 langchain==0.3.24 pygraphviz==1.14 langchain-community==0.3.23
import warnings 
warnings.filterwarnings('ignore')

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.tools import tool
import os
import json

os.environ["TAVILY_API_KEY"] = "Your_Tavily_API_Key"  # Replace with your actual Tavily API key

# Initialize the Tavily search tool
search = TavilySearchResults()

@tool
def search_tool(query: str):
    """
    Search the web for information using Tavily API.

    :param query: The search query string
    :return: Search results related to the query
    """
    return search.invoke(query)

search_tool.invoke("What's the weather like in Brisbane today?")

@tool
def recommend_clothing(weather: str) -> str:
    """
    Returns a clothing recommendation based on the provided weather description.

    This function examines the input string for specific keywords or temperature indicators 
    (e.g., "snow", "freezing", "rain", "85°F") to suggest appropriate attire. It handles 
    common weather conditions like snow, rain, heat, and cold by providing simple and practical 
    clothing advice.

    :param weather: A brief description of the weather (e.g., "Overcast, 64.9°F")
    :return: A string with clothing recommendations suitable for the weather
    """
    weather = weather.lower()
    if "snow" in weather or "freezing" in weather:
        return "Wear a heavy coat, gloves, and boots."
    elif "rain" in weather or "wet" in weather:
        return "Bring a raincoat and waterproof shoes."
    elif "hot" in weather or "85" in weather:
        return "T-shirt, shorts, and sunscreen recommended."
    elif "cold" in weather or "50" in weather:
        return "Wear a warm jacket or sweater."
    else:
        return "A light jacket should be fine."
    
tools=[search_tool,recommend_clothing]

tools_by_name={ tool.name:tool for tool in tools}

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

model = ChatOpenAI(model="gpt-4o-mini")

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage,SystemMessage

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a helpful AI assistant that thinks step-by-step and uses tools when needed.

When responding to queries:
1. First, think about what information you need
2. Use available tools if you need current data or specific capabilities  
3. Provide clear, helpful responses based on your reasoning and any tool results

Always explain your thinking process to help users understand your approach.
"""),
    MessagesPlaceholder(variable_name="scratch_pad")
])

model_react=chat_prompt|model.bind_tools(tools)

from typing import (Annotated,Sequence,TypedDict)
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    """The state of the agent."""

    # add_messages is a reducer
    # See https://langchain-ai.github.io/langgraph/concepts/low_level/#reducers
    messages: Annotated[Sequence[BaseMessage], add_messages]


# Example conversation flow:
state: AgentState = {"messages": []}

# append a message using the reducer properly
state["messages"] = add_messages(state["messages"], [HumanMessage(content="Hi")])
print("After greeting:", state["messages"])

# add another message (e.g. a question)
state["messages"] = add_messages(state["messages"], [HumanMessage(content="Weather in NYC?")])
print("After question:", state)


dummy_state: AgentState = {
    "messages": [HumanMessage( "What's the weather like in Zurich, and what should I wear based on the temperature?")]}

response = model_react.invoke({"scratch_pad":dummy_state["messages"]})

dummy_state["messages"]=add_messages(dummy_state["messages"],[response])

tool_call = response.tool_calls[-1]
print("Tool call:", tool_call)

tool_result = tools_by_name[tool_call["name"]].invoke(tool_call["args"])
print("Tool result preview:", tool_result[0]['title'])

tool_message = ToolMessage(
    content=json.dumps(tool_result),
    name=tool_call["name"],
    tool_call_id=tool_call["id"]
)
dummy_state["messages"] = add_messages(dummy_state["messages"], [tool_message])


response = model_react.invoke({"scratch_pad": dummy_state["messages"]})
dummy_state['messages'] = add_messages(dummy_state['messages'], [response])

# check if the model wants to use another tool
if response.tool_calls:
    tool_call = response.tool_calls[0]
    tool_result = tools_by_name[tool_call["name"]].invoke(tool_call["args"])
    tool_message = ToolMessage(
        content=json.dumps(tool_result),
        name=tool_call["name"],
        tool_call_id=tool_call["id"]
    )
    dummy_state['messages'] = add_messages(dummy_state['messages'], [tool_message])


response = model_react.invoke({"scratch_pad": dummy_state["messages"]})
print("Final response generated:", response.content is not None)
print("More tools needed:", bool(response.tool_calls))

def tool_node(state: AgentState):
    """Execute all tool calls from the last message in the state."""
    outputs = []
    for tool_call in state["messages"][-1].tool_calls:
        tool_result = tools_by_name[tool_call["name"]].invoke(tool_call["args"])
        outputs.append(
            ToolMessage(
                content=json.dumps(tool_result),
                name=tool_call["name"],
                tool_call_id=tool_call["id"],
            )
        )
    return {"messages": outputs}


def call_model(state: AgentState):
    """Invoke the model with the current conversation state."""
    response = model_react.invoke({"scratch_pad": state["messages"]})
    return {"messages": [response]}

def should_continue(state: AgentState):
    """Determine whether to continue with tool use or end the conversation."""
    messages = state["messages"]
    last_message = messages[-1]
    # If there is no function call, then we finish
    if not last_message.tool_calls:
        return "end"
    # Otherwise if there is, we continue
    else:
        return "continue"
    
from langgraph.graph import StateGraph, END

# Define a new graph
workflow = StateGraph(AgentState)

# Define the two nodes we will cycle between
workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)

# Add edges between nodes
workflow.add_edge("tools", "agent")  # After tools, always go back to agent

# Add conditional logic
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "continue": "tools",  # If tools needed, go to tools node
        "end": END,          # If done, end the conversation
    },
)

# Set entry point
workflow.set_entry_point("agent")

# Compile the graph
graph = workflow.compile()

from IPython.display import Image, display

try:
    display(Image(graph.get_graph().draw_mermaid_png()))
except Exception:
    # This requires some extra dependencies and is optional
    pass


def print_stream(stream):
    """Helper function for formatting the stream nicely."""
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()

inputs = {"messages": [HumanMessage(content="What's the weather like in Brisbane, and what should I wear based on the temperature?")]}

print_stream(graph.stream(inputs, stream_mode="values"))



#     Args:
#         expression: A mathematical expression such as
#         "2 + 3 * 4", "sqrt(16)", or "sin(pi / 2)".

#     Returns:
#         The calculation result as a string.
#     """
#     try:
#         result = eval(
#             expression,
#             {"__builtins__": {}},
#             {
#                 "sqrt": math.sqrt,
#                 "sin": math.sin,
#                 "cos": math.cos,
#                 "tan": math.tan,
#                 "log": math.log,
#                 "log10": math.log10,
#                 "exp": math.exp,
#                 "pi": math.pi,
#                 "e": math.e,
#             },
#         )

#         return str(result)

#     except Exception as error:
#         return f"Calculation error: {error}"

# # TODO: Add calculator_tool to your tools list
# # TODO: Test with the agent: "What's 15% of 250 plus the square root of 144?"
# print(calculator_tool.invoke({"expression": "2 + 3 * 4"}))
# print(calculator_tool.invoke({"expression": "sqrt(16)"}))
# print(calculator_tool.invoke({"expression": "sin(pi / 2)"}))
# print(calculator_tool.invoke({"expression": "0.15 * 250 + sqrt(144)"}))


# @tool
# def news_summarizer_tool(news_content: str) -> str:
#     """
#     Summarize news search results into the top three articles.

#     Args:
#         news_content: Raw news content returned by a search tool.

#     Returns:
#         A formatted summary containing the headline, date,
#         source, and main points of up to three articles.
#     """
#     if not news_content or not news_content.strip():
#         return "No news content was provided."

#     prompt = f"""
# You are a news summarization assistant.

From the search results below, identify up to three of the most
relevant and recent news articles.

For each article, provide:

1. Headline
2. Publication date
3. Source
4. Two or three concise main points

Rules:
- Use only the information contained in the search results.
- Do not invent missing headlines, dates, sources, or facts.
- If a date is unavailable, write "Date not available".
- Remove duplicate articles.
- Keep the summary concise.
- Return no more than three articles.

# Use this format:

# Article 1
# Headline:
# Date:
# Source:
# Main points:
# - ...
# - ...

# Article 2
# Headline:
# Date:
# Source:
# Main points:
# - ...
# - ...

# Article 3
# Headline:
# Date:
# Source:
# Main points:
# - ...
# - ...

# Search results:
# {news_content}
# """

#     try:
#         response = llm.invoke(prompt)
#         return response.content.strip()

#     except Exception as error:
#         return f"News summarization error: {error}"


#         # Exercise 1 Test
# inputs = {"messages": [HumanMessage(content="Calculate 15% of 250 plus the square root of 144")]}
# print_stream(graph.stream(inputs, stream_mode="values"))


# # Exercise 2 Test  
# inputs = {"messages": [HumanMessage(content="Find recent AI news and summarize the top 3 articles")]}
# print_stream(graph.stream(inputs, stream_mode="values"))
