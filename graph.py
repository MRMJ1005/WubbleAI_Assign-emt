from langchain.chat_models import init_chat_model
import os
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Literal, NotRequired
from langgraph.graph.message import add_messages
from langchain_community.tools import tool
from langchain_tavily import TavilySearch
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_community.tools import ArxivQueryRun
from langchain_community.utilities import ArxivAPIWrapper
from schema import Supervisor_Output
load_dotenv()

llm=init_chat_model(model="groq:openai/gpt-oss-120b",api_key=os.getenv("GROQ_API_KEY"))
llm1=init_chat_model(model="groq:openai/gpt-oss-120b",api_key=os.getenv("GROQ_API_KEY"))
llm2=init_chat_model(model="groq:openai/gpt-oss-120b",api_key=os.getenv("GROQ_API_KEY"))
llm3=init_chat_model(model="groq:openai/gpt-oss-120b",api_key=os.getenv("GROQ_API_KEY"))

# Defining the State of the Graph
class State(TypedDict):
    messages: Annotated[list, add_messages]
    user_query: str
    next_agent: NotRequired[
        Literal["arxiv_agent", "tavily_agent", "weather_agent", "self_sufficient"]
    ]

    tool_used: Literal["Tavily Search", "Arxiv Search", "Weather Research"]
    supervisor_reasoning: str
    total_input_tokens: int
    total_output_tokens: int

# Tools 
tavily_tool=TavilySearch(max_results=5)
arxiv_wrapper = ArxivAPIWrapper(
    top_k_results=3,
    doc_content_chars_max=1000
)
arxiv_tool = ArxivQueryRun(api_wrapper=arxiv_wrapper)

@tool
def weather_research_tool(location: str, research_context: str) -> dict:
    """
    Fetches current weather and climate data for a location.
    Useful when research involves climate, environmental, 
    or geographical context.
    """
    import requests
    
    
    geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={location}&count=1"
    geo = requests.get(geo_url).json()
    lat = geo["results"][0]["latitude"]
    lon = geo["results"][0]["longitude"]
    
    # Step 2: Fetch weather data
    weather_url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}"
        f"&current=temperature_2m,wind_speed_10m,precipitation"
        f"&daily=temperature_2m_max,precipitation_sum&timezone=auto"
    )
    data = requests.get(weather_url).json()
    
    return {
        "location": location,
        "current_temp_celsius": data["current"]["temperature_2m"],
        "wind_speed": data["current"]["wind_speed_10m"],
        "precipitation": data["current"]["precipitation"],
        "weekly_forecast": data["daily"]
    }
    
def supervisor_agent(state: State):
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_template("""
        You are a Supervisor agent. Your work is to tell which agent should be called next based on the user query.

        User query: {user_query}

        You have 3 agents:
        1. arxiv_agent → for research papers / arxiv
        2. tavily_agent → for web search
        3. weather_agent → for weather data

        Return ONLY one of:
        - arxiv_agent
        - tavily_agent
        - weather_agent
        - self_sufficient

        Do not explain.
        """)

    # Groq + gpt-oss: use json_schema (Structured Output API). Default function_calling
    # forces tool calls and triggers 400 when the model returns plain text instead.
    chain = prompt | llm.with_structured_output(Supervisor_Output, method="json_schema")

    result = chain.invoke({"user_query": state["user_query"]})
    # return {"next_agent": result.next_agent}
    return {"next_agent":result.next_agent}

#agents
arxiv_llm=llm1.bind_tools([arxiv_tool])
tavily_llm=llm2.bind_tools([tavily_tool])
weather_llm=llm3.bind_tools([weather_research_tool])

def arxiv_agent(state: State):
    return {"messages": [arxiv_llm.invoke(state["messages"])],"tool_used":"Arxiv Search"}


def tavily_agent(state: State):
    return {"messages": [tavily_llm.invoke(state["messages"])],"tool_used":"Tavily Search"}


def weather_agent(state: State):
    return {"messages": [weather_llm.invoke(state["messages"])],"tool_used":"Weather Research"}

# condition
def condition(state: State):
    n = state.get("next_agent")
    if n == "arxiv_agent":
        return "arxiv_agent"
    if n == "tavily_agent":
        return "tavily_agent"
    if n == "weather_agent":
        return "weather_agent"
    if n == "self_sufficient":
        return END
    return END

# def tool1_condition(state:State):
#     last_message = state["messages"][-1]

#     if hasattr(last_message, "tool_calls") and last_message.tool_calls:
#         return "arxiv_tool"

# def tool2_condition(state:State):
#     last_message = state["messages"][-1]

#     if hasattr(last_message, "tool_calls") and last_message.tool_calls:
#         return "tavily_tool"

# def tool3_condition(state:State):
#     last_message = state["messages"][-1]

#     if hasattr(last_message, "tool_calls") and last_message.tool_calls:
#         return "Weather_tool"

# # Creating the Graph
from langgraph.graph import StateGraph,START,END
from langgraph.prebuilt import ToolNode,tools_condition



builder=StateGraph(State)

builder.add_node("supervisor_agent",supervisor_agent)
builder.add_node("arxiv_agent",arxiv_agent)
builder.add_node("tavily_agent",tavily_agent)
builder.add_node("weather_agent",weather_agent)


builder.add_node("arxiv_tool", ToolNode([arxiv_tool]))
builder.add_node("tavily_tool", ToolNode([tavily_tool]))
builder.add_node("Weather_tool", ToolNode([weather_research_tool]))

builder.add_edge(START,"supervisor_agent")
builder.add_conditional_edges("supervisor_agent",condition,{
    "arxiv_agent":"arxiv_agent",
    "tavily_agent":"tavily_agent",
    "weather_agent":"weather_agent"
})

builder.add_conditional_edges(
    "arxiv_agent", tools_condition, {"tools": "arxiv_tool", END: END}
)
builder.add_conditional_edges(
    "tavily_agent", tools_condition, {"tools": "tavily_tool", END: END}
)
builder.add_conditional_edges(
    "weather_agent", tools_condition, {"tools": "Weather_tool", END: END}
)

builder.add_edge("arxiv_tool","arxiv_agent")
builder.add_edge("tavily_tool","tavily_agent")
builder.add_edge("Weather_tool","weather_agent")

graph=builder.compile()

# with open("graph.png","wb") as f:
#     f.write(graph.get_graph().draw_mermaid_png())


def run_graph(user_query:str):
    response=graph.invoke({"messages":[HumanMessage(content=user_query)],
                         "user_query":user_query})
    
    return response
    
    # return {
    #     "final_response":response["messages"][-1].content,
    #     # "total_input_tokens":response["messages"]["usage_metadata"]["input_tokens"],
    #     # "total_output_tokens":response["messages"]["usage_metadata"]["output_tokens"],
    #     # "tool_used":response["messages"]["tool_calls"][0]["name"],
    #     # "supervisor_reasoning":response["messages"][0]["additonal_kwargs"]["reasoning_content"]
    
    # }
    
if __name__=="__main__":
    print(run_graph("What is the weather in Tokyo"))