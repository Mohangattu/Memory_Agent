from dotenv import load_dotenv
load_dotenv()
import json
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    memories: dict
    should_save: str  # fix 1: added missing state key


checkpointer = MemorySaver()

llm = ChatGroq(
    model="llama-3.3-70b-versatile"
)

MEMORY_PROMPT = """
You are a memory classifier.

Determine if the user message contains
information worth remembering.

Examples:

My name is Mohan -> YES
I like Python -> YES
I want to become an AI Engineer -> YES

Hello -> NO
How are you -> NO
Tell me a joke -> NO

Return only YES or NO.
"""

def memory_evaluator(state: State):
    message = state["messages"][-1].content

    # fix 2: use HumanMessage instead of plain string
    result = llm.invoke([HumanMessage(content=MEMORY_PROMPT + "\n\n" + message)])

    return {
        "should_save": result.content.strip()
    }


def route_memory(state: State):
    if state["should_save"] == "YES":
        return "save_memory"
    return "chatbot"


EXTRACT_PROMPT = """
Extract useful memory from the user message.

Return ONLY a valid JSON object with no extra text, no markdown, no code fences.

{
  "name": "",
  "goal": "",
  "skills": []
}
"""

def save_memory(state: State):
    memory = state.get("memories", {})

    user_message = state["messages"][-1].content

    # fix 2: use HumanMessage instead of plain string
    result = llm.invoke([HumanMessage(content=EXTRACT_PROMPT + "\n\n" + user_message)])

    # fix 3: strip markdown fences before parsing JSON
    raw = result.content.strip()
    raw = raw.strip("```json").strip("```").strip()

    try:
        extracted = json.loads(raw)
        # only update keys that have actual values
        extracted = {k: v for k, v in extracted.items() if v}
        memory.update(extracted)
    except json.JSONDecodeError:
        pass  # if LLM returns bad JSON, skip silently

    return {
        "memories": memory
    }


def chatbot(state: State):
    memories = state.get("memories", {})

    system_prompt = f"""
You are a helpful assistant.

User Memories:
{memories}

Use these memories when helpful.
"""

    # fix 4: use SystemMessage + full message list instead of string concatenation
    response = llm.invoke(
        [SystemMessage(content=system_prompt)] + list(state["messages"])
    )

    return {
        "messages": [response]
    }


# Creating the graph
graph_builder = StateGraph(State)

graph_builder.add_node("memory_evaluator", memory_evaluator)
graph_builder.add_node("save_memory", save_memory)
graph_builder.add_node("chatbot", chatbot)

graph_builder.add_edge(START, "memory_evaluator")

graph_builder.add_conditional_edges(
    "memory_evaluator",
    route_memory,
    {
        "save_memory": "save_memory",
        "chatbot": "chatbot"
    }
)

graph_builder.add_edge("save_memory", "chatbot")
graph_builder.add_edge("chatbot", END)

# Compile the graph with checkpointer for memory persistence
graph = graph_builder.compile(checkpointer=checkpointer)


# Chat loop
thread_id = "mohan"

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    result = graph.invoke(
        {
            "messages": [HumanMessage(content=user_input)]
        },
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    print("\nBot:", result["messages"][-1].content)
