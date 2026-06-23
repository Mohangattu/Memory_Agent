# Memory Agent

A conversational AI agent built with **LangGraph** and **LangChain** that can remember information about the user across turns in a conversation.

## Features

- Automatically detects if a user message contains information worth remembering (name, goals, skills, etc.)
- Extracts and stores structured memory (name, goal, skills) from user messages
- Uses stored memories to personalize responses
- Persistent memory across conversation turns using LangGraph's `MemorySaver` checkpointer
- Powered by **Llama 3.3 70B** via Groq

## How It Works

The agent graph has three nodes:

```
START → memory_evaluator → (conditional) → save_memory → chatbot → END
                                        ↘               ↗
                                          → chatbot ───
```

1. **memory_evaluator** — Classifies whether the user message contains memorable info (YES/NO)
2. **save_memory** — If YES, extracts structured memory (name, goal, skills) as JSON and stores it in state
3. **chatbot** — Responds to the user using stored memories as context

## Project Structure

```
memory agent/
├── memory.py       # Main agent code
├── .env            # Environment variables (API keys)
└── README.md       # This file
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Mohangattu/Memory_Agent.git
cd Memory_Agent
```

### 2. Install dependencies

```bash
pip install langchain langchain-groq langgraph python-dotenv
```

### 3. Configure environment variables

Create a `.env` file in the root directory:

```
GROQ_API_KEY=your_groq_api_key_here
```

Get your free Groq API key at [console.groq.com](https://console.groq.com)

### 4. Run the agent

```bash
python memory.py
```

## Example Conversation

```
You: My name is Mohan
Bot: Nice to meet you, Mohan! How can I help you today?

You: I want to become an AI Engineer
Bot: That's a great goal, Mohan! Here are some steps to become an AI Engineer...

You: What is my name?
Bot: Your name is Mohan.
```

## Tech Stack

| Tool | Purpose |
|---|---|
| [LangGraph](https://github.com/langchain-ai/langgraph) | Agent graph orchestration |
| [LangChain](https://github.com/langchain-ai/langchain) | LLM abstractions |
| [Groq](https://groq.com/) | Fast LLM inference |
| [Llama 3.3 70B](https://groq.com/llama3/) | Underlying language model |
| [python-dotenv](https://pypi.org/project/python-dotenv/) | Environment variable management |

## Notes

- Each `thread_id` represents an isolated conversation. Memories are scoped per thread.
- The `.env` file is excluded from version control — never commit your API keys.
