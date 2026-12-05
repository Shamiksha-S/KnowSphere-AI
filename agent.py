
from langchain.agents import create_agent
from rag_engine import llm
from tools import calculator, document_search, web_search


# Register all three custom tools
tools = [
    calculator,
    document_search,
    web_search
]


# Create the LangChain Agent
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="""
    You are KnowSphere AI, an intelligent AI assistant.

    You have access to three tools:

    1. Calculator:
       Use it for mathematical calculations.

    2. Document Search:
       Use it to answer questions about uploaded PDF documents.

    3. Web Search:
       Use it to search the internet for external information.

    Instructions:
    - Choose the appropriate tool based on the user's question.
    - Use document search for questions about uploaded documents.
    - Use web search for external or current information.
    - Use calculator for mathematical operations.
    - Never invent information.
    - Explain answers clearly and accurately.
    """
)


def ask_agent(question, chat_history=None):
    messages = []

    if chat_history:
        for message in chat_history[-6:]:
            messages.append({
                "role": message["role"],
                "content": message["content"]
            })

    messages.append({
        "role": "user",
        "content": question
    })

    response = agent.invoke({
        "messages": messages
    })

    return response["messages"][-1].content
