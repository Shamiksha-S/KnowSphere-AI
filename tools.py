
from langchain.tools import tool
import numexpr
import re


@tool
def calculator(expression: str) -> str:
    """
    Perform mathematical calculations.
    Use this tool for addition, subtraction, multiplication,
    division, percentages, and other basic mathematical expressions.
    """

    try:
        expression = expression.replace("^", "**")

        if not re.fullmatch(r"[0-9+\-*/().%\s]+", expression):
            return "Error: Only basic mathematical expressions are allowed."

        result = numexpr.evaluate(expression).item()

        return str(result)

    except Exception:
        return "Error: Invalid mathematical expression."
    
@tool
def document_search(query: str) -> str:
    """
    Search uploaded PDF documents for information relevant to the user's query.
    Use this tool when the user asks questions about uploaded documents.
    """

    try:
        from langchain_chroma import Chroma
        from rag_engine import embeddings

        vector_store = Chroma(
            collection_name="knowsphere",
            persist_directory="./chroma_db",
            embedding_function=embeddings
        )

        results = vector_store.similarity_search(query, k=5)

        if not results:
            return "No relevant information found in the uploaded documents."

        output = []

        for doc in results:
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "Unknown")

            output.append(
                f"Source: {source}, Page: {page}\n"
                f"Content: {doc.page_content}"
            )

        return "\n\n".join(output)

    except Exception as e:
        return f"Document search error: {str(e)}"
    
from langchain_community.tools import DuckDuckGoSearchRun


search_engine = DuckDuckGoSearchRun()


@tool
def web_search(query: str) -> str:
    """
    Search the internet for current information.
    Use this tool when the user needs information
    that is not available in uploaded PDF documents.
    """

    try:
        result = search_engine.run(query)

        if not result:
            return "No useful search results found."

        return result

    except Exception as e:
        return f"Web search error: {str(e)}"


