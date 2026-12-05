
import os
import tempfile

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError(
        "Google API key not found. Please check your .env file."
    )


# Initialize HuggingFace Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.3
)


# STEP 1: Extract and Split PDF Documents
def process_pdfs(uploaded_files):

    documents = []

    for uploaded_file in uploaded_files:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name

        try:
            loader = PyPDFLoader(temp_path)
            pages = loader.load()

            # Preserve original PDF filename
            for page in pages:
                page.metadata["source"] = uploaded_file.name

            documents.extend(pages)

        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    # Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError(
            "No readable text found in the uploaded PDFs."
        )

    return chunks


# STEP 2: Create ChromaDB Vector Store
def create_vector_store(chunks):

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db",
        collection_name="knowsphere"
    )

    return vector_store


# STEP 3: Retrieve Documents and Generate Answers

def ask_question(vector_store, question, chat_history=None):
    if chat_history is None:
        chat_history = []

    history_text = ""

    for message in chat_history[-6:]:
        history_text += f"{message['role']}: {message['content']}\n"

    # Detect questions requiring complete information
    complete_query = any(
        word in question.lower()
        for word in ["all", "every", "list", "entire", "complete"]
    )

    if complete_query:
        docs = vector_store.get()
        documents = docs.get("documents", [])
        metadatas = docs.get("metadatas", [])

        retrieved_docs = []

        for content, metadata in zip(documents, metadatas):
            retrieved_docs.append(
                type("Document", (), {
                    "page_content": content,
                    "metadata": metadata or {}
                })()
            )

        docs = retrieved_docs

    else:
        retriever = vector_store.as_retriever(
            search_kwargs={"k": 8}
        )
        docs = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    prompt = f"""
You are KnowSphere AI, an intelligent document assistant.

Conversation History:
{history_text}

Document Context:
{context}

Current Question:
{question}

Instructions:
- Answer using the supplied document context.
- For questions asking for ALL items, examine the entire supplied context.
- Include every relevant project name, skill, or certification found.
- Do not omit items just because their descriptions are brief.
- Do not invent information.
- If information is unavailable, clearly say so.

Answer:
"""

    response = llm.invoke(prompt)

    if isinstance(response.content, list):
        answer = " ".join(
            item.get("text", "")
            for item in response.content
            if isinstance(item, dict)
        )
    else:
        answer = response.content

    sources = []

    for doc in docs:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")

        citation = f"{source} — Page {page}"

        if citation not in sources:
            sources.append(citation)

    return answer, sources
