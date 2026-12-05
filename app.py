
import streamlit as st
from rag_engine import process_pdfs, create_vector_store
from agent import ask_agent

st.set_page_config(
    page_title="KnowSphere AI",
    page_icon="📚",
    layout="wide"
)

st.title("📚 KnowSphere AI")
st.subheader("Your Intelligent AI Assistant")

st.write(
    "Upload PDF documents, ask questions, search the web, "
    "and perform calculations using AI."
)

# Initialize session state
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# Sidebar
with st.sidebar:
    st.header("📄 Document Upload")

    uploaded_files = st.file_uploader(
        "Upload your PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Process Documents", use_container_width=True):
        if uploaded_files:
            with st.spinner("Processing your documents..."):
                try:
                    documents = process_pdfs(uploaded_files)

                    if documents:
                        st.session_state.vector_store = create_vector_store(
                            documents
                        )

                        st.session_state.messages = []
                        st.session_state.chat_history = []

                        st.success("Documents processed successfully!")

                    else:
                        st.warning("No readable content found in the PDFs.")

                except Exception as e:
                    st.error(f"Error processing documents: {e}")
        else:
            st.warning("Please upload at least one PDF.")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()


# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat interface
if st.session_state.vector_store is None:
    st.info("👈 Upload a PDF and click Process Documents to get started.")

else:
    user_question = st.chat_input(
        "Ask about your documents, search the web, or calculate..."
    )

    if user_question:

        st.session_state.messages.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("KnowSphere AI is thinking..."):
                try:
                    raw_answer = ask_agent(
                        user_question,
                        st.session_state.chat_history
                    )

                    # Convert Gemini text blocks into displayable text
                    if isinstance(raw_answer, list):
                        answer = "\n".join(
                            block.get("text", "")
                            if isinstance(block, dict)
                            else str(block)
                            for block in raw_answer
                        )
                    else:
                        answer = str(raw_answer)

                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                    # Update conversational memory
                    st.session_state.chat_history.append({
                        "role": "user",
                        "content": user_question
                    })

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:
                    st.error(f"Something went wrong: {e}")
