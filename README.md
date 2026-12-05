# 📚 KnowSphere AI

### Your Intelligent Document-Based AI Assistant

KnowSphere AI is an AI-powered document assistant that allows users to upload PDF documents and ask questions about their content. It uses Retrieval-Augmented Generation (RAG), Google Gemini AI, and intelligent tools to provide relevant answers.

## 🚀 Features

- **PDF Upload:** Upload PDF documents for analysis.
- **Document Question Answering:** Ask questions and retrieve answers from uploaded documents.
- **RAG Pipeline:** Uses document chunking, embeddings, and vector search.
- **AI Agent:** Selects appropriate tools based on the user's query.
- **Web Search:** Retrieves information from the web.
- **Calculator:** Performs mathematical calculations.
- **Interactive Interface:** Built with Streamlit.
- **Chat History:** Maintains conversation context during a session.

## 🛠️ Technologies Used

- Python
- Streamlit
- LangChain
- Google Gemini AI
- Hugging Face Sentence Transformers
- ChromaDB
- PyPDF
- DuckDuckGo Search
- NumExpr

## 🏗️ Project Structure

```text
KnowSphere-AI/
│
├── app.py
├── agent.py
├── rag_engine.py
├── tools.py
├── requirements.txt
├── .gitignore
├── .env
└── chroma_db/
```

`.env`, `.venv`, and `chroma_db/` are excluded from Git tracking.

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Shamiksha-S/KnowSphere-AI.git
cd KnowSphere-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the Gemini API key

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Replace the placeholder with your own Gemini API key. Never upload this file to GitHub.

### 6. Run the application

```bash
streamlit run app.py
```

## 💡 How It Works

1. Upload a PDF document.
2. The application extracts text from the PDF.
3. Text is split into smaller chunks.
4. Hugging Face embeddings convert chunks into vectors.
5. ChromaDB stores the vectors for retrieval.
6. The AI agent uses document search, web search, or calculator tools depending on the question.
7. Google Gemini generates the response.

## 🎯 Project Objective

The objective of KnowSphere AI is to make document-based information retrieval easier through Generative AI, Retrieval-Augmented Generation, and tool-assisted AI agents.

## 👩‍💻 Author

**Shamiksha S**

GitHub: [Shamiksha-S](https://github.com/Shamiksha-S)

---

*Built as part of the Generative AI & LLMs Internship.*