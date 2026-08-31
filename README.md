# 🧠 TalkToPDF — RAG-Based Knowledge Assistant

## **Objective**

This project is a **RAG-Based Knowledge Assistant** that enables intelligent search and question-answering across uploaded PDF documents using **Retrieval-Augmented Generation (RAG)** powered by **Google's Gemini LLM**.

The system processes uploaded PDF documents, retrieves relevant information using **E5 Embeddings and ChromaDB**, and generates concise, context-aware answers using Gemini.

A **semantic routing layer** analyzes each user query and selects the appropriate information source based on the type of question.

The system can use:

- 📄 **PDF/RAG** for information from uploaded documents
- 🌐 **Web Search** for current and recent information
- 🧠 **Gemini LLM** for final answer generation

The goal is to provide a flexible conversational knowledge assistant that can select the appropriate information source and generate relevant answers through a single interface.

---

## **Scope of Work**

- **Input:** User uploads one or more PDF files.

- **Process:** PDFs are converted into text chunks, E5 embeddings are generated, and the vectors are stored in **ChromaDB**.

- **RAG:** Relevant information is retrieved from the PDFs using semantic search and provided to **Gemini** to generate the answer.

- **Semantic Router:** The router analyzes the user's question using E5 embeddings and semantic similarity and decides whether the question should use **PDF retrieval or Web Search**.

- **PDF Tool:** Handles PDF-related questions and retrieves relevant information from **ChromaDB**.

- **Web Tool:** Handles Web-related questions and retrieves current information using **DuckDuckGo Search (DDGS)**.

- **Output:** The retrieved information is passed to **Gemini**, which generates the final answer.

- **Frontend:** **Streamlit** provides the PDF upload, chat interface, chat history, and download options.

---

## **Technical Expectations**

- **Backend & Retrieval:**
  - Uses **LangChain** for RAG and LLM integration
  - Uses **E5 Embeddings** for generating semantic vectors
  - Uses **ChromaDB** for vector storage and document retrieval
  - Uses **Gemini API** for final answer generation
  - Uses **Semantic Routing** to select the appropriate PDF or Web path
  - Uses **DDGS Web Search** for current and external information
  - Uses separate **PDF and Web Tools** for modular search

- **Frontend:**
  - Built using **Streamlit**
  - Supports multiple PDF uploads
  - Provides conversational question-answering
  - Includes chat history
  - Provides export options (**TXT**, **JSON**, **PDF**)

- **Environment:**
  - Store your API key in `.streamlit/secrets.toml`

```toml
GEMINI_API_KEY = "your_api_key_here"
---

## **Deliverables**

- GitHub repository containing the complete source code
- Working Streamlit application
- PDF-based RAG question answering
- E5 embedding-based semantic search
- ChromaDB vector storage and retrieval
- Semantic PDF/Web query routing
- PDF Search Tool
- Web Search Tool using DDGS
- Gemini-based answer generation
- Chat history
- TXT, JSON, and PDF chat export

---

## **Example Run**
1. Clone the Repository

git clone https://github.com/sneha-kurra/Knowledge-base-Search-Engine.git

2. Go to the Project Folder

cd Knowledge-base-Search-Engine

3. Start the Streamlit Application

streamlit run qa_app.py

### **1. Clone the Repository**

```bash
git clone https://github.com/sneha-kurra/Knowledge-base-Search-Engine.git