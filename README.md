# 🧠 Agentic AI Knowledge Assistant

## **Objective**

This project is an **Agentic AI Knowledge Assistant** that enables intelligent search and question-answering across multiple PDF documents using
**Retrieval-Augmented Generation (RAG)** powered by **Google's Gemini LLM**.

The system processes uploaded PDF documents, retrieves relevant information using **FAISS vector search**, and generates concise, context-aware answers
using Gemini. An **agentic routing layer** analyzes each user query and selects the appropriate information source based on the type of question.

The system can use:

- 📄 **PDF/RAG** for information from uploaded documents
- 🌐 **Web Search** for current and recent information
- 🧠 **Gemini LLM** for general knowledge questions

The goal is to provide a flexible conversational knowledge assistant that can intelligently select the appropriate source and generate relevant
answers through a single interface.

---

## **Scope of Work**

- **Input:** User uploads one or more PDF files.
- **Process:** PDFs are converted into chunks, embeddings are generated,
  and the vectors are stored in a **FAISS** vector database.
- **RAG:** Relevant information is retrieved from the PDFs and provided
  to **Gemini** to generate the answer.
- **Agent:** The agent analyzes the question and decides whether to use
  **PDF RAG, Web Search, or Gemini directly**.
- **Web Search:** Used for current or recent information.
- **Output:** The system provides a relevant answer to the user's question.
- **Frontend:** **Streamlit** provides the PDF upload, chat interface,
  chat history, and download options.

---

## **Technical Expectations**

- **Backend & Retrieval:**
  - Uses **LangChain** + **FAISS** for document retrieval
  - Uses **Hugging Face Embeddings** for generating document vectors
  - Uses **Gemini API** for language understanding and answer generation
  - Uses **Agentic Routing** to select the appropriate response path
  - Uses **DDGS Web Search** for current information

- **Frontend:**
  - Built using **Streamlit**
  - Supports multiple PDF uploads
  - Includes persistent chat history
  - Provides export options (**TXT**, **JSON**, **PDF**)

- **Environment:**
  - Store your API key in `.streamlit/secrets.toml` under:

    ```toml
    [secrets]
    GEMINI_API_KEY = "your_api_key_here"
    ```


---

## **LLM Usage Guidance**

**Example Prompt:**

> “Using the uploaded documents, summarize and answer the following question succinctly.”

---

## **Deliverables**

- GitHub repository with all source files
  (`qa_app.py`, `retriever.py`, `llm.py`, `agent.py`, etc.)
- Working **Streamlit** application
- Agentic routing between **PDF RAG, Web Search, and Gemini**

---

## **Example Run**

Run in Git Bash:

### Clone the repository

```bash
git clone https://github.com/sneha-kurra/Knowledge-base-Search-Engine.git