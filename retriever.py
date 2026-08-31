import hashlib
import os
import time
import torch
import streamlit as st
from uuid import uuid4

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


def get_chroma_retriever(
    pdf_path: str,
    allow_duplicate_version: bool = False
):
    """
    Create/load a ChromaDB vector store for an uploaded PDF.
    """

    # ============================================================
    # CHROMA DATABASE
    # ============================================================

    chroma_dir = "chroma_db"
    os.makedirs(chroma_dir, exist_ok=True)

    # ============================================================
    # CREATE FILE HASH
    # ============================================================

    with open(pdf_path, "rb") as f:
        file_bytes = f.read()

    if allow_duplicate_version:
        file_hash = hashlib.md5(
            file_bytes + str(time.time()).encode()
        ).hexdigest()
    else:
        file_hash = hashlib.md5(file_bytes).hexdigest()

    # ============================================================
    # E5 EMBEDDINGS
    # ============================================================

    device = "cuda" if torch.cuda.is_available() else "cpu"

    embeddings = HuggingFaceEmbeddings(
        model_name="intfloat/e5-base-v2",
        model_kwargs={"device": device}
    )

    # ============================================================
    # CREATE / LOAD CHROMA COLLECTION
    # ============================================================

    vector_store = Chroma(
        collection_name="knowledge_base",
        embedding_function=embeddings,
        persist_directory=chroma_dir
    )

    # ============================================================
    # CHECK DUPLICATE PDF
    # ============================================================

    if not allow_duplicate_version:

        existing_documents = vector_store.get(
            where={"file_hash": file_hash}
        )

        if existing_documents.get("ids"):

            print(
                f"[INFO] '{os.path.basename(pdf_path)}' "
                f"already exists in ChromaDB. "
                f"Skipping embedding."
            )

            st.session_state.vector_store = vector_store

            return vector_store.as_retriever(
                search_kwargs={"k": 15}
            )

    # ============================================================
    # LOAD PDF
    # ============================================================

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    for doc in documents:
        doc.metadata["source"] = os.path.basename(pdf_path)
        doc.metadata["file_hash"] = file_hash

    # ============================================================
    # CHUNK DOCUMENT
    # ============================================================

    splitter = CharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=30
    )

    chunks = splitter.split_documents(documents)

    # ============================================================
    # UNIQUE CHUNK IDS
    # ============================================================

    chunk_ids = []

    for chunk in chunks:

        chunk_id = str(uuid4())

        chunk.metadata["id"] = chunk_id
        chunk.metadata["file_hash"] = file_hash

        chunk_ids.append(chunk_id)

    # ============================================================
    # ADD TO CHROMADB
    # ============================================================

    vector_store.add_documents(
        documents=chunks,
        ids=chunk_ids
    )

    st.session_state.vector_store = vector_store

    print(
        f"[INFO] Successfully embedded: "
        f"{os.path.basename(pdf_path)} into ChromaDB"
    )

    # ============================================================
    # RETURN RETRIEVER
    # ============================================================

    return vector_store.as_retriever(
        search_kwargs={"k": 15}
    )