"""
FAISS vector store management.
Handles creation, saving, and loading of the FAISS index
used for historical disruption retrieval.
"""

import os
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from rag.embeddings import get_embedding_model
from backend.config import settings


def create_vector_store(documents: list[Document]) -> FAISS:
    """Create a new FAISS vector store from a list of LangChain Documents."""
    embeddings = get_embedding_model()
    vector_store = FAISS.from_documents(documents, embeddings)
    return vector_store


def save_vector_store(vector_store: FAISS, path: str | None = None) -> None:
    """Persist the FAISS index to disk."""
    save_path = path or settings.FAISS_INDEX_PATH
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    vector_store.save_local(save_path)


def load_vector_store(path: str | None = None) -> FAISS | None:
    """Load a previously saved FAISS index from disk. Returns None if not found."""
    load_path = path or settings.FAISS_INDEX_PATH
    if not os.path.exists(load_path):
        return None
    embeddings = get_embedding_model()
    return FAISS.load_local(load_path, embeddings, allow_dangerous_deserialization=True)
