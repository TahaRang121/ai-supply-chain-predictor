"""
Retriever module for the RAG pipeline.
Provides similarity search over the historical disruptions knowledge base.
"""

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from backend.config import settings


def retrieve_similar_events(vector_store: FAISS, query: str, top_k: int | None = None) -> list[Document]:
    """
    Retrieve the top-k most similar historical disruptions for a given query.

    Args:
        vector_store: The loaded FAISS vector store.
        query: The event description to search for.
        top_k: Number of results to return (defaults to config RAG_TOP_K).

    Returns:
        List of LangChain Document objects with matching historical events.
    """
    k = top_k or settings.RAG_TOP_K
    results = vector_store.similarity_search(query, k=k)
    return results


def retrieve_with_scores(vector_store: FAISS, query: str, top_k: int | None = None) -> list[tuple[Document, float]]:
    """Retrieve similar events along with their similarity scores."""
    k = top_k or settings.RAG_TOP_K
    results = vector_store.similarity_search_with_score(query, k=k)
    return results
