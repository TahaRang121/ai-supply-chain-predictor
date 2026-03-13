"""
Embedding utilities for the RAG pipeline.
Uses HuggingFace sentence-transformers (free, runs locally).
"""

from langchain_huggingface import HuggingFaceEmbeddings
from backend.config import settings


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Return a free local HuggingFace embedding model instance."""
    return HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
