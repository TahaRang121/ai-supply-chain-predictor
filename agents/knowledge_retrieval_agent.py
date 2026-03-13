"""
Knowledge Retrieval Agent (RAG).
Searches the FAISS vector store to find historical supply chain disruptions
similar to the current event.
"""

from langchain_community.vectorstores import FAISS
from rag.retriever import retrieve_similar_events, retrieve_with_scores
from backend.config import settings


class KnowledgeRetrievalAgent:
    """
    Uses RAG to find similar past disruptions from the knowledge base,
    providing historical context for downstream agents.
    """

    def __init__(self, vector_store: FAISS) -> None:
        self.vector_store = vector_store

    async def run(self, event_description: str, top_k: int | None = None) -> list[dict]:
        """
        Retrieve historically similar events.

        Args:
            event_description: Text describing the current event.
            top_k: Number of results (defaults to settings.RAG_TOP_K).

        Returns:
            List of dicts with 'event', 'content', and 'score' keys.
        """
        k = top_k or settings.RAG_TOP_K

        # Retrieve with similarity scores for transparency
        results = retrieve_with_scores(self.vector_store, event_description, top_k=k)

        similar_events: list[dict] = []
        for doc, score in results:
            similar_events.append({
                "event": doc.metadata.get("event", "Unknown"),
                "content": doc.page_content,
                "location": doc.metadata.get("location", ""),
                "industries": doc.metadata.get("industries", []),
                "similarity_score": round(float(score), 4),
            })

        return similar_events
