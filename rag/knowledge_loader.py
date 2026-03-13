"""
Knowledge base loader.
Reads historical supply chain disruptions from JSON and converts them
into LangChain Documents for embedding and storage in FAISS.
"""

import json
import os
from langchain_core.documents import Document
from backend.config import settings


def load_historical_disruptions(path: str | None = None) -> list[dict]:
    """Load raw disruption records from the JSON knowledge base file."""
    file_path = path or settings.KNOWLEDGE_BASE_PATH
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Knowledge base not found at {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def disruptions_to_documents(disruptions: list[dict]) -> list[Document]:
    """
    Convert raw disruption dicts into LangChain Documents.
    Each document's page_content is a rich text summary; metadata holds structured fields.
    """
    documents = []
    for d in disruptions:
        # Build a rich text representation for embedding
        text = (
            f"Event: {d['event']}. "
            f"Location: {d['location']}. "
            f"Impact: {d['impact']}. "
            f"Industries affected: {', '.join(d.get('industries', []))}."
        )
        if d.get("year"):
            text += f" Year: {d['year']}."
        if d.get("duration_weeks"):
            text += f" Duration: {d['duration_weeks']} weeks."
        if d.get("severity"):
            text += f" Severity: {d['severity']}."

        doc = Document(
            page_content=text,
            metadata={
                "event": d["event"],
                "location": d["location"],
                "industries": d.get("industries", []),
                "severity": d.get("severity", "UNKNOWN"),
            },
        )
        documents.append(doc)
    return documents


def load_and_prepare_documents(path: str | None = None) -> list[Document]:
    """Convenience function: load JSON → convert to Documents."""
    disruptions = load_historical_disruptions(path)
    return disruptions_to_documents(disruptions)
