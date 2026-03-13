"""
Configuration module for AI Supply Chain Breakdown Predictor.
Loads environment variables and provides centralized settings.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# Resolve project root (one level up from backend/)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Settings:
    """Application settings loaded from environment variables."""

    # LLM Provider: "groq" (free) or "gemini" (free)
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "groq")

    # Groq (free — https://console.groq.com)
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    # Google Gemini (free — https://aistudio.google.com)
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

    # Embeddings: HuggingFace sentence-transformers (free, runs locally)
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    # NewsAPI
    NEWS_API_KEY: str = os.getenv("NEWS_API_KEY", "")
    NEWS_API_BASE_URL: str = "https://newsapi.org/v2"

    # RSS Feed URLs for fallback news ingestion
    RSS_FEEDS: list[str] = [
        "https://feeds.reuters.com/reuters/businessNews",
        "https://feeds.reuters.com/reuters/worldNews",
        "https://rss.nytimes.com/services/xml/rss/nyt/Business.xml",
    ]

    # FAISS vector store
    FAISS_INDEX_PATH: str = os.getenv(
        "FAISS_INDEX_PATH",
        os.path.join(_PROJECT_ROOT, "data", "faiss_index"),
    )
    KNOWLEDGE_BASE_PATH: str = os.getenv(
        "KNOWLEDGE_BASE_PATH",
        os.path.join(_PROJECT_ROOT, "data", "historical_disruptions.json"),
    )

    # RAG settings
    RAG_TOP_K: int = int(os.getenv("RAG_TOP_K", "3"))
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    # Supply chain keywords for news filtering
    SUPPLY_CHAIN_KEYWORDS: list[str] = [
        "supply chain", "semiconductor", "chip shortage", "port", "shipping",
        "logistics", "factory", "manufacturing", "earthquake", "tsunami",
        "hurricane", "flood", "strike", "blockage", "pandemic", "tariff",
        "trade war", "sanctions", "export ban", "raw materials",
        "oil price", "energy crisis", "labor shortage", "warehouse",
    ]

    # Application
    APP_HOST: str = os.getenv("APP_HOST", "0.0.0.0")
    APP_PORT: int = int(os.getenv("APP_PORT", "8000"))
    DEBUG: bool = os.getenv("DEBUG", "true").lower() == "true"


settings = Settings()
