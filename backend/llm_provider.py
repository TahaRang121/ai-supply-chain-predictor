"""
LLM provider factory.
Returns a LangChain chat model based on the configured provider.
Both Groq and Google Gemini offer free API tiers.
"""

from langchain_core.language_models.chat_models import BaseChatModel
from backend.config import settings


def get_llm(temperature: float = 0) -> BaseChatModel:
    """
    Create a chat LLM instance based on the LLM_PROVIDER setting.

    Supported providers (all free):
        - 'groq'   → Groq cloud (Llama 3, Mixtral, Gemma)
        - 'gemini' → Google Gemini (1.5 Flash / Pro)

    Args:
        temperature: Sampling temperature (0 = deterministic).

    Returns:
        A LangChain BaseChatModel ready for use in chains.
    """
    provider = settings.LLM_PROVIDER.lower()

    if provider == "groq":
        if not settings.GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is not set. Get a free key at https://console.groq.com "
                "and add it to your .env file."
            )
        from langchain_groq import ChatGroq
        return ChatGroq(
            api_key=settings.GROQ_API_KEY,
            model=settings.GROQ_MODEL,
            temperature=temperature,
        )

    elif provider == "gemini":
        if not settings.GOOGLE_API_KEY:
            raise ValueError(
                "GOOGLE_API_KEY is not set. Get a free key at https://aistudio.google.com "
                "and add it to your .env file."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            google_api_key=settings.GOOGLE_API_KEY,
            model=settings.GEMINI_MODEL,
            temperature=temperature,
        )

    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER '{provider}'. "
            "Set LLM_PROVIDER to 'groq' or 'gemini' in your .env file."
        )
