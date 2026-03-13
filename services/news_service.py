"""
News Service.
Thin wrapper around the News Monitoring Agent, providing
a service-layer interface for the API.
"""

from agents.news_agent import NewsMonitoringAgent
from models.event_model import NewsArticle


class NewsService:
    """Manages news fetching and caching."""

    def __init__(self) -> None:
        self.agent = NewsMonitoringAgent()
        # In-memory cache of the latest fetch
        self._latest_articles: list[NewsArticle] = []

    async def fetch_news(self, query: str | None = None) -> list[NewsArticle]:
        """Fetch and cache the latest supply-chain-relevant news."""
        articles = await self.agent.run(query)
        self._latest_articles = articles
        return articles

    def get_cached_articles(self) -> list[NewsArticle]:
        """Return previously fetched articles."""
        return self._latest_articles
