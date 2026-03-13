"""
News Monitoring Agent.
Fetches global news from NewsAPI or RSS feeds and filters for
supply-chain-relevant events.
"""

import httpx
import feedparser
from backend.config import settings
from models.event_model import NewsArticle


class NewsMonitoringAgent:
    """
    Agent responsible for ingesting news from external sources
    and filtering articles that may indicate supply chain disruptions.
    """

    def __init__(self) -> None:
        self.api_key = settings.NEWS_API_KEY
        self.base_url = settings.NEWS_API_BASE_URL
        self.keywords = settings.SUPPLY_CHAIN_KEYWORDS
        self.rss_feeds = settings.RSS_FEEDS

    # ------------------------------------------------------------------
    # NewsAPI fetching
    # ------------------------------------------------------------------

    async def fetch_from_newsapi(self, query: str | None = None) -> list[NewsArticle]:
        """
        Fetch articles from NewsAPI's /everything endpoint.
        Falls back to a default supply-chain query if none provided.
        """
        if not self.api_key:
            return []

        q = query or "supply chain OR semiconductor OR shipping disruption OR factory shutdown"
        params = {
            "q": q,
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": 20,
            "apiKey": self.api_key,
        }

        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(f"{self.base_url}/everything", params=params)
            if resp.status_code != 200:
                return []
            data = resp.json()

        articles: list[NewsArticle] = []
        for item in data.get("articles", []):
            articles.append(
                NewsArticle(
                    title=item.get("title", ""),
                    description=item.get("description", "") or "",
                    source=item.get("source", {}).get("name", ""),
                    url=item.get("url", ""),
                    published_at=item.get("publishedAt", ""),
                    content=item.get("content", "") or "",
                )
            )
        return articles

    # ------------------------------------------------------------------
    # RSS feed fetching (fallback / supplement)
    # ------------------------------------------------------------------

    def fetch_from_rss(self) -> list[NewsArticle]:
        """Parse configured RSS feeds and return articles."""
        articles: list[NewsArticle] = []
        for feed_url in self.rss_feeds:
            try:
                feed = feedparser.parse(feed_url)
                for entry in feed.entries[:10]:
                    articles.append(
                        NewsArticle(
                            title=entry.get("title", ""),
                            description=entry.get("summary", ""),
                            source=feed.feed.get("title", feed_url),
                            url=entry.get("link", ""),
                            published_at=entry.get("published", ""),
                            content=entry.get("summary", ""),
                        )
                    )
            except Exception:
                continue  # Skip unreachable feeds gracefully
        return articles

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def filter_relevant(self, articles: list[NewsArticle]) -> list[NewsArticle]:
        """Keep only articles whose text matches supply chain keywords."""
        relevant: list[NewsArticle] = []
        for article in articles:
            text = f"{article.title} {article.description} {article.content}".lower()
            if any(kw in text for kw in self.keywords):
                relevant.append(article)
        return relevant

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    async def run(self, query: str | None = None) -> list[NewsArticle]:
        """
        Fetch news from all sources, filter for supply-chain relevance,
        and return structured articles.
        """
        articles: list[NewsArticle] = []

        # Try NewsAPI first
        api_articles = await self.fetch_from_newsapi(query)
        articles.extend(api_articles)

        # Supplement with RSS feeds
        rss_articles = self.fetch_from_rss()
        articles.extend(rss_articles)

        # Filter for relevance
        relevant = self.filter_relevant(articles)

        # If filtering removed everything, return unfiltered API results
        # (better to have some signal than none)
        return relevant if relevant else articles[:10]
