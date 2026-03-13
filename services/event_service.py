"""
Event Service.
Coordinates event extraction from news articles.
"""

from agents.event_extraction_agent import EventExtractionAgent
from models.event_model import ExtractedEvent, NewsArticle


class EventService:
    """Extracts structured events from raw news articles."""

    def __init__(self) -> None:
        self.agent = EventExtractionAgent()

    async def extract_event(self, article: NewsArticle) -> ExtractedEvent:
        """Extract structured data from a single article."""
        return await self.agent.run(
            title=article.title,
            content=article.content or article.description,
        )

    async def extract_events(self, articles: list[NewsArticle]) -> list[ExtractedEvent]:
        """Extract structured data from multiple articles."""
        events: list[ExtractedEvent] = []
        for article in articles:
            event = await self.extract_event(article)
            events.append(event)
        return events
