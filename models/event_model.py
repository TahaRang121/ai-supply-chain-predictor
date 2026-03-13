"""
Pydantic models for supply chain events.
"""

from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class NewsArticle(BaseModel):
    """Raw news article from ingestion."""
    title: str
    description: str = ""
    source: str = ""
    url: str = ""
    published_at: str = ""
    content: str = ""


class ExtractedEvent(BaseModel):
    """Structured event extracted by the Event Extraction Agent."""
    event_type: str = Field(description="Type of disruptive event (earthquake, war, strike, etc.)")
    location: str = Field(description="Geographic location of the event")
    industry: str = Field(description="Primary industry affected")
    severity: str = Field(description="LOW, MEDIUM, HIGH, or CRITICAL")
    confidence_score: float = Field(ge=0.0, le=1.0, description="Confidence of extraction (0-1)")
    summary: str = Field(default="", description="Brief summary of the event")
    raw_text: str = Field(default="", description="Original article text")
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class HistoricalDisruption(BaseModel):
    """A historical supply chain disruption from the knowledge base."""
    event: str
    location: str
    impact: str
    industries: list[str]
    year: Optional[int] = None
    duration_weeks: Optional[int] = None
    severity: Optional[str] = None
