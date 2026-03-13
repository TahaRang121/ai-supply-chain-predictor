"""
Event Extraction Agent.
Uses an LLM to extract structured supply chain event data
from raw news article text.
"""

import json
import re
from langchain_core.prompts import ChatPromptTemplate
from backend.llm_provider import get_llm
from models.event_model import ExtractedEvent


# Prompt template instructs the LLM to return strict JSON
EVENT_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a supply chain risk analyst. Given a news article, extract "
        "structured information about the disruptive event. Respond ONLY with "
        "valid JSON — no markdown, no explanation.\n\n"
        "Required JSON schema:\n"
        "{{\n"
        '  "event_type": "<earthquake|war|strike|port_blockage|pandemic|natural_disaster|trade_policy|cyberattack|other>",\n'
        '  "location": "<geographic location>",\n'
        '  "industry": "<primary industry affected>",\n'
        '  "severity": "<LOW|MEDIUM|HIGH|CRITICAL>",\n'
        '  "confidence_score": <0.0-1.0>,\n'
        '  "summary": "<one-sentence summary>"\n'
        "}}"
    ),
    (
        "human",
        "Analyze this news article and extract the supply chain event:\n\n"
        "Title: {title}\n\n"
        "Content: {content}"
    ),
])


class EventExtractionAgent:
    """
    Uses LLM reasoning to parse unstructured news text into a
    structured ExtractedEvent object.
    """

    def __init__(self) -> None:
        self.llm = get_llm(temperature=0)
        self.prompt = EVENT_EXTRACTION_PROMPT

    async def run(self, title: str, content: str) -> ExtractedEvent:
        """
        Extract a structured event from a news article.

        Args:
            title: Article headline.
            content: Article body text.

        Returns:
            ExtractedEvent with structured fields.
        """
        chain = self.prompt | self.llm
        response = await chain.ainvoke({"title": title, "content": content})

        # Parse LLM JSON output (strip markdown fences if present)
        raw = re.sub(r"```(?:json)?\s*", "", response.content).strip().rstrip("`")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Fallback: construct a minimal event from available info
            data = {
                "event_type": "other",
                "location": "Unknown",
                "industry": "Unknown",
                "severity": "MEDIUM",
                "confidence_score": 0.3,
                "summary": title,
            }

        return ExtractedEvent(
            event_type=data.get("event_type", "other"),
            location=data.get("location", "Unknown"),
            industry=data.get("industry", "Unknown"),
            severity=data.get("severity", "MEDIUM"),
            confidence_score=float(data.get("confidence_score", 0.5)),
            summary=data.get("summary", title),
            raw_text=content,
        )
