"""
Impact Prediction Agent.
Uses LLM reasoning to predict the cascading ripple effects
of a supply chain disruption across industries and companies.
"""

import json
import re
from langchain_core.prompts import ChatPromptTemplate
from backend.llm_provider import get_llm
from models.risk_model import ImpactPrediction


IMPACT_PREDICTION_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a senior supply chain strategist. Given a disruptive event and "
        "similar historical events, predict the cascading impact chain, affected "
        "industries, and specific companies likely impacted.\n\n"
        "Respond ONLY with valid JSON:\n"
        "{{\n"
        '  "impact_chain": ["step1", "step2", "step3", ...],\n'
        '  "affected_industries": ["industry1", "industry2", ...],\n'
        '  "affected_companies": ["Company1", "Company2", ...],\n'
        '  "reasoning": "brief explanation"\n'
        "}}"
    ),
    (
        "human",
        "Current Event:\n"
        "Type: {event_type}\n"
        "Location: {location}\n"
        "Industry: {industry}\n"
        "Severity: {severity}\n"
        "Summary: {summary}\n\n"
        "Similar Historical Events:\n{historical_context}\n\n"
        "Predict the full impact chain, affected industries, and companies."
    ),
])


class ImpactPredictionAgent:
    """
    Generates ripple-effect impact chains by combining the current event
    with historical context through LLM reasoning.
    """

    def __init__(self) -> None:
        self.llm = get_llm(temperature=0.2)
        self.prompt = IMPACT_PREDICTION_PROMPT

    async def run(
        self,
        event_type: str,
        location: str,
        industry: str,
        severity: str,
        summary: str,
        historical_events: list[dict],
    ) -> ImpactPrediction:
        """
        Predict cascading impacts of a supply chain event.

        Args:
            event_type: Category of the disruptive event.
            location: Where the event occurred.
            industry: Primary industry affected.
            severity: Severity level (LOW/MEDIUM/HIGH/CRITICAL).
            summary: Brief description of the event.
            historical_events: Similar past disruptions from RAG.

        Returns:
            ImpactPrediction with impact chain, industries, and companies.
        """
        # Format historical context for the prompt
        hist_text = "\n".join(
            f"- {e.get('event', 'N/A')}: {e.get('content', '')}" for e in historical_events
        ) or "No similar historical events found."

        chain = self.prompt | self.llm
        response = await chain.ainvoke({
            "event_type": event_type,
            "location": location,
            "industry": industry,
            "severity": severity,
            "summary": summary,
            "historical_context": hist_text,
        })

        try:
            raw = re.sub(r"```(?:json)?\s*", "", response.content).strip().rstrip("`")
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {
                "impact_chain": [summary],
                "affected_industries": [industry],
                "affected_companies": [],
                "reasoning": response.content,
            }

        return ImpactPrediction(
            impact_chain=data.get("impact_chain", []),
            affected_industries=data.get("affected_industries", []),
            affected_companies=data.get("affected_companies", []),
            reasoning=data.get("reasoning", ""),
        )
