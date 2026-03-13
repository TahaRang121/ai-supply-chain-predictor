"""
Recommendation Agent.
Uses LLM reasoning to suggest mitigation strategies for
a predicted supply chain disruption.
"""

import json
import re
from langchain_core.prompts import ChatPromptTemplate
from backend.llm_provider import get_llm
from models.risk_model import Recommendation


RECOMMENDATION_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a supply chain resilience advisor. Given a disruptive event, "
        "its risk level, impact chain, and affected industries/companies, "
        "generate actionable mitigation recommendations.\n\n"
        "Categories of recommendations:\n"
        "- Alternate suppliers\n"
        "- Alternate shipping routes\n"
        "- Inventory buffer strategies\n"
        "- Production adjustments\n"
        "- Risk hedging\n\n"
        "Respond ONLY with valid JSON:\n"
        "{{\n"
        '  "recommendations": ["rec1", "rec2", ...],\n'
        '  "priority": "LOW|MEDIUM|HIGH|CRITICAL"\n'
        "}}"
    ),
    (
        "human",
        "Event: {summary}\n"
        "Location: {location}\n"
        "Risk Level: {risk_level}\n"
        "Estimated Delay: {delay_weeks} weeks\n"
        "Impact Chain: {impact_chain}\n"
        "Affected Industries: {industries}\n"
        "Affected Companies: {companies}\n\n"
        "Provide 3-6 specific, actionable mitigation recommendations."
    ),
])


class RecommendationAgent:
    """
    Generates supply chain mitigation strategies combining
    LLM reasoning with the context produced by earlier agents.
    """

    def __init__(self) -> None:
        self.llm = get_llm(temperature=0.3)
        self.prompt = RECOMMENDATION_PROMPT

    async def run(
        self,
        summary: str,
        location: str,
        risk_level: str,
        delay_weeks: int,
        impact_chain: list[str],
        industries: list[str],
        companies: list[str],
    ) -> Recommendation:
        """
        Generate mitigation recommendations.

        Args:
            summary: Short event description.
            location: Event location.
            risk_level: HIGH / MEDIUM / LOW.
            delay_weeks: Predicted delay.
            impact_chain: Cascading impacts list.
            industries: Affected industries.
            companies: Affected companies.

        Returns:
            Recommendation with strategies and priority.
        """
        chain = self.prompt | self.llm
        response = await chain.ainvoke({
            "summary": summary,
            "location": location,
            "risk_level": risk_level,
            "delay_weeks": delay_weeks,
            "impact_chain": ", ".join(impact_chain),
            "industries": ", ".join(industries),
            "companies": ", ".join(companies),
        })

        try:
            raw = re.sub(r"```(?:json)?\s*", "", response.content).strip().rstrip("`")
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {
                "recommendations": [response.content.strip()],
                "priority": risk_level,
            }

        return Recommendation(
            recommendations=data.get("recommendations", []),
            priority=data.get("priority", risk_level),
        )
