"""
Prediction Service — the Orchestrator.
Coordinates the full multi-agent pipeline:
  NewsAgent → EventExtraction → KnowledgeRetrieval → ImpactPrediction
  → RiskAnalysis → Recommendation
and returns a unified SupplyChainAlert.
"""

from datetime import datetime
from langchain_community.vectorstores import FAISS

from agents.event_extraction_agent import EventExtractionAgent
from agents.knowledge_retrieval_agent import KnowledgeRetrievalAgent
from agents.impact_prediction_agent import ImpactPredictionAgent
from agents.risk_analysis_agent import RiskAnalysisAgent
from agents.recommendation_agent import RecommendationAgent
from models.event_model import ExtractedEvent
from models.risk_model import SupplyChainAlert


class PredictionService:
    """
    Orchestrates the end-to-end supply chain disruption analysis pipeline.
    Each agent feeds its output into the next, building up
    a comprehensive SupplyChainAlert.
    """

    def __init__(self, vector_store: FAISS) -> None:
        self.event_agent = EventExtractionAgent()
        self.knowledge_agent = KnowledgeRetrievalAgent(vector_store)
        self.impact_agent = ImpactPredictionAgent()
        self.risk_agent = RiskAnalysisAgent()
        self.recommendation_agent = RecommendationAgent()

    async def analyze_text(self, title: str, content: str) -> SupplyChainAlert:
        """
        Run the full pipeline on raw article text.

        Pipeline:
            1. EventExtractionAgent  — extract structured event
            2. KnowledgeRetrievalAgent — find similar historical events
            3. ImpactPredictionAgent — predict ripple effects
            4. RiskAnalysisAgent — score the risk
            5. RecommendationAgent — suggest mitigations

        Returns:
            A complete SupplyChainAlert ready for the API / dashboard.
        """

        # Step 1 — Extract structured event from raw text
        event: ExtractedEvent = await self.event_agent.run(title, content)

        # Step 2 — Retrieve similar historical disruptions via RAG
        query = f"{event.event_type} {event.location} {event.industry} {event.summary}"
        historical_events = await self.knowledge_agent.run(query)

        # Step 3 — Predict cascading impacts
        impact = await self.impact_agent.run(
            event_type=event.event_type,
            location=event.location,
            industry=event.industry,
            severity=event.severity,
            summary=event.summary,
            historical_events=historical_events,
        )

        # Step 4 — Calculate risk score
        risk = await self.risk_agent.run(
            event=event,
            historical_events=historical_events,
            affected_industries=impact.affected_industries,
        )

        # Step 5 — Generate mitigation recommendations
        recommendation = await self.recommendation_agent.run(
            summary=event.summary,
            location=event.location,
            risk_level=risk.risk_level,
            delay_weeks=risk.estimated_delay_weeks,
            impact_chain=impact.impact_chain,
            industries=impact.affected_industries,
            companies=impact.affected_companies,
        )

        # Assemble final alert
        return SupplyChainAlert(
            event=event.summary or title,
            event_type=event.event_type,
            location=event.location,
            severity=event.severity,
            risk_level=risk.risk_level,
            probability=risk.probability,
            estimated_delay_weeks=risk.estimated_delay_weeks,
            impact_chain=impact.impact_chain,
            affected_industries=impact.affected_industries,
            affected_companies=impact.affected_companies,
            historical_similar_events=[e["event"] for e in historical_events],
            recommendations=recommendation.recommendations,
            timestamp=datetime.utcnow().isoformat(),
        )

    async def analyze_event(self, event: ExtractedEvent) -> SupplyChainAlert:
        """Run the pipeline starting from a pre-extracted event."""
        return await self.analyze_text(title=event.summary, content=event.raw_text or event.summary)
