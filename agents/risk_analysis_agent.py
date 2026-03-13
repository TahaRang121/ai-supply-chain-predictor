"""
Risk Analysis Agent.
Calculates a composite risk score using event severity, industry
criticality, and historical similarity data.
"""

from models.event_model import ExtractedEvent
from models.risk_model import RiskAssessment


# Static criticality weights — higher = more critical to global supply chains
INDUSTRY_CRITICALITY: dict[str, float] = {
    "semiconductors": 0.95,
    "electronics": 0.90,
    "energy": 0.90,
    "oil": 0.85,
    "automotive": 0.85,
    "pharmaceuticals": 0.80,
    "logistics": 0.80,
    "chemicals": 0.75,
    "agriculture": 0.70,
    "metals": 0.70,
    "steel": 0.70,
    "telecommunications": 0.65,
    "retail": 0.60,
    "textiles": 0.50,
    "consumer goods": 0.55,
    "data storage": 0.65,
    "manufacturing": 0.75,
}

SEVERITY_SCORES: dict[str, float] = {
    "CRITICAL": 1.0,
    "HIGH": 0.75,
    "MEDIUM": 0.5,
    "LOW": 0.25,
}


class RiskAnalysisAgent:
    """
    Computes a risk score from event severity, industry criticality,
    and how closely the event matches historical disruptions.
    """

    async def run(
        self,
        event: ExtractedEvent,
        historical_events: list[dict],
        affected_industries: list[str],
    ) -> RiskAssessment:
        """
        Evaluate the risk level of a supply chain event.

        Scoring formula (each factor 0-1, weighted average):
            risk = 0.4 * severity + 0.3 * industry_criticality + 0.3 * historical_similarity

        Args:
            event: The extracted event data.
            historical_events: Similar past disruptions from RAG.
            affected_industries: Industries flagged by the Impact agent.

        Returns:
            RiskAssessment with risk_level, probability, and delay estimate.
        """
        # --- Factor 1: Event severity ---
        severity_score = SEVERITY_SCORES.get(event.severity.upper(), 0.5)

        # --- Factor 2: Industry criticality (max across affected industries) ---
        all_industries = set([event.industry.lower()] + [i.lower() for i in affected_industries])
        criticality_scores = [INDUSTRY_CRITICALITY.get(ind, 0.5) for ind in all_industries]
        industry_score = max(criticality_scores) if criticality_scores else 0.5

        # --- Factor 3: Historical similarity ---
        if historical_events:
            # Lower FAISS distance ⇒ higher similarity
            # Normalize: treat score < 0.5 as very similar
            best_sim = historical_events[0].get("similarity_score", 1.0)
            hist_score = max(0.0, min(1.0, 1.0 - best_sim))
        else:
            hist_score = 0.3  # No history → moderate uncertainty

        # --- Composite risk ---
        composite = 0.4 * severity_score + 0.3 * industry_score + 0.3 * hist_score
        composite = round(min(1.0, max(0.0, composite)), 2)

        # Map to risk level
        if composite >= 0.7:
            risk_level = "HIGH"
        elif composite >= 0.4:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        # Estimate delay in weeks based on severity & criticality
        delay_map = {"HIGH": 8, "MEDIUM": 4, "LOW": 1}
        delay = delay_map.get(risk_level, 2)

        return RiskAssessment(
            risk_level=risk_level,
            probability=composite,
            estimated_delay_weeks=delay,
            factors={
                "severity_score": severity_score,
                "industry_criticality": round(industry_score, 2),
                "historical_similarity": round(hist_score, 2),
                "composite": composite,
            },
        )
