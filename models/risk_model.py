"""
Pydantic models for risk analysis and impact prediction.
"""

from pydantic import BaseModel, Field


class ImpactPrediction(BaseModel):
    """Output from the Impact Prediction Agent."""
    impact_chain: list[str] = Field(description="Chain of cascading impacts")
    affected_industries: list[str] = Field(description="Industries impacted")
    affected_companies: list[str] = Field(description="Companies likely affected")
    reasoning: str = Field(default="", description="LLM reasoning explanation")


class RiskAssessment(BaseModel):
    """Output from the Risk Analysis Agent."""
    risk_level: str = Field(description="LOW, MEDIUM, or HIGH")
    probability: float = Field(ge=0.0, le=1.0, description="Probability of significant disruption")
    estimated_delay_weeks: int = Field(ge=0, description="Estimated delay in weeks")
    factors: dict = Field(default_factory=dict, description="Contributing risk factors")


class Recommendation(BaseModel):
    """Output from the Recommendation Agent."""
    recommendations: list[str] = Field(description="List of mitigation strategies")
    priority: str = Field(default="MEDIUM", description="Priority level for action")


class SupplyChainAlert(BaseModel):
    """Complete alert combining all agent outputs — the final pipeline result."""
    event: str
    event_type: str = ""
    location: str = ""
    severity: str = ""
    risk_level: str = ""
    probability: float = 0.0
    estimated_delay_weeks: int = 0
    impact_chain: list[str] = []
    affected_industries: list[str] = []
    affected_companies: list[str] = []
    historical_similar_events: list[str] = []
    recommendations: list[str] = []
    timestamp: str = ""
