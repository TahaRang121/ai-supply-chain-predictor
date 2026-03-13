"""
FastAPI route definitions for the Supply Chain Breakdown Predictor.
"""

import json
import os
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from models.risk_model import SupplyChainAlert

router = APIRouter()

# ── Persistent alert storage (JSON file) ─────────────────────────

_ALERTS_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "alerts.json",
)


def _load_alerts() -> list[SupplyChainAlert]:
    """Load alerts from disk."""
    if not os.path.exists(_ALERTS_FILE):
        return []
    with open(_ALERTS_FILE, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [SupplyChainAlert(**a) for a in raw]


def _save_alerts(alerts: list[SupplyChainAlert]) -> None:
    """Persist alerts to disk."""
    os.makedirs(os.path.dirname(_ALERTS_FILE), exist_ok=True)
    with open(_ALERTS_FILE, "w", encoding="utf-8") as f:
        json.dump([a.model_dump() for a in alerts], f, indent=2)


# Load existing alerts on module import
alerts_store: list[SupplyChainAlert] = _load_alerts()

class AnalyzeEventRequest(BaseModel):
    """Payload for the POST /analyze-event endpoint."""
    title: str
    content: str


# ── Endpoints ────────────────────────────────────────────────────

@router.get("/news")
async def get_news(request: Request, query: str | None = None):
    """
    GET /news
    Fetch the latest supply-chain-relevant news articles.
    Optional query parameter narrows the search.
    """
    news_service = request.app.state.news_service
    articles = await news_service.fetch_news(query)
    return {"count": len(articles), "articles": [a.model_dump() for a in articles]}


@router.post("/analyze-event", response_model=SupplyChainAlert)
async def analyze_event(body: AnalyzeEventRequest, request: Request):
    """
    POST /analyze-event
    Run the full multi-agent pipeline on a news article.
    Returns a complete SupplyChainAlert with risk, impacts, and recommendations.
    """
    prediction_service = request.app.state.prediction_service
    try:
        alert = await prediction_service.analyze_text(title=body.title, content=body.content)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}")

    # Persist the alert
    alerts_store.append(alert)
    _save_alerts(alerts_store)
    return alert


@router.get("/alerts", response_model=list[SupplyChainAlert])
async def get_alerts():
    """
    GET /alerts
    Return all generated disruption alerts (most recent first).
    """
    return list(reversed(alerts_store))


@router.get("/alerts/latest", response_model=SupplyChainAlert | None)
async def get_latest_alert():
    """
    GET /alerts/latest
    Return the most recent alert, or null if none exist.
    """
    if not alerts_store:
        return None
    return alerts_store[-1]
