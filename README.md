# AI Supply Chain Breakdown Predictor

An AI platform that monitors global news events and predicts potential supply chain disruptions using **LLM reasoning**, **RAG (Retrieval-Augmented Generation)**, and a **multi-agent architecture**.

## Architecture

```
NewsMonitoringAgent
        │
        ▼
EventExtractionAgent (LLM)
        │
        ▼
KnowledgeRetrievalAgent (RAG / FAISS)
        │
        ▼
ImpactPredictionAgent (LLM)
        │
        ▼
RiskAnalysisAgent (scoring)
        │
        ▼
RecommendationAgent (LLM)
        │
        ▼
  SupplyChainAlert (API response)
```

## Quick Start

### 1. Install dependencies

```bash
cd ai-supply-chain-predictor
pip install -r backend/requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY and NEWS_API_KEY
```

### 3. Run the server

```bash
python main.py
```

The server starts at **http://localhost:8000**

### 4. Open the dashboard

Visit **http://localhost:8000** in your browser.

## API Endpoints

| Method | Endpoint             | Description                        |
|--------|----------------------|------------------------------------|
| GET    | `/api/news`          | Fetch supply-chain-relevant news   |
| POST   | `/api/analyze-event` | Run full multi-agent analysis      |
| GET    | `/api/alerts`        | List all generated alerts          |
| GET    | `/api/alerts/latest` | Get the most recent alert          |

### Example: Analyze an event

```bash
curl -X POST http://localhost:8000/api/analyze-event \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Major earthquake strikes Taiwan",
    "content": "A 7.4 magnitude earthquake hit Taiwan near TSMC semiconductor fabrication plants, causing production halts across multiple facilities."
  }'
```

## Project Structure

```
ai-supply-chain-predictor/
├── main.py                        # FastAPI entry point
├── .env.example                   # Environment variable template
├── backend/
│   ├── config.py                  # Centralised settings
│   └── requirements.txt           # Python dependencies
├── agents/
│   ├── news_agent.py              # News ingestion & filtering
│   ├── event_extraction_agent.py  # LLM structured extraction
│   ├── knowledge_retrieval_agent.py # RAG similarity search
│   ├── impact_prediction_agent.py # Ripple-effect prediction
│   ├── risk_analysis_agent.py     # Risk scoring
│   └── recommendation_agent.py    # Mitigation strategies
├── rag/
│   ├── embeddings.py              # OpenAI embedding model
│   ├── vector_store.py            # FAISS index management
│   ├── retriever.py               # Similarity search
│   └── knowledge_loader.py        # JSON → Document loader
├── data/
│   └── historical_disruptions.json # Knowledge base
├── models/
│   ├── event_model.py             # Event Pydantic models
│   └── risk_model.py              # Risk/alert Pydantic models
├── services/
│   ├── news_service.py            # News service layer
│   ├── event_service.py           # Event extraction service
│   └── prediction_service.py      # Orchestrator service
├── api/
│   └── routes.py                  # FastAPI route definitions
└── frontend/
    └── dashboard.html             # Web dashboard
```

## Tech Stack

- **Backend:** Python, FastAPI
- **AI Framework:** LangChain
- **LLM:** OpenAI GPT (configurable)
- **Vector DB:** FAISS
- **News:** NewsAPI + RSS feeds
- **Frontend:** HTML/CSS/JS dashboard
