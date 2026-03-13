"""
AI Supply Chain Breakdown Predictor — FastAPI Application Entry Point.

Boots the server, initialises the RAG vector store, wires up services,
and mounts the API routes + static dashboard.
"""

import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

# Ensure project root is on sys.path so all package imports resolve
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.config import settings
from rag.knowledge_loader import load_and_prepare_documents
from rag.vector_store import create_vector_store, save_vector_store, load_vector_store
from services.news_service import NewsService
from services.prediction_service import PredictionService
from api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.
    Runs on startup: loads or builds the FAISS vector store,
    initialises service singletons, and attaches them to app.state.
    """
    print("🚀  Starting AI Supply Chain Breakdown Predictor ...")

    # ── Initialise RAG vector store ─────────────────────────────
    vector_store = load_vector_store()
    if vector_store is None:
        print("📦  Building FAISS index from knowledge base ...")
        documents = load_and_prepare_documents()
        vector_store = create_vector_store(documents)
        save_vector_store(vector_store)
        print(f"✅  FAISS index built with {len(documents)} documents.")
    else:
        print("✅  Loaded existing FAISS index.")

    # ── Wire up services ────────────────────────────────────────
    app.state.news_service = NewsService()
    app.state.prediction_service = PredictionService(vector_store)

    print(f"✅  Server ready — http://{settings.APP_HOST}:{settings.APP_PORT}")
    yield  # Application runs here
    print("👋  Shutting down ...")


# ── Create FastAPI app ──────────────────────────────────────────

app = FastAPI(
    title="AI Supply Chain Breakdown Predictor",
    description=(
        "Monitors global news events and predicts potential supply chain "
        "disruptions using LLM reasoning, RAG, and a multi-agent architecture."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow dashboard and external clients to access the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API routes
app.include_router(router, prefix="/api")


# ── Serve dashboard ─────────────────────────────────────────────

@app.get("/")
async def serve_dashboard():
    """Serve the HTML dashboard at the root URL."""
    dashboard_path = os.path.join(PROJECT_ROOT, "frontend", "dashboard.html")
    return FileResponse(dashboard_path, media_type="text/html")


# ── Run with uvicorn when executed directly ─────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.APP_HOST,
        port=settings.APP_PORT,
        reload=settings.DEBUG,
    )
