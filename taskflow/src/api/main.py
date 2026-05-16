"""
main.py
-------
TaskFlow FastAPI Application Entry Point.

Endpoints:
    POST /api/v1/tasks/classify       — BERT task type classification
    POST /api/v1/tasks/prioritize     — Ensemble priority prediction
    POST /api/v1/tasks/analyze        — Combined AI analysis
    POST /api/v1/workflow/generate    — GPT-4 work breakdown generation
    GET  /api/v1/tasks/{task_id}/explain — SHAP-based priority explanation
    GET  /health                       — Liveness probe
"""

import os
import time
import logging
from contextlib import asynccontextmanager
from typing import Dict, Any

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
import redis.asyncio as redis

from .routes import router as task_router
from .schemas import HealthResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ─── App Lifecycle ────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML models and warm up connections on startup."""
    logger.info("🚀 Starting TaskFlow API...")

    # Load BERT classifier
    from ..models.bert_classifier import TaskClassifierInference
    bert_ckpt = os.getenv("BERT_CHECKPOINT", "checkpoints/bert/best_bert_classifier.pt")
    app.state.bert_classifier = TaskClassifierInference(bert_ckpt)
    logger.info("✅ BERT classifier loaded")

    # Load ensemble model
    from ..models.ensemble_pipeline import PriorityEnsemble
    ensemble_dir = os.getenv("ENSEMBLE_DIR", "checkpoints/ensemble/")
    app.state.ensemble = PriorityEnsemble.load(ensemble_dir)
    logger.info("✅ Ensemble model loaded")

    # Redis cache connection
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
    app.state.redis = await redis.from_url(redis_url, decode_responses=True)
    logger.info("✅ Redis connected")

    logger.info("🎯 TaskFlow API ready")
    yield

    # Shutdown cleanup
    await app.state.redis.close()
    logger.info("👋 TaskFlow API shut down cleanly")


# ─── App Factory ──────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="TaskFlow AI API",
        description=(
            "AI-powered task classification, priority prediction, and workflow "
            "planning engine. Powers the TaskFlow SaaS platform."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ── Middleware ─────────────────────────────────────────────────────────
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:3000").split(","),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Request Timing Middleware ──────────────────────────────────────────
    @app.middleware("http")
    async def add_process_time_header(request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed = (time.perf_counter() - start) * 1000
        response.headers["X-Process-Time-Ms"] = f"{elapsed:.1f}"
        return response

    # ── Routers ───────────────────────────────────────────────────────────
    app.include_router(task_router, prefix="/api/v1")

    # ── Health Check ──────────────────────────────────────────────────────
    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health_check() -> Dict[str, Any]:
        """Liveness probe for load balancer and k8s readiness checks."""
        return {
            "status": "healthy",
            "version": "1.0.0",
            "models": {
                "bert_classifier": "loaded",
                "priority_ensemble": "loaded",
            },
        }

    return app


app = create_app()
