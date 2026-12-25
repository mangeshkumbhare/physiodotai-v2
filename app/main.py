"""
app/main.py

FastAPI application entry-point for PhysioDotAI.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.query_routes import router as query_router
from app.api.kb_routes import router as kb_router
from app.api.kb_admin_routes import router as kb_admin_router
from config.settings import settings

# Ensure all required data directories exist on startup
settings.ensure_dirs()
STATIC_DIR = Path(os.environ.get("STATIC_DIR", Path(__file__).resolve().parents[1] / "static"))

app = FastAPI(
    title="PhysioDotAI",
    version="2.0.0",
    description=(
        "Clinical knowledge retrieval AI assistant for physiotherapists. "
        "Answers are grounded in physiotherapy textbooks and PDFs via RAG."
    ),
)

# ── CORS ────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ─────────────────────────────────────────────────────────────────
app.include_router(query_router, prefix="/api/v1", tags=["query"])
app.include_router(kb_router, prefix="/api/v1", tags=["knowledge-base"])
app.include_router(kb_admin_router, prefix="/api/v1/admin", tags=["knowledge-base-admin"])


@app.get("/health", tags=["health"])
def health_check() -> dict:
    index_ready = all(
        path.is_file()
        for path in (
            settings.faiss_index_path,
            settings.docstore_path,
            settings.manifest_path,
        )
    )
    return {
        "status": "ok",
        "service": "PhysioDotAI V2",
        "ready": index_ready,
        "knowledge_index": "available" if index_ready else "not_installed",
    }


@app.get("/ready", tags=["health"])
def readiness_check() -> dict:
    health = health_check()
    if not health["ready"]:
        raise HTTPException(status_code=503, detail=health)
    return health


@app.get("/", include_in_schema=False)
def frontend_index() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="Frontend build is not available.")
    return FileResponse(index_file)


if STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="frontend")
