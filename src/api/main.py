"""
src/api/main.py
FastAPI application entry point.
Initialises all components and mounts routers.
"""

from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from loguru import logger

from config.settings import settings
from .routes import router
from .state import AppState


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise all components on startup; clean up on shutdown."""
    logger.info("Starting Knowledge Graph RAG API...")
    app.state.components = AppState()
    await app.state.components.initialise()
    logger.info("API ready.")
    yield
    logger.info("Shutting down...")
    await app.state.components.shutdown()


app = FastAPI(
    title="Knowledge Graph RAG API",
    description=(
        "Production-grade RAG system combining Neo4j Knowledge Graphs "
        "with Vector Databases for grounded question answering."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")

_ui_dir = Path(__file__).parent.parent.parent / "ui"
if _ui_dir.exists():
    app.mount("/ui", StaticFiles(directory=str(_ui_dir), html=True), name="ui")


@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}
