"""
src/api/models.py
Pydantic request and response models for all API endpoints.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ── Query ─────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="The question to answer")
    top_k: int = Field(8, ge=1, le=20, description="Number of context items to retrieve")
    max_hops: Optional[int] = Field(None, ge=1, le=4, description="Override graph traversal depth")
    run_guard: bool = Field(True, description="Run hallucination guard on answer")
    stream: bool = Field(False, description="Stream the response token by token")


class ContextItem(BaseModel):
    text: str
    score: float
    source: str  # "vector" | "graph"
    metadata: Dict[str, Any] = {}


class GuardResult(BaseModel):
    is_safe: bool
    hallucination_rate: float
    flagged_claims: List[str] = []


class QueryResponse(BaseModel):
    question: str
    answer: str
    context_items: List[ContextItem]
    guard: Optional[GuardResult] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


# ── Ingestion ─────────────────────────────────────────────────────────────────

class IngestURLRequest(BaseModel):
    url: str = Field(..., description="Web URL to ingest")
    run_propositioning: bool = Field(True, description="Apply propositioning step")


class IngestResponse(BaseModel):
    doc_id: str
    source: str
    chunks_created: int
    propositions_created: int
    triples_accepted: int
    triples_queued_for_review: int
    review_queue_size: int


# ── Graph ─────────────────────────────────────────────────────────────────────

class GraphStatsResponse(BaseModel):
    node_count: int
    edge_count: int
    label_distribution: Dict[str, int] = {}
    vector_count: int = 0


class NodeSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    limit: int = Field(10, ge=1, le=50)


class NodeResponse(BaseModel):
    id: str
    name: str
    labels: List[str] = []
    properties: Dict[str, Any] = {}


class SubgraphRequest(BaseModel):
    node_ids: List[str] = Field(..., min_length=1)
    max_hops: int = Field(1, ge=1, le=3)


class SubgraphResponse(BaseModel):
    nodes: List[Dict[str, Any]]
    edges: List[Dict[str, Any]]


# ── Review queue ──────────────────────────────────────────────────────────────

class ReviewItemResponse(BaseModel):
    triple: Dict[str, str]
    confidence: float
    proposition: str
    chunk_id: str
    doc_id: str


class AcceptReviewRequest(BaseModel):
    chunk_id: str
    doc_id: str
    triple: Dict[str, str]
    proposition: str


# ── Versioning ────────────────────────────────────────────────────────────────

class AsOfRequest(BaseModel):
    iso_timestamp: str = Field(..., description="ISO 8601 timestamp, e.g. 2025-01-01T00:00:00Z")


class RollbackRequest(BaseModel):
    doc_id: str = Field(..., description="Document ID whose contributions to remove")


# ── Evaluation ────────────────────────────────────────────────────────────────

class EvalTestCase(BaseModel):
    question: str
    ground_truth: str
    answer: str
    contexts: List[str]
    hallucination_rate: float = 0.0


class EvalRequest(BaseModel):
    test_cases: List[EvalTestCase] = Field(..., min_length=1)


class EvalSummaryResponse(BaseModel):
    faithfulness: float
    answer_relevancy: float
    context_recall: float
    context_precision: float
    hallucination_rate: float
    n_cases: int
    n_passing: int
    alerts: List[str] = []
