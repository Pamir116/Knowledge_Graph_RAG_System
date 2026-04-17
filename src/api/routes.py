"""
src/api/routes.py
All API route handlers.

Endpoints:
  POST /query              - Ask a question (hybrid RAG)
  POST /ingest/file        - Ingest an uploaded file
  POST /ingest/url         - Ingest a web URL
  GET  /graph/stats        - Graph statistics
  POST /graph/search       - Full-text node search
  POST /graph/subgraph     - Retrieve subgraph for given node IDs
  GET  /review             - List review queue items
  POST /review/accept      - Accept a review item
  POST /review/reject      - Reject a review item
  POST /version/as-of      - Graph state at a past timestamp
  POST /version/rollback   - Roll back a document's contributions
  GET  /version/changelog  - Recent version log
  POST /evaluate           - Run RAGAS evaluation on test cases
  GET  /health             - Health check
"""

from __future__ import annotations

import time
from typing import Any, AsyncIterator

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from groq import RateLimitError as GroqRateLimitError
from loguru import logger

from .models import (
    AcceptReviewRequest,
    AsOfRequest,
    EvalRequest,
    EvalSummaryResponse,
    GraphStatsResponse,
    GuardResult,
    IngestResponse,
    IngestURLRequest,
    NodeSearchRequest,
    QueryRequest,
    QueryResponse,
    ReviewItemResponse,
    RollbackRequest,
    SubgraphRequest,
    SubgraphResponse,
    ContextItem,
)
from .state import AppState
from src.evaluation.evaluator import TestCase
from src.graph.extractor import ReviewItem


router = APIRouter()


def get_state(request: Request) -> AppState:
    return request.app.state.components


# ── Query ──────────────────────────────────────────────────────────────────────

@router.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest, state: AppState = Depends(get_state)):
    """
    Ask a question. Runs full hybrid RAG pipeline:
    vector search + graph traversal → fusion → generation → hallucination guard.
    """
    t0 = time.perf_counter()

    # 1. Vector retrieval
    vector_results = state.vector_store.similarity_search(req.question, top_k=req.top_k)

    # 2. Graph retrieval
    graph_results = state.graph_retriever.retrieve(req.question)

    # 3. Fuse
    fused = state.fusion.fuse(
        vector_results=vector_results,
        graph_results=graph_results,
        top_n=req.top_k,
    )

    # 4. Trim to context window
    fused = state.generator.build_context_window(fused, max_chars=12_000)

    # 5. Generate
    if req.stream:
        async def _stream() -> AsyncIterator[bytes]:
            async for token in state.generator.stream(req.question, fused):
                yield token.encode()
        return StreamingResponse(_stream(), media_type="text/plain")

    try:
        gen = state.generator.generate(req.question, fused)
    except GroqRateLimitError as e:
        raise HTTPException(status_code=429, detail=f"Groq rate limit reached: {e}")

    # 6. Hallucination guard
    guard_result = None
    if req.run_guard:
        report = state.guard.check(gen["answer"], fused)
        guard_result = GuardResult(
            is_safe=report.is_safe,
            hallucination_rate=report.hallucination_rate,
            flagged_claims=report.flagged_claims,
        )

    latency = (time.perf_counter() - t0) * 1000

    context_items = [
        ContextItem(
            text=item["text"],
            score=item.get("score", item.get("_rrf_score", 0.0)),
            source="graph" if item.get("metadata", {}).get("node_id") else "vector",
            metadata=item.get("metadata", {}),
        )
        for item in fused
    ]

    return QueryResponse(
        question=req.question,
        answer=gen["answer"],
        context_items=context_items,
        guard=guard_result,
        prompt_tokens=gen.get("prompt_tokens", 0),
        completion_tokens=gen.get("completion_tokens", 0),
        latency_ms=round(latency, 1),
    )


# ── Ingestion ──────────────────────────────────────────────────────────────────

@router.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(
    file: UploadFile = File(...),
    state: AppState = Depends(get_state),
):
    """Upload and ingest a document file (PDF, DOCX, TXT)."""
    import tempfile, os
    suffix = "." + (file.filename or "file.txt").rsplit(".", 1)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        return await _run_ingestion(tmp_path, state)
    finally:
        os.unlink(tmp_path)


@router.post("/ingest/url", response_model=IngestResponse)
async def ingest_url(req: IngestURLRequest, state: AppState = Depends(get_state)):
    """Ingest a web page by URL."""
    docs = list(state.loader.load_url(req.url))
    return await _run_ingestion_from_docs(docs, state, run_propositioning=req.run_propositioning)


async def _run_ingestion(path: str, state: AppState) -> IngestResponse:
    docs = list(state.loader.load_path(path))
    return await _run_ingestion_from_docs(docs, state, run_propositioning=True)


async def _run_ingestion_from_docs(docs, state: AppState, run_propositioning: bool = True) -> IngestResponse:
    if not docs:
        raise HTTPException(status_code=400, detail="No content could be extracted from source")

    doc = docs[0]
    # Chunking
    chunks = state.chunker.chunk_many(docs)
    # Propositioning
    try:
        propositions = state.propositioning.decompose_many(chunks) if run_propositioning else [
            {"proposition": c.text, "chunk_id": c.chunk_id, "source": c.source,
             "doc_id": c.doc_id, "metadata": c.metadata}
            for c in chunks
        ]
    except GroqRateLimitError as e:
        raise HTTPException(status_code=429, detail=f"Groq rate limit reached: {e}")
    # Vector store
    state.vector_store.upsert_chunks(chunks)
    # Graph extraction
    try:
        stats = state.extractor.extract_and_store(propositions) if state.extractor else {"accepted": 0, "review": 0, "review_queue_size": 0}
    except GroqRateLimitError as e:
        raise HTTPException(status_code=429, detail=f"Groq rate limit reached: {e}")

    return IngestResponse(
        doc_id=doc.doc_id,
        source=doc.source,
        chunks_created=len(chunks),
        propositions_created=len(propositions),
        triples_accepted=stats.get("accepted", 0),
        triples_queued_for_review=stats.get("review", 0),
        review_queue_size=stats.get("review_queue_size", 0),
    )


# ── Graph ──────────────────────────────────────────────────────────────────────

@router.get("/graph/stats", response_model=GraphStatsResponse)
async def graph_stats(state: AppState = Depends(get_state)):
    if state.neo4j is None:
        return GraphStatsResponse(node_count=0, edge_count=0, label_distribution={}, vector_count=state.vector_store.count())
    stats = state.neo4j.stats()
    return GraphStatsResponse(
        node_count=stats["node_count"],
        edge_count=stats["edge_count"],
        label_distribution=stats.get("label_distribution", {}),
        vector_count=state.vector_store.count(),
    )


@router.post("/graph/search")
async def graph_search(req: NodeSearchRequest, state: AppState = Depends(get_state)):
    if state.neo4j is None:
        return {"results": []}
    results = state.neo4j.search_nodes(req.query, limit=req.limit)
    return {"results": results}


@router.post("/graph/subgraph", response_model=SubgraphResponse)
async def subgraph(req: SubgraphRequest, state: AppState = Depends(get_state)):
    if state.neo4j is None:
        return SubgraphResponse(nodes=[], edges=[])
    data = state.neo4j.get_subgraph(req.node_ids, max_hops=req.max_hops)
    return SubgraphResponse(nodes=data["nodes"], edges=data["edges"])


# ── Review queue ───────────────────────────────────────────────────────────────

@router.get("/review")
async def list_review(state: AppState = Depends(get_state)):
    if state.extractor is None:
        return {"count": 0, "items": []}
    items = state.extractor.list_review_queue()
    return {
        "count": len(items),
        "items": [
            ReviewItemResponse(
                triple=item.triple,
                confidence=item.confidence,
                proposition=item.proposition,
                chunk_id=item.chunk_id,
                doc_id=item.doc_id,
            )
            for item in items
        ],
    }


@router.post("/review/accept")
async def accept_review(req: AcceptReviewRequest, state: AppState = Depends(get_state)):
    if state.extractor is None:
        raise HTTPException(status_code=503, detail="Graph features unavailable: Neo4j not connected")
    item = ReviewItem(
        triple=req.triple,
        confidence=1.0,
        proposition=req.proposition,
        chunk_id=req.chunk_id,
        doc_id=req.doc_id,
    )
    state.extractor.accept_review_item(item)
    return {"status": "accepted", "triple": req.triple}


@router.post("/review/reject")
async def reject_review(req: AcceptReviewRequest, state: AppState = Depends(get_state)):
    # Simply log the rejection; item is already not in the graph
    logger.info(f"Review item rejected: {req.triple}")
    return {"status": "rejected", "triple": req.triple}


# ── Versioning ─────────────────────────────────────────────────────────────────

@router.post("/version/as-of")
async def as_of(req: AsOfRequest, state: AppState = Depends(get_state)):
    if state.versioner is None:
        raise HTTPException(status_code=503, detail="Graph features unavailable: Neo4j not connected")
    snapshot = state.versioner.as_of(req.iso_timestamp)
    return {
        "timestamp": req.iso_timestamp,
        "node_count": len(snapshot["nodes"]),
        "edge_count": len(snapshot["edges"]),
        "snapshot": snapshot,
    }


@router.post("/version/rollback")
async def rollback(req: RollbackRequest, state: AppState = Depends(get_state)):
    if state.versioner is None:
        raise HTTPException(status_code=503, detail="Graph features unavailable: Neo4j not connected")
    deleted = state.versioner.rollback_doc(req.doc_id)
    state.vector_store.delete_by_doc_id(req.doc_id)
    return {"status": "rolled_back", "doc_id": req.doc_id, "edges_deleted": deleted}


@router.get("/version/changelog")
async def changelog(since: str | None = None, state: AppState = Depends(get_state)):
    if state.versioner is None:
        return {"count": 0, "entries": []}
    entries = state.versioner.changelog(since=since, limit=100)
    return {"count": len(entries), "entries": entries}


# ── Evaluation ─────────────────────────────────────────────────────────────────

@router.post("/evaluate", response_model=EvalSummaryResponse)
async def evaluate(req: EvalRequest, state: AppState = Depends(get_state)):
    test_cases = [
        TestCase(
            question=tc.question,
            ground_truth=tc.ground_truth,
            answer=tc.answer,
            contexts=tc.contexts,
            hallucination_rate=tc.hallucination_rate,
        )
        for tc in req.test_cases
    ]
    report = state.evaluator.evaluate_batch(test_cases)
    summary = report.summary()
    alerts = report.check_alerts()
    if alerts:
        for alert in alerts:
            logger.warning(alert)
    return EvalSummaryResponse(**summary, alerts=alerts)
