"""
scripts/ingest.py
CLI script to ingest documents into the Knowledge Graph RAG system.

Usage:
    python scripts/ingest.py --source data/sample_docs/
    python scripts/ingest.py --source path/to/document.pdf
    python scripts/ingest.py --url https://example.com/article
    python scripts/ingest.py --source data/ --no-propositioning
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger

from config.settings import settings
from src.graph.confidence import ConfidenceScorer
from src.graph.extractor import GraphExtractor
from src.graph.neo4j_client import Neo4jClient
from src.graph.versioning import GraphVersioner
from src.ingestion.chunker import TextChunker
from src.ingestion.loader import DocumentLoader
from src.ingestion.propositioning import Propositioning
from src.retrieval.vector_store import VectorStore


def build_pipeline():
    neo4j = Neo4jClient()
    versioner = GraphVersioner(neo4j)
    scorer = ConfidenceScorer(threshold=settings.CONFIDENCE_THRESHOLD)
    extractor = GraphExtractor(neo4j=neo4j, scorer=scorer, versioner=versioner)
    vector_store = VectorStore()
    loader = DocumentLoader()
    chunker = TextChunker()
    propositioning = Propositioning()
    return neo4j, extractor, vector_store, loader, chunker, propositioning


def run_ingestion(
    source: str | None,
    url: str | None,
    run_propositioning: bool,
    dry_run: bool,
) -> None:
    logger.info("Initialising pipeline components...")
    neo4j, extractor, vector_store, loader, chunker, propositioning = build_pipeline()

    # Load documents
    docs = []
    if source:
        logger.info(f"Loading from path: {source}")
        docs = list(loader.load_path(source))
    elif url:
        logger.info(f"Loading from URL: {url}")
        docs = list(loader.load_url(url))

    if not docs:
        logger.error("No documents loaded. Exiting.")
        return

    logger.info(f"Loaded {len(docs)} document(s)")

    for doc in docs:
        logger.info(f"  [{doc.doc_type.upper()}] {doc.source} ({len(doc.content)} chars)")

    if dry_run:
        logger.info("Dry run — stopping before extraction.")
        return

    # Chunk
    logger.info("Chunking documents...")
    chunks = chunker.chunk_many(docs)
    logger.info(f"Produced {len(chunks)} chunks")

    # Propositioning
    if run_propositioning:
        logger.info("Running propositioning...")
        propositions = propositioning.decompose_many(chunks)
        logger.info(f"Produced {len(propositions)} propositions")
    else:
        propositions = [
            {
                "proposition": c.text,
                "chunk_id": c.chunk_id,
                "source": c.source,
                "doc_id": c.doc_id,
                "metadata": c.metadata,
            }
            for c in chunks
        ]

    # Vector store
    logger.info("Upserting to vector store...")
    vector_store.upsert_chunks(chunks)

    # Graph extraction
    logger.info("Extracting knowledge graph triples...")
    stats = extractor.extract_and_store(propositions)

    # Print summary
    print("\n" + "=" * 50)
    print("  INGESTION COMPLETE")
    print("=" * 50)
    print(f"  Documents loaded:       {len(docs)}")
    print(f"  Chunks created:         {len(chunks)}")
    print(f"  Propositions created:   {len(propositions)}")
    print(f"  Triples accepted:       {stats.get('accepted', 0)}")
    print(f"  Triples for review:     {stats.get('review', 0)}")
    print(f"  Review queue size:      {stats.get('review_queue_size', 0)}")
    print(f"  Mean confidence:        {stats.get('mean_confidence', 0):.4f}")
    print("=" * 50 + "\n")

    # Show graph stats
    graph_stats = neo4j.stats()
    print(f"  Graph now has {graph_stats['node_count']} nodes, {graph_stats['edge_count']} edges")
    print(f"  Vector store: {vector_store.count()} chunks\n")

    neo4j.close()


def main():
    parser = argparse.ArgumentParser(
        description="Ingest documents into the Knowledge Graph RAG system"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--source", help="File or directory path to ingest")
    group.add_argument("--url", help="Web URL to ingest")
    parser.add_argument(
        "--no-propositioning",
        action="store_true",
        help="Skip propositioning step (faster, lower quality)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load and chunk only; don't extract or store",
    )
    args = parser.parse_args()

    run_ingestion(
        source=args.source,
        url=args.url,
        run_propositioning=not args.no_propositioning,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
