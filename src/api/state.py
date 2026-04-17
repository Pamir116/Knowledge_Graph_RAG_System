"""
src/api/state.py
Holds and initialises all shared application components.
Injected into FastAPI app.state on startup.
"""

from __future__ import annotations

from loguru import logger

from config.settings import settings
from src.graph.confidence import ConfidenceScorer
from src.graph.extractor import GraphExtractor
from src.graph.neo4j_client import Neo4jClient
from src.graph.versioning import GraphVersioner
from src.generation.generator import Generator
from src.generation.hallucination_guard import HallucinationGuard
from src.ingestion.chunker import TextChunker
from src.ingestion.loader import DocumentLoader
from src.ingestion.propositioning import Propositioning
from src.retrieval.fusion import HybridFusion
from src.retrieval.graph_retriever import GraphRetriever
from src.retrieval.vector_store import VectorStore
from src.evaluation.evaluator import RAGEvaluator


class AppState:
    """
    Singleton holder for all pipeline components.
    Created once at startup; injected into every request via dependency.
    """

    def __init__(self):
        # Initialised lazily in .initialise()
        self.neo4j: Neo4jClient | None = None
        self.versioner: GraphVersioner | None = None
        self.scorer: ConfidenceScorer | None = None
        self.extractor: GraphExtractor | None = None
        self.vector_store: VectorStore | None = None
        self.graph_retriever: GraphRetriever | None = None
        self.fusion: HybridFusion | None = None
        self.generator: Generator | None = None
        self.guard: HallucinationGuard | None = None
        self.evaluator: RAGEvaluator | None = None
        self.loader: DocumentLoader | None = None
        self.chunker: TextChunker | None = None
        self.propositioning: Propositioning | None = None

    async def initialise(self) -> None:
        """Initialise all components. Called once on startup."""
        logger.info("Initialising pipeline components...")

        # Graph layer
        try:
            self.neo4j = Neo4jClient()
            self.versioner = GraphVersioner(self.neo4j)
            self.scorer = ConfidenceScorer(threshold=settings.CONFIDENCE_THRESHOLD)
            self.extractor = GraphExtractor(
                neo4j=self.neo4j,
                scorer=self.scorer,
                versioner=self.versioner,
            )
        except Exception as exc:
            logger.warning(f"Neo4j unavailable ({exc}); graph features disabled.")
            self.neo4j = None
            self.versioner = None
            self.scorer = None
            self.extractor = None

        # Vector layer
        self.vector_store = VectorStore()

        # Retrieval layer
        self.graph_retriever = GraphRetriever(
            neo4j=self.neo4j,
            max_hops=settings.MAX_HOPS,
            top_k=settings.TOP_K_GRAPH,
        )
        self.fusion = HybridFusion(
            vector_weight=0.5,
            graph_weight=0.5,
        )

        # Generation layer
        self.generator = Generator()
        self.guard = HallucinationGuard()

        # Ingestion layer
        self.loader = DocumentLoader()
        self.chunker = TextChunker()
        self.propositioning = Propositioning()

        # Evaluation
        self.evaluator = RAGEvaluator()

        logger.info("All components initialised successfully.")

    async def shutdown(self) -> None:
        if self.neo4j:
            self.neo4j.close()
        logger.info("Components shut down.")
