"""
config/settings.py
Central configuration loaded from environment variables.
All modules import from here — never read os.environ directly.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
load_dotenv(Path(__file__).parent.parent / ".env")


class Settings:
    # ── LLM ──────────────────────────────────────────
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    # Kept for backwards-compatibility references in docstrings/comments
    CLAUDE_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    # ── Neo4j ─────────────────────────────────────────
    NEO4J_URL: str = os.getenv("NEO4J_URL", "bolt://localhost:7687")
    NEO4J_USERNAME: str = os.getenv("NEO4J_USERNAME", "neo4j")
    NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "")

    # ── Vector DB ─────────────────────────────────────
    VECTOR_BACKEND: str = os.getenv("VECTOR_BACKEND", "chroma")
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
    PINECONE_API_KEY: str = os.getenv("PINECONE_API_KEY", "")
    PINECONE_INDEX_NAME: str = os.getenv("PINECONE_INDEX_NAME", "kg-rag")

    # ── Graph Extraction ──────────────────────────────
    CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.45"))
    MAX_HOPS: int = int(os.getenv("MAX_HOPS", "2"))
    TOP_K_VECTOR: int = int(os.getenv("TOP_K_VECTOR", "6"))
    TOP_K_GRAPH: int = int(os.getenv("TOP_K_GRAPH", "4"))

    # Allowed graph entity and relationship types
    ALLOWED_NODES: list[str] = [
        "Person", "Company", "University", "Product", "Concept",
        "Technology", "Event", "Location", "Disease", "Drug",
    ]
    ALLOWED_RELATIONSHIPS: list[tuple[str, str, str]] = [
        ("Person", "WORKS_AT", "Company"),
        ("Person", "FOUNDED", "Company"),
        ("Person", "STUDIED_AT", "University"),
        ("Person", "KNOWS", "Person"),
        ("Company", "USES", "Technology"),
        ("Company", "DEVELOPS", "Product"),
        ("Product", "BASED_ON", "Technology"),
        ("Concept", "RELATED_TO", "Concept"),
        ("Technology", "ENABLES", "Concept"),
        ("Disease", "TREATED_BY", "Drug"),
        ("Event", "INVOLVES", "Person"),
        ("Event", "LOCATED_IN", "Location"),
    ]

    # ── Hallucination Guard ───────────────────────────
    NLI_MODEL: str = os.getenv(
        "NLI_MODEL", "cross-encoder/nli-deberta-v3-small"
    )
    NLI_ENTAILMENT_THRESHOLD: float = float(
        os.getenv("NLI_ENTAILMENT_THRESHOLD", "0.5")
    )

    # ── Evaluation ────────────────────────────────────
    RAGAS_ENABLED: bool = os.getenv("RAGAS_ENABLED", "true").lower() == "true"
    FAITHFULNESS_ALERT_THRESHOLD: float = float(
        os.getenv("FAITHFULNESS_ALERT_THRESHOLD", "0.80")
    )
    CONTEXT_RECALL_ALERT_THRESHOLD: float = float(
        os.getenv("CONTEXT_RECALL_ALERT_THRESHOLD", "0.70")
    )

    # ── API ───────────────────────────────────────────
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    # ── Dynamic Updates ───────────────────────────────
    KAFKA_BOOTSTRAP_SERVERS: str = os.getenv(
        "KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"
    )
    KAFKA_TOPIC_DOCS: str = os.getenv("KAFKA_TOPIC_DOCS", "doc-updates")


settings = Settings()
