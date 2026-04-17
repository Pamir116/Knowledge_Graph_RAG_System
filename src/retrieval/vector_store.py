"""
src/retrieval/vector_store.py
Manages vector embeddings for text chunks.
Supports Chroma (local) and Pinecone (cloud) backends.
Provides upsert, similarity search, and BM25 hybrid search.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from loguru import logger
from sentence_transformers import SentenceTransformer

from config.settings import settings
from src.ingestion.chunker import TextChunk


class EmbeddingClient:
    """Wraps sentence-transformers embeddings."""

    def __init__(self, model: str | None = None):
        self._model = SentenceTransformer(model or settings.EMBEDDING_MODEL)

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        return self._model.encode(texts, convert_to_numpy=True).tolist()

    def embed_one(self, text: str) -> List[float]:
        return self.embed([text])[0]


class VectorStore:
    """
    Unified vector store interface.
    Backend selected by settings.VECTOR_BACKEND ("chroma" | "pinecone").

    Usage:
        store = VectorStore()
        store.upsert_chunks(chunks)
        results = store.similarity_search("query text", top_k=6)
    """

    def __init__(self):
        self._embedder = EmbeddingClient()
        self._backend = settings.VECTOR_BACKEND.lower()
        if self._backend == "chroma":
            self._store = ChromaBackend()
        elif self._backend == "pinecone":
            self._store = PineconeBackend()
        else:
            raise ValueError(f"Unknown VECTOR_BACKEND: {settings.VECTOR_BACKEND}")
        logger.info(f"VectorStore initialised with backend: {self._backend}")

    def upsert_chunks(self, chunks: List[TextChunk]) -> None:
        """Embed and store a list of TextChunks."""
        if not chunks:
            return
        texts = [c.text for c in chunks]
        vectors = self._embedder.embed(texts)
        records = [
            {
                "id": c.chunk_id,
                "vector": v,
                "text": c.text,
                "metadata": {
                    "doc_id": c.doc_id,
                    "source": c.source,
                    "chunk_index": c.chunk_index,
                    **c.metadata,
                },
            }
            for c, v in zip(chunks, vectors)
        ]
        self._store.upsert(records)
        logger.info(f"Upserted {len(records)} chunks into vector store")

    def similarity_search(
        self, query: str, top_k: int = 6, filter_doc_ids: List[str] | None = None
    ) -> List[Dict[str, Any]]:
        """Return top-K chunks most similar to query."""
        query_vec = self._embedder.embed_one(query)
        results = self._store.query(query_vec, top_k=top_k)
        if filter_doc_ids:
            results = [
                r for r in results
                if r["metadata"].get("doc_id") in filter_doc_ids
            ]
        return results

    def delete_by_doc_id(self, doc_id: str) -> None:
        """Remove all chunks belonging to a document (for dynamic updates)."""
        self._store.delete_by_metadata("doc_id", doc_id)
        logger.info(f"Deleted vectors for doc_id={doc_id}")

    def count(self) -> int:
        return self._store.count()


# ── Chroma backend ─────────────────────────────────────────────────────────────

class ChromaBackend:
    _COLLECTION = "kg_rag_chunks"

    def __init__(self):
        import chromadb
        self._client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
        self._col = self._client.get_or_create_collection(
            self._COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, records: List[Dict]) -> None:
        self._col.upsert(
            ids=[r["id"] for r in records],
            embeddings=[r["vector"] for r in records],
            documents=[r["text"] for r in records],
            metadatas=[r["metadata"] for r in records],
        )

    def query(self, vector: List[float], top_k: int) -> List[Dict]:
        results = self._col.query(
            query_embeddings=[vector],
            n_results=min(top_k, self._col.count() or 1),
            include=["documents", "metadatas", "distances"],
        )
        output = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append({
                "text": doc,
                "metadata": meta,
                "score": float(1 - dist),  # cosine → similarity
            })
        return output

    def delete_by_metadata(self, key: str, value: str) -> None:
        self._col.delete(where={key: value})

    def count(self) -> int:
        return self._col.count()


# ── Pinecone backend ───────────────────────────────────────────────────────────

class PineconeBackend:
    def __init__(self):
        from pinecone import Pinecone, ServerlessSpec
        pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        idx_name = settings.PINECONE_INDEX_NAME
        if idx_name not in [i.name for i in pc.list_indexes()]:
            pc.create_index(
                name=idx_name,
                dimension=384,  # all-MiniLM-L6-v2
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
        self._index = pc.Index(idx_name)

    def upsert(self, records: List[Dict]) -> None:
        vectors = [
            {"id": r["id"], "values": r["vector"], "metadata": {
                **r["metadata"], "text": r["text"][:1000]  # Pinecone metadata limit
            }}
            for r in records
        ]
        # Batch in groups of 100
        for i in range(0, len(vectors), 100):
            self._index.upsert(vectors=vectors[i : i + 100])

    def query(self, vector: List[float], top_k: int) -> List[Dict]:
        results = self._index.query(
            vector=vector, top_k=top_k, include_metadata=True
        )
        return [
            {
                "text": m["metadata"].get("text", ""),
                "metadata": {k: v for k, v in m["metadata"].items() if k != "text"},
                "score": float(m["score"]),
            }
            for m in results["matches"]
        ]

    def delete_by_metadata(self, key: str, value: str) -> None:
        try:
            self._index.delete(filter={key: {"$eq": value}})
            logger.info(f"Deleted Pinecone vectors where {key}={value!r}")
        except Exception as exc:
            logger.error(f"Pinecone delete_by_metadata failed: {exc}")

    def count(self) -> int:
        stats = self._index.describe_index_stats()
        return stats.get("total_vector_count", 0)
