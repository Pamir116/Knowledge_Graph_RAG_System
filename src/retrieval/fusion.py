"""
src/retrieval/fusion.py
Merges results from vector search and graph traversal using
Reciprocal Rank Fusion (RRF).

RRF formula:  RRF(d) = Σ 1 / (k + rank(d))
where k=60 is the standard smoothing constant.

Also provides cosine-based deduplication to remove near-duplicate
passages before sending context to the LLM.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Tuple

import numpy as np
from loguru import logger

from config.settings import settings


class HybridFusion:
    """
    Combines vector search results and graph retrieval results
    into a single ranked context list.

    Args:
        vector_weight:  Weight for vector search ranking (0–1).
        graph_weight:   Weight for graph retrieval ranking (0–1).
        k:              RRF smoothing constant (default 60).
        dedup_threshold: Cosine similarity threshold for deduplication.
    """

    def __init__(
        self,
        vector_weight: float = 0.5,
        graph_weight: float = 0.5,
        k: int = 60,
        dedup_threshold: float = 0.92,
    ):
        assert abs(vector_weight + graph_weight - 1.0) < 1e-6, \
            "vector_weight + graph_weight must equal 1.0"
        self.vector_weight = vector_weight
        self.graph_weight = graph_weight
        self.k = k
        self.dedup_threshold = dedup_threshold

    def fuse(
        self,
        vector_results: List[Dict[str, Any]],
        graph_results: List[Dict[str, Any]],
        top_n: int = 8,
    ) -> List[Dict[str, Any]]:
        """
        Merge and re-rank results from both retrievers.

        Each result dict must have:
          - "text": str
          - "metadata": dict
          - "score": float (optional, used as tiebreaker)

        Returns up to top_n deduplicated, fused results.
        """
        all_items: Dict[str, Dict] = {}  # text_hash → item

        # Index items from both sources
        for item in vector_results:
            key = self._text_key(item["text"])
            if key not in all_items:
                all_items[key] = {**item, "_vector_rank": None, "_graph_rank": None}

        for item in graph_results:
            key = self._text_key(item["text"])
            if key not in all_items:
                all_items[key] = {**item, "_vector_rank": None, "_graph_rank": None}

        # Assign ranks
        for rank, item in enumerate(vector_results):
            key = self._text_key(item["text"])
            if key in all_items:
                all_items[key]["_vector_rank"] = rank

        for rank, item in enumerate(graph_results):
            key = self._text_key(item["text"])
            if key in all_items:
                all_items[key]["_graph_rank"] = rank

        # Compute RRF scores
        k = self.k
        for key, item in all_items.items():
            vr = item["_vector_rank"]
            gr = item["_graph_rank"]
            rrf = 0.0
            if vr is not None:
                rrf += self.vector_weight / (k + vr + 1)
            if gr is not None:
                rrf += self.graph_weight / (k + gr + 1)
            item["_rrf_score"] = rrf

        # Sort by RRF score
        ranked = sorted(all_items.values(), key=lambda x: x["_rrf_score"], reverse=True)

        # Deduplicate near-identical passages
        deduped = self._deduplicate(ranked)

        result = deduped[:top_n]
        logger.debug(
            f"Fusion: {len(vector_results)} vector + {len(graph_results)} graph "
            f"→ {len(ranked)} merged → {len(result)} after dedup/truncation"
        )
        return result

    def explain(self, fused: List[Dict]) -> str:
        """Human-readable explanation of fusion scores."""
        lines = ["Fusion ranking:"]
        for i, item in enumerate(fused, 1):
            vr = item.get("_vector_rank")
            gr = item.get("_graph_rank")
            rrf = item.get("_rrf_score", 0)
            src = "both" if (vr is not None and gr is not None) \
                else ("vector" if vr is not None else "graph")
            lines.append(
                f"  {i}. [{src}] RRF={rrf:.4f} | "
                f"V-rank={vr} G-rank={gr} | "
                f"{item['text'][:60]}..."
            )
        return "\n".join(lines)

    # ── Private ───────────────────────────────────────────────────────────────

    def _deduplicate(self, items: List[Dict]) -> List[Dict]:
        """
        Remove items whose text is nearly identical to an already-selected item.
        Uses character-level Jaccard similarity as a fast approximation.
        """
        selected = []
        selected_texts = []

        for item in items:
            text = item.get("text", "")
            if not text.strip():
                continue
            if not selected_texts:
                selected.append(item)
                selected_texts.append(text)
                continue
            # Check similarity against all selected
            duplicate = False
            for sel_text in selected_texts:
                if self._jaccard(text, sel_text) >= self.dedup_threshold:
                    duplicate = True
                    break
            if not duplicate:
                selected.append(item)
                selected_texts.append(text)

        return selected

    @staticmethod
    def _jaccard(a: str, b: str, n: int = 3) -> float:
        """Character n-gram Jaccard similarity."""
        if not a or not b:
            return 0.0
        shingles_a = set(a[i : i + n] for i in range(len(a) - n + 1))
        shingles_b = set(b[i : i + n] for i in range(len(b) - n + 1))
        if not shingles_a or not shingles_b:
            return 0.0
        intersection = len(shingles_a & shingles_b)
        union = len(shingles_a | shingles_b)
        return intersection / union

    @staticmethod
    def _text_key(text: str) -> str:
        return hashlib.md5(text.strip().encode()).hexdigest()
