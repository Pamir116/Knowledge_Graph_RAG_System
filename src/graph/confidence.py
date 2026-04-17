"""
src/graph/confidence.py
Assigns a confidence score (0.0–1.0) to each extracted graph triple.

Strategy 1 (preferred): Use logprobs from the extraction LLM call to
compute the geometric mean probability of the tokens representing the
relationship label. High logprob → high confidence.

Strategy 2 (fallback): Run a lightweight cross-encoder that takes
(source_entity, relation, target_entity, supporting_text) as input
and outputs an entailment score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from loguru import logger


@dataclass
class ScoredTriple:
    subject: str
    relation: str
    obj: str
    confidence: float          # 0.0 – 1.0
    supporting_text: str       # proposition that produced this triple
    chunk_id: str
    doc_id: str
    metadata: dict
    subject_type: str = "Entity"
    object_type: str = "Entity"


class ConfidenceScorer:
    """
    Scores extracted triples using logprob-based or cross-encoder approach.

    Args:
        threshold:       Min confidence to auto-accept a triple (rest go to review queue).
        use_cross_encoder: If True, use a cross-encoder model as secondary scorer.
        cross_encoder_model: HuggingFace model ID.
    """

    def __init__(
        self,
        threshold: float = 0.75,
        use_cross_encoder: bool = False,
        cross_encoder_model: str = "cross-encoder/nli-deberta-v3-small",
    ):
        self.threshold = threshold
        self._cross_encoder = None
        if use_cross_encoder:
            self._load_cross_encoder(cross_encoder_model)

    def score_from_logprobs(
        self,
        triple: dict,
        logprobs: List[float],
        supporting_text: str,
        chunk_id: str,
        doc_id: str,
        metadata: dict,
    ) -> ScoredTriple:
        """
        Compute confidence from LLM logprobs for the relation tokens.
        logprobs: list of log-probabilities (floats ≤ 0) for each output token.
        """
        if not logprobs:
            confidence = 0.5  # neutral fallback
        else:
            # Geometric mean of token probabilities
            avg_logprob = np.mean(logprobs)
            confidence = float(math.exp(avg_logprob))
            confidence = max(0.0, min(1.0, confidence))

        return ScoredTriple(
            subject=triple.get("subject", ""),
            relation=triple.get("relation", ""),
            obj=triple.get("object", ""),
            confidence=confidence,
            supporting_text=supporting_text,
            chunk_id=chunk_id,
            doc_id=doc_id,
            metadata=metadata,
            subject_type=triple.get("subject_type", "Entity"),
            object_type=triple.get("object_type", "Entity"),
        )

    def score_from_text(
        self,
        triple: dict,
        supporting_text: str,
        chunk_id: str,
        doc_id: str,
        metadata: dict,
    ) -> ScoredTriple:
        """
        Cross-encoder fallback: score (premise=supporting_text, hypothesis=triple_as_text).
        Returns entailment probability as confidence.
        """
        confidence = 0.5  # default when cross-encoder not loaded
        if self._cross_encoder is not None:
            hypothesis = (
                f"{triple.get('subject')} {triple.get('relation')} {triple.get('object')}."
            )
            try:
                score = self._cross_encoder.predict([[supporting_text, hypothesis]])[0]
                # DeBERTa NLI output: [contradiction, neutral, entailment]
                probs = self._softmax(score)
                confidence = float(probs[2])  # entailment
            except Exception as exc:
                logger.warning(f"Cross-encoder scoring failed: {exc}")

        return ScoredTriple(
            subject=triple.get("subject", ""),
            relation=triple.get("relation", ""),
            obj=triple.get("object", ""),
            confidence=confidence,
            supporting_text=supporting_text,
            chunk_id=chunk_id,
            doc_id=doc_id,
            metadata=metadata,
            subject_type=triple.get("subject_type", "Entity"),
            object_type=triple.get("object_type", "Entity"),
        )

    def partition(
        self, scored: List[ScoredTriple]
    ) -> tuple[List[ScoredTriple], List[ScoredTriple]]:
        """
        Split triples into (accepted, review_queue) based on threshold.
        Returns (accepted, needs_review).
        """
        accepted = [t for t in scored if t.confidence >= self.threshold]
        review = [t for t in scored if t.confidence < self.threshold]
        logger.info(
            f"Confidence partition: {len(accepted)} accepted, "
            f"{len(review)} queued for review "
            f"(threshold={self.threshold})"
        )
        return accepted, review

    # ── Private ───────────────────────────────────────────────────────────────

    def _load_cross_encoder(self, model_id: str) -> None:
        try:
            from sentence_transformers import CrossEncoder
            self._cross_encoder = CrossEncoder(model_id)
            logger.info(f"Loaded cross-encoder: {model_id}")
        except Exception as exc:
            logger.warning(f"Could not load cross-encoder ({exc}); using logprob scoring only")

    @staticmethod
    def _softmax(scores: List[float]) -> List[float]:
        e = np.exp(np.array(scores) - np.max(scores))
        return (e / e.sum()).tolist()

    def describe(self, scored: List[ScoredTriple]) -> dict:
        """Summary statistics for a batch of scored triples."""
        if not scored:
            return {}
        confidences = [t.confidence for t in scored]
        return {
            "count": len(scored),
            "mean_confidence": round(float(np.mean(confidences)), 4),
            "min_confidence": round(float(np.min(confidences)), 4),
            "max_confidence": round(float(np.max(confidences)), 4),
            "accepted": sum(1 for c in confidences if c >= self.threshold),
            "review": sum(1 for c in confidences if c < self.threshold),
            "threshold": self.threshold,
        }
