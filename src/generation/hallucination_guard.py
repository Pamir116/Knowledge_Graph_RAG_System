"""
src/generation/hallucination_guard.py
Post-generation hallucination detection using Natural Language Inference (NLI).

For every sentence in the generated answer, checks whether it is
entailed by (supported by) the retrieved context.
Sentences with entailment score < threshold are flagged as unsupported.

Model: cross-encoder/nli-deberta-v3-small (fast, accurate)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from loguru import logger

from config.settings import settings


@dataclass
class ClaimVerdict:
    """Verdict for a single claim/sentence."""
    claim: str
    is_supported: bool
    entailment_score: float
    best_supporting_context: Optional[str]


@dataclass
class GuardReport:
    """Full report for a generated answer."""
    answer: str
    verdicts: List[ClaimVerdict]
    flagged_claims: List[str]
    hallucination_rate: float   # fraction of unsupported claims
    is_safe: bool               # True if hallucination_rate < threshold
    threshold: float

    def summary(self) -> str:
        lines = [
            f"Hallucination rate: {self.hallucination_rate:.1%} "
            f"({'SAFE' if self.is_safe else 'FLAGGED'})",
        ]
        if self.flagged_claims:
            lines.append("Unsupported claims:")
            for c in self.flagged_claims:
                lines.append(f"  ⚠ {c}")
        return "\n".join(lines)


class HallucinationGuard:
    """
    NLI-based post-generation fact checker.

    Args:
        model_id:   HuggingFace NLI model.
        threshold:  Minimum entailment score to consider a claim supported.
        max_claims: Max sentences to check (for performance).
    """

    def __init__(
        self,
        model_id: str | None = None,
        threshold: float | None = None,
        max_claims: int = 20,
    ):
        self._model_id = model_id or settings.NLI_MODEL
        self._threshold = threshold or settings.NLI_ENTAILMENT_THRESHOLD
        self._max_claims = max_claims
        self._model = None  # lazy load

    # ── Public API ────────────────────────────────────────────────────────────

    def check(
        self,
        answer: str,
        context_items: List[dict],
    ) -> GuardReport:
        """
        Check an answer against its retrieved context.

        Returns a GuardReport with per-claim verdicts and summary stats.
        """
        self._ensure_model()

        # Extract context strings
        context_texts = [
            item.get("text", "")
            for item in context_items
            if item.get("text")
        ]
        if not context_texts:
            logger.warning("Hallucination guard: no context provided; skipping check")
            return self._empty_report(answer)

        # Split answer into claims
        claims = self._extract_claims(answer)[: self._max_claims]
        if not claims:
            return self._empty_report(answer)

        # Score each claim against context
        verdicts = []
        for claim in claims:
            verdict = self._verify_claim(claim, context_texts)
            verdicts.append(verdict)

        flagged = [v.claim for v in verdicts if not v.is_supported]
        total = len(verdicts)
        rate = len(flagged) / total if total > 0 else 0.0
        is_safe = rate <= 0.15  # allow up to 15% unsupported (e.g. transitions)

        report = GuardReport(
            answer=answer,
            verdicts=verdicts,
            flagged_claims=flagged,
            hallucination_rate=round(rate, 4),
            is_safe=is_safe,
            threshold=self._threshold,
        )

        if not is_safe:
            logger.warning(
                f"Hallucination guard: {len(flagged)}/{total} claims unsupported "
                f"(rate={rate:.1%})"
            )
        else:
            logger.debug(f"Hallucination guard: answer is safe (rate={rate:.1%})")

        return report

    # ── Private ───────────────────────────────────────────────────────────────

    def _verify_claim(
        self, claim: str, context_texts: List[str]
    ) -> ClaimVerdict:
        """
        Check if a single claim is entailed by any context passage.
        Returns the verdict with the best entailment score found.
        """
        best_score = 0.0
        best_context: Optional[str] = None

        for ctx in context_texts:
            pairs = [[ctx, claim]]
            try:
                raw_scores = self._model.predict(pairs)
                # DeBERTa NLI: [contradiction, neutral, entailment]
                probs = self._softmax(raw_scores[0])
                entailment = float(probs[2])
            except Exception as exc:
                logger.debug(f"NLI scoring error: {exc}")
                entailment = 0.0

            if entailment > best_score:
                best_score = entailment
                best_context = ctx

        is_supported = best_score >= self._threshold
        return ClaimVerdict(
            claim=claim,
            is_supported=is_supported,
            entailment_score=round(best_score, 4),
            best_supporting_context=best_context,
        )

    @staticmethod
    def _extract_claims(text: str) -> List[str]:
        """Split answer into individual claim sentences."""
        # Split on sentence boundaries
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        # Filter out very short sentences (e.g. "Yes.", "No.")
        return [
            s.strip()
            for s in sentences
            if len(s.strip()) > 20
        ]

    @staticmethod
    def _softmax(scores) -> List[float]:
        arr = np.array(scores, dtype=float)
        e = np.exp(arr - arr.max())
        return (e / e.sum()).tolist()

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self._model_id)
            logger.info(f"Loaded NLI model: {self._model_id}")
        except Exception as exc:
            logger.error(f"Could not load NLI model: {exc}")
            self._model = _DummyNLI()

    @staticmethod
    def _empty_report(answer: str) -> GuardReport:
        return GuardReport(
            answer=answer,
            verdicts=[],
            flagged_claims=[],
            hallucination_rate=0.0,
            is_safe=True,
            threshold=settings.NLI_ENTAILMENT_THRESHOLD,
        )


class _DummyNLI:
    """Fallback when NLI model cannot be loaded."""
    def predict(self, pairs):
        return [[0.0, 0.5, 0.5] for _ in pairs]
