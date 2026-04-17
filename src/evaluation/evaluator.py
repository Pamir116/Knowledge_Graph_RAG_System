"""
src/evaluation/evaluator.py
RAGAS-based evaluation pipeline for the Knowledge Graph RAG system.

Metrics computed:
  - faithfulness:       Are claims in the answer supported by context?
  - answer_relevancy:   Does the answer address the question?
  - context_recall:     Does the context cover the ground-truth answer?
  - context_precision:  Is the context precise (low noise)?
  - hallucination_rate: From HallucinationGuard (custom metric).

Usage:
    evaluator = RAGEvaluator()
    results = evaluator.evaluate_batch(test_cases)
    report  = evaluator.report(results)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger


@dataclass
class TestCase:
    """A single evaluation example."""
    question: str
    ground_truth: str            # Expected answer
    answer: str                  # System-generated answer
    contexts: List[str]          # Retrieved context passages
    hallucination_rate: float = 0.0


@dataclass
class EvalResult:
    """Evaluation scores for one test case."""
    question: str
    faithfulness: float
    answer_relevancy: float
    context_recall: float
    context_precision: float
    hallucination_rate: float
    metadata: dict = field(default_factory=dict)

    def passes(
        self,
        faithfulness_min: float = 0.80,
        context_recall_min: float = 0.70,
    ) -> bool:
        return (
            self.faithfulness >= faithfulness_min
            and self.context_recall >= context_recall_min
        )


@dataclass
class EvalReport:
    """Aggregate report for a batch of test cases."""
    results: List[EvalResult]
    evaluated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def mean_faithfulness(self) -> float:
        return self._mean("faithfulness")

    @property
    def mean_answer_relevancy(self) -> float:
        return self._mean("answer_relevancy")

    @property
    def mean_context_recall(self) -> float:
        return self._mean("context_recall")

    @property
    def mean_context_precision(self) -> float:
        return self._mean("context_precision")

    @property
    def mean_hallucination_rate(self) -> float:
        return self._mean("hallucination_rate")

    def _mean(self, attr: str) -> float:
        vals = [getattr(r, attr) for r in self.results]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    def summary(self) -> Dict[str, float]:
        return {
            "faithfulness": self.mean_faithfulness,
            "answer_relevancy": self.mean_answer_relevancy,
            "context_recall": self.mean_context_recall,
            "context_precision": self.mean_context_precision,
            "hallucination_rate": self.mean_hallucination_rate,
            "n_cases": len(self.results),
            "n_passing": sum(1 for r in self.results if r.passes()),
        }

    def print_summary(self) -> None:
        s = self.summary()
        print("\n" + "=" * 50)
        print("  RAGAS EVALUATION REPORT")
        print("=" * 50)
        print(f"  Test cases:         {s['n_cases']}")
        print(f"  Passing:            {s['n_passing']} / {s['n_cases']}")
        print(f"  Faithfulness:       {s['faithfulness']:.4f}  (target ≥ 0.85)")
        print(f"  Answer relevancy:   {s['answer_relevancy']:.4f}  (target ≥ 0.80)")
        print(f"  Context recall:     {s['context_recall']:.4f}  (target ≥ 0.75)")
        print(f"  Context precision:  {s['context_precision']:.4f}  (target ≥ 0.70)")
        print(f"  Hallucination rate: {s['hallucination_rate']:.4f}  (target ≤ 0.10)")
        print("=" * 50 + "\n")

    def to_json(self, path: str | Path) -> None:
        data = {
            "evaluated_at": self.evaluated_at,
            "summary": self.summary(),
            "results": [
                {
                    "question": r.question,
                    "faithfulness": r.faithfulness,
                    "answer_relevancy": r.answer_relevancy,
                    "context_recall": r.context_recall,
                    "context_precision": r.context_precision,
                    "hallucination_rate": r.hallucination_rate,
                }
                for r in self.results
            ],
        }
        Path(path).write_text(json.dumps(data, indent=2))
        logger.info(f"Evaluation report saved to {path}")

    def check_alerts(
        self,
        faithfulness_alert: float | None = None,
        context_recall_alert: float | None = None,
    ) -> List[str]:
        """Return list of alert messages if metrics fall below thresholds."""
        from config.settings import settings
        alerts = []
        fa = faithfulness_alert or settings.FAITHFULNESS_ALERT_THRESHOLD
        cra = context_recall_alert or settings.CONTEXT_RECALL_ALERT_THRESHOLD
        if self.mean_faithfulness < fa:
            alerts.append(
                f"ALERT: Faithfulness {self.mean_faithfulness:.4f} < {fa} threshold"
            )
        if self.mean_context_recall < cra:
            alerts.append(
                f"ALERT: Context recall {self.mean_context_recall:.4f} < {cra} threshold"
            )
        return alerts


class RAGEvaluator:
    """
    Evaluates the RAG pipeline using RAGAS metrics.

    Uses the RAGAS library when available; falls back to
    a simpler scoring approach if not installed.
    """

    def __init__(self):
        self._ragas_available = self._check_ragas()

    def evaluate_batch(self, test_cases: List[TestCase]) -> EvalReport:
        """Evaluate a list of test cases and return an EvalReport."""
        if self._ragas_available:
            return self._evaluate_ragas(test_cases)
        logger.warning("RAGAS not available; using fallback evaluation")
        return self._evaluate_fallback(test_cases)

    def evaluate_single(self, case: TestCase) -> EvalResult:
        return self.evaluate_batch([case]).results[0]

    # ── RAGAS evaluation ──────────────────────────────────────────────────────

    def _evaluate_ragas(self, test_cases: List[TestCase]) -> EvalReport:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )

        data = {
            "question": [tc.question for tc in test_cases],
            "answer": [tc.answer for tc in test_cases],
            "contexts": [tc.contexts for tc in test_cases],
            "ground_truth": [tc.ground_truth for tc in test_cases],
        }
        dataset = Dataset.from_dict(data)

        score = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
        )
        df = score.to_pandas()

        results = []
        for i, tc in enumerate(test_cases):
            row = df.iloc[i]
            results.append(EvalResult(
                question=tc.question,
                faithfulness=float(row.get("faithfulness", 0.0)),
                answer_relevancy=float(row.get("answer_relevancy", 0.0)),
                context_recall=float(row.get("context_recall", 0.0)),
                context_precision=float(row.get("context_precision", 0.0)),
                hallucination_rate=tc.hallucination_rate,
            ))

        return EvalReport(results=results)

    # ── Fallback evaluation ────────────────────────────────────────────────────

    def _evaluate_fallback(self, test_cases: List[TestCase]) -> EvalReport:
        """
        Simple keyword-overlap metrics as a RAGAS fallback.
        Not as accurate but works without external dependencies.
        """
        results = []
        for tc in test_cases:
            answer_words = set(tc.answer.lower().split())
            gt_words = set(tc.ground_truth.lower().split())
            question_words = set(tc.question.lower().split())
            context_words = set(" ".join(tc.contexts).lower().split())

            # Faithfulness: what fraction of answer words appear in context
            faithfulness = (
                len(answer_words & context_words) / len(answer_words)
                if answer_words else 0.0
            )

            # Answer relevancy: what fraction of answer words relate to question
            answer_relevancy = (
                len(answer_words & question_words) / len(answer_words)
                if answer_words else 0.0
            )
            # Boost: answers that include ground-truth terms score higher
            if gt_words:
                answer_relevancy = (
                    answer_relevancy + len(answer_words & gt_words) / len(gt_words)
                ) / 2

            # Context recall: what fraction of ground-truth words are in context
            context_recall = (
                len(gt_words & context_words) / len(gt_words) if gt_words else 0.0
            )

            # Context precision: fraction of context words in ground-truth (proxy)
            context_precision = (
                len(context_words & gt_words) / len(context_words)
                if context_words else 0.0
            )

            results.append(EvalResult(
                question=tc.question,
                faithfulness=round(min(faithfulness, 1.0), 4),
                answer_relevancy=round(min(answer_relevancy, 1.0), 4),
                context_recall=round(min(context_recall, 1.0), 4),
                context_precision=round(min(context_precision, 1.0), 4),
                hallucination_rate=tc.hallucination_rate,
            ))

        return EvalReport(results=results)

    @staticmethod
    def _check_ragas() -> bool:
        try:
            import ragas  # noqa
            return True
        except ImportError:
            return False
