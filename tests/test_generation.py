"""
tests/test_generation.py
Unit tests for generation, hallucination guard, and evaluation.
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from src.generation.hallucination_guard import (
    ClaimVerdict,
    GuardReport,
    HallucinationGuard,
)
from src.evaluation.evaluator import EvalReport, EvalResult, RAGEvaluator, TestCase


# ── HallucinationGuard tests ───────────────────────────────────────────────────

class TestHallucinationGuard:

    def _guard(self) -> HallucinationGuard:
        guard = HallucinationGuard.__new__(HallucinationGuard)
        guard._threshold = 0.5
        guard._max_claims = 20
        guard._model_id = "cross-encoder/nli-deberta-v3-small"
        guard._model = None
        return guard

    def test_extract_claims_splits_sentences(self):
        guard = self._guard()
        text = (
            "OpenAI was founded in 2015. "
            "Sam Altman is the CEO of OpenAI. "
            "The company is based in San Francisco."
        )
        claims = guard._extract_claims(text)
        assert len(claims) == 3

    def test_extract_claims_filters_short(self):
        guard = self._guard()
        text = "Yes. OpenAI was founded in 2015 by Sam Altman and others."
        claims = guard._extract_claims(text)
        # "Yes." should be filtered (too short)
        assert all(len(c) > 20 for c in claims)

    def test_empty_context_returns_safe(self):
        guard = self._guard()
        report = guard.check("OpenAI was founded in 2015.", [])
        assert report.is_safe is True
        assert report.hallucination_rate == 0.0

    def test_softmax_sums_to_one(self):
        scores = [1.0, 2.0, 0.5]
        probs = HallucinationGuard._softmax(scores)
        assert abs(sum(probs) - 1.0) < 1e-6

    def test_report_summary_contains_rate(self):
        report = GuardReport(
            answer="Test answer.",
            verdicts=[
                ClaimVerdict("Claim one.", True, 0.8, "ctx"),
                ClaimVerdict("Claim two.", False, 0.2, None),
            ],
            flagged_claims=["Claim two."],
            hallucination_rate=0.5,
            is_safe=False,
            threshold=0.5,
        )
        summary = report.summary()
        assert "50.0%" in summary or "FLAGGED" in summary
        assert "Claim two." in summary

    def test_check_with_mock_nli_model(self):
        guard = self._guard()
        # Mock model returns high entailment for all pairs
        mock_model = MagicMock()
        mock_model.predict.return_value = [[0.05, 0.05, 0.9]]
        guard._model = mock_model

        context = [{"text": "OpenAI was founded in 2015 by Sam Altman."}]
        report = guard.check(
            "OpenAI was founded in 2015 by Sam Altman.", context
        )
        assert report.is_safe is True
        assert report.hallucination_rate == 0.0

    def test_check_flags_unsupported_claim(self):
        guard = self._guard()
        # Mock model returns low entailment (contradiction)
        mock_model = MagicMock()
        mock_model.predict.return_value = [[0.9, 0.05, 0.05]]
        guard._model = mock_model

        context = [{"text": "OpenAI was founded in 2015."}]
        # The answer contradicts or isn't entailed by context
        long_unsupported = (
            "OpenAI was actually founded in 2010 by Peter Thiel and Larry Page "
            "as a for-profit AI company based in Seattle, Washington."
        )
        report = guard.check(long_unsupported, context)
        assert len(report.flagged_claims) > 0
        assert report.hallucination_rate > 0.0


# ── RAGEvaluator tests ─────────────────────────────────────────────────────────

class TestRAGEvaluator:

    def _make_case(
        self,
        question: str = "Who founded OpenAI?",
        ground_truth: str = "OpenAI was founded by Sam Altman and others.",
        answer: str = "Sam Altman co-founded OpenAI.",
        contexts: list | None = None,
    ) -> TestCase:
        return TestCase(
            question=question,
            ground_truth=ground_truth,
            answer=answer,
            contexts=contexts or ["Sam Altman is the CEO of OpenAI."],
        )

    def test_fallback_evaluation_runs(self):
        evaluator = RAGEvaluator()
        evaluator._ragas_available = False
        cases = [self._make_case()]
        report = evaluator.evaluate_batch(cases)
        assert len(report.results) == 1
        r = report.results[0]
        assert 0.0 <= r.faithfulness <= 1.0
        assert 0.0 <= r.answer_relevancy <= 1.0

    def test_perfect_answer_scores_high(self):
        evaluator = RAGEvaluator()
        evaluator._ragas_available = False
        ground_truth = "Sam Altman founded OpenAI in San Francisco."
        # Answer that exactly matches ground truth
        cases = [self._make_case(
            ground_truth=ground_truth,
            answer=ground_truth,
            contexts=[ground_truth],
        )]
        report = evaluator.evaluate_batch(cases)
        r = report.results[0]
        assert r.faithfulness > 0.5
        assert r.context_recall > 0.5

    def test_report_summary_keys(self):
        evaluator = RAGEvaluator()
        evaluator._ragas_available = False
        report = evaluator.evaluate_batch([self._make_case()])
        summary = report.summary()
        expected_keys = {
            "faithfulness", "answer_relevancy", "context_recall",
            "context_precision", "hallucination_rate", "n_cases", "n_passing",
        }
        assert expected_keys.issubset(summary.keys())

    def test_alert_triggered_on_low_faithfulness(self):
        # Build a report with low faithfulness
        results = [EvalResult(
            question="Q",
            faithfulness=0.3,
            answer_relevancy=0.9,
            context_recall=0.9,
            context_precision=0.9,
            hallucination_rate=0.0,
        )]
        report = EvalReport(results=results)
        alerts = report.check_alerts(faithfulness_alert=0.80)
        assert any("Faithfulness" in a for a in alerts)

    def test_no_alert_when_above_threshold(self):
        results = [EvalResult(
            question="Q",
            faithfulness=0.95,
            answer_relevancy=0.9,
            context_recall=0.9,
            context_precision=0.85,
            hallucination_rate=0.02,
        )]
        report = EvalReport(results=results)
        alerts = report.check_alerts(faithfulness_alert=0.80, context_recall_alert=0.70)
        assert alerts == []

    def test_to_json_writes_file(self, tmp_path):
        evaluator = RAGEvaluator()
        evaluator._ragas_available = False
        report = evaluator.evaluate_batch([self._make_case()])
        out = tmp_path / "eval_report.json"
        report.to_json(str(out))
        assert out.exists()
        import json
        data = json.loads(out.read_text())
        assert "summary" in data
        assert "results" in data

    def test_passes_method(self):
        passing = EvalResult("Q", 0.9, 0.85, 0.80, 0.75, 0.05)
        failing = EvalResult("Q", 0.5, 0.9, 0.4, 0.9, 0.20)
        assert passing.passes() is True
        assert failing.passes() is False
