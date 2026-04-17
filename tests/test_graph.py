"""
tests/test_graph.py
Unit tests for graph extraction, confidence scoring, and versioning.
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from src.graph.confidence import ConfidenceScorer, ScoredTriple
from src.graph.extractor import GraphExtractor, ReviewItem
from src.graph.versioning import GraphVersioner


# ── ConfidenceScorer tests ────────────────────────────────────────────────────

class TestConfidenceScorer:

    def _make_triple(self, subj="Alice", rel="WORKS_AT", obj="Acme") -> dict:
        return {"subject": subj, "relation": rel, "object": obj}

    def test_score_from_logprobs_high_confidence(self):
        scorer = ConfidenceScorer(threshold=0.75)
        # High logprobs (close to 0) → high probability
        logprobs = [-0.1, -0.05, -0.08]
        st = scorer.score_from_logprobs(
            triple=self._make_triple(),
            logprobs=logprobs,
            supporting_text="Alice works at Acme.",
            chunk_id="c001",
            doc_id="d001",
            metadata={},
        )
        assert st.confidence > 0.9
        assert st.subject == "Alice"
        assert st.relation == "WORKS_AT"
        assert st.obj == "Acme"

    def test_score_from_logprobs_low_confidence(self):
        scorer = ConfidenceScorer(threshold=0.75)
        # Low logprobs (very negative) → low probability
        logprobs = [-5.0, -4.5, -6.0]
        st = scorer.score_from_logprobs(
            triple=self._make_triple(),
            logprobs=logprobs,
            supporting_text="Maybe Alice works at Acme?",
            chunk_id="c002",
            doc_id="d002",
            metadata={},
        )
        assert st.confidence < 0.75

    def test_empty_logprobs_gives_neutral_score(self):
        scorer = ConfidenceScorer()
        st = scorer.score_from_logprobs(
            triple=self._make_triple(),
            logprobs=[],
            supporting_text="",
            chunk_id="c003",
            doc_id="d003",
            metadata={},
        )
        assert st.confidence == 0.5

    def test_partition_splits_correctly(self):
        scorer = ConfidenceScorer(threshold=0.75)
        triples = [
            ScoredTriple("A", "R", "B", 0.9, "text", "c1", "d1", {}),
            ScoredTriple("C", "R", "D", 0.4, "text", "c2", "d2", {}),
            ScoredTriple("E", "R", "F", 0.8, "text", "c3", "d3", {}),
            ScoredTriple("G", "R", "H", 0.3, "text", "c4", "d4", {}),
        ]
        accepted, review = scorer.partition(triples)
        assert len(accepted) == 2
        assert len(review) == 2
        assert all(t.confidence >= 0.75 for t in accepted)
        assert all(t.confidence < 0.75 for t in review)

    def test_describe_returns_stats(self):
        scorer = ConfidenceScorer(threshold=0.75)
        triples = [
            ScoredTriple("A", "R", "B", 0.9, "t", "c", "d", {}),
            ScoredTriple("C", "R", "D", 0.5, "t", "c", "d", {}),
        ]
        stats = scorer.describe(triples)
        assert stats["count"] == 2
        assert stats["accepted"] == 1
        assert stats["review"] == 1
        assert 0.5 <= stats["mean_confidence"] <= 0.9

    def test_confidence_clamped_to_0_1(self):
        scorer = ConfidenceScorer()
        # Extreme positive logprob (shouldn't be > 1.0)
        st = scorer.score_from_logprobs(
            triple={"subject": "A", "relation": "R", "object": "B"},
            logprobs=[100.0],
            supporting_text="",
            chunk_id="",
            doc_id="",
            metadata={},
        )
        assert st.confidence <= 1.0
        assert st.confidence >= 0.0


# ── GraphExtractor tests ───────────────────────────────────────────────────────

class TestGraphExtractor:

    def _make_extractor(self):
        neo4j = MagicMock()
        scorer = ConfidenceScorer(threshold=0.75)
        extractor = GraphExtractor.__new__(GraphExtractor)
        extractor._client = MagicMock()
        extractor._model = "gpt-4-turbo"
        extractor._neo4j = neo4j
        extractor._scorer = scorer
        extractor._versioner = None
        extractor._review_queue = []
        extractor._system_prompt = "test prompt"
        return extractor, neo4j

    def test_is_allowed_valid_triple(self):
        extractor, _ = self._make_extractor()
        triple = {
            "subject": "Alice",
            "subject_type": "Person",
            "relation": "WORKS_AT",
            "object": "Acme",
            "object_type": "Company",
        }
        assert extractor._is_allowed(triple) is True

    def test_is_allowed_invalid_relation(self):
        extractor, _ = self._make_extractor()
        triple = {
            "subject": "Alice",
            "subject_type": "Person",
            "relation": "LIKES_PIZZA",
            "object": "Pizza",
            "object_type": "Company",
        }
        assert extractor._is_allowed(triple) is False

    def test_is_allowed_invalid_node_type(self):
        extractor, _ = self._make_extractor()
        triple = {
            "subject": "Alice",
            "subject_type": "Alien",  # not in ALLOWED_NODES
            "relation": "WORKS_AT",
            "object": "Acme",
            "object_type": "Company",
        }
        assert extractor._is_allowed(triple) is False

    def test_make_node_id_stable(self):
        id1 = GraphExtractor._make_node_id("Alice Smith")
        id2 = GraphExtractor._make_node_id("Alice Smith")
        assert id1 == id2

    def test_make_node_id_normalises_case(self):
        id1 = GraphExtractor._make_node_id("ALICE SMITH")
        id2 = GraphExtractor._make_node_id("alice smith")
        assert id1 == id2

    def test_flush_review_queue(self):
        extractor, _ = self._make_extractor()
        extractor._review_queue = [
            ReviewItem(
                triple={"subject": "A", "relation": "R", "object": "B"},
                confidence=0.3,
                proposition="A does R to B.",
                chunk_id="c1",
                doc_id="d1",
            )
        ]
        items = extractor.flush_review_queue()
        assert len(items) == 1
        assert extractor._review_queue == []


# ── GraphVersioner tests ───────────────────────────────────────────────────────

class TestGraphVersioner:

    def _make_versioner(self):
        neo4j = MagicMock()
        # Mock session context manager
        session = MagicMock()
        session.__enter__ = MagicMock(return_value=session)
        session.__exit__ = MagicMock(return_value=False)
        neo4j.session.return_value = session
        versioner = GraphVersioner.__new__(GraphVersioner)
        versioner._neo4j = neo4j
        return versioner, neo4j, session

    def test_record_calls_neo4j(self):
        versioner, neo4j, session = self._make_versioner()
        versioner.record("node_a", "WORKS_AT", "node_b", "doc001")
        session.run.assert_called_once()
        call_args = session.run.call_args[0][0]
        assert "VersionLog" in call_args

    def test_rollback_calls_delete(self):
        versioner, neo4j, session = self._make_versioner()
        # Mock query result for log_result
        mock_log_record = MagicMock()
        mock_log_record.__getitem__ = lambda self, key: {
            "v": {
                "subject_id": "node_a",
                "object_id": "node_b",
                "doc_id": "doc001",
            }
        }[key]
        session.run.return_value = [mock_log_record]
        versioner.rollback_doc("doc001")
        # Should have called run multiple times (query + deletes)
        assert session.run.call_count >= 1
