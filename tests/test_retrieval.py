"""
tests/test_retrieval.py
Unit tests for vector store, graph retrieval, and fusion.
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from src.retrieval.fusion import HybridFusion
from src.retrieval.graph_retriever import GraphRetriever


# ── HybridFusion tests ─────────────────────────────────────────────────────────

class TestHybridFusion:

    def _item(self, text: str, score: float = 1.0, node_id: str | None = None) -> dict:
        meta = {}
        if node_id:
            meta["node_id"] = node_id
        return {"text": text, "score": score, "metadata": meta}

    def test_basic_fusion(self):
        fusion = HybridFusion(vector_weight=0.5, graph_weight=0.5)
        vector = [
            self._item("Vector result one about AI research"),
            self._item("Vector result two about machine learning"),
            self._item("Vector result three about neural nets"),
        ]
        graph = [
            self._item("Graph result: OpenAI FOUNDED_BY Sam Altman", node_id="n1"),
            self._item("Graph result: Sam Altman CEO_OF OpenAI", node_id="n2"),
        ]
        results = fusion.fuse(vector, graph, top_n=5)
        assert len(results) >= 1
        assert all("text" in r for r in results)
        assert all("_rrf_score" in r for r in results)

    def test_items_in_both_sources_score_higher(self):
        fusion = HybridFusion(vector_weight=0.5, graph_weight=0.5)
        shared_text = "OpenAI was founded by Sam Altman in San Francisco"
        vector = [
            self._item(shared_text),
            self._item("Unrelated text about cooking recipes"),
        ]
        graph = [
            self._item(shared_text, node_id="n1"),
            self._item("Different graph result about DeepMind", node_id="n2"),
        ]
        results = fusion.fuse(vector, graph, top_n=10)
        # The shared item should appear exactly once (deduped) at the top
        shared_results = [r for r in results if shared_text[:20] in r["text"]]
        assert len(shared_results) == 1
        assert shared_results[0]["_rrf_score"] == results[0]["_rrf_score"]

    def test_deduplication_removes_near_identical(self):
        fusion = HybridFusion(vector_weight=0.5, graph_weight=0.5, dedup_threshold=0.9)
        text_a = "Sam Altman is the CEO of OpenAI and lives in San Francisco California"
        text_b = "Sam Altman is the CEO of OpenAI and lives in San Francisco California"  # identical
        vector = [self._item(text_a), self._item(text_b)]
        graph: list = []
        results = fusion.fuse(vector, graph, top_n=10)
        assert len(results) == 1

    def test_empty_inputs_returns_empty(self):
        fusion = HybridFusion(vector_weight=0.5, graph_weight=0.5)
        results = fusion.fuse([], [], top_n=5)
        assert results == []

    def test_only_vector_results(self):
        fusion = HybridFusion(vector_weight=0.5, graph_weight=0.5)
        vector = [self._item(f"Vector item {i}") for i in range(5)]
        results = fusion.fuse(vector, [], top_n=5)
        assert len(results) == 5
        for r in results:
            assert r["_vector_rank"] is not None
            assert r["_graph_rank"] is None

    def test_top_n_truncation(self):
        fusion = HybridFusion(vector_weight=0.5, graph_weight=0.5)
        vector = [self._item(f"Unique vector item number {i} with lots of text") for i in range(10)]
        results = fusion.fuse(vector, [], top_n=3)
        assert len(results) <= 3

    def test_weights_must_sum_to_one(self):
        with pytest.raises(AssertionError):
            HybridFusion(vector_weight=0.6, graph_weight=0.6)

    def test_jaccard_identical_texts(self):
        score = HybridFusion._jaccard("hello world test", "hello world test")
        assert score == 1.0

    def test_jaccard_completely_different(self):
        score = HybridFusion._jaccard("abcdef ghij", "xyz12345 uvwq")
        assert score < 0.3

    def test_explain_returns_string(self):
        fusion = HybridFusion(vector_weight=0.5, graph_weight=0.5)
        items = [
            {"text": "Item one", "_rrf_score": 0.02, "_vector_rank": 0, "_graph_rank": None},
            {"text": "Item two", "_rrf_score": 0.01, "_vector_rank": None, "_graph_rank": 0},
        ]
        explanation = fusion.explain(items)
        assert "Fusion ranking" in explanation
        assert "Item one" in explanation


# ── GraphRetriever tests ───────────────────────────────────────────────────────

class TestGraphRetriever:

    def _make_retriever(self):
        neo4j = MagicMock()
        retriever = GraphRetriever.__new__(GraphRetriever)
        retriever._neo4j = neo4j
        retriever._max_hops = 2
        retriever._top_k = 4
        retriever._use_llm_ner = True
        retriever._llm = MagicMock()
        return retriever, neo4j

    def test_no_entities_returns_empty(self):
        retriever, neo4j = self._make_retriever()
        with patch.object(retriever, "_extract_entities", return_value=[]):
            result = retriever.retrieve("What is the weather?")
        assert result == []

    def test_no_matching_nodes_returns_empty(self):
        retriever, neo4j = self._make_retriever()
        neo4j.search_nodes.return_value = []
        with patch.object(retriever, "_extract_entities", return_value=["OpenAI"]):
            result = retriever.retrieve("Tell me about OpenAI")
        assert result == []

    def test_found_nodes_returns_context(self):
        retriever, neo4j = self._make_retriever()
        neo4j.search_nodes.return_value = [
            {"id": "node_1", "name": "OpenAI", "description": "AI research company"}
        ]
        neo4j.get_neighbors.return_value = [
            {"id": "node_2", "name": "Sam Altman", "_depth": 1, "_relations": ["CEO_OF"]}
        ]
        with patch.object(retriever, "_extract_entities", return_value=["OpenAI"]):
            result = retriever.retrieve("Who runs OpenAI?")
        assert len(result) > 0
        assert all("text" in r for r in result)
        assert all("score" in r for r in result)

    def test_node_to_text_with_description(self):
        text = GraphRetriever._node_to_text(
            {"name": "OpenAI", "description": "AI company"}, depth=0
        )
        assert "OpenAI" in text
        assert "AI company" in text

    def test_neighbor_to_text(self):
        text = GraphRetriever._neighbor_to_text(
            {"name": "OpenAI"},
            {"name": "Sam Altman"},
            ["CEO_OF"],
        )
        assert "OpenAI" in text
        assert "Sam Altman" in text
        assert "CEO_OF" in text

    def test_top_k_respected(self):
        retriever, neo4j = self._make_retriever()
        neo4j.search_nodes.return_value = [{"id": "n1", "name": "X", "description": ""}]
        neo4j.get_neighbors.return_value = [
            {"id": f"n{i}", "name": f"Neighbor {i}", "_depth": 1, "_relations": ["R"]}
            for i in range(2, 20)
        ]
        retriever._top_k = 3
        with patch.object(retriever, "_extract_entities", return_value=["X"]):
            result = retriever.retrieve("Tell me about X")
        assert len(result) <= 3
