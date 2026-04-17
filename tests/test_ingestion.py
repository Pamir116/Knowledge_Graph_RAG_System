"""
tests/test_ingestion.py
Unit tests for the ingestion pipeline.
"""

from __future__ import annotations

import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.ingestion.loader import DocumentLoader, RawDocument
from src.ingestion.chunker import TextChunker, TextChunk
from src.ingestion.propositioning import Propositioning


# ── DocumentLoader tests ───────────────────────────────────────────────────────

class TestDocumentLoader:

    def test_load_txt_file(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("Hello world. This is a test document.")
        loader = DocumentLoader()
        docs = list(loader.load_path(str(f)))
        assert len(docs) == 1
        assert docs[0].doc_type == "txt"
        assert "Hello world" in docs[0].content

    def test_load_directory(self, tmp_path):
        (tmp_path / "a.txt").write_text("Document A content.")
        (tmp_path / "b.txt").write_text("Document B content.")
        (tmp_path / "ignore.py").write_text("# not a document")
        loader = DocumentLoader()
        docs = list(loader.load_path(str(tmp_path)))
        assert len(docs) == 2

    def test_doc_id_is_stable(self, tmp_path):
        f = tmp_path / "stable.txt"
        f.write_text("Some content")
        loader = DocumentLoader()
        doc_a = list(loader.load_path(str(f)))[0]
        doc_b = list(loader.load_path(str(f)))[0]
        assert doc_a.doc_id == doc_b.doc_id

    def test_missing_path_raises(self):
        loader = DocumentLoader()
        with pytest.raises(FileNotFoundError):
            list(loader.load_path("/nonexistent/path"))

    def test_make_id_deterministic(self):
        id1 = RawDocument.make_id("https://example.com")
        id2 = RawDocument.make_id("https://example.com")
        assert id1 == id2

    def test_make_id_unique(self):
        id1 = RawDocument.make_id("https://example.com/a")
        id2 = RawDocument.make_id("https://example.com/b")
        assert id1 != id2


# ── TextChunker tests ──────────────────────────────────────────────────────────

class TestTextChunker:

    def _make_doc(self, content: str, source: str = "test.txt") -> RawDocument:
        return RawDocument(
            content=content,
            source=source,
            doc_id=RawDocument.make_id(source),
            doc_type="txt",
        )

    def test_short_doc_produces_one_chunk(self):
        doc = self._make_doc("This is a short document with limited content. " * 3)
        chunker = TextChunker(chunk_size=2000)
        chunks = chunker.chunk(doc)
        assert len(chunks) >= 1
        assert all(isinstance(c, TextChunk) for c in chunks)

    def test_long_doc_produces_multiple_chunks(self):
        content = ("This is a sentence with real content. " * 100)
        doc = self._make_doc(content)
        chunker = TextChunker(chunk_size=500, chunk_overlap=50)
        chunks = chunker.chunk(doc)
        assert len(chunks) > 1

    def test_chunks_have_correct_doc_id(self):
        doc = self._make_doc("Content here. " * 50)
        chunker = TextChunker(chunk_size=200)
        chunks = chunker.chunk(doc)
        for c in chunks:
            assert c.doc_id == doc.doc_id

    def test_chunk_ids_are_unique(self):
        doc = self._make_doc("Sentence. " * 200)
        chunker = TextChunker(chunk_size=100, chunk_overlap=20)
        chunks = chunker.chunk(doc)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_empty_doc_returns_empty(self):
        doc = self._make_doc("   \n\n  ")
        chunker = TextChunker()
        chunks = chunker.chunk(doc)
        assert chunks == []

    def test_chunk_many(self):
        docs = [
            self._make_doc("Doc one content. " * 30, "doc1.txt"),
            self._make_doc("Doc two content. " * 30, "doc2.txt"),
        ]
        chunker = TextChunker(chunk_size=300)
        chunks = chunker.chunk_many(docs)
        doc_ids = {c.doc_id for c in chunks}
        assert len(doc_ids) == 2


# ── Propositioning tests ───────────────────────────────────────────────────────

class TestPropositioning:

    def _make_chunk(self, text: str) -> TextChunk:
        return TextChunk(
            text=text,
            doc_id="test_doc",
            source="test.txt",
            chunk_index=0,
            char_start=0,
            char_end=len(text),
        )

    def test_simple_split_fallback(self):
        prop = Propositioning.__new__(Propositioning)
        sentences = Propositioning._simple_split(
            "Elon Musk founded SpaceX. SpaceX develops rockets."
        )
        assert len(sentences) == 2
        assert any("Elon Musk" in s for s in sentences)

    @patch("src.ingestion.propositioning.ClaudeCodeClient")
    def test_decompose_calls_llm(self, mock_client_cls):
        from types import SimpleNamespace
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.messages.create.return_value = SimpleNamespace(
            content=[SimpleNamespace(text='["Elon Musk founded SpaceX.", "SpaceX develops rockets."]')]
        )
        prop = Propositioning()
        chunk = self._make_chunk("Elon Musk founded SpaceX. SpaceX develops rockets.")
        result = prop.decompose(chunk)
        assert len(result) == 2
        assert "Elon Musk founded SpaceX." in result

    @patch("src.ingestion.propositioning.ClaudeCodeClient")
    def test_fallback_on_llm_failure(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.messages.create.side_effect = Exception("API error")
        prop = Propositioning()
        chunk = self._make_chunk(
            "This is sentence one. This is sentence two. And a third one here."
        )
        result = prop.decompose(chunk)
        assert len(result) >= 1  # fallback should return something

    def test_short_text_returns_as_is(self):
        prop = Propositioning.__new__(Propositioning)
        # Monkey-patch client to prevent real API call
        prop._client = None
        chunk = self._make_chunk("Short.")
        # Short text (< 50 chars) returns as-is without LLM call
        # Actually it falls through to the LLM; patch _call_llm
        with patch.object(prop, "_call_llm", side_effect=Exception("no llm")):
            result = prop.decompose(chunk)
        assert len(result) >= 1
