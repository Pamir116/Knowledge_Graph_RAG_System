"""
src/ingestion/chunker.py
Splits RawDocuments into overlapping text chunks for downstream processing.
Uses token-aware splitting to stay within LLM context limits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

from loguru import logger

from .loader import RawDocument


@dataclass
class TextChunk:
    """A window of text extracted from a document."""
    text: str
    doc_id: str
    source: str
    chunk_index: int
    char_start: int
    char_end: int
    metadata: dict = field(default_factory=dict)

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}_chunk_{self.chunk_index:04d}"


class TextChunker:
    """
    Splits documents into overlapping chunks using a recursive
    sentence-boundary-aware strategy.

    Args:
        chunk_size:    Target chunk size in characters (default 2000).
        chunk_overlap: Overlap between consecutive chunks (default 300).
        min_chunk_size: Minimum chunk size; smaller chunks are dropped.
    """

    # Sentence boundary pattern (handles abbreviations reasonably well)
    _SENT_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

    def __init__(
        self,
        chunk_size: int = 2000,
        chunk_overlap: int = 300,
        min_chunk_size: int = 100,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    def chunk(self, doc: RawDocument) -> List[TextChunk]:
        """Split a document into overlapping chunks."""
        text = doc.content.strip()
        if not text:
            return []

        # Split by paragraph first, then merge into target-size windows
        paragraphs = self._split_paragraphs(text)
        windows = self._build_windows(paragraphs)

        chunks = []
        char_pos = 0
        for i, window_text in enumerate(windows):
            stripped = window_text.strip()
            if len(stripped) < self.min_chunk_size:
                continue
            start = char_pos
            end = start + len(stripped)
            chunks.append(TextChunk(
                text=stripped,
                doc_id=doc.doc_id,
                source=doc.source,
                chunk_index=i,
                char_start=start,
                char_end=end,
                metadata={**doc.metadata, "doc_type": doc.doc_type},
            ))
            char_pos = max(0, end - self.chunk_overlap)

        logger.debug(f"Chunked '{doc.source}' → {len(chunks)} chunks")
        return chunks

    def chunk_many(self, docs: List[RawDocument]) -> List[TextChunk]:
        all_chunks = []
        for doc in docs:
            all_chunks.extend(self.chunk(doc))
        logger.info(f"Total chunks produced: {len(all_chunks)}")
        return all_chunks

    # ── Private ───────────────────────────────────────────────────────────────

    def _split_paragraphs(self, text: str) -> List[str]:
        """Split on blank lines, then further on sentence boundaries if too long."""
        raw_paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        paragraphs = []
        for para in raw_paras:
            if len(para) <= self.chunk_size:
                paragraphs.append(para)
            else:
                # Break long paragraph at sentence boundaries
                sentences = self._SENT_BOUNDARY.split(para)
                paragraphs.extend(sentences)
        return paragraphs

    def _build_windows(self, paragraphs: List[str]) -> List[str]:
        """Greedily merge paragraphs into windows of ~chunk_size characters."""
        windows = []
        current: List[str] = []
        current_len = 0

        for para in paragraphs:
            if current_len + len(para) > self.chunk_size and current:
                windows.append("\n\n".join(current))
                # Keep overlap: retain last paragraphs that fit in overlap budget
                overlap_paras: List[str] = []
                overlap_len = 0
                for p in reversed(current):
                    if overlap_len + len(p) <= self.chunk_overlap:
                        overlap_paras.insert(0, p)
                        overlap_len += len(p)
                    else:
                        break
                current = overlap_paras
                current_len = overlap_len

            current.append(para)
            current_len += len(para)

        if current:
            windows.append("\n\n".join(current))

        return windows
