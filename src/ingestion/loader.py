"""
src/ingestion/loader.py
Loads documents from multiple sources into a unified format.
Supports: PDF, DOCX, TXT, HTML/web URLs, directory scanning.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from urllib.parse import urlparse

from loguru import logger


@dataclass
class RawDocument:
    """Unified document representation after loading."""
    content: str
    source: str                  # file path or URL
    doc_id: str                  # stable SHA-256 of source
    doc_type: str                # "pdf" | "docx" | "txt" | "html"
    metadata: dict = field(default_factory=dict)
    loaded_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @classmethod
    def make_id(cls, source: str) -> str:
        return hashlib.sha256(source.encode()).hexdigest()[:16]


class DocumentLoader:
    """
    Load documents from files or URLs.

    Usage:
        loader = DocumentLoader()
        docs = list(loader.load_path("data/sample_docs/"))
        docs += list(loader.load_url("https://example.com/article"))
    """

    # ── Public API ────────────────────────────────────────────────────────────

    def load_path(self, path: str | Path) -> Iterator[RawDocument]:
        """Load a single file or all supported files in a directory."""
        p = Path(path)
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.suffix.lower() in {".pdf", ".docx", ".txt", ".md", ".html"}:
                    yield from self._load_file(child)
        elif p.is_file():
            yield from self._load_file(p)
        else:
            raise FileNotFoundError(f"Path not found: {path}")

    def load_url(self, url: str) -> Iterator[RawDocument]:
        """Load a web page by URL."""
        try:
            import requests
            from bs4 import BeautifulSoup

            resp = requests.get(url, timeout=15, headers={"User-Agent": "KG-RAG/1.0"})
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            # Remove nav, footer, scripts
            for tag in soup(["script", "style", "nav", "footer", "aside"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            text = "\n".join(ln for ln in text.splitlines() if ln.strip())
            yield RawDocument(
                content=text,
                source=url,
                doc_id=RawDocument.make_id(url),
                doc_type="html",
                metadata={"url": url, "domain": urlparse(url).netloc},
            )
        except Exception as exc:
            logger.error(f"Failed to load URL {url}: {exc}")
            raise

    # ── Private helpers ───────────────────────────────────────────────────────

    def _load_file(self, path: Path) -> Iterator[RawDocument]:
        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                yield self._load_pdf(path)
            elif suffix == ".docx":
                yield self._load_docx(path)
            elif suffix in {".txt", ".md"}:
                yield self._load_text(path)
            elif suffix == ".html":
                yield self._load_html(path)
        except Exception as exc:
            logger.error(f"Skipping {path}: {exc}")

    def _load_pdf(self, path: Path) -> RawDocument:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(text)
        return RawDocument(
            content="\n\n".join(pages),
            source=str(path),
            doc_id=RawDocument.make_id(str(path)),
            doc_type="pdf",
            metadata={"page_count": len(reader.pages), "filename": path.name},
        )

    def _load_docx(self, path: Path) -> RawDocument:
        from docx import Document
        doc = Document(str(path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return RawDocument(
            content="\n\n".join(paragraphs),
            source=str(path),
            doc_id=RawDocument.make_id(str(path)),
            doc_type="docx",
            metadata={"filename": path.name},
        )

    def _load_text(self, path: Path) -> RawDocument:
        content = path.read_text(encoding="utf-8", errors="replace")
        return RawDocument(
            content=content,
            source=str(path),
            doc_id=RawDocument.make_id(str(path)),
            doc_type=path.suffix.lstrip("."),
            metadata={"filename": path.name},
        )

    def _load_html(self, path: Path) -> RawDocument:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        return RawDocument(
            content=text,
            source=str(path),
            doc_id=RawDocument.make_id(str(path)),
            doc_type="html",
            metadata={"filename": path.name},
        )
