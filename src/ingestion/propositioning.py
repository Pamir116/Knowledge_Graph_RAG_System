"""
src/ingestion/propositioning.py
Converts text chunks into self-contained, unambiguous propositions
before graph extraction. This eliminates pronoun ambiguity and ensures
each sentence can be understood without surrounding context.

Example:
  Input:  "He founded the company in 2004. It grew rapidly."
  Output: ["Mark Zuckerberg founded Facebook in 2004.",
           "Facebook grew rapidly after its founding."]
"""

from __future__ import annotations

import json
from typing import List

from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from src.llm.client import ClaudeCodeClient

from config.settings import settings
from .chunker import TextChunk


PROPOSITION_SYSTEM_PROMPT = """You are a text decomposition expert.
Your task is to convert a passage of text into a list of self-contained propositions.

Rules:
1. Each proposition must be a single, complete, standalone sentence.
2. Resolve all pronouns to their referents (e.g. "He" → the person's name).
3. Preserve all factual information; do not invent or infer.
4. Remove filler sentences that contain no facts.
5. Return ONLY a JSON array of strings. No preamble, no markdown.

Example input: "Apple was founded by Steve Jobs in 1976. He later returned as CEO."
Example output: ["Apple was founded by Steve Jobs in 1976.", "Steve Jobs returned to Apple as CEO after 1976."]
"""


class Propositioning:
    """
    Decomposes TextChunks into fine-grained, resolved propositions
    using an LLM call.

    Args:
        model:      OpenAI model to use (default from settings).
        max_tokens: Max tokens for the response.
    """

    def __init__(
        self,
        model: str | None = None,
        max_tokens: int = 2048,
    ):
        self._client = ClaudeCodeClient()
        self._model = model or settings.CLAUDE_MODEL
        self._max_tokens = max_tokens

    def decompose(self, chunk: TextChunk) -> List[str]:
        """Return a list of proposition strings from a single chunk."""
        if len(chunk.text.strip()) < 50:
            return [chunk.text.strip()]
        try:
            return self._call_llm(chunk.text)
        except Exception as exc:
            logger.warning(f"Propositioning failed for chunk {chunk.chunk_id}: {exc}")
            # Fallback: simple sentence split
            return self._simple_split(chunk.text)

    def decompose_many(self, chunks: List[TextChunk]) -> List[dict]:
        """
        Returns a list of dicts:
            {"proposition": str, "chunk_id": str, "source": str, "metadata": dict}
        """
        results = []
        for chunk in chunks:
            props = self.decompose(chunk)
            for prop in props:
                results.append({
                    "proposition": prop,
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "doc_id": chunk.doc_id,
                    "metadata": chunk.metadata,
                })
        logger.info(f"Propositioning: {len(chunks)} chunks → {len(results)} propositions")
        return results

    # ── Private ───────────────────────────────────────────────────────────────

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    def _call_llm(self, text: str) -> List[str]:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=PROPOSITION_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": text}],
        )
        raw = response.content[0].text.strip()
        # Strip accidental markdown fences
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        propositions: List[str] = json.loads(raw)
        return [p.strip() for p in propositions if p.strip()]

    @staticmethod
    def _simple_split(text: str) -> List[str]:
        """Naive sentence split fallback (no LLM)."""
        import re
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if len(s.strip()) > 20]
