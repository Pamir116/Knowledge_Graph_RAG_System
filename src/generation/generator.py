"""
src/generation/generator.py
Takes fused retrieval context and generates a grounded answer using an LLM.
Supports streaming responses and structured output.
"""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List, Optional

from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from src.llm.client import AsyncClaudeCodeClient, ClaudeCodeClient

from config.settings import settings


GENERATION_SYSTEM_PROMPT = """You are a precise, fact-grounded question answering assistant.

You are given:
1. GRAPH CONTEXT: Structured facts extracted from a knowledge graph.
2. DOCUMENT CONTEXT: Relevant passages from source documents.

Instructions:
- Answer the question using ONLY the provided context.
- If the context is insufficient, say: "I don't have enough information to answer this."
- Cite your sources by referencing the context items (e.g., "[Graph: Entity A → Relation → Entity B]").
- Be concise and direct. Prefer bullet points for multi-part answers.
- Do NOT fabricate facts, statistics, or relationships not present in the context.
- Do NOT use prior knowledge; rely solely on the provided context.
"""

GENERATION_USER_TEMPLATE = """GRAPH CONTEXT:
{graph_context}

DOCUMENT CONTEXT:
{doc_context}

QUESTION:
{question}

ANSWER:"""


class Generator:
    """
    Generates answers from fused retrieval context.

    Args:
        model:      OpenAI model to use.
        max_tokens: Maximum tokens in response.
        temperature: LLM temperature (0 = deterministic).
    """

    def __init__(
        self,
        model: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ):
        self._model = model or settings.CLAUDE_MODEL
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._sync_client = ClaudeCodeClient()
        self._async_client = AsyncClaudeCodeClient()

    # ── Public API ────────────────────────────────────────────────────────────

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    def generate(
        self,
        question: str,
        context_items: List[Dict[str, Any]],
        system_prompt: str | None = None,
    ) -> Dict[str, Any]:
        """
        Generate a grounded answer.

        Returns:
            {
              "answer": str,
              "graph_context": List[str],
              "doc_context": List[str],
              "model": str,
              "prompt_tokens": int,
              "completion_tokens": int,
            }
        """
        graph_ctx, doc_ctx = self._split_context(context_items)
        prompt = self._build_prompt(question, graph_ctx, doc_ctx)

        response = self._sync_client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system_prompt or GENERATION_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )

        answer = response.content[0].text.strip()
        usage = response.usage

        logger.info(
            f"Generated answer ({usage.output_tokens} tokens): "
            f"{answer[:80]}..."
        )
        return {
            "answer": answer,
            "graph_context": graph_ctx,
            "doc_context": doc_ctx,
            "model": self._model,
            "prompt_tokens": usage.input_tokens,
            "completion_tokens": usage.output_tokens,
        }

    async def stream(
        self,
        question: str,
        context_items: List[Dict[str, Any]],
        system_prompt: str | None = None,
    ) -> AsyncIterator[str]:
        """Async streaming generator — yields answer tokens as they arrive."""
        graph_ctx, doc_ctx = self._split_context(context_items)
        prompt = self._build_prompt(question, graph_ctx, doc_ctx)
        _system = system_prompt or GENERATION_SYSTEM_PROMPT
        ctx = await self._async_client.messages.stream(
            model=self._model,
            max_tokens=self._max_tokens,
            system=_system,
            messages=[{"role": "user", "content": prompt}],
        )
        async with ctx as s:
            async for text in s.text_stream():
                yield text

    # ── Private ───────────────────────────────────────────────────────────────

    @staticmethod
    def _split_context(
        context_items: List[Dict],
    ) -> tuple[List[str], List[str]]:
        """Separate graph-sourced context from document-sourced context."""
        graph_ctx = []
        doc_ctx = []
        for item in context_items:
            meta = item.get("metadata", {})
            if meta.get("depth") is not None or meta.get("node_id"):
                # Graph-sourced
                graph_ctx.append(item["text"])
            else:
                doc_ctx.append(item["text"])
        return graph_ctx, doc_ctx

    @staticmethod
    def _build_prompt(
        question: str,
        graph_ctx: List[str],
        doc_ctx: List[str],
    ) -> str:
        graph_str = "\n".join(f"- {c}" for c in graph_ctx) if graph_ctx else "(none)"
        doc_str = (
            "\n\n---\n\n".join(doc_ctx[:5])  # limit to 5 passages
            if doc_ctx
            else "(none)"
        )
        return GENERATION_USER_TEMPLATE.format(
            graph_context=graph_str,
            doc_context=doc_str,
            question=question,
        )

    def build_context_window(
        self,
        context_items: List[Dict],
        max_chars: int = 12_000,
    ) -> List[Dict]:
        """
        Trim context to fit within LLM context window.
        Prioritises highest-scored items.
        """
        selected = []
        total = 0
        for item in sorted(context_items, key=lambda x: x.get("score", 0), reverse=True):
            text_len = len(item.get("text", ""))
            if total + text_len > max_chars:
                break
            selected.append(item)
            total += text_len
        return selected
