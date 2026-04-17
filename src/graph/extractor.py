"""
src/graph/extractor.py
Extracts knowledge graph triples from propositions using an LLM.
Integrates confidence scoring and writes to Neo4j.

Pipeline per proposition:
  proposition → LLM extraction → raw triples
              → confidence scoring → partition
              → accepted → Neo4j
              → low-confidence → review_queue
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from src.llm.client import ClaudeCodeClient

from config.settings import settings
from .confidence import ConfidenceScorer, ScoredTriple
from .neo4j_client import Neo4jClient
from .versioning import GraphVersioner


EXTRACTION_SYSTEM_PROMPT = """You are a knowledge graph extraction expert.
Given a sentence (proposition), extract all factual relationships as triples.

Return ONLY a JSON array of objects with keys:
  "subject"  - the source entity (string)
  "subject_type" - entity type from allowed list
  "relation" - the relationship label (string, UPPER_SNAKE_CASE)
  "object"   - the target entity (string)
  "object_type" - entity type from allowed list

Allowed entity types: {entity_types}
Allowed relationships: {relationships}

Rules:
- Only extract relationships explicitly stated, never inferred.
- Use canonical names (e.g. "Apple Inc." not "they").
- If no relationships can be extracted, return [].
- Return ONLY the JSON array. No markdown, no explanation.

Example:
Input: "Elon Musk founded SpaceX in 2002."
Output: [{{"subject": "Elon Musk", "subject_type": "Person",
           "relation": "FOUNDED",
           "object": "SpaceX", "object_type": "Company"}}]
"""


@dataclass
class ReviewItem:
    """A triple that needs human review before graph insertion."""
    triple: dict
    confidence: float
    proposition: str
    chunk_id: str
    doc_id: str
    metadata: dict = field(default_factory=dict)


class GraphExtractor:
    """
    Orchestrates the full extraction pipeline:
      propositions → LLM triples → confidence → Neo4j

    Args:
        neo4j:      Neo4jClient instance.
        scorer:     ConfidenceScorer instance.
        model:      OpenAI model to use.
        versioner:  Optional GraphVersioner for temporal tracking.
    """

    def __init__(
        self,
        neo4j: Neo4jClient,
        scorer: ConfidenceScorer | None = None,
        model: str | None = None,
        versioner: "GraphVersioner | None" = None,
    ):
        self._client = ClaudeCodeClient()
        self._model = model or settings.CLAUDE_MODEL
        self._neo4j = neo4j
        self._scorer = scorer or ConfidenceScorer(threshold=settings.CONFIDENCE_THRESHOLD)
        self._versioner = versioner
        self._review_queue: List[ReviewItem] = []

        # Build system prompt with allowed types
        self._system_prompt = EXTRACTION_SYSTEM_PROMPT.format(
            entity_types=", ".join(settings.ALLOWED_NODES),
            relationships=", ".join(
                f"{s}-[{r}]->{o}" for s, r, o in settings.ALLOWED_RELATIONSHIPS
            ),
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def extract_and_store(self, propositions: List[dict]) -> Dict[str, Any]:
        """
        Main entry point.
        propositions: list of dicts with keys: proposition, chunk_id, source, doc_id, metadata
        Returns summary statistics.
        """
        all_accepted: List[ScoredTriple] = []
        all_review: List[ScoredTriple] = []

        for prop_dict in propositions:
            prop_text = prop_dict["proposition"]
            raw_triples, logprobs = self._extract_triples(prop_text)

            scored = []
            for triple, lp in zip(raw_triples, logprobs):
                if not self._is_allowed(triple):
                    continue
                st = self._scorer.score_from_logprobs(
                    triple=triple,
                    logprobs=lp,
                    supporting_text=prop_text,
                    chunk_id=prop_dict.get("chunk_id", ""),
                    doc_id=prop_dict.get("doc_id", ""),
                    metadata=prop_dict.get("metadata", {}),
                )
                scored.append(st)

            accepted, review = self._scorer.partition(scored)
            all_accepted.extend(accepted)
            all_review.extend(review)

            # Queue low-confidence for review
            for st in review:
                self._review_queue.append(ReviewItem(
                    triple={"subject": st.subject, "relation": st.relation, "object": st.obj},
                    confidence=st.confidence,
                    proposition=prop_text,
                    chunk_id=st.chunk_id,
                    doc_id=st.doc_id,
                    metadata=st.metadata,
                ))

        # Write accepted triples to Neo4j
        self._store_triples(all_accepted)

        stats = self._scorer.describe(all_accepted + all_review)
        logger.info(
            f"Extraction complete: {len(all_accepted)} stored, "
            f"{len(all_review)} queued for review"
        )
        return {**stats, "review_queue_size": len(self._review_queue)}

    def list_review_queue(self) -> List[ReviewItem]:
        """Return the review queue without clearing it."""
        return list(self._review_queue)

    def flush_review_queue(self) -> List[ReviewItem]:
        """Return and clear the review queue."""
        items = list(self._review_queue)
        self._review_queue.clear()
        return items

    def accept_review_item(self, item: ReviewItem) -> None:
        """Manually accept a review item and write it to Neo4j."""
        st = ScoredTriple(
            subject=item.triple["subject"],
            relation=item.triple["relation"],
            obj=item.triple["object"],
            confidence=1.0,  # manually accepted
            supporting_text=item.proposition,
            chunk_id=item.chunk_id,
            doc_id=item.doc_id,
            metadata=item.metadata,
        )
        self._store_triples([st])
        logger.info(f"Review item accepted: {item.triple}")

    # ── Private ───────────────────────────────────────────────────────────────

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    def _extract_triples(
        self, proposition: str
    ) -> tuple[List[dict], List[List[float]]]:
        """
        Call LLM with logprobs enabled.
        Returns (list_of_triples, list_of_logprob_lists).
        """
        response = self._client.messages.create(
            model=self._model,
            max_tokens=512,
            system=self._system_prompt,
            messages=[{"role": "user", "content": proposition}],
        )
        content = response.content[0].text.strip()
        # Claude does not expose logprobs; confidence scorer uses 0.5 fallback
        all_logprobs: List[float] = []

        # Parse JSON
        try:
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            triples: List[dict] = json.loads(content)
            if not isinstance(triples, list):
                triples = []
        except json.JSONDecodeError:
            triples = []

        # Assign equal share of logprobs to each triple (approximation)
        per_triple_logprobs: List[List[float]] = []
        n = len(triples)
        if n > 0 and all_logprobs:
            chunk_size = max(1, len(all_logprobs) // n)
            for i in range(n):
                per_triple_logprobs.append(
                    all_logprobs[i * chunk_size : (i + 1) * chunk_size]
                )
        else:
            per_triple_logprobs = [[] for _ in range(n)]

        return triples, per_triple_logprobs

    def _is_allowed(self, triple: dict) -> bool:
        """Filter triples to only allowed node/relationship types."""
        allowed_rels = {r for _, r, _ in settings.ALLOWED_RELATIONSHIPS}
        rel = triple.get("relation", "").upper().replace(" ", "_")
        subj_type = triple.get("subject_type", "")
        obj_type = triple.get("object_type", "")
        return (
            rel in allowed_rels
            and subj_type in settings.ALLOWED_NODES
            and obj_type in settings.ALLOWED_NODES
        )

    def _store_triples(self, triples: List[ScoredTriple]) -> None:
        """Write accepted triples to Neo4j, creating/updating nodes and edges."""
        for t in triples:
            subj_id = self._make_node_id(t.subject)
            obj_id = self._make_node_id(t.obj)

            subj_label = t.subject_type if t.subject_type in settings.ALLOWED_NODES else "Entity"
            obj_label = t.object_type if t.object_type in settings.ALLOWED_NODES else "Entity"

            # Upsert subject and object nodes
            self._neo4j.upsert_node(
                node_id=subj_id,
                label=subj_label,
                name=t.subject,
                properties={
                    "doc_id": t.doc_id,
                    "chunk_id": t.chunk_id,
                    "source": t.metadata.get("source", ""),
                },
            )
            self._neo4j.upsert_node(
                node_id=obj_id,
                label=obj_label,
                name=t.obj,
                properties={
                    "doc_id": t.doc_id,
                    "chunk_id": t.chunk_id,
                    "source": t.metadata.get("source", ""),
                },
            )

            # Upsert edge
            self._neo4j.upsert_edge(
                source_id=subj_id,
                relation=t.relation,
                target_id=obj_id,
                properties={
                    "confidence": round(t.confidence, 4),
                    "supporting_text": t.supporting_text[:500],
                    "chunk_id": t.chunk_id,
                    "doc_id": t.doc_id,
                },
            )

            # Track version if versioner is available
            if self._versioner:
                self._versioner.record(
                    subject_id=subj_id,
                    relation=t.relation,
                    object_id=obj_id,
                    doc_id=t.doc_id,
                )

    @staticmethod
    def _make_node_id(name: str) -> str:
        """Stable ID: hash of normalised name (enables cross-document entity merging)."""
        normalised = name.lower().strip()
        return hashlib.sha256(normalised.encode()).hexdigest()[:16]
