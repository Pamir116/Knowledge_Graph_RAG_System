"""
src/retrieval/graph_retriever.py
Retrieves context from the knowledge graph using:
  1. Entity extraction from the query (NER via spaCy or LLM)
  2. Neo4j node lookup for matched entities
  3. Multi-hop traversal from seed nodes
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from src.llm.client import ClaudeCodeClient

from config.settings import settings
from src.graph.neo4j_client import Neo4jClient


NER_SYSTEM_PROMPT = """Extract named entities from the user's question.
Return ONLY a JSON array of strings — the entity names.
Include: people, companies, technologies, products, concepts, locations.
Example: ["Elon Musk", "Tesla", "electric vehicles"]
If no entities, return [].
"""


class GraphRetriever:
    """
    Retrieves graph context relevant to a natural language query.

    Pipeline:
      query → NER → graph node lookup → multi-hop expansion → context strings

    Args:
        neo4j:      Neo4jClient instance.
        max_hops:   Maximum traversal depth (default from settings).
        top_k:      Max number of context items to return.
        use_llm_ner: Use LLM for NER (more accurate, slower); else spaCy.
    """

    def __init__(
        self,
        neo4j: Neo4jClient,
        max_hops: int | None = None,
        top_k: int | None = None,
        use_llm_ner: bool = True,
    ):
        self._neo4j = neo4j
        self._max_hops = max_hops or settings.MAX_HOPS
        self._top_k = top_k or settings.TOP_K_GRAPH
        self._use_llm_ner = use_llm_ner
        if use_llm_ner:
            self._llm = ClaudeCodeClient()
        else:
            self._load_spacy()

    # ── Public API ────────────────────────────────────────────────────────────

    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        """
        Return list of context dicts, each with:
          - text: str  (human-readable triple or description)
          - metadata: dict
          - score: float (relevance proxy, 1.0 for direct match, <1 for hops)
        """
        entities = self._extract_entities(query)
        if not entities:
            logger.debug(f"No entities found for query: {query!r}")
            return []

        logger.debug(f"Extracted entities: {entities}")

        # Find matching nodes in Neo4j
        seed_nodes = self._find_nodes(entities)
        if not seed_nodes:
            logger.debug("No matching nodes in graph")
            return []

        # Multi-hop expansion
        context_items = self._expand(seed_nodes)
        logger.info(f"Graph retriever: {len(context_items)} context items from {len(seed_nodes)} seeds")
        return context_items[: self._top_k]

    def retrieve_with_entities(
        self, query: str
    ) -> Tuple[List[Dict], List[str]]:
        """Returns (context_items, extracted_entities)."""
        entities = self._extract_entities(query)
        if not entities:
            return [], []
        seed_nodes = self._find_nodes(entities)
        context = self._expand(seed_nodes)[: self._top_k]
        return context, entities

    # ── Entity extraction ─────────────────────────────────────────────────────

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(min=1, max=5))
    def _extract_entities_llm(self, query: str) -> List[str]:
        response = self._llm.messages.create(
            model=settings.CLAUDE_MODEL,
            max_tokens=128,
            system=NER_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": query}],
        )
        raw = response.content[0].text.strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return []

    def _extract_entities_spacy(self, query: str) -> List[str]:
        if self._nlp is None:
            return []
        doc = self._nlp(query)
        return [ent.text for ent in doc.ents]

    def _extract_entities(self, query: str) -> List[str]:
        if self._use_llm_ner:
            return self._extract_entities_llm(query)
        return self._extract_entities_spacy(query)

    def _load_spacy(self) -> None:
        try:
            import spacy
            self._nlp = spacy.load("en_core_web_sm")
        except Exception:
            logger.warning("spaCy model not found; falling back to LLM NER")
            self._nlp = None
            self._use_llm_ner = True

    # ── Graph operations ──────────────────────────────────────────────────────

    def _find_nodes(self, entities: List[str]) -> List[Dict]:
        """Search for entity nodes in Neo4j by name."""
        found = []
        seen_ids = set()
        for entity in entities:
            results = self._neo4j.search_nodes(entity, limit=3)
            for node in results:
                nid = node.get("id", "")
                if nid not in seen_ids:
                    seen_ids.add(nid)
                    found.append(node)
        return found

    def _expand(self, seed_nodes: List[Dict]) -> List[Dict[str, Any]]:
        """
        Expand from seed nodes via multi-hop traversal.
        Convert neighbors into context strings.
        """
        context_items = []

        # Direct seed node descriptions
        for node in seed_nodes:
            text = self._node_to_text(node, depth=0)
            if text:
                context_items.append({
                    "text": text,
                    "metadata": {"node_id": node.get("id"), "depth": 0},
                    "score": 1.0,
                })

        # Multi-hop neighbors
        seen_ids = {n.get("id") for n in seed_nodes}
        for node in seed_nodes:
            neighbors = self._neo4j.get_neighbors(
                node_id=node.get("id", ""),
                max_hops=self._max_hops,
                min_confidence=0.5,
            )
            for neighbor in neighbors:
                nid = neighbor.get("id", "")
                if nid in seen_ids:
                    continue
                seen_ids.add(nid)
                depth = neighbor.get("_depth", 1)
                relations = neighbor.get("_relations", [])
                text = self._neighbor_to_text(node, neighbor, relations)
                if text:
                    context_items.append({
                        "text": text,
                        "metadata": {
                            "node_id": nid,
                            "depth": depth,
                            "relations": relations,
                        },
                        "score": max(0.1, 1.0 / (depth + 1)),
                    })

        # Sort by score descending
        context_items.sort(key=lambda x: x["score"], reverse=True)
        return context_items

    @staticmethod
    def _node_to_text(node: Dict, depth: int) -> str:
        name = node.get("name", "")
        desc = node.get("description", "")
        if not name:
            return ""
        return f"{name}: {desc}".strip().rstrip(":")

    @staticmethod
    def _neighbor_to_text(
        source: Dict, neighbor: Dict, relations: List[str]
    ) -> str:
        src_name = source.get("name", "?")
        nbr_name = neighbor.get("name", "?")
        rel = " → ".join(relations) if relations else "RELATED_TO"
        return f"{src_name} {rel} {nbr_name}"
