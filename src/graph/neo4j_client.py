"""
src/graph/neo4j_client.py
Thin wrapper around Neo4j driver.
Handles connection pooling, query execution, and graph schema management.
"""

from __future__ import annotations

import contextlib
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from loguru import logger
from neo4j import GraphDatabase, Session

from config.settings import settings

# Identifiers safe for Cypher interpolation: letters, digits, underscores only
_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

def _safe_identifier(value: str, fallback: str) -> str:
    """Return value if it is a safe Cypher identifier, else fallback."""
    if _SAFE_IDENTIFIER.match(value):
        return value
    logger.warning(f"Unsafe Cypher identifier {value!r}; using {fallback!r}")
    return fallback


class Neo4jClient:
    """
    Thread-safe Neo4j client with connection pooling.

    Usage:
        client = Neo4jClient()
        with client.session() as s:
            result = s.run("MATCH (n) RETURN count(n) AS count")
    """

    def __init__(
        self,
        url: str | None = None,
        username: str | None = None,
        password: str | None = None,
    ):
        self._driver = GraphDatabase.driver(
            url or settings.NEO4J_URL,
            auth=(username or settings.NEO4J_USERNAME, password or settings.NEO4J_PASSWORD),
            max_connection_pool_size=50,
        )
        self._driver.verify_connectivity()
        logger.info(f"Connected to Neo4j at {url or settings.NEO4J_URL}")
        self._ensure_schema()

    @contextlib.contextmanager
    def session(self) -> Session:
        with self._driver.session() as s:
            yield s

    def close(self) -> None:
        self._driver.close()
        logger.info("Neo4j connection closed")

    # ── Schema ────────────────────────────────────────────────────────────────

    def _ensure_schema(self) -> None:
        """Create indexes and constraints on first run."""
        with self.session() as s:
            # Uniqueness constraint on node id
            s.run(
                "CREATE CONSTRAINT entity_id IF NOT EXISTS "
                "FOR (n:Entity) REQUIRE n.id IS UNIQUE"
            )
            # Full-text index for entity name search
            s.run(
                "CREATE FULLTEXT INDEX entity_name IF NOT EXISTS "
                "FOR (n:Entity) ON EACH [n.name, n.description]"
            )
            # Index for temporal queries
            s.run(
                "CREATE INDEX entity_created IF NOT EXISTS "
                "FOR (n:Entity) ON (n.created_at)"
            )
        logger.debug("Neo4j schema ensured")

    # ── Node operations ───────────────────────────────────────────────────────

    def upsert_node(
        self,
        node_id: str,
        label: str,
        name: str,
        properties: dict | None = None,
        version: int = 1,
    ) -> None:
        """Create or update a node, preserving version history."""
        now = datetime.now(timezone.utc).isoformat()
        props = {**(properties or {}), "name": name, "version": version, "updated_at": now}
        safe_label = _safe_identifier(label, "Entity")
        with self.session() as s:
            s.run(
                f"""
                MERGE (n:Entity:{safe_label} {{id: $id}})
                ON CREATE SET n += $props, n.created_at = $now
                ON MATCH  SET n += $props
                """,
                id=node_id,
                props=props,
                now=now,
            )

    def get_node(self, node_id: str) -> Optional[Dict]:
        with self.session() as s:
            result = s.run("MATCH (n:Entity {id: $id}) RETURN n", id=node_id)
            record = result.single()
            return dict(record["n"]) if record else None

    def search_nodes(self, query: str, limit: int = 10) -> List[Dict]:
        """Full-text search over entity names and descriptions."""
        if not query or not query.strip():
            # Empty query — return any nodes up to limit
            with self.session() as s:
                result = s.run(
                    "MATCH (n:Entity) RETURN n, 1.0 AS score ORDER BY n.name LIMIT $lim",
                    lim=limit,
                )
                return [{**dict(r["n"]), "_score": r["score"]} for r in result]
        with self.session() as s:
            result = s.run(
                """
                CALL db.index.fulltext.queryNodes('entity_name', $search)
                YIELD node, score
                RETURN node, score
                ORDER BY score DESC LIMIT $lim
                """,
                search=query,
                lim=limit,
            )
            return [
                {**dict(r["node"]), "_score": r["score"]}
                for r in result
            ]

    # ── Edge operations ───────────────────────────────────────────────────────

    def upsert_edge(
        self,
        source_id: str,
        relation: str,
        target_id: str,
        properties: dict | None = None,
    ) -> None:
        """Create or update a relationship between two nodes."""
        now = datetime.now(timezone.utc).isoformat()
        props = {**(properties or {}), "updated_at": now}
        # Sanitise relation for Cypher, then whitelist-check
        rel_type = _safe_identifier(
            relation.upper().replace(" ", "_").replace("-", "_"),
            "RELATED_TO",
        )
        with self.session() as s:
            s.run(
                f"""
                MATCH (a:Entity {{id: $src}}), (b:Entity {{id: $tgt}})
                MERGE (a)-[r:{rel_type}]->(b)
                ON CREATE SET r += $props, r.created_at = $now
                ON MATCH  SET r += $props
                """,
                src=source_id,
                tgt=target_id,
                props=props,
                now=now,
            )

    # ── Graph traversal ───────────────────────────────────────────────────────

    def get_neighbors(
        self,
        node_id: str,
        max_hops: int = 2,
        min_confidence: float = 0.0,
    ) -> List[Dict]:
        """
        Return all nodes reachable from node_id within max_hops.
        Optionally filter by edge confidence.
        """
        query = f"""
                MATCH path = (start:Entity {{id: $id}})-[r*1..{int(max_hops)}]-(neighbor:Entity)
                WHERE ALL(rel IN relationships(path) WHERE
                    coalesce(rel.confidence, 1.0) >= $min_conf)
                WITH neighbor, relationships(path) AS rels,
                     length(path) AS depth
                RETURN DISTINCT neighbor, depth,
                    [rel IN rels | type(rel)] AS relation_types
                ORDER BY depth
                """
        with self.session() as s:
            result = s.run(
                query,
                id=node_id,
                min_conf=min_confidence,
            )
            return [
                {
                    **dict(r["neighbor"]),
                    "_depth": r["depth"],
                    "_relations": r["relation_types"],
                }
                for r in result
            ]

    def get_subgraph(
        self, node_ids: List[str], max_hops: int = 1
    ) -> Dict[str, List]:
        """Return nodes and edges for a list of seed node IDs."""
        with self.session() as s:
            result = s.run(
                """
                MATCH (n:Entity) WHERE n.id IN $ids
                CALL apoc.path.subgraphAll(n, {maxLevel: $hops}) YIELD nodes, relationships
                RETURN nodes, relationships
                """,
                ids=node_ids,
                hops=max_hops,
            )
            # apoc may not be installed — graceful fallback
            try:
                records = list(result)
                nodes, edges = [], []
                for r in records:
                    nodes.extend([dict(n) for n in r["nodes"]])
                    edges.extend([
                        {
                            "source": e.start_node["id"],
                            "target": e.end_node["id"],
                            "relation": e.type,
                            **dict(e),
                        }
                        for e in r["relationships"]
                    ])
                return {"nodes": nodes, "edges": edges}
            except Exception:
                # Fallback without APOC
                return self._subgraph_fallback(node_ids, max_hops)

    def _subgraph_fallback(
        self, node_ids: List[str], max_hops: int
    ) -> Dict[str, List]:
        all_nodes, all_edges = [], []
        visited = set()
        frontier = set(node_ids)
        for _ in range(max_hops + 1):
            new_frontier = set()
            with self.session() as s:
                for nid in frontier:
                    if nid in visited:
                        continue
                    visited.add(nid)
                    r = s.run("MATCH (n:Entity {id:$id}) RETURN n", id=nid).single()
                    if r:
                        all_nodes.append(dict(r["n"]))
                    rels = s.run(
                        "MATCH (a:Entity {id:$id})-[r]-(b:Entity) "
                        "RETURN r, b",
                        id=nid,
                    )
                    for rel_rec in rels:
                        b = dict(rel_rec["b"])
                        rel = rel_rec["r"]
                        all_edges.append({
                            "source": nid,
                            "target": b.get("id", ""),
                            "relation": rel.type,
                        })
                        new_frontier.add(b.get("id", ""))
            frontier = new_frontier - visited
        return {"nodes": all_nodes, "edges": all_edges}

    # ── Stats ─────────────────────────────────────────────────────────────────

    def stats(self) -> Dict[str, Any]:
        with self.session() as s:
            node_count = s.run("MATCH (n:Entity) RETURN count(n) AS c").single()["c"]
            edge_count = s.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
            labels = s.run(
                "MATCH (n:Entity) RETURN labels(n) AS l, count(n) AS c"
            )
            label_dist = {
                str(r["l"]): r["c"] for r in labels
            }
        return {
            "node_count": node_count,
            "edge_count": edge_count,
            "label_distribution": label_dist,
        }
