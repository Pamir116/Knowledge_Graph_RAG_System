"""
src/graph/versioning.py
Tracks temporal metadata for every graph mutation.
Enables "as-of" queries: retrieve the graph state at any past timestamp.

Strategy:
- Every node/edge write is logged to a Neo4j :VersionLog node.
- "as-of" queries filter relationships by created_at <= target_time.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from loguru import logger

from .neo4j_client import Neo4jClient


class GraphVersioner:
    """
    Records version history for graph mutations.

    Usage:
        versioner = GraphVersioner(neo4j_client)
        versioner.record(subject_id, relation, object_id, doc_id)
        history = versioner.history(subject_id)
        snapshot = versioner.as_of("2025-01-01T00:00:00Z")
    """

    def __init__(self, neo4j: Neo4jClient):
        self._neo4j = neo4j
        self._ensure_version_schema()

    # ── Public API ────────────────────────────────────────────────────────────

    def record(
        self,
        subject_id: str,
        relation: str,
        object_id: str,
        doc_id: str,
        action: str = "CREATE",
    ) -> None:
        """Log a graph mutation event."""
        now = datetime.now(timezone.utc).isoformat()
        with self._neo4j.session() as s:
            s.run(
                """
                CREATE (v:VersionLog {
                    subject_id: $sid,
                    relation: $rel,
                    object_id: $oid,
                    doc_id: $doc_id,
                    action: $action,
                    timestamp: $ts
                })
                """,
                sid=subject_id,
                rel=relation,
                oid=object_id,
                doc_id=doc_id,
                action=action,
                ts=now,
            )

    def history(self, subject_id: str) -> List[Dict[str, Any]]:
        """Return all version log entries for a given node."""
        with self._neo4j.session() as s:
            result = s.run(
                """
                MATCH (v:VersionLog {subject_id: $sid})
                RETURN v ORDER BY v.timestamp ASC
                """,
                sid=subject_id,
            )
            return [dict(r["v"]) for r in result]

    def as_of(self, iso_timestamp: str) -> Dict[str, List]:
        """
        Return the graph state (nodes + edges) as it existed at a given time.
        Edges created after iso_timestamp are excluded.
        """
        with self._neo4j.session() as s:
            result = s.run(
                """
                MATCH (a:Entity)-[r]->(b:Entity)
                WHERE r.created_at <= $ts
                RETURN a, type(r) AS rel_type, r, b
                ORDER BY r.created_at
                """,
                ts=iso_timestamp,
            )
            nodes_seen = {}
            edges = []
            for rec in result:
                a = dict(rec["a"])
                b = dict(rec["b"])
                nodes_seen[a.get("id", "")] = a
                nodes_seen[b.get("id", "")] = b
                edges.append({
                    "source": a.get("id", ""),
                    "target": b.get("id", ""),
                    "relation": rec["rel_type"],
                    "created_at": dict(rec["r"]).get("created_at"),
                })
            return {"nodes": list(nodes_seen.values()), "edges": edges}

    def rollback_doc(self, doc_id: str) -> int:
        """
        Remove all nodes and edges introduced by a specific document.
        Returns number of edges deleted.
        """
        with self._neo4j.session() as s:
            # Find edge log entries for this doc
            log_result = s.run(
                "MATCH (v:VersionLog {doc_id: $doc_id}) RETURN v",
                doc_id=doc_id,
            )
            log_entries = [dict(r["v"]) for r in log_result]

            # Delete edges added by this doc
            deleted = 0
            for entry in log_entries:
                s.run(
                    """
                    MATCH (a:Entity {id: $sid})-[r]->(b:Entity {id: $oid})
                    WHERE r.doc_id = $doc_id
                    DELETE r
                    """,
                    sid=entry["subject_id"],
                    oid=entry["object_id"],
                    doc_id=doc_id,
                )
                deleted += 1

            # Remove orphaned nodes (nodes only referenced by this doc)
            s.run(
                """
                MATCH (n:Entity {doc_id: $doc_id})
                WHERE NOT (n)-[]-()
                DELETE n
                """,
                doc_id=doc_id,
            )

            # Remove version log entries
            s.run(
                "MATCH (v:VersionLog {doc_id: $doc_id}) DELETE v",
                doc_id=doc_id,
            )

        logger.info(f"Rolled back {deleted} edges for doc_id={doc_id}")
        return deleted

    def changelog(
        self,
        since: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict]:
        """Return recent version log entries, optionally since a timestamp."""
        with self._neo4j.session() as s:
            if since:
                result = s.run(
                    """
                    MATCH (v:VersionLog) WHERE v.timestamp >= $since
                    RETURN v ORDER BY v.timestamp DESC LIMIT $limit
                    """,
                    since=since,
                    limit=limit,
                )
            else:
                result = s.run(
                    "MATCH (v:VersionLog) RETURN v ORDER BY v.timestamp DESC LIMIT $limit",
                    limit=limit,
                )
            return [dict(r["v"]) for r in result]

    # ── Private ───────────────────────────────────────────────────────────────

    def _ensure_version_schema(self) -> None:
        with self._neo4j.session() as s:
            s.run(
                "CREATE INDEX version_log_ts IF NOT EXISTS "
                "FOR (v:VersionLog) ON (v.timestamp)"
            )
            s.run(
                "CREATE INDEX version_log_doc IF NOT EXISTS "
                "FOR (v:VersionLog) ON (v.doc_id)"
            )
