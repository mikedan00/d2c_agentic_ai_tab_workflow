from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Any

import networkx as nx

from .config import RUNTIME_DIR


@dataclass
class Activity:
    name: str
    agent: str
    payload: dict[str, Any]
    success: bool = True


class GraphMemory:
    """Stores workflow activity nodes and sequence edges with reinforcement weights."""

    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or RUNTIME_DIR / "agent_memory.sqlite"
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        cur = self.conn.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS activities(
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            agent TEXT NOT NULL,
            success_count INTEGER DEFAULT 0,
            fail_count INTEGER DEFAULT 0,
            payload_json TEXT DEFAULT '{}'
        )
        """)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS transitions(
            source_id TEXT NOT NULL,
            target_id TEXT NOT NULL,
            weight REAL DEFAULT 0,
            count INTEGER DEFAULT 0,
            PRIMARY KEY(source_id, target_id)
        )
        """)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS traces(
            trace_id INTEGER PRIMARY KEY AUTOINCREMENT,
            task TEXT NOT NULL,
            activities_json TEXT NOT NULL,
            result_json TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """)
        self.conn.commit()

    @staticmethod
    def _node_id(name: str, agent: str) -> str:
        return f"{agent}::{name}".lower().replace(" ", "_")

    def reinforce_trace(self, task: str, activities: Iterable[Activity], result: dict[str, Any]) -> None:
        acts = list(activities)
        cur = self.conn.cursor()
        for act in acts:
            node_id = self._node_id(act.name, act.agent)
            cur.execute(
                """
                INSERT INTO activities(id, name, agent, success_count, fail_count, payload_json)
                VALUES(?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                  success_count = success_count + excluded.success_count,
                  fail_count = fail_count + excluded.fail_count,
                  payload_json = excluded.payload_json
                """,
                (node_id, act.name, act.agent, 1 if act.success else 0, 0 if act.success else 1, json.dumps(act.payload, ensure_ascii=False)),
            )
        for a, b in zip(acts, acts[1:]):
            sid = self._node_id(a.name, a.agent)
            tid = self._node_id(b.name, b.agent)
            reward = 1.0 if a.success and b.success else -0.5
            cur.execute(
                """
                INSERT INTO transitions(source_id, target_id, weight, count)
                VALUES(?, ?, ?, 1)
                ON CONFLICT(source_id, target_id) DO UPDATE SET
                  weight = transitions.weight + excluded.weight,
                  count = transitions.count + 1
                """,
                (sid, tid, reward),
            )
        cur.execute(
            "INSERT INTO traces(task, activities_json, result_json) VALUES (?, ?, ?)",
            (task, json.dumps([a.__dict__ for a in acts], ensure_ascii=False), json.dumps(result, ensure_ascii=False)),
        )
        self.conn.commit()

    def recommend_next(self, current_activity_name: str, current_agent: str, limit: int = 5) -> list[dict[str, Any]]:
        node_id = self._node_id(current_activity_name, current_agent)
        cur = self.conn.cursor()
        rows = cur.execute(
            """
            SELECT t.target_id, t.weight, t.count, a.name, a.agent
            FROM transitions t JOIN activities a ON a.id=t.target_id
            WHERE t.source_id=?
            ORDER BY t.weight DESC, t.count DESC
            LIMIT ?
            """,
            (node_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def to_networkx(self) -> nx.DiGraph:
        g = nx.DiGraph()
        cur = self.conn.cursor()
        for row in cur.execute("SELECT * FROM activities"):
            g.add_node(row["id"], label=row["name"], agent=row["agent"], success_count=row["success_count"], fail_count=row["fail_count"])
        for row in cur.execute("SELECT * FROM transitions"):
            g.add_edge(row["source_id"], row["target_id"], weight=row["weight"], count=row["count"])
        return g

    def export_gexf(self, path: Path | None = None) -> Path:
        path = path or RUNTIME_DIR / "agent_memory.gexf"
        nx.write_gexf(self.to_networkx(), path)
        return path

    def stats(self) -> dict[str, Any]:
        cur = self.conn.cursor()
        return {
            "nodes": cur.execute("SELECT COUNT(*) FROM activities").fetchone()[0],
            "edges": cur.execute("SELECT COUNT(*) FROM transitions").fetchone()[0],
            "traces": cur.execute("SELECT COUNT(*) FROM traces").fetchone()[0],
        }
