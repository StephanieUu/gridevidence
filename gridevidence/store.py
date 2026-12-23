"""Append-only local SQLite investigation history store for GridEvidence.

Uses parameterised SQL statements only. Creates the local database file ONLY
when save_investigation() is explicitly called by the user. Local plaintext
storage for research PoC only — not industrial audit-grade storage.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_MODES = {"raw", "rag", "agent"}
MAX_LIST_LIMIT = 200

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS investigations (
    investigation_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    question TEXT NOT NULL,
    mode TEXT NOT NULL,
    model_id TEXT NOT NULL,
    answer_json TEXT NOT NULL,
    trace_json TEXT NOT NULL,
    evidence_ids_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
)
"""


def _validate_record(result: dict[str, Any]) -> None:
    if not isinstance(result, dict):
        raise ValueError("Investigation record must be a dict")
    for field in ("case_id", "question", "mode", "status"):
        val = result.get(field)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Investigation record missing or empty required field: {field!r}")
    if result["mode"] not in VALID_MODES:
        raise ValueError(
            f"Unsupported mode {result['mode']!r}; expected one of {sorted(VALID_MODES)}"
        )


def save_investigation(db_path: Path, result: dict[str, Any]) -> str:
    """Validate and append one investigation record to the local SQLite database."""
    _validate_record(result)
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    inv_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()
    answer_payload = {
        "answer": result.get("answer", ""),
        "limitations": result.get("limitations", ""),
        "valid_evidence_ids": result.get("valid_evidence_ids", []),
        "unsupported_evidence_ids": result.get("unsupported_evidence_ids", []),
        "unsupported_citations_flagged": bool(result.get("unsupported_citations_flagged", False)),
        "latency_s": result.get("latency_s"),
        "llm_calls": result.get("llm_calls"),
        "tool_executions": result.get("tool_executions"),
        "usage": result.get("usage", "unavailable"),
    }
    trace_payload = result.get("trace", [])
    evidence_ids = result.get("evidence_ids", [])

    conn = sqlite3.connect(path)
    try:
        conn.execute(CREATE_TABLE_SQL)
        conn.execute(
            """
            INSERT INTO investigations (
                investigation_id, case_id, question, mode, model_id,
                answer_json, trace_json, evidence_ids_json, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                inv_id,
                result["case_id"].strip(),
                result["question"].strip(),
                result["mode"].strip(),
                str(result.get("model_id") or "unknown"),
                json.dumps(answer_payload, ensure_ascii=True),
                json.dumps(trace_payload, ensure_ascii=True),
                json.dumps(evidence_ids, ensure_ascii=True),
                result["status"].strip(),
                created_at,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    return inv_id


def list_investigations(db_path: Path, limit: int = 20) -> list[dict[str, Any]]:
    """Return recent saved investigations without creating the database if absent."""
    if not isinstance(limit, int) or isinstance(limit, bool) or not (1 <= limit <= MAX_LIST_LIMIT):
        raise ValueError(f"limit must be an integer between 1 and {MAX_LIST_LIMIT}, got {limit!r}")

    path = Path(db_path)
    if not path.exists():
        return []

    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        table_exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='investigations'"
        ).fetchone()
        if not table_exists:
            return []
        rows = conn.execute(
            """
            SELECT investigation_id, case_id, question, mode, model_id,
                   answer_json, trace_json, evidence_ids_json, status, created_at
            FROM investigations
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    finally:
        conn.close()

    records: list[dict[str, Any]] = []
    for row in rows:
        answer_obj = json.loads(row["answer_json"])
        records.append(
            {
                "investigation_id": row["investigation_id"],
                "case_id": row["case_id"],
                "question": row["question"],
                "mode": row["mode"],
                "model_id": row["model_id"],
                "answer": answer_obj.get("answer", ""),
                "limitations": answer_obj.get("limitations", ""),
                "answer_meta": answer_obj,
                "trace": json.loads(row["trace_json"]),
                "evidence_ids": json.loads(row["evidence_ids_json"]),
                "status": row["status"],
                "created_at": row["created_at"],
            }
        )
    return records
