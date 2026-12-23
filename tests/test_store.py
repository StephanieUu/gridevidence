"""Offline unit tests for gridevidence.store."""

from __future__ import annotations

from pathlib import Path

import pytest

from gridevidence.store import list_investigations, save_investigation


def _sample_result() -> dict:
    return {
        "case_id": "case_fig11_f1_transient",
        "question": "What is the minimum vc1_kv?",
        "mode": "agent",
        "model_id": "qwen3:4b-instruct-2507-q4_K_M",
        "answer": "Minimum is -90.6214 kV.",
        "evidence_ids": ["calc:case_fig11_f1_transient:vc1_kv:0.08-0.15"],
        "valid_evidence_ids": ["calc:case_fig11_f1_transient:vc1_kv:0.08-0.15"],
        "unsupported_evidence_ids": [],
        "limitations": "Published research simulation data.",
        "status": "ok",
        "trace": [{"type": "tool", "tool_name": "analyse_signal"}],
    }


def test_local_db_created_only_on_save(tmp_path: Path) -> None:
    db_path = tmp_path / "local" / "investigations.db"
    assert not db_path.exists()

    # Listing when DB does not exist must return [] without creating DB file
    assert list_investigations(db_path) == []
    assert not db_path.exists()

    inv_id = save_investigation(db_path, _sample_result())
    assert db_path.exists()
    assert len(inv_id) >= 32


def test_save_then_read_same_id(tmp_path: Path) -> None:
    db_path = tmp_path / "investigations.db"
    inv_id = save_investigation(db_path, _sample_result())

    rows = list_investigations(db_path, limit=10)
    assert len(rows) == 1
    assert rows[0]["investigation_id"] == inv_id
    assert rows[0]["case_id"] == "case_fig11_f1_transient"
    assert rows[0]["mode"] == "agent"
    assert rows[0]["status"] == "ok"
    assert rows[0]["evidence_ids"] == ["calc:case_fig11_f1_transient:vc1_kv:0.08-0.15"]


def test_invalid_record_rejected(tmp_path: Path) -> None:
    db_path = tmp_path / "investigations.db"

    with pytest.raises(ValueError, match="mode|missing"):
        save_investigation(
            db_path, {"case_id": "c1", "question": "q", "mode": "invalid", "status": "ok"}
        )

    with pytest.raises(ValueError, match="missing|empty"):
        save_investigation(db_path, {"case_id": "", "question": "q", "mode": "raw", "status": "ok"})

    with pytest.raises(ValueError, match="limit"):
        list_investigations(db_path, limit=0)


def test_parameters_do_not_execute_sql(tmp_path: Path) -> None:
    db_path = tmp_path / "investigations.db"
    payload = _sample_result()
    payload["question"] = "test'); DROP TABLE investigations; --"

    inv_id = save_investigation(db_path, payload)
    rows = list_investigations(db_path)
    assert len(rows) == 1
    assert rows[0]["investigation_id"] == inv_id
    assert rows[0]["question"] == "test'); DROP TABLE investigations; --"
