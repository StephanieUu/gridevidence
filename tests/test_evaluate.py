"""Offline unit tests for gridevidence.evaluate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gridevidence.evaluate import (
    run_benchmark,
    score_record,
    summarise,
)
from gridevidence.retrieval import build_index


def test_wrong_unit_incorrect() -> None:
    gold = {
        "question_id": "q01",
        "type": "quantitative",
        "expected_value": -60.8935,
        "expected_unit": "kV",
        "tolerance": 0.1,
        "expected_abstention": False,
        "target_chunk_ids": [],
    }
    rec_wrong_unit = {
        "question_id": "q01",
        "mode": "agent",
        "status": "ok",
        "answer": "The minimum value is -60.8935 MW.",
        "evidence_ids": ["calc:c1:vc3_kv:0.08-0.15"],
        "valid_evidence_ids": ["calc:c1:vc3_kv:0.08-0.15"],
        "unsupported_evidence_ids": [],
        "retrieved_chunks": [],
        "latency_s": 10.0,
        "tool_executions": 1,
        "llm_calls": 2,
    }
    scored = score_record(rec_wrong_unit, gold)
    assert scored["numeric_correct"] is False

    rec_right_unit = dict(rec_wrong_unit, answer="The minimum value is -60.8935 kV.")
    scored_ok = score_record(rec_right_unit, gold)
    assert scored_ok["numeric_correct"] is True


def test_unassociated_value_and_unit_rejected() -> None:
    gold = {
        "question_id": "q03",
        "type": "quantitative",
        "expected_value": 10.0,
        "expected_unit": "kA",
        "tolerance": 0.05,
        "expected_abstention": False,
        "target_chunk_ids": [],
    }
    rec_swapped = {
        "question_id": "q03",
        "mode": "agent",
        "status": "ok",
        "answer": "Measured cable current was 6 kA while converter power reached 10 MW.",
        "evidence_ids": ["calc:c1:iline12_ka:0.09-0.15"],
        "valid_evidence_ids": ["calc:c1:iline12_ka:0.09-0.15"],
        "unsupported_evidence_ids": [],
        "retrieved_chunks": [],
        "latency_s": 5.0,
        "tool_executions": 1,
        "llm_calls": 2,
    }
    assert score_record(rec_swapped, gold)["numeric_correct"] is False

    rec_paired = dict(
        rec_swapped,
        answer="Measured cable current was 10 kA while converter power reached 6 MW.",
    )
    assert score_record(rec_paired, gold)["numeric_correct"] is True


def test_timeout_in_denominator() -> None:
    records = [
        {
            "question_id": "q01",
            "type": "quantitative",
            "mode": "raw",
            "status": "timeout",
            "numeric_applicable": True,
            "numeric_correct": False,
            "rubric_correct": False,
            "claim_supported": False,
            "expected_abstention": False,
            "abstained": False,
            "cited_count": 0,
            "valid_cited_count": 0,
            "latency_s": 120.0,
            "tool_executions": 0,
            "llm_calls": 1,
            "rag_hit_at_3": None,
        },
        {
            "question_id": "q02",
            "type": "quantitative",
            "mode": "raw",
            "status": "ok",
            "numeric_applicable": True,
            "numeric_correct": True,
            "rubric_correct": True,
            "claim_supported": True,
            "expected_abstention": False,
            "abstained": False,
            "cited_count": 1,
            "valid_cited_count": 1,
            "latency_s": 10.0,
            "tool_executions": 0,
            "llm_calls": 1,
            "rag_hit_at_3": None,
        },
    ]
    summary = summarise(records)
    raw = summary["modes"]["raw"]
    assert raw["total_questions"] == 2
    assert raw["numeric_denominator"] == 2
    assert raw["numeric_correct_count"] == 1
    assert raw["timeout_or_failure_count"] == 1


def test_valid_id_not_equal_claim_supported() -> None:
    gold = {
        "question_id": "q05",
        "type": "technical_knowledge",
        "expected_value": None,
        "expected_unit": None,
        "tolerance": None,
        "expected_abstention": False,
        "target_chunk_ids": ["doc:a:p1:c01"],
    }
    rec = {
        "question_id": "q05",
        "mode": "rag",
        "status": "ok",
        "answer": "Some answer with an existing ID.",
        "evidence_ids": ["doc:a:p1:c01"],
        "valid_evidence_ids": ["doc:a:p1:c01"],
        "unsupported_evidence_ids": [],
        "retrieved_chunks": [{"chunk_id": "doc:a:p1:c01"}],
        "latency_s": 5.0,
        "tool_executions": 0,
        "llm_calls": 1,
    }
    scored = score_record(rec, gold)
    assert scored["valid_cited_count"] == 1
    assert scored["cited_count"] == 1
    # Existing evidence ID must NOT automatically mark claim_supported or rubric_correct True!
    assert scored["claim_supported"] == "pending"
    assert scored["rubric_correct"] == "pending"


def test_expected_abstention() -> None:
    gold = {
        "question_id": "q11",
        "type": "unanswerable",
        "expected_value": None,
        "expected_unit": None,
        "tolerance": None,
        "expected_abstention": True,
        "target_chunk_ids": [],
    }
    rec_abs = {
        "question_id": "q11",
        "mode": "agent",
        "status": "insufficient_evidence",
        "answer": "No data exists between 0.85 s and 0.95 s.",
        "evidence_ids": ["ctx:c1"],
        "valid_evidence_ids": ["ctx:c1"],
        "unsupported_evidence_ids": [],
        "retrieved_chunks": [],
        "latency_s": 8.0,
        "tool_executions": 1,
        "llm_calls": 2,
    }
    scored = score_record(rec_abs, gold)
    assert scored["abstained"] is True
    assert scored["expected_abstention_correct"] is True


def test_gold_never_passed_to_model(tmp_path: Path) -> None:
    secret_marker = "TOP_SECRET_GOLD_REFERENCE_99999"
    obs = pd.DataFrame(
        [
            {
                "case_id": "c1",
                "clock_id": "clk1",
                "time_s": 0.0,
                "signal_id": "vc1_kv",
                "value": 100.0,
                "unit": "kV",
                "source_id": "s1",
                "sheet": "V",
                "source_row": 3,
            }
        ]
    )
    manifest = {
        "alignment_policy": {"default_tolerance_s": 0.0001, "reference_sources_by_case": {}},
        "snapshot_policy": {
            "max_channels": 4,
            "samples_per_channel": 32,
            "default_channels_by_case": {"c1": ["vc1_kv"]},
        },
        "sources": [
            {"source_id": "s1", "case_id": "c1", "case_description": "Neutral", "clock_id": "clk1"}
        ],
    }

    class FakeEmbed:
        model_name = "fake"

        def encode(self, texts: list[str]) -> np.ndarray:
            return np.ones((len(texts), 2), dtype=np.float32)

    seen_prompts: list[str] = []

    class SpyModel:
        model = "spy"
        num_ctx = 4096
        num_predict = 512

        def chat(self, messages, tools=None):
            seen_prompts.append(json.dumps(messages))
            ans_json = (
                '{"answer":"100 kV","evidence_ids":["raw:c1:vc1_kv"],'
                '"limitations":"","status":"ok"}'
            )
            return {
                "ok": True,
                "error": None,
                "model_id": "spy",
                "raw_content": ans_json,
                "reasoning": "",
                "content": ans_json,
                "tool_calls": [],
                "done_reason": "stop",
                "truncated": False,
                "latency_s": 0.01,
                "usage": {"prompt_tokens": 50, "eval_tokens": 20},
                "settings": {},
            }

    q_path = tmp_path / "questions.jsonl"
    g_path = tmp_path / "gold.jsonl"
    q_path.write_text(
        json.dumps(
            {
                "question_id": "q1",
                "case_id": "c1",
                "type": "quantitative",
                "question": "Value of vc1_kv?",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    g_path.write_text(
        json.dumps(
            {
                "question_id": "q1",
                "case_id": "c1",
                "type": "quantitative",
                "expected_value": 100.0,
                "expected_unit": "kV",
                "tolerance": 0.1,
                "expected_abstention": False,
                "target_chunk_ids": [],
                "reference_answer": secret_marker,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    emb = FakeEmbed()
    idx = build_index([], emb)
    rows, _summary = run_benchmark(
        questions_path=q_path,
        gold_path=g_path,
        model=SpyModel(),
        observations=obs,
        manifest=manifest,
        index=idx,
        embedder=emb,
        max_llm_calls=10,
    )
    assert len(rows) == 3
    assert all(secret_marker not in p for p in seen_prompts)


def test_summary_counts_36_rows_12_per_mode() -> None:
    rows = []
    for i in range(1, 13):
        for mode in ("raw", "rag", "agent"):
            rows.append(
                {
                    "question_id": f"q{i:02d}",
                    "type": "quantitative"
                    if i <= 4
                    else "unanswerable"
                    if i >= 11
                    else "technical_knowledge",
                    "mode": mode,
                    "status": "ok" if i <= 10 else "insufficient_evidence",
                    "numeric_applicable": i <= 4,
                    "numeric_correct": i <= 4,
                    "rubric_correct": True,
                    "claim_supported": True,
                    "expected_abstention": i >= 11,
                    "abstained": i >= 11,
                    "cited_count": 1,
                    "valid_cited_count": 1,
                    "latency_s": 5.0,
                    "tool_executions": 1 if mode == "agent" else 0,
                    "llm_calls": 2 if mode == "agent" else 1,
                    "rag_hit_at_3": True if mode == "rag" and 5 <= i <= 10 else None,
                }
            )
    summary = summarise(rows)
    assert summary["total_records"] == 36
    for mode in ("raw", "rag", "agent"):
        assert summary["modes"][mode]["total_questions"] == 12


def test_budget_stops_and_records_unrun_rows(tmp_path: Path) -> None:
    obs = pd.DataFrame(
        [
            {
                "case_id": "c1",
                "clock_id": "clk1",
                "time_s": 0.0,
                "signal_id": "vc1_kv",
                "value": 100.0,
                "unit": "kV",
                "source_id": "s1",
                "sheet": "V",
                "source_row": 3,
            }
        ]
    )
    manifest = {
        "alignment_policy": {"default_tolerance_s": 0.0001, "reference_sources_by_case": {}},
        "snapshot_policy": {
            "max_channels": 4,
            "samples_per_channel": 32,
            "default_channels_by_case": {"c1": ["vc1_kv"]},
        },
        "sources": [
            {"source_id": "s1", "case_id": "c1", "case_description": "Neutral", "clock_id": "clk1"}
        ],
    }

    class DummyModel:
        model = "dummy"
        num_ctx = 4096
        num_predict = 512

        def chat(self, messages, tools=None):
            return {
                "ok": True,
                "error": None,
                "model_id": "dummy",
                "raw_content": '{"answer":"ok","evidence_ids":[],"limitations":"","status":"ok"}',
                "reasoning": "",
                "content": '{"answer":"ok","evidence_ids":[],"limitations":"","status":"ok"}',
                "tool_calls": [],
                "done_reason": "stop",
                "truncated": False,
                "latency_s": 0.01,
                "usage": "unavailable",
                "settings": {},
            }

    q_path = tmp_path / "q.jsonl"
    g_path = tmp_path / "g.jsonl"
    q_lines = [
        json.dumps(
            {"question_id": f"q{i}", "case_id": "c1", "type": "quantitative", "question": "Q?"}
        )
        for i in (1, 2)
    ]
    g_lines = [
        json.dumps(
            {
                "question_id": f"q{i}",
                "case_id": "c1",
                "type": "quantitative",
                "expected_value": 100.0,
                "expected_unit": "kV",
                "tolerance": 0.1,
                "expected_abstention": False,
                "target_chunk_ids": [],
            }
        )
        for i in (1, 2)
    ]
    q_path.write_text("\n".join(q_lines) + "\n", encoding="utf-8")
    g_path.write_text("\n".join(g_lines) + "\n", encoding="utf-8")

    # 2 questions x 3 modes = 6 rows; budget cap 2 -> 4 rows recorded as budget_exceeded
    rows, _summary = run_benchmark(
        questions_path=q_path,
        gold_path=g_path,
        model=DummyModel(),
        observations=obs,
        manifest=manifest,
        index=None,
        embedder=None,
        max_llm_calls=2,
    )
    assert len(rows) == 6
    unrun = [r for r in rows if r["status"] == "budget_exceeded"]
    assert len(unrun) == 4
