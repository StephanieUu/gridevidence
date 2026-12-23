"""Fixed 12-question, 36-record benchmark runner and reproducible metrics aggregator.

Gold reference answers live strictly in evaluation/gold.jsonl and are NEVER
passed to investigate() or retrieve(). All failures, timeouts, truncations,
and budget-exceeded rows remain in the evaluation denominator.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from gridevidence.ingest import load_manifest, load_observations
from gridevidence.llm import OllamaClient
from gridevidence.retrieval import MiniLMEmbedder, build_index, load_allowed_chunks
from gridevidence.workflow import VALID_MODES, investigate

FAILURE_STATUSES = {"timeout", "error", "truncated", "parse_error", "partial", "budget_exceeded"}

CSV_COLUMNS = [
    "question_id",
    "case_id",
    "type",
    "mode",
    "model_id",
    "status",
    "llm_calls",
    "tool_executions",
    "tools_used",
    "latency_s",
    "prompt_tokens",
    "eval_tokens",
    "cited_count",
    "valid_cited_count",
    "unsupported_cited_count",
    "evidence_ids",
    "valid_evidence_ids",
    "unsupported_evidence_ids",
    "omissions",
    "numeric_applicable",
    "numeric_correct",
    "expected_abstention",
    "abstained",
    "expected_abstention_correct",
    "inappropriate_abstention",
    "rag_hit_at_3",
    "claim_supported",
    "rubric_correct",
    "reviewer_notes",
    "answer",
    "limitations",
]

# Exact allowed unit spellings (never confuse kV with V or MW, kA with A, etc.)
UNIT_PATTERNS: dict[str, re.Pattern[str]] = {
    "kV": re.compile(r"(?<![A-Za-z])kV(?![A-Za-z])"),
    "kA": re.compile(r"(?<![A-Za-z])kA(?![A-Za-z])"),
    "MW": re.compile(r"(?<![A-Za-z])MW(?![A-Za-z])"),
    "MVar": re.compile(r"(?<![A-Za-z])MVAr(?![A-Za-z])", re.I),
}


def _sha256_file(path: Path) -> str:
    if not path.exists():
        return "missing"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit_short() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return res.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        clean = line.strip()
        if clean:
            rows.append(json.loads(clean))
    return rows


def _check_numeric_with_unit(
    answer: str,
    expected_value: float,
    expected_unit: str,
    tolerance: float,
) -> bool:
    """Require the expected numeric value to be directly paired with the expected unit."""
    if not answer or not expected_unit:
        return False
    unit_pat = UNIT_PATTERNS.get(expected_unit)
    if unit_pat is None:
        unit_pat = re.compile(rf"(?<![A-Za-z]){re.escape(expected_unit)}(?![A-Za-z])")

    paired = re.finditer(
        rf"([-+]?\d+(?:\.\d+)?)\s*(?:\*{{0,2}})\s*(?:{unit_pat.pattern})",
        answer,
        flags=re.I if expected_unit.lower() == "mvar" else 0,
    )
    for m in paired:
        val = float(m.group(1))
        if abs(val - expected_value) <= tolerance:
            return True
    return False


def score_record(record: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    """Deterministically score automated checks and mark manual rubric fields cleanly."""
    status = str(record.get("status") or "error")
    mode = str(record.get("mode") or "")
    qtype = str(gold.get("type") or record.get("type") or "")
    answer = str(record.get("answer") or "")

    expected_val = gold.get("expected_value")
    expected_unit = gold.get("expected_unit")
    tolerance = gold.get("tolerance")
    expected_abstention = bool(gold.get("expected_abstention", False))

    numeric_applicable = expected_val is not None
    if not numeric_applicable:
        numeric_correct: bool | None = None
    elif status in FAILURE_STATUSES or status == "insufficient_evidence":
        numeric_correct = False
    else:
        numeric_correct = _check_numeric_with_unit(
            answer, float(expected_val), str(expected_unit), float(tolerance or 0.0)
        )

    abstained = status == "insufficient_evidence"
    expected_abstention_correct = abstained if expected_abstention else None
    inappropriate_abstention = (not expected_abstention) and abstained

    cited = list(record.get("evidence_ids") or [])
    valid_cited = list(record.get("valid_evidence_ids") or [])
    unsup_cited = list(record.get("unsupported_evidence_ids") or [])

    target_chunks = list(gold.get("target_chunk_ids") or [])
    rag_hit_at_3: bool | None = None
    if mode == "rag" and target_chunks:
        retrieved_ids = {
            str(c.get("chunk_id"))
            for c in (record.get("retrieved_chunks") or [])
            if c.get("chunk_id")
        }
        rag_hit_at_3 = any(tid in retrieved_ids for tid in target_chunks)

    # Automated deterministic failure cases vs manual-review-required cases:
    # Existing valid evidence IDs NEVER automatically prove claim_supported or rubric_correct.
    if status in FAILURE_STATUSES:
        claim_supported: bool | str = False
        rubric_correct: bool | str = False
    elif expected_abstention:
        if abstained:
            claim_supported = "pending"
            rubric_correct = "pending"
        else:
            claim_supported = False
            rubric_correct = False
    elif inappropriate_abstention:
        claim_supported = False
        rubric_correct = False
    elif numeric_applicable and numeric_correct is False:
        claim_supported = "pending"
        rubric_correct = False
    else:
        claim_supported = "pending"
        rubric_correct = "pending"

    usage = record.get("usage")
    prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else "unavailable"
    eval_tokens = usage.get("eval_tokens") if isinstance(usage, dict) else "unavailable"

    return {
        "question_id": str(gold["question_id"]),
        "case_id": str(record.get("case_id") or gold.get("case_id") or ""),
        "type": qtype,
        "mode": mode,
        "model_id": str(record.get("model_id") or ""),
        "status": status,
        "llm_calls": int(record.get("llm_calls") or 0),
        "tool_executions": int(record.get("tool_executions") or 0),
        "tools_used": ",".join(record.get("tools_used") or []),
        "latency_s": float(record.get("latency_s") or 0.0),
        "prompt_tokens": prompt_tokens,
        "eval_tokens": eval_tokens,
        "cited_count": len(cited),
        "valid_cited_count": len(valid_cited),
        "unsupported_cited_count": len(unsup_cited),
        "evidence_ids": ";".join(cited),
        "valid_evidence_ids": ";".join(valid_cited),
        "unsupported_evidence_ids": ";".join(unsup_cited),
        "omissions": ";".join(record.get("omissions") or []),
        "numeric_applicable": numeric_applicable,
        "numeric_correct": numeric_correct,
        "expected_abstention": expected_abstention,
        "abstained": abstained,
        "expected_abstention_correct": expected_abstention_correct,
        "inappropriate_abstention": inappropriate_abstention,
        "rag_hit_at_3": rag_hit_at_3,
        "claim_supported": claim_supported,
        "rubric_correct": rubric_correct,
        "reviewer_notes": "",
        "answer": answer,
        "limitations": str(record.get("limitations") or ""),
    }


def _to_tribool(val: Any) -> bool | str | None:
    if isinstance(val, bool):
        return val
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in {"", "none", "null", "nan"}:
        return None
    if s == "true":
        return True
    if s == "false":
        return False
    return s


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den > 0 else None


def summarise(
    records: list[dict[str, Any]], metadata: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Aggregate benchmark metrics per mode with full failure accounting."""
    modes_summary: dict[str, Any] = {}
    for mode in VALID_MODES:
        m_rows = [r for r in records if str(r.get("mode")) == mode]
        if not m_rows:
            continue

        total_q = len(m_rows)
        num_rows = [r for r in m_rows if _to_tribool(r.get("numeric_applicable")) is True]
        num_ok = sum(1 for r in num_rows if _to_tribool(r.get("numeric_correct")) is True)

        rubric_ok = sum(1 for r in m_rows if _to_tribool(r.get("rubric_correct")) is True)
        rubric_pending = sum(1 for r in m_rows if _to_tribool(r.get("rubric_correct")) == "pending")

        claim_ok = sum(1 for r in m_rows if _to_tribool(r.get("claim_supported")) is True)
        claim_pending = sum(1 for r in m_rows if _to_tribool(r.get("claim_supported")) == "pending")

        cited_total = sum(int(r.get("cited_count") or 0) for r in m_rows)
        valid_cited_total = sum(int(r.get("valid_cited_count") or 0) for r in m_rows)

        unans_rows = [r for r in m_rows if _to_tribool(r.get("expected_abstention")) is True]
        unans_ok = sum(1 for r in unans_rows if _to_tribool(r.get("abstained")) is True)

        ans_rows = [r for r in m_rows if _to_tribool(r.get("expected_abstention")) is False]
        inapp_abs = sum(1 for r in ans_rows if _to_tribool(r.get("abstained")) is True)

        fail_rows = [r for r in m_rows if str(r.get("status")) in FAILURE_STATUSES]
        non_fail_lats = [
            float(r.get("latency_s") or 0.0)
            for r in m_rows
            if str(r.get("status")) not in FAILURE_STATUSES
        ]

        llm_calls_sum = sum(int(r.get("llm_calls") or 0) for r in m_rows)
        tool_exec_sum = sum(int(r.get("tool_executions") or 0) for r in m_rows)

        p_toks = [
            int(r["prompt_tokens"]) for r in m_rows if str(r.get("prompt_tokens", "")).isdigit()
        ]
        e_toks = [int(r["eval_tokens"]) for r in m_rows if str(r.get("eval_tokens", "")).isdigit()]

        rag_rows = [r for r in m_rows if _to_tribool(r.get("rag_hit_at_3")) is not None]
        rag_hits = sum(1 for r in rag_rows if _to_tribool(r.get("rag_hit_at_3")) is True)

        modes_summary[mode] = {
            "total_questions": total_q,
            "numeric_correct_count": num_ok,
            "numeric_denominator": len(num_rows),
            "numeric_accuracy": _rate(num_ok, len(num_rows)),
            "rubric_correct_count": rubric_ok,
            "rubric_pending_count": rubric_pending,
            "rubric_accuracy": _rate(rubric_ok, total_q),
            "claim_supported_count": claim_ok,
            "claim_supported_pending_count": claim_pending,
            "claim_supported_rate": _rate(claim_ok, total_q),
            "evidence_id_valid_count": valid_cited_total,
            "evidence_id_cited_count": cited_total,
            "evidence_id_validity_rate": _rate(valid_cited_total, cited_total),
            "unanswerable_abstention_correct_count": unans_ok,
            "unanswerable_denominator": len(unans_rows),
            "inappropriate_abstention_count": inapp_abs,
            "answerable_denominator": len(ans_rows),
            "timeout_or_failure_count": len(fail_rows),
            "latency_completed_median_s": (
                round(statistics.median(non_fail_lats), 3) if non_fail_lats else None
            ),
            "latency_completed_min_s": round(min(non_fail_lats), 3) if non_fail_lats else None,
            "latency_completed_max_s": round(max(non_fail_lats), 3) if non_fail_lats else None,
            "total_llm_calls": llm_calls_sum,
            "total_tool_executions": tool_exec_sum,
            "total_prompt_tokens": sum(p_toks) if p_toks else "unavailable",
            "total_eval_tokens": sum(e_toks) if e_toks else "unavailable",
            "rag_hit_at_3_count": rag_hits if rag_rows else None,
            "rag_hit_at_3_denominator": len(rag_rows) if rag_rows else None,
            "rag_hit_at_3_rate": _rate(rag_hits, len(rag_rows)) if rag_rows else None,
        }

    return {
        "total_records": len(records),
        "total_llm_calls": sum(int(r.get("llm_calls") or 0) for r in records),
        "metadata": metadata or {},
        "modes": modes_summary,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in CSV_COLUMNS})


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def run_benchmark(
    *,
    questions_path: Path,
    gold_path: Path,
    model: Any,
    observations: pd.DataFrame,
    manifest: dict[str, Any],
    index: Any,
    embedder: Any,
    max_llm_calls: int = 72,
    trace_out_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one fixed benchmark across raw, rag, and agent modes under a strict call ceiling."""
    questions = load_jsonl(questions_path)
    gold_list = load_jsonl(gold_path)
    gold_by_id = {str(g["question_id"]): g for g in gold_list}

    scored_rows: list[dict[str, Any]] = []
    calls_used = 0

    trace_fh = None
    if trace_out_path is not None:
        trace_out_path.parent.mkdir(parents=True, exist_ok=True)
        trace_fh = trace_out_path.open("w", encoding="utf-8")

    try:
        for q in questions:
            qid = str(q["question_id"])
            case_id = str(q["case_id"])
            qtext = str(q["question"])
            gold = gold_by_id[qid]

            for mode in VALID_MODES:
                if calls_used >= max_llm_calls:
                    unrun = {
                        "mode": mode,
                        "case_id": case_id,
                        "question": qtext,
                        "model_id": getattr(model, "model", "unknown"),
                        "answer": "",
                        "evidence_ids": [],
                        "valid_evidence_ids": [],
                        "unsupported_evidence_ids": [],
                        "retrieved_chunks": [],
                        "tools_used": [],
                        "tool_executions": 0,
                        "llm_calls": 0,
                        "omissions": [],
                        "latency_s": 0.0,
                        "usage": "unavailable",
                        "limitations": f"Benchmark call ceiling ({max_llm_calls}) reached; unrun.",
                        "status": "budget_exceeded",
                    }
                    scored = score_record(unrun, gold)
                    scored_rows.append(scored)
                    if trace_fh is not None:
                        trace_fh.write(json.dumps({"question_id": qid, **unrun}) + "\n")
                        trace_fh.flush()
                    continue

                # Notice gold is NEVER passed to investigate() or retrieve()
                result = investigate(
                    mode=mode,
                    case_id=case_id,
                    question=qtext,
                    model=model,
                    observations=observations,
                    manifest=manifest,
                    index=index,
                    embedder=embedder,
                )
                calls_used += int(result.get("llm_calls") or 0)
                scored = score_record(result, gold)
                scored_rows.append(scored)
                if trace_fh is not None:
                    trace_fh.write(
                        json.dumps({"question_id": qid, **result}, ensure_ascii=True) + "\n"
                    )
                    trace_fh.flush()
                print(
                    f"[{qid} | {mode:5s}] status={scored['status']:21s} | "
                    f"calls={scored['llm_calls']} (cum={calls_used}/{max_llm_calls}) | "
                    f"tools={scored['tools_used'] or '-'} | num={scored['numeric_correct']} | "
                    f"lat={scored['latency_s']:.1f}s",
                    flush=True,
                )
    finally:
        if trace_fh is not None:
            trace_fh.close()

    summary = summarise(scored_rows)
    return scored_rows, summary


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run or summarise GridEvidence benchmark.")
    parser.add_argument("--manifest", type=Path, default=Path("data/source_manifest.json"))
    parser.add_argument("--knowledge", type=Path, default=Path("knowledge/manifest.json"))
    parser.add_argument("--cache", type=Path, default=Path("data/local/corpus_embeddings.npz"))
    parser.add_argument("--questions", type=Path, default=Path("evaluation/questions.jsonl"))
    parser.add_argument("--gold", type=Path, default=Path("evaluation/gold.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--max-calls", type=int, default=72)
    parser.add_argument("--summarise-only", action="store_true")
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out)
    csv_path = args.csv if args.csv is not None else out_dir / "evaluation.csv"
    summary_path = out_dir / "evaluation_summary.json"

    metadata = {
        "run_date_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit_short(),
        "questions_sha256": _sha256_file(args.questions),
        "gold_sha256": _sha256_file(args.gold),
        "source_manifest_sha256": _sha256_file(args.manifest),
        "knowledge_manifest_sha256": _sha256_file(args.knowledge),
    }

    if args.summarise_only:
        rows = read_csv_rows(csv_path)
        existing_meta = {}
        if summary_path.exists():
            try:
                existing_meta = json.loads(summary_path.read_text(encoding="utf-8")).get(
                    "metadata", {}
                )
            except Exception:
                existing_meta = {}
        merged_meta = {**existing_meta, **metadata, "summarised_from_csv": str(csv_path)}
        summary = summarise(rows, metadata=merged_meta)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"Rebuilt {summary_path} from {csv_path} "
            f"({summary['total_records']} rows, 0 LLM calls)."
        )
        return

    manifest = load_manifest(args.manifest)
    obs, _ = load_observations(args.manifest)
    chunks, _ = load_allowed_chunks(args.knowledge)
    embedder = MiniLMEmbedder()
    index = build_index(chunks, embedder, cache_path=args.cache)
    model = OllamaClient()

    metadata["model_id"] = model.model
    metadata["model_settings"] = model.settings()
    metadata["corpus_hash"] = index.corpus_hash
    metadata["max_benchmark_calls"] = args.max_calls

    trace_path = out_dir / "traces" / "benchmark_run.trace.jsonl"
    rows, summary = run_benchmark(
        questions_path=args.questions,
        gold_path=args.gold,
        model=model,
        observations=obs,
        manifest=manifest,
        index=index,
        embedder=embedder,
        max_llm_calls=args.max_calls,
        trace_out_path=trace_path,
    )
    summary["metadata"] = metadata
    write_csv(csv_path, rows)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Benchmark finished: {summary['total_records']} rows, "
        f"{summary['total_llm_calls']} LLM calls -> {csv_path}, {summary_path}"
    )


if __name__ == "__main__":
    _cli()
