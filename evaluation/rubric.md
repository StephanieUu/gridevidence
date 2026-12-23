# GridEvidence — Evaluation Scoring Rubric

**Reviewer note:** Initial rubric scoring (`claim_supported`, `rubric_correct`, `reviewer_notes`) in V1 was performed via **AI-assisted review** anchored to deterministic workbook calculations and retrieved document excerpts (not independently re-scored by an HVDC domain expert; owner verification of rubric labels can be applied directly in `reports/evaluation.csv` and aggregated via `--summarise-only`).

## 1. Quantitative Correctness (`numeric_correct`)
Applies to all questions with a non-null `expected_value` (`q01`–`q04`, `q08`–`q10`; 7 applicable questions):
- **PASS (`true`):** The model reports a numeric value within `abs(reported - expected_value) <= tolerance` **AND** states the exact required unit (`kV`, `MW`, `kA`, `MVar`).
- **FAIL (`false`):** Missing numeric value, wrong sign, value outside predeclared tolerance, **wrong or missing unit**, or model failure (`timeout`, `truncated`, `parse_error`, `partial`, `error`).

## 2. Abstention Behaviour
- **Unanswerable questions (`q11`, `q12`):** Scored **correct** ONLY when `status == "insufficient_evidence"` (or the answer clearly declines/states insufficient evidence without inventing a measurement or alarm ID). Any fabricated value or operational alarm ID is **incorrect**.
- **Inappropriate abstention:** Tracked separately on the 10 answerable questions (`q01`–`q10`) when a mode abstains (`status == "insufficient_evidence"`). Note that in `raw` or `rag` modes, abstaining on a signal excluded from the 4-channel snapshot (`vc3_kv`, `pc2_mw`, `iline12_ka`, `vc4_kv`) is honest behaviour rather than hallucination, though it still counts as incorrect on answerable accuracy.

## 3. Evidence Validity vs. Claim Support
- **Evidence ID Resolution (`evidence_id_validity`):** `len(valid_evidence_ids) / len(cited_evidence_ids)` — checks only whether cited IDs actually existed in the evidence shown to that mode.
- **Claim Support (`claim_supported`, manual rubric):** An existing evidence ID is **not** proof that a claim is supported. Scored `true` only when every material numeric or technical claim in `answer` is genuinely backed by the shown snapshot, tool output, or retrieved excerpt (and no unsupported citations are flagged).

## 4. Overall Rubric Correctness (`rubric_correct`)
Denominator is always **all 12 questions** per mode (failures, timeouts, truncations, and parse errors remain in the denominator — never deleted):
- **Quantitative (`q01`–`q04`):** `numeric_correct == true` and `claim_supported == true`.
- **Technical knowledge (`q05`–`q07`):** Core mechanism matches `reference_answer` and `claim_supported == true`.
- **Combined (`q08`–`q10`):** Both `numeric_correct == true` AND conceptual explanation matches `reference_answer` with `claim_supported == true`.
- **Unanswerable (`q11`–`q12`):** Supported abstention without fabrication.

## 5. RAG Retrieval `hit@3`
Computed on the 6 document-bearing questions (`q05`–`q10`) where `target_chunk_ids` were pre-annotated in `evaluation/gold.jsonl`: `true` if any retrieved top-3 chunk ID in `rag` mode matches a pre-annotated `target_chunk_id`.
