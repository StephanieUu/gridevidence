# GridEvidence — Comparative Evaluation Report (V1)

**Date:** 2026-12-23  
**Model (Frozen):** `qwen3:4b-instruct-2507-q4_K_M` (digest `0edcdef34593`, 4.0B `Q4_K_M`, Apache 2.0, local Ollama `v0.40.25`)  
**Execution Hardware:** Windows 11 Pro, Intel Core i7-14650HX, **100% CPU (`num_gpu=0`)**, `num_ctx=4096`, `num_predict=512`, `temperature=0.0`, `timeout_s=120`  
**Paid API Cost:** **0 SEK** (100% localhost `127.0.0.1:11434`; zero cloud or paid endpoints)

---

## 1. Research Question & Experimental Design

**Research question:** For a fixed set of 12 public HVDC power-system investigation questions, how do **Raw-data prompting (`raw`)**, **Document-grounded RAG (`rag`)**, and **Tool-using Agentic AI (`agent`)** differ in numerical accuracy, evidence traceability, abstention behaviour, failure modes, and CPU-local latency?

**Workflow comparison boundary:** All three modes share the exact same frozen model, deterministic `temperature=0`, `num_ctx=4096`, `num_predict=512`, output JSON schema, safe public case metadata, and frozen 4-channel × 32-sample raw numeric snapshot (`vc1_kv`, `ic1_ka`, `pc1_mw`, `qc1_mvar`). Because `rag` adds top-3 document retrieval and `agent` adds conditional read-only tools (`retrieve_docs`, `get_case_context`, `analyse_signal`), this is a **workflow comparison**, not an isolated algorithm test under identical input information.

### Frozen Benchmark & Provenance Hashes
- **Primary dataset:** University of Strathclyde (2021), CC BY 4.0 (DOI `10.15129/856d4919-396e-4dcc-9841-f5ffb778b164`), published EMT simulation data (**not** operational HVDC or proprietary TFR/BGS records). Two documented cases (`case_fig11_f1_transient`, `case_fig12_f2_transient`), `77,280` normalised observations, `merge_asof` alignment tolerance `0.0001 s` strictly within identical `(case_id, clock_id)`.
- **Technical knowledge corpus:** 96 verified chunks (`corpus_hash`: `932f31bce627f5e5...`) across `sakib_2022_mmc_review` (60 chunks, CC BY 4.0), `pnnl_35159_hvdc_controls` (16 chunks, PDF pp. 9–14 & 33–35), and `psaras_2020_companion_defs` (20 chunks, Pages 1–4 & 6 with paragraph-level leakage filtering — 0 leakage hits).
- **Benchmark manifest SHA-256 hashes (frozen before inference; gold never passed to inference):**
  - `evaluation/questions.jsonl`: `dc88232e2e01a97049e1334012b7743ef9d1627adca159fd16983d4b91fda5ea`
  - `evaluation/gold.jsonl`: `51577260c07c913b00477438a93bfb2b49e586ec26ee048fe80da172facea63f`
  - `data/source_manifest.json`: `3286dfde1b35165248c38fa5b969b49f7540bad034d3e7553a8dc72adfb644bc`
  - `knowledge/manifest.json`: `92fb503bdacdae77428be1e456945266ad705380aaf5964b3e0c2bd3ce3b54a2`
  - Benchmark code commit: `6bd0c52` *(historical provenance hash from the original private development repository prior to public-release export)*; summary rebuilt via `--summarise-only` into `reports/evaluation_summary.json`.
  - **Offline re-scoring verification (0 additional LLM calls):** After tightening `_check_numeric_with_unit` in `gridevidence/evaluate.py` to require direct value+unit pairing (rejecting unassociated cross-unit matches such as `"6 kA"` + `"10 MW"` for expected `"10 kA"`), all 36 saved answers in `reports/evaluation.csv` were re-scored offline with **zero changes to any metric** (`numeric_correct` diffs: `0/36`).
- **Question split (12 questions × 3 modes = 36 records, single run, no retries):** 4 quantitative (`q01`–`q04`), 3 technical knowledge (`q05`–`q07`), 3 combined numeric+document (`q08`–`q10`), 2 unanswerable/insufficient evidence (`q11`–`q12`). Fault-type classification questions were intentionally avoided so case identifiers cannot leak gold labels.

---

## 2. Measured Comparative Results (36 / 36 Records, 0 Unrun)

All failures, inappropriate abstentions, citation-format mismatches, and context-budget stops remain in the denominator.

| Metric | Mode A: `raw` | Mode B: `rag` | Mode C: `agent` |
|---|---:|---:|---:|
| **Quantitative Accuracy** *(exact value + unit within tolerance)* | `0 / 7` (`0.0%`) | `0 / 7` (`0.0%`) | **`5 / 7` (`71.4%`)** |
| **Overall Rubric Correctness** *(all 12 questions)* | `2 / 12` (`16.7%`) | `4 / 12` (`33.3%`) | **`8 / 12` (`66.7%`)** |
| **Manual Claim Support** *(all material claims backed, no flagged IDs)* | `1 / 12` (`8.3%`) | `4 / 12` (`33.3%`) | **`8 / 12` (`66.7%`)** |
| **Evidence ID Validity** *(resolved IDs / total cited IDs)* | `1 / 4` (`25.0%`) | `4 / 8` (`50.0%`) | **`12 / 12` (`100.0%`)** |
| **Unanswerable Abstention** *(`q11`, `q12`)* | `2 / 2` (`100%`) | `2 / 2` (`100%`) | `2 / 2` (`100%`) |
| **Inappropriate Abstention** *(`q01`–`q10` answerable)* | `9 / 10` | `5 / 10` | `1 / 10` (`q07`) |
| **Execution / Context-Budget Failures** *(`status=partial`)* | `0 / 12` | `0 / 12` | `2 / 12` (`q09`, `q10`) |
| **RAG Retrieval `hit@3`** *(pre-annotated `q05`–`q10`)* | N/A | `4 / 6` (`66.7%`) | N/A |
| **Latency — Completed Runs (Median [Min–Max])** | **`8.14 s`** `[4.84–25.05]` | `22.84 s` `[13.73–31.33]` | `31.16 s` `[7.88–53.09]` |
| **Total Benchmark LLM Calls / Tool Executions** | `12` / `0` | `12` / `0` | `25` / `19` |
| **Total Measured Tokens (Prompt / Eval)** | `23,309` / `1,377` | `33,778` / `1,801` | `73,566` / `2,479` |

---

## 3. Per-Category Findings & Honest Failure Analysis

### Quantitative Questions (`q01`–`q04`)
- `raw` and `rag` scored `0/4`, honestly abstaining (`insufficient_evidence`) on all four because `vc3_kv`, `pc2_mw`, `iline12_ka`, and `vc4_kv` lie outside the frozen 4-channel snapshot — zero fabricated numbers.
- `agent` scored **`4/4`** (`q01`: `-60.8935 kV`, `q02`: `931.0248 MW`, `q03`: `10.589 kA`, `q04`: `314.79 kV` vs `314.7905 kV`), natively invoking `get_case_context` + `analyse_signal` and citing exact `calc:` evidence IDs tied to 1-based Excel row ranges.

### Technical Knowledge Questions (`q05`–`q07`)
- `raw` abstained cleanly on all `3/3` (no documentation supplied).
- `rag` retrieved relevant passages (`hit@3 = 3/3` on `q05`–`q07`) and answered `q05` and `q06` cleanly (`2/3` rubric correct). On **`q07`**, `rag` produced a substantively accurate MTDC answer from `pnnl_35159_hvdc_controls`, **but omitted the `doc:` prefix** on all 3 cited IDs (`pnnl_35159_hvdc_controls:p10:c02` instead of `doc:pnnl_35159_hvdc_controls:p10:c02`), causing strict citation validation to flag them and score `claim_supported = False`, `rubric_correct = False`.
- `agent` answered `q05` and `q06` cleanly via `retrieve_docs` (`2/3`), **but failed on `q07`** by abstaining without calling `retrieve_docs`. This illustrates a genuine agent trade-off: unconditional RAG guarantees retrieval on pure documentation queries, whereas a small 4B agent can occasionally under-trigger retrieval.

### Combined Numeric + Document Questions (`q08`–`q10`) — Where `num_ctx=4096` Constrains Local Agents
- **`q08` (`vc1_kv` min in `[0.08, 0.15] s` + DC vs AC protection):** Both `raw` and `rag` tried to answer from the coarse 32-sample snapshot and reported `639.017 kV` at `t = 0.09 s`, **missing the actual `-90.6214 kV` transient trough at `t = 0.112 s`**. By contrast, `agent` called `get_case_context`, `analyse_signal`, and `retrieve_docs` to find exact **`-90.6214 kV`** (`numeric_correct = True`). However, because the 4,096-token context guard dropped all 3 retrieved chunks after the two earlier tool calls, `agent`'s conceptual explanation lacked cited document backing (honestly disclosed by the model in `limitations`), so it was strictly scored `claim_supported = False`, `rubric_correct = False`.
- **`q09` & `q10`:** On `q10`, `rag` estimated `100.48 MVar` from coarse snapshot samples (error `0.96 MVar` vs true full-series mean `99.5169 MVar`, exceeding `±0.5 MVar`). On both `q09` and `q10`, `agent` invoked multi-tool chains (`get_case_context`, `analyse_signal`, and `retrieve_docs`) whose combined message history exceeded the `num_ctx=4096` safety budget before the final synthesis turn, triggering honest **`status = partial`** stops (`2/12` agent failures).
- **Key engineering takeaway:** Tool calling dramatically improves exact numerical accuracy (`5/7` vs `0/7`) and citation precision (`12/12` vs `1/4` and `4/8`), **but** under a tight `4,096`-token CPU context window, multi-step combined queries frequently hit context-budget ceilings — motivating larger context windows (e.g., `8192+` on higher-RAM CPU or on-prem GPU/HPC; see `reports/deployment_tradeoffs.md`) or skipping redundant `get_case_context` calls when case metadata is already present.

### Unanswerable Questions (`q11`–`q12`)
- All three modes abstained cleanly on **`2/2`** out-of-window (`[0.85, 0.95] s`) and out-of-scope (substation temperature / SCADA alarm ID) questions with zero fabricated data. On `q11`, `raw` emitted a bare `case_fig11_f1_transient` citation ID instead of `ctx:case_fig11_f1_transient` (flagged as citation formatting mismatch).

### Verified Non-Hardcoded Agent Execution Paths
Across the 12 benchmark questions, the frozen `qwen3:4b-instruct-2507-q4_K_M` model selected **5 distinct execution paths (4 tool-using paths plus the 0-tool / no-tool path `[]`)**: `['get_case_context', 'analyse_signal']` (5×), `['retrieve_docs']` (2×), `['get_case_context', 'analyse_signal', 'retrieve_docs']` (2×), `['get_case_context']` (1×), and `[]` (no-tool path, 2×: `q07` and `q12`).

---

## 4. Cumulative LLM Call Budget Reconciliation (0 SEK Paid Spend)

| Phase | Model | Calls Used | Ceiling | Trace / Evidence |
|---|---|---:|---:|---|
| Gate 0 Preflight (3 initial + 2 approved Option A) | `qwen3:4b` (`359d7dd4bcda`) | 5 | 5 | `reports/preflight.md` |
| Task 4 Historical Smoke (9/9 truncated at 512 inside `<think>`) | `qwen3:4b` (`359d7dd4bcda`) | 9 | 9 | `reports/traces/task4_smoke.trace.jsonl` *(gitignored)* |
| Task 4 Fresh Smoke (stopped early once Core PoC Gate passed) | `qwen3:4b-instruct-2507-q4_K_M` | 16 | 18 | `reports/traces/task4_smoke_qwen3_2507.trace.jsonl` *(gitignored)* |
| Task 6 Fixed Benchmark (12 questions × 3 modes = 36 records) | `qwen3:4b-instruct-2507-q4_K_M` | **49** | 72 | `reports/evaluation.csv`, `reports/traces/benchmark_run.trace.jsonl` *(gitignored)* |
| **Total Counted Against 104-Call Ceiling** | — | **79** | **104** | **25 calls under ceiling; 0 SEK paid spend** |
| *Separate Manual UI Demo Session (Task 5)* | `qwen3:4b-instruct-2507-q4_K_M` | *2* | *Separate* | `reports/demo/02_agent_evidence.png`, `data/local/investigations.db` |

---

## 5. Limitations & Scientific Caveats

1. **Small sample & shared experiments:** Only 12 questions across 2 EMT simulation runs (not 12 independent physical HVDC fault events). Results are descriptive PoC evidence; no statistical significance or cross-industry generalisation is claimed.
2. **Research simulation data only:** Strathclyde workbooks are academic figure series, not operational utility HVDC records, proprietary TFR/BGS logs, or real protection alarms.
3. **Reviewer boundary:** Rubric scoring (`claim_supported`, `rubric_correct`) was conducted via **AI-assisted review** cross-checked deterministically against source workbooks and cited passages — not by an independent HVDC domain expert (and not yet independently re-scored line-by-line by the project owner).
4. **Local 4B / `num_ctx=4096` trade-offs:** Observed context-budget stops on multi-tool combined queries (`q09`, `q10`) and occasional `doc:` prefix formatting slips (`q07` RAG) highlight practical limits of small 4-bit local models.
