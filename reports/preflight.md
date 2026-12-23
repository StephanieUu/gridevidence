# GridEvidence — Gate 0 Preflight Report

**Date:** 2026-12-23  
**Gate 0 Status:** **APPROVED (GO) & FROZEN — Proceeding sequentially to Task 1 with owner safeguards**  
**Paid API spend:** 0 SEK (100% local; zero paid endpoints, cloud services, or external uploads)

---

## 1. Environment, Actual Disk Storage & RAM Measurements (PASS)

| Component | Observed Value | Notes |
|---|---|---|
| OS / Shell | Windows 11 Pro 10.0.26300 (64-bit), PowerShell 5.1 | Matches target Windows 11 / PowerShell constraint |
| CPU | Intel Core i7-14650HX (16 cores / 24 logical threads) | Verified CPU-local LLM inference at ~13–15 tok/s |
| GPU (present, not required) | NVIDIA GeForce RTX 5060 Laptop GPU + Intel UHD Graphics | Default Ollama CUDA offload timed out on first-run warmup (see §4); CPU-only (`num_gpu=0`) verified |
| RAM | 31.71 GB total (11.86 GB free idle; 7.57 GB free loaded) | CPU-only `llama-server.exe` resident RAM = **3,087–3,231 MB** (`3.2 GB` in `ollama ps`) + `ollama.exe` ~70 MB + `ollama app.exe` ~48 MB ≈ **3.20–3.35 GB total** |
| Python 3.11 `.venv` | CPython `3.11.16`, `torch==2.16.0+cpu` (`CUDA available: False`) | 66 pinned packages locked in `requirements-lock.txt` (no local paths) |
| Ollama & Model | Ollama `v0.40.25` (MIT), `qwen3:4b` (digest `359d7dd4bcda`, 4.0B `Q4_K_M`, Apache 2.0) | Bound locally on `127.0.0.1:11434` |

### Revised Actual Disk Usage (Measured — Replaces Initial ~4.5 GB Estimate)

Ollama's official Windows documentation notes ≥4 GB for the binary installation alone; actual measured disk usage confirms this:

| Asset / Directory | Measured Size (GiB) | Measured Size (MiB) | Notes |
|---|---:|---:|---|
| Ollama Windows binary install (`%LOCALAPPDATA%\Programs\Ollama`) | **3.714 GiB** | 3,803.3 MiB | ~3.99 GB decimal (matches ≥4 GB docs requirement) |
| Ollama model store (`%USERPROFILE%\.ollama`, `qwen3:4b`) | **2.326 GiB** | 2,381.6 MiB | ~2.50 GB decimal (`Q4_K_M`) |
| Python 3.11 CPU-only `.venv` | **1.240 GiB** | 1,270.1 MiB | CPU PyTorch (`125.9 MiB` wheel) + pandas/Streamlit/Plotly/sklearn/ST/PyMuPDF/pytest/Ruff |
| Primary Strathclyde XLSX files (`data/raw/`) | **0.002 GiB** | 2.1 MiB | 6 CC BY 4.0 workbooks (gitignored) |
| Technical references (`knowledge/local/`) | **0.010 GiB** | 10.4 MiB | 1 HTML + 2 PDFs (gitignored) |
| **Measured Total (so far)** | **7.293 GiB** | **7,467.5 MiB** | ~7.83 GB decimal (~75.9+ GB free on `C:`). *Additional ~90 MB will be cached when `all-MiniLM-L6-v2` loads in Task 3.* |

---

## 2. Primary Research Dataset Profile & Proposed Mappings (PASS)

**Source:** University of Strathclyde (2021), *Data for: "DC Fault Management Strategy for Continuous Operation of HVDC Grids based on Customized Hybrid MMC"*, DOI `10.15129/856d4919-396e-4dcc-9841-f5ffb778b164`, **CC-BY-4.0**. Published EMT simulation/research figure series (**not** operational HVDC or proprietary TFR/BGS data).

### All 6 Downloaded Workbooks (Hashed & Inspected)

| File | Bytes | SHA-256 (prefix) | Sheets | Time Grid & Header | V1 Status |
|---|---:|---|---|---|---|
| `Figure_11.xlsx` | 905,807 | `8b4d95e09e4b...` | 8 | Header row 2 (`Time [s]`, `0–0.7 s`, `dt = 0.0004 s`, 1751 rows; arm sheets shifted `+0.00002 s`); col A empty | **Selected (`case_fig11_f1_transient`)** — 5 clean sheets (19 signals) |
| `Figure_12.xlsx` | 673,663 | `0a003706b2dd...` | 8 | Header row 2 (`Time [s]`, `0–0.8 s`, `dt = 0.0004 s`, 2001 rows; V/Cable/Q sheets shifted `+0.00002 s`, 2000 rows to `0.79962 s`); col A empty | **Selected (`case_fig12_f2_transient`)** — 6 clean sheets (22 signals) |
| `Figure_4.xlsx` | 113,978 | `02995346840c...` | 2 | Header row 1 (`0.095–0.125 s`, 1501 rows), FB-SM ratio sweep `R = 0–35%` | Profiled; excluded from V1 two-case scope |
| `Figure_7.xlsx` | 10,927 | `33381d0ec820...` | 1 | Parametric summary table (`tbr [ms]` vs `R%` across `LDC`), **not a time series** | Excluded (non-time-series) |
| `Figure_8.xlsx` | 293,175 | `34f31a862b17...` | 6 | Header row 1 (`0–0.3 s` / `0–0.6 s`, `dt = 0.0004 s`), Cases A/B/C for F1 (`tbr = 10 ms`) | Profiled; excluded from V1 two-case scope |
| `Figure_9.xlsx` | 239,382 | `7848f7e7a7f7...` | 1 | Header row 1 (`0.08004–0.2 s`, 5999 rows), Phase A arm current Cases A/B/C | Profiled; excluded from V1 two-case scope |

### Verified Cases, Clocks, Alignment & Source Quirks (in `data/source_manifest.json`)

- **Two distinct, scientifically documented cases** (neutral descriptions in metadata; gold fault labels kept strictly separate in `evaluation/gold.jsonl`):
  1. `case_fig11_f1_transient` (`clock_id: fig11_sim_clock`, `0.0–0.7 s`, `dt = 0.4 ms`, 19 signals: `vc1..4_kv`, `ic1..4_ka`, `pc1..4_mw`, `qc1..4_mvar`, `iarm_c1_a/b/c_ka`).
  2. `case_fig12_f2_transient` (`clock_id: fig12_sim_clock`, `0.0–0.8 s`, `dt = 0.4 ms`, 22 signals: `vc1..4_kv`, `ic1..4_ka`, `iline12..14_ka`, `pc1..4_mw`, `qc1..4_mvar`, `iarm_c1_a/b/c_ka`).
- **Time-alignment feasibility & justification for `tolerance_s = 0.0001 s`:**
  - All selected sheets in both cases have zero missing timestamps, zero duplicates, and an exact uniform sampling interval of **`dt = 0.0004 s` (2.5 kHz)**.
  - Within the *same* EMT simulation run, certain exported sheets sit on a constant **`+0.00002 s` (20 μs)** shifted time grid (`Figure_11` `'C1- Arm currents'`; `Figure_12` `'Converter Voltages'`, `'Cable currents'`, `'Reactive Power'`), and in `Figure_12` those shifted sheets end one sample early at `0.79962 s` vs `0.8000 s`.
  - Choosing **`tolerance_s = 0.0001 s` (0.1 ms = 25% of `dt`)** satisfies two explicit bounds:
    1. **Lower bound:** `0.0001 s` is `5×` the observed `0.00002 s` offset, cleanly matching same-run offset timestamps and absorbing IEEE-754 floating-point representation jitter.
    2. **Upper bound:** `0.0001 s` is strictly less than **`0.5 × dt = 0.0002 s`**, guaranteeing that no reference timestamp can ambiguously match two adjacent samples or bridge across a missing sample gap.
  - **Explicit reference time grids (owner safeguard):**
    - `case_fig11_f1_transient`: `fig11_voltages` (`Figure_11.xlsx` / `'Voltages'`, `0.0–0.7 s`, 1751 samples).
    - `case_fig12_f2_transient`: `fig12_converter_currents` (`Figure_12.xlsx` / `'Converter Currents'`, `0.0–0.8 s`, 2001 samples).
  - Alignment runs via nearest-neighbour `merge_asof` **strictly within identical `(case_id, clock_id)`**, preserves original timestamps, `delta_s`, and 1-based `source_row`, performs **no interpolation**, and leaves unmatched boundary rows (such as `t = 0.8000 s` in `Figure_12`) explicitly `null`. Cross-case (`fig11_sim_clock` vs `fig12_sim_clock`) joins are forbidden.
- **Ambiguous sheets explicitly excluded (never guessed):**
  - `Figure_11.xlsx` `'C3 - Chainlink Voltages'` (row-1 banner says `Converter 1` while sheet says `C3`, plus side-by-side duplicate `Time [s]`).
  - `Figure_12.xlsx` `'Cable voltages'` (repeats `positive pole` banner above negative-pole `Un12..14` columns).
  - `Figure_12.xlsx` `'C3-Transformer secondary voltag'` (sheet says `C3`, row-1 banner says `C1`).
- **Frozen Raw/RAG/Agent snapshot policy (Section 5):** 4 channels (`vc1_kv`, `ic1_ka`, `pc1_mw`, `qc1_mvar`) × 32 uniformly sampled original observations (including first & last timestamp) per case; 16,000-char serialized context cap per call.

---

## 3. Technical Knowledge Corpus & Leakage Audit (PASS)

All three references were downloaded to gitignored `knowledge/local/`, hashed, and audited in `knowledge/manifest.json`:

| `doc_id` | Source & Licence | Size / SHA-256 (prefix) | Allowed Scope & Leakage Exclusions |
|---|---|---|---|
| `sakib_2022_mmc_review` | Sakib et al. (2022), *Energies* 15(11):4176, **CC-BY-4.0** | 1.02 MB / `ce9b13a64ed1...` | Sections 1–8 (MMC architecture, HB/FB/hybrid SMs, DC fault blocking & ride-through). Independent review — zero leakage. |
| `pnnl_35159_hvdc_controls` | Nguyen et al. (2023), PNNL-35159 / U.S. DOE (`10.2172/2345042`; Page 2 U.S. Gov disclaimer verified; PDF gitignored) | 6.74 MB / `825305036725...` | **PDF pages 9–14 & 33–35 ONLY** (Sections 1.0, 2.0 MMC/substation/converter controls, 5.0 MTDC challenges, 6.0). Excludes boilerplate (pp. 1–8), OCR-noisy plot pages (pp. 15–32), and bibliography (pp. 36–38). Independent — zero leakage. |
| `psaras_2020_companion_defs` | Psaras et al. (2020), *IEEE JESTPE* AAM via Strathprints 75026 (PDF/text gitignored) | 3.14 MB / `15509c053fa9...` | **Pages 1–4 & 6 ONLY** (Sections I–III & IV-A/B/C topology, Table I nominal ratings, conceptual FMS — excluding Abstract). **STRICTLY EXCLUDE Abstract, Page 5 (Fig. 4 results) and Pages 7–13 (Section V results, Tables II–IV, Figs. 7–12 captions/outcomes, Sections VI–VIII).** |

### Justification for Document-Leakage Exclusions

1. **Companion study (`psaras_2020_companion_defs`):** Because `Figure_11.xlsx` and `Figure_12.xlsx` are the published plot data from Psaras et al. (2020), indexing the paper's Abstract, Page 5 (Fig. 4 cable current & capacitor voltage values), or Pages 7–13 (Section V performance evaluation, Tables II–IV, and Figures 7–12 captions and waveform interpretations) would place exact fault classifications (P2P at F1 vs P2G at F2), peak/recovery numbers, and narrative answers directly inside RAG snippets. Task 3 enforces **both page-level exclusions** (**Pages 1–4 and Page 6 only**) **and paragraph-level filtering** (stripping Abstract, dataset-specific experimental outcomes, waveform interpretations, and fault-case labels) so only legitimate technical definitions and general CH-MMC/HVDC engineering concepts enter the index. Evaluation questions also avoid testing fault-type classification wherever case IDs or metadata could hint at the label.
2. **Independent external references (`sakib_2022_mmc_review`, `pnnl_35159_hvdc_controls`):** Neither document analyses the Strathclyde dataset, so neither can leak dataset-specific numeric values or gold fault labels. Boilerplate, references, and OCR-noisy plot pages (PNNL PDF pp. 15–32) are excluded solely to preserve clean retrieval quality.
3. **Evaluation separation:** `evaluation/questions.jsonl`, `evaluation/gold.jsonl`, and `evaluation/rubric.md` live outside `knowledge/` and are explicitly blocked from indexing (unit-tested in Task 3 and Task 6).

### Planned 12-Question Benchmark Structure (Frozen Before Task 6)

- **4 quantitative** (exact window min/max/mean/RMS/peak-to-peak on `case_fig11_f1_transient` and `case_fig12_f2_transient`, including signals both inside and outside the 4-channel snapshot, e.g., `iline12_ka`, `vc3_kv`, `iarm_c1_a_ka`).
- **3 technical knowledge** (MMC HB vs FB submodule DC fault blocking, CH-MMC design rationale, multi-terminal HVDC control challenges — grounded strictly in allowed corpus).
- **3 combined numeric + document** (connecting observed converter voltage/power/current behavior in `case_fig11` / `case_fig12` windows with documented MMC/FMS concepts without leaking gold paper labels).
- **2 unanswerable / insufficient evidence** (e.g., asking for an unavailable signal/time window outside `[0, 0.7 s]` or asking for proprietary operational breaker telemetry not present in the research simulation).
- **Independence caveat:** Questions share the two documented EMT simulation cases (`case_fig11_f1_transient` and `case_fig12_f2_transient`); no claim of 12 independent physical fault events.

---

## 4. Local Model Smoke Test Results (PASS — 5 Calls Total: 3 Initial + 2 Owner-Approved Option A Calls)

Tested `qwen3:4b` (digest `359d7dd4bcda`, `temperature=0`, `num_predict=512`, `timeout=120s`) against local Ollama `v0.40.25` (`http://127.0.0.1:11434/api/chat`) with the 3 whitelisted read-only tool schemas (`retrieve_docs`, `get_case_context`, `analyse_signal`):

| Smoke Call | Config & Device | Result | Latency | Tokens (prompt / eval) | `done_reason` & Observed Behavior |
|---|---|---|---:|---|---|
| **Call 1** *(initial)* | Default Ollama (`37/37` GPU layers on RTX 5060, `CUDA0=2376 MiB`), `think=false` | **TIMEOUT (120s)** | 120.0 s | — | `server.log` confirmed hang in first-run CUDA warmup on RTX 5060. Led to freezing CPU-only `num_gpu=0`. |
| **Call 2** *(initial)* | CPU-only (`num_gpu=0`, `num_ctx=4096`), `think=false` | **Truncated (no `tool_calls`)** | 33.78 s (`load=2.60s`) | 406 / 512 | `100% CPU`, `3.2 GB` RAM. Exhausted 512 tokens inside `<think>` right at `</think>` before emitting `<tool_call>`. |
| **Call 3** *(initial)* | CPU-only (`num_gpu=0`, `num_ctx=4096`), `think=false` | **Truncated** | 38.83 s (`load=0.006s`) | 1140 / 512 | `100% CPU`, `3.2 GB` RAM. Exhausted 512 tokens thinking before finishing response. |
| **Call 4** *(approved Option A)* | CPU-only (`num_gpu=0`, `num_ctx=4096`), `think=false` + `/no_think` | **PASS — Native `tool_calls` emitted** | **30.333 s** (`load=2.337s`) | **415 / 411** | `done_reason=stop`, `100% CPU`, `llama-server` 3,087.1 MB (`3.2 GB` in `ollama ps`). Emitted valid native structured call: `analyse_signal(case_id="case_fig11_f1_transient", signal_id="vc1_kv", start_s=0.08, end_s=0.15)` (`id: call_bhuy5th3`). |
| **Call 5** *(approved Option A)* | CPU-only (`num_gpu=0`, `num_ctx=4096`), `think=false` + `/no_think`, real `Figure_11.xlsx` tool output returned (`role="tool"`) | **PASS — Grounded follow-up** | **36.038 s** (`load=0.007s`) | **1033 / 484** | `done_reason=stop`, `100% CPU`, `llama-server` 3,102.3 MB. Answered cleanly after `</think>`: *"The minimum value of vc1_kv is **-90.6214 kV** and the maximum value is **751.388 kV** (evidence_id: calc:case_fig11_f1_transient:vc1_kv:0.08-0.15)."* |

### Frozen Local Model Configuration & Operational Notes

- **Frozen model & parameters:** `qwen3:4b` (digest `359d7dd4bcda`, 4.0B `Q4_K_M`) via local `http://127.0.0.1:11434/api/chat`, `num_gpu=0` (100% CPU), `num_ctx=4096`, `temperature=0`, `num_predict=512`, `timeout=120s`, `stream=false`, `think=false` plus `/no_think` fallback directive.
- **Observed truncation risk (preserved transparently — no silent cap increase):** Even with both `think=false` and `/no_think`, `qwen3:4b`'s Ollama Go template (`359d7dd4bcda`) still unconditionally prepends `<think>\n` and consumed ~370–440 reasoning tokens before `</think>\n\n`, leaving only ~30–100 tokens of output headroom under `num_predict=512` (Calls 4 & 5 completed at `411/512` and `484/512` tokens, whereas earlier Calls 2 & 3 hit `512/512` and truncated). Under the fixed `512`-token cap, longer multi-step or combined-reasoning prompts in Tasks 4 and 6 remain at non-zero risk of hitting `done_reason="length"`. To handle this honestly without violating the frozen generation limit, `gridevidence/llm.py` (Task 4) will: (a) strip any leading `...</think>` segment when parsing final output while preserving the full raw message in the trace, (b) keep system prompts and output JSON schemas concise, and (c) flag any `done_reason="length"` truncation explicitly as a partial/failed status counted in the evaluation denominator (never fabricating answers or silently raising `num_predict`).
- **Context-budget & trace safeguards (owner safeguard):** Because a 16,000-character evidence limit alone can exceed `num_ctx=4096` (~3–4 chars/token plus system prompt & tool schemas), Task 4 will enforce **both** the 16,000-character evidence cap and a conservative estimated prompt-token budget check against `num_ctx=4096` (reserving room for `num_predict=512` output and tool definitions), dropping lowest-ranked RAG chunks first, explicitly logging omissions, and abstaining if essential evidence cannot fit. Full traces will store native tool calls, reasoning content (`<think>...</think>`), and final answers separately.
- **Expected Task 6 benchmark wall time:** At ~30–36 s per CPU call, a 36-record benchmark (36–72 calls) will take roughly ~20–45 minutes locally at **0 SEK**.
- **Updated LLM call budget accounting (owner approved):**
  - Gate 0 preflight completed: **5 calls** (3 initial + 2 approved Option A calls).
  - Task 4 live smoke ceiling: **≤18 calls**.
  - Task 6 fixed benchmark ceiling: **≤72 calls**.
  - **Updated overall hard ceiling:** **95 LLM calls** (`5 + 18 + 72 = 95`), strictly logged, 0 SEK paid spend.

---

## 5. Gate 0 Acceptance Summary — APPROVED & FROZEN

| Gate 0 Criterion | Status | Evidence |
|---|---|---|
| Hardware, OS, Python 3.11 CPU-only `.venv` & lockfile | **PASS** | Windows 11, i7-14650HX, 31.71 GB RAM, `torch==2.16.0+cpu`, 66 packages in `requirements-lock.txt`, actual disk **7.293 GiB** |
| Primary Strathclyde XLSX files downloaded, hashed & profiled | **PASS** | All 6 CC BY 4.0 files verified; 2 distinct cases (`case_fig11_f1_transient`, `case_fig12_f2_transient`), explicit reference grids (`Voltages` / `Converter Currents`), alignment `merge_asof` `tolerance_s=0.0001 s`, ambiguous sheets excluded in `data/source_manifest.json` |
| Technical references verified with page + paragraph leakage exclusions | **PASS** | 3 references hashed in `knowledge/manifest.json`; Psaras et al. restricted to Pages 1–4 & 6 + paragraph-level filtering |
| Real local model native tool-call round-trip observed | **PASS** | Calls 4 & 5 on CPU-only `qwen3:4b` (`num_gpu=0`, `num_ctx=4096`, `num_predict=512`, `think=false` + `/no_think`): native `analyse_signal` call + grounded follow-up citing exact values, units (`kV`), and `evidence_id`; truncation risk preserved |
| Budget & privacy constraints | **PASS** | 0 SEK paid spend, 100% local `127.0.0.1:11434`, 95-call overall ceiling (`5 + 18 + 72`), no unlicensed PDFs or private paths tracked |

**Decision:** Gate 0 **APPROVED (GO)** by owner on 2026-12-23. Frozen initial commit created; proceeding sequentially starting with **Task 1**.

---

## 6. Task 1 Verified Real-Data Import Profile

Executed `python -m gridevidence.ingest --manifest data/source_manifest.json` after unit tests passed (`8 passed`, Ruff clean):

- **Normalised observations:** `77,280` retained rows across 2 documented cases (`raw_rows=20,758` sheet rows, `dropped_missing_time=0`, `dropped_nonnumeric_value=0`, `exact_duplicates_removed=0`).
- **`case_fig11_f1_transient`** (`clock_id=fig11_sim_clock`, reference grid `fig11_voltages`, `0.0–0.7 s`): `19` signals, `1,751` aligned rows, `0` unmatched rows within `tolerance_s = 0.0001 s`. Independent `openpyxl` verification confirmed `Voltages` row 3 (`t = 0.0 s`, `VC1 = 638.8989 kV`) and row 283 (`t = 0.112 s`, `VC1 = -90.6214 kV`) match loaded observations identically.
- **`case_fig12_f2_transient`** (`clock_id=fig12_sim_clock`, reference grid `fig12_converter_currents`, `0.0–0.8 s`): `22` signals, `2,001` aligned rows; the 11 signals from `+0.00002 s` shifted sheets (`Converter Voltages`, `Cable currents`, `Reactive Power`) align cleanly (`delta_s = +2e-5 s`) on `2,000` rows and preserve `1` unmatched `NaN` (`null`) boundary row at `t = 0.8000 s` without interpolation.

---

## 7. Owner-Approved Single Model Revision (Frozen Before Task 6 Evaluation)

- **Reason for single model revision:** During Task 4 live smoke testing (`9` calls, preserved in `reports/traces/task4_smoke.trace.jsonl`), `qwen3:4b` (`359d7dd4bcda`) truncated **9/9 calls** inside its hardcoded `<think>` block at `num_predict=512`, emitting `0` native tool calls.
- **Frozen revised local model (owner approved 2026-12-23):** `qwen3:4b-instruct-2507-q4_K_M` (digest `0edcdef34593`, 4.0B `Q4_K_M`, 2.5 GB, Apache 2.0, `gguf_chat_template` non-thinking, native `tools`).
- **Frozen inference parameters:** `http://127.0.0.1:11434`, `num_gpu=0` (100% CPU), `num_ctx=4096`, `num_predict=512`, `temperature=0`, `timeout_s=120`, no `<think>` / `/no_think` directive.
- **Verified Task 4 fresh smoke outcome (`16/18` calls used, stopped early once all Core PoC criteria passed; saved in `reports/traces/task4_smoke_qwen3_2507.trace.jsonl`):**
  - `0/16` truncations (`eval_tokens = 28–268`, latency `8.6–54.4 s`).
  - Genuine native structured tool calling across **all 3 whitelisted read-only tools** and **≥2 distinct agent-selected paths**: `['get_case_context', 'analyse_signal']` (numeric query) vs `['retrieve_docs']` (documentation query).
  - Grounded final JSON answers with `100%` valid evidence IDs (`unsupported_evidence_ids = []`) and transparent context-budget chunk omissions (`omissions`) logged.
- **Revised overall call ceiling:** **`104` LLM calls** (`5` Gate 0 + `9` historical `qwen3:4b` smoke + `16` used / `≤18` fresh `qwen3:4b-instruct-2507-q4_K_M` smoke + `≤72` Task 6 benchmark; `30/104` used through Core PoC Gate, **0 SEK** paid spend).
