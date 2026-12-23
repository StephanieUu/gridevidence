# GridEvidence — Agentic AI for Industrial Data Investigation

> **Published research/simulation data — not operational HVDC deployment.**

GridEvidence is an independent, reproducible, evidence-grounded single-agent AI research prototype for industrial time-series and technical-document investigation, demonstrated on a public High-Voltage Direct Current (HVDC) research dataset. It runs **100% locally on CPU** (`0 SEK` paid API spend) and systematically compares three LLM analysis workflows—**Raw-data prompting (`raw`)**, **Document-grounded RAG (`rag`)**, and **Tool-using Agentic AI (`agent`)**—using the same frozen local model, dataset, and 12-question evaluation suite.

---

## Independent Positioning & Public Attribution

GridEvidence is an independent portfolio research prototype inspired by the public power-grid AI agent theme at **Energy Hack Munich 2026** (12–13 June 2026, CDTM Munich; organiser archive: https://www.tum-ai.com/hackathons; public event page: https://luma.com/o6r06acc; E.ON Digital Technology public post: https://www.linkedin.com/posts/e.on-digital-technology_eontechcore-welovetechnology-aiateon-activity-7500918830676877312-YRvS). A participant's public repository (https://github.com/eklavyagoyal/energy-hackathon-2026-submission) was consulted solely as secondary evidence for the public track wording ("Grid Operation Agents"); the complete official challenge brief was not obtained, and **no participant code or assets were copied**.

This project was **not** submitted to the hackathon and is **unaffiliated** with E.ON, the event organisers, and Hitachi Energy. No competition-only data, operational utility HVDC records, or proprietary TFR/BGS files are used. Only the HVDC demonstration case is implemented and evaluated in V1; cross-industry transfer is a future architectural design goal rather than an evaluated claim.

---

## Architecture

```text
Strathclyde CC BY 4.0 XLSX (data/raw/)        Technical Corpus (knowledge/local/)
  └─> ingest.py (manifest, SHA-256,             └─> retrieval.py (page + paragraph
      1-based Excel rows, within-case               leakage filter, ~220-word chunks,
      merge_asof tolerance = 0.0001 s)              CPU MiniLM + cosine similarity)
        │                                             │
        ├─> analysis.py (deterministic                │
        │   min/max/mean/RMS, derived                 │
        │   extrema events, 4x32 snapshot)            │
        │                 │                           │
        └─────────────────┴───────────┬───────────────┘
                                      ▼
               workflow.py + llm.py (Local Ollama 127.0.0.1, CPU-only)
               ┌──────────────┬───────────────┬──────────────────────┐
               │ Mode A: raw  │ Mode B: rag   │ Mode C: agent        │
               │ 4x32 + meta  │ + top-3 docs  │ + 3 read-only tools  │
               │ (1 LLM call) │ (1 LLM call)  │ (<=3 tools, <=4 calls)│
               └──────────────┴───────────────┴──────────────────────┘
                                      │
          ┌───────────────────────────┼───────────────────────────┐
          ▼                           ▼                           ▼
      app.py (Streamlit)      store.py (SQLite)          evaluate.py (CLI)
      Waveforms, features,    Explicit Save-only         12-question / 36-row
      evidence & trace UI     local history DB           benchmark & metrics
```

**Three read-only agent tools (selected-case restricted, strictly validated):**
1. `retrieve_docs(question)` — top-3 semantic excerpts from the leakage-filtered technical corpus.
2. `get_case_context(case_id)` — safe public case metadata and deterministic derived extrema events (`source_type="derived"`).
3. `analyse_signal(case_id, signal_id, start_s, end_s)` — exact deterministic statistics (`min`, `max`, `mean`, `rms`, `peak_to_peak`, timestamps, sample count, 1-based Excel row range).

---

## Data & Technical Reference Provenance

- **Primary Research Dataset (CC BY 4.0):** University of Strathclyde (2021), *Data for: "DC Fault Management Strategy for Continuous Operation of HVDC Grids based on Customized Hybrid MMC"*, DOI: https://doi.org/10.15129/856d4919-396e-4dcc-9841-f5ffb778b164. Published EMT simulation figure series (`Figure_11.xlsx` and `Figure_12.xlsx` mapped in `data/source_manifest.json`; ambiguous sheets and non-time-series `Figure_7.xlsx` explicitly excluded). See `data/README.md` for manual download steps into gitignored `data/raw/`.
- **Technical Knowledge Corpus (96 verified chunks in `knowledge/manifest.json`):**
  1. Sakib, Azad & Kazerani (2022), *Energies* 15(11):4176 (DOI `10.3390/en15114176`, **CC BY 4.0**) — 60 chunks.
  2. Nguyen et al. (2023), Pacific Northwest National Laboratory / U.S. DOE Report **PNNL-35159** (DOI `10.2172/2345042`, PDF gitignored) — 16 chunks (PDF pages 9–14 & 33–35).
  3. Psaras et al. (2020), *IEEE JESTPE* Accepted Author Manuscript via Strathprints 75026 (DOI `10.1109/JESTPE.2020.3048085`, PDF gitignored) — 20 chunks (**Pages 1–4 & 6 ONLY + paragraph-level leakage filter**; Abstract, Page 5, and Pages 7–13 strictly excluded).

---

## Setup & Reproduction (Windows 11 / PowerShell, Python 3.11)

1. **Create a Python 3.11 virtual environment and install locked CPU-only dependencies:**
   ```powershell
   uv venv --python 3.11 .venv
   uv pip install --python .venv\Scripts\python.exe --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match -r requirements-lock.txt
   uv pip install --python .venv\Scripts\python.exe --no-deps -e .
   ```
   *(Standard `python -m venv .venv` + `pip` with `--index-url https://download.pytorch.org/whl/cpu` for `torch` also works.)*

2. **Install local Ollama and pull the frozen non-thinking local model (~2.5 GB, Apache 2.0):**
   ```powershell
   winget install --id Ollama.Ollama --exact
   ollama pull qwen3:4b-instruct-2507-q4_K_M
   Copy-Item .env.example .env
   ```

3. **Download local data & technical references (gitignored):**
   - Follow `data/README.md` to download the 6 Strathclyde CC BY 4.0 `.xlsx` files (~2.2 MB) into `data/raw/`.
   - Place the three reference files listed in `knowledge/manifest.json` into `knowledge/local/`.

4. **Run verification commands:**
   ```powershell
   # Offline unit test suite (no LLM or network required) and linter
   .\.venv\Scripts\python.exe -m pytest -q
   .\.venv\Scripts\python.exe -m ruff check .

   # Verify real data ingestion & within-case alignment
   .\.venv\Scripts\python.exe -m gridevidence.ingest --manifest data/source_manifest.json

   # Verify local CPU MiniLM retrieval
   .\.venv\Scripts\python.exe -m gridevidence.retrieval --manifest knowledge/manifest.json

   # Launch single-page Streamlit workspace on localhost
   .\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501

   # Rebuild evaluation summary from recorded CSV without extra LLM calls
   .\.venv\Scripts\python.exe -m gridevidence.evaluate --summarise-only --csv reports/evaluation.csv --out reports
   ```

---

## Measured Benchmark Results (Single Fixed Run, 36 Records, 0 SEK)

Evaluated once on frozen `qwen3:4b-instruct-2507-q4_K_M` (`0edcdef34593`, 100% CPU `num_gpu=0`, `num_ctx=4096`, `num_predict=512`, `temperature=0`, `49/72` benchmark LLM calls; `79/104` cumulative project calls; historical private development commit `6bd0c52` recorded in `reports/evaluation_summary.json` for provenance). All failures remain in the denominator; offline re-scoring after tightening paired value+unit matching produced zero metric changes. Full analysis in `reports/evaluation_report.md` and `reports/evaluation.csv`.

| Metric | `raw` | `rag` | `agent` |
|---|---:|---:|---:|
| Quantitative Accuracy *(value + unit within tolerance)* | `0 / 7` (`0.0%`) | `0 / 7` (`0.0%`) | **`5 / 7` (`71.4%`)** |
| Overall Rubric Correctness *(all 12 questions)* | `2 / 12` (`16.7%`) | `4 / 12` (`33.3%`) | **`8 / 12` (`66.7%`)** |
| Claim Support *(AI-assisted rubric; all claims backed, no flagged IDs)* | `1 / 12` (`8.3%`) | `4 / 12` (`33.3%`) | **`8 / 12` (`66.7%`)** |
| Evidence ID Validity *(resolved / cited)* | `1 / 4` (`25.0%`) | `4 / 8` (`50.0%`) | **`12 / 12` (`100.0%`)** |
| Unanswerable Abstention *(`q11`, `q12`)* | `2 / 2` | `2 / 2` | `2 / 2` |
| Context-Budget Failures *(`status=partial`)* | `0 / 12` | `0 / 12` | `2 / 12` (`q09`, `q10`) |
| RAG `hit@3` *(`q05`–`q10`)* | N/A | `4 / 6` (`66.7%`) | N/A |
| Median Latency *(completed runs)* | **`8.14 s`** | `22.84 s` | `31.16 s` |

**Verified Live UI Screenshots:** `reports/demo/01_overview.png`, `reports/demo/02_agent_evidence.png`, `reports/demo/03_saved_history.png` (walkthrough in `reports/demo/DEMO_SCRIPT.md`).

---

## Extension: Controlled Time-Series Similarity Benchmark

A small, independent offline experiment compares three classical retrieval methods: raw Euclidean distance, zero-lag Pearson correlation distance, and z-normalised band-limited Dynamic Time Warping (DTW). It uses **160 controlled synthetic queries** (four waveform families, five perturbation scenarios; no operational or EMT simulation recordings in this extension). The original HVDC ingestion and agent benchmark are unchanged.

```powershell
python -m gridevidence.similarity
python -m unittest discover -s tests -p test_similarity.py -v
```

All three methods run with Python's standard library alone; no model, GPU, paid API, or raw workbook download is required. The experiment is reproducible with a fixed seed and exports the [complete results and methodological limitations](reports/similarity/README.md).

![Synthetic time-series matching results](reports/similarity/results.svg)

---

## Key Limitations

- **Small sample:** 12 benchmark questions across 2 EMT simulation runs (not 12 independent physical faults); no statistical significance claims.
- **CPU 4k context boundary:** Multi-tool combined queries (`q09`, `q10`) triggered honest `status=partial` stops under `num_ctx=4096`, and `q08` dropped retrieved chunks to stay within context budget.
- **Reviewer scope:** Rubric review (`claim_supported`, `rubric_correct`) was **AI-assisted** with deterministic workbook verification and cited-chunk checks, not performed by independent HVDC domain experts.
- **Not production software:** Local plaintext SQLite, no authentication, no SCADA/relay connectivity, and no industrial deployment claim. See `reports/deployment_tradeoffs.md` and `docs/ACCEPTANCE.md`.

## Documentation & Licence

- `LICENSE` — MIT License for GridEvidence source code (external datasets and references retain their original licences).
- `reports/preflight.md` — Gate 0 feasibility assessment, disk/RAM measurements, and frozen model revision record.
- `reports/evaluation_report.md` — Full comparative study, offline re-scoring check, and failure analysis.
- `reports/deployment_tradeoffs.md` — CPU-local vs. VM, GPU/HPC, cloud, and hosted API trade-offs.
- `docs/ACCEPTANCE.md` — Complete Definition of Done audit table.
