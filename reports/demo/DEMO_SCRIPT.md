# GridEvidence — 2–3 Minute Live Demo Script

**Prerequisites:** Local Ollama running (`127.0.0.1:11434`) with `qwen3:4b-instruct-2507-q4_K_M`, Strathclyde CC BY 4.0 XLSX files in `data/raw/`, and verified references in `knowledge/local/`.

## Launch Command (Windows PowerShell)

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501` in a browser.

---

## Walkthrough (~2.5 minutes)

1. **Scope & Provenance Framing (30 s) — see `01_overview.png`:**
   - Point out the prominent disclaimer banner: *"Published research/simulation data — not operational HVDC deployment"* and the independent Energy Hack Munich 2026 inspiration note.
   - Show the green local-only Ollama status (`qwen3:4b-instruct-2507-q4_K_M`, CPU-only `num_gpu=0`, `num_ctx=4096`, `num_predict=512`, 0 SEK).
   - Select `case_fig11_f1_transient`, inspect `vc1_kv` and `ic1_ka` on the interactive Plotly waveform chart, and scroll to the **Deterministic Signal Features** table (independently computed `min`, `max`, `mean`, `rms`, `peak_to_peak`, Excel sheet, and 1-based row range).

2. **Evidence-Grounded Agent Investigation (60 s) — see `02_agent_evidence.png`:**
   - Ask an English question requiring technical documentation or an exact window calculation outside the 4-channel snapshot, e.g.:
     - *"Why can half-bridge submodules alone not block DC-side faults in MMC HVDC converters?"* (triggers `retrieve_docs`), or
     - *"What is the exact minimum value of vc3_kv between 0.08 s and 0.15 s in case_fig11_f1_transient?"* (triggers `analyse_signal`).
   - Run in **`agent`** mode; highlight the displayed status, latency, LLM/tool call counts, **Valid Evidence IDs**, and limitations.
   - Expand **Evidence Table** and **Ordered Execution Trace** to show the exact native tool call arguments, deterministic tool output / retrieved chunk excerpts, and provenance IDs.

3. **Explicit Local Persistence & Offline Resilience (30 s) — see `03_saved_history.png`:**
   - Click **Save Investigation** to append the record via parameterised SQLite into `data/local/investigations.db` (showing the returned UUID).
   - Expand **Saved Investigation History** to verify the persisted record appears immediately.
   - Mention that if Ollama is stopped, the app displays an actionable offline message while plots, deterministic signal features, and history remain fully usable.

4. **Reproducible CLI Benchmark Summary (30 s):**
   - Point to `reports/evaluation_report.md` and `reports/evaluation.csv` showing the single frozen 12-question × 3-mode (36-record) comparison of `raw`, `rag`, and `agent` modes, including honest failure/abstention accounting and small-sample limitations.
