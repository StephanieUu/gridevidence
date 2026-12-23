# GridEvidence — Deployment, Security & Scalability Trade-offs

**Scope note:** Only **CPU-local execution** (Windows 11, Intel Core i7-14650HX, 31.71 GB RAM, Ollama `v0.40.25`, `qwen3:4b-instruct-2507-q4_K_M`, `num_gpu=0`, `num_ctx=4096`, `num_predict=512`, CPU MiniLM `all-MiniLM-L6-v2`) was actually executed and measured in this V1 PoC. All other deployment options below are **qualitative architectural trade-offs only** — no untested latency, throughput, or pricing benchmarks are claimed.

---

## 1. Qualitative Deployment Environment Comparison

| Environment | Measured / Status in V1 | Latency & Compute Profile | Data Privacy & Security Boundary | Cost & Operational Trade-off | Suitable R&D / Industrial Use |
|---|---|---|---|---|---|
| **CPU-Local Laptop** *(Ollama + CPU MiniLM)* | **Demonstrated & measured** (`0 SEK` paid API spend; ~`7.3 GiB` base disk + `2.5 GB` revised model; ~`3.2 GB` runner RAM; ~`9–57 s` per investigation on 4B Q4) | Modest throughput; suitable for single-user offline investigation and small 12-question research evaluations. Context window (`num_ctx=4096`) constrains multi-turn tool chains. | Strongest local isolation: `127.0.0.1` loopback only, zero external API traffic, zero third-party data retention. Local SQLite is plaintext (not audit-grade). | Zero cloud/API fees; relies on user hardware, electricity, and local disk. | Personal PoC, offline thesis prototyping, air-gapped preliminary R&D exploration. |
| **Dedicated On-Prem VM (CPU-only)** | Qualitative only (not tested) | Similar per-request CPU speed to a workstation unless allocated high vCPU count; supports shared internal team access behind corporate VPN. | Keeps unpublished research or operational test data inside corporate network perimeter; requires enterprise auth, TLS, and access logging (outside V1). | Predictable fixed IT allocation; no per-token API spend. | Small internal engineering pilot with shared read-only dataset repository. |
| **On-Prem GPU / HPC Node** | Qualitative only (not tested; default laptop GPU warmup timed out on first run) | Substantially faster prefill/decode and larger context windows (`16k–32k+`) or 14B–32B open-weight models, enabling multi-step agent loops with fewer context omissions. | Keeps proprietary HVDC data (e.g., future TFR/BGS archives) fully on-premise under corporate governance. | High hardware/cluster capex and scheduling/ops overhead; requires validated CUDA/driver stack. | Serious R&D evaluation of larger open models, high-frequency transient corpora, or multi-case benchmarks. |
| **Private Cloud VPC (Self-Hosted GPU)** | Qualitative only (not tested) | Elastic scaling for batch evaluations and multiple concurrent engineers without local hardware limits. | Data leaves on-premise perimeter into a contracted VPC; requires IAM, KMS encryption, network egress controls, and compliance review for critical-infrastructure data. | Ongoing cloud compute/storage charges; idle GPU instances incur significant cost if unmanaged. | Cross-site R&D teams with approved cloud data-classification policies. |
| **Hosted Commercial LLM API** | Qualitative only (not tested; **forbidden** by V1 `0 SEK` budget) | Lowest engineering setup overhead and access to frontier reasoning/tool-calling models with large context windows. | **Highest data-governance risk** for unpublished or proprietary power-grid records unless covered by zero-retention enterprise contracts and utility regulatory approval. | Per-token usage fees; budget ceilings and rate limits must be enforced programmatically. | Public-data benchmarking or approved enterprise-contracted workflows with non-sensitive text. |

---

## 2. Security Controls Implemented in V1 vs. Industrial Gaps

### Implemented in V1 (Verified by Automated Tests)
- **Localhost-only inference:** `gridevidence/llm.py` validates that the Ollama URL resolves strictly to `127.0.0.1`, `localhost`, or `::1` and rejects remote endpoints with `ValueError`. No paid API keys or silent remote fallbacks exist.
- **Read-only tool whitelist:** Only 3 read-only tools (`retrieve_docs`, `get_case_context`, `analyse_signal`) are exposed; no shell, arbitrary Python `eval`, arbitrary SQL, filesystem write, or network tools exist.
- **Selected-case isolation:** Tools reject any `case_id` different from the active session's selected case.
- **Untrusted evidence boundary:** Workbook labels, metadata, and retrieved document chunks are wrapped inside `<untrusted_evidence>` tags and treated strictly as passive data; injected instructions cannot add tools or alter permissions.
- **Parameterised SQLite writes:** `gridevidence/store.py` uses `?` placeholders exclusively and writes only on explicit user click.
- **Leakage prevention:** `evaluation/gold.jsonl` and `evaluation/questions.jsonl` are path-blocked from retrieval indexing, and the companion study (`psaras_2020_companion_defs`) enforces both page-level (`[1, 2, 3, 4, 6]`) and paragraph-level exclusions.

### Remaining Gaps for Any Future Industrial / R&D Integration (Out of Scope for V1)
- **No operational connectivity:** GridEvidence never connects to HVDC protection relays, SCADA, control systems, or real utility TFR/BGS historians.
- **Storage & auditability:** Local SQLite (`data/local/investigations.db`) is unencrypted plaintext without authentication, role-based access control (RBAC), or tamper-evident audit trails.
- **Scalability limits:** V1 loads normalised Excel observations in-memory via pandas (~77k rows) and computes exact cosine similarity over 96 chunks in NumPy/scikit-learn. Real multi-year HVDC transient archives (kHz–MHz COMTRADE/TFR records across thousands of events) would require columnar/time-series storage (e.g., Parquet/DuckDB/TimescaleDB), streaming window queries, and partitioned document indices.
- **Potential clean R&D integration interfaces:** Keeping `source_manifest.json` and `knowledge/manifest.json` separate from `analysis.py`, `retrieval.py`, and `workflow.py` allows swapping an ingestion adapter (e.g., a future COMTRADE/CSV reader behind the same long-form observation schema) without rewriting the agent loop or evaluation harness.
