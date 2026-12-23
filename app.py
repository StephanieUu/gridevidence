"""GridEvidence — single-page local Streamlit workspace for HVDC research data investigation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from gridevidence.analysis import case_context, signal_features
from gridevidence.ingest import (
    RESEARCH_DATA_NOTICE,
    load_manifest,
    load_observations,
)
from gridevidence.llm import OllamaClient
from gridevidence.retrieval import MiniLMEmbedder, build_index, load_allowed_chunks
from gridevidence.store import list_investigations, save_investigation
from gridevidence.workflow import investigate

MANIFEST_PATH = Path("data/source_manifest.json")
KNOWLEDGE_MANIFEST_PATH = Path("knowledge/manifest.json")
EMBED_CACHE_PATH = Path("data/local/corpus_embeddings.npz")
DB_PATH = Path("data/local/investigations.db")


@st.cache_data(show_spinner=False)
def _load_data_bundle():
    manifest = load_manifest(MANIFEST_PATH)
    observations, quality = load_observations(MANIFEST_PATH)
    return manifest, observations, quality


@st.cache_resource(show_spinner=False)
def _load_retrieval_bundle():
    chunks, audit = load_allowed_chunks(KNOWLEDGE_MANIFEST_PATH)
    embedder = MiniLMEmbedder()
    index = build_index(chunks, embedder, cache_path=EMBED_CACHE_PATH)
    return index, embedder, audit


def main() -> None:
    st.set_page_config(page_title="GridEvidence — HVDC Research Investigation PoC", layout="wide")
    st.title("GridEvidence — Industrial Data Investigation PoC")
    st.warning(f"**{RESEARCH_DATA_NOTICE}**")
    st.caption(
        "Independent portfolio PoC inspired by the public power-grid AI agent theme at "
        "Energy Hack Munich 2026. Uses public University of Strathclyde HVDC EMT simulation data "
        "(CC BY 4.0); unaffiliated with E.ON, event organisers, and Hitachi Energy."
    )

    if not MANIFEST_PATH.exists():
        st.error(
            "Source manifest `data/source_manifest.json` not found. "
            "Follow `data/README.md` to download the Strathclyde CC BY 4.0 XLSX files "
            "into `data/raw/`."
        )
        return

    try:
        manifest, observations, quality = _load_data_bundle()
    except Exception as exc:
        st.error(
            f"Could not load verified research data: {exc}. "
            "Ensure the six Strathclyde XLSX files are placed in `data/raw/`."
        )
        return

    # Local Ollama health check (plots and deterministic features still work offline)
    client = OllamaClient()
    llm_ok, llm_msg = client.check_health()
    if llm_ok:
        st.success(
            f"Local LLM ready: `{client.model}` (CPU-only `num_gpu={client.num_gpu}`, "
            f"`num_ctx={client.num_ctx}`, `num_predict={client.num_predict}`)"
        )
    else:
        st.error(
            f"{llm_msg} — You can still inspect waveforms, deterministic features, "
            "and saved history."
        )

    # 1. Case & Signal Inspection
    case_ids = sorted(observations["case_id"].unique().tolist())
    col_case, col_sig = st.columns([1, 2])
    with col_case:
        selected_case = st.selectbox("Select documented research case", case_ids, index=0)
    ctx = case_context(observations, manifest, selected_case)
    sig_options = [s["signal_id"] for s in ctx["available_signals"]]
    default_sigs = [s for s in ctx["snapshot_channels"] if s in sig_options][:2] or sig_options[:1]
    with col_sig:
        selected_signals = st.multiselect(
            "Select signals to inspect", sig_options, default=default_sigs
        )

    st.caption(
        f"Case clock: `{ctx['clock_id']}` | Reference grid: `{ctx['reference_source_id']}` | "
        f"Observed window: `[{ctx['time_start_s']}, {ctx['time_end_s']}] s` | "
        f"Normalised rows loaded: `{quality['retained_rows']}`"
    )

    t_min = float(ctx["time_start_s"])
    t_max = float(ctx["time_end_s"])
    win_start, win_end = st.slider(
        "Inspection time window [s]",
        min_value=t_min,
        max_value=t_max,
        value=(t_min, t_max),
        step=0.01,
    )

    if selected_signals:
        case_df = observations.loc[
            (observations["case_id"] == selected_case)
            & (observations["signal_id"].isin(selected_signals))
            & (observations["time_s"] >= win_start)
            & (observations["time_s"] <= win_end)
        ].copy()

        # Group signals by physical unit into separate subplots sharing the Time [s] axis
        unit_order: list[str] = []
        for sig_id in selected_signals:
            sig_units = case_df.loc[case_df["signal_id"] == sig_id, "unit"].dropna().unique()
            for u in sig_units:
                if str(u) not in unit_order:
                    unit_order.append(str(u))

        if unit_order:
            n_rows = len(unit_order)
            fig = make_subplots(
                rows=n_rows,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.10 if n_rows > 1 else 0.05,
                subplot_titles=[f"Signals in [{u}]" for u in unit_order],
            )
            for row_idx, unit in enumerate(unit_order, start=1):
                unit_df = case_df.loc[case_df["unit"] == unit]
                for sig_id in selected_signals:
                    s_df = unit_df.loc[unit_df["signal_id"] == sig_id].sort_values("time_s")
                    if s_df.empty:
                        continue
                    fig.add_trace(
                        go.Scatter(
                            x=s_df["time_s"],
                            y=s_df["value"],
                            mode="lines",
                            name=f"{sig_id} [{unit}]",
                        ),
                        row=row_idx,
                        col=1,
                    )
                fig.update_yaxes(title_text=unit, row=row_idx, col=1)
            fig.update_xaxes(title_text="Time [s]", row=n_rows, col=1)
            fig.update_layout(
                title_text=f"Observed Waveforms — {selected_case} (unit-separated subplots)",
                height=max(360, 250 * n_rows),
                margin=dict(l=60, r=20, t=60, b=40),
            )
            st.plotly_chart(fig, use_container_width=True)

        feat_rows = []
        for sig_id in selected_signals:
            feat = signal_features(observations, selected_case, sig_id, win_start, win_end)
            if feat["status"] == "ok":
                feat_rows.append(
                    {
                        "signal_id": feat["signal_id"],
                        "unit": feat["unit"],
                        "samples": feat["sample_count"],
                        "min": feat["min"],
                        "t_min [s]": feat["time_of_min_s"],
                        "max": feat["max"],
                        "t_max [s]": feat["time_of_max_s"],
                        "mean": feat["mean"],
                        "rms": feat["rms"],
                        "peak_to_peak": feat["peak_to_peak"],
                        "sheet": feat["source_sheet"],
                        "excel_rows": feat["source_row_range"],
                        "evidence_id": feat["evidence_id"],
                    }
                )
        if feat_rows:
            st.subheader("Deterministic Signal Features (Independently Computed)")
            st.dataframe(pd.DataFrame(feat_rows), use_container_width=True, hide_index=True)

    st.divider()

    # 2. LLM Investigation Panel
    st.subheader("Run Evidence-Grounded Investigation")
    q_col, m_col = st.columns([3, 1])
    with q_col:
        question = st.text_input(
            "English investigation question",
            placeholder="e.g., What are the min and max of vc3_kv between 0.08 s and 0.15 s?",
        )
    with m_col:
        mode = st.selectbox("Analysis mode", ["agent", "rag", "raw"], index=0)

    run_clicked = st.button("Run Investigation", type="primary")
    if run_clicked:
        if not question or not question.strip():
            st.warning("Please enter an English investigation question before running.")
        elif not llm_ok:
            st.error("Cannot run LLM investigation while local Ollama is offline.")
        else:
            with st.spinner(f"Running local `{mode}` investigation on `{client.model}` (CPU)..."):
                index, embedder = None, None
                if mode in {"rag", "agent"} and KNOWLEDGE_MANIFEST_PATH.exists():
                    try:
                        index, embedder, _ = _load_retrieval_bundle()
                    except Exception as exc:
                        st.warning(f"Technical corpus unavailable ({exc}); running without docs.")
                result = investigate(
                    mode=mode,
                    case_id=selected_case,
                    question=question.strip(),
                    model=client,
                    observations=observations,
                    manifest=manifest,
                    index=index,
                    embedder=embedder,
                )
                st.session_state["last_result"] = result
                st.session_state["saved_id"] = None

    last_res = st.session_state.get("last_result")
    if last_res:
        st.markdown(
            f"**Status:** `{last_res['status']}` | **Mode:** `{last_res['mode']}` | "
            f"**Latency:** `{last_res['latency_s']} s` | "
            f"**LLM Calls:** `{last_res['llm_calls']}` | "
            f"**Tool Calls:** `{last_res['tool_executions']}`"
        )
        st.info(
            last_res.get("answer") or "(No final answer text returned — see status/limitations.)"
        )
        if last_res.get("limitations"):
            st.caption(f"Limitations / warnings: {last_res['limitations']}")

        st.markdown(f"**Valid Evidence IDs:** `{last_res.get('valid_evidence_ids', [])}`")
        if last_res.get("unsupported_citations_flagged"):
            st.error(
                f"Flagged unsupported citations: `{last_res.get('unsupported_evidence_ids', [])}`"
            )

        with st.expander("Evidence Table (Deterministic Tool Outputs & Retrieved Excerpts)"):
            tool_outputs = [
                step for step in last_res.get("trace", []) if step.get("type") == "tool"
            ]
            if tool_outputs:
                st.markdown("**Tool outputs returned during session:**")
                for step in tool_outputs:
                    st.json(step)
            if last_res.get("retrieved_chunks"):
                st.markdown("**Retrieved technical document chunks:**")
                chunk_df = pd.DataFrame(
                    [
                        {
                            "chunk_id": c["chunk_id"],
                            "doc_id": c["doc_id"],
                            "page_or_section": c["page_or_section"],
                            "score": c.get("score"),
                            "excerpt": c["text"][:220] + "...",
                        }
                        for c in last_res["retrieved_chunks"]
                    ]
                )
                st.dataframe(chunk_df, use_container_width=True, hide_index=True)

        with st.expander("Ordered Execution Trace (LLM Calls, Tool Calls & Reasoning)"):
            st.json(last_res.get("trace", []))

        if st.button("Save Investigation"):
            inv_id = save_investigation(DB_PATH, last_res)
            st.session_state["saved_id"] = inv_id
            st.success(f"Saved investigation to local SQLite history (`{inv_id}`).")
        elif st.session_state.get("saved_id"):
            st.caption(f"Saved as `{st.session_state['saved_id']}`.")

    st.divider()

    # 3. Saved Investigation History (read-only; never creates DB on render)
    with st.expander("Saved Investigation History (Local SQLite)", expanded=False):
        history = list_investigations(DB_PATH, limit=20)
        if not history:
            st.caption("No saved investigations yet. Click 'Save Investigation' after a run.")
        else:
            hist_df = pd.DataFrame(
                [
                    {
                        "created_at": h["created_at"],
                        "investigation_id": h["investigation_id"][:8],
                        "case_id": h["case_id"],
                        "mode": h["mode"],
                        "status": h["status"],
                        "question": h["question"],
                        "evidence_ids": ", ".join(h["evidence_ids"]),
                    }
                    for h in history
                ]
            )
            st.dataframe(hist_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
