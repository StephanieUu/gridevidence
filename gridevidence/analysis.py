"""Deterministic signal features, derived extrema events, and bounded raw snapshots.

All outputs preserve original units, source sheets, 1-based Excel row ranges,
and deterministic evidence IDs. No domain-specific fault thresholds or causal
diagnoses are invented here.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from gridevidence.ingest import RESEARCH_DATA_NOTICE, list_cases


def _format_num(val: float) -> str:
    return f"{float(val):.6g}"


def signal_features(
    observations: pd.DataFrame,
    case_id: str,
    signal_id: str,
    start_s: float,
    end_s: float,
) -> dict[str, Any]:
    """Compute deterministic summary features for one signal over [start_s, end_s]."""
    try:
        start_val = float(start_s)
        end_val = float(end_s)
    except (TypeError, ValueError) as exc:
        raise ValueError("start_s and end_s must be finite numbers") from exc

    if not (math.isfinite(start_val) and math.isfinite(end_val)):
        raise ValueError(f"Window bounds must be finite: start_s={start_s!r}, end_s={end_s!r}")
    if start_val > end_val:
        raise ValueError(f"start_s ({start_val}) must be <= end_s ({end_val})")

    sig_all = observations.loc[
        (observations["case_id"] == case_id) & (observations["signal_id"] == signal_id)
    ]
    evidence_id = f"calc:{case_id}:{signal_id}:{_format_num(start_val)}-{_format_num(end_val)}"

    if sig_all.empty:
        return {
            "status": "insufficient_evidence",
            "reason": f"No observations found for signal {signal_id!r} in case {case_id!r}",
            "evidence_id": evidence_id,
            "case_id": case_id,
            "signal_id": signal_id,
            "unit": None,
            "start_s": start_val,
            "end_s": end_val,
            "sample_count": 0,
            "data_notice": RESEARCH_DATA_NOTICE,
        }

    units = sig_all["unit"].dropna().unique().tolist()
    if len(units) != 1:
        raise ValueError(f"Incompatible units for ({case_id!r}, {signal_id!r}): {sorted(units)}")
    unit = str(units[0])

    window = sig_all.loc[
        (sig_all["time_s"] >= start_val) & (sig_all["time_s"] <= end_val)
    ].sort_values("time_s")

    if window.empty:
        return {
            "status": "insufficient_evidence",
            "reason": (
                f"No samples for {signal_id!r} in [{start_val}, {end_val}] s "
                f"(observed bounds: [{float(sig_all['time_s'].min()):.6g}, "
                f"{float(sig_all['time_s'].max()):.6g}] s)"
            ),
            "evidence_id": evidence_id,
            "case_id": case_id,
            "signal_id": signal_id,
            "unit": unit,
            "start_s": start_val,
            "end_s": end_val,
            "sample_count": 0,
            "data_notice": RESEARCH_DATA_NOTICE,
        }

    vals = window["value"].to_numpy(dtype=float)
    times = window["time_s"].to_numpy(dtype=float)
    rows = window["source_row"].to_numpy(dtype=np.int64)

    min_idx = int(np.argmin(vals))
    max_idx = int(np.argmax(vals))
    min_val = float(vals[min_idx])
    max_val = float(vals[max_idx])
    mean_val = float(np.mean(vals))
    rms_val = float(np.sqrt(np.mean(vals**2)))
    p2p_val = float(max_val - min_val)

    sheets = sorted(window["sheet"].dropna().unique().tolist())
    sources = sorted(window["source_id"].dropna().unique().tolist())
    row_min = int(np.min(rows))
    row_max = int(np.max(rows))

    return {
        "status": "ok",
        "evidence_id": evidence_id,
        "case_id": case_id,
        "signal_id": signal_id,
        "unit": unit,
        "start_s": start_val,
        "end_s": end_val,
        "observed_start_s": float(times[0]),
        "observed_end_s": float(times[-1]),
        "sample_count": int(len(vals)),
        "min": round(min_val, 6),
        "max": round(max_val, 6),
        "mean": round(mean_val, 6),
        "rms": round(rms_val, 6),
        "peak_to_peak": round(p2p_val, 6),
        "time_of_min_s": round(float(times[min_idx]), 6),
        "time_of_max_s": round(float(times[max_idx]), 6),
        "source_ids": sources,
        "source_sheet": sheets[0] if len(sheets) == 1 else ", ".join(sheets),
        "source_row_min": row_min,
        "source_row_max": row_max,
        "source_row_range": f"{row_min}-{row_max}",
        "data_notice": RESEARCH_DATA_NOTICE,
    }


def derive_extrema_events(
    observations: pd.DataFrame,
    case_id: str,
    signal_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Derive reproducible observed min/max event records for selected signals.

    These are deterministic proxy records explicitly marked source_type='derived',
    never real operational alarms or protection logs.
    """
    case_df = observations.loc[observations["case_id"] == case_id]
    if case_df.empty:
        return []

    target_signals = (
        signal_ids if signal_ids is not None else sorted(case_df["signal_id"].unique().tolist())
    )

    events: list[dict[str, Any]] = []
    for sig_id in target_signals:
        sig_df = case_df.loc[case_df["signal_id"] == sig_id].sort_values("time_s")
        if sig_df.empty:
            continue
        vals = sig_df["value"].to_numpy(dtype=float)
        times = sig_df["time_s"].to_numpy(dtype=float)
        rows = sig_df["source_row"].to_numpy(dtype=np.int64)
        unit = str(sig_df["unit"].iloc[0])
        sheet = str(sig_df["sheet"].iloc[0])

        for rule, idx in (
            ("observed_min", int(np.argmin(vals))),
            ("observed_max", int(np.argmax(vals))),
        ):
            ev_id = f"evt:{case_id}:{sig_id}:{rule}"
            events.append(
                {
                    "event_id": ev_id,
                    "evidence_id": ev_id,
                    "case_id": case_id,
                    "signal_id": sig_id,
                    "time_s": round(float(times[idx]), 6),
                    "rule": rule,
                    "value": round(float(vals[idx]), 6),
                    "unit": unit,
                    "source_type": "derived",
                    "source_sheet": sheet,
                    "source_row": int(rows[idx]),
                }
            )
    return events


def case_context(
    observations: pd.DataFrame,
    manifest: dict[str, Any],
    case_id: str,
) -> dict[str, Any]:
    """Return safe public metadata and derived extrema event IDs for one case."""
    cases = {c["case_id"]: c for c in list_cases(observations, manifest)}
    if case_id not in cases:
        raise ValueError(f"Unknown case_id: {case_id!r}")

    info = dict(cases[case_id])
    snap_channels = info.get("snapshot_channels") or [s["signal_id"] for s in info["signals"][:4]]
    derived = derive_extrema_events(observations, case_id, signal_ids=snap_channels)

    return {
        "status": "ok",
        "evidence_id": f"ctx:{case_id}",
        "case_id": case_id,
        "case_description": info["case_description"],
        "clock_id": info["clock_id"],
        "reference_source_id": info["reference_source_id"],
        "default_tolerance_s": info["default_tolerance_s"],
        "time_start_s": info["time_start_s"],
        "time_end_s": info["time_end_s"],
        "available_signals": info["signals"],
        "snapshot_channels": snap_channels,
        "derived_events": derived,
        "notes": (
            "Derived events are deterministic observed extrema (min/max) computed from "
            "published research simulation waveforms, not real HVDC operational alarms."
        ),
        "data_notice": RESEARCH_DATA_NOTICE,
    }


def build_raw_snapshot(
    observations: pd.DataFrame,
    manifest: dict[str, Any],
    case_id: str,
    max_channels: int | None = None,
    samples_per_channel: int | None = None,
) -> dict[str, Any]:
    """Build the frozen bounded raw numeric snapshot shared across Raw, RAG, and Agent modes.

    Uses at most 4 confirmed numeric channels and 32 uniformly sampled original
    observations per channel (including first and last timestamp).
    """
    policy = manifest.get("snapshot_policy", {})
    n_ch = int(max_channels if max_channels is not None else policy.get("max_channels", 4))
    n_pts = int(
        samples_per_channel
        if samples_per_channel is not None
        else policy.get("samples_per_channel", 32)
    )
    default_ch = list(policy.get("default_channels_by_case", {}).get(case_id, []))

    case_df = observations.loc[observations["case_id"] == case_id]
    if case_df.empty:
        raise ValueError(f"Unknown case_id for snapshot: {case_id!r}")

    available = sorted(case_df["signal_id"].unique().tolist())
    chosen = [c for c in default_ch if c in available][:n_ch]
    if not chosen:
        chosen = available[:n_ch]

    channels: list[dict[str, Any]] = []
    for sig_id in chosen:
        sig_df = (
            case_df.loc[case_df["signal_id"] == sig_id].sort_values("time_s").reset_index(drop=True)
        )
        total = len(sig_df)
        if total <= n_pts:
            indices = np.arange(total, dtype=int)
        else:
            indices = np.unique(np.linspace(0, total - 1, num=n_pts, dtype=int))
        sampled = sig_df.iloc[indices]
        channels.append(
            {
                "evidence_id": f"raw:{case_id}:{sig_id}",
                "signal_id": sig_id,
                "unit": str(sig_df["unit"].iloc[0]),
                "source_sheet": str(sig_df["sheet"].iloc[0]),
                "total_samples_in_case": int(total),
                "sampled_count": int(len(sampled)),
                "time_start_s": round(float(sig_df["time_s"].iloc[0]), 6),
                "time_end_s": round(float(sig_df["time_s"].iloc[-1]), 6),
                "samples": [
                    {
                        "time_s": round(float(r["time_s"]), 6),
                        "value": round(float(r["value"]), 4),
                        "source_row": int(r["source_row"]),
                    }
                    for _, r in sampled.iterrows()
                ],
            }
        )

    return {
        "case_id": case_id,
        "sampling_strategy": "uniform_index_including_first_and_last",
        "max_channels": n_ch,
        "samples_per_channel": n_pts,
        "channels": channels,
        "data_notice": RESEARCH_DATA_NOTICE,
    }
