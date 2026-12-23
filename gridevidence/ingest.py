"""Data ingestion, provenance tracking, and within-case time alignment for GridEvidence.

All imported workbooks are treated as read-only research/simulation inputs.
Any unresolved mapping, unsupported time unit, conflicting duplicate, or
cross-case / cross-clock alignment attempt raises a ValueError.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OBSERVATION_COLUMNS = [
    "case_id",
    "clock_id",
    "time_s",
    "signal_id",
    "value",
    "unit",
    "source_id",
    "sheet",
    "source_row",
]

TIME_UNIT_TO_SECONDS: dict[str, float] = {
    "s": 1.0,
    "ms": 1e-3,
}

RESEARCH_DATA_NOTICE = "Published research/simulation data — not operational HVDC deployment"

REQUIRED_SOURCE_FIELDS = (
    "source_id",
    "path",
    "sha256",
    "source_url",
    "licence",
    "retrieved_at",
    "sheet",
    "header_row",
    "case_id",
    "case_description",
    "clock_id",
    "time_column",
    "time_unit",
    "signals",
)


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Read and parse a JSON source manifest."""
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Source manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_source_path(manifest_path: Path, raw_path: str) -> Path:
    """Resolve a manifest entry's file path relative to repo root or manifest directory."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    # Check relative to manifest parent (e.g., tests in tmp_path) first
    rel_manifest = manifest_path.parent / candidate
    if rel_manifest.exists():
        return rel_manifest
    # Otherwise resolve relative to repository root (manifest lives in data/source_manifest.json)
    rel_root = manifest_path.parent.parent / candidate
    if rel_root.exists():
        return rel_root
    raise FileNotFoundError(f"Data file not found for manifest entry path '{raw_path}'")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_source_entry(source: dict[str, Any]) -> None:
    """Reject any missing, unresolved, or unsupported field in a source mapping."""
    for field in REQUIRED_SOURCE_FIELDS:
        if field not in source:
            raise ValueError(
                f"Source entry missing required field '{field}': {source.get('source_id')}"
            )
        val = source[field]
        if isinstance(val, str) and val.strip().lower() in {"", "unresolved", "unknown", "tbd"}:
            raise ValueError(
                f"Source '{source.get('source_id')}' has unresolved field '{field}': {val!r}"
            )

    time_unit = str(source["time_unit"]).strip()
    if time_unit not in TIME_UNIT_TO_SECONDS:
        raise ValueError(
            f"Source '{source['source_id']}' has unconfirmed or unsupported "
            f"time_unit: {time_unit!r}. Allowed: {sorted(TIME_UNIT_TO_SECONDS)}"
        )

    header_row = source["header_row"]
    if not isinstance(header_row, int) or header_row < 1:
        raise ValueError(
            f"Source '{source['source_id']}' header_row must be a 1-based "
            f"positive integer, got {header_row!r}"
        )

    signals = source["signals"]
    if not isinstance(signals, list) or not signals:
        raise ValueError(f"Source '{source['source_id']}' must define at least one signal mapping")
    for sig in signals:
        for key in ("column", "signal_id", "unit"):
            if key not in sig or str(sig[key]).strip().lower() in {"", "unresolved"}:
                raise ValueError(
                    f"Source '{source['source_id']}' has unresolved signal "
                    f"mapping field '{key}': {sig}"
                )


def load_observations(manifest_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, validate, and normalise all mapped workbook sheets into long-form observations.

    Returns:
        (observations_df, quality_report)
    """
    manifest_path = Path(manifest_path)
    manifest = load_manifest(manifest_path)
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("Source manifest must contain a non-empty 'sources' list")

    hash_cache: dict[Path, str] = {}
    frames: list[pd.DataFrame] = []
    quality: dict[str, Any] = {
        "manifest_path": str(manifest_path),
        "raw_rows": 0,
        "retained_rows": 0,
        "dropped_missing_time": 0,
        "dropped_nonnumeric_value": 0,
        "exact_duplicates_removed": 0,
        "sources": {},
    }

    for source in sources:
        _validate_source_entry(source)
        file_path = _resolve_source_path(manifest_path, source["path"])
        if file_path not in hash_cache:
            hash_cache[file_path] = _sha256_file(file_path)
        actual_sha = hash_cache[file_path]
        expected_sha = str(source["sha256"]).strip().lower()
        if actual_sha.lower() != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for '{source['path']}' (source '{source['source_id']}'): "
                f"expected {expected_sha}, got {actual_sha}"
            )

        header_row: int = source["header_row"]
        sheet: str = source["sheet"]
        time_col: str = source["time_column"]
        scale_to_s: float = TIME_UNIT_TO_SECONDS[source["time_unit"]]

        raw_df = pd.read_excel(file_path, sheet_name=sheet, header=header_row - 1)
        if time_col not in raw_df.columns:
            raise ValueError(
                f"Time column {time_col!r} not found in {file_path.name}:{sheet!r}. "
                f"Available columns: {list(raw_df.columns)}"
            )

        # 1-based Excel row index: row `header_row` is the header, so index 0 is `header_row + 1`
        excel_rows = pd.Series(
            np.arange(len(raw_df), dtype=np.int64) + header_row + 1, index=raw_df.index
        )
        raw_time = pd.to_numeric(raw_df[time_col], errors="coerce")
        valid_time_mask = raw_time.notna() & np.isfinite(
            raw_time.to_numpy(dtype=float, na_value=np.nan)
        )
        dropped_time_count = int((~valid_time_mask).sum())

        source_raw_rows = int(len(raw_df))
        source_dropped_val = 0
        source_retained = 0

        for sig in source["signals"]:
            col_name = sig["column"]
            if col_name not in raw_df.columns:
                raise ValueError(
                    f"Signal column {col_name!r} not found in {file_path.name}:{sheet!r}. "
                    f"Available columns: {list(raw_df.columns)}"
                )
            sig_vals = pd.to_numeric(raw_df[col_name], errors="coerce")
            valid_val_mask = sig_vals.notna() & np.isfinite(
                sig_vals.to_numpy(dtype=float, na_value=np.nan)
            )
            # Count rows that had valid time but invalid/missing value
            bad_val_with_valid_time = int((valid_time_mask & ~valid_val_mask).sum())
            source_dropped_val += bad_val_with_valid_time

            keep = valid_time_mask & valid_val_mask
            n_keep = int(keep.sum())
            source_retained += n_keep

            if n_keep > 0:
                frames.append(
                    pd.DataFrame(
                        {
                            "case_id": str(source["case_id"]),
                            "clock_id": str(source["clock_id"]),
                            "time_s": (raw_time[keep].to_numpy(dtype=float) * scale_to_s),
                            "signal_id": str(sig["signal_id"]),
                            "value": sig_vals[keep].to_numpy(dtype=float),
                            "unit": str(sig["unit"]),
                            "source_id": str(source["source_id"]),
                            "sheet": sheet,
                            "source_row": excel_rows[keep].to_numpy(dtype=np.int64),
                        }
                    )
                )

        quality["raw_rows"] += source_raw_rows
        quality["dropped_missing_time"] += dropped_time_count
        quality["dropped_nonnumeric_value"] += source_dropped_val
        quality["sources"][source["source_id"]] = {
            "path": source["path"],
            "sheet": sheet,
            "case_id": source["case_id"],
            "clock_id": source["clock_id"],
            "raw_sheet_rows": source_raw_rows,
            "dropped_missing_time": dropped_time_count,
            "dropped_nonnumeric_value": source_dropped_val,
            "retained_observations": source_retained,
        }

    if not frames:
        empty = pd.DataFrame(columns=OBSERVATION_COLUMNS)
        return empty, quality

    obs = pd.concat(frames, ignore_index=True)

    # Reject incompatible units for the same (case_id, signal_id)
    unit_counts = obs.groupby(["case_id", "signal_id"])["unit"].nunique()
    bad_units = unit_counts[unit_counts > 1]
    if not bad_units.empty:
        pairs = list(bad_units.index)
        raise ValueError(f"Incompatible units detected for (case_id, signal_id): {pairs}")

    # Check duplicates on (case_id, signal_id, time_s):
    # - Exact duplicates (same value) are removed and counted.
    # - Conflicting duplicates (different value at same timestamp) raise ValueError.
    key_cols = ["case_id", "signal_id", "time_s"]
    dup_mask = obs.duplicated(subset=key_cols, keep=False)
    if dup_mask.any():
        dup_slice = obs.loc[dup_mask]
        val_nunique = dup_slice.groupby(key_cols)["value"].nunique()
        conflicts = val_nunique[val_nunique > 1]
        if not conflicts.empty:
            sample_key = conflicts.index[0]
            raise ValueError(
                f"Conflicting duplicate observations at (case_id, signal_id, time_s)={sample_key}"
            )
        before_dedup = len(obs)
        obs = obs.drop_duplicates(subset=key_cols + ["value"], keep="first").reset_index(drop=True)
        quality["exact_duplicates_removed"] = int(before_dedup - len(obs))

    obs = obs.sort_values(["case_id", "signal_id", "time_s", "source_row"]).reset_index(drop=True)
    obs = obs[OBSERVATION_COLUMNS]
    quality["retained_rows"] = int(len(obs))
    return obs, quality


def get_reference_source_id(manifest: dict[str, Any], case_id: str) -> str | None:
    """Return the Gate 0 frozen reference_source_id for a case, if configured."""
    ref_map = manifest.get("alignment_policy", {}).get("reference_sources_by_case", {})
    entry = ref_map.get(case_id)
    if isinstance(entry, dict):
        return entry.get("source_id")
    if isinstance(entry, str):
        return entry
    return None


def align_signals(
    observations: pd.DataFrame,
    case_id: str,
    signal_ids: list[str],
    tolerance_s: float,
    reference_source_id: str | None = None,
) -> pd.DataFrame:
    """Align selected signals within one case and one documented clock using merge_asof.

    Never joins across different cases or different clocks, never interpolates
    through gaps, and keeps unmatched observations as NaN (null).
    """
    if not signal_ids:
        raise ValueError("signal_ids must be a non-empty list")
    if not math.isfinite(tolerance_s) or tolerance_s < 0:
        raise ValueError(f"tolerance_s must be finite and >= 0, got {tolerance_s!r}")

    case_df = observations.loc[observations["case_id"] == case_id]
    if case_df.empty:
        raise ValueError(f"Unknown case_id: {case_id!r}")

    # Verify every requested signal exists in this case and collect clocks
    clocks: set[str] = set()
    for sig_id in signal_ids:
        sig_df = case_df.loc[case_df["signal_id"] == sig_id]
        if sig_df.empty:
            raise ValueError(f"Missing signal {sig_id!r} in case {case_id!r}")
        clocks.update(sig_df["clock_id"].unique().tolist())

    if reference_source_id is not None:
        ref_df = case_df.loc[case_df["source_id"] == reference_source_id]
        if ref_df.empty:
            raise ValueError(
                f"Reference source_id {reference_source_id!r} not found in case {case_id!r}"
            )
        clocks.update(ref_df["clock_id"].unique().tolist())
        ref_times = np.sort(ref_df["time_s"].unique())
    else:
        first_sig_df = case_df.loc[case_df["signal_id"] == signal_ids[0]]
        ref_times = np.sort(first_sig_df["time_s"].unique())

    if len(clocks) != 1:
        raise ValueError(
            f"Cannot align signals across different clocks in case {case_id!r}: {sorted(clocks)}"
        )
    clock_id = next(iter(clocks))

    aligned = pd.DataFrame({"time_s": ref_times.astype(float)})
    unmatched_counts: dict[str, int] = {}

    for sig_id in signal_ids:
        sig_df = (
            case_df.loc[case_df["signal_id"] == sig_id, ["time_s", "value", "source_row", "unit"]]
            .sort_values("time_s")
            .rename(
                columns={
                    "time_s": f"{sig_id}_orig_time_s",
                    "value": sig_id,
                    "source_row": f"{sig_id}_source_row",
                    "unit": f"{sig_id}_unit",
                }
            )
            .reset_index(drop=True)
        )
        merged = pd.merge_asof(
            aligned[["time_s"]],
            sig_df,
            left_on="time_s",
            right_on=f"{sig_id}_orig_time_s",
            direction="nearest",
            tolerance=tolerance_s,
        )
        aligned[sig_id] = merged[sig_id]
        aligned[f"{sig_id}_orig_time_s"] = merged[f"{sig_id}_orig_time_s"]
        aligned[f"{sig_id}_delta_s"] = merged[f"{sig_id}_orig_time_s"] - merged["time_s"]
        aligned[f"{sig_id}_source_row"] = merged[f"{sig_id}_source_row"].astype("Int64")
        aligned[f"{sig_id}_unit"] = merged[f"{sig_id}_unit"]
        unmatched_counts[sig_id] = int(merged[sig_id].isna().sum())

    aligned.attrs = {
        "case_id": case_id,
        "clock_id": clock_id,
        "reference_source_id": reference_source_id,
        "tolerance_s": float(tolerance_s),
        "total_rows": int(len(aligned)),
        "unmatched_counts": unmatched_counts,
    }
    return aligned


def list_cases(observations: pd.DataFrame, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Return a deterministic list of documented cases with safe public metadata."""
    desc_by_case: dict[str, str] = {}
    for src in manifest.get("sources", []):
        cid = src.get("case_id")
        if cid and cid not in desc_by_case:
            desc_by_case[cid] = str(src.get("case_description", ""))

    snap_by_case = manifest.get("snapshot_policy", {}).get("default_channels_by_case", {})
    default_tol = float(manifest.get("alignment_policy", {}).get("default_tolerance_s", 0.0001))

    cases: list[dict[str, Any]] = []
    for case_id in sorted(observations["case_id"].unique().tolist()):
        sub = observations.loc[observations["case_id"] == case_id]
        clocks = sorted(sub["clock_id"].unique().tolist())
        sig_meta = (
            sub[["signal_id", "unit", "source_id", "sheet"]]
            .drop_duplicates()
            .sort_values("signal_id")
            .to_dict(orient="records")
        )
        cases.append(
            {
                "case_id": case_id,
                "case_description": desc_by_case.get(case_id, ""),
                "clock_ids": clocks,
                "clock_id": clocks[0] if len(clocks) == 1 else ",".join(clocks),
                "reference_source_id": get_reference_source_id(manifest, case_id),
                "default_tolerance_s": default_tol,
                "time_start_s": float(sub["time_s"].min()),
                "time_end_s": float(sub["time_s"].max()),
                "observation_count": int(len(sub)),
                "signals": sig_meta,
                "snapshot_channels": list(snap_by_case.get(case_id, [])),
                "data_notice": RESEARCH_DATA_NOTICE,
            }
        )
    return cases


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and inspect GridEvidence source manifest."
    )
    parser.add_argument("--manifest", type=Path, default=Path("data/source_manifest.json"))
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    obs, quality = load_observations(args.manifest)
    cases = list_cases(obs, manifest)
    tol = float(manifest.get("alignment_policy", {}).get("default_tolerance_s", 0.0001))

    print(f"Loaded {quality['retained_rows']} normalised observations across {len(cases)} cases.")
    print(
        f"Quality counters: raw_rows={quality['raw_rows']}, "
        f"dropped_missing_time={quality['dropped_missing_time']}, "
        f"dropped_nonnumeric_value={quality['dropped_nonnumeric_value']}, "
        f"exact_duplicates_removed={quality['exact_duplicates_removed']}"
    )
    for case in cases:
        cid = case["case_id"]
        ref_src = case["reference_source_id"]
        sig_ids = [s["signal_id"] for s in case["signals"]]
        aligned = align_signals(obs, cid, sig_ids, tolerance_s=tol, reference_source_id=ref_src)
        unmatched_nonzero = {k: v for k, v in aligned.attrs["unmatched_counts"].items() if v > 0}
        print(
            f"  Case {cid}: clock={case['clock_id']}, ref_source={ref_src}, "
            f"window=[{case['time_start_s']:.6g}, {case['time_end_s']:.6g}] s, "
            f"signals={len(sig_ids)}, aligned_rows={aligned.attrs['total_rows']}, "
            f"unmatched={unmatched_nonzero}"
        )


if __name__ == "__main__":
    _cli()
