"""Offline unit tests for gridevidence.ingest using synthetic tiny Excel fixtures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from gridevidence.ingest import align_signals, list_cases, load_observations


def _write_xlsx(path: Path, sheets: dict[str, list[list[object]]]) -> str:
    wb = openpyxl.Workbook()
    first = True
    for name, rows in sheets.items():
        ws = wb.active if first else wb.create_sheet(title=name)
        ws.title = name
        first = False
        for row in rows:
            ws.append(row)
    wb.save(path)
    wb.close()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_manifest(path: Path, sources: list[dict], alignment_policy: dict | None = None) -> Path:
    manifest = {
        "manifest_version": "test-1.0",
        "status": "approved_test",
        "alignment_policy": alignment_policy
        or {
            "method": "merge_asof_within_case_and_clock",
            "default_tolerance_s": 0.1,
            "reference_sources_by_case": {},
        },
        "snapshot_policy": {
            "max_channels": 4,
            "samples_per_channel": 32,
            "default_channels_by_case": {},
        },
        "sources": sources,
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def test_preserves_sheet_and_row_provenance(tmp_path: Path) -> None:
    xlsx = tmp_path / "synthetic_ms.xlsx"
    sha = _write_xlsx(
        xlsx,
        {
            "Voltages": [
                [None, "Banner Title", None],
                [None, "Time [ms]", "VC1 [kV]"],
                [None, 0, 640.0],
                [None, 1000, 635.5],
                [None, 2000, 630.0],
            ]
        },
    )
    manifest_path = _write_manifest(
        tmp_path / "manifest.json",
        [
            {
                "source_id": "src_ms",
                "path": "synthetic_ms.xlsx",
                "sha256": sha,
                "source_url": "https://example.invalid/synthetic",
                "licence": "CC-BY-4.0",
                "retrieved_at": "2026-12-23T00:00:00Z",
                "sheet": "Voltages",
                "header_row": 2,
                "case_id": "case_a",
                "case_description": "Synthetic test case A",
                "clock_id": "clock_a",
                "time_column": "Time [ms]",
                "time_unit": "ms",
                "signals": [
                    {"column": "VC1 [kV]", "signal_id": "vc1_kv", "unit": "kV", "notes": "test"}
                ],
            }
        ],
    )

    obs, report = load_observations(manifest_path)

    assert list(obs.columns) == [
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
    assert obs["time_s"].tolist() == pytest.approx([0.0, 1.0, 2.0])
    assert obs["value"].tolist() == pytest.approx([640.0, 635.5, 630.0])
    assert obs["sheet"].tolist() == ["Voltages", "Voltages", "Voltages"]
    # Row 1 is banner, row 2 is header -> data rows are 1-based Excel rows 3, 4, 5
    assert obs["source_row"].tolist() == [3, 4, 5]
    assert report["retained_rows"] == 3
    assert report["dropped_missing_time"] == 0


def test_rejects_unconfirmed_time_unit(tmp_path: Path) -> None:
    xlsx = tmp_path / "bad_unit.xlsx"
    sha = _write_xlsx(xlsx, {"S1": [["Time", "V"], [0, 1.0], [1, 2.0]]})
    manifest_path = _write_manifest(
        tmp_path / "manifest.json",
        [
            {
                "source_id": "src_bad",
                "path": "bad_unit.xlsx",
                "sha256": sha,
                "source_url": "https://example.invalid",
                "licence": "CC-BY-4.0",
                "retrieved_at": "2026-12-23T00:00:00Z",
                "sheet": "S1",
                "header_row": 1,
                "case_id": "case_a",
                "case_description": "Bad unit",
                "clock_id": "clock_a",
                "time_column": "Time",
                "time_unit": "unresolved",
                "signals": [{"column": "V", "signal_id": "v", "unit": "kV", "notes": "test"}],
            }
        ],
    )

    with pytest.raises(ValueError, match="time_unit|unresolved"):
        load_observations(manifest_path)


def test_conflicting_duplicate_raises(tmp_path: Path) -> None:
    xlsx = tmp_path / "dup_conflict.xlsx"
    sha = _write_xlsx(
        xlsx,
        {
            "S1": [
                ["Time [s]", "V [kV]"],
                [0.0, 10.0],
                [0.0, 12.0],  # conflicting duplicate at t = 0.0
            ]
        },
    )
    manifest_path = _write_manifest(
        tmp_path / "manifest.json",
        [
            {
                "source_id": "src_conflict",
                "path": "dup_conflict.xlsx",
                "sha256": sha,
                "source_url": "https://example.invalid",
                "licence": "CC-BY-4.0",
                "retrieved_at": "2026-12-23T00:00:00Z",
                "sheet": "S1",
                "header_row": 1,
                "case_id": "case_a",
                "case_description": "Conflict test",
                "clock_id": "clock_a",
                "time_column": "Time [s]",
                "time_unit": "s",
                "signals": [
                    {"column": "V [kV]", "signal_id": "v_kv", "unit": "kV", "notes": "test"}
                ],
            }
        ],
    )

    with pytest.raises(ValueError, match="Conflicting duplicate"):
        load_observations(manifest_path)


def test_exact_duplicate_is_removed_and_counted(tmp_path: Path) -> None:
    xlsx = tmp_path / "dup_exact.xlsx"
    sha = _write_xlsx(
        xlsx,
        {
            "S1": [
                ["Time [s]", "V [kV]"],
                [0.0, 10.0],
                [0.0, 10.0],  # exact duplicate
                [1.0, 11.0],
            ]
        },
    )
    manifest_path = _write_manifest(
        tmp_path / "manifest.json",
        [
            {
                "source_id": "src_exact_dup",
                "path": "dup_exact.xlsx",
                "sha256": sha,
                "source_url": "https://example.invalid",
                "licence": "CC-BY-4.0",
                "retrieved_at": "2026-12-23T00:00:00Z",
                "sheet": "S1",
                "header_row": 1,
                "case_id": "case_a",
                "case_description": "Exact dup test",
                "clock_id": "clock_a",
                "time_column": "Time [s]",
                "time_unit": "s",
                "signals": [
                    {"column": "V [kV]", "signal_id": "v_kv", "unit": "kV", "notes": "test"}
                ],
            }
        ],
    )

    obs, report = load_observations(manifest_path)
    assert len(obs) == 2
    assert report["exact_duplicates_removed"] == 1


def test_alignment_does_not_cross_case_or_clock() -> None:
    obs = pd.DataFrame(
        [
            {
                "case_id": "case_1",
                "clock_id": "clk_1",
                "time_s": 1.0,
                "signal_id": "sig_a",
                "value": 10.0,
                "unit": "kV",
                "source_id": "s1",
                "sheet": "A",
                "source_row": 2,
            },
            {
                "case_id": "case_1",
                "clock_id": "clk_2",
                "time_s": 1.0,
                "signal_id": "sig_b",
                "value": 20.0,
                "unit": "kA",
                "source_id": "s2",
                "sheet": "B",
                "source_row": 2,
            },
            {
                "case_id": "case_2",
                "clock_id": "clk_1",
                "time_s": 1.0,
                "signal_id": "sig_c",
                "value": 30.0,
                "unit": "MW",
                "source_id": "s3",
                "sheet": "C",
                "source_row": 2,
            },
        ]
    )

    # Cross-clock within same case must raise
    with pytest.raises(ValueError, match="clock"):
        align_signals(obs, "case_1", ["sig_a", "sig_b"], tolerance_s=0.1)

    # Signal from another case with identical timestamp must not join
    with pytest.raises(ValueError, match="Missing signal"):
        align_signals(obs, "case_1", ["sig_a", "sig_c"], tolerance_s=0.1)


def test_alignment_keeps_unmatched_null() -> None:
    obs = pd.DataFrame(
        [
            {
                "case_id": "case_1",
                "clock_id": "clk_1",
                "time_s": 0.0,
                "signal_id": "ref_sig",
                "value": 100.0,
                "unit": "kV",
                "source_id": "ref_src",
                "sheet": "Ref",
                "source_row": 3,
            },
            {
                "case_id": "case_1",
                "clock_id": "clk_1",
                "time_s": 1.0,
                "signal_id": "ref_sig",
                "value": 200.0,
                "unit": "kV",
                "source_id": "ref_src",
                "sheet": "Ref",
                "source_row": 4,
            },
            # Offset within tolerance 0.1 at t=0.02, outside tolerance at t=1.4 (delta=0.4 > 0.1)
            {
                "case_id": "case_1",
                "clock_id": "clk_1",
                "time_s": 0.02,
                "signal_id": "off_sig",
                "value": 5.0,
                "unit": "kA",
                "source_id": "off_src",
                "sheet": "Off",
                "source_row": 3,
            },
            {
                "case_id": "case_1",
                "clock_id": "clk_1",
                "time_s": 1.4,
                "signal_id": "off_sig",
                "value": 9.0,
                "unit": "kA",
                "source_id": "off_src",
                "sheet": "Off",
                "source_row": 4,
            },
        ]
    )

    aligned = align_signals(
        obs,
        case_id="case_1",
        signal_ids=["ref_sig", "off_sig"],
        tolerance_s=0.1,
        reference_source_id="ref_src",
    )

    assert aligned["time_s"].tolist() == pytest.approx([0.0, 1.0])
    assert aligned["off_sig"].iloc[0] == pytest.approx(5.0)
    assert aligned["off_sig_delta_s"].iloc[0] == pytest.approx(0.02)
    assert pd.isna(aligned["off_sig"].iloc[1])
    assert pd.isna(aligned["off_sig_orig_time_s"].iloc[1])
    assert aligned.attrs["unmatched_counts"]["off_sig"] == 1
    assert aligned.attrs["total_rows"] == 2


def test_missing_time_is_counted(tmp_path: Path) -> None:
    xlsx = tmp_path / "missing_time.xlsx"
    sha = _write_xlsx(
        xlsx,
        {
            "S1": [
                ["Time [s]", "V [kV]"],
                [0.0, 10.0],
                [None, 11.0],
                ["not_a_time", 12.0],
                [1.0, "bad_val"],
                [2.0, 13.0],
            ]
        },
    )
    manifest_path = _write_manifest(
        tmp_path / "manifest.json",
        [
            {
                "source_id": "src_missing",
                "path": "missing_time.xlsx",
                "sha256": sha,
                "source_url": "https://example.invalid",
                "licence": "CC-BY-4.0",
                "retrieved_at": "2026-12-23T00:00:00Z",
                "sheet": "S1",
                "header_row": 1,
                "case_id": "case_a",
                "case_description": "Missing time test",
                "clock_id": "clock_a",
                "time_column": "Time [s]",
                "time_unit": "s",
                "signals": [
                    {"column": "V [kV]", "signal_id": "v_kv", "unit": "kV", "notes": "test"}
                ],
            }
        ],
    )

    obs, report = load_observations(manifest_path)

    assert len(obs) == 2
    assert obs["source_row"].tolist() == [2, 6]
    assert report["dropped_missing_time"] == 2
    assert report["dropped_nonnumeric_value"] == 1


def test_list_cases_returns_sorted_metadata() -> None:
    obs = pd.DataFrame(
        [
            {
                "case_id": "case_b",
                "clock_id": "clk_b",
                "time_s": 0.0,
                "signal_id": "s1",
                "value": 1.0,
                "unit": "kV",
                "source_id": "src_b",
                "sheet": "B",
                "source_row": 2,
            },
            {
                "case_id": "case_a",
                "clock_id": "clk_a",
                "time_s": 0.5,
                "signal_id": "s2",
                "value": 2.0,
                "unit": "kA",
                "source_id": "src_a",
                "sheet": "A",
                "source_row": 3,
            },
        ]
    )
    manifest = {
        "alignment_policy": {
            "default_tolerance_s": 0.0001,
            "reference_sources_by_case": {"case_a": {"source_id": "src_a"}},
        },
        "snapshot_policy": {"default_channels_by_case": {"case_a": ["s2"]}},
        "sources": [
            {
                "source_id": "src_b",
                "case_id": "case_b",
                "case_description": "Desc B",
                "clock_id": "clk_b",
            },
            {
                "source_id": "src_a",
                "case_id": "case_a",
                "case_description": "Desc A",
                "clock_id": "clk_a",
            },
        ],
    }
    cases = list_cases(obs, manifest)
    assert [c["case_id"] for c in cases] == ["case_a", "case_b"]
    assert cases[0]["reference_source_id"] == "src_a"
    assert cases[0]["signals"][0]["signal_id"] == "s2"
