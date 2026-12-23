"""Offline unit tests for gridevidence.analysis."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from gridevidence.analysis import build_raw_snapshot, case_context, signal_features


def _sample_observations() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "case_id": "case_x",
                "clock_id": "clk_x",
                "time_s": 0.0,
                "signal_id": "v_kv",
                "value": 1.0,
                "unit": "kV",
                "source_id": "src_x",
                "sheet": "Voltages",
                "source_row": 3,
            },
            {
                "case_id": "case_x",
                "clock_id": "clk_x",
                "time_s": 0.5,
                "signal_id": "v_kv",
                "value": 2.0,
                "unit": "kV",
                "source_id": "src_x",
                "sheet": "Voltages",
                "source_row": 4,
            },
            {
                "case_id": "case_x",
                "clock_id": "clk_x",
                "time_s": 1.0,
                "signal_id": "v_kv",
                "value": 3.0,
                "unit": "kV",
                "source_id": "src_x",
                "sheet": "Voltages",
                "source_row": 5,
            },
        ]
    )


def test_known_feature_values() -> None:
    obs = _sample_observations()
    res = signal_features(obs, "case_x", "v_kv", 0.0, 1.0)

    assert res["status"] == "ok"
    assert res["unit"] == "kV"
    assert res["sample_count"] == 3
    assert res["min"] == pytest.approx(1.0)
    assert res["max"] == pytest.approx(3.0)
    assert res["mean"] == pytest.approx(2.0)
    assert res["peak_to_peak"] == pytest.approx(2.0)
    assert res["rms"] == pytest.approx(math.sqrt(14.0 / 3.0))
    assert res["time_of_min_s"] == pytest.approx(0.0)
    assert res["time_of_max_s"] == pytest.approx(1.0)
    assert res["source_row_range"] == "3-5"
    assert res["evidence_id"] == "calc:case_x:v_kv:0-1"


def test_empty_window_insufficient() -> None:
    obs = _sample_observations()
    res = signal_features(obs, "case_x", "v_kv", 5.0, 6.0)

    assert res["status"] == "insufficient_evidence"
    assert res["sample_count"] == 0
    assert res["evidence_id"].startswith("calc:case_x:v_kv:")


def test_incompatible_unit_rejected() -> None:
    obs = _sample_observations()
    obs.loc[2, "unit"] = "V"

    with pytest.raises(ValueError, match="Incompatible units"):
        signal_features(obs, "case_x", "v_kv", 0.0, 1.0)


@pytest.mark.parametrize(
    ("start_s", "end_s"),
    [
        (float("nan"), 1.0),
        (0.0, float("inf")),
        (1.0, 0.0),
    ],
)
def test_non_finite_or_reversed_window_rejected(start_s: float, end_s: float) -> None:
    obs = _sample_observations()
    with pytest.raises(ValueError, match="finite|start_s"):
        signal_features(obs, "case_x", "v_kv", start_s, end_s)


def test_event_provenance_is_derived() -> None:
    obs = _sample_observations()
    manifest = {
        "alignment_policy": {"default_tolerance_s": 0.0001, "reference_sources_by_case": {}},
        "snapshot_policy": {"default_channels_by_case": {"case_x": ["v_kv"]}},
        "sources": [
            {
                "source_id": "src_x",
                "case_id": "case_x",
                "case_description": "Synthetic neutral case",
                "clock_id": "clk_x",
            }
        ],
    }

    ctx = case_context(obs, manifest, "case_x")
    assert ctx["case_id"] == "case_x"
    assert len(ctx["derived_events"]) == 2
    for ev in ctx["derived_events"]:
        assert ev["source_type"] == "derived"
        assert ev["rule"] in {"observed_min", "observed_max"}
        assert ev["evidence_id"].startswith("evt:case_x:v_kv:")
        assert ev["unit"] == "kV"


def test_raw_snapshot_uniform_bounds() -> None:
    rows = [
        {
            "case_id": "case_x",
            "clock_id": "clk_x",
            "time_s": i * 0.01,
            "signal_id": "v_kv",
            "value": float(i),
            "unit": "kV",
            "source_id": "src_x",
            "sheet": "Voltages",
            "source_row": i + 3,
        }
        for i in range(100)
    ]
    obs = pd.DataFrame(rows)
    manifest = {
        "snapshot_policy": {
            "max_channels": 4,
            "samples_per_channel": 32,
            "default_channels_by_case": {"case_x": ["v_kv"]},
        }
    }
    snap = build_raw_snapshot(obs, manifest, "case_x")
    assert len(snap["channels"]) == 1
    ch = snap["channels"][0]
    assert len(ch["samples"]) == 32
    assert ch["samples"][0]["time_s"] == pytest.approx(0.0)
    assert ch["samples"][-1]["time_s"] == pytest.approx(0.99)
    assert ch["evidence_id"] == "raw:case_x:v_kv"
