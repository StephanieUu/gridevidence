"""Small, deterministic benchmark of three time-series matching methods.

The generated waveforms are controlled synthetic examples, not HVDC recordings.
This module is independent of GridEvidence's agent and uses only the standard
library. Distance functions can also compare equal-length, finite signal windows.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections.abc import Sequence
from pathlib import Path

SEED = 20261223
SAMPLES = 96
REPEATS = 8
DTW_WINDOW = 16
FAMILIES = ("short_dip", "long_dip", "positive_pulse", "damped_oscillation")
SCENARIOS = ("amplitude_offset", "time_shift", "duration", "noise", "combined")
METHODS = ("euclidean", "correlation", "dtw")


def _values(signal: Sequence[float]) -> list[float]:
    values = [float(value) for value in signal]
    if len(values) < 2 or not all(math.isfinite(value) for value in values):
        raise ValueError("A signal needs at least two finite samples.")
    return values


def _pair(
    first: Sequence[float], second: Sequence[float]
) -> tuple[list[float], list[float]]:
    a, b = _values(first), _values(second)
    if len(a) != len(b):
        raise ValueError("Use equal-length, equally sampled signal windows.")
    return a, b


def _zscore(values: list[float]) -> list[float]:
    mean = sum(values) / len(values)
    std = math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))
    if std <= 1e-12:
        raise ValueError("Shape comparison requires non-constant signals.")
    return [(value - mean) / std for value in values]


def euclidean_distance(first: Sequence[float], second: Sequence[float]) -> float:
    """Raw Euclidean distance: compare samples at the same time index."""
    a, b = _pair(first, second)
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def correlation_distance(first: Sequence[float], second: Sequence[float]) -> float:
    """1 - Pearson correlation: zero-lag shape comparison, scale invariant."""
    a, b = _pair(first, second)
    a, b = _zscore(a), _zscore(b)
    r = sum(x * y for x, y in zip(a, b)) / len(a)
    return 1.0 - max(-1.0, min(1.0, r))


def dtw_distance(
    first: Sequence[float], second: Sequence[float], *, window: int = DTW_WINDOW
) -> float:
    """Z-normalised, band-limited DTW with absolute local cost.

    Each cell accumulates cost from its cheapest predecessor. The fixed sample
    count normalises the final accumulated cost for comparable-length windows.
    """
    a, b = _pair(first, second)
    if not isinstance(window, int) or window < 0:
        raise ValueError("DTW window must be a non-negative integer.")
    a, b = _zscore(a), _zscore(b)
    n = len(a)
    previous = [0.0] + [math.inf] * n
    for i, x in enumerate(a, start=1):
        current = [math.inf] * (n + 1)
        for j in range(max(1, i - window), min(n, i + window) + 1):
            cost = abs(x - b[j - 1])
            current[j] = cost + min(previous[j], current[j - 1], previous[j - 1])
        previous = current
    return previous[n] / n


def compare_signals(
    first: Sequence[float], second: Sequence[float]
) -> dict[str, float]:
    """Return all three distances (smaller means more similar within a method)."""
    return {
        "euclidean": euclidean_distance(first, second),
        "correlation": correlation_distance(first, second),
        "dtw": dtw_distance(first, second),
    }


def _waveform(family: str, t: float) -> float:
    """Analytic, dimensionless toy waveforms; family labels are generated."""
    if family == "short_dip":
        return -math.exp(-0.5 * ((t - 0.45) / 0.055) ** 2)
    if family == "long_dip":
        return -math.exp(-0.5 * ((t - 0.45) / 0.115) ** 2)
    if family == "positive_pulse":
        return math.exp(-0.5 * ((t - 0.45) / 0.070) ** 2)
    if family == "damped_oscillation":
        elapsed = t - 0.35
        if elapsed < 0:
            return 0.0
        return math.exp(-8 * elapsed) * math.sin(2 * math.pi * 8 * elapsed)
    raise ValueError(f"Unknown synthetic family: {family}")


def waveform(
    family: str,
    *,
    amplitude: float = 1.0,
    offset: float = 0.0,
    shift: float = 0.0,
    stretch: float = 1.0,
    noise_std: float = 0.0,
    rng: random.Random | None = None,
) -> list[float]:
    """Apply controlled perturbations to a template without circular wrapping."""
    if stretch <= 0 or amplitude <= 0 or noise_std < 0:
        raise ValueError("Amplitude/stretch must be positive and noise non-negative.")
    if noise_std > 0 and rng is None:
        raise ValueError("Pass a seeded random generator when adding noise.")
    result = []
    for index in range(SAMPLES):
        t = index / (SAMPLES - 1)
        warped_t = (t - 0.45 - shift) / stretch + 0.45
        noise = rng.gauss(0, noise_std) if noise_std > 0 and rng is not None else 0.0
        result.append(amplitude * _waveform(family, warped_t) + offset + noise)
    return result


def _perturbation(scenario: str, rng: random.Random) -> dict[str, float]:
    parameters = {
        "amplitude": 1.0, "offset": 0.0, "shift": 0.0, "stretch": 1.0, "noise_std": 0.0
    }
    if scenario in ("amplitude_offset", "combined"):
        parameters["amplitude"] = rng.uniform(0.45, 1.8)
        parameters["offset"] = rng.uniform(-0.35, 0.35)
    if scenario in ("time_shift", "combined"):
        parameters["shift"] = rng.choice((-1, 1)) * rng.uniform(0.06, 0.15)
    if scenario in ("duration", "combined"):
        parameters["stretch"] = rng.uniform(0.65, 1.50)
    if scenario in ("noise", "combined"):
        parameters["noise_std"] = rng.uniform(0.03, 0.15)
    return parameters


def run_benchmark() -> tuple[list[dict], dict, dict[str, list[float]]]:
    """Each generated query retrieves one of four fixed reference templates."""
    rng = random.Random(SEED)
    references = {family: waveform(family) for family in FAMILIES}
    rows = []
    examples = {}
    for family in FAMILIES:
        for scenario in SCENARIOS:
            for repeat in range(REPEATS):
                params = _perturbation(scenario, rng)
                query = waveform(family, rng=rng, **params)
                example_id = f"{family}/{scenario}/{repeat + 1}"
                if family == "short_dip" and repeat == 0:
                    examples[scenario] = query
                distances = {
                    ref: compare_signals(query, values) for ref, values in references.items()
                }
                for method in METHODS:
                    # Deterministic tie-breaking; retain score for every candidate.
                    ranked = sorted(FAMILIES, key=lambda ref: (distances[ref][method], ref))
                    predicted = ranked[0]
                    rows.append({
                        "query_id": example_id, "family": family, "scenario": scenario,
                        **params, "method": method, "predicted_family": predicted,
                        "correct": int(predicted == family),
                        **{ref: distances[ref][method] for ref in FAMILIES},
                    })

    def score(subset: list[dict]) -> dict:
        return {"correct": sum(row["correct"] for row in subset), "total": len(subset)}

    summary = {
        "data": "controlled synthetic waveforms; not operational or EMT simulation recordings",
        "seed": SEED,
        "samples": SAMPLES,
        "repeats_per_family_scenario": REPEATS,
        "reference_families": list(FAMILIES),
        "dtw_window_samples": DTW_WINDOW,
        "query_count": len(FAMILIES) * len(SCENARIOS) * REPEATS,
        "overall": {
            method: score([row for row in rows if row["method"] == method])
            for method in METHODS
        },
        "by_scenario": {
            scenario: {
                method: score([
                    row for row in rows
                    if row["scenario"] == scenario and row["method"] == method
                ])
                for method in METHODS
            }
            for scenario in SCENARIOS
        },
    }
    return rows, summary, {"reference": references["short_dip"], **examples}


def _svg(summary: dict, examples: dict[str, list[float]]) -> str:
    """Create a small, dependency-free chart for the committed benchmark."""
    colours = {"euclidean": "#64748b", "correlation": "#087f8c", "dtw": "#c26722"}
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="820" height="510" '
        'viewBox="0 0 820 510" role="img" aria-labelledby="title description">',
        '<title id="title">Synthetic time-series matching results</title>',
        '<desc id="description">Example perturbations and top-1 retrieval accuracy '
        'by scenario for three methods.</desc>',
        '<rect width="820" height="510" fill="#ffffff"/>',
        '<g font-family="Arial,sans-serif" fill="#172334" font-size="13">',
        '<text x="35" y="28" font-size="20" font-weight="bold">'
        'Controlled waveform similarity benchmark</text>',
        '<text x="35" y="49" fill="#526075">Dimensionless synthetic signals; '
        'not electrical measurements</text>',
    ]
    reference = examples["reference"]
    for index, scenario in enumerate(("time_shift", "combined")):
        x0 = 35 + index * 392
        samples = examples[scenario]
        lo, hi = min(reference + samples), max(reference + samples)
        span = hi - lo or 1.0

        def points(values: list[float]) -> str:
            return " ".join(
                f"{x0 + 355*i/(len(values)-1):.2f},{164-91*(v-lo)/span:.2f}"
                for i, v in enumerate(values)
            )

        parts.append(f'<rect x="{x0}" y="67" width="355" height="104" '
                     'fill="#f3f6f9" stroke="#d7dee6"/>')
        for values, colour in ((reference, "#64748b"), (samples, "#c26722")):
            parts.append(f'<polyline points="{points(values)}" fill="none" '
                         f'stroke="{colour}" stroke-width="2"/>')
        parts.append(f'<text x="{x0}" y="190" font-weight="bold">'
                     f'{scenario.replace("_", " ").capitalize()}</text>')
    parts.extend([
        '<line x1="35" y1="211" x2="61" y2="211" stroke="#64748b" stroke-width="3"/>',
        '<text x="67" y="215">Reference</text>',
        '<line x1="160" y1="211" x2="186" y2="211" stroke="#c26722" stroke-width="3"/>',
        '<text x="192" y="215">Perturbed query</text>',
        '<text x="35" y="252" font-size="17" font-weight="bold">'
        'Top-1 retrieval accuracy by perturbation</text>',
    ])
    for index, method in enumerate(METHODS):
        x = 430 + index * 120
        parts.append(f'<rect x="{x}" y="238" width="12" height="12" fill="{colours[method]}"/>')
        parts.append(f'<text x="{x+17}" y="249">{method}</text>')
    graph_left, graph_width = 185, 555
    for pct in range(0, 101, 25):
        x = graph_left + graph_width * pct / 100
        parts.append(f'<line x1="{x}" y1="276" x2="{x}" y2="470" stroke="#e0e5eb"/>')
        parts.append(f'<text x="{x}" y="488" text-anchor="middle">{pct}%</text>')
    for i, scenario in enumerate(SCENARIOS):
        y = 282 + i * 38
        parts.append(f'<text x="35" y="{y+17}">{scenario.replace("_", " ")}</text>')
        for j, method in enumerate(METHODS):
            record = summary["by_scenario"][scenario][method]
            pct = 100 * record["correct"] / record["total"]
            width = graph_width * pct / 100
            parts.append(f'<rect x="{graph_left}" y="{y+j*10}" width="{width:.2f}" '
                         f'height="8" fill="{colours[method]}"/>')
    parts.append('</g></svg>')
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports/similarity"))
    args = parser.parse_args()
    rows, summary, examples = run_benchmark()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "retrieval_results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out / "results.svg").write_text(_svg(summary, examples), encoding="utf-8")
    print(f"Synthetic queries: {summary['query_count']}; comparison records: {len(rows)}")
    for method, result in summary["overall"].items():
        print(f"{method}: {result['correct']}/{result['total']} top-1 correct")


if __name__ == "__main__":
    main()
