# Controlled Time-Series Similarity Benchmark

## Research question

How do classical matching methods behave when the same underlying waveform is
shifted in time, scaled or offset, stretched, corrupted by noise, or affected by
all four transformations?

This is a small **synthetic** sanity-check experiment inspired by transient
event retrieval. The waveforms are mathematical toy signals, not measured power
system events or samples from the Strathclyde EMT simulation workbooks. It does
not add to or change the previously published HVDC/agent empirical benchmark.

## Reproduce

From the repository root, using Python 3.11 (the original project target):

```powershell
python -m unittest discover -s tests -p test_similarity.py -v
python -m gridevidence.similarity --out reports/similarity
```

The module uses only the Python standard library. No model or dataset download
is required. It exports all 480 query-method records with scores for every
candidate, the aggregated JSON, and a dependency-free SVG chart.

## Protocol

- Four dimensionless analytic reference waveforms: short negative dip, long
  negative dip, positive pulse, damped oscillation. One template per family,
  each 96 samples long.
- Five controlled perturbation scenarios, eight seeded repetitions per family
  and scenario: 4 × 5 × 8 = 160 queries. Each inherits its generating template
  label; none is an independently sampled physical event.
- Positive amplitude multiplication (0.45–1.8) and baseline offset
  (-0.35–0.35); signed time shift (6–15% of window); time stretching
  (0.65–1.50); Gaussian noise (standard deviation 0.03–0.15); and combined
  perturbations. No circular wrapping. Seed = 20261223.
- Match every query against all four reference templates using each of the
  three methods, retaining the scores. Choose the smallest distance within a
  method; alphabetical label order breaks exact ties. No model training or
  parameter tuning is performed.
- Top-1 retrieval accuracy = fraction of queries whose nearest reference
  matches their generating family. Analyse by perturbation as well as overall.

## Methods

| Method | Calculation | What this comparison tests |
|---|---|---|
| Raw Euclidean | Square root of summed squared pointwise differences | Sensitive to amplitude, offset and time misalignment |
| Correlation distance | 1 minus Pearson correlation at zero lag | Shape after per-window mean and scale normalisation, still pointwise |
| Z-normalised DTW | Minimum cumulative absolute difference over monotone paths, restricted to ±16 samples, divided by fixed length | Shape with limited elastic temporal alignment |

Correlation uses the same standard definition as [SciPy's correlation
distance](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.correlation.html).
The DTW recurrence is a standard dynamic-programming alignment; this particular
implementation uses an absolute local cost and a constrained band, rather than
assuming the default cost convention of any external library. See
[tslearn's DTW guide](https://tslearn.readthedocs.io/en/stable/user_guide/dtw.html)
and Sakoe & Chiba (1978), *Dynamic programming algorithm optimization for spoken
word recognition*, for methodological background. No external algorithm code
was copied.

This compares three complete distance/preprocessing choices, not a pure
controlled ablation of DTW alignment versus all alternatives. Raw Euclidean
intentionally retains amplitude and offsets. Euclidean distance on z-scored,
equal-length windows would give the same rankings as correlation distance
(up to numerical rounding). A maximum-over-lags cross-correlation alternative
is outside this deliberately small benchmark.

## Observed results

| Scenario | Raw Euclidean | Correlation | Z-normalised DTW |
|---|---:|---:|---:|
| Amplitude & offset | 25/32 (78.1%) | 32/32 (100.0%) | 32/32 (100.0%) |
| Time shift | 28/32 (87.5%) | 18/32 (56.3%) | 32/32 (100.0%) |
| Duration | 31/32 (96.9%) | 31/32 (96.9%) | 31/32 (96.9%) |
| Noise | 32/32 (100.0%) | 32/32 (100.0%) | 32/32 (100.0%) |
| Combined | 20/32 (62.5%) | 15/32 (46.9%) | 31/32 (96.9%) |
| **Overall** | **136/160 (85.0%)** | **128/160 (80.0%)** | **158/160 (98.8%)** |

![Example perturbations and scenario results](results.svg)

DTW retrieved more correct generating families overall in this fixed synthetic
experiment, particularly for shifted and combined queries. The zero-lag
correlation baseline performed well on isolated amplitude/offset changes, as
expected from its normalisation. All methods retrieved the noise-only queries
correctly at the selected noise levels.

Two DTW failures remain in the recorded results. Both were labelled long-dip
queries retrieved as short dips (`long_dip/duration/4` and
`long_dip/combined/4`); their respective stretch factors were about 0.669
and 0.730. This illustrates why duration may be a meaningful distinguishing
feature that should not always be treated as a nuisance.

## Reuse and limitations

The three distance functions can be reused with finite, non-constant,
equal-length windows of genuinely comparable signals. For example, the
existing GridEvidence ingestion pipeline (`gridevidence.ingest.load_observations`
and `align_signals`) supplies time-aligned research-simulation signal arrays.
Before using those in this module, select comparable channels/windows,
check their units and sampling cadence, handle missing values explicitly,
and extract equal-length windows. The following example illustrates the API
using toy arrays only:

```python
from gridevidence.similarity import compare_signals

scores = compare_signals([0, 0, 1, 1, 0], [0, 1, 1, 0, 0])
print(scores)  # smaller scores mean greater similarity within each method
```

No real workbook was available to this extension's validation environment;
cross-case simulation matching, anomaly detection, real-event labels,
multivariate extensions, station-to-station generalisation, and learned
representations remain unverified. Scores across methods have different
scales and are not directly comparable. Normalisation can remove physical
amplitude information, and elastic alignment can hide real duration
differences. The four synthetic templates are intentionally limited;
the results do not establish fault classification performance or industrial
deployment readiness.

## Artifacts

- [Retrieval results (CSV)](retrieval_results.csv): every query-method outcome
  and all four reference distances.
- [Summary (JSON)](summary.json): aggregated counts and configuration.
- [Chart (SVG)](results.svg): selected waveform examples and scenario accuracy.
- [Implementation](../../gridevidence/similarity.py) and
  [tests](../../tests/test_similarity.py).
