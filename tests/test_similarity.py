"""Offline unit tests for the controlled-synthetic similarity benchmark."""

import math
import random
import unittest

from gridevidence.similarity import (
    FAMILIES,
    METHODS,
    REPEATS,
    SCENARIOS,
    compare_signals,
    correlation_distance,
    dtw_distance,
    euclidean_distance,
    run_benchmark,
    waveform,
)


class SimilarityTests(unittest.TestCase):
    def test_identity(self):
        for distance in compare_signals([0, 2, 1, 0], [0, 2, 1, 0]).values():
            self.assertAlmostEqual(distance, 0.0)

    def test_euclidean_known_values(self):
        self.assertAlmostEqual(euclidean_distance([0, 0], [3, 4]), 5.0)

    def test_correlation_is_invariant_to_positive_scale_and_offset(self):
        a = [0, 1, 3, 0]
        b = [2 * value + 5 for value in a]
        self.assertAlmostEqual(correlation_distance(a, b), 0.0)
        self.assertAlmostEqual(dtw_distance(a, b), 0.0)
        self.assertGreater(euclidean_distance(a, b), 0.0)

    def test_inverted_shape(self):
        self.assertAlmostEqual(correlation_distance([0, 1, 2], [0, -1, -2]), 2.0)

    def test_dtw_can_align_shifted_waveform(self):
        a, b = [0, 0, 1, 1, 0], [0, 1, 1, 0, 0]
        self.assertAlmostEqual(dtw_distance(a, b, window=1), 0.0)
        self.assertGreater(dtw_distance(a, b, window=0), 0.0)
        self.assertGreater(correlation_distance(a, b), 0.0)

    def test_symmetry(self):
        a, b = [0, 0, 1, 2, 0], [0, 2, 1, 0, 0]
        for method in METHODS:
            self.assertAlmostEqual(compare_signals(a, b)[method], compare_signals(b, a)[method])

    def test_invalid_inputs(self):
        for function in (euclidean_distance, correlation_distance, dtw_distance):
            for a, b in (([0], [0]), ([0, 1], [1, 2, 3]), ([0, math.nan], [1, 2])):
                with self.subTest(method=function.__name__, a=a, b=b):
                    with self.assertRaises(ValueError):
                        function(a, b)
        for function in (correlation_distance, dtw_distance):
            with self.assertRaises(ValueError):
                function([1, 1, 1], [0, 1, 2])
        with self.assertRaises(ValueError):
            dtw_distance([0, 1], [1, 0], window=-1)

    def test_seeded_noise_is_reproducible(self):
        first = waveform("short_dip", noise_std=0.1, rng=random.Random(12))
        second = waveform("short_dip", noise_std=0.1, rng=random.Random(12))
        self.assertEqual(first, second)
        self.assertNotEqual(first, waveform("short_dip"))

    def test_benchmark_accounting(self):
        rows, summary, _ = run_benchmark()
        count = len(FAMILIES) * len(SCENARIOS) * REPEATS
        self.assertEqual(summary["query_count"], count)
        self.assertEqual(len(rows), count * len(METHODS))
        self.assertEqual(len({(row["query_id"], row["method"]) for row in rows}), len(rows))
        for method in METHODS:
            self.assertEqual(summary["overall"][method]["total"], count)
            self.assertEqual(
                summary["overall"][method]["correct"],
                sum(row["correct"] for row in rows if row["method"] == method),
            )
        for row in rows:
            self.assertEqual(row["correct"], int(row["family"] == row["predicted_family"]))
            self.assertEqual(
                row["predicted_family"], min(FAMILIES, key=lambda ref: (row[ref], ref))
            )


if __name__ == "__main__":
    unittest.main()
