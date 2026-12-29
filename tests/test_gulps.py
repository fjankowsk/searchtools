import unittest

import numpy as np

from stools.gulps import iter_gulps
from stools.stats import running_median


class TestGulps(unittest.TestCase):
    def test_split_overlap_at_midpoint(self):
        self.assertEqual(
            list(iter_gulps(117, gulp=50, overlap=10)),
            [
                (0, 50, slice(0, 45)),
                (40, 50, slice(5, 45)),
                (80, 37, slice(5, 37)),
            ],
        )

    def test_scrunch_preserves_sample_groups(self):
        # Include short files, exact boundaries and incomplete final groups.
        for factor in (1, 2, 3, 4):
            for overlap in (0, 1, 4, 7):
                for size in (5, 24, 25, 44, 48, 73):
                    with self.subTest(size=size, overlap=overlap, factor=factor):
                        samples = np.arange(size)
                        output = []
                        for start, count, keep in iter_gulps(size, 24, overlap, factor):
                            self.assertLessEqual(start + count, size)
                            chunk = samples[start : start + count][keep]
                            self.assertGreater(chunk.size, 0)
                            output.extend(chunk.reshape(-1, factor))
                        expected = samples[: size - size % factor].reshape(-1, factor)
                        np.testing.assert_array_equal(output, expected)

    def test_running_median_across_boundaries(self):
        samples = np.random.default_rng(42).normal(size=117)
        params = {"window": 10}
        pieces = [
            running_median(samples[start : start + count], params)[keep]
            for start, count, keep in iter_gulps(len(samples), 50, 10)
        ]
        np.testing.assert_array_equal(
            np.concatenate(pieces), running_median(samples, params)
        )

    def test_invalid_overlap(self):
        for overlap in (-1, 19, 20):
            with self.assertRaises(ValueError):
                list(iter_gulps(60, 20, overlap, tscrunch=2))

    def test_invalid_scrunch_factor(self):
        for factor in (0, -1, 3):
            with self.assertRaises(ValueError):
                list(iter_gulps(60, 20, 4, tscrunch=factor))
