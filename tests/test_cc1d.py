import ast
import pathlib
import unittest

import numpy as np

from stools.cc1d import cross_correlate_1d, normalized_cross_correlate_1d


def _direct_correlate_1d(x, h, mode="same"):
    """Reference brute-force coherent sum of per-channel 1D cross-correlations."""
    acc = np.sum(
        [np.correlate(x[c], h[c], mode=mode) for c in range(x.shape[0])],
        axis=0,
    )
    return acc


def _dispersive_impulse(nchan, nsamp, center):
    """Synthetic dispersive boxcar impulse resembling intrachannel DM smearing."""
    template = np.zeros((nchan, nsamp), dtype=np.float64)
    for c in range(nchan):
        half_width = 1 + int(c * 4 / max(1, nchan - 1))
        lo = max(0, center - half_width)
        hi = min(nsamp, center + half_width + 1)
        template[c, lo:hi] = 1.0
    return template


class TestCrossCorrelate1D(unittest.TestCase):
    def test_matches_direct_np_correlate_all_modes(self):
        rng = np.random.default_rng(42)
        for nx, nh in ((16, 7), (16, 8), (15, 15), (7, 16)):
            x = rng.standard_normal((6, nx))
            h = rng.standard_normal((6, nh))
            for mode in ("full", "same", "valid"):
                got = cross_correlate_1d(x, h, mode=mode)
                want = _direct_correlate_1d(x, h, mode=mode)
                np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)

    def test_matches_complex_direct_np_correlate(self):
        rng = np.random.default_rng(7)
        x = rng.standard_normal((4, 17)) + 1j * rng.standard_normal((4, 17))
        h = rng.standard_normal((4, 9)) + 1j * rng.standard_normal((4, 9))
        for mode in ("full", "same", "valid"):
            got = cross_correlate_1d(x, h, mode=mode)
            want = _direct_correlate_1d(x, h, mode=mode)
            np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)

    def test_matches_zero_frequency_shift_slice_of_2d_correlation(self):
        rng = np.random.default_rng(123)
        nchan, nsamp, ntemp = 8, 24, 11
        x = rng.standard_normal((nchan, nsamp))
        h = rng.standard_normal((nchan, ntemp))
        got = cross_correlate_1d(x, h, mode="same")
        # Zero frequency shift means channel c correlates only with channel c.
        want = np.zeros(nsamp, dtype=np.float64)
        h_mid = ntemp // 2
        for idx in range(nsamp):
            shift = idx - h_mid
            total = 0.0
            for j in range(ntemp):
                xi = j + shift
                if 0 <= xi < nsamp:
                    total += float(np.dot(x[:, xi], h[:, j]))
            want[idx] = total
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)

    def test_recovers_emission_and_absorption_impulses_without_gaussian_window(self):
        rng = np.random.default_rng(99)
        nchan, nsamp = 32, 128
        template = _dispersive_impulse(nchan, nsamp, nsamp // 2)
        for sign, target in ((1.0, 20), (1.0, 64), (-1.0, 105), (1.0, 8), (-1.0, 119)):
            with self.subTest(sign=sign, target=target):
                signal = _dispersive_impulse(nchan, nsamp, target)
                data = rng.normal(0.0, 0.5, size=(nchan, nsamp)) + sign * 4.0 * signal
                corr = normalized_cross_correlate_1d(data, template)
                self.assertEqual(corr.shape, (nsamp,))
                self.assertTrue(np.all(np.isfinite(corr)))
                self.assertEqual(int(np.argmax(corr)), target)
                self.assertGreater(float(corr[target]), 0.5)

    def test_edge_dc_offset_does_not_create_false_peak(self):
        rng = np.random.default_rng(11)
        nchan, nsamp = 16, 96
        template = _dispersive_impulse(nchan, nsamp, nsamp // 2)
        target = 48
        data = 500.0 + rng.normal(0.0, 0.5, size=(nchan, nsamp))
        data += 4.0 * _dispersive_impulse(nchan, nsamp, target)
        corr = normalized_cross_correlate_1d(data, template)
        self.assertTrue(np.all(np.isfinite(corr)))
        self.assertEqual(int(np.argmax(corr)), target)

    def test_degenerate_inputs_and_validation(self):
        zeros = np.zeros((4, 16))
        ones = np.ones((4, 16))
        self.assertTrue(np.all(normalized_cross_correlate_1d(zeros, ones) == 0.0))
        self.assertTrue(np.all(normalized_cross_correlate_1d(ones, zeros) == 0.0))
        self.assertTrue(np.all(normalized_cross_correlate_1d(ones, ones) == 0.0))

        with self.assertRaises(ValueError):
            cross_correlate_1d(np.zeros((4, 8)), np.zeros((5, 8)))
        with self.assertRaises(ValueError):
            cross_correlate_1d(np.zeros(8), np.zeros((4, 8)))
        with self.assertRaises(ValueError):
            cross_correlate_1d(np.zeros((4, 8)), np.zeros((4, 8)), mode="invalid")
        with self.assertRaises(ValueError):
            normalized_cross_correlate_1d(np.zeros((4, 8)), np.zeros((5, 8)))

    def test_convert_data_uses_coherent_1d_without_gaussian_window(self):
        path = pathlib.Path(__file__).resolve().parent.parent / "stools" / "apps" / "convert_data.py"
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        self.assertIn("normalized_cross_correlate_1d", source)
        self.assertNotIn("cross_correlate_2d", source)
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "get_impulse_template"
        ]
        self.assertEqual(len(calls), 1)
        window_kw = next(kw for kw in calls[0].keywords if kw.arg == "window")
        self.assertIsInstance(window_kw.value, ast.Constant)
        self.assertIs(window_kw.value.value, False)


if __name__ == "__main__":
    unittest.main()
