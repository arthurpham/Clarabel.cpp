"""Accuracy and balanced sampling controls for the native QP comparison."""
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

from native_qp import adaptive_repeats, audit, measure


class AuditTest(unittest.TestCase):
    # P is upper triangular. The first constraint is an equality, the
    # second has a positive multiplier and the third has positive slack.
    problem = (sp.csc_matrix([[2., 1.], [0., 2.]]), np.array([-4., -6.]),
               sp.csc_matrix([[1., 0.], [0., 1.], [1., 1.]]),
               np.array([1., 2., 4.]), 1)
    stats = ("Solved", -9., 0., 0., 5, .001)

    def check_solution(self, x=(1., 2.), z=(0., 1., 0.), s=(0., 0., 1.)):
        return audit(self.problem, (self.stats, np.array(x), np.array(z), np.array(s)))

    def test_exact_solution(self):
        self.assertEqual(self.check_solution()["checked"], 1)

    def test_unchanged_reported_residuals(self):
        for change in (dict(x=(1., 1.5)), dict(z=(0., .5, 0.)),
                       dict(z=(0., 1., -1e-15)), dict(s=(1e-15, 0., 1.)),
                       dict(s=(0., -1e-15, 1.)), dict(s=(0., 0., .99)),
                       dict(s=(0., np.nan, 1.))):
            with self.subTest(**change):
                result = self.check_solution(**change)
                self.assertEqual(result["reported_ok"], 1)
                self.assertEqual(result["checked"], 0)

    def test_incomplete_slack(self):
        with self.assertRaises(ValueError):
            self.check_solution(s=(0., 0.))

    def test_auto_counts(self):
        for seconds in (.0001, .001, .015, .1, .5, 1., 120.):
            count = adaptive_repeats(seconds)
            self.assertGreaterEqual(count, 4)
            self.assertEqual(count % 2, 0)

    def test_measurement_order(self):
        for rust_first in (True, False):
            with self.subTest(rust_first=rust_first):
                order = []
                times = {"cpp": iter([2., .1, .3, .7, .5]),
                         "rust": iter([.1, .2, .4, .6, .8])}

                def sample(name):
                    order.append(name)
                    return (self.stats[:-1] + (next(times[name]),),
                            np.array([1., 2.]), np.array([0., 1., 0.]),
                            np.array([0., 0., 1.]))

                child = SimpleNamespace(stdin=StringIO())
                with patch("native_qp.send_problem"), \
                        patch("native_qp.solve_cpp", lambda *_: sample("cpp")), \
                        patch("native_qp.solve_rust", lambda *_: sample("rust")):
                    row = measure(child, child, self.problem, rust_first, None)
                warmup = ["rust", "cpp"] if rust_first else ["cpp", "rust"]
                self.assertEqual(order, warmup + (warmup[::-1] + warmup) * 2)
                self.assertEqual(row["first"], warmup[1])
                self.assertEqual(row["samples"], 4)
                self.assertEqual(row["cpp_samples_seconds"], "0.1 0.3 0.7 0.5")
                self.assertEqual(row["rust_samples_seconds"], "0.2 0.4 0.6 0.8")
                self.assertAlmostEqual(row["cpp_over_rust"], .8)

    def test_inconsistent_repeat(self):
        x, z = np.array([1., 2.]), np.array([0., 1., 0.])
        exact = self.stats, x, z, np.array([0., 0., 1.])
        wrong = self.stats, x, z, np.array([0., 0., .9])
        child = SimpleNamespace(stdin=StringIO())
        with patch("native_qp.send_problem"), \
                patch("native_qp.solve_cpp", side_effect=[exact, exact, wrong]), \
                patch("native_qp.solve_rust", return_value=exact):
            with self.assertRaisesRegex(RuntimeError, "Inconsistent repeated cpp solve"):
                measure(child, child, self.problem, False, 2)


if __name__ == "__main__":
    unittest.main()
