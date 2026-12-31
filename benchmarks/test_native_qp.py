"""Negative controls for the accuracy gate in the native QP comparison."""
import unittest

import numpy as np
import scipy.sparse as sp

from native_qp import audit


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


if __name__ == "__main__":
    unittest.main()
