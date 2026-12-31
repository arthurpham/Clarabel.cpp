"""Accuracy and balanced sampling controls for the native comparisons."""
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import conic
import native32
from timing_stats import paired_interval
from native_qp import absolute_errors, adaptive_repeats, audit, measure


class TimingTest(unittest.TestCase):
    def test_orders_stay_together(self):
        # The second solver always starts with a warm cache. Resampling
        # the two orders independently would create spurious variation.
        a = [1., 9.] * 12
        b = [8., 2.] * 12
        self.assertEqual(paired_interval(a, b), (1., 1.))
        self.assertEqual(paired_interval(a, np.multiply(b, 2)), (.5, .5))

    def test_same_cycles_for_both_solvers(self):
        a = np.repeat(np.arange(1., 13.), 2)
        self.assertEqual(paired_interval(a, 4 * a), (.25, .25))
        result = paired_interval(a, np.ones_like(a))
        self.assertLess(result[0], np.median(a))
        self.assertGreater(result[1], np.median(a))
        self.assertEqual(result, paired_interval(a, np.ones_like(a)))

    def test_short_or_unbalanced_samples(self):
        self.assertEqual(paired_interval([1.] * 8, [2.] * 8), (None, None))
        for a, b in (([1.], [1.]), ([1.] * 4, [1.] * 2),
                     ([1.] * 4, [-1.] * 4),
                     ([1.] * 12, [0.] * 12), ([float("nan")] * 12, [1.] * 12)):
            with self.assertRaises(ValueError):
                paired_interval(a, b)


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
        errors = absolute_errors(self.problem, np.array([1., 2.]),
                                 np.array([0., 1., 0.]), np.array([0., 0., 1.]))
        self.assertEqual(max(errors.values()), 0.)

    def test_exact_cancellation(self):
        # A left-to-right binary64 sum loses the middle term.
        t = 2.**80
        p = sp.csc_matrix((3, 3))
        a = sp.csc_matrix(np.ones((3, 3)))
        problem = (p, np.zeros(3), a, np.array([1., 3., 1.]), 1)
        x = np.array([t, 1., -t])
        z = np.array([t, 2., -t])
        s = np.array([0., 2., 0.])
        errors = absolute_errors(problem, x, z, s)
        self.assertEqual(errors, dict(absolute_feasibility=0.,
                                      absolute_stationarity=2.,
                                      absolute_slack_equation=0.,
                                      small_row_violation=0.))
        x[1] += .5
        s[2] += 1.
        errors = absolute_errors(problem, x, z, s)
        self.assertEqual(errors["absolute_feasibility"], .5)
        self.assertEqual(errors["absolute_slack_equation"], 1.5)

    def test_exact_product_error(self):
        # (1+d)(1-d) rounds to 1 in binary64.
        d = 2.**-30
        problem = (sp.csc_matrix([[1.+d]]), np.array([-1.]),
                   sp.csc_matrix([[1.+d]]), np.ones(1), 1)
        errors = absolute_errors(problem, np.array([1.-d]),
                                 np.zeros(1), np.zeros(1))
        self.assertEqual(errors.pop("small_row_violation"), 0.)
        self.assertEqual(set(errors.values()), {d*d})

    def test_small_row_violation(self):
        # The stored slack is exactly zero on the two binding rows.
        # The ordinary floor at one hides this change in variable units.
        for f in (2.**-50, 2.**-38, 2.**-30):
            a = sp.csc_matrix([[f], [-f], [0.]])
            b = np.array([0., 0., -f])
            for e in (0, 1):
                problem = (sp.csc_matrix((1, 1)), np.zeros(1), a, b, e)
                z = s = np.zeros(3)
                for x in (-.25, 0., .25):
                    errors = absolute_errors(problem, np.array([x]), z, s)
                    self.assertLess(errors["absolute_feasibility"], 1e-8)
                    self.assertEqual(errors["small_row_violation"], abs(x))
            # A large, strictly feasible slack must not count as a
            # violation. Constant rows retain the absolute check.
            b[:2] = 4. * f
            errors = absolute_errors(problem, np.array([1.]), z, s)
            self.assertEqual(errors["small_row_violation"], 3. / 5.)
            errors = absolute_errors((*problem[:4], 0), np.array([1.]), z, s)
            self.assertEqual(errors["small_row_violation"], 0.)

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

    def test_weighted_residual_cancellation(self):
        # Direct binary64 costs round to zero. The exact gap is 1/t^2,
        # while each of the two weighted residuals is about one.
        t = 2.**20
        problem = (sp.csc_matrix([[2.]]), np.array([-t]),
                   sp.csc_matrix([[1.]]), np.array([t + 1./t]), 1)
        stats = ("Solved", 0., 0., 0., 1, .001)
        row = audit(problem, (stats, np.array([t]), np.array([-t + 1./t]), np.zeros(1)))
        self.assertLessEqual(row["stationarity"], 1e-8)
        self.assertLessEqual(row["slack_equation"], 1e-8)
        self.assertEqual(row["gap"], 1. / (t * t))
        self.assertGreater(row["weighted_stationarity"], .99)
        self.assertGreater(row["weighted_feasibility"], .99)
        self.assertFalse(row["checked"])

    def test_scaled_equations(self):
        # Gradient (4, 3), row residuals (0, 1, 0), costs -9 and -21.
        result = (self.stats, np.array([1., 3.]), np.array([2., 1., 1.]),
                  np.array([0., 0., .5]))
        row = audit(self.problem, result, include_absolute=True)
        for key, value in dict(feasibility=1/5, stationarity=4/12,
                               complementarity=1/9, weighted_stationarity=13/9,
                               weighted_feasibility=1/9, gap=12/9, objective_error=0.,
                               slack_equation=1/5, slack_product=.5/9,
                               absolute_feasibility=1., absolute_stationarity=4.,
                               absolute_slack_equation=1., small_row_violation=0.).items():
            self.assertEqual(row[key], value, key)
        self.assertFalse(row["checked"])

    def test_singular_objective(self):
        # The cost is (x[0]+x[1])² / 2 - (x[0]+x[1]). The two terms
        # of order t² in an upper triangle evaluation can erase 1/2.
        t = 2.**40
        problem = (sp.csc_matrix([[1., 1.], [0., 1.]]), -np.ones(2),
                   sp.csc_matrix((0, 2)), np.empty(0), 0)
        x = np.array([t, 1. - t])
        for cost in (-.5, 0.):
            stats = ("Solved", cost, 0., 0., 1, .001)
            row = audit(problem, (stats, x, np.empty(0), np.empty(0)))
            self.assertEqual(row["checked"], int(cost == -.5))
            self.assertEqual(row["objective_error"], abs(cost + .5))
            self.assertEqual(row["gap"], 0.)

    def test_hidden_constraint_error(self):
        # Rounding the middle term away would make the equality, gap
        # and reported zero objective all appear correct.
        t = 2.**80
        problem = (sp.csc_matrix((3, 3)), -np.ones(3),
                   sp.csc_matrix(np.ones((1, 3))), np.zeros(1), 1)
        stats = ("Solved", 0., 0., 0., 1, .001)
        row = audit(problem, (stats, np.array([t, 1., -t]),
                              np.ones(1), np.zeros(1)), include_absolute=True)
        for key in ("absolute_feasibility", "absolute_slack_equation",
                    "gap", "objective_error", "weighted_feasibility"):
            self.assertEqual(row[key], 1.)
        self.assertEqual(row["stationarity"], 0.)
        self.assertFalse(row["checked"])

    def test_large_intermediate_products(self):
        # The exact cost and gradient are zero. Forming P*x or x'P*x
        # as binary64 products before cancellation would overflow.
        t = 2.**600
        problem = (sp.csc_matrix([[t, t], [0., t]]), np.zeros(2),
                   sp.csc_matrix((0, 2)), np.empty(0), 0)
        stats = ("Solved", 0., 0., 0., 1, .001)
        row = audit(problem, (stats, np.array([t, -t]),
                              np.empty(0), np.empty(0)), include_absolute=True)
        self.assertEqual(row["absolute_stationarity"], 0.)
        self.assertEqual(row["objective_error"], 0.)
        self.assertTrue(row["checked"])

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
                self.assertIsNone(row["ratio_low"])
                self.assertIsNone(row["ratio_high"])
                for solver in ("cpp", "rust"):
                    self.assertEqual(row[solver + "_absolute_checked"], 1)
                    for metric in ("feasibility", "stationarity", "slack_equation"):
                        self.assertEqual(row[solver + "_absolute_" + metric], 0.)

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

    def test_different_exact_points(self):
        # Two optimal points can have identical reported statistics
        # and residuals. The repeated vectors still have to agree.
        problem = (sp.csc_matrix((1, 1)), np.zeros(1),
                   sp.csc_matrix((1, 1)), np.zeros(1), 1)
        stats = ("Solved", 0., 0., 0., 1, .001)
        first = stats, np.zeros(1), np.zeros(1), np.zeros(1)
        second = stats, np.ones(1), np.zeros(1), np.zeros(1)
        child = SimpleNamespace(stdin=StringIO())
        with patch("native_qp.send_problem"), \
                patch("native_qp.solve_cpp", side_effect=[first, second]), \
                patch("native_qp.solve_rust", return_value=first):
            with self.assertRaisesRegex(RuntimeError, "Inconsistent repeated cpp solve"):
                measure(child, child, problem, False, 2)


class ConicAuditTest(unittest.TestCase):
    # Minimize x subject to (x, 1) in the second-order cone.
    case = ("soc-1", [conic.soc(2)], np.zeros((1, 1)), np.ones(1),
            np.array([[-1.], [0.]]), np.array([0., 1.]), 1.)

    def test_returned_vectors(self):
        x, z, s = [1.], [1., -1.], [1., 1.]
        self.assertTrue(conic.audit(self.case, x, z, s, 1., 1.)["checked"])
        for values in (([1.1], z, s, 1., 1.), (x, [.9, -1.], s, 1., 1.),
                       (x, z, [1., 1.1], 1., 1.), (x, z, s, .9, 1.), (x, z, s, 1., .9)):
            with self.subTest(values=values):
                self.assertFalse(conic.audit(self.case, *values)["checked"])
        with self.assertRaises(ValueError):
            conic.audit(self.case, x, z, [1.], 1.)

    def test_cone_products_cannot_cancel(self):
        label, cones, p, q, a, b, optimum = self.case
        doubled = label, cones * 2, p, q, np.vstack([a, a]), np.tile(b, 2), optimum
        z = np.array([.5, -.5, .5, -.5])
        s = np.array([1. + 2e-8, 1., 1. - 2e-8, 1.])
        self.assertLess(abs(s @ z), 1e-14)
        row = conic.audit(doubled, [1.], z, s, 1.)
        self.assertGreater(row["complementarity"], 1e-8)
        self.assertEqual(row["implied_complementarity"], 0.)
        self.assertFalse(row["checked"])

    def test_full_repeats(self):
        # A good warmup cannot hide a bad measured slack.
        good = "1 1 1 0 0 3 .001 1 1 -1 1 1\n"
        bad = "1 1 1 0 0 3 .001 1 1 -1 1 .8\n"
        child = SimpleNamespace(stdin=StringIO(), stdout=StringIO(good + bad))
        rust = SimpleNamespace(status=conic.cb.SolverStatus.Solved, obj_val=1., x=[1.],
                               z=[1., -1.], s=[1., 1.], solve_time=.001,
                               r_prim=0., r_dual=0., iterations=3)
        with self.assertRaisesRegex(RuntimeError, "at repetition 1"):
            conic.compare(child, self.case, None, 1, lambda: rust)

    def test_generalized_power_shape(self):
        spec, _ = conic.gen([.2, .3, .5], 7)
        self.assertEqual(native32.cone(spec), {"GenPowerConeT": [[.2, .3, .5], 7]})
        with self.assertRaises(ValueError):
            list(conic.blocks([conic.soc(2)], 3))

    def test_reference_panic(self):
        # A known assertion has its own record. A missing result or
        # a panic on any other cone is still an error.
        def driver(result):
            return SimpleNamespace(stdin=StringIO(), stdout=StringIO(result))

        panic = '"ReferencePanic"\n'
        self.assertIsNone(native32.native_reference(driver(panic), True))
        with self.assertRaises(ValueError):
            native32.native_reference(driver(panic), False)
        with self.assertRaisesRegex(RuntimeError, "exited"):
            native32.native_reference(driver(""), True)


if __name__ == "__main__":
    unittest.main()
