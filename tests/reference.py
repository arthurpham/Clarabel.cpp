"""Compare seeded QPs with the official Rust solver via its Python API."""
import os
import subprocess
import sys

import clarabel
import numpy as np
import scipy.sparse as sp
from upstream import fixtures, check_certificate
from conic_reference import compare_cones
from kkt_reference import compare_known

SOLVED = clarabel.SolverStatus.Solved


def problems():
    for name, p, q, a, b, e, status in fixtures():
        yield name, *[np.asarray(v, dtype=float) for v in (p, q, a, b)], e, False, status

    for k in (1e-6, 1e-10):
        for scale in (1e-6, 1.):
            yield (f"scaled bound {k} {scale}", np.array([[k]]), np.array([-1e4]),
                   np.array([[scale], [-scale]]), np.array([1e9*scale, 0]),
                   0, False, SOLVED)

    rng = np.random.default_rng(50)
    for case in range(100):
        n, m, equalities = 12, 40, case % 5
        h = rng.normal(size=(8, n)) * 10 ** rng.uniform(-1, 1, n)
        p = h.T @ h
        a = rng.normal(size=(m, n))
        slack = np.r_[np.zeros(equalities), rng.random(m - equalities)]
        b = a @ rng.normal(size=n) + slack
        q = rng.normal(size=n)
        yield case, p, q, a, b, equalities, False, SOLVED

    # Strictly convex box QPs. Targets stay away from the bounds so
    # active multipliers and inactive slacks are well separated from zero.
    for case in range(20):
        n = 12
        weights = rng.uniform(1, 3, n)
        target = rng.choice([-2., 0., 2.], n)
        a = np.vstack([np.eye(n), -np.eye(n)])
        yield f"box {case}", np.diag(weights), -weights * target, a, np.ones(2 * n), 0, True, SOLVED


def compare(driver):
    options = clarabel.DefaultSettings()
    options.verbose = False
    worst = {}
    solved = certificates = vectors = 0
    for case, p, q, a, b, equalities, unique, expected_status in problems():
        m, n = a.shape
        print(n, m, equalities, *p.T.flatten(), *a.T.flatten(), *q, *b,
              file=driver.stdin, flush=True)
        row = np.array(driver.stdout.readline().split(), dtype=float)
        if row.size != 5 + n + 2 * m or not np.isfinite(row[5:]).all():
            raise RuntimeError(f"Case {case}: invalid C++ output {row}")
        status, value, primal, dual, dual_value = row[:5]
        x, z, s = np.split(row[5:], [n, n + m])
        cones = [clarabel.ZeroConeT(equalities),
                 clarabel.NonnegativeConeT(m - equalities)]
        ref = clarabel.DefaultSolver(sp.csc_matrix(p), q, sp.csc_matrix(a),
                                     b, cones, options).solve()
        if status != int(expected_status) or ref.status != expected_status:
            raise RuntimeError(f"Case {case}: C++ {status}, Rust {ref.status}")
        if expected_status != SOLVED:
            if not (np.isnan(value) and np.isnan(dual_value)):
                raise RuntimeError(f"Case {case}: expected NaN objectives")
            check_certificate(expected_status, p, q, a, b, equalities, x, z, s)
            certificates += 1
            continue
        solved += 1
        if not all(0 <= r <= 1e-8 for r in (primal, dual, ref.r_prim, ref.r_dual)):
            raise RuntimeError(f"Case {case}: residuals {primal}, {dual}, "
                               f"{ref.r_prim}, {ref.r_dual}")

        checks = [("Primal objective", value, ref.obj_val),
                  ("Dual objective", dual_value, ref.obj_val_dual)]
        if unique:
            vectors += 1
            checks.extend([("x", x, ref.x), ("z", z, ref.z), ("s", s, ref.s)])
        for name, actual, expected in checks:
            error = np.abs(actual - expected) / np.maximum(1., np.abs(expected))
            if not np.all(error <= 1e-6):
                raise RuntimeError(f"Case {case}, {name}: C++ {actual}, "
                                   f"Rust {expected}, scaled error {error}")
            worst[name] = max(worst.get(name, 0.), np.max(error))

    report = ["### C++ vs Clarabel " + clarabel.__version__,
              f"{solved} objective comparisons, {vectors} full solution comparisons "
              f"and {certificates} certificate checks passed.",
              "", "| Value | Maximum scaled error |", "| --- | ---: |"]
    report.extend(f"| {name} | {error:.3e} |" for name, error in worst.items())
    print("\n".join(report))
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            print("\n".join(report), file=summary)


with subprocess.Popen([sys.argv[1]], stdin=subprocess.PIPE,
                      stdout=subprocess.PIPE, text=True) as driver:
    compare(driver)
    compare_cones(driver)
    compare_known(driver)
    driver.stdin.close()
    if driver.wait() != 0:
        raise RuntimeError("C++ driver failed")
