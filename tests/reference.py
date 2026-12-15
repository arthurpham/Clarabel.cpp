"""Compare seeded rank-deficient QPs with the Rust solver via its Python API."""
import subprocess
import sys

import clarabel
import numpy as np
import scipy.sparse as sp


def compare(driver):
    rng = np.random.default_rng(50)
    options = clarabel.DefaultSettings()
    options.verbose = False
    for case in range(100):
        n, m, equalities = 12, 40, case % 5
        h = rng.normal(size=(8, n)) * 10 ** rng.uniform(-1, 1, n)
        p = h.T @ h
        a = rng.normal(size=(m, n))
        slack = np.r_[np.zeros(equalities), rng.random(m - equalities)]
        b = a @ rng.normal(size=n) + slack
        q = rng.normal(size=n)
        print(n, m, equalities, *p.T.flatten(), *a.T.flatten(), *q, *b,
              file=driver.stdin, flush=True)
        status, value, primal, dual = map(float, driver.stdout.readline().split())
        cones = [clarabel.ZeroConeT(equalities),
                 clarabel.NonnegativeConeT(m - equalities)]
        ref = clarabel.DefaultSolver(sp.csc_matrix(p), q, sp.csc_matrix(a),
                                     b, cones, options).solve()
        if not (status == 1 and ref.status == clarabel.SolverStatus.Solved
                and max(primal, dual) <= 1e-8
                and abs(ref.obj_val - value) <= 1e-6 * max(1, abs(value))):
            raise RuntimeError((case, status, ref.status, value, ref.obj_val, primal, dual))


with subprocess.Popen([sys.argv[1]], stdin=subprocess.PIPE,
                      stdout=subprocess.PIPE, text=True) as driver:
    compare(driver)
    driver.stdin.close()
    if driver.wait() != 0:
        raise RuntimeError("C++ driver failed")
