"""Independent checks for cases where default solver results disagree."""
import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from maros import load, native


def convex_minorant(x):
    """Interpolate the lower hull of (i, x[i]) to enforce increasing slopes."""
    knots = []
    for i in range(x.size):
        while len(knots) >= 2:
            j, k = knots[-2:]
            if (x[k] - x[j]) * (i - k) < (x[i] - x[k]) * (k - j):
                break
            knots.pop()
        knots.append(i)
    return np.interp(np.arange(x.size), knots, x[knots])


def check(driver, path):
    p, q, a, b, e = load(path)
    obj, x, z = native(driver, 30, p, q, a, b, e, vectors=True)
    # These fixtures have diagonal Hessians. Recompute the objective
    # independently of the solver's scaling and stopping criteria.
    def cost(v):
        return v @ (0.5 * (p @ v) + q)

    np.testing.assert_allclose(obj, cost(x), atol=1e-10, rtol=1e-10)
    if path.stem == "UBH1":
        # The equality-constrained optimum satisfies every inequality.
        # Solve the saddle system independently by sparse LU.
        eq = a[:e]
        kkt = sp.bmat([[p, eq.T], [eq, None]], format="csc")
        solution = spsolve(kkt, np.r_[-q, b[:e]])
        feasible = solution[:q.size]
        np.testing.assert_allclose(kkt @ solution, np.r_[-q, b[:e]], atol=1e-9)
        np.testing.assert_allclose(x, feasible, atol=1e-7, rtol=1e-8)
        lower = cost(feasible)
    elif path.stem == "POWELL20":
        # The cyclic difference inequalities sum to 0 <= 0. Every row
        # binds. Centering the resulting sequence minimizes its norm.
        feasible = np.r_[0., -np.cumsum(b[:-1])]
        feasible -= feasible.mean()
        lower = cost(feasible)
    else:
        # LISWET and YAO have P=I. For any cone-feasible z the dual
        # function is a lower bound, independent of stationarity at x.
        if (p - sp.eye(q.size)).nnz or np.any(z[e:] < 0):
            raise ValueError("Expected identity Hessian and a feasible dual")
        gradient = q + a.T @ z
        lower = -0.5 * (gradient @ gradient) - b @ z
        if path.stem == "YAO":
            # Pin the last two samples and preserve the first lower bound.
            x = np.maximum(x, 0.)
            x[-2:] = 0.
            x[0] = max(x[0], -b[-1])
        feasible = convex_minorant(x)

    residual = a @ feasible - b
    np.testing.assert_allclose(residual[:e], 0., atol=1e-9)
    np.testing.assert_array_less(residual[e:], 1e-11)
    upper = cost(feasible)
    scale = max(1., abs(upper))
    error = max(abs(upper - lower), abs(obj - upper), abs(obj - lower)) / scale
    print(f"{path.stem}: objective {obj:.12g}, bounds [{lower:.12g}, {upper:.12g}], "
          f"scaled error {error:.3g}")
    if not error <= 1e-6:
        raise AssertionError(f"{path.stem}: objective outside tolerance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver")
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    for name in ["UBH1", "POWELL20", "YAO"] + [f"LISWET{i}" for i in range(1, 13)]:
        check(args.driver, args.data / (name + ".mat"))
