"""Check original-coordinate KKT errors and independent objective bounds."""
import argparse
import csv
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.sparse.linalg import spsolve

from maros import load, native, normalize_equalities, reference, reference_solution


COMPONENT_CASES = (
    "Q25FV47 QADLITTL QBANDM QBRANDY QCAPRI QETAMACR QFORPLAN QISRAEL "
    "QPCBOEI1 QPILOTNO QSCAGR25 QSCFXM1 QSCFXM2 QSCFXM3 QSEBA QSHARE2B "
    "QSHIP04S QSHIP08L QSHIP12L QSTAIR"
).split()


def boyd_bounds(p, q, a, b, e, x, z):
    """Bound the optimum using only the equality multipliers and box structure."""
    n = len(q)
    d, E, rhs = p.diagonal(), a[:e], b[:e]
    if (p - sp.diags(d)).nnz or (a[-n:] + sp.eye(n)).nnz:
        raise ValueError("Expected diagonal Hessian and lower bounds")
    np.testing.assert_array_equal(b[-n:], -.1)
    # Recompute feasibility before making any correction. Check the original
    # equations relatively, since right-hand sides range from 1e7 to 3.75e12.
    np.testing.assert_allclose(E @ x, rhs, rtol=1e-10, atol=0)
    np.testing.assert_array_less(a[e:] @ x - b[e:], 1e-9)
    # Lagrangian after dualizing just the equalities. With a fixed multiplier
    # the minimum over the remaining inequalities is a global lower bound.
    c = q + E.T @ z[:e]
    boxed = len(b) != e + n
    if boxed:
        # BOYD2 has L <= x_i <= U, where only L and U have quadratic cost.
        # Minimize c_i*x_i at its appropriate endpoint, then relax L <= U.
        I = sp.eye(n - 2)
        bounds = a[e:-n]
        np.testing.assert_array_equal(d[:-2], 0.)
        np.testing.assert_array_equal(b[e:-n], 0.)
        if (bounds[:, :-2] - sp.vstack([-I, I])).nnz:
            raise ValueError("Unexpected box constraints")
        np.testing.assert_array_equal(bounds[:, -2:].toarray(),
                                      np.repeat(np.diag([1., -1.]), n - 2, axis=0))
        c = c[-2:] + [np.maximum(c[:-2], 0).sum(), np.minimum(c[:-2], 0).sum()]
        d = d[-2:]
    if not np.all(d > 0):
        raise ValueError("Expected positive curvature")
    v = np.maximum(.1, -c / d)
    lower = v @ (.5 * d * v + c) - rhs @ z[:e]

    # Correct the original equalities in a system of at most 18 rows. BOYD1
    # leaves near-active lower bounds untouched. BOYD2 re-encloses the points.
    feasible = x.copy()
    free = np.ones(n, dtype=bool) if boxed else x > .11
    F = sp.diags(1. / rhs) @ E[:, free]
    residual = (rhs - E @ x) / rhs
    feasible[free] += F.T @ np.linalg.solve((F @ F.T).toarray(), residual)
    if boxed:
        feasible[-2:] = [feasible[:-2].min(), feasible[:-2].max()]
    np.testing.assert_allclose(E @ feasible, rhs, rtol=1e-12, atol=0)
    np.testing.assert_array_less(a[e:] @ feasible - b[e:], 1e-11)
    upper = feasible @ (.5 * (p @ feasible) + q)
    return lower, upper


def solve_lp(c, a, b, e):
    result = linprog(c, A_ub=a[e:], b_ub=b[e:], A_eq=a[:e], b_eq=b[:e],
                     bounds=(None, None), method="highs",
                     options={"primal_feasibility_tolerance": 1e-10,
                              "dual_feasibility_tolerance": 1e-10})
    if not result.success:
        raise RuntimeError(f"Objective check LP failed: {result.message}")
    return result


def feasible_point(a, b, e, x):
    """Minimize the largest scaled change to x subject to the original rows."""
    n = x.size
    identity = sp.eye(n)
    # |y - x| <= t * max(1, |x|). The two extra inequalities per
    # coordinate imply t >= 0. All original variables remain free.
    scale = np.maximum(1., abs(x))
    augmented = sp.hstack([sp.vstack([a, identity, -identity]),
                           np.r_[np.zeros(b.size), -scale, -scale][:, None]],
                          format="csc")
    correction = solve_lp(np.r_[np.zeros(n), 1.], augmented, np.r_[b, x, -x], e)
    y = correction.x[:n]
    residual = a @ y - b
    residual[e:] = np.maximum(residual[e:], 0.)
    if not np.all(abs(residual) <= 1e-8 * np.maximum(1., abs(a) @ abs(y) + abs(b))):
        raise AssertionError("LP correction missed primal feasibility")
    return y


def tangent_lower(p, q, a, b, e, x):
    """Minimize the objective's affine minorant over the original polyhedron."""
    px = p @ x
    # For PSD P the difference between f(v) and this tangent at x is
    # (v-x)'P(v-x)/2 >= 0. No inverse of the singular P is required.
    c = px + q
    lp = solve_lp(c, a, b, e)
    # HiGHS marginals use the opposite sign to the KKT multipliers.
    y = -np.r_[lp.eqlin.marginals, lp.ineqlin.marginals]
    if not np.all(y[e:] >= -1e-9):
        raise AssertionError("Invalid inequality multiplier")
    # On a large cancelling dot product the LP multiplier can be one
    # ulp off (e.g. 1.49e-8 on QPILOTNO). A zero-RHS singleton bound
    # can restore that equation without changing any other column or
    # the dual objective. Only correct roundoff in the auxiliary LP.
    residual = a.T @ y + c
    bad = np.flatnonzero(abs(residual) > 1e-8)
    if bad.size:
        scale = abs(a.T) @ abs(y) + abs(c)
        rows = a.tocsr()
        for j in bad:
            if abs(residual[j]) > np.finfo(float).eps * scale[j]:
                continue
            column = a[:, j].tocoo()
            for i, value in zip(column.row, column.data):
                if (i >= e and b[i] == 0 and value != 0 and
                        rows.indptr[i + 1] - rows.indptr[i] == 1):
                    updated = y[i] - residual[j] / value
                    if updated >= 0:
                        y[i] = updated
                        break
    np.testing.assert_allclose(a.T @ y, -c, atol=1e-8, rtol=0.)
    np.testing.assert_allclose(lp.fun, -b @ y, atol=1e-8, rtol=1e-10)
    return -b @ y - .5 * (x @ px)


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


def bounds(name, problem, obj, x, z):
    p, q, a, b, e = problem
    # load() stores only the upper triangle. Restore the full Hessian
    # before computing either the gradient or the objective.
    p = (p + sp.triu(p, k=1).T).tocsc()

    def cost(v):
        return v @ (0.5 * (p @ v) + q)

    np.testing.assert_allclose(obj, cost(x), atol=1e-10, rtol=1e-10)
    if name in ("BOYD1", "BOYD2"):
        return boyd_bounds(p, q, a, b, e, x, z)
    if name in COMPONENT_CASES:
        return tangent_lower(p, q, a, b, e, x), cost(feasible_point(a, b, e, x))
    if name in ("QBORE3D", "QSHARE1B", "QSIERRA"):
        feasible = x
        lower = tangent_lower(p, q, a, b, e, x)
    elif name == "UBH1":
        # The equality-constrained optimum satisfies every inequality.
        # Solve the saddle system independently by sparse LU.
        eq = a[:e]
        kkt = sp.bmat([[p, eq.T], [eq, None]], format="csc")
        solution = spsolve(kkt, np.r_[-q, b[:e]])
        feasible = solution[:q.size]
        np.testing.assert_allclose(kkt @ solution, np.r_[-q, b[:e]], atol=1e-9)
        np.testing.assert_allclose(x, feasible, atol=1e-7, rtol=1e-8)
        lower = cost(feasible)
    elif name == "POWELL20":
        # The cyclic difference inequalities sum to 0 <= 0. Every row
        # binds. Centering the resulting sequence minimizes its norm.
        identity = sp.eye(q.size, format="csr")
        differences = identity - identity[np.roll(np.arange(q.size), -1)]
        if (e or (p - identity).nnz or np.any(q) or
                (a - differences).nnz or b.sum() != 0):
            raise ValueError("Expected a closed cycle with identity Hessian")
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
        if name == "YAO":
            # Pin the last two samples and preserve the first lower bound.
            x = np.maximum(x, 0.)
            x[-2:] = 0.
            x[0] = max(x[0], -b[-1])
        feasible = convex_minorant(x)

    residual = a @ feasible - b
    np.testing.assert_allclose(residual[:e], 0., atol=1e-9)
    np.testing.assert_array_less(residual[e:], 1e-11)
    return lower, cost(feasible)


def kkt_errors(problem, x, z):
    """Check individual equations before aggregating, in the original units."""
    p, q, a, b, e = problem
    p = p + sp.triu(p, k=1).T
    residual = a @ x - b
    violation = np.r_[abs(residual[:e]), np.maximum(0., residual[e:])]
    px = p @ x
    gradient = px + q + a.T @ z
    # Scale each row and column by its own absolute contributions. Unrelated
    # large costs, bounds and multipliers must not hide a local failure.
    rows = np.maximum(1., abs(a) @ abs(x) + abs(b))
    cols = np.maximum(1., abs(p) @ abs(x) + abs(q) + abs(a.T) @ abs(z))
    primal = x @ (.5 * px + q)
    dual = -.5 * (x @ px) - b @ z
    scale = max(1., abs(primal))
    return dict(feasibility=np.max(violation / rows),
                stationarity=np.max(abs(gradient) / cols),
                complementarity=np.sum(abs(residual[e:] * z[e:])) / scale,
                # The gap is x'gradient - z'residual. Both terms
                # can be large even when their difference is zero.
                weighted_stationarity=abs(x @ gradient) / scale,
                weighted_feasibility=abs(z @ residual) / scale,
                gap=abs(primal - dual) / scale)


def compare_reference(name, problem, lower, upper):
    """Keep the original outcome separate from the sensitivity experiment."""
    def error(value):
        return max(abs(value - upper), abs(value - lower)) / max(1., abs(upper))

    r = reference_solution(180, *problem)
    status = str(r.status)
    result = dict(rust_status=status, rust_objective=r.obj_val, rust_primal=r.r_prim,
                  rust_dual=r.r_dual, rust_iterations=r.iterations,
                  rust_scaled_error=error(r.obj_val), rust_ray_residual=None)
    # An infeasibility certificate is a ray, not a primal-dual iterate.
    if status in ("PrimalInfeasible", "AlmostPrimalInfeasible"):
        _, _, a, b, e = problem
        z = np.asarray(r.z)
        result["rust_ray_residual"] = (np.linalg.norm(a.T @ z) / (-b @ z)
                                       if b @ z < 0 and np.all(z[e:] >= 0) else np.inf)
        metrics = {}
    elif status in ("DualInfeasible", "AlmostDualInfeasible"):
        metrics = {}
    else:
        metrics = kkt_errors(problem, np.asarray(r.x), np.asarray(r.z))
    for key in ("feasibility", "stationarity", "complementarity", "gap",
                "weighted_stationarity", "weighted_feasibility"):
        result["rust_" + key] = metrics.get(key)
    print(f"  Rust {status}, objective {r.obj_val:.12g}, scaled error {error(r.obj_val):.3g}",
          flush=True)

    result.update(diagnostic=None, diagnostic_status=None, diagnostic_objective=None,
                  diagnostic_scaled_error=None)
    if not (status == "Solved" and error(r.obj_val) <= 1e-6 and
            0 <= r.r_prim <= 1e-8 and 0 <= r.r_dual <= 1e-8):
        if name in ("BOYD1", "BOYD2"):
            method = "normalize equalities"
            retry = reference(180, *normalize_equalities(*problem))
        else:
            shift = 1e-14 if name.startswith("LISWET") or name == "YAO" else 1e-10
            method = f"static shift {shift:g} and tighter tolerances"
            retry = reference(180, *problem, regularization=shift)
        result.update(diagnostic=method, diagnostic_status=retry[0],
                      diagnostic_objective=retry[1], diagnostic_scaled_error=error(retry[1]))
        print(f"  Rust diagnostic ({method}) {retry[0]}, scaled error {error(retry[1]):.3g}",
              flush=True)
    return result


def check(driver, path, compare):
    problem = load(path)
    obj, x, z = native(driver, 180, *problem, vectors=True)
    name = path.stem
    metrics = kkt_errors(problem, x, z)
    if np.any(z[problem[-1]:] < 0) or not all(v <= 1e-8 for v in metrics.values()):
        raise AssertionError(f"{name} invalid KKT solution: {metrics}")
    lower, upper = bounds(name, problem, obj, x, z)
    scale = max(1., abs(upper))
    error = max(abs(upper - lower), abs(obj - upper), abs(obj - lower)) / scale
    print(f"{name} objective {obj:.12g}, bounds [{lower:.12g}, {upper:.12g}], "
          f"scaled error {error:.3g}, stationarity {metrics['stationarity']:.3g}", flush=True)
    if not error <= 1e-8:
        raise AssertionError(f"{name} objective outside tolerance")
    result = dict(problem=name, cpp_objective=obj, lower=lower, upper=upper,
                  cpp_scaled_error=error)
    result.update({"cpp_" + key: value for key, value in metrics.items()})
    if compare:
        result.update(compare_reference(name, problem, lower, upper))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver")
    parser.add_argument("data", type=Path)
    parser.add_argument("--reference", action="store_true",
                        help="Report default Rust results and separate diagnostic retries")
    parser.add_argument("--output", type=Path, help="Write the independent objective checks to CSV")
    args = parser.parse_args()
    names = ["BOYD1", "BOYD2", "QBORE3D", "QSHARE1B", "QSIERRA", "UBH1",
             "POWELL20", "YAO"] + [f"LISWET{i}" for i in range(1, 13)]
    names.extend(COMPONENT_CASES)
    results = [check(args.driver, args.data / (name + ".mat"), args.reference) for name in names]
    if args.output:
        with args.output.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)
