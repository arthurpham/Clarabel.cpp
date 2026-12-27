"""Generate singular QPs with a known optimum and verify both solvers."""
import argparse
from itertools import product
import csv
from pathlib import Path
import subprocess

import clarabel
import numpy as np
from scipy.sparse import csc_matrix


FAMILIES = ("free", "under", "over", "duplicate", "weak", "thin", "box",
            "chain", "near", "scaled", "harsh")


# Additional seeds that previously exhausted the retry budget or had
# a small normwise residual hiding an inaccurate individual equation.
REGRESSIONS = {
    "harsh": (2281, 2288, 2976, 3670, 4927, 5266, 6190, 6311, 6889, 6969,
              7010, 7945, 8328, 8456, 9065, 9232, 10434, 11183, 11766, 12077),
    "scaled": (3117, 3502, 6725, 8880),
    "near": (5107, 6473, 8866),
    "duplicate": (1634, 2033),
}


def problem(family, i):
    # The seeds are independent of test order. Use dyadic coefficients so
    # constructing the optimum does not introduce large rounding errors.
    rng = np.random.default_rng(907937 + FAMILIES.index(family) * 1000000 + i)
    n = (2, 4, 8, 12, 16, 24, 32, 40, 48)[i % 9]
    kind = (i // 9) % 4
    k = (0, n // 2, n - 1, max(n // 3, 1))[kind]
    h = np.eye(n)[:k]
    if i % 7 == 1 and k > 1:
        h[:, 1] = h[:, 0]
    if kind == 3:
        h = np.zeros((k, n))
        h[:, :-1] = rng.integers(-2, 3, (k, n - 1))
    w = np.exp2(rng.integers(-6, 7, k))
    p = (h.T * w) @ h
    x = rng.integers(-16, 17, n) / 8.

    def sparse(m):
        a = rng.integers(-3, 4, (m, n)) * (rng.random((m, n)) < 4. / n)
        a[np.arange(m), rng.integers(0, n, m)] = 1
        return a.astype(float)

    e = max(1, n // 3)
    scale = {"scaled": 10, "harsh": 17}.get(family, 5)
    if family in ("free", "over", "under", "duplicate", "weak"):
        e = {"free": 0, "over": n + 4, "duplicate": n, "weak": n - 1}.get(family, e)
        a = sparse(e)
        if family == "duplicate":
            a[e // 2:] = a[:e - e // 2]
        if family == "weak":
            a[:, -1] = a[:, 0] + np.exp2(-rng.integers(5, 35)) * a[:, -1]
    elif family == "thin":
        e = int(rng.integers(0, n // 2))
        a = sparse(n // 2)
    elif family == "box":
        e = 0
        a = np.vstack([np.eye(n), -np.eye(n)])
    elif family == "chain":
        e = n - 1
        a = np.vstack([np.diff(np.eye(n), axis=0), np.eye(n), -np.eye(n)])
    else:
        e = int(rng.integers(0, n))
        a = np.vstack([sparse(e), np.eye(n)])
        if family == "near" and e:
            a[e - 1] = a[0] + np.exp2(-rng.integers(2, 26)) * a[e - 1]
        if family in ("scaled", "harsh"):
            a *= np.exp2(rng.integers(-scale, scale + 1, (n + e, 1)))

    # Choose complementary slacks and multipliers, then set the right
    # hand side for primal feasibility and q for stationarity at x.
    m = len(a)
    z = rng.integers(-4, 5, m) / 4.
    z[e:] = np.maximum(0., z[e:])
    if (i // 5) % 3 == 1:
        z[e:] = 0.
    if family in ("box", "chain"):
        z[e + n:][z[e:e + n] > 0] = 0.
    s = np.zeros(m)
    s[e:] = (z[e:] == 0) * np.exp2(rng.integers(-scale, scale + 1, m - e))
    b = a @ x + s
    q = -(p @ x + a.T @ z)
    return p, q, a, b, e, x @ (0.5 * p @ x + q)


def equalities():
    # The last equation differs from the first by one dyadic coefficient.
    # This fixes the last variable even when it must be very large.
    for n, h, rhs, cost, mixed in product((2, 3, 6), range(10, 52, 2),
                                         (0., 1., -5., 32., 2.**-10),
                                         (0., 1., 65536.), (0, 1)):
        a = np.eye(n)
        a[0, -1] = mixed
        a[-1] = a[0]
        a[-1, -1] += 2.**-h
        b, x = np.zeros(n), np.zeros(n)
        b[-1] = rhs
        x[-1] = rhs * 2.**h
        x[0] = -mixed * x[-1]
        yield (cost * np.eye(n), np.zeros(n), a, b, n, .5 * cost * (x @ x)), x

    # Extend weak systems with a duplicate equation and a new variable.
    # The equations determine its value, leaving the old optimum unchanged
    # apart from the new variable's quadratic cost.
    for i, h in product((12, 30, 47, 52, 69, 70, 98, 105, 124, 263, 267),
                        range(10, 52, 4)):
        p, q, a, b, e, optimum = problem("weak", i)
        p = np.pad(p, ((0, 1), (0, 1)))
        p[-1, -1] = 1.
        a = np.pad(np.vstack((a, a[0])), ((0, 0), (0, 1)))
        a[-1, -1] = 2.**-h
        data = (p, np.r_[q, 0.], a, np.r_[b, b[0] + 1], e + 1, optimum + 2.**(2*h - 1))
        yield data, np.array([2.**h])


def check(data, solved, rp, rd, x, z, s):
    p, q, a, b, e, optimum = data
    if not (solved and 0 <= rp <= 1e-8 and 0 <= rd <= 1e-8):
        return False, None
    p, q, a, b, x, z, s = (np.asarray(v, dtype=np.longdouble)
                          for v in (p, q, a, b, x, z, s))

    def norm(v):
        return np.max(np.abs(v), initial=0.)

    px = p @ x
    cost = x @ (.5 * px + q)
    dual = -.5 * (x @ px) - b @ z
    scale = max(1., abs(optimum))
    errors = [abs(cost - optimum) / scale, abs(cost - dual) / scale,
              norm(a @ x + s - b) / max(1., norm(b) + norm(x) + norm(s)),
              norm(px + q + a.T @ z) / max(1., norm(q) + norm(x) + norm(z)),
              norm(s[:e]), -np.min(s[e:], initial=0.), -np.min(z[e:], initial=0.)]
    worst = np.max(errors)
    if len(b):
        violation = a @ x + s - b
        rows = np.maximum(1., abs(a) @ abs(x) + abs(b))
        cols = np.maximum(1., abs(p) @ abs(x) + abs(q) + abs(a.T) @ abs(z))
        local = max(norm(violation / rows), norm((px + q + a.T @ z) / cols))
        if not local <= 1e-8:
            return False, float(local)
    return bool(worst <= 1e-6), float(worst)


def compare(driver, data, settings, expected=None):
    p, q, a, b, e, optimum = data
    n, m = len(q), len(b)
    values = np.concatenate((p.T.ravel(), a.T.ravel(), q, b))
    print(n, m, e, 1, ' '.join(map(str, values.tolist())), '!',
          file=driver.stdin, flush=True)
    row = np.fromstring(driver.stdout.readline(), dtype=float, sep=' ')
    if row.size != 7 + n + 2 * m:
        raise RuntimeError("Missing or incomplete native result")
    x, z, s = np.split(row[7:], [n, n + m])
    cpp = check(data, row[0] == 1, row[3], row[4], x, z, s)
    cones = [clarabel.ZeroConeT(e), clarabel.NonnegativeConeT(m - e)]
    ref = clarabel.DefaultSolver(csc_matrix(np.triu(p)), q, csc_matrix(a),
                                 b, cones, settings).solve()
    rust = check(data, ref.status == clarabel.SolverStatus.Solved,
                 ref.r_prim, ref.r_dual, ref.x, ref.z, ref.s)
    if expected is not None:
        def variables(result, values):
            diff = np.abs(np.asarray(values)[-len(expected):] - expected)
            error = float(np.max(diff / np.maximum(1., np.abs(expected))))
            return result[0] and error <= 1e-8, max(error, result[1] or 0.)
        cpp, rust = variables(cpp, x), variables(rust, ref.x)
    return [optimum, *cpp, int(row[0]), row[1], *rust, str(ref.status), ref.obj_val]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    parser.add_argument("--output", type=Path, default="singular.csv")
    args = parser.parse_args()
    settings = clarabel.DefaultSettings()
    settings.verbose, settings.max_threads, settings.direct_solve_method = False, 1, "qdldl"
    missed = []
    with subprocess.Popen([args.driver.resolve(), "--timing"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as driver, \
            args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["family", "index", "optimum", "cpp_pass", "cpp_error",
                         "cpp_status", "cpp_cost", "rust_pass", "rust_error",
                         "rust_status", "rust_cost"])
        for family in (*FAMILIES, "parallel"):
            cpp = rust = 0
            indices = (*range(270), *REGRESSIONS.get(family, ()))
            cases = (enumerate(equalities()) if family == "parallel" else
                     ((i, (problem(family, i), None)) for i in indices))
            count = 0
            for i, (data, expected) in cases:
                count += 1
                result = compare(driver, data, settings, expected)
                writer.writerow([family, i, *result])
                cpp += result[1]
                rust += result[5]
                if not result[1]:
                    missed.append((family, i, result[:5]))
            print(f"{family} C++ {cpp}/{count}, Rust {rust}/{count}")
    if driver.returncode or missed:
        raise RuntimeError(f"Native exit code {driver.returncode}, failed cases {missed}")


if __name__ == "__main__":
    main()
