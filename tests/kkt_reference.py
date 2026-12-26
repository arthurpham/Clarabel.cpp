"""Compare both solvers with seeded problems constructed from known KKT points."""
import clarabel as cb
import numpy as np
import scipy.sparse as sp

from conic_reference import member


def quadratic(rng, k):
    n, e = 5 + k % 12, 1 + k % 3
    # Rank-deficient Hessian with weights spanning 2^32. Dyadic inputs
    # keep the constructed constraints exact through the scaling below.
    h = rng.integers(-4, 5, size=(n - 2, n)) / 8.
    weights = np.exp2(rng.integers(-16, 17, n - 2))
    weights[:2] = [2.**16, 2.**-16]
    p = (h.T * weights) @ h
    x = rng.integers(-4, 5, n) / 4.
    a = rng.integers(-8, 9, (e + 3*n, n)) / 8.
    a[-2*n:] = np.vstack([np.eye(n), -np.eye(n)])
    s, z = np.zeros(len(a)), np.zeros(len(a))
    z[:e] = rng.integers(-8, 9, e) / 4.
    z[e:e+n] = rng.integers(1, 9, n) / 4.
    s[-2*n:] = rng.integers(1, 9, 2*n) / 4.
    # Pin one variable to a very narrow interval or a singleton.
    s[[-2*n, -n]] = 0. if k % 4 == 0 else 2.**(-20 - k % 14)
    scale = np.exp2(rng.integers(-16, 17, len(a)))
    cones = [cb.ZeroConeT(e), cb.NonnegativeConeT(len(a)-e)]
    return p, x, a*scale[:, None], s*scale, z/scale, cones, [e]


def exponential(rng, k):
    count = 1 + k % 8
    n = count + 3
    p = np.diag(rng.uniform(.25, 2., n))
    x = rng.normal(size=n)
    a = np.zeros((3*count, n))
    a[::3, count:] = rng.normal(size=(count, 3))
    a[2::3, :count] = -np.eye(count)
    # A supporting normal at (u, 1, exp(u)) gives a complementary dual.
    u = rng.uniform(-2, 2, count)
    t = np.exp(u)
    scale = np.exp2(rng.integers(-3, 4, count))
    s = np.column_stack((u, np.ones(count), t)) * scale[:, None]
    z = np.column_stack((-t, (u-1)*t, np.ones(count))) / scale[:, None]
    specs = [-count] + ["e 3"] * count
    return p, x, a, s.ravel(), z.ravel(), [cb.ExponentialConeT()] * count, specs


def compare_known(driver, count=100):
    options = cb.DefaultSettings()
    options.verbose = False
    options.max_threads = 1
    options.direct_solve_method = "qdldl"
    for generate in (quadratic, exponential):
        rng = np.random.default_rng(738)
        worst = 0.
        for k in range(count):
            p, opt, a, s0, z0, cones, specs = generate(rng, k)
            # Set the data so opt is feasible and stationary with s0 and
            # z0. Together with complementarity this proves optimality.
            q, b = -p @ opt - a.T @ z0, a @ opt + s0
            value = opt @ (.5 * p @ opt + q)
            n, m = a.shape[1], b.size
            print(n, m, specs[0], *p.T.ravel(), *a.T.ravel(), *q, *b, *specs[1:],
                  file=driver.stdin, flush=True)
            row = np.fromstring(driver.stdout.readline(), sep=" ")
            tag = f"{generate.__name__} case {k}"
            if row.size != 5 + n + 2*m or not np.isfinite(row).all():
                raise RuntimeError(f"{tag} invalid output {row[:5]}")
            status, obj, rp, rd, dual = row[:5]
            x, z, s = np.split(row[5:], [n, n+m])
            ref = cb.DefaultSolver(sp.csc_matrix(np.triu(p)), q, sp.csc_matrix(a),
                                   b, cones, options).solve()
            costs = np.array([obj, dual, x @ (.5 * p @ x + q), ref.obj_val, ref.obj_val_dual])
            error = np.max(np.abs(costs - value)) / max(1., abs(value))
            norm = np.linalg.norm
            primal = norm(a @ x + s - b) / max(1., norm(b, np.inf) + norm(x) + norm(s))
            stationarity = norm(p @ x + q + a.T @ z) / max(1., norm(q, np.inf) + norm(x) + norm(z))
            residuals = [rp, rd, primal, stationarity, ref.r_prim, ref.r_dual]
            if (ref.status != cb.SolverStatus.Solved or status != int(ref.status)
                    or not error <= 1e-6 or not all(0 <= r <= 1e-8 for r in residuals)):
                raise RuntimeError(f"{tag} C++ {row[:5]}, Rust {ref.status}, "
                                   f"error {error}, residuals {residuals}")
            e = specs[0]
            if e >= 0:
                if np.any(s[:e]) or min(s[e:]) < 0 or min(z[e:]) < 0:
                    raise RuntimeError(f"{tag} polyhedral cone violation")
            else:
                for v, is_dual in [(s, False), (z, True)]:
                    if not all(member("e 3", block, is_dual) for block in v.reshape(-1, 3)):
                        raise RuntimeError(f"{tag} exponential cone violation")
            worst = max(worst, error)
        print(f"{count} {generate.__name__} KKT comparisons passed, maximum scaled cost error {worst:.3g}")
