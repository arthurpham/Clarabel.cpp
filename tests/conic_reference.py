"""Compare mixed and individual cone projections with Clarabel.rs."""
import clarabel as cb
import numpy as np
import scipy.sparse as sp


def member(spec, v, dual):
    """Check feasibility directly in the original problem units."""
    kind, dim, *args = spec.split()
    tol = 1e-8 * max(1., np.linalg.norm(v))
    if kind == "s":
        return np.linalg.norm(v[1:]) <= v[0] + tol
    if kind == "d":
        mat = np.zeros((int(dim), int(dim)))
        mat[np.tril_indices(int(dim))] = v / np.sqrt(2)
        mat += mat.T
        mat[np.diag_indices(int(dim))] /= np.sqrt(2)
        return np.linalg.eigvalsh(mat)[0] >= -tol
    if kind == "e":
        # Map the dual exponential cone onto its primal.
        x, y, t = (-v[1], -v[0], np.e * v[2]) if dual else v
        if y <= 0 or t <= 0:
            return min(y, t) >= -tol and x <= tol
        return x <= y * (np.log(t) - np.log(y)) + tol
    if kind == "p":
        a = float(args[0])
        weights = np.array([a, 1 - a])
    elif kind == "g":
        weights = np.array(args[1:], dtype=float)
    else:
        raise ValueError(spec)
    head = v[:len(weights)]
    if dual:
        head = head / weights
    radius = np.prod(np.maximum(head, 0) ** weights)
    return min(head) >= -tol and np.linalg.norm(v[len(weights):]) <= radius + tol


def compare_cones(driver):
    rng = np.random.default_rng(417)
    types = [
        ("s 3", cb.SecondOrderConeT(3), [1., 0., 0.]),
        ("s 20", cb.SecondOrderConeT(20), [1.] + [0.] * 19),
        ("e 3", cb.ExponentialConeT(), [0., 1., 2.]),
        ("p 3 0.35", cb.PowerConeT(.35), [1., 1., 0.]),
        ("g 5 2 0.2 0.3 0.5", cb.GenPowerConeT([.2, .3, .5], 2),
         [1., 1., 1., 0., 0.]),
        ("d 3", cb.PSDTriangleConeT(3), [1., 0., 1., 0., 0., 1.]),
    ]
    settings = cb.DefaultSettings()
    settings.verbose = False
    settings.direct_solve_method = "qdldl"
    settings.max_threads = 1
    count = 0
    worst = 0.
    for group in [[cone] for cone in types] + [types]:
        specs, cones, blocks = zip(*group)
        b = np.concatenate(blocks)
        for case in range(6):
            # x=0 is strictly feasible. Strict convexity gives a unique x.
            n = min(12, len(b))
            p = np.diag(rng.uniform(.5, 2., n))
            q = rng.normal(size=n) * 2
            a = rng.normal(size=(len(b), n))
            ref = cb.DefaultSolver(sp.csc_matrix(p), q, sp.csc_matrix(a), b,
                                   list(cones), settings).solve()
            print(n, len(b), -len(group), *p.T.flatten(), *a.T.flatten(), *q, *b,
                  *specs, file=driver.stdin, flush=True)
            row = np.array(driver.stdout.readline().split(), dtype=float)
            tag = f"{specs} case {case}"
            if row.size != 5 + n + 2 * len(b) or not np.isfinite(row).all():
                raise RuntimeError(f"{tag}: invalid C++ result {row}")
            status, obj, rp, rd, dual = row[:5]
            x, z, s = np.split(row[5:], [n, n + len(b)])
            error = max(abs(obj - ref.obj_val), abs(dual - ref.obj_val_dual))
            error /= max(1., abs(ref.obj_val))
            worst = max(worst, error)
            if (ref.status != cb.SolverStatus.Solved or status != int(ref.status)
                    or max(rp, rd, ref.r_prim, ref.r_dual) > 1e-8 or error > 1e-6
                    or not np.allclose(a @ x + s, b, atol=1e-6, rtol=1e-6)
                    or not np.allclose(p @ x + q + a.T @ z, 0., atol=1e-6)
                    or np.linalg.norm(x - ref.x) > 1e-3 * max(1., np.linalg.norm(ref.x))):
                raise RuntimeError(f"{tag}: C++ status {status}, Rust {ref.status}, "
                                   f"error {error}, residuals {rp}, {rd}")
            start = 0
            for spec, block in zip(specs, blocks):
                span = slice(start, start + len(block))
                if not (member(spec, s[span], False) and member(spec, z[span], True)):
                    raise RuntimeError(f"{tag}: invalid slack or dual in {spec}")
                start += len(block)
            count += 1
    print(f"{count} conic comparisons passed, maximum scaled cost error {worst:.3e}")
