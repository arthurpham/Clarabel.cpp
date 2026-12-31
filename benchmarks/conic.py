"""Reproduce conic objective, residual, and single-thread timing checks."""
import argparse
from collections import Counter
import csv
import subprocess
import sys
from pathlib import Path
from statistics import median

import clarabel as cb
import numpy as np
import scipy.sparse as sp


def soc(dim):
    return f"s {dim}", cb.SecondOrderConeT(dim)


def gen(weights, tail):
    text = " ".join(map(str, weights))
    return f"g {len(weights)+tail} {tail} {text}", cb.GenPowerConeT(weights, tail)


def analytic():
    # In every problem x is scalar and minimizes x subject to the specified
    # slacks. The exact optimum is known from each cone definition.
    for k in (1, 2, 3, 4, 6, 10, 14, 99, 100, 1000, 2048, 5000, 10000, 20000):
        yield "soc-" + str(k), [soc(k+1)], [-1.] + [0.]*k, [0.] + [1.]*k, np.sqrt(k)
    for k in (1, 2, 3, 5, 7, 10, 15, 100, 1000, 1024, 5001, 10000, 20001):
        yield ("generalized-power-" + str(k), [gen([.4, .6], k)],
               [-1., -1.] + [0.]*k, [0., 0.] + [1.]*k, np.sqrt(k))
    # Slacks (0,1,x), (x,x,1), and a symmetric 3x3 matrix with all
    # diagonal entries x and off-diagonal entries one, respectively.
    blocks = [
        ("exponential", ("e 3", cb.ExponentialConeT()), [0., 0., -1.], [0., 1., 0.]),
        ("power", ("p 3 0.4", cb.PowerConeT(.4)), [-1., -1., 0.], [0., 0., 1.]),
        ("psd", ("d 3", cb.PSDTriangleConeT(3)), [-1., 0., -1., 0., 0., -1.],
         [0., np.sqrt(2), 0., np.sqrt(2), np.sqrt(2), 0.]),
    ]
    for family, cone, a, b in blocks:
        for count in [1, 10, 100]:
            yield f"{family}-{count}", [cone] * count, a * count, b * count, 1.


def problems(repeats):
    for label, cones, rows, rhs, known in analytic():
        yield (label, cones, np.zeros((1, 1)), np.ones(1),
               np.array(rows)[:, None], np.array(rhs), known), repeats
    # Seeded stress tests with known strict feasibility and positive definite P.
    families = [
        (133, "random-soc", [
            [("s", d) for d in dims] for dims in
            ([3], [5], [2, 5], [5, 3, 6], [20, 3, 30, 2, 7], [55, 108])
        ]),
        (142, "random-power", [
            [([.4, .6], 1)], [([.2, .3, .5], 2)], [([.8, .2], 1), ("s", 5)],
            [("s", 5), ([.3, .7], 10), ("s", 6)],
            [([.5, .5], 20), ([.2, .2, .6], 1), ([.5, .5], 30)],
            [([.4, .6], 55), ("s", 108)],
        ]),
    ]
    for seed, title, groups in families:
        rng = np.random.default_rng(seed)
        for i, specs in enumerate(groups):
            cones = [soc(d) if w == "s" else gen(w, d) for w, d in specs]
            m = sum(d + (0 if w == "s" else len(w)) for w, d in specs)
            n = min(18, 2*m)
            for test in range(20):
                v = rng.normal(size=(n, n))
                p = v.T @ v + .1 * np.eye(n)
                q = rng.normal(size=n)
                a = rng.normal(size=(m, n))
                b = rng.normal(size=m)
                j = 0
                for w, d in specs:
                    if w == "s":
                        b[j] = 1 + np.linalg.norm(b[j+1:j+d])
                        j += d
                    else:
                        k = len(w)
                        b[j:j+k] = 1 + np.linalg.norm(b[j+k:j+k+d])
                        j += d + k
                b += a @ rng.normal(size=n)
                yield (f"{title}-{i}-{test}", cones, p, q, a, b, None), 0
    for case in varied():
        yield case, repeats
    for case in exponential_envelopes():
        yield case, repeats


def exponential_envelopes():
    # Each scenario constrains t[group] >= exp(offset - features @ x).
    # The four groups share eight variables. x=0, t=2 is strictly feasible.
    n, groups = 8, 4
    for count in (100, 500, 1000):
        rng = np.random.default_rng(801 + count)
        rows = np.arange(count)
        a = np.zeros((3 * count, n + groups))
        first = rng.integers(n, size=count)
        second = (first + rng.integers(1, n, size=count)) % n
        a[3 * rows, first] = rng.integers(-128, 129, size=count) / 128
        a[3 * rows, second] = rng.integers(-128, 129, size=count) / 128
        a[3 * rows + 2, n + rows % groups] = -1.
        b = np.zeros(3 * count)
        b[::3] = rng.integers(-128, 129, size=count) / 256
        b[1::3] = 1.
        x0 = rng.integers(-128, 129, size=n) / 128
        cones = [("e 3", cb.ExponentialConeT())] * count
        # Minimize mean(t) + ||t||^2 / 64 + penalty * ||x-x0||^2 / 2
        # up to a constant. Keep the scenarios fixed when varying penalty.
        for trial, penalty in enumerate((.125, 1.)):
            p = np.diag(np.r_[np.full(n, penalty), np.full(groups, 1/32)])
            q = np.r_[-penalty * x0, np.full(groups, 1/groups)]
            yield f"varied-exp-envelope-{count}-{trial}", cones, p, q, a, b, None


def varied():
    # Different rows in each block couple the same decision variables.
    # Construct a strictly feasible point and a positive definite Hessian
    # so we can verify both cone memberships and a dual bound independently.
    for seed, family in enumerate(("exponential", "power", "psd"), start=700):
        rng = np.random.default_rng(seed)
        for count in (1, 4, 12, 24):
            for trial in range(3):
                cones, slack = [], []
                for i in range(count):
                    if family == "exponential":
                        cones.append(("e 3", cb.ExponentialConeT()))
                        slack.extend((0., 1., 2.))
                    elif family == "power":
                        alpha = rng.uniform(.1, .9)
                        cones.append((f"p 3 {alpha}", cb.PowerConeT(alpha)))
                        slack.extend((1., 1., 0.))
                    else:
                        k = 2 + (i + trial) % 3
                        cones.append((f"d {k}", cb.PSDTriangleConeT(k)))
                        slack.extend(np.eye(k)[np.tril_indices(k)])
                n = min(12, len(slack))
                v = rng.normal(size=(n, n))
                p = v.T @ v + .5 * np.eye(n)
                q = rng.normal(size=n)
                a = rng.normal(size=(len(slack), n))
                b = slack + a @ rng.normal(size=n)
                yield f"varied-{family}-{count}-{trial}", cones, p, q, a, b, None


def check_generated(case, result):
    """Check both cones, stationarity, and the dual bound without Rust."""
    label, cones, p, q, a, b, _ = case
    x, z, s = np.split(result[7:], [len(q), len(q) + len(b)])
    norm = np.linalg.norm
    primal = norm(a @ x + s - b) / max(1., norm(b, np.inf) + norm(x) + norm(s))
    g = q + a.T @ z
    dual = norm(p @ x + g) / max(1., norm(q, np.inf) + norm(x) + norm(z))
    cost = x @ (.5 * p @ x + q)
    # P is positive definite by construction. Minimize the Lagrangian
    # over x at the returned multiplier to compute the dual objective.
    lower = -.5 * g @ np.linalg.solve(p, g) - b @ z
    gap = max(abs(cost - lower), abs(cost - result[1]), abs(cost - result[2]),
              abs(s @ z)) / max(1., abs(cost))
    if not (primal <= 1e-8 and dual <= 1e-8 and gap <= 1e-6):
        raise RuntimeError(f"KKT failure on {label}: {primal=} {dual=} {gap=}")
    check_cones(label, cones, s, z)
    return gap


def check_cones(label, cones, s, z):
    """Check primal and dual membership, including boundary points."""
    norm = np.linalg.norm
    start = 0
    for spec, _ in cones:
        kind, dim, *args = spec.split()
        k = int(dim)
        end = start + (k * (k + 1) // 2 if kind == "d" else k)
        for v, is_dual in ((s[start:end], False), (z[start:end], True)):
            if kind == "s":
                margin = v[0] - norm(v[1:])
            elif kind == "e":
                # The dual maps to the primal via (-y, -x, e*z).
                x0, y, z0 = (-v[1], -v[0], np.e * v[2]) if is_dual else v
                if y > 0:
                    with np.errstate(over="ignore"):
                        margin = z0 - y * np.exp(x0 / y)
                else:
                    margin = min(y, z0, -x0)
            elif kind == "p":
                alpha = float(args[0])
                w = np.array([alpha, 1. - alpha])
                head = v[:2] / w if is_dual else v[:2]
                margin = min(head.min(), np.prod(np.maximum(head, 0.) ** w) - abs(v[2]))
            elif kind == "d":
                # Packed upper triangle by columns, with sqrt(2) off-diagonals.
                mat = np.zeros((k, k))
                i, j = np.tril_indices(k)
                mat[i, j] = mat[j, i] = v / np.where(i == j, 1., np.sqrt(2.))
                margin = np.linalg.eigvalsh(mat)[0]
            elif kind == "g":
                w = np.array(args[1:], dtype=float)
                head = v[:len(w)] / (w if is_dual else 1.)
                margin = min(head.min(), np.prod(np.maximum(head, 0.) ** w) - norm(v[len(w):]))
            else:
                raise ValueError(f"Unexpected generated cone {kind}")
            if not margin >= -1e-8 * max(1., norm(v)):
                raise RuntimeError(f"Cone violation on {label}: {spec} {is_dual=} {margin=}")
        start = end


def driver_payload(pp, q, a, b, specs, runs):
    """Encode column-major input once, outside both solver timers."""
    lines = [f"{len(q)} {len(b)} {-len(specs)} {runs}"]
    lines.extend(" ".join(map(str, values.ravel(order="F"))) for values in (pp, a, q, b))
    return "\n".join(lines + [" ".join(specs)]) + "\n"


def solve_reference(label, specs, rust_data):
    try:
        return cb.DefaultSolver(*rust_data).solve()
    except BaseException as exc:
        # PyO3's PanicException inherits directly from BaseException.
        # Only classify the observed 0.11.1 generalized power assertion.
        if (type(exc).__module__ != "pyo3_runtime" or
                type(exc).__name__ != "PanicException" or
                str(exc) != "assertion failed: ζ > T::zero()" or
                not any(spec.startswith("g ") for spec in specs)):
            raise
        print(f"Rust reference panic on {label}: {exc}", file=sys.stderr)
        return None


def compare(child, case, opts, repeats, solve_rust=None):
    label, cones, p, q, a, b, known = case
    specs, types = zip(*cones)
    pp = np.triu(p)
    rust_data = sp.csc_matrix(pp), q, sp.csc_matrix(a), b, list(types), opts
    # For generated cases request one solve at a time to receive the dual
    # and slack vectors. Both solvers time only construction and solve.
    runs = repeats + 1
    batch = runs if known is not None else 1
    payload = driver_payload(pp, q, a, b, specs, batch)
    cpp_time, rust_time = [], []

    def cpp(first):
        if first or batch == 1:
            child.stdin.write(payload)
        print("!", file=child.stdin, flush=True)
        line = child.stdout.readline()
        data = np.fromstring(line, dtype=float, sep=" ")
        if len(data) != len(q) + 7 + (2 * len(b) if known is None else 0):
            raise RuntimeError(f"Missing result on {label}: {line}")
        return data

    def reference():
        if solve_rust is not None:
            return solve_rust()
        return solve_reference(label, specs, rust_data)

    checked_gap = None
    panic = False
    for i in range(runs):
        if i % 2 == 0:
            c = cpp(i == 0)
            r = reference()
        else:
            r = reference()
            c = cpp(i == 0)
        panic |= r is None
        if not (np.isfinite(c).all() and c[0] == 1 and max(c[3], c[4]) <= 1e-8):
            raise RuntimeError(f"Native convergence failure on {label}: {c[:7]}")
        if known is None:
            checked_gap = check_generated(case, c)
        elif not all(abs(value - known) < 1e-6 * max(1., abs(known))
                     for value in (c[1], c[2], c[7])):
            raise RuntimeError(f"Analytic optimum missed on {label}: expected {known}, got {c[:8]}")
        if label.startswith("varied-exp-envelope-") and r.status != cb.SolverStatus.Solved:
            raise RuntimeError(f"Reference convergence failure on {label}: {r.status}")
        if r is not None and r.status == cb.SolverStatus.Solved:
            if not (abs(c[1] - r.obj_val) <= 1e-6 * max(1., abs(r.obj_val))
                    and max(r.r_prim, r.r_dual) <= 1e-8):
                raise RuntimeError(f"Reference comparison failed on {label} at repetition {i}")
        if i:
            cpp_time.append(c[6])
            if r is not None:
                rust_time.append(r.solve_time)
    scaled = xdiff = None
    if not panic:
        scaled = abs(c[1] - r.obj_val) / max(1., abs(r.obj_val))
        xdiff = np.linalg.norm(c[7:7+len(q)] - r.x) / max(1., np.linalg.norm(r.x))
    cpp_ok = c[0] == 1 and max(c[3], c[4]) <= 1e-8
    if known is not None:
        cpp_ok &= abs(c[1] - known) < 1e-6 * max(1., abs(known))
    paired = (cpp_ok and not panic and r.status == cb.SolverStatus.Solved and
              max(r.r_prim, r.r_dual) <= 1e-8 and scaled <= 1e-6)
    return dict(name=label, expected=known, cpp_ok=int(cpp_ok), strict_match=int(paired),
                cpp_status=int(c[0]), rust_status="ReferencePanic" if panic else str(r.status),
                cpp_cost=c[1], rust_cost=None if panic else r.obj_val, scaled_cost_difference=scaled,
                relative_x_distance=xdiff, cpp_primal=c[3], cpp_dual=c[4],
                checked_gap=checked_gap, rust_primal=None if panic else r.r_prim,
                rust_dual=None if panic else r.r_dual,
                cpp_iters=int(c[5]), rust_iters=None if panic else r.iterations,
                cpp_seconds=median(cpp_time) if cpp_time else None,
                rust_seconds=median(rust_time) if rust_time and not panic else None,
                timing_ratio=median(cpp_time)/median(rust_time) if paired and cpp_time else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--output", type=Path, default="conic.csv")
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    opts = cb.DefaultSettings()
    opts.max_threads, opts.verbose, opts.direct_solve_method = 1, False, "qdldl"
    print("Rust Clarabel", cb.__version__, "QDLDL")
    results = []
    with subprocess.Popen([str(args.probe.resolve()), "--timing"], text=True, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as child, args.output.open("w", newline="") as file:
        for problem, repeats in problems(args.repeats):
            row = compare(child, problem, opts, repeats)
            if not results:
                writer = csv.DictWriter(file, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            results.append(row)
    if child.returncode:
        raise RuntimeError(f"Driver returned {child.returncode}")
    for name in ("soc", "generalized-power", "exponential", "power", "psd", "random-soc",
                 "random-power", "varied-exponential", "varied-power", "varied-psd",
                 "varied-exp-envelope"):
        group = [r for r in results if r["name"].startswith(name+"-")]
        matches = sum(r["strict_match"] for r in group)
        ok = sum(r["cpp_ok"] for r in group)
        timings = [r["timing_ratio"] for r in group if r["timing_ratio"]]
        summary = f"native {ok}/{len(group)}, strict matches {matches}/{len(group)}"
        if timings:
            summary += f", median C++/Rust {median(timings):.3f}"
        print(name, summary)
    print("Total", len(results), "problems")
    print("Rust status counts", dict(Counter(r["rust_status"] for r in results)))
    print("Maximum independent scaled gap",
          max(r["checked_gap"] for r in results if r["checked_gap"] is not None))
    if any(r["rust_status"] == "Solved" and not r["strict_match"] for r in results):
        raise SystemExit("Jointly solved cases failed the numerical comparison")
    if any(not r["cpp_ok"] for r in results):
        raise SystemExit("A native problem missed its tolerance")


if __name__ == "__main__":
    main()
