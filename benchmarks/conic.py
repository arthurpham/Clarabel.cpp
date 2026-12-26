"""Reproduce conic objective, residual, and single-thread timing checks."""
import argparse
import csv
import subprocess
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


def generated():
    for label, cones, rows, rhs, known in analytic():
        yield (label, cones, np.zeros((1, 1)), np.ones(1),
               np.array(rows)[:, None], np.array(rhs), known)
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
                yield f"{title}-{i}-{test}", cones, p, q, a, b, None


def compare(child, case, opts, repeats):
    label, cones, p, q, a, b, known = case
    specs, types = zip(*cones)
    pp = np.triu(p)
    rust_data = sp.csc_matrix(pp), q, sp.csc_matrix(a), b, list(types), opts
    # Discard one paired warmup on analytic problems. The generated stress
    # tests check solution quality only and do not enter timing summaries.
    runs = 1 if known is None else repeats + 1
    print(len(q), len(b), -len(types), runs, file=child.stdin)
    for values in (pp, a, q, b):
        print(" ".join(map(str, values.ravel(order="F"))), file=child.stdin)
    print(*specs, file=child.stdin)
    cpp_time, rust_time = [], []

    def cpp():
        print("!", file=child.stdin, flush=True)
        line = child.stdout.readline()
        data = np.fromstring(line, dtype=float, sep=" ")
        if len(data) != len(q) + 7:
            raise RuntimeError(f"Missing result on {label}: {line}")
        return data

    for i in range(runs):
        if i % 2 == 0:
            c = cpp()
            r = cb.DefaultSolver(*rust_data).solve()
        else:
            r = cb.DefaultSolver(*rust_data).solve()
            c = cpp()
        if not (np.isfinite(c).all() and c[0] == 1 and max(c[3], c[4]) <= 1e-8):
            raise RuntimeError(f"Native convergence failure on {label}: {c[:7]}")
        if i:
            cpp_time.append(c[6])
            rust_time.append(r.solve_time)
    scaled = abs(c[1] - r.obj_val) / max(1., abs(r.obj_val))
    xdiff = np.linalg.norm(c[7:] - r.x) / max(1., np.linalg.norm(r.x))
    cpp_ok = c[0] == 1 and max(c[3], c[4]) <= 1e-8
    if known is not None:
        cpp_ok &= abs(c[1] - known) < 1e-6 * max(1., abs(known))
    paired = (cpp_ok and r.status == cb.SolverStatus.Solved and
              max(r.r_prim, r.r_dual) <= 1e-8 and scaled <= 1e-6)
    return dict(name=label, expected=known, cpp_ok=int(cpp_ok), strict_match=int(paired),
                cpp_status=int(c[0]), rust_status=str(r.status),
                cpp_cost=c[1], rust_cost=r.obj_val, scaled_cost_difference=scaled,
                relative_x_distance=xdiff, cpp_primal=c[3], cpp_dual=c[4],
                rust_primal=r.r_prim, rust_dual=r.r_dual,
                cpp_iters=int(c[5]), rust_iters=r.iterations,
                cpp_seconds=median(cpp_time) if cpp_time else None,
                rust_seconds=median(rust_time) if rust_time else None,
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
        for problem in generated():
            row = compare(child, problem, opts, args.repeats)
            if not results:
                writer = csv.DictWriter(file, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            results.append(row)
    if child.returncode:
        raise RuntimeError(f"Driver returned {child.returncode}")
    for name in ("soc", "generalized-power", "exponential", "power", "psd", "random-soc", "random-power"):
        group = [r for r in results if r["name"].startswith(name+"-")]
        matches = sum(r["strict_match"] for r in group)
        ok = sum(r["cpp_ok"] for r in group)
        timings = [r["timing_ratio"] for r in group if r["timing_ratio"]]
        summary = f"native {ok}/{len(group)}, strict matches {matches}/{len(group)}"
        if timings:
            summary += f", median C++/Rust {median(timings):.3f}"
        print(name, summary)
    print("Total", len(results), "problems")
    if any(r["rust_status"] == "Solved" and not r["strict_match"] for r in results):
        raise SystemExit("Jointly solved cases failed the numerical comparison")
    if any(not r["cpp_ok"] for r in results):
        raise SystemExit("A native problem missed its tolerance")


if __name__ == "__main__":
    main()
