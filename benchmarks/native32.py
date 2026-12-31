"""Compare 32-bit C++ against the official Rust crate built for the same target."""
import argparse
import csv
import json
import os
import subprocess
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import clarabel
import numpy as np
import scipy.sparse as sp

import conic
import maros
import timing


def csc(matrix):
    a = sp.csc_matrix(matrix)
    return dict(m=a.shape[0], n=a.shape[1], colptr=a.indptr.tolist(),
                rowval=a.indices.tolist(), nzval=a.data.tolist())


def cone(spec):
    kind, dim, *args = spec.split()
    if kind == "s":
        return {"SecondOrderConeT": int(dim)}
    if kind == "e":
        return {"ExponentialConeT": []}
    if kind == "p":
        return {"PowerConeT": float(args[0])}
    raise ValueError(f"Unexpected benchmark cone {spec}")


def send_problem(child, p, q, a, b, cones):
    # Both drivers parse the same doubles before starting their timers.
    data = [csc(p), q.tolist(), csc(a), b.tolist(), cones]
    print(json.dumps(data, allow_nan=False), file=child.stdin, flush=True)


def prepare(child, p, q, a, b, cones):
    send_problem(child, p, q, a, b, cones)

    def solve():
        print("!", file=child.stdin, flush=True)
        line = child.stdout.readline()
        if not line:
            raise RuntimeError("32-bit Rust reference exited without a result")
        status, cost, rp, rd, iters, seconds, x = json.loads(line)
        if (status != "Solved" or not seconds > 0 or not (0 <= rp <= 1e-8 and 0 <= rd <= 1e-8)
                or len(x) != len(q) or not np.isfinite(x).all()):
            raise RuntimeError(f"32-bit Rust reference failed: {line[:200]}")
        return SimpleNamespace(status=clarabel.SolverStatus.Solved, obj_val=cost, x=x,
                               r_prim=rp, r_dual=rd, iterations=iters, solve_time=seconds)
    return solve


def compare(args, rust, cpp):
    for label in maros.SMOKE:
        problem = maros.load(args.data / f"{label}.mat")
        p, q, a, b, e = problem
        cones = [{"ZeroConeT": e}, {"NonnegativeConeT": b.size - e}]
        solve = prepare(rust, p, q, a, b, cones)
        c, r, ci, ri = timing.compare(args.qp.resolve(), problem, 120., 7, solve)
        yield "qp", label, c, r, ci, ri
    for case, repeats in conic.problems(7):
        label, cones, p, q, a, b, _ = case
        # BLAS-free subset with strict convergence on the reference suite.
        if not repeats or not all(spec[0] in ("e", "p", "s") for spec, _ in cones):
            continue
        solve = prepare(rust, np.triu(p), q, a, b, [cone(spec) for spec, _ in cones])
        row = conic.compare(cpp, case, None, repeats, solve)
        if not row["strict_match"]:
            raise RuntimeError(f"32-bit numerical comparison failed: {row}")
        family = label.rsplit("-", 2 if label.startswith("varied-") else 1)[0]
        yield (family, label, row["cpp_seconds"], row["rust_seconds"],
               row["cpp_iters"], row["rust_iters"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("rust", "qp", "conic", "data", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--compiler", required=True)
    args = parser.parse_args()
    pipes = dict(text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    ratios = {}
    with subprocess.Popen([args.rust.resolve()], **pipes) as rust, \
            subprocess.Popen([args.conic.resolve(), "--timing"], **pipes) as cpp, \
            args.output.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["family", "problem", "cpp_seconds", "rust_seconds",
                         "cpp_iters", "rust_iters", "cpp_over_rust"])
        for group, label, c, r, ci, ri in compare(args, rust, cpp):
            ratios.setdefault(group, []).append(c / r)
            writer.writerow([group, label, c, r, ci, ri, c / r])
            print(f"{label} C++ {c*1000:.4f} ms, Rust {r*1000:.4f} ms, ratio {c/r:.4f}, "
                  f"C++ iterations {ci}, Rust iterations {ri}")
    if rust.returncode or cpp.returncode:
        raise RuntimeError("Benchmark driver exited unsuccessfully")
    lines = [f"### 32-bit C++ vs 32-bit Rust 0.11.1 ({args.compiler})",
             "", "| Family | Cases | Median C++ / Rust |", "|---|---:|---:|"]
    for group, values in ratios.items():
        lines.append(f"| {group} | {len(values)} | {median(values):.4f} |")
    summary = "\n".join(lines)
    print(summary)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as out:
            print(summary, file=out)


if __name__ == "__main__":
    main()
