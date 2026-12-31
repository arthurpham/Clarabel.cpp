"""Measure both Win32 builds and the native Rust solver on one runner."""
import argparse
import csv
import itertools
import math
import subprocess
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import maros
import native32


def compare(rust, paths, problem, repeats):
    p, q, a, b, e = problem
    cones = [{"ZeroConeT": e}, {"NonnegativeConeT": b.size - e}]
    solve = native32.prepare(rust, p, q, a, b, cones)
    payload = maros.encode(*problem)
    orders = list(itertools.permutations(range(3)))
    with ExitStack() as stack:
        drivers = []
        for path in paths:
            child = stack.enter_context(subprocess.Popen(
                [str(path.resolve()), "--stream"], text=True,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE))
            child.stdin.write(payload)
            drivers.append(child)
        # Discard one full cycle of warmups. Each solver then appears in
        # each position equally often, including before and after each other.
        for k in range(repeats + len(orders)):
            results = [None] * 3
            for i in orders[k % len(orders)]:
                if i == 2:
                    r = solve()
                    result = (str(r.status), r.obj_val, r.r_prim, r.r_dual,
                              r.iterations, r.solve_time)
                else:
                    print(120, file=drivers[i].stdin, flush=True)
                    result = maros.parse_result(drivers[i].stdout.readline())
                results[i] = result
            ref = results[2][1]
            for status, cost, rp, rd, _, seconds in results:
                if not (status == "Solved" and math.isfinite(ref) and
                        abs(cost - ref) <= 1e-6 * max(1., abs(ref)) and
                        0 <= rp <= 1e-8 and 0 <= rd <= 1e-8 and
                        0 < seconds < math.inf):
                    raise RuntimeError(f"Invalid numerical result or time {results}")
            if k >= len(orders):
                yield results
    if any(d.returncode for d in drivers):
        raise RuntimeError("C++ benchmark failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "candidate", "rust", "data"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--cases", nargs="+", default=maros.SMOKE + maros.SMALL_MIXED +
        ["QFORPLAN", "GOULDQP3", "QSHIP04S", "QSHARE2B",
         "PRIMAL2", "PRIMAL3", "PRIMAL4"])
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--output", type=Path, default="qp32.csv")
    args = parser.parse_args()
    if args.repeats <= 0 or args.repeats % 6:
        parser.error("repeats must be a positive multiple of six")
    with subprocess.Popen([str(args.rust.resolve())], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as rust, \
            args.output.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["case", "sample", "solver", "status", "objective",
                         "r_prim", "r_dual", "iterations", "seconds"])
        for name in args.cases:
            problem = maros.load(args.data / f"{name}.mat")
            samples = list(compare(rust, (args.base, args.candidate), problem, args.repeats))
            for k, sample in enumerate(samples):
                for solver, result in zip(("base", "candidate", "rust"), sample):
                    writer.writerow([name, k, solver, *result])
            base, new, ref = [median(r[5] for r in results) for results in zip(*samples)]
            identical = all(b[:5] == n[:5] for b, n, _ in samples)
            print(f"Win32 {name} base {base*1e3:.5f} ms, candidate {new*1e3:.5f} ms, "
                  f"Rust {ref*1e3:.5f} ms, candidate/base {new/base:.4f}, "
                  f"candidate/Rust {new/ref:.4f}, identical C++ results {identical}")
    if rust.returncode:
        raise RuntimeError("Rust benchmark failed")


if __name__ == "__main__":
    main()
