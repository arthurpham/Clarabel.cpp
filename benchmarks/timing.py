"""Measure repeated setup + solve times for native and Rust QDLDL solvers."""

import argparse
import csv
import os
import subprocess
from pathlib import Path
from statistics import median

import clarabel

from maros import SMOKE, encode, load, parse_result, reference


def compare(driver, problem, timeout, repeats, solve_rust=None):
    cpp, rust = [], []
    # Warm both processes once, then reconstruct both solvers on every run.
    # Only input data and process-level resources (e.g. the allocator) persist.
    with subprocess.Popen([driver, "--stream"], text=True, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as child:
        child.stdin.write(encode(*problem))

        def native():
            print(timeout, file=child.stdin, flush=True)
            line = child.stdout.readline()
            if not line:
                raise RuntimeError("C++ timing driver exited before reporting results")
            return parse_result(line)

        def rust_result():
            if solve_rust is None:
                return reference(timeout, *problem)
            r = solve_rust()
            return str(r.status), r.obj_val, r.r_prim, r.r_dual, r.iterations, r.solve_time

        for i in range(repeats + 1):
            # Alternate execution order. Discard the first pair as a warmup.
            if i % 2:
                r = rust_result()
                c = native()
            else:
                c = native()
                r = rust_result()
            if not (c[0] == r[0] == "Solved" and
                    abs(c[1] - r[1]) <= 1e-6 * max(1., abs(r[1])) and
                    all(0 <= v <= 1e-8 for v in (*c[2:4], *r[2:4])) and
                    c[5] > 0 and r[5] > 0):
                raise RuntimeError(f"Failed parity or invalid timing: C++ {c}, Rust {r}")
            if i:
                cpp.append(c[5])
                rust.append(r[5])
    if child.returncode:
        raise subprocess.CalledProcessError(child.returncode, child.args)
    return median(cpp), median(rust), c[4], r[4]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver")
    parser.add_argument("data", type=Path)
    parser.add_argument("--cases", nargs="+", default=SMOKE)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--timeout", type=float, default=120.)
    parser.add_argument("--output", default="timing.csv")
    parser.add_argument("--label", default="", help="C++ compiler or build label")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Expected at least one measured pair")
    label = f" ({args.label})" if args.label else ""
    print(f"Rust Clarabel {clarabel.__version__} QDLDL vs C++{label}, "
          f"{args.repeats} measured pairs per problem")
    ratios = []
    report = [
        f"### Repeated QDLDL setup and solve times{label}",
        f"Median of {args.repeats} runs per problem, excluding one warmup.",
        f"The Rust reference is Clarabel {clarabel.__version__} via Python.",
        "",
        "| Problem | C++ (ms) | Rust (ms) | C++ / Rust |",
        "|---|---:|---:|---:|",
    ]
    with open(args.output, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["problem", "cpp_seconds", "rust_seconds", "cpp_iterations",
                         "rust_iterations", "cpp_over_rust"])
        for name in args.cases:
            print(name, end=" ", flush=True)
            problem = load(args.data / f"{name}.mat")
            c, r, ci, ri = compare(args.driver, problem, args.timeout, args.repeats)
            ratios.append(c / r)
            writer.writerow([name, c, r, ci, ri, c / r])
            report.append(f"| {name} | {c*1000:.3f} | {r*1000:.3f} | {c/r:.3f} |")
            out.flush()
            print(f"C++ {c*1000:.3f} ms, Rust {r*1000:.3f} ms, ratio {c/r:.3f}, "
                  f"C++ iterations {ci}, Rust iterations {ri}")
    headline = f"Median C++ / Rust time ratio {median(ratios):.3f}"
    print(headline)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        report.extend(["", headline])
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            print("\n".join(report), file=summary)


if __name__ == "__main__":
    main()
