"""Measure repeated setup + solve times for native and Rust QDLDL solvers."""

import argparse
import csv
from pathlib import Path
from statistics import median

import clarabel

from maros import SMOKE, load, native, reference


def compare(driver, problem, timeout, repeats):
    cpp, rust = [], []
    for i in range(repeats + 1):
        # Alternate execution order. Discard the first pair as a warmup.
        if i % 2:
            r = reference(timeout, *problem)
            c = native(driver, timeout, *problem)
        else:
            c = native(driver, timeout, *problem)
            r = reference(timeout, *problem)
        if not (c[0] == r[0] == "Solved" and
                abs(c[1] - r[1]) <= 1e-6 * max(1., abs(r[1])) and
                all(0 <= v <= 1e-8 for v in (*c[2:4], *r[2:4])) and
                c[5] > 0 and r[5] > 0):
            raise RuntimeError(f"Failed parity or invalid timing: C++ {c}, Rust {r}")
        if i:
            cpp.append(c[5])
            rust.append(r[5])
    return median(cpp), median(rust), c[4], r[4]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver")
    parser.add_argument("data", type=Path)
    parser.add_argument("--cases", nargs="+", default=SMOKE)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--timeout", type=float, default=120.)
    parser.add_argument("--output", default="timing.csv")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Expected at least one measured pair")
    print(f"Rust Clarabel {clarabel.__version__} QDLDL vs C++, "
          f"{args.repeats} measured pairs per problem")
    ratios = []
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
            out.flush()
            print(f"C++ {c*1000:.3f} ms, Rust {r*1000:.3f} ms, ratio {c/r:.3f}")
    print(f"Median C++ / Rust time ratio {median(ratios):.3f}")


if __name__ == "__main__":
    main()
