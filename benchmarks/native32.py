"""Compare C++ against the official Rust crate built for the same target."""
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

import conic
import maros
from native_qp import measure, send_problem, solve_rust


def cone(spec):
    kind, dim, *args = spec.split()
    if kind == "s":
        return {"SecondOrderConeT": int(dim)}
    if kind == "e":
        return {"ExponentialConeT": []}
    if kind == "p":
        return {"PowerConeT": float(args[0])}
    if kind == "g":
        return {"GenPowerConeT": [list(map(float, args[1:])), int(args[0])]}
    raise ValueError(f"Unexpected benchmark cone {spec}")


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


def native_reference(rust, genpower):
    result = solve_rust(rust, genpower=genpower)
    if result is None:
        return None
    (status, obj, rp, rd, iters, seconds), x, z, s = result
    return SimpleNamespace(status=getattr(clarabel.SolverStatus, status), obj_val=obj,
                           r_prim=rp, r_dual=rd, iterations=iters, solve_time=seconds,
                           x=x, z=z, s=s)


def check_width(child, bits):
    if child.stdout.readline().strip() != str(bits):
        raise RuntimeError(f"Expected a {bits}-bit executable")


def compare(args, rust, cpp):
    for i, label in enumerate(maros.SMOKE):
        problem = maros.load(args.data / f"{label}.mat")
        with subprocess.Popen([args.qp.resolve(), "--full"], text=True, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as qp:
            check_width(qp, args.bits)
            row = measure(qp, rust, problem, i % 2, 8)
        if qp.returncode or not row["match"]:
            raise RuntimeError(f"Native QP comparison failed on {label}: {row}")
        yield dict(family="qp", problem=label, cpp_seconds=row["cpp_seconds"],
                   rust_seconds=row["rust_seconds"], cpp_iters=row["cpp_iterations"],
                   rust_iters=row["rust_iterations"], cpp_over_rust=row["cpp_over_rust"],
                   rust_status=row["rust_status"], match=row["match"],
                   verified_match=row["verified_match"], cpp_checked=row["cpp_checked"],
                   rust_checked=row["rust_checked"])
    for case, repeats in conic.problems(8):
        label, cones, p, q, a, b, _ = case
        if any(spec.startswith("d ") for spec, _ in cones):
            continue  # Rust PSD support requires BLAS and LAPACK.
        send_problem(rust, np.triu(p), q, a, b, [cone(spec) for spec, _ in cones])
        genpower = any(spec.startswith("g ") for spec, _ in cones)
        row = conic.compare(cpp, case, None, repeats, lambda: native_reference(rust, genpower))
        # Keep the original convergence gate on all 50 timed SOC,
        # exponential and power problems. Additional problems can have
        # a non-Solved reference status. Retain them without a time ratio.
        if repeats and not row["strict_match"] and not label.startswith("generalized-power-"):
            raise RuntimeError(f"Native numerical comparison failed: {row}")
        family = label.rsplit("-", 2 if label.startswith(("varied-", "random-")) else 1)[0]
        yield dict(family=family, problem=label, cpp_seconds=row["cpp_seconds"],
                   rust_seconds=row["rust_seconds"], cpp_iters=row["cpp_iters"],
                   rust_iters=row["rust_iters"], cpp_over_rust=row["timing_ratio"],
                   rust_status=row["rust_status"], match=row["strict_match"],
                   verified_match=row["verified_match"], cpp_checked=row["cpp_checked"],
                   rust_checked=row["rust_checked"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("rust", "qp", "conic", "data", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--compiler", required=True)
    parser.add_argument("--bits", type=int, choices=(32, 64), default=32)
    args = parser.parse_args()
    pipes = dict(text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    rows, ratios = [], {}
    with subprocess.Popen([args.rust.resolve(), "--full"], **pipes) as rust, \
            subprocess.Popen([args.conic.resolve(), "--full"], **pipes) as cpp, \
            args.output.open("w", newline="") as out:
        check_width(rust, args.bits)
        check_width(cpp, args.bits)
        for row in compare(args, rust, cpp):
            if not rows:
                writer = csv.DictWriter(out, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            ratio = row["cpp_over_rust"]
            if ratio is not None:
                ratios.setdefault(row["family"], []).append(ratio)
                c, r = row["cpp_seconds"], row["rust_seconds"]
                print(f"{row['problem']} C++ {c*1000:.4f} ms, Rust {r*1000:.4f} ms, "
                      f"ratio {ratio:.4f}, C++ iterations {row['cpp_iters']}, "
                      f"Rust iterations {row['rust_iters']}")
            elif not row["match"]:
                print(f"{row['problem']} Rust {row['rust_status']}, no timing ratio")
    if rust.returncode or cpp.returncode:
        raise RuntimeError("Benchmark driver exited unsuccessfully")
    if len(rows) != len(maros.SMOKE) + 303 or len({r["problem"] for r in rows}) != len(rows):
        raise RuntimeError("Missing or repeated native comparison")
    bits = args.bits
    lines = [f"### {bits}-bit C++ vs {bits}-bit Rust 0.11.1 ({args.compiler})", "",
             f"C++ passed {sum(r['cpp_checked'] for r in rows)}/{len(rows)} independent checks. "
             f"Both solvers passed on {sum(r['verified_match'] for r in rows)} problems.",
             "", "| Family | Timed matches | Median C++ / Rust |", "|---|---:|---:|"]
    for group, values in ratios.items():
        lines.append(f"| {group} | {len(values)} | {median(values):.4f} |")
    summary = "\n".join(lines)
    print(summary)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as out:
            print(summary, file=out)


if __name__ == "__main__":
    main()
