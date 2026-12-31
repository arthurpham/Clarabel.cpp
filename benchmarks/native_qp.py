"""Audit and time all public QPs with C++ and the matching native Rust build."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess

import numpy as np
import scipy.sparse as sp

import maros
from optimality import kkt_errors
from timing_stats import paired_interval


def csc(matrix):
    a = sp.csc_matrix(matrix)
    return dict(m=a.shape[0], n=a.shape[1], colptr=a.indptr.tolist(),
                rowval=a.indices.tolist(), nzval=a.data.tolist())


def send_problem(child, p, q, a, b, cones):
    # Both drivers parse the same doubles before starting their timers.
    data = [csc(p), q.tolist(), csc(a), b.tolist(), cones]
    print(json.dumps(data, allow_nan=False), file=child.stdin, flush=True)


def solve_cpp(child, n, m):
    print(120, file=child.stdin, flush=True)
    stats = maros.parse_result(child.stdout.readline())
    values = np.fromstring(child.stdout.readline(), sep=" ")
    return stats, values[:n], values[n:n + m], values[n + m:]


def solve_rust(child, *, genpower=False):
    print("!", file=child.stdin, flush=True)
    line = child.stdout.readline()
    if not line:
        raise RuntimeError("Rust reference exited without a result")
    result = json.loads(line)
    if result == "ReferencePanic":
        if not genpower:
            raise ValueError("Unexpected Rust reference panic")
        return None
    stats, z, s = result
    x = stats.pop()
    # serde_json represents nonfinite numbers as null.
    stats = tuple(math.nan if v is None else v for v in stats)
    return stats, *(np.asarray(v, dtype=float) for v in (x, z, s))


def audit(problem, result):
    stats, x, z, s = result
    status, obj, rp, rd, iters, seconds = stats
    p, q, a, b, e = problem
    if x.shape != q.shape or z.shape != b.shape or s.shape != b.shape:
        raise ValueError("Incomplete solution vectors")
    if not 0 < seconds < math.inf:
        raise ValueError(f"Invalid timer reading {seconds}")
    valid = (status == "Solved" and math.isfinite(obj) and
             0 <= rp <= 1e-8 and 0 <= rd <= 1e-8)
    metrics = dict(feasibility=None, stationarity=None, complementarity=None,
                   weighted_stationarity=None, weighted_feasibility=None,
                   gap=None, objective_error=None, min_multiplier=None,
                   slack_cone_error=None, slack_equation=None, slack_product=None)
    if status == "Solved" and all(np.isfinite(v).all() for v in (x, z, s)):
        # P is upper triangular. Each off-diagonal term occurs once
        # in the objective, each diagonal term with weight one half.
        cost = x @ (q + p @ x) - .5 * x @ (p.diagonal() * x)
        error = abs(cost - obj) / max(1., abs(obj))
        # A feasible x can still be paired with an inconsistent returned slack.
        # Test both the implied and the actual slack on the original rows.
        rows = np.maximum(1., abs(a) @ abs(x) + abs(b))
        metrics.update(kkt_errors(problem, x, z), objective_error=error,
                       slack_cone_error=max(np.max(abs(s[:e]), initial=0.),
                                            np.max(-s[e:], initial=0.)),
                       slack_equation=np.max(abs(a @ x + s - b) / rows, initial=0.),
                       slack_product=np.sum(abs(s * z)) / max(1., abs(cost)),
                       min_multiplier=np.min(z[e:]) if e < len(z) else 0.)
    checked = (valid and metrics["min_multiplier"] is not None and
               metrics["min_multiplier"] >= 0 and metrics["slack_cone_error"] == 0 and
               all(0 <= v <= 1e-8 for key, v in metrics.items()
                   if key != "min_multiplier"))
    return dict(status=status, objective=obj, primal=rp, dual=rd, iterations=iters,
                reported_ok=int(valid), checked=int(checked), **metrics)


def absolute_errors(problem, x, z, s):
    """Original-unit maxima and small-row checks with exact dot products."""
    p, q, a, b, e = problem
    p, a = p.tocsc(), a.tocsc()
    # Each input is an integer times 2**-bits. A common denominator
    # lets Python integers accumulate even large cancellations exactly.
    # Using the observed exponents keeps typical integers small.
    bits = 53 - min(int(np.frexp(v)[1].min(initial=0))
                    for v in (p.data, q, a.data, b, x, z, s))

    def units(v):
        n, d = float(v).as_integer_ratio()
        return n << (bits + 1 - d.bit_length())

    x = list(map(units, x))
    z = list(map(units, z))
    rows = [-(units(v) << bits) for v in b]
    sizes = list(map(abs, rows))
    coefficients = [0] * len(rows)
    grad = [units(v) << bits for v in q]
    for j, xj in enumerate(x):
        for k in range(p.indptr[j], p.indptr[j + 1]):
            i = p.indices[k]
            value = units(p.data[k])
            grad[j] += value * x[i]
            if i != j:
                grad[i] += value * xj
        for k in range(a.indptr[j], a.indptr[j + 1]):
            i = a.indices[k]
            value = units(a.data[k])
            product = value * xj
            rows[i] += product
            sizes[i] += abs(product)
            coefficients[i] = max(coefficients[i], abs(value))
            grad[j] += value * z[i]

    def original(value):
        try:
            return value / (1 << (2 * bits))
        except OverflowError:
            return math.inf

    # Flooring the denominator at one can hide a constraint whose
    # coefficients and RHS are all tiny. Include the coefficient norm
    # so a homogeneous equation near x = 0 still has an absolute floor
    # in variable units. Leave constant rows to the absolute checks.
    primal, small = 0, 0.
    one = 1 << (2 * bits)
    for i, v in enumerate(rows):
        violation = abs(v) if i < e else max(v, 0)
        primal = max(primal, violation)
        size = max(sizes[i], coefficients[i] << bits)
        if coefficients[i] and size < one:
            small = max(small, violation / size)
    slack = max((abs(v + (units(s[i]) << bits))
                 for i, v in enumerate(rows)), default=0)
    return dict(absolute_feasibility=original(primal),
                absolute_stationarity=original(max(map(abs, grad), default=0)),
                absolute_slack_equation=original(slack),
                small_row_violation=small)


def adaptive_repeats(seconds):
    # Use the warmup time alone to set a balanced sample count. Even
    # the longest problems get two measurements in each execution order.
    for cutoff, count in ((.001, 40), (.015, 32), (.1, 16), (.5, 12), (1., 8)):
        if seconds < cutoff:
            return count
    return 4


def measure(cpp, rust, problem, rust_first, repeats):
    p, q, a, b, e = problem
    send_problem(rust, p, q, a, b,
                 [{"ZeroConeT": e}, {"NonnegativeConeT": b.size - e}])
    cpp.stdin.write(maros.encode(*problem))
    results = {}
    last = {}
    times = {"cpp": [], "rust": []}
    solvers = {"cpp": lambda: solve_cpp(cpp, len(q), len(b)), "rust": lambda: solve_rust(rust)}
    order = ["rust", "cpp"] if rust_first else ["cpp", "rust"]
    # Audit the warmup as well as every measured solve.
    def pair():
        for name in order:
            sample = solvers[name]()
            row = audit(problem, sample)
            if name in results and (row["status"] != results[name]["status"] or
                                    (row["status"] == "Solved" and row != results[name])):
                raise RuntimeError(f"Inconsistent repeated {name} solve")
            results[name] = row
            last[name] = sample[1:]
            times[name].append(sample[0][-1])
        order.reverse()

    pair()
    count = repeats or adaptive_repeats(max(t[0] for t in times.values()))
    for t in times.values():
        t.clear()
    first = order[0]
    for _ in range(count):
        pair()

    c, r = results["cpp"], results["rust"]
    error = abs(c["objective"] - r["objective"]) / max(1., abs(r["objective"]))
    match = c["checked"] and r["reported_ok"] and error <= 1e-6
    row = dict(samples=count, first=first, match=int(match),
               verified_match=int(match and r["checked"]), scaled_error=error)
    for name in ("cpp", "rust"):
        row.update({name + "_" + key: val for key, val in results[name].items()})
        # Do the more expensive integer calculation once per solver
        # after all the interleaved timing pairs have completed.
        raw = dict(absolute_feasibility=None, absolute_stationarity=None,
                   absolute_slack_equation=None, small_row_violation=None)
        if (results[name]["status"] == "Solved" and
                all(np.isfinite(v).all() for v in last[name])):
            raw = absolute_errors(problem, *last[name])
        row.update({name + "_" + key: val for key, val in raw.items()})
        row[name + "_absolute_checked"] = int(
            results[name]["checked"] and
            max(v for k, v in raw.items() if k.startswith("absolute_")) <= 1e-8)
        row[name + "_seconds"] = median(times[name])
        row[name + "_samples_seconds"] = " ".join(map(str, times[name]))
    row["cpp_over_rust"] = row["cpp_seconds"] / row["rust_seconds"] if match else None
    low, high = paired_interval(times["cpp"], times["rust"]) if match else (None, None)
    row.update(ratio_low=low, ratio_high=high)
    return row


def summarize(rows, bits):
    matches = [r for r in rows if r["match"]]
    ratios = [r["cpp_over_rust"] for r in matches]
    count = len(rows)
    lines = [f"### Native {bits}-bit QPs", "",
             f"C++ passed {sum(r['cpp_checked'] for r in rows)}/{count} independent checks. "
             f"Rust passed {sum(r['rust_checked'] for r in rows)}/{count}.",
             f"C++ also passed the absolute equation checks on "
             f"{sum(r['cpp_absolute_checked'] for r in rows)}/{count} and Rust on "
             f"{sum(r['rust_absolute_checked'] for r in rows)}/{count}.",
             f"{len(matches)}/{count} met the reported residual and objective comparison."]
    if ratios:
        lines.append(f"Median C++ / Rust time was {median(ratios):.3f}×. "
                     f"C++ was faster in {sum(v < 1 for v in ratios)} of these pairs.")
    both = [r["cpp_over_rust"] for r in matches if r["verified_match"]]
    if both:
        lines.append(f"Both solvers passed independent checks on {len(both)} of these pairs. "
                     f"The median on that subset was {median(both):.3f}×.")
    if matches:
        counts = [r["samples"] for r in matches]
        lines.append(f"Measured pairs per match ranged from {min(counts)} to {max(counts)} "
                     "after one warmup, with each solver going first equally often.")
    intervals = [r for r in matches if r["ratio_low"] is not None]
    if intervals:
        faster = sum(r["ratio_high"] < 1 for r in intervals)
        higher = sum(r["ratio_low"] > 1 for r in intervals)
        lines.append(f"Of {len(intervals)} matches with at least 12 measured pairs, "
                     f"the 95% resampling interval was below 1 for {faster}, above 1 "
                     f"for {higher} and included 1 for {len(intervals) - faster - higher}.")
    slower = sorted((r for r in matches if r["cpp_over_rust"] >= 1),
                    key=lambda r: r["cpp_over_rust"], reverse=True)
    if slower:
        lines.append("Pairs to retime with `--repeats` — " +
                     ", ".join(f"{r['problem']} ({r['cpp_over_rust']:.3f}×)"
                               for r in slower))
    excluded = [r["problem"] for r in rows if not r["match"]]
    if excluded:
        lines.append("Excluded from timing ratios — " + ", ".join(excluded))
    text = "\n".join(lines)
    print(text)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as out:
            print(text, file=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cpp", "rust", "data"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--bits", type=int, choices=(32, 64), required=True)
    parser.add_argument("--cases", nargs="+", help="Run selected problem names")
    parser.add_argument("--repeats", type=int, help="even number of measured pairs after warmup")
    parser.add_argument("--output", type=Path, default="native-qp.csv")
    args = parser.parse_args()
    if args.repeats is not None and (args.repeats <= 0 or args.repeats % 2):
        parser.error("--repeats must be a positive even integer")
    paths = {f.stem: f for f in sorted(args.data.glob("*.mat"))}
    if len(paths) != 138:
        parser.error(f"Expected 138 problems, found {len(paths)}")
    if args.cases and set(args.cases) - paths.keys():
        parser.error("Unknown problem name")
    pipes = dict(text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    rows = []
    with subprocess.Popen([args.rust.resolve(), "--full"], **pipes) as rust, \
            args.output.open("w", newline="") as out:
        if rust.stdout.readline().strip() != str(args.bits):
            raise RuntimeError("Rust executable has the wrong target width")
        for i, name in enumerate(args.cases or paths):
            print(f"Checking {name}", flush=True)
            with subprocess.Popen([args.cpp.resolve(), "--full"], **pipes) as cpp:
                if cpp.stdout.readline().strip() != str(args.bits):
                    raise RuntimeError("C++ executable has the wrong target width")
                row = measure(cpp, rust, maros.load(paths[name]), i % 2, args.repeats)
            if cpp.returncode:
                raise RuntimeError(f"C++ driver failed on {name}")
            row = dict(problem=name, **row)
            if not rows:
                writer = csv.DictWriter(out, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            out.flush()
            print(json.dumps({key: None if isinstance(v, float) and not math.isfinite(v) else v
                              for key, v in row.items()}, allow_nan=False), flush=True)
            rows.append(row)
    if rust.returncode:
        raise RuntimeError("Rust driver failed")
    summarize(rows, args.bits)
    failed = [r["problem"] for r in rows if not r["cpp_checked"]]
    if failed:
        raise SystemExit(f"C++ solution verification failed on {failed}")
    absolute = [r["problem"] for r in rows if not r["cpp_absolute_checked"]]
    if absolute:
        raise SystemExit(f"C++ absolute equation checks failed on {absolute}")
    small = [r["problem"] for r in rows if not r["cpp_small_row_violation"] <= 1e-8]
    if small:
        raise SystemExit(f"C++ small row feasibility checks failed on {small}")


if __name__ == "__main__":
    main()
