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


def check_sample(problem, result):
    stats, x, z, s = result
    _, q, _, b, _ = problem
    if x.shape != q.shape or z.shape != b.shape or s.shape != b.shape:
        raise ValueError("Incomplete solution vectors")
    if not 0 < stats[-1] < math.inf:
        raise ValueError(f"Invalid timer reading {stats[-1]}")


def audit(problem, result, *, include_absolute=False):
    check_sample(problem, result)
    stats, x, z, s = result
    status, obj, rp, rd, iters, seconds = stats
    e = problem[4]
    valid = (status == "Solved" and math.isfinite(obj) and
             0 <= rp <= 1e-8 and 0 <= rd <= 1e-8)
    metrics = dict(feasibility=None, stationarity=None, complementarity=None,
                   weighted_stationarity=None, weighted_feasibility=None,
                   gap=None, objective_error=None, min_multiplier=None,
                   slack_cone_error=None, slack_equation=None, slack_product=None)
    raw = dict(absolute_feasibility=None, absolute_stationarity=None,
               absolute_slack_equation=None, small_row_violation=None)
    if (status == "Solved" and math.isfinite(obj) and
            all(np.isfinite(v).all() for v in (x, z, s))):
        errors, raw = equation_errors(problem, x, z, s, obj)
        metrics.update(errors,
                       slack_cone_error=max(np.max(abs(s[:e]), initial=0.),
                                            np.max(-s[e:], initial=0.)),
                       min_multiplier=np.min(z[e:]) if e < len(z) else 0.)
    checked = (valid and metrics["min_multiplier"] is not None and
               metrics["min_multiplier"] >= 0 and metrics["slack_cone_error"] == 0 and
               all(0 <= v <= 1e-8 for key, v in metrics.items()
                   if key != "min_multiplier"))
    if include_absolute:
        metrics.update(raw)
    return dict(status=status, objective=obj, primal=rp, dual=rd, iterations=iters,
                reported_ok=int(valid), checked=int(checked), **metrics)


def absolute_errors(problem, x, z, s):
    """Original-unit maxima and small-row checks with exact dot products."""
    return equation_errors(problem, x, z, s, 0.)[1]


def equation_errors(problem, x, z, s, reported):
    """Evaluate the KKT equations and costs before rounding any dot product."""
    p, q, a, b, e = problem
    p, a = p.tocsc(), a.tocsc()
    # Each input is an integer times 2**-bits. A common denominator
    # lets Python integers accumulate even large cancellations exactly.
    # Using the observed exponents keeps typical integers small.
    bits = 53 - min(int(np.frexp(v)[1].min(initial=0))
                    for v in (p.data, q, a.data, b, x, z, s, np.array([reported])))

    def units(v):
        n, d = float(v).as_integer_ratio()
        return n << (bits + 1 - d.bit_length())

    x = list(map(units, x))
    z = list(map(units, z))
    s = list(map(units, s))
    rows = [-(units(v) << bits) for v in b]
    sizes = list(map(abs, rows))
    coefficients = [0] * len(rows)
    grad = [units(v) << bits for v in q]
    columns = list(map(abs, grad))
    # Equations have denominator 2**(2*bits). Objective values
    # have a third factor for x or z and another 2 for the half.
    one = 1 << (2 * bits)
    cost_unit = one << (bits + 1)
    linear = 2 * sum(v * xj for v, xj in zip(grad, x))
    neg_bz = 2 * sum(v * zi for v, zi in zip(rows, z))
    quadratic = 0
    for j, xj in enumerate(x):
        # P is supplied in upper triangular form. A diagonal entry
        # contributes once to x'Px and each off-diagonal entry twice.
        for k in range(p.indptr[j], p.indptr[j + 1]):
            i = p.indices[k]
            value = units(p.data[k])
            product = value * x[i]
            grad[j] += product
            columns[j] += abs(product)
            quadratic += product * xj * (1 if i == j else 2)
            if i != j:
                product = value * xj
                grad[i] += product
                columns[i] += abs(product)
        for k in range(a.indptr[j], a.indptr[j + 1]):
            i = a.indices[k]
            value = units(a.data[k])
            product = value * xj
            rows[i] += product
            sizes[i] += abs(product)
            coefficients[i] = max(coefficients[i], abs(value))
            product = value * z[i]
            grad[j] += product
            columns[j] += abs(product)

    def ratio(value, denominator=one):
        try:
            return value / denominator
        except OverflowError:
            return math.inf

    primal, dual = linear + quadratic, neg_bz - quadratic
    scale = max(cost_unit, abs(primal))
    objective = units(reported) << (2 * bits + 1)
    raw_feas = raw_slack = products = 0
    feasibility = slack = small = 0.
    for i, v in enumerate(rows):
        violation = abs(v) if i < e else max(v, 0)
        error = abs(v + (s[i] << bits))
        raw_feas = max(raw_feas, violation)
        raw_slack = max(raw_slack, error)
        feasibility = max(feasibility, ratio(violation, max(one, sizes[i])))
        slack = max(slack, ratio(error, max(one, sizes[i])))
        if i >= e:
            products += abs(v * z[i])
        # Include the coefficient norm for a small homogeneous row.
        # A constant row keeps the original absolute test.
        size = max(sizes[i], coefficients[i] << bits)
        if coefficients[i] and size < one:
            small = max(small, ratio(violation, size))
    stationarity = max((ratio(abs(g), max(one, size))
                        for g, size in zip(grad, columns)), default=0.)
    weighted_grad = sum(g * xj for g, xj in zip(grad, x))
    weighted_rows = sum(r * zi for r, zi in zip(rows, z))
    slack_product = sum(abs(si * zi) for si, zi in zip(s, z))
    metrics = dict(feasibility=feasibility, stationarity=stationarity,
                   complementarity=ratio(2 * products, scale),
                   weighted_stationarity=ratio(2 * abs(weighted_grad), scale),
                   weighted_feasibility=ratio(2 * abs(weighted_rows), scale),
                   gap=ratio(abs(primal - dual), scale),
                   objective_error=ratio(abs(primal - objective),
                                         max(cost_unit, abs(objective))),
                   slack_equation=slack,
                   slack_product=ratio(slack_product << (bits + 1), scale))
    raw = dict(absolute_feasibility=ratio(raw_feas),
               absolute_stationarity=ratio(max(map(abs, grad), default=0)),
               absolute_slack_equation=ratio(raw_slack),
               small_row_violation=small)
    return metrics, raw


def adaptive_repeats(seconds):
    # Use the warmup time alone to set a balanced sample count. Even
    # the longest problems get two measurements in each execution order.
    for cutoff, count in ((.001, 40), (.015, 32), (.1, 16), (.5, 12), (1., 8)):
        if seconds < cutoff:
            return count
    return 4


def same_solution(previous, sample):
    status = sample[0][0]
    if status != previous[0][0]:
        return False
    if status != "Solved":
        return True
    # Compare every statistic except time and all three full vectors.
    return (sample[0][:-1] == previous[0][:-1] and
            all(np.array_equal(a, b) for a, b in zip(sample[1:], previous[1:])))


def measure(cpp, rust, problem, rust_first, repeats):
    p, q, a, b, e = problem
    send_problem(rust, p, q, a, b,
                 [{"ZeroConeT": e}, {"NonnegativeConeT": b.size - e}])
    cpp.stdin.write(maros.encode(*problem))
    last = {}
    times = {"cpp": [], "rust": []}
    solvers = {"cpp": lambda: solve_cpp(cpp, len(q), len(b)), "rust": lambda: solve_rust(rust)}
    order = ["rust", "cpp"] if rust_first else ["cpp", "rust"]
    # Verify that each measured solution reproduces the warmup. This
    # lets us audit all identical vectors with one exact calculation
    # after the final timing pair, without pausing between solves.
    def pair():
        for name in order:
            sample = solvers[name]()
            check_sample(problem, sample)
            if name in last and not same_solution(last[name], sample):
                raise RuntimeError(f"Inconsistent repeated {name} solve")
            last[name] = sample
            times[name].append(sample[0][-1])
        order.reverse()

    pair()
    count = repeats or adaptive_repeats(max(t[0] for t in times.values()))
    for t in times.values():
        t.clear()
    first = order[0]
    for _ in range(count):
        pair()

    results = {name: audit(problem, sample, include_absolute=True)
               for name, sample in last.items()}
    c, r = results["cpp"], results["rust"]
    error = abs(c["objective"] - r["objective"]) / max(1., abs(r["objective"]))
    match = c["checked"] and r["reported_ok"] and error <= 1e-6
    row = dict(samples=count, first=first, match=int(match),
               verified_match=int(match and r["checked"]), scaled_error=error)
    for name in ("cpp", "rust"):
        row.update({name + "_" + key: val for key, val in results[name].items()})
        row[name + "_absolute_checked"] = int(
            results[name]["checked"] and
            max(v for k, v in results[name].items() if k.startswith("absolute_")) <= 1e-8)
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
