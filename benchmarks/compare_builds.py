"""Time two native builds on one runner. Reject changes in solution quality."""
import argparse
import csv
import math
import os
import subprocess
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import numpy as np

import conic
from timing_stats import paired_interval
from maros import SMALL_MIXED, SMOKE, encode, load, parse_result


def problems(data, repeats):
    # QETAMACR and QPILOTNO exercise nearly coincident bounds after
    # elimination. Repeating the check on shifted rows can force a retry.
    extra = ["CONT-050", "CVXQP2_M", "LISWET3", "Q25FV47",
             "QPCBOEI1", "QETAMACR", "QPILOTNO", "QFORPLAN",
             "GOULDQP3", "QSHIP04S", "QSHARE2B",
             "PRIMAL2", "PRIMAL3", "PRIMAL4"]
    for name in SMOKE + extra + SMALL_MIXED:
        yield "qp", name, encode(*load(data / f"{name}.mat")), None, repeats or 12
    for case, timed in conic.problems(1):
        if not timed:
            continue
        name, cones, p, q, a, b, known = case
        specs = [spec for spec, _ in cones]
        # Small analytic solves can take only a few microseconds. Choose
        # their sample count before either build runs, using input size.
        count = repeats or (192 if known is not None and b.size <= 64 else 12)
        payload = conic.driver_payload(np.triu(p), q, a, b, specs, count + 2)
        family = name.rsplit("-", 2 if known is None else 1)[0]
        yield family, name, payload, (len(q), known), count


def run(child, target):
    print(120 if target is None else "!", file=child.stdin, flush=True)
    line = child.stdout.readline()
    if target is None:
        return parse_result(line)
    n, known = target
    code, obj, dual, rp, rd, iters, seconds, *x = map(float, line.split())
    if len(x) != n or not all(map(math.isfinite, (obj, dual, *x))):
        raise ValueError(f"Invalid conic result: {line}")
    if known is None:
        if abs(obj - dual) > 1e-8 * max(1., min(abs(obj), abs(dual))):
            raise ValueError(f"Conic objective gap exceeded tolerance: {line}")
    elif not all(abs(value - known) <= 1e-6 * max(1., abs(known))
                 for value in (obj, dual, x[0])):
        raise ValueError(f"Expected {known}, got {line}")
    status = {1: "Solved", 4: "AlmostSolved"}.get(code, "Failed")
    return (status, obj, rp, rd, int(iters), seconds)


def measure(paths, payload, target, repeats):
    times = [[], []]
    max_error = max_residual = 0.
    matched = True
    with ExitStack() as stack:
        children = []
        for path in paths:
            driver, mode = (("benchmark_driver", "--stream") if target is None
                            else ("reference_driver", "--timing"))
            exe = path / (driver + (".exe" if os.name == "nt" else ""))
            child = stack.enter_context(subprocess.Popen(
                [str(exe.resolve()), mode], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True))
            child.stdin.write(payload)
            children.append(child)
        for k in range(repeats + 2):
            results = [None, None]
            for i in (k % 2, 1 - k % 2):
                r = results[i] = run(children[i], target)
                # A newly added generated case may expose a convergence
                # problem in the base revision. Keep its numerical checks
                # and exclude that pair from the timing comparison.
                base_only = i == 0 and target is not None and target[1] is None
                if base_only and r[0] == "AlmostSolved":
                    matched = False
                elif r[0] != "Solved":
                    raise ValueError(f"Solver failed in {paths[i]}: {r}")
                if not (math.isfinite(r[1]) and
                        all(0 <= v <= 1e-8 for v in r[2:4]) and 0 < r[5] < math.inf):
                    raise ValueError(f"Invalid result in {paths[i]}: {r}")
                max_residual = max(max_residual, r[2], r[3])
                if k >= 2:
                    times[i].append(r[5])
            base, new = results
            error = abs(base[1] - new[1]) / max(1., abs(base[1]))
            if error > 1e-6:
                raise ValueError(f"Objective mismatch: {base} vs {new}")
            max_error = max(max_error, error)
    if any(child.returncode for child in children):
        raise RuntimeError("A benchmark process exited unsuccessfully")
    before, after = map(median, times)
    low, high = paired_interval(times[1], times[0]) if matched else (None, None)
    return dict(base_status="Solved" if matched else "AlmostSolved",
                samples=repeats, ratio_low=low, ratio_high=high,
                base_samples_seconds=" ".join(map(str, times[0])),
                candidate_samples_seconds=" ".join(map(str, times[1])),
                base_seconds=before, candidate_seconds=after,
                candidate_over_base=after/before if matched else None,
                base_iterations=base[4], candidate_iterations=new[4],
                max_scaled_cost_change=max_error, max_residual=max_residual)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "candidate", "data"):
        p.add_argument(arg, type=Path)
    p.add_argument("--repeats", type=int, help="override the default pair count for every case")
    p.add_argument("--output", type=Path, default="comparison.csv")
    args = p.parse_args()
    if args.repeats is not None and (args.repeats < 2 or args.repeats % 2):
        p.error("use an even number of measured pairs, at least two")
    groups = {}
    with args.output.open("w", newline="") as out:
        for group, name, payload, target, repeats in problems(args.data, args.repeats):
            print(f"Comparing {name}", end=" ", flush=True)
            row = measure([args.base, args.candidate], payload, target, repeats)
            if not groups:
                writer = csv.DictWriter(out, fieldnames=["family", "case", *row])
                writer.writeheader()
            writer.writerow(dict(family=group, case=name, **row))
            out.flush()
            ratio = row["candidate_over_base"]
            if ratio is None:
                print(f"base {row['base_status']}, candidate Solved, excluded from timing ratios")
                continue
            groups.setdefault(group, []).append(ratio)
            low, high = row["ratio_low"], row["ratio_high"]
            interval = (f", 95% interval [{low:.4f}, {high:.4f}]"
                        if low is not None else "")
            print(f"base {1e3*row['base_seconds']:.5f} ms, candidate "
                  f"{1e3*row['candidate_seconds']:.5f} ms, ratio {ratio:.4f}, "
                  f"cost change {row['max_scaled_cost_change']:.3g}, "
                  f"residual {row['max_residual']:.3g}, "
                  f"base iterations {row['base_iterations']}, "
                  f"candidate iterations {row['candidate_iterations']}, "
                  f"{repeats} pairs{interval}")
    summary = ["### Native comparison", "", "| Family | Cases | Median candidate / base |",
               "|---|---:|---:|"]
    for group, ratios in groups.items():
        summary.append(f"| {group} | {len(ratios)} | {median(ratios):.4f} |")
    print("\n".join(summary))
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as out:
            print("\n".join(summary), file=out)


if __name__ == "__main__":
    main()
