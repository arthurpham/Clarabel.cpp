"""Compare the Maros–Mészáros QPs in qpsolvers' MATLAB format."""
import argparse
import csv
import io
import os
from statistics import median
from pathlib import Path
import subprocess

import clarabel
import numpy as np
import scipy.io
import scipy.sparse as sp

STATUS = ("Unsolved Solved PrimalInfeasible DualInfeasible AlmostSolved "
          "AlmostPrimalInfeasible AlmostDualInfeasible MaxIterations MaxTime "
          "NumericalError InsufficientProgress").split()


def load(path):
    data = scipy.io.loadmat(path)
    p = sp.triu(data["P"].astype(float), format="csc")
    q, lo, hi = (data[k].astype(float).ravel() for k in ("q", "l", "u"))
    a = data["A"].astype(float).tocsr()
    # The final identity rows already encode the variable bounds.
    eq = hi - lo < 1e-10
    upper = ~eq & (hi < 9e19)
    lower = ~eq & (lo > -9e19)
    rows = sp.vstack([a[eq], a[upper], -a[lower]], format="csc")
    return p, q, rows, np.r_[hi[eq], hi[upper], -lo[lower]], int(eq.sum())


def encode(p, q, a, b, e):
    stream = io.StringIO()
    print(q.size, b.size, e, file=stream)
    for matrix in (p, a):
        coo = matrix.tocoo()
        print(coo.nnz, file=stream)
        np.savetxt(stream, np.column_stack((coo.row, coo.col, coo.data)),
                   fmt="%d %d %.17g")
    np.savetxt(stream, np.r_[q, b], fmt="%.17g")
    return stream.getvalue()


def parse_result(header):
    code, obj, primal, dual, iters, seconds = header.split()
    return STATUS[int(code)], float(obj), float(primal), float(dual), int(iters), float(seconds)


def native(executable, timeout, p, q, a, b, e, *, vectors=False):
    command = [executable, "--vectors"] if vectors else [executable]
    result = subprocess.run(command, input=encode(p, q, a, b, e), text=True,
                            stdout=subprocess.PIPE, timeout=timeout, check=True)
    header, _, values = result.stdout.partition("\n")
    answer = parse_result(header)
    if vectors:
        if answer[0] != "Solved":
            raise RuntimeError(f"Expected Solved, got {answer[0]}")
        if not all(0 <= r <= 1e-8 for r in answer[2:4]):
            raise RuntimeError(f"Native residuals outside tolerance: {answer[2:4]}")
        solution = np.fromstring(values, sep=" ")
        if solution.size != q.size + b.size or not np.isfinite(solution).all():
            raise RuntimeError("Invalid solution vectors")
        return answer[1], solution[:q.size], solution[q.size:]
    return answer


def normalize_equalities(p, q, a, b, e):
    if not e:
        return p, q, a, b, e
    norms = abs(a[:e]).max(axis=1).toarray().ravel()
    scaling = np.ones(b.size)
    scaling[:e] = 1. / np.where(norms == 0., 1., norms)
    return p, q, (sp.diags(scaling) @ a).tocsc(), scaling * b, e


def reference_solution(timeout, p, q, a, b, e, *, regularization=None):
    options = clarabel.DefaultSettings()
    options.verbose = False
    options.max_threads = 1
    options.direct_solve_method = "qdldl"
    options.time_limit = timeout
    if regularization is not None:
        options.static_regularization_constant = regularization
        options.tol_ktratio = 1e-12
        options.tol_feas = options.tol_gap_rel = options.tol_gap_abs = 1e-10
    cones = [clarabel.ZeroConeT(e), clarabel.NonnegativeConeT(b.size - e)]
    return clarabel.DefaultSolver(p, q, a, b, cones, options).solve()


def reference(timeout, p, q, a, b, e, *, regularization=None):
    r = reference_solution(timeout, p, q, a, b, e, regularization=regularization)
    return str(r.status), r.obj_val, r.r_prim, r.r_dual, r.iterations, r.solve_time


SMOKE = ("AUG3DQP CVXQP1_S DTOC3 DUAL1 GENHS28 HS35 HS118 PRIMAL1 QAFIRO "
         "QISRAEL QPCBLEND QRECIPE QSC205 QSCTAP3").split()

# The remaining small QPs with inequalities exercise active-set presolve.
# Time them alongside HS35 in both paired comparisons.
SMALL_MIXED = ("HS21 HS268 HS35MOD HS53 HS76 LOTSCHD QPTEST S268 TAME "
               "ZECEVIC2").split()


def summarize(path):
    with open(path, newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    matches = [row for row in rows if row["match"] == "1"]
    report = ["### Maros–Mészáros", f"{len(matches)}/{len(rows)} strict matches."]
    if matches:
        ratios = [float(r["cpp_seconds"]) / float(r["rust_seconds"])
                  for r in matches if float(r["rust_seconds"]) > 0]
        if ratios:
            report.append(f"Median C++ / Rust reported time on matches: {median(ratios):.2f}×.")
    if len(matches) != len(rows):
        report.extend(["", "| Problem | C++ | Rust | Scaled error |", "|---|---|---|---:|"])
        for r in rows:
            if r["match"] != "1":
                report.append(f"| {r['problem']} | {r['cpp_status']} | "
                              f"{r['rust_status']} | {float(r['scaled_error']):.3g} |")
    print("\n".join(report))
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            print("\n".join(report), file=summary)
    return len(matches) == len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver")
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", default="maros.csv")
    parser.add_argument("--timeout", type=float, default=120., help="Seconds per solver per problem")
    parser.add_argument("--normalize-equalities", action="store_true",
                        help="Divide nonzero equality rows and RHS by each row's max coefficient")
    parser.add_argument("--reference-shift", type=float,
                        help="Probe Rust with a specified static shift and tighter tolerances")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--cases", nargs="+", help="Run selected problem names")
    selection.add_argument("--smoke", action="store_true",
                        help="Run ten regression cases and fail on any mismatch")
    args = parser.parse_args()
    if args.normalize_equalities or args.reference_shift is not None:
        if not args.cases:
            parser.error("Diagnostic options require --cases")
        print("Diagnostic run", vars(args))
    paths = sorted(args.data.glob("*.mat"))
    if len(paths) != 138:
        parser.error(f"Expected 138 problems, found {len(paths)}")
    if args.smoke or args.cases:
        by_name = {path.stem: path for path in paths}
        names = SMOKE if args.smoke else args.cases
        unknown = set(names) - by_name.keys()
        if unknown:
            parser.error(f"Unknown problems: {sorted(unknown)}")
        paths = [by_name[name] for name in names]
    fields = ("status", "objective", "primal", "dual", "iterations", "seconds")
    with open(args.output, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["problem", "n", "m", "match", "scaled_error"] +
                        [f"{solver}_{key}" for solver in ("cpp", "rust") for key in fields])
        for path in paths:
            problem = load(path)
            if args.normalize_equalities:
                problem = normalize_equalities(*problem)
            rust = reference(args.timeout, *problem, regularization=args.reference_shift)
            try:
                cpp = native(args.driver, args.timeout, *problem)
            except subprocess.TimeoutExpired:
                cpp = ("Timeout", np.nan, np.nan, np.nan, 0, np.nan)
            error = abs(cpp[1] - rust[1]) / max(1., abs(rust[1]))
            match = (cpp[0] == rust[0] == "Solved" and error <= 1e-6 and
                     all(0 <= r <= 1e-8 for r in (*cpp[2:4], *rust[2:4])))
            writer.writerow([path.stem, problem[1].size, problem[3].size,
                             int(match), error, *cpp, *rust])
            out.flush()
            print(path.stem, cpp[0], rust[0], error, flush=True)

    if not summarize(args.output) and args.smoke:
        raise SystemExit("Public benchmark regression")


if __name__ == "__main__":
    main()
