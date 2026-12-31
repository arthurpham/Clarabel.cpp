"""Stress optimal points and infeasibility certificates with known conic witnesses."""
import argparse
from collections import Counter
import csv
from itertools import chain
from pathlib import Path
import subprocess

import clarabel as cb
import numpy as np
from scipy.sparse import csc_matrix

from conic import audit, check_cones, driver_payload, gen, solve_reference


FAMILIES = ("soc", "exp", "power", "mixed", "genpower", "psd", "combined")
# Longer sweeps exposed ray normalization, objective and recovery failures.
REGRESSIONS = {"soc": (14229,),
               "mixed": (67626,),
               "psd": (21170, 24188),
               "combined": (12912, 14829, 16824, 20184, 23640, 33570, 38409, 55983, 56346)}
STATUSES = ("Solved", "PrimalInfeasible", "DualInfeasible")


def block(rng, kind):
    """Return a complementary pair and strictly interior primal and dual points."""
    if kind == "genpower":
        # A unit tail makes (1, tail) and (weights, -tail) complementary.
        # Four entries of magnitude 1/2 give a dense exact boundary case.
        weights = ([.5, .5], [.25, .25, .5], [.125, .375, .5],
                   [.125, .25, .125, .5])[rng.integers(4)]
        d = int(rng.integers(1, 8))
        tail = np.zeros(d)
        if d < 4:
            tail[0] = rng.choice([-1., 1.])
        else:
            tail[:4] = rng.choice([-.5, .5], 4)
        rng.shuffle(tail)
        ones = np.ones(len(weights))
        interior = np.r_[ones, np.zeros(d)]
        return gen(weights, d), np.r_[ones, tail], np.r_[weights, -tail], interior, interior
    if kind == "psd":
        # In packed coordinates [1, ±1, 1/2] and [1/2, ∓1, 1] encode
        # complementary rank-one matrices. Off-diagonals include sqrt(2).
        d = int(rng.integers(2, 5))
        sign = rng.choice([-1., 1.])
        s = np.diag(rng.integers(0, 2, d).astype(float))
        z = np.eye(d) - s
        s[:2, :2] = [[1., sign], [sign, .5]]
        z[:2, :2] = [[.5, -sign], [-sign, 1.]]
        order = rng.permutation(d)
        i, j = np.tril_indices(d)
        unit = (i == j).astype(float)
        return ((f"d {d}", cb.PSDTriangleConeT(d)), s[order[i], order[j]],
                z[order[i], order[j]], unit, unit)
    if kind == "soc":
        n = int(rng.integers(3, 8))
        tail = np.zeros(n - 1)
        tail[:2] = rng.choice([-1, 1], 2) * [3, 4]
        rng.shuffle(tail)
        interior = np.eye(n)[0]
        return ((f"s {n}", cb.SecondOrderConeT(n)), np.r_[5., tail],
                np.r_[5., -tail], interior, interior)
    if kind == "exp":
        return (("e 3", cb.ExponentialConeT()), [0., 1., 1.], [-1., -1., 1.],
                [0., 1., 2.], [-1., 0., 1.])
    alpha = rng.integers(1, 8) / 8.
    sign = rng.choice([-1., 1.])
    return ((f"p 3 {alpha}", cb.PowerConeT(alpha)), [1., 1., sign],
            [alpha, 1. - alpha, -sign], [1., 1., 0.], [1., 1., 0.])


def problem(family, index):
    # All data, including the witnesses, use small dyadic rationals.
    rng = np.random.default_rng([5931, FAMILIES.index(family), index])
    if family == "mixed":
        kinds = rng.permutation(FAMILIES[:3])
    elif family == "combined":
        kinds = rng.permutation(["genpower", "psd", rng.choice(FAMILIES[:3])])
    else:
        kinds = [family] * int(rng.integers(1, 5))
    cones, slacks, multipliers = [], [], []
    expected = STATUSES[index % 3]
    for i, kind in enumerate(kinds):
        cone, s, z, interior, separator = block(rng, kind)
        if expected == "PrimalInfeasible":
            z = separator
        elif expected == "DualInfeasible" or (i and rng.integers(2)):
            s, z = interior, np.zeros(len(s))
        cones.append(cone)
        slacks.append(np.asarray(s) * 2.**int(rng.integers(-2, 3)))
        multipliers.append(np.asarray(z) * 2.**int(rng.integers(-2, 3)))
    s, z = np.concatenate(slacks), np.concatenate(multipliers)
    n = int(rng.integers(2, 9))
    x = rng.integers(-8, 9, n) / 4.
    a = rng.integers(-4, 5, (len(s), n)) / 4.
    g = rng.integers(-4, 5, ((0, n // 2, n)[index // 3 % 3], n)) / 4.
    if expected == "PrimalInfeasible":
        # Set A'z = 0 and b'z = -1 while keeping the objective bounded below.
        j = np.argmax(z)
        a[j] = 0.
        a[j] = -(z @ a) / z[j]
        b = a @ x
        b[j] -= 1. / z[j]
        p = g.T @ g
        q = -p @ x
        assert np.all(z @ a == 0) and b @ z == -1.
    elif expected == "DualInfeasible":
        # Starting at feasible x, d=e0-e1 has Pd=0, -Ad=s in K and q'd=-1.
        g[:, 1] = g[:, 0]
        a[:, 1] = a[:, 0] + s
        p = g.T @ g
        b, q = a @ x + s, -p @ x
        q[0] -= 1.
        assert np.all(p[:, 0] == p[:, 1]) and q[0] - q[1] == -1.
        assert np.all(a[:, 1] - a[:, 0] == s)
    else:
        p = g.T @ g
        q, b = -p @ x - a.T @ z, a @ x + s
        assert s @ z == 0. and np.all(p @ x + q + a.T @ z == 0)
    optimum = x @ (.5 * p @ x + q) if expected == "Solved" else None
    return cones, p, q, a, b, expected, optimum


def check(data, status, value, dual_value, rp, rd, x, z, s, reference=False):
    cones, p, q, a, b, expected, optimum = data
    if status != expected:
        return "status"
    if not all(np.isfinite(v).all() for v in (x, z, s)):
        return "nonfinite"
    norm = np.linalg.norm
    if expected == "Solved":
        if not (0 <= rp <= 1e-8 and 0 <= rd <= 1e-8):
            return "reported residual"
        case = ("witness", cones, p, q, a, b, optimum)
        checks = audit(case, x, z, s, value, dual_value)
        if not checks["cone_ok"]:
            return "membership"
        for key, error in checks.items():
            if key not in ("checked", "cone_ok") and not 0 <= error <= 1e-8:
                return key
        # A small reported gap can coexist with a shift of both
        # objectives away from the value certified by the witness.
        costs = [value, dual_value, x @ (.5 * p @ x + q), -.5 * x @ p @ x - b @ z]
        if not all(abs(v - optimum) <= 1e-8 * max(1., abs(optimum)) for v in costs):
            return "objective"
        return "pass"
    elif expected == "PrimalInfeasible":
        # Rust returns a ray up to scale. C++ promises unit normalization.
        if reference and b @ z < 0:
            z = z / -(b @ z)
        if not (abs(b @ z + 1.) <= 1e-8 and norm(a.T @ z) <= 1e-8):
            return "primal ray"
        s = np.zeros_like(s)
    else:
        if reference and q @ x < 0:
            scale = -(q @ x)
            x, s = x / scale, s / scale
        if not (abs(q @ x + 1.) <= 1e-8 and norm(p @ x) <= 1e-8 and
                norm(a @ x + s) <= 1e-8):
            return "dual ray"
        z = np.zeros_like(z)
    try:
        check_cones("witness", cones, s, z)
    except RuntimeError:
        return "membership"
    return "pass"


def compare(driver, data, settings, label):
    cones, p, q, a, b, expected, _ = data
    specs, types = zip(*cones)
    pp = np.triu(p)
    driver.stdin.write(driver_payload(pp, q, a, b, specs, 1))
    print("!", file=driver.stdin, flush=True)
    row = np.fromstring(driver.stdout.readline(), dtype=float, sep=" ")
    if row.size != 7 + len(q) + 2 * len(b):
        raise RuntimeError("Missing or incomplete native result")
    x, z, s = np.split(row[7:], [len(q), len(q) + len(b)])
    code = int(row[0])
    status = STATUSES[code - 1] if 1 <= code <= 3 else str(code)
    cpp = check(data, status, *row[1:5], x, z, s)
    ref = solve_reference(label, specs, (csc_matrix(pp), q, csc_matrix(a), b,
                                         list(types), settings))
    if ref is None:
        return [expected, cpp, status, int(row[5]), "panic", "ReferencePanic", None]
    rust = check(data, str(ref.status), ref.obj_val, ref.obj_val_dual, ref.r_prim,
                 ref.r_dual, np.array(ref.x), np.array(ref.z), np.array(ref.s), True)
    return [expected, cpp, status, int(row[5]), rust, str(ref.status), ref.iterations]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    parser.add_argument("--count", type=int, default=10000, help="cases per family")
    parser.add_argument("--output", type=Path, default="cone-stress.csv")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    settings = cb.DefaultSettings()
    settings.verbose, settings.max_threads, settings.direct_solve_method = False, 1, "qdldl"
    failures = 0
    with subprocess.Popen([args.driver.resolve(), "--timing"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as driver, \
            args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["family", "index", "expected", "cpp_check", "cpp_status",
                         "cpp_iters", "rust_check", "rust_status", "rust_iters"])
        for family in FAMILIES:
            cpp, rust = Counter(), Counter()
            extra = [i for i in REGRESSIONS.get(family, ()) if i >= args.count]
            total = args.count + len(extra)
            for i in chain(range(args.count), extra):
                row = compare(driver, problem(family, i), settings, f"{family}-{i}")
                writer.writerow([family, i, *row])
                cpp[row[1]] += 1
                rust[row[4]] += 1
                if row[1] != "pass":
                    if failures < 12:
                        print(f"Failure {family} {i} {row}")
                    failures += 1
            print(f"{family} C++ {cpp['pass']}/{total}, "
                  f"Rust {rust['pass']}/{total} | {cpp} | {rust}", flush=True)
    if driver.returncode or failures:
        raise RuntimeError(f"Native exit code {driver.returncode}, failed cases {failures}")


if __name__ == "__main__":
    main()
