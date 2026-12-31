"""Generate singular QPs with a known optimum and verify both solvers."""
import argparse
from fractions import Fraction
from itertools import product
import csv
from pathlib import Path
import subprocess

import clarabel
import numpy as np
from scipy.sparse import csc_matrix


FAMILIES = ("free", "under", "over", "duplicate", "weak", "thin", "box",
            "chain", "near", "scaled", "harsh")


# Additional seeds that previously exhausted the retry budget or had
# a small normwise residual hiding an inaccurate individual equation.
REGRESSIONS = {
    "harsh": (2281, 2288, 2976, 3670, 4927, 5266, 6190, 6311, 6889, 6969,
              7010, 7945, 8328, 8456, 9065, 9232, 10434, 11183, 11766, 12077),
    "scaled": (3117, 3502, 6725, 8880),
    "near": (5107, 6473, 8866),
    "duplicate": (1634, 2033),
}


def problem(family, i):
    # The seeds are independent of test order. Use dyadic coefficients so
    # constructing the optimum does not introduce large rounding errors.
    rng = np.random.default_rng(907937 + FAMILIES.index(family) * 1000000 + i)
    n = (2, 4, 8, 12, 16, 24, 32, 40, 48)[i % 9]
    kind = (i // 9) % 4
    k = (0, n // 2, n - 1, max(n // 3, 1))[kind]
    h = np.eye(n)[:k]
    if i % 7 == 1 and k > 1:
        h[:, 1] = h[:, 0]
    if kind == 3:
        h = np.zeros((k, n))
        h[:, :-1] = rng.integers(-2, 3, (k, n - 1))
    w = np.exp2(rng.integers(-6, 7, k))
    p = (h.T * w) @ h
    x = rng.integers(-16, 17, n) / 8.

    def sparse(m):
        a = rng.integers(-3, 4, (m, n)) * (rng.random((m, n)) < 4. / n)
        a[np.arange(m), rng.integers(0, n, m)] = 1
        return a.astype(float)

    e = max(1, n // 3)
    scale = {"scaled": 10, "harsh": 17}.get(family, 5)
    if family in ("free", "over", "under", "duplicate", "weak"):
        e = {"free": 0, "over": n + 4, "duplicate": n, "weak": n - 1}.get(family, e)
        a = sparse(e)
        if family == "duplicate":
            a[e // 2:] = a[:e - e // 2]
        if family == "weak":
            a[:, -1] = a[:, 0] + np.exp2(-rng.integers(5, 35)) * a[:, -1]
    elif family == "thin":
        e = int(rng.integers(0, n // 2))
        a = sparse(n // 2)
    elif family == "box":
        e = 0
        a = np.vstack([np.eye(n), -np.eye(n)])
    elif family == "chain":
        e = n - 1
        a = np.vstack([np.diff(np.eye(n), axis=0), np.eye(n), -np.eye(n)])
    else:
        e = int(rng.integers(0, n))
        a = np.vstack([sparse(e), np.eye(n)])
        if family == "near" and e:
            a[e - 1] = a[0] + np.exp2(-rng.integers(2, 26)) * a[e - 1]
        if family in ("scaled", "harsh"):
            a *= np.exp2(rng.integers(-scale, scale + 1, (n + e, 1)))

    # Choose complementary slacks and multipliers, then set the right
    # hand side for primal feasibility and q for stationarity at x.
    m = len(a)
    z = rng.integers(-4, 5, m) / 4.
    z[e:] = np.maximum(0., z[e:])
    if (i // 5) % 3 == 1:
        z[e:] = 0.
    if family in ("box", "chain"):
        z[e + n:][z[e:e + n] > 0] = 0.
    s = np.zeros(m)
    s[e:] = (z[e:] == 0) * np.exp2(rng.integers(-scale, scale + 1, m - e))
    b = a @ x + s
    q = -(p @ x + a.T @ z)
    return p, q, a, b, e, x @ (0.5 * p @ x + q)


def equalities():
    # The last equation differs from the first by one dyadic coefficient.
    # This fixes the last variable even when it must be very large.
    for n, h, rhs, cost, mixed in product((2, 3, 6), range(10, 52, 2),
                                         (0., 1., -5., 32., 2.**-10),
                                         (0., 1., 65536.), (0, 1)):
        a = np.eye(n)
        a[0, -1] = mixed
        a[-1] = a[0]
        a[-1, -1] += 2.**-h
        b, x = np.zeros(n), np.zeros(n)
        b[-1] = rhs
        x[-1] = rhs * 2.**h
        x[0] = -mixed * x[-1]
        yield (cost * np.eye(n), np.zeros(n), a, b, n, .5 * cost * (x @ x)), x

    # Extend weak systems with a duplicate equation and a new variable.
    # The equations determine its value, leaving the old optimum unchanged
    # apart from the new variable's quadratic cost.
    for i, h in product((12, 30, 47, 52, 69, 70, 98, 105, 124, 263, 267),
                        range(10, 52, 4)):
        p, q, a, b, e, optimum = problem("weak", i)
        p = np.pad(p, ((0, 1), (0, 1)))
        p[-1, -1] = 1.
        a = np.pad(np.vstack((a, a[0])), ((0, 0), (0, 1)))
        a[-1, -1] = 2.**-h
        data = (p, np.r_[q, 0.], a, np.r_[b, b[0] + 1], e + 1, optimum + 2.**(2*h - 1))
        yield data, np.array([2.**h])


# Mixed QPs with flat directions or strongly scaled rows. These seeds
# exposed stalled solves, inaccurate gaps and errors in complementarity.
# Include seed 666988 to also guard a successful scaling retry.
FLAT_REGRESSIONS = (
    2277, 3807, 4859, 18041, 22109, 22133, 24387, 25547, 26272, 43979, 45119, 45625, 46229,
    56516, 60263, 61901, 67461, 70319, 74669, 78155, 78218, 78246, 82477, 84053, 89399,
    92513, 96688, 99656, 110876, 115313, 115652, 123113, 126539, 129684, 137555, 138104,
    148288, 149577, 153551, 153635, 160520, 165569, 178251, 189434, 192449, 212963, 218129,
    220283, 222926, 223193, 229166, 233882, 243203, 244379, 244409, 244439, 254357, 254854,
    255160, 260127, 260427, 260997, 263603, 272186, 279335, 279448, 281393, 282099, 283259,
    284668, 285960, 288293, 293000, 295091, 297119, 300798, 301258, 301733, 303622, 315268,
    316222, 319874, 322656, 322853, 324771, 329967, 331460, 332243, 340145, 340180, 353899,
    355616, 364366, 364659, 374699, 376499, 383084, 383877, 396381, 401032, 406343, 406789,
    414659, 416609, 423569, 427337, 429614, 430478, 432089, 436240, 444502, 446747, 451799,
    455308, 455723, 458332, 458716, 463439, 468959, 468988, 471568, 472343, 487762, 487925,
    495029, 505979, 510121, 511709, 520140, 531866, 532169, 538319, 538829, 543749, 552128,
    558929, 563908, 565535, 575729, 578818, 580043, 580439, 582557, 584321, 585416, 586851,
    603622, 603749, 605645, 613549, 621628, 622439, 624772, 625109, 627746, 633569, 640318,
    643949, 644457, 645267, 646259, 649611, 657088, 665515, 665669, 666053, 666988, 667394,
    672475, 677189, 680786, 689876, 693593, 695231, 703534, 717989, 718018, 723839, 730913,
    741629, 747719, 749234, 753947, 764476, 766859, 771359, 771842, 776064, 779062, 780071,
    782996, 788579, 791452, 795803, 795928, 801457, 812224, 815993, 822269, 825838, 825989,
    828140, 831419, 833866, 835948, 838640, 838703, 839812, 842687, 847461, 854969, 856169,
    857825, 863873, 866729, 871583, 872480, 872669, 883347, 885019, 890240, 890538, 893936,
    896549, 911639, 911663, 913673, 916234, 920762, 927287, 932818, 933568, 934913, 935609,
    937737, 938272, 941459, 941759, 941942, 945558, 950336, 950729, 960179, 960269, 971174,
    973717, 973793, 977848, 985649,
)

LINEAR_REGRESSIONS = (
    4274, 4617, 6082, 7920, 11854, 12386, 12631, 16027, 18212, 22669, 26795, 28562, 33292,
    34730, 35212, 37144, 37800, 38549, 40665, 42605, 45541, 46506, 51585, 54152, 54749, 55949,
    57670, 59861, 64441, 66088, 66829, 66838, 67051, 71247, 76925, 82623, 82849, 91106, 97629,
    373378,
)

WIDE_REGRESSIONS = (
    682, 1790, 3323, 4006, 4199, 4768, 6704, 7841, 11084, 11903, 13618, 15506, 16349, 16619,
    17075, 20369, 20387, 22019, 22108, 23536, 24509, 24719, 25670, 27419,
)

LARGER_REGRESSIONS = (
    320, 1719, 1871, 2306, 5153, 5306, 5873, 6089, 7103, 7376, 7516, 8716, 9209, 9328, 9562,
)

EXACT_SEEDS = {"flat": (*range(100), *FLAT_REGRESSIONS), "linear": LINEAR_REGRESSIONS,
               "wide": WIDE_REGRESSIONS, "larger": LARGER_REGRESSIONS}


def flat_problem(seed, family="flat"):
    """Construct an exactly representable optimum of a linear or quadratic problem."""
    # Use raw MT19937 draws so the inputs match a C++ implementation.
    rng = np.random.RandomState(seed)

    def draw(n):
        return int(rng.randint(0, 2**32, dtype=np.uint32)) % n

    def small():
        return (draw(17) - 8) * .25

    if family == "larger":
        n = 48 + draw(81)
        m = 129 - n + draw(96)
    elif family == "wide":
        n = 2 + draw(63)
        m = 65 - n + draw(64)
    else:
        n = 1 + draw(32)
        m = 1 + draw(64 - n)
    e = draw(min(m, n + 1))
    kind, spread = seed % 6, 3 * ((seed // 6) % 5)
    rank = 1 + draw(n) if kind in (2, 4) else n
    h, a = np.zeros((rank, n)), np.zeros((m, n))
    x, z, s = np.empty(n), np.empty(m), np.zeros(m)
    for j in range(n):
        x[j] = small()
        if j >= rank:
            continue
        h[j, j] = 2.**(draw(7) - 3)
        if kind in (1, 2, 4):
            for k in range(j+1, n):
                if not draw(3):
                    h[j, k] = small()
    for i in range(m):
        z[i] = small()
        if i >= e and z[i] <= 0.:
            z[i] = 0.
            s[i] = 0. if kind == 5 and not draw(3) else 2.**(draw(9) - 4)
        if i < e or kind <= 2:
            for j in range(n):
                if draw(n) < 3:
                    a[i, j] = small()
        sign = 1. if draw(2) else -1.
        a[i, draw(n)] = sign
        factor = 2.**(draw(2 * spread + 1) - spread)
        a[i] *= factor
        z[i] /= factor
        s[i] *= factor
    # The cost enforces stationarity at the complementary witness.
    p = np.zeros((n, n)) if family == "linear" else h.T @ h
    b = a @ x + s
    q = -p @ x - a.T @ z
    optimum = x @ (.5 * p @ x + q)
    data = p, q, a, b, e, optimum
    # Check the constructed witness itself before comparing any solver.
    # These inputs are dyadic, so every identity must hold exactly.
    passed, error = exact_check(data, True, 0., 0., x, z, s, optimum, optimum)
    if not passed or error != 0.:
        raise RuntimeError(f"Invalid optimality witness for {family} seed {seed}")
    return data


def exact_check(data, solved, rp, rd, x, z, s, objective, dual_objective):
    """Use exact rationals for the binary64 inputs and returned solution."""
    p, q, a, b, e, optimum = data
    if not (solved and 0 <= rp <= 1e-8 and 0 <= rd <= 1e-8 and
            np.isfinite([objective, dual_objective]).all() and
            all(np.isfinite(v).all() for v in (x, z, s))):
        return False, None
    to_fraction = np.vectorize(Fraction, otypes=[object])
    p, q, a, b, x, z, s = (to_fraction(v) for v in (p, q, a, b, x, z, s))
    if any(s[:e]) or any(s[e:] < 0) or any(z[e:] < 0):
        return False, None
    px, ax = p @ x, a @ x
    gradient = px + q + a.T @ z
    quad = (x @ px) / 2
    cost, dual = quad + q @ x, -quad - b @ z
    scale = max(1, abs(Fraction(optimum)))
    rows = np.maximum(1, abs(a) @ abs(x) + abs(b))
    cols = np.maximum(1, abs(p) @ abs(x) + abs(q) + abs(a.T) @ abs(z))
    worst = max(abs(cost - Fraction(optimum)) / scale, abs(cost - dual) / scale,
                abs(cost - Fraction(objective)) / scale,
                abs(dual - Fraction(dual_objective)) / scale,
                max(abs(ax + s - b) / rows), max(abs(gradient) / cols),
                abs(x @ gradient) / scale, abs(z @ (ax - b)) / scale,
                sum(abs(s * z)) / scale, sum(abs((ax - b)[e:] * z[e:])) / scale)
    return worst <= Fraction(1, 10**8), float(worst)


def check(data, solved, rp, rd, x, z, s):
    p, q, a, b, e, optimum = data
    if not (solved and 0 <= rp <= 1e-8 and 0 <= rd <= 1e-8):
        return False, None
    p, q, a, b, x, z, s = (np.asarray(v, dtype=np.longdouble)
                          for v in (p, q, a, b, x, z, s))

    def norm(v):
        return np.max(np.abs(v), initial=0.)

    px = p @ x
    cost = x @ (.5 * px + q)
    dual = -.5 * (x @ px) - b @ z
    scale = max(1., abs(optimum))
    errors = [abs(cost - optimum) / scale, abs(cost - dual) / scale,
              norm(a @ x + s - b) / max(1., norm(b) + norm(x) + norm(s)),
              norm(px + q + a.T @ z) / max(1., norm(q) + norm(x) + norm(z)),
              norm(s[:e]), -np.min(s[e:], initial=0.), -np.min(z[e:], initial=0.)]
    worst = np.max(errors)
    if len(b):
        violation = a @ x + s - b
        rows = np.maximum(1., abs(a) @ abs(x) + abs(b))
        cols = np.maximum(1., abs(p) @ abs(x) + abs(q) + abs(a.T) @ abs(z))
        local = max(norm(violation / rows), norm((px + q + a.T @ z) / cols))
        if not local <= 1e-8:
            return False, float(local)
    return bool(worst <= 1e-6), float(worst)


def compare(driver, data, settings, expected=None, exact=False):
    p, q, a, b, e, optimum = data
    n, m = len(q), len(b)
    values = np.concatenate((p.T.ravel(), a.T.ravel(), q, b))
    print(n, m, e, 1, ' '.join(map(str, values.tolist())), '!',
          file=driver.stdin, flush=True)
    row = np.fromstring(driver.stdout.readline(), dtype=float, sep=' ')
    if row.size != 7 + n + 2 * m:
        raise RuntimeError("Missing or incomplete native result")
    x, z, s = np.split(row[7:], [n, n + m])
    cones = [clarabel.ZeroConeT(e), clarabel.NonnegativeConeT(m - e)]
    ref = clarabel.DefaultSolver(csc_matrix(np.triu(p)), q, csc_matrix(a),
                                 b, cones, settings).solve()
    native = (data, row[0] == 1, row[3], row[4], x, z, s)
    reference = (data, ref.status == clarabel.SolverStatus.Solved,
                 ref.r_prim, ref.r_dual, ref.x, ref.z, ref.s)
    if exact:
        cpp = exact_check(*native, row[1], row[2])
        rust = exact_check(*reference, ref.obj_val, ref.obj_val_dual)
    else:
        cpp, rust = check(*native), check(*reference)
    if expected is not None:
        def variables(result, values):
            diff = np.abs(np.asarray(values)[-len(expected):] - expected)
            error = float(np.max(diff / np.maximum(1., np.abs(expected))))
            return result[0] and error <= 1e-8, max(error, result[1] or 0.)
        cpp, rust = variables(cpp, x), variables(rust, ref.x)
    return [optimum, *cpp, int(row[0]), row[1], *rust, str(ref.status), ref.obj_val]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    parser.add_argument("--output", type=Path, default="singular.csv")
    args = parser.parse_args()
    settings = clarabel.DefaultSettings()
    settings.verbose, settings.max_threads, settings.direct_solve_method = False, 1, "qdldl"
    missed = []
    with subprocess.Popen([args.driver.resolve(), "--timing"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as driver, \
            args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["family", "index", "optimum", "cpp_pass", "cpp_error",
                         "cpp_status", "cpp_cost", "rust_pass", "rust_error",
                         "rust_status", "rust_cost"])
        for family in (*FAMILIES, "parallel", *EXACT_SEEDS):
            cpp = rust = 0
            if family in EXACT_SEEDS:
                cases = ((i, (flat_problem(i, family), None)) for i in EXACT_SEEDS[family])
            elif family == "parallel":
                cases = enumerate(equalities())
            else:
                indices = (*range(270), *REGRESSIONS.get(family, ()))
                cases = ((i, (problem(family, i), None)) for i in indices)
            count = 0
            for i, (data, expected) in cases:
                count += 1
                result = compare(driver, data, settings, expected, exact=family in EXACT_SEEDS)
                writer.writerow([family, i, *result])
                cpp += result[1]
                rust += result[5]
                if not result[1]:
                    missed.append((family, i, result[:5]))
            print(f"{family} C++ {cpp}/{count}, Rust {rust}/{count}")
    if driver.returncode or missed:
        raise RuntimeError(f"Native exit code {driver.returncode}, failed cases {missed}")


if __name__ == "__main__":
    main()
