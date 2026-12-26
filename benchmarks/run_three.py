"""Balanced Win32 setup + solve trials with original-system KKT checks."""
from contextlib import ExitStack
from itertools import permutations
import json
from math import fsum, hypot, isfinite
from pathlib import Path
from statistics import median
import subprocess


SOLVERS = ("base", "candidate", "official")


def entries(csc):
    for j in range(csc["n"]):
        for k in range(csc["colptr"][j], csc["colptr"][j + 1]):
            yield csc["rowval"][k], j, csc["nzval"][k]


def dot(x, y):
    return fsum(u * v for u, v in zip(x, y, strict=True))


def check(problem, cost, x, s, z):
    """Use the unscaled input, including constraints removed by presolve."""
    p, q, a, b, cones = problem
    e = cones[0]["ZeroConeT"]
    n, m = len(q), len(b)
    if (len(x), len(s), len(z)) != (n, m, m) or not all(map(isfinite, x + s + z)):
        raise ValueError("Invalid solution vectors")
    if any(s[:e]) or any(t < 0 for t in s[e:] + z[e:]):
        raise ValueError("Cone violation")
    # P is packed as the upper triangle of a symmetric matrix.
    px = [0.] * n
    for i, j, v in entries(p):
        px[i] += v * x[j]
        if i != j:
            px[j] += v * x[i]
    ax, atz = [0.] * m, [0.] * n
    for i, j, v in entries(a):
        ax[i] += v * x[j]
        atz[j] += v * z[i]
    quad = .5 * dot(x, px)
    primal, dual = quad + dot(q, x), -quad - dot(b, z)
    scale = max(1., min(abs(primal), abs(dual)))
    err = abs(primal - cost) / max(1., abs(primal))
    rp = hypot(*(ax[i] + s[i] - b[i] for i in range(m)))
    rd = hypot(*(px[j] + q[j] + atz[j] for j in range(n)))
    rp /= max(1., hypot(*x) + hypot(*b) + hypot(*s))
    rd /= max(1., hypot(*x) + hypot(*q) + hypot(*z))
    kkt = (rp, rd, abs(primal - dual) / scale, abs(dot(s, z)) / scale)
    if not (err <= 1e-10 and all(t <= 1e-8 for t in kkt)):
        raise ValueError(f"Objective error {err}, original KKT {kkt}")
    return kkt


def trial(child, rust, problem):
    print("!" if rust else "120", file=child.stdin, flush=True)
    line = child.stdout.readline()
    if rust:
        status, cost, rp, rd, it, seconds, x, s, z = json.loads(line)
    else:
        status, cost, rp, rd, it, seconds = map(float, line.split())
        v = list(map(float, child.stdout.readline().split()))
        n, m = len(problem[1]), len(problem[3])
        x, s, z = v[:n], v[n:n+m], v[n+m:]
    if not (status == ("Solved" if rust else 1) and isfinite(cost) and
            0 <= rp <= 1e-8 and 0 <= rd <= 1e-8 and 0 < seconds < 120):
        raise ValueError(f"Invalid result {line[:180]}")
    return (cost, rp, rd, int(it), seconds * 1e6), check(problem, cost, x, s, z)


def compare(name):
    data = Path(name + ".json").read_text()
    problem = json.loads(data)
    cpp = Path(name + ".txt").read_text()
    samples = []
    checks = [[], [], []]
    with ExitStack() as stack:
        children = []
        for exe in SOLVERS:
            cmd = [str(Path(exe + ".exe").resolve())]
            if exe != "official":
                cmd.append("--stream")
            child = stack.enter_context(subprocess.Popen(
                cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE))
            print((data if exe == "official" else cpp).rstrip(), file=child.stdin)
            children.append(child)
        # One complete warmup cycle, then eight cycles of all six orders.
        for cycle in range(9):
            for order in permutations(range(3)):
                results = [None] * 3
                for i in order:
                    try:
                        results[i], kkt = trial(children[i], i == 2, problem)
                    except (TypeError, ValueError) as error:
                        raise RuntimeError(f"{name} {SOLVERS[i]} cycle {cycle}, {order}") from error
                    checks[i].append(kkt)
                ref = results[2][0]
                if any(abs(r[0] - ref) > 1e-6 * max(1., abs(ref)) for r in results[:2]):
                    raise ValueError(f"{name} objective mismatch {results}")
                if cycle:
                    samples.append([r[4] for r in results])
    if any(c.returncode for c in children):
        raise RuntimeError(f"{name} driver failed")
    for exe, values in zip(SOLVERS, checks):
        print("KKT", name, exe, *map(max, zip(*values)))
    print("RESULT", name, *results[1][:4], *results[2][:4])
    base, new, rust = map(median, zip(*samples))
    print("MEDIAN", name, base, new, rust, new / base, new / rust, flush=True)
    for k, row in enumerate(samples):
        print("SAMPLE", name, k, *row)


if __name__ == "__main__":
    for case in ("QRECIPE", "QSC205", "QPCBLEND", "CVXQP1_S", "PRIMAL1", "DUAL1"):
        compare(case)
