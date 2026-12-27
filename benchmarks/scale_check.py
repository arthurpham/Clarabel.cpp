"""Validate the returned primal and dual vectors on wide projected boxes."""
from itertools import product
from pathlib import Path
import subprocess
import sys
import numpy as np


def cases():
    for upper, weight, target, price, offset in product(
            (101., 10100., 1e5, 1e6, 1e8, 1e9, 1e12, 1e14, 1e18),
            (1., 1e-3, 1e-6, 1e-9, 1e-12, 1e3), (1., 1e-3, 1e3),
            (1., 1e-4, 1e-8, 1e2), (0., 1., -1., 1e-9)):
        if target < upper:
            yield upper, weight, target, price, offset
    rng = np.random.default_rng(128736)
    for _ in range(5000):
        upper = 10 ** rng.uniform(4., 14.)
        weight = 10 ** rng.uniform(-7., 3.)
        target = 10 ** rng.uniform(-3., min(3., np.log10(upper) - .01))
        price = 10 ** rng.uniform(-7., 3.)
        offset = rng.choice([0., 0., 0., 1., -1., 1e-9])
        yield upper, weight, target, price, offset


def check(driver):
    a = np.array([[1., -1., 0.], [0., 1., 0.], [0., -1., 0.], [0., 0., 1.]])
    worst = np.zeros(4)
    for i, (upper, weight, target, price, offset) in enumerate(cases(), 1):
        p = np.diag([weight, 0., 0.])
        expected = np.array([target + offset, target, 2.])
        q = np.array([0., -weight * expected[0], -price])
        b = np.array([offset, upper, 0., 2.])
        objective = expected @ (.5 * p @ expected + q)
        print(3, 4, 1, 1, *p.T.ravel(), *a.T.ravel(), *q, *b, '!',
              file=driver.stdin, flush=True)
        row = np.fromstring(driver.stdout.readline(), sep=' ')
        x, z, s = np.split(row[7:], [3, 7])
        cost = max(abs(v - objective) for v in (row[1], row[2], x @ (.5 * p @ x + q)))
        residual = a @ x - b
        violation = max(abs(residual[0]), np.max(residual[1:] / np.maximum(1., abs(b[1:]))))
        primal = np.linalg.norm(residual + s) / max(1., max(abs(b)) + np.linalg.norm(x) + np.linalg.norm(s))
        dual = np.linalg.norm(p @ x + q + a.T @ z) / max(1., max(abs(q)) + np.linalg.norm(x) + np.linalg.norm(z))
        errors = [cost / max(1., abs(objective)), violation, max(primal, row[3]), max(dual, row[4])]
        if not (row[0] == 1 and np.isfinite(row).all() and s[0] == 0 and
                np.min(s[1:]) >= 0 and np.min(z[1:]) >= 0 and
                np.all(np.array(errors) <= [1e-6, 1e-7, 1e-8, 1e-8])):
            raise RuntimeError(f"Case {i} missed original KKT checks {errors}")
        worst = np.maximum(worst, errors)
    print("Projected box cases passed", i, "worst objective, row, primal, dual errors", *worst)


with subprocess.Popen([str(Path(sys.argv[1]).resolve()), "--timing"], stdin=subprocess.PIPE,
                      stdout=subprocess.PIPE, text=True) as driver:
    check(driver)
if driver.returncode:
    raise RuntimeError("Driver failed")
