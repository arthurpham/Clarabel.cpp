"""Check hard cases whose progress depends on step length or scaling."""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from maros import load, native, reference


def check(driver, data, name):
    problem = load(data / f"{name}.mat")
    cpp = native(driver, 120, *problem)
    p, q, a, b, e = problem
    if name == "BOYD2":
        # The default Rust run reaches its iteration limit. Use an equivalent
        # reference problem with normalized equations. C++ sees the raw input.
        norms = abs(a[:e]).max(axis=1).toarray().ravel()
        scale = np.ones(len(b))
        scale[:e] = 1 / np.where(norms > 0, norms, 1)
        a = (sp.diags(scale) @ a).tocsc()
        b = scale * b
    rust = reference(120, p, q, a, b, e)
    error = abs(cpp[1] - rust[1]) / max(1., abs(rust[1]))
    print(name, "C++", cpp, "Rust", rust, "scaled cost error", error)
    if not (cpp[0] == rust[0] == "Solved" and error <= 1e-6 and
            all(0 <= r <= 1e-8 for r in (*cpp[2:4], *rust[2:4]))):
        raise RuntimeError(f"{name} regression")


if __name__ == "__main__":
    for case in ("QBEACONF", "BOYD2"):
        check(sys.argv[1], Path(sys.argv[2]), case)
