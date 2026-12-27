"""Check hard cases whose progress depends on step length or scaling."""
import sys
from pathlib import Path

from maros import load, native, normalize_equalities, reference


def check(driver, data, name):
    problem = load(data / f"{name}.mat")
    cpp = native(driver, 120, *problem)
    if name == "BOYD2":
        # The default Rust run reaches its iteration limit. Use an equivalent
        # reference problem with normalized equations. C++ sees the raw input.
        problem = normalize_equalities(*problem)
    rust = reference(120, *problem)
    error = abs(cpp[1] - rust[1]) / max(1., abs(rust[1]))
    print(name, "C++", cpp, "Rust", rust, "scaled cost error", error)
    if not (cpp[0] == rust[0] == "Solved" and error <= 1e-6 and
            all(0 <= r <= 1e-8 for r in (*cpp[2:4], *rust[2:4]))):
        raise RuntimeError(f"{name} regression")


if __name__ == "__main__":
    for case in ("QBEACONF", "BOYD2"):
        check(sys.argv[1], Path(sys.argv[2]), case)
