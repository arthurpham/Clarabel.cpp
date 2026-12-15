"""QP-compatible fixtures adapted from Clarabel.rs/tests/basic_*.rs.
Copyright 2022 University of Oxford Control Group, Apache-2.0.
"""
import numpy as np
from clarabel import SolverStatus as Status


def fixtures():
    solved = Status.Solved
    infeasible = Status.PrimalInfeasible
    unbounded = Status.DualInfeasible
    eye = np.eye(3)
    zero = np.zeros((3, 3))
    empty = np.empty((0, 3))
    yield "free", eye, [1, 2, -3], empty, [], 0, solved
    yield "free LP", zero, [1, 0, 0], empty, [], 0, unbounded

    a = [[0, 1, 1], [0, 1, -1]]
    yield "equalities", eye, [0]*3, a, [2, 0], 2, solved
    yield "free direction", np.diag([0, 1, 1]), [1]*3, a, [2, 0], 2, unbounded
    a = a + [[1, 2, -1], [2, -1, 3]]
    yield "inconsistent equalities", eye, [0]*3, a, [1]*4, 4, infeasible

    a = 2 * np.vstack([eye, -eye])
    yield "LP", zero, [3, -2, 1], a.copy(), [1]*6, 0, solved
    yield "inconsistent LP", zero, [3, -2, 1], a.copy(), [-1, 1, 1]*2, 0, infeasible
    a[3, 0] = 1
    yield "unbounded LP", zero, [1, 0, 0], a.copy(), [1]*6, 0, unbounded
    a[0, 0], a[3, 0] = np.finfo(float).eps, 0
    yield "ill-conditioned LP", zero, [1, 0, 0], a, [1]*6, 0, unbounded

    yield "univariate", [[1]], [0], [[1]], [1], 0, solved
    p = [[4, 1], [1, 2]]
    a = [[-1, -1], [-1, 0], [0, -1], [1, 1], [1, 0], [0, 1]]
    yield "QP", p, [1, 1], a, [-1, 0, 0, 1, .7, .7], 0, solved
    yield "inconsistent QP", p, [1, 1], a, [-1, 0, 0, -1, .7, .7], 0, infeasible
    p = np.ones((2, 2))
    yield "unbounded QP", p, [1, -1], [[1, 1], [1, 0]], [1, 1], 0, unbounded
    yield "ill-conditioned QP", p, [1, -1], [[1, 1]], [1], 0, unbounded


def check_certificate(status, p, q, a, b, e, x, z, s):
    # Check the normalized separating ray directly. Certificates need not
    # be unique, so comparing the two solvers' vectors is inappropriate.
    if status == Status.PrimalInfeasible:
        np.testing.assert_allclose(b @ z, -1, rtol=1e-8)
        np.testing.assert_allclose(a.T @ z, 0, atol=1e-8)
        np.testing.assert_array_less(-1e-10, z[e:])
    else:
        np.testing.assert_allclose(q @ x, -1, rtol=1e-8)
        np.testing.assert_allclose(p @ x, 0, atol=1e-8)
        np.testing.assert_allclose(a @ x + s, 0, atol=1e-8)
        np.testing.assert_allclose(s[:e], 0, atol=1e-8)
        np.testing.assert_array_less(-1e-10, s[e:])
