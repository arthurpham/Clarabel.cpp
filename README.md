# Clarabel.cpp

Clarabel.cpp is a native C++17 solver for sparse convex quadratic programs
with linear equality and inequality constraints. It uses Eigen 3.4 and
requires no Rust runtime.

Minimize `0.5 xᵀPx + qᵀx` subject to `Ax + s = b`.
Rows in a zero cone impose equality. Rows in a nonnegative cone impose
`Ax <= b`. Cone sizes must cover the rows in order. Supply a symmetric
positive semidefinite Hessian or just its upper triangle. Only the upper
triangle is read. Convexity is assumed. Inputs must be finite.

## Build and test

Install Eigen 3.4 development headers and CMake 3.16 or newer.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
(cd build && ctest --output-on-failure)
```

The GitHub Actions workflow compares both objective values against the official
Rust solver through its Python bindings on 100 rank-deficient QPs and 20
strictly convex box QPs. The box cases also check x, z and s componentwise.
Four additional cases check two bounded problems under equivalent row scalings.
Fourteen fixtures adapted from the [upstream Rust tests](https://github.com/oxfordcontrol/Clarabel.rs/tree/b6aa0421ec818a31c7f26ada8f6cef2558c768bf/tests)
cover LPs, QPs, equality constraints and unconstrained problems. For infeasible
or unbounded fixtures we compare statuses and independently validate the C++
certificate. For feasible cases both solvers must report Solved and residuals
at most 1e-8. Each compared
value must satisfy `abs(cpp - ref) <= 1e-6 * max(1, abs(ref))`. The job
summary reports the maximum scaled errors. To reproduce locally, install
`clarabel==0.11.1 numpy==2.2.6 scipy==1.15.3` with Python 3.12 and add
`-DCLARABEL_REFERENCE_TESTS=ON` to the configure command.

The native suite checks 360 scalar LPs and QPs against analytic optima across
different coefficient scales. It also includes a synthetic weighted least-squares problem with 2,100 variables,
10,500 linear constraints, a singular Hessian, and total variation regularization.

## Use

Add this directory with CMake's `add_subdirectory` and link
`clarabel::clarabel`. The double-precision API follows the
[official wrapper](https://github.com/oxfordcontrol/Clarabel.cpp) for the
supported subset.

```cpp
#include <clarabel.hpp>
using namespace clarabel;

int main() {
    Eigen::SparseMatrix<double> P(2, 2), A(2, 2);
    P.setIdentity();
    A.insert(0, 0) = 1;
    A.insert(0, 1) = 1;
    A.insert(1, 0) = -1;
    Eigen::Vector2d q(0, 0), b(1, -0.7);
    std::vector<SupportedConeT<double>> cones{
        ZeroConeT<double>(1), NonnegativeConeT<double>(1)};
    auto settings = DefaultSettings<double>::default_settings();
    DefaultSolver<double> solver(P, q, A, b, cones, settings);
    solver.solve();
    auto result = solver.solution();
    if (result.status != SolverStatus::Solved) return 1;
    Eigen::VectorXd x = result.x; // owns a copy of [0.7, 0.3]
}
```

Solution vectors are views into the solver. Copy them before another solve
or solver destruction. Inspect `info()` for original-unit costs, normalized
infinity-norm residuals, absolute and relative gap, and factor statistics.
The default feasibility tolerance is 1e-8. Either gap tolerance may pass.
`AlmostSolved` uses relaxed tolerances. For primal infeasibility, z is
normalized to bᵀz = -1. For dual infeasibility, x and s are normalized to
qᵀx = -1. Objectives are NaN for certificates. On an iteration limit or
numerical error, the iterate has no optimality guarantee.

## Implementation

The homogeneous embedding and Mehrotra steps in src/solver.cpp adapt the
[Clarabel.rs default solver](https://github.com/oxfordcontrol/Clarabel.rs/tree/b6aa0421ec818a31c7f26ada8f6cef2558c768bf/src/solver/implementations/default)
to polyhedral cones. Ruiz scaling is undone for termination and output.
src/kkt.hpp implements a single-threaded QDLDL-style sparse LDLᵀ method
with Eigen CSC and AMD, signed static and dynamic regularization, and
refinement against the original KKT matrix. Each solve starts fresh.
The solver supports double precision and 32-bit sparse indices. It omits
nonpolyhedral cones, presolve, alternative backends and incremental updates.
Numerical behavior and settings can differ from upstream.
The default static regularization constant is 1e-10. When both regularization
modes are enabled and the shift is below 1e-8, the first factorization
caps each inequality shift at 1% of its slack-to-multiplier ratio. This
keeps the shift small as constraints become active. A nonfinite or
wrong-sign pivot triggers one retry with a full shift of 1e-8.
When refinement is enabled, the solver tries one correction even if the initial residual is
small, subject to the iteration limit. Termination checks complementarity
as well as the objective gap. Infeasibility certificates must pass residual
checks in both equilibrated and original coordinates.

Clarabel.rs copyright 2022 University of Oxford Control Group.
See LICENSE.md for Apache 2.0 terms.

## Portability and public benchmarks

GitHub Actions builds the native and reference suites on Linux, Windows
(MSVC) and macOS. Linux also runs the [Maros–Mészáros regression cases](benchmarks/README.md).
The full 138-problem comparison is available through a manual workflow run.
