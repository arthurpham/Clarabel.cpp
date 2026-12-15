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

For an optional comparison with 100 seeded QPs, install Python packages
`clarabel==0.11.1 numpy scipy` and add `-DCLARABEL_REFERENCE_TESTS=ON` to the
configure command. This checks solved statuses, residuals and objective
agreement within `1e-6 * max(1, abs(objective))`. The default C++ tests
include a synthetic weighted least-squares problem with 2,100 variables,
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

Clarabel.rs copyright 2022 University of Oxford Control Group.
See LICENSE.md for Apache 2.0 terms.
