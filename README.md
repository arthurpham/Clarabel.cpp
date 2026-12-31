# Clarabel.cpp

Clarabel.cpp is a native C++17 solver for sparse convex conic programs
with linear or quadratic objectives. It uses Eigen 3.4 and
requires no Rust runtime.

Minimize `0.5 xᵀPx + qᵀx` subject to `Ax + s = b`.
Rows in a zero cone impose equality. Rows in a nonnegative cone impose
`Ax <= b`. Cone sizes must cover the rows in order. Supply a symmetric
positive semidefinite Hessian or just its upper triangle. Only the upper
triangle is read. Convexity is assumed. Use finite data except for unbounded
upper inequalities, where positive infinity is supported.

| Cone in row order | Slack condition |
| --- | --- |
| `ZeroConeT<>(n)` | All n entries equal zero |
| `NonnegativeConeT<>(n)` | All n entries are nonnegative |
| `SecondOrderConeT<>(n)` | First entry bounds the Euclidean norm of the rest |
| `ExponentialConeT<>()` | Closure of y exp(x/y) ≤ z for y > 0 |
| `PowerConeT<>(a)` | xᵃ y¹⁻ᵃ ≥ abs(z) with nonnegative x and y, 0 < a < 1 |
| `GenPowerConeT<>({.2,.3,.5}, k)` | Weighted geometric mean of the first three nonnegative entries bounds the norm of the last k. Supply any positive weights summing to one |
| `PSDTriangleConeT<>(n)` | n(n+1)/2 entries of a positive semidefinite matrix, packed by upper column with off-diagonals multiplied by √2 |

## Build and test

Install Eigen 3.4 development headers and CMake 3.16 or newer.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
(cd build && ctest --output-on-failure)
```

For Windows Visual Studio builds select `-A Win32` or `-A x64` when
configuring, then build with `--config Release` and run CTest with
`-C Release`. On x86-64 Linux use the default toolchain for 64 bits. For
32 bits install the multilib C++ toolchain and configure a separate build
with `-DCMAKE_CXX_FLAGS="-m32 -msse2 -mfpmath=sse"`. CI checks the target
pointer size with `-DCLARABEL_EXPECTED_BITS=32` or `64`.

Set `-DCLARABEL_JSON=ON` to enable `save_to_file` and static
`load_from_file`. This option uses nlohmann_json 3.10+ or downloads a
pinned release at configure time.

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

A separate workflow builds the 50 unmodified tests from the
[official C++ wrapper](https://github.com/oxfordcontrol/Clarabel.cpp/tree/0de6259a3edfd5cc041ec42b2148599ce63e73cb/tests)
against this library on Linux.

The comparison also includes 42 seeded problems with individual and mixed
cones. It checks statuses, primal and dual objectives, residuals and the
unique optimizer. The native tests exercise conic infeasibility, sparse
cone expansions, chordal PSD decompositions and solver controls.

The native suite checks 360 scalar LPs and QPs against analytic optima across
different coefficient scales. It also includes a synthetic weighted least-squares problem with 2,100 variables,
10,500 linear constraints, a singular Hessian, and total variation regularization.

## Use

Add this directory with CMake's `add_subdirectory` and link
`clarabel::clarabel`. The API follows the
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
Euclidean residuals, absolute and relative gap, and factor statistics.
The default feasibility tolerance is 1e-8. Either gap tolerance may pass.
`AlmostSolved` uses relaxed tolerances. For primal infeasibility, z is
normalized to bᵀz = -1. For dual infeasibility, x and s are normalized to
qᵀx = -1. Objectives are NaN for certificates. On an iteration limit or
numerical error, the iterate has no optimality guarantee.

## Solver controls

- Change tolerances, iteration and time limits using `DefaultSettings<>` or
  `DefaultSettingsBuilder<>::default_settings().max_iter(50).build()`.
  Call `update_settings` to change settings on a solver.
- Each solver keeps the value of `get_infinity()` from construction for
  presolve and data updates. Use `set_infinity(value)` or
  `default_infinity()` to change the threshold for future solvers.
- Register a predicate with `set_termination_callback`. It receives a
  `const DefaultInfo<>&` each iteration. Returning true stops the solve with
  `CallbackTerminated`. The two-argument callback and userdata API also works.
- Use `print_to_buffer()`, `get_print_buffer()`, `print_to_file(path)` and
  `print_to_stdout()` with `verbose = true`. Pass a non-null
  `std::shared_ptr<std::ostream>` to `print_to_stream()` to share a custom
  stream with the solver and its copies. Use `print_to_sink()` to discard
  output without changing verbosity.
- Check `is_data_update_allowed()` before calling `update_P`, `update_q`,
  `update_A`, `update_b` or `update_data`. Matrix updates preserve CSC
  sparsity. Value indices are zero-based and count only the upper triangle
  of P. Call `solve()` again to recompute scaling and factorization.
- `DefaultSolver<float>` accepts float data and returns float vectors. It
  widens inputs to double for the solve. Diagnostics describe the iterate
  before rounding to float.

## Presolve for sparse QPs

With `presolve_enable` on, the solver can eliminate variables fixed at zero
and substitute proportional variables from homogeneous equalities. It removes
redundant simple bounds after substitution. It can also discard upper
bounds implied by positive equalities over nonnegative variables. For
example, if both variables are nonnegative and `x + 2y = 4`, adding
`y <= 5` is redundant. These steps form a sparse projection of
the original objective and constraints. The solver restores equality
multipliers in reverse order and checks feasibility, complementarity and
the duality gap against the original data. If a reduced solve fails these
checks, the solver uses the remaining budget on the original problem.

This path applies to mixed polyhedral problems with at least 64 variables
and enough eliminations to remove about one eighth of the variable count
in columns or redundant bounds.
Callbacks and verbose output keep the original iteration sequence. Set
`presolve_enable = false` to skip presolve. The linear solver statistics
and internal iteration diagnostics describe the system actually factored.

For equality-only problems with at most 64 variables and no more equations
than variables, presolve also attempts a direct solution. With fewer
equations than variables and at most 32 variables and equations combined,
it can solve the KKT system by pivoted elimination. A condition bound
and checks on both unscaled residuals guard this shortcut. Otherwise
it factors a dense basis with pivoted LU and minimizes over the null
space when necessary.
It checks the original equations, stationarity and objective gap. On success
the reported iteration count is zero and `linsolver.name` is `"lu"`.
If the checks fail, the regular sparse solver runs.

For QPs with inequalities, up to 32 variables and at most 64 variables
and constraints combined, presolve can try up to eight active sets. It
starts with the equalities, adds violated inequalities and releases
constraints with negative multipliers. Each proposed optimum must pass
the condition bound, ordinary and compensated checks of every original
equation, sign checks and the original gap test. A successful direct
solve reports zero iterations and `"lu"`. If adding inequalities fixes
a vertex with additional tight rows, the solver keeps the full QDLDL
system to preserve the multiplier split and factor statistics.
The interior-point method also handles cases where the search finds
no verified optimum. Callbacks, verbose output and iteration limits
below eight skip this search.

For linear and quadratic problems with inequalities, the solver checks
the final costs and each original equation. It allows for rounding error
and uses compensated products when the bounds are inconclusive.
It recomputes slack from the constraints and checks the products with
the multipliers. It also checks the two residual contributions to the
duality gap separately. Large multipliers or variables can amplify
small equation errors that cancel in the reported gap.

For a polyhedral QP with inequalities, an absolute feasibility floor
can hide a constraint whose coefficients and right-hand side are tiny.
The solver checks such rows relative to the larger of the largest
coefficient magnitude and `|b_i| + sum_j |A_ij x_j|`. Constant rows
retain the absolute test. For a proposed unbounded direction it also
tests the homogeneous constraints before adding slack. With equilibration
enabled, mixed LPs and QPs can change row units by powers of two before
Ruiz equilibration. This applies at every problem size, including when
callbacks observe the iterations. The solver restores the original
solution units before checking the equations.

If a normalized certificate is too large for binary64, the solver can
report `NumericalError`. For example, the inequalities `f x <= 3 f / 8`
and `-x <= -1 / 2` require normalized multipliers `(8/f, 8)`. At
`f = 2^-1022`, the first entry overflows. For extreme row scales the
solver checks the unscaled multipliers before replacing the previous
iterate.

With iterative refinement enabled, the solver can also reduce equation
errors in original units after convergence. It can correct multipliers on
individual bounds, reconstruct them from consecutive slope constraints,
or reuse the last KKT factorization for a residual correction. If the
normwise and gap tests pass but the residual relative to the system
products is too large, it can first try one correction on a tentative
active set. It zeros the smaller of each equilibrated slack and multiplier
pair on a private copy. If the corrected point fails verification, the
interior-point method continues from its unmodified iterate.
When a nearly full step uses little centering, the solver can test
the endpoint of the Newton direction. If the endpoint misses an
equation check, it can reuse the same factorization to refine that
candidate before taking another iteration. When the slack and multiplier
products alone exceed the gap budget, the solver can first zero
the smaller entry of each equilibrated pair on the copy.
The stopping tolerances and the interior step fraction stay unchanged.
The solver keeps a verified solution unless the candidate passes the
original checks and meets `tol_feas` on each equation in absolute units.
The reported residuals and stopping criteria remain normalized. Absolute
accuracy depends on the scale of the problem and on the spacing of
representable numbers. Callbacks and verbose solves skip this step.

For mixed LPs and QPs with at most 64 variables and 128 constraints,
the solver can also factor a tentative active set. The dense system has
at most 128 rows. It first tries one correction with row pivoting.
If needed, it uses complete pivoting for further corrections. At a
singular solution it can move the free coordinates toward a basic
solution. For LPs it bisects the segment toward the basic solution
while the slack and multiplier signs permit it. This can reduce
rounding errors on large rows. If a sign fails, the next trial moves
back toward the interior point.
Optional regularization selects another candidate on the same face.
On an LP with accurate equations and a gap near the tolerance, the
candidate must also reduce the gap. All checks use the unregularized
problem. A failed attempt leaves the original iterate available.

Near convergence, a nearly full Newton step with negligible centering
can also supply a candidate at the end of the direction. The solver
checks this point on a copy, including the absolute equation tests.
When a large equality makes the extra homogeneous solve expensive, the
solver can hold the homogeneous scale fixed for a step after feasibility
passes. It rechecks eligibility at every iteration. Both shortcuts use
a gap within 100 times the requested tolerance to decide when to try.
Acceptance still requires the requested tolerance. Neither shortcut
changes the iteration trace seen by callbacks or verbose output.

## Conic presolve

Presolve can replace some nonlinear blocks with a single linear
inequality. A second-order cone with a constant tail bounds its head
below by the tail norm. The same holds
for power and generalized power cones with a constant tail and identical
affine head coordinates. An exponential cone with fixed first and second
coordinates gives a lower bound on its third coordinate.

A positive semidefinite constraint on `C - (a'x) I` reduces to
`a'x <= lambda_min(C)`. The coefficient rows must agree exactly on
the diagonal and vanish off the diagonal. Given the bound's multiplier
`t` and a unit eigenvector `u` for the smallest eigenvalue, the dual
matrix is `t uu'`. Other PSD blocks stay in the reduced problem.

When all nonlinear blocks reduce, the solver can solve the resulting
LP or QP directly. For a linear objective in one variable with only
upper and lower bounds, it can use the minimizing endpoint if both
the active equation and stationarity hold exactly. For a single
norm, power or exponential bound it can do this without building
a reduced sparse matrix. It restores the
original slack and dual blocks and checks the original optimality
conditions. For long fixed tails it can
skip forming the full `Ax` when every omitted row is constant or an
exact copy and both `Ax + s = b` and `s = b - Ax` hold exactly on the
retained rows. This shortcut requires at least eight allowed iterations
and is disabled for callbacks and verbose solves.

For large second-order and generalized power cones, presolve can rotate
constant tail coordinates onto one axis. Their Euclidean norm gives the
new coordinate. The solver preserves the head and all variable tail rows,
then expands both slack and dual vectors along the original direction.

For problems with at least 16 exponential cones and optional linear rows,
presolve looks for identical second and third affine coordinates. When
there is at most one distinct pair per four cones, it replaces each group
of `(u_i, v, w)` with one exponential cone `(t, v, w)` and the linear
bounds `t >= u_i`. This is exact because decreasing the first coordinate
preserves membership. Bound multipliers determine how to split each
group's dual vector. If the reduced solve stalls at `AlmostSolved` with
equilibration, it can retry once in the original units.

The solver checks the restored equations in the original coordinates.
It tests cone membership and the sum of absolute cone inner products
using both the returned slack and `b - Ax`. Each nonnegative component
counts separately. When PSD blocks are decomposed, the checks run again
after recombining shared entries. Disabling dual completion leaves a
partial PSD multiplier, so the full dual matrix test is omitted in that
mode. If a reduction fails its checks, the original problem can use the
remaining time and iterations.

On a stalled solve with more active cone faces than variables, up to
three Newton corrections can fit the boundary equations. For PSD
constraints a minimum eigenvector supplies the normal. Opposing
normals can have large multipliers that cancel in the stationarity
equations. A QR factorization separates the minimum-norm solution
from the part that leaves stationarity unchanged. The solver keeps
only as much of the latter as it needs for nonnegativity and checks
the new point against the original constraints and gap tolerance.

## Implementation

The homogeneous embedding and Mehrotra steps in src/solver.cpp adapt the
[Clarabel.rs default solver](https://github.com/oxfordcontrol/Clarabel.rs/tree/b6aa0421ec818a31c7f26ada8f6cef2558c768bf/src/solver/implementations/default)
to C++. Ruiz scaling is undone for termination and output. The QP path
pre-normalizes large equality rows when their magnitudes exceed the
combined row and column scaling range. For wide equality systems with
a diagonal Hessian, the solver can reuse column maxima while all row
infinity norms remain exactly one. It resumes the general Ruiz passes
as soon as a row norm could change. Conic blocks use a common row
scale to preserve cone membership. Large second-order and generalized
power blocks use low-rank sparse expansions. Sparse PSD blocks support
compact and separate linking equations and optional dual completion.
Clique ordering and merging heuristics can differ from upstream.
src/kkt.hpp implements a single-threaded QDLDL-style sparse LDLᵀ method
with Eigen CSC and AMD, signed static and dynamic regularization, and
refinement against the original KKT matrix. Each solve starts fresh.
For systems with at most 32 rows it tracks exact minimum degrees using
one bit mask per column. For mixed polyhedral problems with the default
safeguards it can use this ordering through 64 rows. Larger systems use
AMD or the structured orderings described below.
On SSE2 builds, the packed factorization processes consecutive dense
columns four at a time. It stops at intervening sparse dependencies and
keeps the subtraction order for every row and pivot.
Both target architectures use 32-bit sparse indices. Large problems must
fit the index range and process address space. The native backend accepts
`"auto"` or `"qdldl"` and runs on one thread. The optional Rust faer and
PARDISO backends are unavailable. The C++ implementation has its own ABI.
Numerical behavior and settings can differ from upstream.
The default static regularization constant is 1e-10. The refinement stop
ratio defaults to 1 to accept any improvement. The minimum step length
defaults to zero because tiny positive steps can precede recovery on
ill-conditioned problems. To use the corresponding Rust defaults, set
`static_regularization_constant` to 1e-8, `iterative_refinement_stop_ratio`
to 5 and `min_terminate_step_length` to 1e-4. When both regularization
modes are enabled and the shift is below 1e-8, the first factorization
caps each inequality shift at 1% of its slack-to-multiplier ratio. This
keeps the shift small as constraints become active. A nonfinite or
wrong-sign pivot triggers a retry with a full shift of 1e-8. Equality-only
systems and recovery attempts can use a further shift of 8√ε if that retry
also fails, where ε is double-precision machine epsilon. For
nonpolyhedral problems each diagonal gets the larger of 1e-8 and
16 times machine epsilon times its own magnitude. The shift stays
representable near a cone boundary without imposing that cone's scale
on unrelated rows. Refinement uses the original unshifted matrix.
When refinement is enabled, the solver tries one correction even if the initial residual is
small, subject to the iteration limit. Termination checks complementarity
as well as the objective gap. Infeasibility certificates must pass residual
checks in both equilibrated and original coordinates.

Clarabel.rs copyright 2022 University of Oxford Control Group.
See LICENSE.md for Apache 2.0 terms.

For QPs with inequalities, an additional feasibility check scales the errors
by the actual matrix products. This prevents a large unpenalized variable
from hiding a stationarity error. With equilibration enabled, stalled or
inaccurate solves can restart with row scaling only. If that pass also
stalls, the solver can include the right-hand side in the row norms and
damp the cost, keeping large forcing equations visible. All attempts
share the configured iteration and time limits. Callbacks and verbose
solves skip the extra pass. If the gap stalls with a small persistent
primal residual above the dual residual, recovery can start with the
stronger signed shift used by the KKT retry. The same shift can stabilize
a stalled embedding with κ greater than τ as it approaches an infeasibility
certificate.

On sparse QPs with many variable bounds, the solver can move single-entry
inequalities ahead of the other columns in the AMD ordering. A bound moves
only if it already precedes its variable, preserving the factor's fill
pattern. For systems with more than three entries per column on average
in the lower triangle, it must also precede every other neighbor of its
variable except independent bounds. This preserves the order of the
diagonal updates. The solver skips grouping above eight entries per column.
On quadratic problems with more inequalities than variables the
solver can also use the early predictor refinement rule after initialization.
Recovery uses the original AMD order and full refinement checks.

When a QP certificate meets the reduced tolerances, progress is measured
by the normalized ray residual. If progress stalls, the same scaling
retries can improve the certificate. The final retry limits steps to
95% of the distance to the boundary or the configured maximum, whichever
is smaller. The solver retains the reduced certificate unless a retry
verifies the same type of certificate at full accuracy. Short budgets,
callbacks and verbose solves skip these additional certificate retries.

For stalled QPs with inequalities and at most 128 variables and rows
combined, the solver can project a candidate certificate onto its
homogeneous equations. This uses pivoted LU and compensated residuals.
The solver checks the normalized vectors against the original data,
including the slack, before returning an infeasibility status. Callbacks
and verbose solves skip the projection.

On small conic problems with the same size limit, a stalled solve can
project a candidate primal infeasibility certificate. Each nonlinear
block of the projected ray must lie strictly inside the dual cone.
The solver checks both types of certificate again after normalization.
When a restart is possible, the first retry uses the original units.
A final retry limits steps to 80% of the distance to the cone boundary.
For an `AlmostSolved` iterate with both pivot safeguards and iterative
refinement enabled, it restores equilibration, uses a stronger signed
diagonal shift and limits steps to 70%. Refinement still uses the
unshifted equations and the stopping tolerances stay the same.
These attempts share the original iteration and time limits and are
disabled for callbacks and verbose solves.

For QPs, an inconsistent interval can be narrower than the feasibility
tolerance. Presolve looks for contradictory empty or proportional rows
among equalities and inequalities. It also checks each row against the
tightest simple bounds on its variables. For example, `x >= 0` and
`y <= 0` imply `x - 2y >= 0`. It ignores stored zeros. Row signatures and
rounded interval endpoints only identify candidates. The solver checks
multiplier signs, exact cancellation of the original coefficients and
normalization of the returned certificate.
With callbacks or verbose output it defers this check until after the
iteration trace and respects callback termination.

For a conflict implied by several variable bounds, the check leaves
roundoff-sized differences to the usual numerical tolerances. It requires
the gap divided by the row one-norm to exceed the minimum of binary64
epsilon, `tol_feas` and `tol_infeas_abs`. Setting `tol_infeas_abs = 0`
removes this margin. If an exactly cancelling, normalized certificate
cannot be represented, the ordinary solver still runs.

With at most 64 variables and constraints combined, the solver can
also find a contradiction involving three rows. For example, `x <= y`,
`y <= z` and `z <= x - d` are inconsistent for positive `d`. At a proposed
solution the search focuses on equalities and inequalities with small
slacks. The separating gap must exceed half the sum of the weighted
row one-norms times the same resolution used for variable bounds.
The solver verifies cancellation and normalization on the input rows.
This limited search cannot identify every inconsistent system within
the feasibility tolerance.

For equality QPs, presolve also checks for linear cost on a variable
absent from both matrices. During the solve, the solver checks individual
equality and stationarity residuals against the
looser of the two feasibility tolerances plus roundoff during the interior-point
solve, in addition to the normwise tests.

When the initial sparse factorization fails or its solution misses the
accuracy checks, presolve can try pivoted sparse LU on an augmented
equality system. The coupling is machine epsilon times the root mean square
of the KKT entries. This selects a small solution in nearly null directions
without changing the QDLDL settings. If the coupling suppresses a small
independent direction, the solver can also try pivoted LU on the original
system. Recovery requires at most 2,048 variables and equations combined
and at most 16 stored KKT entries per row on average. It checks each original equation and cost component to
absolute feasibility tolerance plus roundoff, then verifies the original
residuals and objective gap. On success `linsolver.name` is `"sparse_lu"`.
If both sparse attempts fail and there are at most 128 variables and
equations combined, the solver can look for certificates in a dense
null space. It checks the unnormalized identities for exact products and
sums and verifies the returned ray on the original sparse matrices.
Callbacks and verbose solves stay on the ordinary iteration path.

## Portability and public benchmarks

GitHub Actions builds the native and reference suites on Linux, Windows
(MSVC and ClangCL) and macOS. Use `-T ClangCL` to select ClangCL with
the Visual Studio generator. ClangCL is recommended for performance on
Windows, especially for Win32. Linux and Windows run the
[Maros–Mészáros regression cases](benchmarks/README.md). All platforms check
individual primal and stationarity equations and independent objective
bounds on 40 QPs. Linux x64 also checks the original QBEACONF and BOYD2
inputs against converged reference solutions. For BOYD2, the reference
normalizes the equality rows to avoid hitting its iteration limit.
The same jobs run 318 additional conic problems, including large
second-order and generalized power cones. They check both solvers'
primal, dual and slack vectors and report timings by cone family.
The regression workflow also checks 2,999 singular QPs with known optima
and 2,011 nearly dependent equality systems. It independently checks both
solvers against the original data, including each scaled constraint
equation with its returned slack and each stationarity error at 1e-8.
For the nearly dependent systems, it also checks the variables fixed by
the perturbed equations at 1e-8. Another [428 LPs and QPs](benchmarks/README.md#singular-qp-tests)
use exact rational checks on the returned floating-point vectors.
Run `python benchmarks/singular.py build/reference_driver` to repeat it.
The reference builds also run [70,013 conic stress cases](benchmarks/README.md#conic-stress-tests),
[23,280 equality stress cases](benchmarks/README.md#equality-stress-tests)
and [116,433 mixed LPs and QPs](benchmarks/README.md#mixed-qp-stress-tests)
with known optima or verifiable infeasibility certificates.
The full 138-problem comparison is available through a manual workflow run.
Windows and Linux jobs also publish repeated timing measurements against
single-threaded Rust QDLDL. Both 32-bit and 64-bit C++ programs run as
separate processes alongside the official 64-bit Python wheel.
The 32-bit jobs also [compare 317 problems with a 32-bit build of the
official Rust crate](benchmarks/README.md#comparing-two-32-bit-solvers).
The [Native QP audit](benchmarks/README.md#native-qp-audit) checks all 138
problems against matching 32-bit and 64-bit Rust executables on Linux and
Windows. These native comparisons require a Rust toolchain.

The [native performance comparison](benchmarks/README.md#comparing-two-native-builds)
also measures changes against the base of each solver PR on the same
runner. The constant and predictor right-hand sides share a traversal
of the sparse factors, with independent refinement decisions for each.
This uses four extra doubles per expanded KKT row. Exponential and power
cones reuse fixed-size workspaces. Consecutive blocks share derivatives
only while the cone parameters and both iterates agree exactly. Sharing
a correction also requires identical directions. For PSD blocks the solver uses
specialized kernels at orders one through three. It first tests a
conservatively shifted trial matrix by Cholesky factorization and falls
back to the generalized eigenvalue calculation near a step boundary.
