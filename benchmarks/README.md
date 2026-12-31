# Maros–Mészáros benchmark

The public [Maros–Mészáros collection](https://github.com/qpsolvers/maros_meszaros_qpbenchmark/tree/afa738d9a66aca7f5ae223034c72f2e9c6866aff/data)
contains 138 convex QPs. On each PR and push to main, GitHub Actions
checks 40 difficult QPs on all reference builds. Linux and Windows also
run a 14-case smoke test on both 32-bit and 64-bit builds.
Running **Compare with official Clarabel** manually
from the Actions tab also benchmarks all 138 on 64-bit Linux. Download the
corresponding `maros-meszaros-<os>-<bits>` artifact for per-problem results.

## Native QP audit

Run **Native QP audit** from the Actions tab to compare all 138 problems
on 32-bit and 64-bit Linux (GCC) and Windows (MSVC). The workflow also
runs on pull requests that change the audit or the Rust adapter. Download
`native-qp-<os>-<bits>` for solver statuses, sample counts, median times, objectives
and accuracy measurements. Each job prints the processor model. Hosted
runner models can differ between jobs.

Each job builds the official Rust 0.11.1 crate and the C++ driver for
the same architecture. Both executables report their pointer width
before solving. They use single-threaded QDLDL with their respective
numerical defaults. The Python process sends the same data and checks
the returned primal, dual and slack vectors. It runs outside both timers.

For every Solved result, the audit checks the original constraints and
stationarity equations one at a time with the scaling in `kkt_errors`.
It requires zero equality slacks and nonnegative inequality slacks. It
checks the scaled equation `Ax + s = b` and complementarity with the
returned slack as well as with the slack implied by the primal point.
It also checks multiplier signs, both weighted residuals, the primal–dual gap,
and the reported objective against the value recomputed from the upper
triangle of P. The tolerance for scaled errors and reported residuals
is 1e-8. Each C++ result must pass all checks. The `rust_checked` column
records how the reference fares under the same independent checks.

The warmup and every measured solve must reproduce the same status.
For a Solved result, the statistics other than time and every entry of
the solution vectors must also agree. After timing, the audit converts
the binary64 data and solution vectors to integers over a common power
of two. It forms the costs, equations, weighted products and scales
exactly before rounding each error ratio for reporting. This matters
when large terms of opposite signs nearly cancel. For example, an
upper triangular evaluation of `(x + y)^2 / 2 - x - y` at
`x = 2^40, y = 1 - x` can lose the entire cost of -1/2.

The audit also evaluates three maxima in the original units of the
input. It measures the largest equality error or inequality violation
(`absolute_feasibility`), the largest entry in
absolute value of `Px + q + A'z` (`absolute_stationarity`) and of
`Ax + s - b` (`absolute_slack_equation`). The same integer arithmetic avoids
dependence on the host's `long double` precision.
The `cpp_absolute_checked` and `rust_absolute_checked` columns require the
scaled checks and all three absolute maxima at or below 1e-8. The audit
requires C++ to pass both sets of checks on the pinned QPs. These
columns are separate from the criteria for comparing timings.

The same integer calculation also checks for small constraints obscured
by the floor at one in a scaled residual. For nonconstant rows let
`d_i = max(max_j |A_ij|, |b_i| + sum_j |A_ij x_j|)`. For `d_i < 1`,
`small_row_violation` reports the maximum equality error or positive
inequality violation divided by `d_i`, before adding any slack. The
maximum defaults to zero if there are no such rows. The C++ limit is
1e-8. This additional check leaves both timing subsets unchanged.

A timing ratio requires a verified C++ result, a Solved Rust result with
both reported residuals at most 1e-8, and objectives within 1e-6 times
the larger of one and the absolute Rust objective. The summary also gives
a median for the subset passing all independent checks in both solvers
(`verified_match`).
The CSV retains the individual times for excluded problems.

Each measurement times a new solver from construction through solution.
The audit checks and discards a warmup pair. The slower warmup time
determines the number of measured pairs. Below 1, 15, 100, 500 and 1,000 ms
it measures 40, 32, 16, 12 and 8 pairs respectively. Longer problems get
four pairs. Each solver runs first equally often. The CSV gives the
number of pairs (`samples`), the first solver in the first measured pair
(`first`) and each median. The space-separated `cpp_samples_seconds` and
`rust_samples_seconds` columns preserve every measured pair in order.

For matches with at least 12 measured pairs, `ratio_low` and `ratio_high`
give a descriptive 95% bootstrap interval for the ratio of medians.
Each of 2,048 resamples draws whole two-pair cycles with replacement,
keeping both execution orders and the two solvers together. The calculation
runs outside the timers with a fixed seed. An interval containing one
means these timings do not clearly distinguish the builds. This measures
variation within a job. It cannot account for changes of host or compiler.
Shorter runs and excluded comparisons leave these fields empty.

To run locally with a 64-bit Linux build, use the reference dependencies
and the pinned problem data below. The existing Rust adapter keeps its
original binary name for both targets.

```sh
cargo build --manifest-path benchmarks/rust32/Cargo.toml --target-dir build-rust --release
python benchmarks/native_qp.py build/benchmark_driver build-rust/release/clarabel-reference32 \
  ../maros-data/data --bits 64
```

Append `--cases QISRAEL QPILOTNO --repeats 24` to use a fixed number of
measured pairs on a subset.

## Reproduce locally

Use the reference test dependencies from the project README. From the
repository root, run the following in a Unix shell.

```sh
git clone https://github.com/qpsolvers/maros_meszaros_qpbenchmark.git ../maros-data
git -C ../maros-data checkout afa738d9a66aca7f5ae223034c72f2e9c6866aff
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCLARABEL_REFERENCE_TESTS=ON
cmake --build build --config Release --target benchmark_driver
python benchmarks/maros.py build/benchmark_driver ../maros-data/data --smoke --output smoke.csv
python benchmarks/maros.py build/benchmark_driver ../maros-data/data
```

With a Visual Studio build, use `build/Release/benchmark_driver.exe`.
The 14-case smoke test fails on any mismatch. The full run reports all
outcomes in `maros.csv`, including timeouts and numerical failures. It exits
successfully on completion even if some cases disagree. A process crash or
invalid input fails either run.

## Interpreting the results

- Both solvers receive the same upper-triangular Hessian and sparse rows.
  The driver splits finite bounds into equalities and one-sided inequalities,
  including variable bounds. Both objectives omit the constant offset.
- A strict match requires two Solved statuses, all four reported residuals
  at most 1e-8 and primal objectives within `1e-6 * max(1, abs(rust))`.
  A mismatch can reflect a problem in either solver. The comparison does
  not establish an independent optimum.
- Both use one thread and sparse LDLᵀ. The Rust reference uses Clarabel
  0.11.1 with QDLDL. The C++ driver times solver construction through
  solution retrieval. Rust reports its internal setup and solve time through
  its Python binding. Parsing, process startup, and binding conversions are
  excluded. Single observations are sensitive to runner load.
- For `maros.py`, `--timeout SECONDS` defaults to 120. It limits the native subprocess
  (including input transfer and parsing) and sets the Rust solver's internal
  time limit, which can be exceeded during an iteration. Timed-out runs
  are excluded from the median time ratio.

## Repeated timing comparison

Use a Release build on a quiet machine. The following commands time the
14 smoke problems and a larger sample separately.

```sh
python benchmarks/timing.py build/benchmark_driver ../maros-data/data --output timing.csv
python benchmarks/timing.py build/benchmark_driver ../maros-data/data --cases AUG2D AUG2DQP CONT-050 CVXQP2_M DTOC3 HUES-MOD LISWET3 QPILOTNO QSHIP04L STADAT2 --output larger.csv
```

Each problem uses one discarded warmup pair and seven measured pairs
(change with `--repeats`). Execution order alternates. For each problem both
processes stay open across repetitions, keeping their allocators warm. Each
run constructs a fresh solver using that implementation's default numerical settings and
must pass the same numerical checks as the smoke suite. The CSV gives the
median time for each solver per problem and the ratio of those medians. A
ratio below 1 means the C++ run was faster. In this script `--timeout` sets
the internal time limit for each solver. The summary gives each problem
equal weight. CI reports timings without a hard time threshold because
contention can change results, especially on shared runners. In 32-bit C++
jobs the reference still uses the 64-bit Python wheel.

## Independent checks

Each Linux, Windows and macOS build checks the native solution against
independent bounds on 40 problems, including 20 mixed QPs where the
global residuals once hid local errors, and all 15 disagreements observed
in a default QDLDL run against Rust 0.11.1. The Linux x64 job also runs
the reference diagnostics. Run the same checks from the repository root.

```sh
python benchmarks/optimality.py build/benchmark_driver ../maros-data/data --reference --output bounds.csv
```

The script requires a native Solved result, reported residuals at most
1e-8 and agreement among the objective and both bounds within
`1e-8 * max(1, abs(upper))`. It also reconstructs the KKT conditions
from the returned vectors and the original data. It requires nonnegative
inequality multipliers and checks the following errors against 1e-8.

- Divide each constraint violation by the corresponding entry of
  `|A||x| + |b|` and each stationarity error by the corresponding entry
  of `|P||x| + |q| + |Aᵀ||z|`. Floor each denominator at one.
- Check the absolute objective gap and sum of absolute inequality
  complementarity products, each divided by `max(1, abs(objective))`.
- Use the same denominator for `abs(xᵀ(Px + q + Aᵀz))` and
  `abs(zᵀ(Ax - b))`. Check the two terms separately to catch cancellation
  in the gap.

The optional reference columns retain the default Rust result. For a
primal infeasibility claim, check the sign conditions and report
`||Aᵀz||₂ / (−bᵀz)` for the ray. A failed solve can return an infeasible
iterate or an undefined objective. If the default result misses the usual
comparison criteria, separate diagnostic columns report a Rust retry as
described below. These retries never enter timing or default match counts.

- For BOYD1 and BOYD2, dualize only the equalities. For BOYD1 the
  remaining problem separates into scalar quadratics with a lower
  bound. For BOYD2 minimize each linear term at an endpoint of the
  common interval, then minimize the two remaining quadratics over
  the two endpoints independently. To obtain an upper bound, correct
  the equations by a small least-squares solve and check the bounds.
- For QBORE3D, QSHARE1B and QSIERRA, use SciPy HiGHS to minimize
  the objective's affine tangent over the original constraints. Verify
  the signs and stationarity of the LP multipliers and the dual value.
  If cancellation leaves a rounding error in one LP equation, a
  zero-RHS singleton multiplier can absorb it without changing the LP
  objective. Recheck all LP equations at the same absolute tolerance.
  Convexity makes this a lower bound even with a singular Hessian.
  The upper bound uses the checked feasible point from C++.
- For the 20 componentwise regression cases listed in `COMPONENT_CASES`,
  use the same tangent LP for a lower bound. To obtain an upper bound,
  solve a second LP that finds the smallest scaled change to the primal
  point needed to satisfy every original constraint. Check that point's
  feasibility and evaluate its quadratic objective. The KKT checks always
  use the unmodified solver output.
- For UBH1, solve the equality-only saddle system by sparse LU and verify
  that all omitted inequalities hold at the minimizer.
- For POWELL20, the cyclic difference inequalities sum to zero, so all
  must hold with equality. The minimum-norm solution is the centered
  sequence of cumulative differences.
- For LISWET1–12 and YAO, take the lower convex hull of the returned
  samples and check feasibility after interpolation. Its objective is
  an upper bound. Since the Hessian is the identity, a dual lower bound
  is `-0.5 * ||q + Aᵀz||² - bᵀz` for any cone-feasible multiplier vector.

These are floating-point checks. In the stored binary64 data, QPILOTNO
fixes five variables to zero and sets a linear combination of them to
−2⁻⁵². QBORE3D sets a positive combination of four nonnegative variables
to −2⁻⁵⁰. Both discrepancies are less than one binary64 epsilon after
division by the row one-norm. The default tests assess feasibility to
the stated numerical tolerances.

The script reports the objective and bounds for each problem. To rerun
selected cases with the default Rust
settings and a larger time budget, use the following command.

```sh
python benchmarks/maros.py build/benchmark_driver ../maros-data/data --cases BOYD2 CONT-300 CVXQP1_L CVXQP2_L CVXQP3_L --timeout 120 --output extended.csv
```

## Sensitivity experiments

With the original inputs and defaults on Linux x64, C++ solved the 15
cases below. The independent checks gave scaled errors below 1e-8.
The following commands reproduce separate comparisons with converged
Rust results. They use the original C++ numerical settings.

```sh
python benchmarks/maros.py build/benchmark_driver ../maros-data/data --cases BOYD1 BOYD2 --normalize-equalities --output normalized.csv
python benchmarks/maros.py build/benchmark_driver ../maros-data/data --cases UBH1 QBORE3D QSHARE1B QSIERRA POWELL20 --reference-shift 1e-10 --output tighter.csv
python benchmarks/maros.py build/benchmark_driver ../maros-data/data --cases YAO LISWET1 LISWET7 LISWET8 LISWET9 LISWET10 LISWET11 LISWET12 --reference-shift 1e-14 --output smaller-shift.csv
```

- BOYD1 and BOYD2 returned AlmostSolved and MaxIterations in Rust.
  Normalizing nonzero equality rows and right-hand sides by each row's
  maximum absolute coefficient preserves the feasible set. This option
  transforms both solvers' inputs in `maros.py`. In `optimality.py` only
  the diagnostic Rust solve uses normalized rows.
- Rust returned AlmostSolved on YAO, seven LISWET problems and QSIERRA.
  POWELL20 was reported primal infeasible despite the feasible sequence
  above. Its normalized ray residual was 3.10e-6. For these and the
  three cost disagreements, a smaller Rust
  static shift with tighter tolerances recovered agreement in this run.
  The diagnostic changes only the reference shift, feasibility and gap
  tolerances (1e-10), and κ/τ tolerance (1e-12). Smaller shifts can
  reduce stability on other problems.
- Rust reported Solved on UBH1, QBORE3D and QSHARE1B with objectives
  outside the comparison threshold. A small gap can result when
  `zᵀ(b − Ax)` and `xᵀ(Px + q + Aᵀz)` cancel, as on QBORE3D and
  QSHARE1B. An independent objective check also catches errors on
  poorly conditioned problems such as UBH1.

For a QP with inequalities, the native solver checks individual rows and
columns before accepting convergence. It can correct stationarity by
adjusting nonnegative multipliers on single-variable bounds. It keeps
a correction only if every column passes, the normalized dual residual
improves, the dual objective and both gaps do not worsen, and
complementarity stays within tolerance. Otherwise the solver continues
within its existing budgets. It also checks the restored equations after
presolve.

In the early iterations of mixed QPs, the two predictor right-hand sides
can use the direct factor solve when the static shift is within the
feasibility tolerance. A pivot replacement or factorization retry restores
refinement. The corrector right-hand side retains iterative refinement.
Once the solver switches from its early normwise criterion to the strict
right-hand-side test, the predictor also uses iterative refinement.

The reference CTest also constructs 100 seeded rank-deficient QPs with
rescaled rows and narrow or zero-width intervals, and 100 exponential
problems with active constraints. Each generator starts from a known
complementary primal and dual pair and chooses the linear cost and
right-hand side to enforce stationarity and feasibility. It checks both
solvers against the resulting optimum.

## Conic benchmarks

Run `python benchmarks/conic.py build/reference_driver --output conic.csv`
to compare 36 analytic optima and 282 seeded strictly feasible problems
against single-threaded Rust QDLDL. The reference driver is built with
`CLARABEL_REFERENCE_TESTS=ON`. On Visual Studio use
`build/Release/reference_driver.exe`. Every native solve must reach
the requested tolerance. For the analytic cases the driver also checks
the known objective. It times these cases and 36 additional problems
with shared decision variables and 1, 4, 12 or 24 blocks of different
exponential, power or PSD constraints. Six more timed problems model
four upper envelopes of exponentials with 100, 500 or 1000 scenarios
and two quadratic penalty weights per size. Each scenario couples up
to two of eight shared coefficients to a group epigraph. Both solvers
must reach Solved on these cases. Timings include setup and solve
with one warmup and seven paired repetitions. The CSV records all status
differences. When Rust reports Solved, each pair must match the QP
cost and residual thresholds.
The timing summaries only use strict matches.

For all 318 cases the script independently checks the vectors returned
by both solvers on every successful solve, including the warmup. It
checks cone membership, normwise residuals, each scaled primal and
stationarity equation, the objective and the gap at 1e-8. Both the
returned and implied slack must lie in the primal cone. The sum of
absolute inner products with the dual vector, one per cone block,
must pass the same scaled tolerance for each slack. The independent
objective check uses the known analytic optimum or a dual bound found
by minimizing the Lagrangian with a dense solve. Every C++ solution
must pass. The CSV distinguishes comparison of the two reported
results (`strict_match`) from independent verification of both
solutions (`verified_match`).

The Rust 0.11.1
generalized-power solver can panic on a positive-margin assertion. The
script records this specific failure as `ReferencePanic` and prints the
problem name. That row cannot count as a strict match or enter timing
ratios. All native checks still apply, and other exceptions fail the job.

## Conic stress tests

Run `python benchmarks/cone_stress.py build/reference_driver` to check
10,000 cases each for second-order, exponential, power, generalized power,
PSD and two mixed families. The first mixed family includes second-order,
exponential and power blocks. The other combines generalized power and
PSD blocks with one of those three cones. Thirteen additional regression
cases check normalization, objective accuracy and recovery near singular faces.

Use `--count` to vary the number of seeds per family. A larger run retains
all earlier cases. The regression seeds run once even when they fall
within the requested range. The CSV records each solver's status,
iteration count and first failed check. The same generalized power
assertion described above is recorded as `ReferencePanic` here too.

The generator uses small binary fractions to construct exact witnesses.
One third of the cases have complementary primal and dual points with a
known optimum. The others have either a separating dual vector or a feasible
point and a direction of unbounded descent. Curvature ranges from zero to
Gram matrices of different ranks.

Each solver is checked independently. A solution must have the expected
full status and pass the [conic vector checks](#conic-benchmarks) at 1e-8.
These include each scaled equation, cone membership and the sum of absolute
cone products with both the returned slack and the slack computed as
`b - Ax`. Each reported and recomputed objective must agree with the known
optimum to 1e-8 relative to the larger of one and the absolute optimum. Certificates
must satisfy the appropriate cone, unit normalization and homogeneous
equations to 1e-8. Rust certificates are rescaled before comparison.
Every native failure fails the job. A Rust failure is recorded separately.

## Comparing two native builds

The **Compare native builds** workflow checks out the base and candidate
on the same runner and builds both with the same compiler and target.
It runs on solver-related pull requests and accepts a base revision when
launched manually. Both revisions need the streaming drivers introduced
by PR 2. For a local comparison, configure both checkouts in Release mode
with `CLARABEL_REFERENCE_TESTS=ON` and build `benchmark_driver` and
`reference_driver`. Pass the two directories containing the executables.

```sh
python benchmarks/compare_builds.py ../baseline/build build ../maros-data/data
```

The comparison uses 38 public QPs and all 78 timed cone problems.
Persistent processes construct fresh solvers each time. Two warmup pairs
are discarded. The measured pairs alternate execution order. By default
the comparison uses 192 pairs on analytic cone problems with at most
64 constraint rows and 12 on other cases. Pass `--repeats` to set a fixed
even count. The CSV preserves every pair and uses the same resampling
interval as the native QP audit. Every candidate must
return Solved. The base must also return Solved to enter the timing
comparison. A generated problem where only the base returns AlmostSolved
is recorded with an empty ratio. Both builds must still meet the residual
threshold of 1e-8 and the objective and gap checks. Objectives
must agree with the base within the same 1e-6 scaled threshold as the
reference suite. For analytic cases the script also checks both objectives
and x against the known optimum. It checks the primal–dual gap on the
42 timed generated problems. The CSV includes iteration counts, the largest
residual and the maximum scaled objective change for each problem.

The reported ratios divide the median candidate time by the median base
time. A value below one indicates improvement. Short solves and shared
hardware can make differences of a few percent noisy. The separate
**Compare with official Clarabel** workflow measures C++ against Rust.

For Win32 MSVC, the paired job also runs both C++ versions and the
official 32-bit Rust adapter on the same host. The three drivers solve
the 14 smoke problems, 10 additional small QPs with inequalities,
QFORPLAN, GOULDQP3, QSHIP04S, QSHARE2B and PRIMAL2 through PRIMAL4
in all six execution orders. QSHIP04S and QSHARE2B exercise refinement
at the endpoint of a Newton step. The four PRIMAL cases also exercise
its complementarity check. After one warmup cycle, the script records
five cycles (30 observations per solver per QP) in
`qp32.csv`. Every solve must return Solved with both residuals at most
1e-8 and satisfy the same scaled objective check against Rust. The log
indicates whether the two C++ versions returned exactly the same status,
cost, residuals and iteration count across all recorded trials.

On pull requests the Win32 job also measures QPILOTNO, QPCBOEI1,
Q25FV47, QSCORPIO, QGFRDXPN and QGROW15. These cases exercise a mix
of long and short sparse columns. The job discards one warmup cycle
and records two full cycles (12 solves per implementation) in
`sparse-qp32.csv`. The same accuracy checks apply. The runner model
is recorded in the job log and can vary across runs.

To repeat on just the two QPs with especially short factor columns,
build the Rust adapter as below and run the following from the source root.

```sh
python benchmarks/compare_qp32.py ../baseline/build/Release/benchmark_driver.exe \
  build/Release/benchmark_driver.exe \
  build-rust/i686-pc-windows-msvc/release/clarabel-reference32.exe \
  ../maros-data/data --cases QRECIPE QSC205
```

## Comparing two 32-bit solvers

The 32-bit Linux and Windows jobs also build the official Clarabel 0.11.1
crate for the C++ target architecture. Only the benchmark adapter uses
Cargo. A 64-bit Python process streams the same inputs to both 32-bit
executables. Each driver measures construction and solving internally,
with parsing, process startup and serialization outside the timers.
Both drivers run single-threaded QDLDL and report their pointer widths.
Each timed case has one warmup and eight measured pairs, alternating
which solver runs first.

The CSV files named `native32*.csv` cover 14 public QPs and 303 conic
problems. The 14 QPs, 14 SOCs, 21 exponential and 15 power cone
problems require both solvers to return Solved, residuals at most 1e-8
and a scaled objective difference at most 1e-6. The remaining cases
are 13 timed generalized power problems and 240 untimed problems
with SOCs or generalized power cones. These may have a non-Solved Rust
result, which excludes them from timings. As in the wheel comparison,
the known generalized power assertion in Rust 0.11.1 is recorded as
`ReferencePanic`. Other panics fail the run. The same [QP](#native-qp-audit)
and [conic](#conic-benchmarks) vector checks apply to every pair.
The Python wheel comparison also covers the 15 PSD problems, which
require BLAS and LAPACK in Rust.

To reproduce on Linux with a 32-bit C++ build in `build`, run

```sh
rustup target add i686-unknown-linux-gnu
cargo build --manifest-path benchmarks/rust32/Cargo.toml --target-dir build-rust \
  --release --target i686-unknown-linux-gnu
python benchmarks/native32.py build-rust/i686-unknown-linux-gnu/release/clarabel-reference32 \
  build/benchmark_driver build/reference_driver ../maros-data/data native32.csv --compiler GCC
```

On Windows use the Rust target `i686-pc-windows-msvc`, the corresponding
`.exe` paths and the Visual Studio `Release` directory for both C++ drivers.

## Singular QP tests

Build with `CLARABEL_REFERENCE_TESTS=ON` and install the Python dependencies
used for the reference comparisons.

```sh
python benchmarks/singular.py build/reference_driver --output singular.csv
```

The script checks 2,999 QPs with known optima, 2,011 nearly dependent
equality systems and 428 LPs and QPs with varying rank and row scaling.
The last group uses the first 100 MT19937 seeds and 328 additional
regressions and controls. Each instance has a zero or Gram Hessian
and a known complementary primal and dual pair. All generated values,
including the optimal cost, have exact binary64 representations.

For these 428 cases the verifier converts inputs and solutions to
rational numbers before computing errors. It requires `Solved`, correct
slack and multiplier signs, both reported residuals at most 1e-8 and
each original scaled equation within 1e-8. It checks the optimal cost,
both reported costs, the gap, the individual terms of
`x' (Px + q + A'z) - z' (Ax - b)` and the sum of absolute complementarity
products against `1e-8 * max(1, abs(optimum))`. The complementarity test
uses both the returned slack and the slack computed from `b - A*x` on
inequalities. This catches small constraint errors amplified by large
multipliers. The CSV records each solver's results separately.

## Equality stress tests

Build with `CLARABEL_REFERENCE_TESTS=ON` as above. No external problem data
is needed for this test.

```sh
cmake --build build --config Release --target equality_stress
ctest --test-dir build -C Release -R equality_stress --output-on-failure
```

Ten deterministic suites exercise sparse chains with diagonal, potentially
singular Hessians. Suites 0–2 vary curvature and coefficient scales. Suites
3–6 add singleton equations at different positions and vary the strength
of the control variables. Suites 7–9 use shorter chains with weak controls,
including zero linear cost. Settings include the defaults, tiny or disabled
regularization, and disabled equilibration or iterative refinement.
Failures identify the suite, settings mode and MT19937 seed.

The 17,436 feasible cases start from a constructed primal and dual pair.
They require `Solved`, both residuals at most 1e-8, and both objectives
within 1e-6 of the constructed optimum relative to the larger of one and
its magnitude. Another 4,548 cases contradict a duplicate row and 756
introduce a free linear direction. They require the correct infeasibility
status, undefined objectives and finite rays. The test verifies the ray
equations and normalization directly on the original data to 1e-8.

A further 540 cases combine two columns or three rows with a unit
discrepancy at scales from 1e9 to 1e13. They check normalized certificates
at default settings and with one or both regularization mechanisms
disabled. When both primal and dual certificates exist, either one must
satisfy its original equations.

## Mixed QP stress tests

With `CLARABEL_REFERENCE_TESTS=ON`, run the same 116,433 problems as
the reference CI jobs on any supported platform.

```sh
cmake --build build --config Release --target mixed_stress
ctest --test-dir build -C Release -R mixed_stress --output-on-failure
```

Each MT19937 seed from 0 through 99,999 selects a problem with 3 to 16
variables. The generator uses integer draws and powers of two to preserve
the witnesses exactly. It rescales rows by up to 512 in either direction.
The seed modulo four selects one of four equally sized groups.

- Groups 0 and 1 construct complementary feasible points and multipliers,
  then set the linear cost for stationarity. Group 0 uses zero curvature
  and group 1 uses a Gram matrix that can be singular.
- Group 2 contradicts a nonnegative combination of two rows by one unit
  before scaling. The dual remains feasible.
- Group 3 constructs a feasible point and a zero-curvature direction
  that satisfies all homogeneous constraints and decreases cost.

The sparse suite repeats these four constructions on larger problems
with 96 to 140 variables, lower bounds, short bands of coupled rows
and optionally equalities. These problems exceed the size limit for
dense certificate projection. A larger suite uses the same construction
with 180 to 260 variables. CI runs sparse seeds 0 through 2,047 plus
five additional sparse cases and three larger cases.

For longer sweeps, run `build/mixed_stress --sparse 200000` or
`build/mixed_stress --large-sparse 16384`. The count selects consecutive
seeds starting at zero. The sparse suite also includes seeds 27,811,
52,578, 62,759, 74,543 and 198,919 if outside the selected range. Both
suites include large seeds 1,703, 3,019 and 10,114 exactly once.

The parallel-row suite adds 2,048 problems with a positive diagonal
Hessian. Before scaling, two inequalities define an interval with a
width from 2⁻³⁸ to 2⁻⁸ on odd seeds. On even seeds the lower bound
exceeds the upper by the same range of amounts. The last inequality
also gets an odd scale factor from 1 through 15. This includes conflicts
smaller than the default feasibility tolerance. Run
`build/mixed_stress --parallel-rows 500000` for a longer sweep.

Another 2,048 cases check a row against bounds on two or more variables.
On even seeds the row excludes the entire box by 2⁻³⁸ to 2⁻⁸ before
scaling. On odd seeds the witness satisfies every constraint. The suite
includes equalities in both orientations and multiplies rows by powers
of two and odd factors from 1 through 7. Run
`build/mixed_stress --bound-combinations 500000` for a longer sweep.

Another 2,048 cases combine two constraints with positive integer
weights and impose the opposite inequality. The last row allows or
excludes the known point by 2⁻³⁸ to 2⁻⁸ before scaling. Its row scale
includes an odd multiplier from 1 through 15. Run
`build/mixed_stress --row-triples 500000` for a longer sweep.

Each case requires the full expected status. For optima the test checks
the returned slack and multiplier signs, residuals and individual scaled
equations at 1e-8. Cost error, gap and complementarity are checked against
1e-6 times the larger of one and the magnitude of the known optimum.
For either type of infeasibility the test verifies the returned normalized
ray on the original matrices at 1e-8 and requires both objectives to be NaN.
Failures print the seed and the numeric solver status.

The scaled suite adds 4,096 consecutive seeds and 28 regression cases.
The six families include diagonal and coupled Gram matrices, rank
deficiency, simple bounds and general inequalities. Row multipliers range
from 2⁻²⁷ to 2²⁷. Known primal and dual points satisfy the equations
exactly before solution. This suite checks the original objective, gap
and complementarity at a relative tolerance of 1e-8 with a unit floor.
It also checks feasibility, slack and stationarity in absolute units at
1e-8. Compensated sums with product remainders preserve errors below one
ulp of a large right-hand side. For very small rows it checks feasibility
relative to the row scale as in the native QP audit.
Run `build/mixed_stress --scaled 1200000` for a longer sweep.

The linear variant uses the same rows, slack and multiplier witnesses.
It sets the Hessian to zero and reconstructs the linear cost from
stationarity. Each optimum can have many valid representatives. The
checks compare objective values and the original equations, with the
same accuracy requirements as the quadratic cases. CTest runs 4,096
consecutive LPs and 13 more regression cases. For the extended sweep
run `build/mixed_stress --scaled-lp 1200000`.
