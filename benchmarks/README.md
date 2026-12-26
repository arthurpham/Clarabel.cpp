# Maros–Mészáros benchmark

The public [Maros–Mészáros collection](https://github.com/qpsolvers/maros_meszaros_qpbenchmark/tree/afa738d9a66aca7f5ae223034c72f2e9c6866aff/data)
contains 138 convex QPs. GitHub Actions checks ten of them on Linux and
Windows for both 32-bit and 64-bit C++ builds on each PR and push to main.
Running **Compare with official Clarabel** manually
from the Actions tab also benchmarks all 138 on 64-bit Linux. Download the
corresponding `maros-meszaros-<os>-<bits>` artifact for per-problem results.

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
The ten-case smoke test fails on any mismatch. The full run reports all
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
ten smoke problems and a larger sample separately.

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

Run `python benchmarks/optimality.py build/benchmark_driver ../maros-data/data`
to reproduce the additional Linux CI checks. They are separate from the
default-tolerance Rust comparison and leave its match criteria unchanged.

- For UBH1, solve the equality-only saddle system by sparse LU and verify
  that all omitted inequalities hold at the minimizer.
- For POWELL20, the cyclic difference inequalities sum to zero, so all
  must hold with equality. The minimum-norm solution is the centered
  sequence of cumulative differences.
- For LISWET1–12 and YAO, take the lower convex hull of the returned
  samples and check feasibility after interpolation. Its objective is
  an upper bound. Since the Hessian is the identity, a dual lower bound
  is `-0.5 * ||q + Aᵀz||² - bᵀz` for any cone-feasible multiplier vector.
  Check that both bounds and the reported objective agree to 1e-6
  relative to the larger of one and the absolute feasible objective.

These are floating-point checks. The script reports the objective and
bounds for each problem. To rerun selected cases with the default Rust
settings and a larger time budget, use the following command.

```sh
python benchmarks/maros.py build/benchmark_driver ../maros-data/data --cases BOYD2 CONT-300 CVXQP1_L CVXQP2_L CVXQP3_L --timeout 120 --output extended.csv
```

## Sensitivity experiments

The following commands diagnose differences in scaling and regularization.
They use explicit problem lists and leave the default comparison unchanged.

```sh
python benchmarks/maros.py build/benchmark_driver ../maros-data/data --cases BOYD1 BOYD2 --normalize-equalities --output normalized.csv
python benchmarks/maros.py build/benchmark_driver ../maros-data/data --cases UBH1 QBORE3D QSHARE1B QSIERRA --reference-shift 1e-10 --output tighter.csv
python benchmarks/maros.py build/benchmark_driver ../maros-data/data --cases BOYD1 YAO LISWET12 --reference-shift 1e-14 --output smaller-shift.csv
```

- Equality normalization divides each nonzero equality row and its right-hand
  side by the largest absolute coefficient in that row before passing it to
  both solvers. The feasible set is unchanged. Reported residuals use the
  transformed rows.
- The reference shift option changes only Rust's static regularization
  constant and tightens its feasibility and gap tolerances to 1e-10 and
  its κ/τ tolerance to 1e-12. A smaller shift can also reduce stability.
  Use these results to investigate sensitivity separately from default parity.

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

For all 282 generated problems the script independently checks both
cone vectors and recomputes primal and dual residuals from the input.
It also computes a dual bound by minimizing the Lagrangian with a dense
solve, and checks the scaled objective gap against 1e-6. The Rust 0.11.1
generalized-power solver can panic on a positive-margin assertion. The
script records this specific failure as `ReferencePanic` and prints the
problem name. That row cannot count as a strict match or enter timing
ratios. All native checks still apply, and other exceptions fail the job.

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

The comparison uses 13 public QPs and all 78 timed cone problems.
Persistent processes construct fresh solvers each time. Two warmup pairs
are discarded. The next 12 pairs alternate execution order. Every candidate must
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

## Comparing two 32-bit solvers

The 32-bit Linux and Windows jobs also build the official Clarabel 0.11.1
crate for the C++ target architecture. Only the benchmark adapter uses
Cargo. A 64-bit Python process streams the same inputs to both 32-bit
executables. Each driver measures construction and solving internally,
with parsing, process startup and serialization outside the timers.
Both drivers run single-threaded QDLDL. Each case has one warmup and
seven measured pairs, alternating which solver runs first.

The CSV files named `native32*.csv` cover ten public QPs, fourteen SOCs,
21 exponential problems and 15 power cone problems. The comparison
requires both solvers to return Solved, residuals at most 1e-8 and a
scaled objective difference at most 1e-6. The full Python comparison
continues to cover PSD (which needs BLAS and LAPACK in Rust) and
generalized power (where Rust sometimes exits without a solution).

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
