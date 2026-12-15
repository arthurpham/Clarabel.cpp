# Maros–Mészáros benchmark

The public [Maros–Mészáros collection](https://github.com/qpsolvers/maros_meszaros_qpbenchmark/tree/afa738d9a66aca7f5ae223034c72f2e9c6866aff/data)
contains 138 convex QPs. GitHub Actions checks ten of them on Linux for each
PR and push to main. Running **Compare with official Clarabel** manually
from the Actions tab also benchmarks all 138. Download the
`maros-meszaros` artifact for per-problem results.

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
  0.11.1 with QDLDL. Times are single observations from each solver's
  internal timer. Setup boundaries differ, so ratios are indicative only.
- `--timeout SECONDS` defaults to 120. It limits the native subprocess
  (including input transfer and parsing) and sets the Rust solver's internal
  time limit, which can be exceeded during an iteration. Timed-out runs
  are excluded from the median time ratio.
