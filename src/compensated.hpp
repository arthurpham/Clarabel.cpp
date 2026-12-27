#pragma once
#include <cmath>

namespace clarabel::detail {
// Accumulate both the product error and the error of adding each term.
// In particular, MSVC long double has the same precision as double.
struct CompensatedDot {
  double sum = 0., error = 0.;
  void add(double a, double x) {
    const double p = a * x, next = sum + p, v = next - sum;
    error += (sum - (next - v)) + (p - v) + std::fma(a, x, -p);
    sum = next;
  }
  double value() const { return sum + error; }
};
} // namespace clarabel::detail
