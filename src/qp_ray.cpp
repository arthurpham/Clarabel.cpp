#include "qp_ray.hpp"
#include "compensated.hpp"
#include "conic.hpp"
#include <Eigen/LU>
#include <array>
#include <cstdint>
#include <cstring>
#include <numeric>

namespace clarabel::detail {
namespace {
// Each column of a represents one equation, optionally with a slack.
bool accurate(const M &a, const V &ray, const V *slack, double tol,
              const std::vector<bool> *inequality = nullptr) {
  V residual(a.cols());
  for (int j = 0; j < a.cols(); ++j) {
    CompensatedDot dot;
    double unit = 0., scale = 0.;
    for (M::InnerIterator it(a, j); it; ++it) {
      dot.add(it.value(), ray[it.row()]);
      if (inequality) {
        unit = std::max(unit, std::abs(it.value()));
        scale += std::abs(it.value() * ray[it.row()]);
      }
    }
    // Check a recession direction before adding slack. Only the
    // positive part violates a linear inequality. For an equality
    // both signs matter. Other cones have their own membership test.
    if (inequality && unit > 0. && std::max(unit, scale) < 1.) {
      const auto violation =
          (*inequality)[j] ? dot.value() : std::abs(dot.value());
      if (!(violation <= tol * std::max(unit, scale)))
        return false;
    }
    if (slack)
      dot.add(1., (*slack)[j]);
    residual[j] = dot.value();
  }
  return residual.stableNorm() <= tol;
}

// Compare b/a and d/c without rounding the quotients. The pivots
// are nonzero. A rounded product can tie too, even on adjacent inputs.
bool boundLess(double a, double b, double c, double d) {
  if (a < 0) {
    a = -a;
    b = -b;
  }
  if (c < 0) {
    c = -c;
    d = -d;
  }
  if (a == c || !b || !d)
    return b < d;
  const double left = b * c, right = d * a;
  if (left != right)
    return left < right;

  // Keep the product errors representable, including for ties at
  // zero or infinity. Each pair of mantissas has magnitude in [1/4, 1),
  // so an exponent difference of two already determines the order.
  int ae, be, ce, de;
  a = std::frexp(a, &ae);
  b = std::frexp(b, &be);
  c = std::frexp(c, &ce);
  d = std::frexp(d, &de);
  b = std::ldexp(b, std::clamp(be + ce - de - ae, -2, 2));
  const double x = b * c, y = d * a;
  return x != y ? x < y : std::fma(b, c, -x) < std::fma(d, a, -y);
}

// Two nonzero multipliers must cancel the pivot and give b'z = -1.
// Also check the rounded products a caller would get from a sparse dot.
bool normalized(double b, double x, double d, double y, double tol) {
  if (!std::isfinite(x) || !std::isfinite(y))
    return false;
  CompensatedDot norm;
  norm.add(b, x);
  norm.add(d, y);
  return norm.value() < 0 && std::abs(1 + norm.value()) <= tol &&
         std::abs(1 + (b * x + d * y)) <= tol;
}

// Reduce the precision of one common scale until the normalized
// multipliers are representable without breaking cancellation.
template <class Accept> bool commonScale(double factor, Accept accept) {
  if (!std::isfinite(factor) || !factor)
    return false;
  int exponent;
  const double scale = std::frexp(factor, &exponent);
  double previous = 0., fallback = 0.;
  for (int p = std::numeric_limits<double>::digits; p > 0; --p) {
    const double t = std::ldexp(std::round(std::ldexp(scale, p)), exponent - p);
    bool stable = true;
    if (t != previous && accept(t, stable)) {
      if (stable)
        return true;
      if (!fallback)
        fallback = t;
    }
    previous = t;
  }
  // An exact certificate can require every bit of a multiplier. Keep
  // the most precise verified scale if no alternative is less sensitive
  // to the caller's choice of fused products or summation order.
  bool stable = false;
  return fallback && accept(fallback, stable);
}

template <class Cancel>
bool multipliers(double a, double c, double b, double d, double tol, double &x,
                 double &y, Cancel cancel) {
  // Subtracting rounded quotients can erase a narrow gap. Scale the
  // pivots by a common power of two and form the determinant directly.
  int exponent;
  std::frexp(std::max(std::abs(a), std::abs(c)), &exponent);
  a = std::ldexp(a, -exponent);
  c = std::ldexp(c, -exponent);
  CompensatedDot gap;
  gap.add(a, d);
  gap.add(-c, b);
  const double det = gap.value();
  if (!std::isfinite(det) || det == 0)
    return false;
  auto accept = [&](bool &stable) {
    CompensatedDot pivot;
    pivot.add(a, x);
    pivot.add(c, y);
    if (pivot.sum != 0 || pivot.error != 0 || !normalized(b, x, d, y, tol))
      return false;
    stable = std::abs(1 + std::fma(b, x, d * y)) <= tol &&
             std::abs(1 + std::fma(d, y, b * x)) <= tol;
    return cancel(stable);
  };
  x = c / det;
  y = -a / det;
  bool stable = true;
  const bool valid = accept(stable);
  if (valid && stable)
    return true;

  // Rounding x and y independently can spoil exact cancellation. Round
  // a common multiplier instead, keeping as many bits as possible.
  if (commonScale(1 / det, [&](double t, bool &exact) {
        x = c * t;
        y = -a * t;
        return accept(exact);
      }))
    return true;
  x = c / det;
  y = -a / det;
  return valid;
}

// Only two products can contribute per column. Check both rounded
// products and their rounding errors for exact cancellation. Reject
// tiny products whose residual may underflow in the FMA.
template <class Weight>
bool cancelRows(const M &A, Weight weight, bool *stable = nullptr) {
  constexpr double floor = 4 * std::numeric_limits<double>::min() /
                           std::numeric_limits<double>::epsilon();
  for (int j = 0; j < A.cols(); ++j) {
    CompensatedDot dot;
    for (M::InnerIterator a(A, j); a; ++a) {
      const double value = weight(a.row());
      if (value && a.value()) {
        if (!(std::abs(a.value() * value) > floor))
          return false;
        dot.add(a.value(), value);
        // Fusing only the second product exposes the first product's
        // rounding error even if the two products cancel exactly.
        if (stable && dot.error != 0)
          *stable = false;
      }
    }
    if (dot.sum != 0 || dot.error != 0)
      return false;
  }
  return true;
}

struct Row {
  double pivot = 0;
  uint64_t key = 0;
  int lower = -1, upper = -1, next = -1, head = -1;
};

// A bound multiplier must have ratio -a/c to the multiplier of the
// conflicting row. Reduce the two binary64 significands to isolate
// the odd denominator. Powers of two can be kept in the numerator.
struct RayWeight {
  int index;
  double value;
  uint64_t denominator;
};

RayWeight ratioWeight(int i, double a, double c) {
  const double v = -a / c;
  if (v && std::isfinite(v) && std::fma(v, c, a) == 0)
    return {i, v, 1};
  int ae, ce;
  constexpr int bits = std::numeric_limits<double>::digits;
  const auto left = uint64_t(std::ldexp(std::frexp(std::abs(a), &ae), bits));
  const auto right = uint64_t(std::ldexp(std::frexp(std::abs(c), &ce), bits));
  const auto common = std::gcd(left, right);
  auto denominator = right / common;
  while ((denominator & 1) == 0) {
    denominator >>= 1;
    ++ce;
  }
  return {i, std::copysign(std::ldexp(double(left / common), ae - ce), v),
          denominator};
}

// Keep the relative weights exact. For large separating multipliers a
// single rounded product or a different summation order can be visible
// in the normalization even though the direction is correct.
template <class Weights, class Check>
bool normalizeWeights(const V &b, const std::vector<bool> &inequality,
                      const Weights &active, double factor, double tol, V &ray,
                      Check check) {
  ray.setZero(b.size());
  return commonScale(factor, [&](double scale, bool &stable) {
    CompensatedDot norm;
    double sum = 0.;
    bool exact = true;
    for (const auto &w : active) {
      const int i = w.index;
      ray[i] = w.value * scale;
      if (!std::isfinite(ray[i]) || (inequality[i] && ray[i] < 0) ||
          std::fma(w.value, scale, -ray[i]) != 0)
        return false;
      norm.add(b[i], ray[i]);
      exact = exact && norm.error == 0.;
      sum += std::abs(norm.sum) + std::abs(b[i] * ray[i]);
    }
    constexpr double eps = std::numeric_limits<double>::epsilon();
    // The correction accumulates errors of order eps times the sum
    // of magnitudes. Account for rounding that correction as well.
    const double uncertainty =
        exact ? 0. : 8. * active.size() * eps * eps * sum;
    if (!(norm.value() < -uncertainty &&
          std::abs((1 + norm.sum) + norm.error) + uncertainty <= tol &&
          std::abs(1 + b.dot(ray)) <= tol))
      return false;
    // Prefer all but one term to be exact multiples of the spacing at
    // the largest partial sum. The remaining term carries the gap.
    if (!std::isfinite(sum))
      stable = false;
    else if (eps * sum * active.size() > tol / 4) {
      int exponent;
      std::frexp(sum, &exponent);
      const double step =
          std::ldexp(1., exponent - std::numeric_limits<double>::digits);
      int exceptions = 0;
      for (const auto &w : active) {
        const int i = w.index;
        const double p = b[i] * ray[i];
        if (std::fma(b[i], ray[i], -p) != 0. ||
            std::round(p / step) * step != p)
          ++exceptions;
      }
      stable = exceptions <= 1;
    }
    return check(stable);
  });
}

// Find a separating direction supported by one row and one simple
// bound on each variable in that row. Each column still has at most
// two contributions to its certificate equation.
bool boxRay(const M &A, const V &b, const std::vector<bool> &inequality,
            const std::vector<Row> &rows, const std::vector<int> &bounds,
            double tol, double resolution, V &z) {
  const int m = A.rows(), n = A.cols();
  // Rounding in the division, product and sum can hide a narrow
  // contradiction. Only rule out intervals well separated from the RHS.
  struct Range {
    double low = 0., high = 0., lowSize = 0., highSize = 0.;
  };
  std::vector<Range> range(m);
  const double infinity = std::numeric_limits<double>::infinity();
  for (int j = 0; j < n; ++j) {
    double lo = -infinity, hi = infinity;
    if (bounds[j] >= 0) {
      const auto &r = rows[bounds[j]];
      if (r.lower >= 0)
        lo = b[r.lower] / rows[r.lower].pivot;
      if (r.upper >= 0)
        hi = b[r.upper] / rows[r.upper].pivot;
    }
    for (M::InnerIterator a(A, j); a; ++a) {
      const double v = a.value();
      if (!v)
        continue;
      const double x = v * lo, y = v * hi;
      const double l = std::min(x, y), h = std::max(x, y);
      auto &r = range[a.row()];
      r.low += l;
      r.high += h;
      r.lowSize += std::abs(l);
      r.highSize += std::abs(h);
    }
  }

  // Build the row index lazily. Several nearly tight rows should not
  // require a search of every column for every candidate.
  M transpose;
  auto certify = [&](int row, double sign) {
    if (!transpose.cols())
      transpose = A.transpose();
    std::vector<RayWeight> active{{row, sign, 1}};
    uint64_t common = 1;
    CompensatedDot margin;
    for (M::InnerIterator a(transpose, row); a; ++a) {
      const int j = a.row();
      const double coeff = sign * a.value();
      if (!coeff)
        continue;
      margin.add(std::abs(coeff), resolution);
      if (bounds[j] < 0)
        return false;
      const auto &r = rows[bounds[j]];
      const int i = coeff > 0 ? r.lower : r.upper;
      if (i < 0)
        return false;
      const auto w = ratioWeight(i, coeff, rows[i].pivot);
      if (w.denominator > 1) {
        const auto factor = w.denominator / std::gcd(common, w.denominator);
        if (common >
            (uint64_t(1) << std::numeric_limits<double>::digits) / factor)
          return false;
        common *= factor;
      }
      active.push_back(w);
    }

    // Clear the denominators before normalization. If the denominator
    // of one entry is three, scaling just that entry would leave a
    // nonzero residual on a sufficiently narrow interval.
    CompensatedDot gap;
    for (auto &w : active) {
      w.value *= double(common / w.denominator);
      gap.add(w.value, b[w.index]);
    }
    // A displacement of at most 'resolution' per variable may account
    // for the difference. Compare in original units before rounding the
    // common normalization factor, which can move a tie either way.
    if (!(-gap.value() > double(common) * margin.value()))
      return false;
    V ray;
    auto check = [&](bool &stable) {
      // If the product on the bound is exact, so is its opposite on
      // the conflicting row once cancelRows verifies cancellation.
      for (const auto &w : active) {
        const int i = w.index;
        if (i != row) {
          const double a = rows[i].pivot;
          if (std::fma(a, ray[i], -(a * ray[i])) != 0.)
            stable = false;
        }
      }
      return true;
    };
    if (!normalizeWeights(b, inequality, active, -1. / gap.value(), tol, ray,
                          check) ||
        !cancelRows(A, [&](int i) { return ray[i]; }))
      return false;
    z.swap(ray);
    return true;
  };

  const double error = (n + 3.) * std::numeric_limits<double>::epsilon();
  auto candidate = [&](double delta, double size) {
    return delta < 0. ||
           (size > 0 && std::isfinite(size) && delta <= error * size);
  };
  for (int i = 0; i < m; ++i) {
    if (rows[i].key <= uint64_t(n))
      continue;
    const auto &r = range[i];
    if (candidate(b[i] - r.low, r.lowSize) && certify(i, 1.))
      return true;
    if (!inequality[i] && candidate(r.high - b[i], r.highSize) &&
        certify(i, -1.))
      return true;
  }
  return false;
}

// Distinct rightmost or leftmost nonzeros give a triangular submatrix. The rows
// are independent and every RHS is attainable, even as equalities.
bool independentRows(const M &A) {
  if (A.rows() > A.cols())
    return false;
  auto triangular = [&](auto &used, bool reverse) {
    int left = A.rows();
    for (int k = 0; k < A.cols() && left; ++k) {
      const int j = reverse ? A.cols() - 1 - k : k;
      bool pivot = false;
      for (M::InnerIterator a(A, j); a; ++a) {
        if (!a.value() || used[a.row()])
          continue;
        if (pivot)
          return false;
        pivot = true;
        used[a.row()] = 1;
        --left;
      }
    }
    return !left;
  };
  if (A.cols() <= 64) {
    std::array<unsigned char, 64> seen{};
    if (triangular(seen, true))
      return true;
    seen.fill(0);
    return triangular(seen, false);
  }
  std::vector<unsigned char> used(A.rows());
  return triangular(used, true);
}

using DenseRows =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// When many constraints are tight, first try a feasible point on their
// common face. If each violation is at most half the resolution times
// its row one-norm, the triangle inequality rules out a larger weighted
// gap. Check the original rows, refining the point once if necessary.
bool commonFace(const DenseRows &data, const V &b,
                const std::vector<bool> &inequality, const int *index,
                int count, double resolution) {
  const int n = data.cols();
  Eigen::MatrixXd rows(count, n);
  V rhs(count);
  for (int r = 0; r < count; ++r) {
    rows.row(r) = data.row(index[r]);
    rhs[r] = b[index[r]];
  }
  const auto lu = rows.fullPivLu();
  V point = lu.solve(rhs);
  V residual(count);
  for (int pass = 0; pass < 2; ++pass) {
    bool feasible = true;
    for (int r = 0; r < count; ++r) {
      CompensatedDot dot{-rhs[r]};
      double size = 0.;
      for (int j = 0; j < n; ++j) {
        dot.add(rows(r, j), point[j]);
        size += std::abs(rows(r, j));
      }
      residual[r] = -dot.value();
      const double err =
          inequality[index[r]] ? dot.value() : std::abs(dot.value());
      if (!(err <= .5 * resolution * size))
        feasible = false;
    }
    if (feasible)
      return true;
    if (!pass)
      point += lu.solve(residual);
  }
  return false;
}

// Reject ratios that fail even rounded cancellation before attempting
// an exactly representable normalization on the input coefficients.
bool certifyTriple(const DenseRows &data, const V &b,
                   const std::vector<bool> &inequality, int i, int j, int k,
                   double wi, double wj, double wk, double resolution,
                   double tol, V &ray) {
  const int n = data.cols();
  double size = 0.;
  for (int r = 0; r < n; ++r) {
    const double a = data(i, r) * wi, d = data(j, r) * wj, c = data(k, r) * wk;
    if (a + d + c != 0.)
      return false;
    size += std::abs(a) + std::abs(d) + std::abs(c);
  }
  CompensatedDot gap;
  gap.add(b[i], wi);
  gap.add(b[j], wj);
  gap.add(b[k], wk);
  const double det = gap.value();
  if (!(std::abs(det) > .5 * size * resolution) ||
      (inequality[i] && (wi > 0) == (det > 0)) ||
      (inequality[j] && (wj > 0) == (det > 0)) ||
      (inequality[k] && (wk > 0) == (det > 0)))
    return false;
  const std::array<RayWeight, 3> entries{{{i, wi, 1}, {j, wj, 1}, {k, wk, 1}}};
  auto check = [&](bool &) {
    // Require exact products and an exact first addition. The last
    // term is the negative of that sum and cancels in any order.
    constexpr double floor = 4 * std::numeric_limits<double>::min() /
                             std::numeric_limits<double>::epsilon();
    for (int r = 0; r < n; ++r) {
      CompensatedDot dot;
      for (int h : {i, j, k}) {
        const double a = data(h, r);
        if (!a)
          continue;
        const double product = a * ray[h];
        if (!(std::abs(product) > floor) || std::fma(a, ray[h], -product) != 0.)
          return false;
        dot.add(a, ray[h]);
      }
      if (dot.sum != 0. || dot.error != 0.)
        return false;
    }
    return true;
  };
  return normalizeWeights(b, inequality, entries, -1. / det, tol, ray, check);
}

} // namespace

// Look for a short separating combination in small polyhedral problems.
// Every column touched by one row must be touched by another row. Use
// this necessary condition before forming two-column determinants.
bool threeRowRay(const M &A, const V &b, const std::vector<bool> &inequality,
                 const DefaultSettings<> &o, const V *slack, V &z) {
  const double tol = o.tol_infeas_rel;
  const double resolution = std::min(
      {std::numeric_limits<double>::epsilon(), o.tol_feas, o.tol_infeas_abs});
  const int m = A.rows(), n = A.cols();
  constexpr int limit = 64;
  if (m < 3 || n < 2 || m + n > limit || independentRows(A))
    return false;
  // At a proposed solution only inequalities close to their boundary
  // are likely to participate. This filters candidates, never proofs.
  const double cutoff =
      std::sqrt(std::max(std::numeric_limits<double>::epsilon(), o.tol_feas));
  bool included[limit];
  int kept = 0;
  for (int i = 0; i < m; ++i) {
    included[i] = !slack || !inequality[i] ||
                  (*slack)[i] <= cutoff * std::max(1., std::abs(b[i]));
    kept += included[i];
  }
  if (kept < 3)
    return false;
  uint64_t support[limit]{};
  for (int j = 0; j < n; ++j)
    for (M::InnerIterator a(A, j); a; ++a)
      if (a.value() && included[a.row()])
        support[a.row()] |= uint64_t(1) << j;
  int index[limit], count = 0;
  for (int i = 0; i < m; ++i)
    if (support[i] & (support[i] - 1))
      index[count++] = i;
  const int general = count;
  if (general < 2)
    return false;
  for (int i = 0; i < m; ++i)
    if (support[i] && !(support[i] & (support[i] - 1)))
      index[count++] = i;

  DenseRows data;
  if (count >= 10 && count > 2 * n && general > 3) {
    data = A;
    if (commonFace(data, b, inequality, index, count, resolution))
      return false;
  }

  // With two independent rows, a nonzero two-column minor determines
  // the ratios of all three multipliers up to a common scale.
  V ray;
  for (int u = 0; u < general - 1; ++u) {
    const int i = index[u];
    for (int v = u + 1; v < general; ++v) {
      const int j = index[v];
      const uint64_t any = support[i] | support[j];
      const uint64_t one = support[i] ^ support[j];
      int p = -1, q = -1;
      double wk = 0.;
      for (int t = v + 1; t < count; ++t) {
        const int k = index[t];
        if ((one & ~support[k]) || (support[k] & ~any))
          continue;
        if (p < 0) {
          if (!data.size())
            data = A;
          p = 0;
          while (p < n && !data(i, p))
            ++p;
          if (p == n)
            break;
          for (int r = 0; r < n; ++r) {
            if (r == p)
              continue;
            const double d = data(i, p) * data(j, r) - data(i, r) * data(j, p);
            if (d != 0.) {
              q = r;
              wk = d;
              break;
            }
          }
          if (q < 0 || !std::isfinite(wk))
            break;
        }
        const double wi = data(j, p) * data(k, q) - data(j, q) * data(k, p);
        const double wj = data(i, q) * data(k, p) - data(i, p) * data(k, q);
        // Test the last column first to reject most dense triples.
        if (n > 2 && p != n - 1 && q != n - 1) {
          const int r = n - 1;
          if (data(i, r) * wi + data(j, r) * wj + data(k, r) * wk != 0.)
            continue;
        }
        if (!wi || !wj)
          continue;
        if (certifyTriple(data, b, inequality, i, j, k, wi, wj, wk, resolution,
                          tol, ray)) {
          z.swap(ray);
          return true;
        }
      }
    }
  }
  return false;
}

// Look for an empty row, conflicting parallel rows or a constraint
// incompatible with bounds on its individual variables.
// Work in CSC order. A signature only proposes candidates, never a
// certificate. Verify cancellation against the original coefficients.
bool boundRay(const M &A, const V &b, const std::vector<bool> &inequality,
              double tol, V &z, double resolution) {
  const int m = A.rows();
  bool feasibleOrigin = true;
  for (int i = 0; i < m && feasibleOrigin; ++i)
    feasibleOrigin = b[i] == 0 || (inequality[i] && b[i] > 0);
  if (feasibleOrigin || independentRows(A))
    return false;

  // Orient each row by dividing by its first nonzero. Positive
  // coefficients give upper bounds, negative coefficients lower ones.
  std::vector<int> bounds;
  int simple = 0;
  bool compound = false;
  std::vector<Row> rows(m);
  for (int j = 0; j < A.cols(); ++j)
    for (M::InnerIterator a(A, j); a; ++a) {
      if (!a.value())
        continue;
      auto &r = rows[a.row()];
      if (r.pivot == 0) {
        r.pivot = a.value();
        r.key = j + 1;
      } else {
        const double ratio = a.value() / r.pivot;
        uint64_t bits;
        static_assert(sizeof(bits) == sizeof(ratio));
        std::memcpy(&bits, &ratio, sizeof(bits));
        // Mix signs and exponents into lower bits too. With a plain
        // XOR, changing two signs can leave the signature unchanged.
        r.key =
            ((r.key * 1000003 + j) ^ bits ^ (bits >> 33)) | (uint64_t(1) << 63);
      }
    }
  auto less = [&](int i, int j) {
    return boundLess(rows[i].pivot, b[i], rows[j].pivot, b[j]);
  };
  for (int i = 0; i < m; ++i) {
    auto &r = rows[i];
    if (!r.pivot) {
      if (b[i] < 0 || (!inequality[i] && b[i] > 0)) {
        const double scale = -1 / b[i];
        if (normalized(b[i], scale, 0, 0, tol)) {
          z.setZero(m);
          z[i] = scale;
          return true;
        }
      }
      continue;
    }
    int k;
    if (r.key <= uint64_t(A.cols())) {
      if (bounds.empty())
        bounds.resize(A.cols(), -1);
      auto &index = bounds[r.key - 1];
      if (index < 0) {
        index = i;
        ++simple;
      }
      k = index;
    } else {
      compound = true;
      // Keep bucket heads in the same allocation. Use high product
      // bits to map a 32-bit hash to [0, m) without division.
      const uint32_t hash = uint32_t(r.key ^ (r.key >> 32)) * 2654435761u;
      auto &first = rows[(uint64_t(hash) * m) >> 32].head;
      k = first;
      while (k >= 0 && rows[k].key != r.key)
        k = rows[k].next;
      if (k < 0) {
        r.next = first;
        first = k = i;
      }
    }
    auto &group = rows[k];
    if ((!inequality[i] || r.pivot < 0) &&
        (group.lower < 0 || less(group.lower, i)))
      group.lower = i;
    if ((!inequality[i] || r.pivot > 0) &&
        (group.upper < 0 || less(i, group.upper)))
      group.upper = i;
    const int lo = group.lower, hi = group.upper;
    if (lo < 0 || hi < 0 || lo == hi || (lo != i && hi != i) || !less(hi, lo))
      continue;

    double x, y;
    auto cancel = [&](bool &stable) {
      auto value = [&](int r) { return r == lo ? x : r == hi ? y : 0.; };
      return cancelRows(A, value, &stable);
    };
    if (!multipliers(rows[lo].pivot, rows[hi].pivot, b[lo], b[hi], tol, x, y,
                     cancel) ||
        (inequality[lo] && x < 0) || (inequality[hi] && y < 0))
      continue;
    z.setZero(m);
    z[lo] = x;
    z[hi] = y;
    return true;
  }
  return compound && simple >= 2 &&
         boxRay(A, b, inequality, rows, bounds, tol, resolution, z);
}

// Both ordinary products and compensated products must pass. A very
// large slack can otherwise appear to cancel Ax exactly after rounding.
bool validQpRay(const M &P, const V &q, const M &A, const V &b, bool primal,
                const V &ray, const V &slack, double tol,
                const std::vector<bool> *inequality) {
  const V &linear = primal ? b : q;
  CompensatedDot dot{1.};
  for (int i = 0; i < ray.size(); ++i)
    dot.add(linear[i], ray[i]);
  if (!(std::abs(1. + linear.dot(ray)) <= tol && std::abs(dot.value()) <= tol))
    return false;
  if (primal)
    return (A.transpose() * ray).stableNorm() <= tol &&
           accurate(A, ray, nullptr, tol);
  return (P * ray).stableNorm() <= tol &&
         (A * ray + slack).stableNorm() <= tol &&
         accurate(P, ray, nullptr, tol) &&
         accurate(A.transpose(), ray, &slack, tol, inequality);
}

// On a stalled small problem, project an approximate separating direction onto
// the homogeneous equations. Retain the free coordinates of the IPM ray.
bool polishQpRay(const M &P, const V &q, const M &A, const V &b,
                 const std::vector<bool> &inequality, const Scaling &sc,
                 const DefaultSettings<> &o, bool primal, V &x, V &s, V &z,
                 const std::vector<SupportedConeT<>> *cones) {
  const int n = q.size(), m = b.size();
  if ((cones && !primal) || n > 128 || m > 128 - n)
    return false;
  const V &linear = primal ? b : q;
  V ray = primal ? z : x;
  const double gap = -linear.dot(ray);
  if (!(gap > o.tol_infeas_abs) || !std::isfinite(gap))
    return false;
  ray /= gap;

  // Inequalities violated by the correction are added as active equations.
  Eigen::MatrixXd rows(n + m, ray.size());
  if (primal) {
    rows.topRows(n) = A.transpose();
    rows.bottomRows(m) = -Eigen::MatrixXd::Identity(m, m);
  } else {
    rows.topRows(n) = P;
    rows.bottomRows(m) = A;
  }
  const double tol = o.tol_infeas_rel;
  constexpr double round = 32 * std::numeric_limits<double>::epsilon();
  Eigen::MatrixXd eq(n + m + 1, ray.size());
  eq.topRows(n) = rows.topRows(n);
  int count = n;
  if (!primal)
    for (int i = 0; i < m; ++i)
      if (!inequality[i])
        eq.row(count++) = rows.row(n + i);
  const int normalize = count;
  // Large redundant components may prevent b'z or q'x from attaining
  // unit accuracy. Retry using the normalization as an explicit equation.
  for (bool small : {false, true}) {
    count = normalize;
    std::vector<bool> active(m);
    if (small) {
      ray.setZero();
      eq.row(count++) = linear.transpose();
    }
    for (int pass = 0; pass < 8; ++pass) {
      Eigen::MatrixXd d = eq.topRows(count);
      V rhs = V::Zero(count);
      if (small)
        rhs[normalize] = -1.;
      auto power = [](double norm) {
        return norm == 0 ? 1. : std::ldexp(1., std::ilogb(norm));
      };
      for (int i = 0; i < count; ++i) {
        const double scale = power(d.row(i).lpNorm<Eigen::Infinity>());
        d.row(i) /= scale;
        rhs[i] /= scale;
      }
      V col(ray.size());
      for (int j = 0; j < ray.size(); ++j) {
        col[j] = power(d.col(j).lpNorm<Eigen::Infinity>());
        d.col(j) /= col[j];
      }
      Eigen::FullPivLU<Eigen::MatrixXd> lu(d);
      if (!small && lu.rank() == ray.size()) {
        if (pass == 0)
          return false;
        break;
      }
      auto correction = [&]() -> V {
        V residuals(d.rows());
        for (int i = 0; i < d.rows(); ++i) {
          CompensatedDot dot{-rhs[i]};
          for (int j = 0; j < ray.size(); ++j)
            dot.add(d(i, j), col[j] * ray[j]);
          residuals[i] = dot.value();
        }
        return lu.solve(residuals).cwiseQuotient(col);
      };
      bool added = false;
      for (int step = 0; step < 4; ++step) {
        ray -= correction();
        CompensatedDot normal;
        for (int j = 0; j < ray.size(); ++j)
          normal.add(linear[j], ray[j]);
        const double scale = -normal.value();
        if (!(scale > o.tol_infeas_abs * ray.lpNorm<Eigen::Infinity>()))
          break;
        ray /= scale;
        const double zero =
            round * col.cwiseProduct(ray).lpNorm<Eigen::Infinity>();
        for (int j = 0; j < ray.size(); ++j)
          if (std::abs(ray[j] * col[j]) <= zero)
            ray[j] = 0.;
        if (primal)
          for (int i = 0; i < m; ++i)
            if (inequality[i] && ray[i] < 0 && active[i])
              ray[i] = 0;
        V residual = rows * ray;
        V slack = V::Zero(m);
        for (int i = 0; i < m; ++i) {
          double &r = residual[n + i];
          if (inequality[i]) {
            if (r > 0 && !active[i] && step == 3) {
              eq.row(count++) = rows.row(n + i);
              added = active[i] = true;
            }
            if (!primal)
              slack[i] = std::max(0., -r);
            r = std::max(0., r);
          } else if (primal)
            r = 0.;
        }
        // A tiny independent coefficient must not disappear behind a relative
        // singular-value cutoff. Demand rowwise agreement to roundoff as well
        // as the configured tolerances in both coordinate systems.
        const V magnitude = rows.cwiseAbs() * ray.cwiseAbs();
        if (!(residual.cwiseAbs().array() <= round * magnitude.array()).all() ||
            !(std::abs(1 + linear.dot(ray)) <= tol))
          continue;
        const auto top = residual.head(n), bottom = residual.tail(m);
        if (!(top.cwiseProduct(sc.d).stableNorm() <= tol &&
              bottom.cwiseProduct(sc.e).stableNorm() <= tol * sc.cost) ||
            !validQpRay(P, q, A, b, primal, ray, slack, tol,
                        cones ? nullptr : &inequality))
          continue;
        // The small pivots omitted by rank detection can represent
        // genuine curvature or a forcing row. Check one unrounded
        // refinement step against every original equation. For a true
        // null direction its residual should be second order in roundoff.
        const V update = correction();
        bool consistent = true;
        for (int i = 0; i < n + m && consistent; ++i) {
          if (primal && i >= n && !inequality[i - n])
            continue;
          CompensatedDot dot;
          for (int j = 0; j < ray.size(); ++j) {
            dot.add(rows(i, j), ray[j]);
            dot.add(-rows(i, j), update[j]);
          }
          const double error =
              i >= n && inequality[i - n] ? dot.value() : std::abs(dot.value());
          // A row touching only zero entries still incurs error from
          // applying the correction computed on the other coordinates.
          const double size =
              rows.row(i).lpNorm<1>() * ray.lpNorm<Eigen::Infinity>();
          consistent = error <= 64 * round * round * size;
          if (!consistent && i >= n && inequality[i - n] && !active[i - n] &&
              step == 3) {
            eq.row(count++) = rows.row(i);
            added = active[i - n] = true;
          }
        }
        if (!consistent ||
            (cones && (!ConeSystem::nonlinearDualInterior(*cones, ray) ||
                       !ConeSystem::nonlinearDualInterior(*cones, ray - update))))
          continue;
        if (primal) {
          x.setZero();
          z.swap(ray);
        } else {
          x.swap(ray);
          z.setZero();
        }
        s.swap(slack);
        return true;
      }
      if (!added)
        break;
    }
  }
  return false;
}
} // namespace clarabel::detail

namespace clarabel {
// A relative feasibility test can miss an exact contradiction, or a
// linear objective on a variable absent from both matrices.
template <> bool DefaultSolver<double>::qp_certificate(bool equalities) {
  const double resolution =
      std::min({std::numeric_limits<double>::epsilon(), settings.tol_feas,
                settings.tol_infeas_abs});
  if (detail::boundRay(A, b, inequality, settings.tol_infeas_rel, z,
                       resolution)) {
    x.setZero();
    s.setZero();
    stats.status = SolverStatus::PrimalInfeasible;
    stats.res_primal_inf = 0;
    stats.cost_primal = stats.cost_dual = NAN;
    return true;
  }
  if (!equalities)
    return false;

  auto empty = [](const M &matrix, int j) {
    for (M::InnerIterator it(matrix, j); it; ++it)
      if (it.value())
        return false;
    return true;
  };
  int unbounded = -1;
  for (int j = A.cols() - 1; j >= 0; --j)
    if (std::abs(q[j]) > settings.tol_infeas_abs &&
        (unbounded < 0 || std::abs(q[j]) > std::abs(q[unbounded])) &&
        empty(A, j) && empty(P, j))
      unbounded = j;
  if (unbounded < 0)
    return false;
  const double step = -1. / q[unbounded];
  if (!std::isfinite(step) ||
      !(std::abs(1. + q[unbounded] * step) <= settings.tol_infeas_rel))
    return false;
  s.setZero();
  z.setZero();
  x.setZero();
  x[unbounded] = step;
  stats.status = SolverStatus::DualInfeasible;
  stats.res_dual_inf = 0;
  stats.cost_primal = stats.cost_dual = NAN;
  return true;
}
} // namespace clarabel
