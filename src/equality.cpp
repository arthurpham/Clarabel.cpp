#include "clarabel.hpp"
#include <Eigen/LU>
#include <Eigen/SparseLU>
#include <algorithm>
#include <cmath>

namespace clarabel {
namespace {
// On a failed small solve, use a nullspace basis only to propose rays.
// Require exact products and additions in the unscaled identities. A
// tiny lost coefficient can distinguish a feasible problem from a ray.
template <class T>
bool exactDot(const T &row, const Eigen::VectorXd &v, double &sum) {
  sum = 0.;
  for (int j = 0; j < v.size(); ++j) {
    if (v[j] == 0 || row[j] == 0)
      continue;
    const double term = row[j] * v[j];
    // Keep any nonzero error in the product representable by the FMA.
    constexpr double floor = 4 * std::numeric_limits<double>::min() /
                             std::numeric_limits<double>::epsilon();
    if (!std::isfinite(term) || std::abs(term) <= floor ||
        std::fma(row[j], v[j], -term) != 0)
      return false;
    const double next = sum + term;
    // Subtract the larger addend to recover the rounding error (FastTwoSum).
    if (std::abs(term) > std::abs(sum) ? next - term != sum
                                       : next - sum != term)
      return false;
    sum = next;
  }
  return std::isfinite(sum);
}

bool nullRay(const Eigen::MatrixXd &matrix, const Eigen::VectorXd &linear,
             const DefaultSettings<> &opt, Eigen::VectorXd &result) {
  Eigen::FullPivLU<Eigen::MatrixXd> lu(matrix);
  lu.setThreshold(0.);
  if (lu.rank() == matrix.cols())
    return false;
  const Eigen::MatrixXd basis = lu.kernel();
  for (int j = 0; j < basis.cols(); ++j) {
    Eigen::VectorXd v = basis.col(j);
    // Recover small integer ratios where a fractional column in the
    // computed basis would lose accuracy in the normalizing dot product.
    double divisor = 1.;
    for (double a : v)
      if (a)
        divisor = std::min(divisor, std::abs(a));
    v /= divisor;
    double gap;
    if (!v.allFinite() || !exactDot(linear, v, gap) ||
        std::abs(gap) <= opt.tol_infeas_abs * v.lpNorm<Eigen::Infinity>())
      continue;
    bool valid = true;
    for (int i = 0; i < matrix.rows(); ++i) {
      double dot;
      if (!exactDot(matrix.row(i), v, dot) || dot != 0.) {
        valid = false;
        break;
      }
    }
    if (!valid)
      continue;
    v /= -gap;
    if (v.allFinite() && std::abs(1. + linear.dot(v)) <= opt.tol_infeas_rel) {
      result.swap(v);
      return true;
    }
  }
  return false;
}
} // namespace

// For a singular or nearly singular equality KKT matrix K, choose a
// least-squares solution with a small norm. With r = [-q; b], solving
//   [ K   dI ] [y] = [r]
//   [ dI  -K ] [w]   [0]
// gives (K'K + d^2 I)y = K'r. Avoid forming normal equations or
// squaring the condition number. Set d at roundoff relative to the
// RMS entry magnitude. The ordinary QDLDL settings are unchanged.
template <> bool DefaultSolver<double>::recover_equalities() {
  const int n = q.size(), m = b.size(), size = n + m;
  // Bound fill and the doubled workspace, including on 32-bit targets.
  const int64_t entries = P.nonZeros() + 2 * int64_t(A.nonZeros());
  if (size > 2048 || entries > 16 * size)
    return false;

  std::vector<Eigen::Triplet<double>> data;
  data.reserve(2 * (entries + size));
  double peak = 0.;
  auto insert = [&](int i, int j, double v) {
    if (v == 0.)
      return;
    data.emplace_back(i, j, v);
    data.emplace_back(i + size, j + size, -v);
    peak = std::max(peak, std::abs(v));
  };
  for (int j = 0; j < n; ++j) {
    for (M::InnerIterator p(P, j); p; ++p)
      insert(p.row(), j, p.value());
    for (M::InnerIterator a(A, j); a; ++a) {
      insert(n + a.row(), j, a.value());
      insert(j, n + a.row(), a.value());
    }
  }
  if (!peak)
    return false;
  double sum = 0.;
  for (const auto &entry : data) {
    const double v = entry.value() / peak;
    sum += v * v;
  }
  // Each original entry is present twice in the augmented system.
  const double d =
      std::numeric_limits<double>::epsilon() * peak * std::sqrt(sum / 2) / size;
  if (!d)
    return false;
  for (int j = 0; j < size; ++j) {
    data.emplace_back(j + size, j, d);
    data.emplace_back(j, j + size, d);
  }
  M system(2 * size, 2 * size);
  system.setFromTriplets(data.begin(), data.end());
  auto attempt = [&](const M &matrix) {
    Eigen::SparseLU<M> lu;
    lu.compute(matrix);
    if (lu.info() != Eigen::Success)
      return false;
    V rhs = V::Zero(matrix.rows());
    rhs.head(n) = -q;
    rhs.segment(n, m) = b;
    const V answer = lu.solve(rhs);
    if (!answer.allFinite())
      return false;

    // Validate both equations and both objectives on the original QP.
    // A least-squares fit alone does not establish feasibility.
    DefaultInfo<> info;
    info.iterations = stats.iterations;
    info.status = SolverStatus::Solved;
    info.linsolver.name = "sparse_lu";
    info.linsolver.nnzA = matrix.nonZeros();
    info.linsolver.nnzL = lu.nnzL();
    V point = answer.head(n), multiplier = answer.segment(n, m);
    V ax = A * point, px = P * point;
    V dual = px + q + A.transpose() * multiplier;
    // Even if all right-hand sides are large, reject a least-squares
    // compromise. Allow only the absolute tolerance plus roundoff.
    const double tol = settings.tol_feas;
    const double rounding =
        std::min(tol, 16 * std::numeric_limits<double>::epsilon());
    auto accurate = [&] {
      return ((ax - b).array().abs() <= tol + rounding * b.array().abs())
                 .all() &&
             (dual.array().abs() <= tol + rounding * q.array().abs()).all();
    };
    if (!accurate()) {
      // Reuse the factors once to correct the residual of the original
      // equations. The second block of the right-hand side stays zero.
      if (!settings.iterative_refinement_enable ||
          !settings.iterative_refinement_max_iter)
        return false;
      rhs.head(n) = -dual;
      rhs.segment(n, m) = b - ax;
      const V correction = lu.solve(rhs);
      if (!correction.allFinite())
        return false;
      point += correction.head(n);
      multiplier += correction.segment(n, m);
      ax = A * point;
      px = P * point;
      dual = px + q + A.transpose() * multiplier;
      if (!accurate())
        return false;
    }
    x.swap(point);
    z.swap(multiplier);
    if (accept_reduced(info, px, ax))
      return true;
    x.swap(point);
    z.swap(multiplier);
    return false;
  };
  if (attempt(system))
    return true;
  // A tiny independent column can be essential for feasibility. If the
  // coupling suppressed it, try the original KKT matrix without damping.
  if (attempt(system.topLeftCorner(size, size)))
    return true;
  // Bound the dense work. A primal certificate is in ker(A'), and a
  // dual certificate is in ker(P) intersected with ker(A).
  if (size > 128)
    return false;
  V ray;
  if (nullRay(Eigen::MatrixXd(A.transpose()), b, settings, ray) &&
      (A.transpose() * ray).isZero(0.)) {
    z = ray;
    x.setZero();
    stats.status = SolverStatus::PrimalInfeasible;
    stats.res_primal_inf = 0.;
  } else {
    Eigen::MatrixXd stacked(size, n);
    stacked.topRows(n) = P;
    stacked.bottomRows(m) = A;
    if (!nullRay(stacked, q, settings, ray) || !(P * ray).isZero(0.) ||
        !(A * ray).isZero(0.))
      return false;
    x = ray;
    z.setZero();
    stats.status = SolverStatus::DualInfeasible;
    stats.res_dual_inf = 0.;
  }
  s.setZero();
  stats.linsolver = {};
  stats.linsolver.name = "presolve";
  stats.cost_primal = stats.cost_dual = NAN;
  return true;
}
} // namespace clarabel
