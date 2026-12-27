#include "clarabel.hpp"
#include <Eigen/SparseLU>
#include <algorithm>
#include <cmath>

namespace clarabel {
// Zero rows, contradictory signed copies and free linear directions
// can be hidden by residuals relative to a much larger RHS or cost.
template <> bool DefaultSolver<double>::equality_certificate() {
  const int m = A.rows(), n = A.cols();
  int unbounded = -1;
  std::vector<unsigned char> seen(m);
  std::vector<int> candidates;
  // Equal rows have the same last nonzero column. Most sparse chains
  // have no such pairs, so avoid constructing the transpose then.
  for (int j = n - 1; j >= 0; --j) {
    bool empty = true;
    int first = -1;
    bool shared = false;
    for (M::InnerIterator a(A, j); a; ++a) {
      if (!a.value())
        continue;
      empty = false;
      const int i = a.row();
      if (seen[i])
        continue;
      seen[i] = 1;
      if (first == -1)
        first = i;
      else {
        if (!shared)
          candidates.push_back(first);
        shared = true;
        candidates.push_back(i);
      }
    }
    if (empty && std::abs(q[j]) > settings.tol_infeas_abs &&
        (unbounded < 0 || std::abs(q[j]) > std::abs(q[unbounded]))) {
      M::InnerIterator p(P, j);
      while (p && !p.value())
        ++p;
      if (!p)
        unbounded = j;
    }
  }
  auto contradiction = [&](int i, int j, double sign) {
    const double delta = b[i] - (j < 0 ? 0. : sign * b[j]);
    if (std::abs(delta) <= settings.tol_infeas_abs || !std::isfinite(delta))
      return false;
    V ray = V::Zero(m);
    ray[i] = -1. / delta;
    if (j >= 0)
      ray[j] = sign / delta;
    if (!ray.allFinite() ||
        !(std::abs(1. + b.dot(ray)) <= settings.tol_infeas_rel) ||
        !(A.transpose() * ray).isZero(0.))
      return false;
    x.setZero();
    s.setZero();
    z = ray;
    stats.status = SolverStatus::PrimalInfeasible;
    stats.res_primal_inf = 0;
    stats.cost_primal = stats.cost_dual = NAN;
    return true;
  };
  for (int i = 0; i < m; ++i)
    if (!seen[i] && contradiction(i, -1, 0.))
      return true;
  if (!candidates.empty()) {
    M rows = A.transpose();
    rows.prune(0.);
    auto polarity = [&](int i) {
      return M::InnerIterator(rows, i).value() < 0 ? -1. : 1.;
    };
    // Orient each row by its first nonzero so opposite rows sort
    // together. Always require exact agreement, including tiny entries.
    auto less = [&](int i, int j) {
      const auto ni = rows.innerVector(i).nonZeros();
      const auto nj = rows.innerVector(j).nonZeros();
      if (ni != nj)
        return ni < nj;
      const double si = polarity(i), sj = polarity(j);
      M::InnerIterator a(rows, i), c(rows, j);
      for (; a; ++a, ++c) {
        if (a.row() != c.row())
          return a.row() < c.row();
        const double v = si * a.value(), w = sj * c.value();
        if (v != w)
          return v < w;
      }
      return false;
    };
    std::sort(candidates.begin(), candidates.end(), less);
    // Compare the extreme right-hand sides in each group. Adjacent
    // values can agree within tolerance while the extremes disagree.
    for (size_t start = 0; start < candidates.size();) {
      int lo = candidates[start], hi = lo;
      size_t end = start + 1;
      while (end < candidates.size() && !less(lo, candidates[end])) {
        const int j = candidates[end++];
        const double rhs = polarity(j) * b[j];
        if (rhs < polarity(lo) * b[lo])
          lo = j;
        if (rhs > polarity(hi) * b[hi])
          hi = j;
      }
      if (lo != hi && contradiction(hi, lo, polarity(hi) * polarity(lo)))
        return true;
      start = end;
    }
  }
  if (unbounded >= 0) {
    const double step = -1. / q[unbounded];
    if (std::isfinite(step) &&
        std::abs(1. + q[unbounded] * step) <= settings.tol_infeas_rel) {
      s.setZero();
      z.setZero();
      x.setZero();
      x[unbounded] = step;
      stats.status = SolverStatus::DualInfeasible;
      stats.res_dual_inf = 0;
      stats.cost_primal = stats.cost_dual = NAN;
      return true;
    }
  }
  return false;
}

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
  return attempt(system.topLeftCorner(size, size));
}
} // namespace clarabel
