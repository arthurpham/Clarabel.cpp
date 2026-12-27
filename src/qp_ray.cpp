#include "qp_ray.hpp"
#include "asymmetric.hpp"
#include "compensated.hpp"
#include <Eigen/LU>

namespace clarabel::detail {
namespace {
// Each column of a represents one equation, optionally with a slack.
bool accurate(const M &a, const V &ray, const V *slack, double tol) {
  V residual(a.cols());
  for (int j = 0; j < a.cols(); ++j) {
    CompensatedDot dot;
    if (slack)
      dot.sum = (*slack)[j];
    for (M::InnerIterator it(a, j); it; ++it)
      dot.add(it.value(), ray[it.row()]);
    residual[j] = dot.value();
  }
  return residual.stableNorm() <= tol;
}

// For a primal certificate only the nonnegative rows need sign constraints
// in the projection. Reject a correction that leaves any other dual cone.
bool dualInterior(const std::vector<SupportedConeT<>> &cones, const V &z) {
  // Keep the projection strictly inside the nonlinear dual blocks.
  // A rounded norm or weighted product can put an exterior ray a few
  // ulps inside, even with exact homogeneous equations.
  constexpr double guard = 1e-12;
  Barrier barrier;
  int row = 0;
  for (const auto &cone : cones) {
    const int n = static_cast<int>(cone.dim);
    if (!n)
      continue;
    const auto v = z.segment(row, n);
    row += n;
    switch (cone.kind) {
    case ConeKind::Zero:
    case ConeKind::Nonnegative:
      break;
    case ConeKind::SecondOrder:
      if (!(v[0] > (1 + guard) * v.tail(n - 1).stableNorm()))
        return false;
      break;
    case ConeKind::Exponential:
    case ConeKind::Power: {
      Eigen::Vector3d point = v;
      if (cone.kind == ConeKind::Exponential)
        point[1] -= guard * std::max(std::abs(v[0]), std::abs(v[1]));
      else
        point[2] *= 1 + guard;
      if (!barrier.interior(cone, point, true))
        return false;
      break;
    }
    default:
      return false;
    }
  }
  return true;
}
} // namespace

// Both ordinary products and compensated products must pass. A very
// large slack can otherwise appear to cancel Ax exactly after rounding.
bool validQpRay(const M &P, const V &q, const M &A, const V &b, bool primal,
                const V &ray, const V &slack, double tol) {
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
         accurate(A.transpose(), ray, &slack, tol);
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
            !validQpRay(P, q, A, b, primal, ray, slack, tol))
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
        if (!consistent || (cones && (!dualInterior(*cones, ray) ||
                                      !dualInterior(*cones, ray - update))))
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
