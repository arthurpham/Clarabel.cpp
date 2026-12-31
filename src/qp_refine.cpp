#include "compensated.hpp"
#include "scaling.hpp"
#include <chrono>

namespace clarabel {
namespace {
using namespace detail;
// A component can meet a backward-error tolerance and still have a
// substantial error in original units. Work on a private candidate near
// convergence. The caller checks all original optimality conditions again.
struct QpRefinement {
  const M &P;
  const V &q;
  const M &A;
  const V &b;
  const std::vector<bool> &inequality;
  double tol;

  // Accumulate b - Ax - s and Px + q + A'z without first rounding the
  // large products Ax, Px and A'z to the scale of the data.
  void residuals(const V &x, const V &s, const V &z, V &row, V &gradient,
                 std::vector<CompensatedDot> &work) const {
    for (int i = 0; i < b.size(); ++i)
      work[i] = {b[i], 0.};
    for (int j = 0; j < q.size(); ++j) {
      CompensatedDot g{q[j]};
      for (M::InnerIterator p(P, j); p; ++p)
        g.add(p.value(), x[p.row()]);
      for (M::InnerIterator a(A, j); a; ++a) {
        g.add(a.value(), z[a.row()]);
        work[a.row()].add(-a.value(), x[j]);
      }
      gradient[j] = g.value();
    }
    for (int i = 0; i < b.size(); ++i) {
      work[i].add(-1., s[i]);
      row[i] = work[i].value();
    }
  }

  // A bound that involves just one variable changes only one gradient
  // component. Prefer the correction with the smallest effect on the
  // complementary products, including uncertainty in the stored slack.
  bool adjustBounds(const V &gradient, const V &row, const V &s, V &z) const {
    std::vector<int> counts(b.size());
    for (int k = 0; k < A.nonZeros(); ++k)
      ++counts[A.innerIndexPtr()[k]];
    for (int j = 0; j < q.size(); ++j) {
      if (std::abs(gradient[j]) <= .8 * tol)
        continue;
      int best = -1;
      double proposal = 0., limit = std::numeric_limits<double>::infinity();
      for (M::InnerIterator a(A, j); a; ++a) {
        const int i = a.row();
        if (counts[i] != 1 || !a.value())
          continue;
        const double trial = z[i] - gradient[j] / a.value();
        if (!std::isfinite(trial) || (inequality[i] && trial < 0))
          continue;
        const double cost = std::abs(trial - z[i]) * (s[i] + std::abs(row[i]));
        if (cost < limit) {
          limit = cost;
          best = i;
          proposal = trial;
        }
      }
      if (best < 0)
        return false;
      z[best] = proposal;
    }
    return true;
  }

  // For a large equality even rounding x to binary64 can lose several
  // digits in Ax - b. Minimize the squared equality residual along a
  // coordinate, measuring the actual rounded change in x. Visit columns
  // in short interleaved groups to mix sparsity patterns. Limit each
  // change in the other equations and recheck all rows at the end.
  void balanceEqualities(V &x, V &row) const {
    auto error = [&] {
      double value = 0.;
      for (int i = 0; i < b.size(); ++i)
        if (!inequality[i])
          value = std::max(value, std::abs(row[i]));
      return value;
    };
    if (error() <= tol)
      return;
    constexpr int groupSize = 32;
    const int stride = std::max(1, int(x.size()) / groupSize);
    for (int pass = 0; pass < 3; ++pass) {
      bool changed = false;
      for (int offset = 0; offset < stride; ++offset) {
        for (std::size_t column = offset; column < std::size_t(x.size());
             column += stride) {
          const int j = static_cast<int>(column);
          double slope = 0., norm = 0., cap = 1.;
          for (M::InnerIterator a(A, j); a; ++a)
            if (inequality[a.row()])
              cap = std::max(cap, std::abs(a.value()));
            else {
              slope += row[a.row()] * a.value();
              norm += a.value() * a.value();
            }
          if (!slope || !std::isnormal(norm))
            continue;
          for (M::InnerIterator p(P, j); p; ++p)
            cap = std::max(cap, std::abs(p.value()));
          const double next = x[j] + slope / norm;
          const double delta = next - x[j];
          if (!delta || !(std::abs(delta) * cap <= .25 * tol))
            continue;
          changed = true;
          x[j] = next;
          for (M::InnerIterator a(A, j); a; ++a)
            if (!inequality[a.row()])
              row[a.row()] -= a.value() * delta;
        }
        // Check early after the first groupSize batches on very wide problems.
        if (offset + 1 == groupSize && error() < .5 * tol)
          return;
      }
      if (!changed || error() < .5 * tol)
        return;
    }
  }

  template <class Accept>
  bool improve(const V &x, const V &s, const V &z, KKT &kkt,
               const Scaling &scale, const DefaultSettings<> &opt,
               double remaining, bool project, Accept &&accept) const {
    const auto start = std::chrono::steady_clock::now();
    auto expired = [&] {
      return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                           start)
                 .count() >= remaining;
    };
    const int n = q.size(), m = b.size();
    std::vector<CompensatedDot> work(m);
    V row(m), gradient(n);
    V slack = s, dual = z;
    if (project) {
      // Guess the active set from the smaller of the two complementary
      // variables in equilibrated coordinates. Only change the candidate.
      for (int i = 0; i < m; ++i)
        if (inequality[i]) {
          if (s[i] * scale.e[i] > scale.cost * z[i] / scale.e[i])
            dual[i] = 0.;
          else
            slack[i] = 0.;
        }
    }
    residuals(x, slack, dual, row, gradient, work);
    const bool feasible = row.lpNorm<Eigen::Infinity>() <= tol;
    if (expired())
      return false;
    V point = x;
    if (feasible && gradient.lpNorm<Eigen::Infinity>() <= tol)
      return project && accept(point, slack, dual);

    if (feasible && !project) {
      if (adjustBounds(gradient, row, slack, dual) && !expired() &&
          accept(point, slack, dual))
        return true;
      dual = z;
    }

    // Reuse the last Newton factorization. The diagonal block in the
    // KKT matrix supplies the change in slack. For a large initial slack
    // error, correct the equality rows first and rebuild inequality slacks
    // from the candidate point. After projection include the residuals
    // of any violated inequalities in the next correction.
    V rhs(n + m), step(n + m);
    const bool large = b.lpNorm<Eigen::Infinity>() >
                       tol / (8 * std::numeric_limits<double>::epsilon());
    const auto count = std::min(3u, opt.iterative_refinement_max_iter);
    for (unsigned iter = 0; iter < count && !expired(); ++iter) {
      rhs.head(n).array() = (-scale.cost * scale.d.array()) * gradient.array();
      rhs.tail(m).array() = scale.e.array() * row.array();
      if (!project && !feasible && !iter)
        for (int i = 0; i < m; ++i)
          if (inequality[i])
            rhs[n + i] = 0.;
      try {
        kkt.solveCorrection(rhs, step);
      } catch (Failure &) {
        return false;
      }
      point += scale.d.cwiseProduct(step.head(n));
      dual += scale.e.cwiseProduct(step.tail(m)) / scale.cost;
      if (!point.allFinite() || !dual.allFinite())
        return false;
      if (large) {
        residuals(point, slack, dual, row, gradient, work);
        balanceEqualities(point, row);
      }
      slack = b - A * point;
      for (int i = 0; i < m; ++i) {
        slack[i] = inequality[i] ? std::max(0., slack[i]) : 0.;
        if (inequality[i])
          dual[i] = std::max(0., dual[i]);
      }
      if (expired())
        return false;
      if (project && iter + 1 < count) {
        residuals(point, slack, dual, row, gradient, work);
        if (row.lpNorm<Eigen::Infinity>() > tol ||
            gradient.lpNorm<Eigen::Infinity>() > tol)
          continue;
      }
      if (accept(point, slack, dual))
        return true;
      if (!project && iter + 1 < count)
        residuals(point, slack, dual, row, gradient, work);
    }
    return false;
  }
};
} // namespace
template <>
bool DefaultSolver<double>::accept_correction(V &point, V &slack, V &normal,
                                              const detail::Scaling &sc,
                                              double tau, double kappa,
                                              int degree) {
  const V hessian = P * point, product = A * point;
  auto result = stats;
  const double length = point.norm();
  result.res_primal_inf =
      (A.transpose() * normal).norm() * tau / std::max(1., normal.norm() * tau);
  result.res_dual_inf =
      std::max(hessian.norm() * tau * sc.cost / std::max(1., length * tau),
               (product + slack).norm() * tau /
                   std::max(1., (length + slack.norm()) * tau));
  result.mu = (tau * sc.cost * slack.dot(normal) + kappa) * tau / degree;
  if (!std::isfinite(result.res_primal_inf + result.res_dual_inf + result.mu))
    return false;
  x.swap(point);
  s.swap(slack);
  z.swap(normal);
  if (accept_reduced(result, hessian, product, Reduction::Refinement))
    return true;
  x.swap(point);
  s.swap(slack);
  z.swap(normal);
  return false;
}
template <>
bool DefaultSolver<double>::refine_qp(detail::KKT &kkt,
                                      const detail::Scaling &sc,
                                      const DefaultSettings<> &o, double tau,
                                      double kappa, int degree,
                                      double remaining, bool project) {
  auto accept = [&](V &point, V &slack, V &normal) {
    return accept_correction(point, slack, normal, sc, tau, kappa, degree);
  };
  const QpRefinement refinement{P, q, A, b, inequality, o.tol_feas};
  return refinement.improve(x, s, z, kkt, sc, o, remaining, project, accept);
}
} // namespace clarabel
