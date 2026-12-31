#include "compensated.hpp"
#include "scaling.hpp"
#include <Eigen/LU>
#include <chrono>

namespace clarabel {
namespace {
using namespace detail;
constexpr int maxActiveSystem = 128;

// Take one correction with row pivoting before paying for full
// pivoting. The matrix is symmetric, so the columns of the copy
// can serve as contiguous rows. A dependent column keeps its
// interior-point value (zero correction).
bool tryActiveStep(Eigen::MatrixXd matrix, V &rhs) {
  const int size = matrix.rows();
  if (size > maxActiveSystem)
    return false;
  const double threshold = matrix.cwiseAbs().maxCoeff() *
                           (size * std::numeric_limits<double>::epsilon());
  double *row[maxActiveSystem];
  int variable[maxActiveSystem];
  for (int i = 0; i < size; ++i)
    row[i] = matrix.col(i).data();
  int rank = 0;
  for (int j = 0; j < size; ++j) {
    int pivot = rank;
    for (int i = rank + 1; i < size; ++i)
      if (std::abs(row[i][j]) > std::abs(row[pivot][j]))
        pivot = i;
    const double diagonal = row[pivot][j];
    if (!(std::abs(diagonal) > threshold))
      continue;
    std::swap(row[rank], row[pivot]);
    std::swap(rhs[rank], rhs[pivot]);
    for (int i = rank + 1; i < size; ++i) {
      if (!row[i][j])
        continue;
      const double scale = row[i][j] / diagonal;
      rhs[i] -= scale * rhs[rank];
      for (int k = j + 1; k < size; ++k)
        row[i][k] -= scale * row[rank][k];
    }
    variable[rank++] = j;
  }
  V step = V::Zero(size);
  for (int i = rank - 1; i >= 0; --i) {
    const int j = variable[i];
    double r = rhs[i];
    for (int k = j + 1; k < size; ++k)
      r -= row[i][k] * step[k];
    step[j] = r / row[i][j];
  }
  rhs.swap(step);
  return rank > 0 && rhs.allFinite();
}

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
  // After an active-set solve include inequalities with slacks fixed.
  void balanceEquations(V &x, V &row, bool all = false) const {
    auto error = [&] {
      double value = 0.;
      for (int i = 0; i < b.size(); ++i)
        if (all || !inequality[i])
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
            if (!all && inequality[a.row()])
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
            if (all || !inequality[a.row()])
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

  // Small QPs can afford a pivoted solve of [ P  B' ; B  0 ] with
  // B the tentative binding rows. Compare each complementary pair
  // in the same row units as B. The limit bounds dense storage even
  // when there are more binding constraints than variables.
  template <class Accept, class Expired>
  bool activeSolution(const V &x, const V &s, const V &z,
                      const DefaultSettings<> &opt, bool project,
                      Accept &accept, Expired &expired) const {
    const int n = q.size(), m = b.size();
    V factor = rowMagnitudes(A);
    for (int i = 0; i < m; ++i)
      factor[i] = rowMultiplier(factor[i]);
    std::vector<int> index(m);
    for (int i = 0; i < m; ++i)
      index[i] =
          !inequality[i] || (z[i] > 0. && s[i] * factor[i] <= z[i] / factor[i])
              ? 0
              : -1;
    std::vector<CompensatedDot> work(m);
    V point(n), dual(m), slack(m), row(m), gradient(n);
    const unsigned attempts = opt.iterative_refinement_max_iter;
    // Allow a solve after the last row enters, within the requested
    // refinement budget. Stop if a pivot immediately reverses itself.
    const unsigned limit = project ? 1u : std::min(unsigned(m) + 1, attempts);
    int last = -1;
    for (unsigned pass = 0; pass < limit && !expired(); ++pass) {
      int size = n;
      for (int &i : index)
        if (i >= 0)
          i = size++;
      if (size > maxActiveSystem)
        return false;
      Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(size, size);
      V rhs(size);
      matrix.topLeftCorner(n, n) = P;
      for (int j = 0; j < n; ++j)
        for (M::InnerIterator a(A, j); a; ++a) {
          const int k = index[a.row()];
          if (k >= 0)
            matrix(k, j) = matrix(j, k) = factor[a.row()] * a.value();
        }
      Eigen::FullPivLU<Eigen::MatrixXd> lu;
      int worst = -1;
      auto correct = [&](double retained, bool quick = false) {
        worst = -1;
        if (expired())
          return false;
        if (!retained) {
          point.setZero();
          dual.setZero();
        } else {
          point = retained * x;
          dual = retained * z;
          for (int i = 0; i < m; ++i)
            if (index[i] < 0)
              dual[i] = 0.;
        }
        slack.setZero();
        for (unsigned iter = 0;; ++iter) {
          if (!retained && !iter) {
            row = b;
            gradient = q;
          } else
            residuals(point, slack, dual, row, gradient, work);
          if (iter >= (quick ? 1u : std::min(3u, attempts)))
            break;
          rhs.head(n) = -gradient;
          for (int i = 0; i < m; ++i)
            if (index[i] >= 0)
              rhs[index[i]] = row[i] * factor[i];
          if (rhs.isZero(0.))
            break;
          if (quick) {
            if (!tryActiveStep(matrix, rhs))
              return false;
          } else
            rhs = lu.solve(rhs).eval();
          if (!rhs.allFinite())
            return false;
          point += rhs.head(n);
          for (int i = 0; i < m; ++i)
            if (index[i] >= 0)
              dual[i] += factor[i] * rhs[index[i]];
        }
        if (!row.allFinite() || !dual.allFinite() || !point.allFinite() ||
            !gradient.allFinite() || expired())
          return false;
        double violation = 0.;
        for (int i = 0; i < m; ++i)
          if (inequality[i]) {
            const double error =
                index[i] < 0 ? -row[i] * factor[i] : -dual[i] / factor[i];
            if (error > violation) {
              violation = error;
              worst = i;
            }
            if (index[i] < 0)
              slack[i] = std::max(0., row[i]);
            dual[i] = std::max(0., dual[i]);
          }
        if (accept(point, slack, dual))
          return true;
        if (violation <= tol) {
          residuals(point, slack, dual, row, gradient, work);
          if (row.lpNorm<Eigen::Infinity>() > tol &&
              gradient.lpNorm<Eigen::Infinity>() <= tol) {
            balanceEquations(point, row, true);
            if (!expired() && accept(point, slack, dual))
              return true;
          }
        }
        return false;
      };
      // Preserve the IPM nullspace component first. A single
      // elimination usually suffices. On failure, use complete pivoting
      // and the same factor for successive residual corrections.
      if (!pass && correct(1., true))
        return true;
      if (expired())
        return false;
      lu.compute(matrix);
      const double retained = pass ? 0. : 1.;
      if (correct(retained))
        return true;
      if (lu.rank() < size) {
        // Move toward a basic solution to reduce the size of the
        // free coordinates. Back off toward the interior point if
        // an inactive constraint or rounding prevents acceptance.
        auto approachBasic = [&](bool shifted) {
          if (pass)
            return false;
          if (correct(0.))
            return true;
          // Linear objectives can leave a large nullspace. Search the
          // segment again after shifting, but use the basic solution
          // to choose the next pivot if no trial passes verification.
          const int pivot = worst;
          if (!shifted || !P.nonZeros()) {
            // On a flat LP face, even a feasible point may have a
            // large rounding error in the original row units. Bisect
            // toward the smallest feasible nullspace component instead
            // of always moving back toward the interior point.
            double lower = 0., upper = 1.;
            for (unsigned k = 1; k < std::min(9u, attempts) && !expired();
                 ++k) {
              const double fraction = .5 * (lower + upper);
              if (correct(fraction))
                return true;
              if (worst >= 0 || P.nonZeros())
                lower = fraction;
              else
                upper = fraction;
            }
          }
          if (shifted)
            worst = pivot;
          return false;
        };
        if (approachBasic(false))
          return true;
        // A small positive shift selects a different solution on a
        // degenerate face. Use the square root to keep the direction
        // visible after elimination. Only the correction uses this shift.
        // Residuals and acceptance always use the original equations.
        if (!expired() && opt.static_regularization_enable &&
            opt.static_regularization_constant > 0.) {
          matrix.diagonal().head(n).array() +=
              std::sqrt(opt.static_regularization_constant);
          lu.compute(matrix);
          if (correct(retained) || approachBasic(true))
            return true;
        }
      }
      if (worst < 0 || worst == last)
        return false;
      last = worst;
      // Drop the most negative multiplier or add the most violated row.
      index[worst] = index[worst] < 0 ? 0 : -1;
    }
    return false;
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
    const bool direct = n && n <= 64 && m <= maxActiveSystem;
    if (project && direct &&
        activeSolution(x, s, z, opt, project, accept, expired))
      return true;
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
    const bool accurate = feasible && gradient.lpNorm<Eigen::Infinity>() <= tol;
    if (!project && accurate) {
      // Small equation errors can still move a linear objective by
      // almost the whole gap allowance. Keep a verified point unless
      // polishing also reduces this gap.
      if (!direct || P.nonZeros())
        return false;
      const double cost = q.dot(x), gap = std::abs(cost + b.dot(z));
      if (gap <=
          .5 * std::max(opt.tol_gap_abs, opt.tol_gap_rel * std::abs(cost)))
        return false;
      auto improveGap = [&](V &point, V &slack, V &dual) {
        return std::abs(q.dot(point) + b.dot(dual)) < gap &&
               accept(point, slack, dual);
      };
      return activeSolution(x, s, z, opt, false, improveGap, expired);
    }
    if (!project && direct &&
        activeSolution(x, s, z, opt, project, accept, expired))
      return true;
    V point = x;
    if (accurate)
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
        balanceEquations(point, row);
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
