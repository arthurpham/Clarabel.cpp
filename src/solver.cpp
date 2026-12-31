// Adapted from Clarabel.rs default solver, Copyright 2022 University of
// Oxford Control Group, Apache-2.0.
#include "conic.hpp"
#include "qp_ray.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
namespace clarabel {
using namespace detail;
using Status = SolverStatus;
namespace {
constexpr unsigned stallThreshold = 32;
bool finite(const M &a) { return finiteEntries(a.valuePtr(), a.nonZeros()); }
template <class Derived> double norm2(const Eigen::MatrixBase<Derived> &a) {
  const double n = a.norm();
  return std::isfinite(n) && n > 0 ? n : (a.size() ? a.stableNorm() : 0);
}
struct Step {
  V x, z, s;
  double tau, kappa, alpha;
};
// Both products are needed at the same iterate. Walk each CSC column
// once, retaining the accumulation order of the two separate products.
void constraintProducts(const M &a, const V &x, const V &z, V &ax, V &atz) {
  ax.setZero();
  const int *cols = a.outerIndexPtr(), *rows = a.innerIndexPtr();
  const double *values = a.valuePtr();
  for (int j = 0; j < a.cols(); ++j) {
    double dot = 0;
    const double xj = x[j];
    for (int k = cols[j]; k < cols[j + 1]; ++k) {
      const double v = values[k];
      const int i = rows[k];
      ax[i] += v * xj;
      dot += v * z[i];
    }
    atz[j] = dot;
  }
}
} // namespace
template <>
DefaultSolver<double>::DefaultSolver(
    const M &p, const V &linear, const M &a, const V &rhs,
    const std::vector<SupportedConeT<double>> &cones, DefaultSettings<> opt)
    : DefaultSolver(p, linear, a, rhs, cones, std::move(opt), get_infinity()) {}

template <>
DefaultSolver<double>::DefaultSolver(
    const M &p, const V &linear, const M &a, const V &rhs,
    const std::vector<SupportedConeT<double>> &cones, DefaultSettings<> opt,
    double bound)
    : A(a), q(linear), b(rhs), x(V::Zero(q.size())), z(V::Zero(b.size())), s(z),
      settings(opt), infinity_limit(bound), cone_specs(cones) {
  if (!q.size() || p.cols() != q.size() || p.rows() != q.size() ||
      A.cols() != q.size() || A.rows() != b.size())
    throw std::invalid_argument("QP dimensions");
  if (q.size() > std::numeric_limits<int>::max() - b.size())
    throw std::invalid_argument("KKT dimension exceeds sparse index range");
  inequality.reserve(b.size());
  for (const auto &cone : cones) {
    validate_cone(cone);
    if (cone.dim && cone.kind != ConeKind::Zero &&
        cone.kind != ConeKind::Nonnegative)
      conic = true;
    if (cone.dim > size_t(b.size()) - inequality.size())
      throw std::invalid_argument("cone size");
    inequality.insert(inequality.end(), cone.dim,
                      cone.kind == ConeKind::Nonnegative);
  }
  if (inequality.size() != size_t(b.size()))
    throw std::invalid_argument("cone coverage");
  A.makeCompressed();
  P = p.selfadjointView<Eigen::Upper>();
  if (opt.input_sparse_dropzeros) {
    const auto oldP = P.nonZeros(), oldA = A.nonZeros();
    P.prune(0.);
    A.prune(0.);
    dropped_zeros = P.nonZeros() != oldP || A.nonZeros() != oldA;
  }
  for (double &v : b)
    v = std::min(v, bound);
  if (!finite(P) || !finite(A) || !finiteEntries(q.data(), q.size()) ||
      !finiteEntries(b.data(), b.size()))
    throw std::invalid_argument("nonfinite QP data");
  validate_settings(opt);
}

void detail::validate_settings(const DefaultSettings<> &opt) {
  if (opt.chordal_decomposition_merge_method != "clique_graph" &&
      opt.chordal_decomposition_merge_method != "parent_child" &&
      opt.chordal_decomposition_merge_method != "none")
    throw std::invalid_argument("invalid clique merge method");
  if (!opt.direct_kkt_solver ||
      (opt.direct_solve_method != "qdldl" && opt.direct_solve_method != "auto"))
    throw std::invalid_argument("unsupported linear solver");
  if (!(opt.max_step_fraction > 0 && opt.max_step_fraction < 1 &&
        opt.equilibrate_min_scaling > 0 && opt.equilibrate_min_scaling <= 1 &&
        opt.equilibrate_max_scaling >= 1 && opt.time_limit >= 0 &&
        opt.linesearch_backtrack_step > 0 &&
        opt.linesearch_backtrack_step < 1 && opt.min_switch_step_length >= 0 &&
        opt.min_switch_step_length <= 1 && opt.min_terminate_step_length >= 0 &&
        opt.min_terminate_step_length <= 1))
    throw std::invalid_argument("invalid solver settings");
  for (double value :
       {opt.tol_feas, opt.tol_gap_abs, opt.tol_gap_rel, opt.tol_infeas_abs,
        opt.tol_infeas_rel, opt.reduced_tol_feas, opt.reduced_tol_gap_abs,
        opt.reduced_tol_gap_rel, opt.reduced_tol_infeas_abs,
        opt.reduced_tol_infeas_rel, opt.static_regularization_constant,
        opt.static_regularization_proportional, opt.dynamic_regularization_eps,
        opt.dynamic_regularization_delta, opt.iterative_refinement_abstol,
        opt.iterative_refinement_reltol, opt.iterative_refinement_stop_ratio}) {
    if (!std::isfinite(value) || value < 0)
      throw std::invalid_argument("invalid tolerance or regularization");
  }
  if (!(opt.tol_ktratio > 0 && opt.tol_ktratio < 1 &&
        opt.reduced_tol_ktratio > 0 && opt.reduced_tol_ktratio < 1 &&
        std::isfinite(opt.equilibrate_max_scaling)))
    throw std::invalid_argument("invalid scaling or kappa/tau tolerance");
}
template <>
DefaultSolver<double>::Retry
DefaultSolver<double>::solve_ipm(IpmMode, double, const DefaultSettings<> &,
                                 bool);
template <> void DefaultSolver<double>::solve() { solve_impl(true); }
template <> void DefaultSolver<double>::solve_impl(bool original) {
  auto start = std::chrono::steady_clock::now();
  auto elapsed = [&] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         start)
        .count();
  };
  stats = {};
  auto &I = stats;
  const auto &o = settings;
  const int n = q.size(), m = b.size();
  // Eliminate only unbounded nonnegative rows. Retain the original data
  // for repeated solves and restore solution vectors in input row order.
  const double bound = infinity_limit;
  const double cutoff =
      bound * (1 - 10 * std::numeric_limits<double>::epsilon());
  if (o.presolve_enable && m && b.maxCoeff() > cutoff) {
    auto cones = cone_specs;
    std::vector<int> index(m);
    int row = 0, kept = 0;
    for (auto &cone : cones) {
      const size_t end = row + cone.dim;
      for (; size_t(row) < end; ++row) {
        if (cone.kind == ConeKind::Nonnegative && b[row] > cutoff) {
          index[row] = -1;
          --cone.dim;
        } else {
          index[row] = kept++;
        }
      }
    }
    if (kept != m) {
      M reduced(kept, n);
      reduced.reserve(A.nonZeros());
      for (int j = 0; j < n; ++j) {
        reduced.startVec(j);
        for (M::InnerIterator it(A, j); it; ++it)
          if (index[it.row()] >= 0)
            reduced.insertBack(index[it.row()], j) = it.value();
      }
      reduced.finalize();
      V rhs(kept);
      for (int i = 0; i < m; ++i)
        if (index[i] >= 0)
          rhs[index[i]] = b[i];
      DefaultSolver<> sub(P, q, reduced, rhs, cones, o, bound);
      sub.settings.presolve_enable = false;
      sub.settings.time_limit = std::max(0., o.time_limit - elapsed());
      if (termination_callback)
        sub.termination_callback = std::ref(termination_callback);
      sub.output = output;
      sub.solve_impl(original);
      I = sub.stats;
      x = sub.x;
      for (int i = 0; i < m; ++i) {
        s[i] = index[i] < 0 ? bound : sub.s[index[i]];
        z[i] = index[i] < 0 ? 0 : sub.z[index[i]];
      }
      I.solve_time = elapsed();
      return;
    }
  }
  if (conic && o.chordal_decomposition_enable &&
      std::any_of(cone_specs.begin(), cone_specs.end(),
                  [](const auto &c) {
                    return c.kind == ConeKind::PSDTriangle && c.order > 1;
                  }) &&
      solve_chordal())
    return;
  // A sparse projection and a second problem setup only pay off for
  // substantial reductions. Leave callbacks on the original iterates.
  if (conic && o.presolve_enable && !termination_callback && !o.verbose &&
      o.max_iter && elapsed() < o.time_limit) {
    const bool largeTail = m >= 64 && std::any_of(
        cone_specs.begin(), cone_specs.end(), [](const auto &c) {
          return (c.kind == ConeKind::SecondOrder && c.dim >= 18) ||
                 (c.kind == ConeKind::GenPower &&
                  c.dim - c.alpha.size() >= 17);
        });
    if ((o.max_iter >= 8 && o.min_terminate_step_length < o.max_step_fraction &&
         solve_linear_slices(elapsed())) ||
        (largeTail ? solve_reduced_tails(elapsed())
                   : cone_specs.size() >= 16 && solve_envelopes(elapsed()))) {
      I.solve_time = elapsed();
      return;
    }
  }
  // Check exact contradictions before a small relative residual can
  // mask them, including on the direct small equality path.
  const bool equalities =
      !conic &&
      std::none_of(cone_specs.begin(), cone_specs.end(), [](const auto &c) {
        return c.dim && c.kind != ConeKind::Zero;
      });
  const bool checkEarly = original && !conic && o.presolve_enable &&
                          !termination_callback && !o.verbose && o.max_iter &&
                          elapsed() < o.time_limit;
  if (checkEarly && qp_certificate(equalities)) {
    I.linsolver.name = "presolve";
    I.solve_time = elapsed();
    return;
  }
  // At a proposed optimum, slacks narrow the search for inconsistent
  // rows. A failed or approximate solve can also benefit from an exact
  // certificate. Never search a shifted subproblem or override a stop.
  auto finish = [&] {
    if (original && !conic && n + m <= 64 && n >= 2 && m >= 3) {
      const bool optimum =
          I.status == Status::Solved || I.status == Status::AlmostSolved;
      const bool recover = checkEarly && I.status != Status::MaxTime &&
                           I.status != Status::DualInfeasible &&
                           I.status != Status::AlmostDualInfeasible &&
                           elapsed() < o.time_limit;
      if ((optimum || recover) &&
          threeRowRay(A, b, inequality, o,
                      I.status == Status::Solved ? &s : nullptr, z)) {
        x.setZero();
        s.setZero();
        I.status = Status::PrimalInfeasible;
        I.res_primal_inf = 0.;
        I.cost_primal = I.cost_dual = NAN;
      }
    }
    I.solve_time = elapsed();
  };
  if (!conic && o.presolve_enable &&
      (n >= 64 || m >= 64 ||
       (m && P.nonZeros() <= n && A.nonZeros() / m < 2 &&
        b.lpNorm<Eigen::Infinity>() > std::sqrt(o.equilibrate_max_scaling))) &&
      !termination_callback && !o.verbose && o.max_iter &&
      elapsed() < o.time_limit && solve_reduced(elapsed())) {
    return finish();
  }
  if (checkEarly && !equalities && n + m <= 64 && n <= 32 && P.nonZeros() &&
      o.max_iter >= 8 && o.min_terminate_step_length < o.max_step_fraction &&
      elapsed() < o.time_limit && solve_small_active()) {
    return finish();
  }
  if (!conic && o.presolve_enable && m > 0 && m <= n && n <= 64 &&
      !termination_callback && !o.verbose && o.max_iter &&
      elapsed() < o.time_limit && equalities && solve_small_equalities()) {
    return finish();
  }
  // An equality QP can converge at initialization. If the narrow
  // ordering misses the original-unit checks, release its factors
  // and initialize with AMD before taking any IPM steps. Preserve
  // the time budget and never replay an observed initial iterate.
  const auto mode = !termination_callback && !o.verbose ? IpmMode::Automatic
                                                        : IpmMode::Standard;
  auto next = solve_ipm(mode, elapsed(), o, original);
  if (next == Retry::Ordering) {
    if (elapsed() >= o.time_limit) {
      I.status = Status::MaxTime;
      I.solve_time = elapsed();
      return;
    }
    const auto count = I.iterations;
    I = {};
    I.iterations = count;
    next = solve_ipm(IpmMode::Standard, elapsed(), o, original);
  }
  // Standard primal-dual steps cannot produce an infeasibility
  // certificate. If they stall, release the factorization before
  // re-entering the embedding with the original scaling and budget.
  if (next == Retry::Embedding && I.iterations < o.max_iter &&
      elapsed() < o.time_limit) {
    const auto count = I.iterations;
    I = {};
    I.iterations = count + 1;
    next = solve_ipm(IpmMode::Standard, elapsed(), o, original);
  }
  // Keep the iteration and time budgets across recovery attempts. A
  // second stall can require scaling the RHS on QPs or geometric
  // backtracking on an asymmetric cone approaching a ray.
  const bool small = next == Retry::SmallConic;
  // Close to a singular cone face a near-boundary step can lose the
  // accuracy needed by the next scaling. Leave room for a shorter step
  // on the final small-system retry.
  const double dampedStep = small ? .8 : .95;
  bool keepRetryShift = false;
  // Packed PSD matrices can exceed the small-cone row limit even
  // when there are only a few independent active faces. Try just
  // the local Newton correction in this case, without a restart.
  const bool facesOnly =
      conic && next == Retry::Done && I.status == Status::AlmostSolved &&
      cone_specs.size() > size_t(n) &&
      std::any_of(cone_specs.begin(), cone_specs.end(), [](const auto &c) {
        return c.kind == ConeKind::PSDTriangle;
      });
  for (int pass = 0;
       (small || next == Retry::Recovery || facesOnly) && pass < 2 &&
       I.iterations < o.max_iter && elapsed() < o.time_limit;
       ++pass) {
    const bool ray = I.status == Status::AlmostPrimalInfeasible ||
                     I.status == Status::AlmostDualInfeasible;
    // Row scaling can resolve a stalled approximate QP certificate.
    // Leave observed solves and short remaining budgets uninterrupted.
    const bool qpRay = ray && !conic && !termination_callback && !o.verbose &&
                       o.max_iter - I.iterations > stallThreshold;
    if (I.status != Status::NumericalError &&
        I.status != Status::InsufficientProgress &&
        I.status != Status::AlmostSolved && !(conic && ray) && !qpRay)
      break;
    if (pass && conic &&
        (small ? o.max_step_fraction <= dampedStep : I.ktratio <= 1))
      break;
    const bool conservative = (conic && ray && !small) || pass;
    // For overdetermined active faces, first try a few Newton corrections.
    // Keep callbacks on the ordinary iterates and charge every correction
    // to the same iteration and time budgets as the restart.
    if (conic && !conservative && !termination_callback && !o.verbose &&
        I.ktratio <= 1 && I.res_primal <= o.reduced_tol_feas &&
        I.res_dual <= o.reduced_tol_feas && o.max_iter - I.iterations >= 3) {
      if (polish_active(elapsed()) || I.iterations >= o.max_iter ||
          elapsed() >= o.time_limit) {
        I.solve_time = elapsed();
        return;
      }
    }
    if (facesOnly)
      break;
    // Count each initialization as a fresh iterate so callbacks
    // and both resource limits remain continuous across the restart.
    const auto previous = I;
    V oldX, oldS, oldZ;
    const bool preserve = I.status == Status::AlmostSolved || ray;
    if (preserve) {
      oldX = x;
      oldS = s;
      oldZ = z;
    }
    I = {};
    I.iterations = previous.iterations + 1;
    auto retry = o;
    // On a final scaling attempt, leave room for multipliers that
    // otherwise approach the boundary before the ray is accurate.
    if (qpRay && pass)
      retry.max_step_fraction = std::min(o.max_step_fraction, dampedStep);
    // A small persistent primal residual, or a stalled embedding with
    // kappa > tau, can signal cancellation in the Newton step. Start
    // recovery with the signed retry shift. Refinement still uses the
    // unshifted system and the ray must pass the original checks.
    const bool weakPrimal = !pass && previous.res_primal <= o.tol_feas &&
                            previous.res_dual < previous.res_primal;
    const bool stalledRay =
        !termination_callback && !o.verbose && previous.ktratio > 1.;
    if (!conic && previous.iterations >= stallThreshold &&
        (keepRetryShift || weakPrimal || stalledRay) &&
        o.static_regularization_enable && o.dynamic_regularization_enable) {
      // Changing the RHS scaling on the last attempt should not undo
      // the pivot safeguard selected on the first attempt.
      keepRetryShift = true;
      retry.static_regularization_constant =
          std::max(o.static_regularization_constant, KKT::retryShift);
    }
    // When multiple cone faces are active, even moderate differences
    // in the equilibration factors can magnify cancellation. Start
    // recovery in original units with unchanged tolerances.
    if (conic && (small || !conservative)) {
      retry.equilibrate_enable = false;
      // On small sparse systems first change only the scaling. A shorter
      // step can stall unnecessarily on a mixed cone boundary.
      if (!small || pass) {
        retry.max_step_fraction = std::min(o.max_step_fraction, dampedStep);
        // A nearly singular face can magnify cancellation in the
        // Schur complement. Retry with scaling, a stronger signed
        // shift and a shorter step. Refine against the unshifted KKT.
        if (small && pass && previous.status == Status::AlmostSolved &&
            o.static_regularization_enable && o.dynamic_regularization_enable &&
            o.iterative_refinement_enable && o.iterative_refinement_max_iter) {
          retry.equilibrate_enable = true;
          retry.max_step_fraction = std::min(o.max_step_fraction, .7);
          retry.static_regularization_constant =
              std::max(o.static_regularization_constant,
                       8 * std::sqrt(std::numeric_limits<double>::epsilon()));
        }
      } else if (o.max_step_fraction > dampedStep &&
                 o.max_iter - I.iterations >= 2 * stallThreshold) {
        // An unscaled iterate may keep making tiny improvements without
        // reaching a certificate. Reserve iterations for a damped retry.
        retry.max_iter = I.iterations + (o.max_iter - I.iterations) / 2;
      }
    }
    const auto attempt = pass && !conic ? IpmMode::ScaleRhs : IpmMode::Recovery;
    const auto result = solve_ipm(attempt, elapsed(), retry, original);
    if (!conic)
      next = result;
    // Only the local attempt reached its limit. The outer loop still
    // enforces both caller-supplied budgets before the next attempt.
    if (I.status == Status::MaxIterations && retry.max_iter < o.max_iter)
      I.status = Status::InsufficientProgress;
    // Two inconsistent rows can differ by less than tol_feas. A retry
    // that appears feasible must not erase the separating direction.
    const auto target = previous.status == Status::AlmostPrimalInfeasible
                            ? Status::PrimalInfeasible
                            : Status::DualInfeasible;
    if ((qpRay && I.status != target) ||
        (preserve && (I.status == Status::NumericalError ||
                      I.status == Status::InsufficientProgress ||
                      I.status == Status::MaxTime ||
                      I.status == Status::MaxIterations))) {
      const auto count = I.iterations;
      I = previous;
      I.iterations = count;
      x.swap(oldX);
      z.swap(oldZ);
      s.swap(oldS);
    }
    if (conservative)
      break;
  }
  // Observers see the ordinary iterates. If the early check was skipped,
  // still validate a proposed optimum, including at a zero iteration limit.
  if (original && !checkEarly && !conic &&
      I.status != Status::CallbackTerminated &&
      (I.status == Status::Solved || I.status == Status::AlmostSolved ||
       (equalities && o.presolve_enable && o.max_iter &&
        elapsed() < o.time_limit)))
    qp_certificate(equalities);
  finish();
}

template <>
DefaultSolver<double>::Retry
DefaultSolver<double>::solve_ipm(IpmMode mode, double alreadyElapsed,
                                 const DefaultSettings<> &o, bool original) {
  const auto start = std::chrono::steady_clock::now();
  auto elapsed = [&] {
    return alreadyElapsed +
           std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
               .count();
  };
  auto &I = stats;
  // An unsuccessful presolve can consume iterations before the first
  // full solve. Only explicit restarts change the IPM strategy.
  const auto first = I.iterations;
  const int n = q.size(), m = b.size();
  M H = P, B = A;
  V g = q, f = b;
  const std::vector<bool> noFlags;
  const bool smallQp = n <= 64 && m <= 128;
  V scaleRows;
  double maxEntry = 0.;
  // A recession direction can violate a tiny row despite meeting
  // the absolute residual tolerance. When the problem is large, scan
  // the contiguous values before allocating a vector of row maxima.
  if (!conic && original && o.equilibrate_enable && o.equilibrate_max_iter &&
      o.equilibrate_max_scaling > 1. && A.nonZeros() &&
      std::any_of(cone_specs.begin(), cone_specs.end(),
                  [](const auto &c) {
                    return c.dim && c.kind == ConeKind::Nonnegative;
                  }) &&
      (smallQp ||
       A.coeffs().abs().minCoeff() <= 1. / o.equilibrate_max_scaling))
    scaleRows = normalizeWeakRows(
        B, f, o.equilibrate_max_scaling,
        mode == IpmMode::Recovery || mode == IpmMode::ScaleRhs, maxEntry);
  if (!smallQp && !scaleRows.size())
    maxEntry = 0.;
  // Keep the unit change on the final RHS recovery too. Otherwise
  // a tiny positive bound can disappear from the recession test.
  const bool restart = (mode == IpmMode::Recovery && !scaleRows.size()) ||
                       mode == IpmMode::ScaleRhs;
  const bool rowOnly = restart && !conic;
  Scaling sc(H, g, B, f, o, conic ? noFlags : inequality, rowOnly,
             mode == IpmMode::ScaleRhs);
  if (scaleRows.size())
    sc.e.array() *= scaleRows.array();
  const bool extremeScale =
      scaleRows.size() &&
      sc.e.maxCoeff() > std::sqrt(std::numeric_limits<double>::max());
  ConeSystem cones;
  V h = V::Zero(m), constant(n + m);
  int degree = 1;
  if (conic)
    cones.setup(cone_specs, B, f, sc.e, h, degree);
  constant << -g, f;
  x.setZero();
  s.setZero();
  z.setZero();
  const double normb = m ? b.lpNorm<Eigen::Infinity>() : 0,
               normq = q.lpNorm<Eigen::Infinity>();
  // Read whole runs from the cone list, including adjacent linear blocks.
  std::vector<std::pair<int, int>> ranges, linearRows;
  int row = 0;
  for (const auto &cone : cone_specs) {
    const int count = static_cast<int>(cone.dim);
    if (!count)
      continue;
    auto append = [&](auto &runs) {
      if (!runs.empty() && runs.back().first + runs.back().second == row)
        runs.back().second += count;
      else
        runs.emplace_back(row, count);
    };
    if (conic && (cone.kind == ConeKind::Zero || cone.kind == ConeKind::Nonnegative))
      append(linearRows);
    if (cone.kind == ConeKind::Nonnegative) {
      append(ranges);
      if (!conic) {
        h.segment(row, count).setOnes();
        degree += count;
      }
    }
    row += count;
  }
  const bool mixed = !conic && !ranges.empty();
  // Reserve a full stall window for each pass. Observers keep the
  // ordinary iteration trace and custom limits keep their budget.
  const bool qpRecovery = mixed && !termination_callback && !o.verbose &&
                          o.max_iter - first >= 2 * stallThreshold;
  // Keep the ordinary ordering and refinement on row-only retries and when
  // the user has disabled the numerical safeguards.
  const bool fastQp =
      (!restart && (mode == IpmMode::Automatic || scaleRows.size())) &&
      qpRecovery && o.equilibrate_enable && o.equilibrate_max_iter &&
      o.static_regularization_enable && o.dynamic_regularization_enable &&
      o.iterative_refinement_enable && o.iterative_refinement_max_iter;
  KKT kkt(H, B, o, I, cones.pattern,
          mode == IpmMode::Automatic && !conic && ranges.empty(),
          fastQp ? inequality : noFlags);
  // A tail rotation preserves the objective and inner products.
  // An envelope adds auxiliary rows whose errors need not appear
  // in the original problem. Check that reduction after lifting.
  const bool checkCones = conic && (original || !cones.onlyExponential);
  const bool denseAsymmetric =
      kkt.denseTriples() && (cones.onlyPower || cones.onlyExponential);
  // On large dense certificate retries keep equilibration enabled.
  // Geometric steps can help when the homogeneous scale tends to zero.
  const bool refineCorrector =
      denseAsymmetric && (!restart || !o.equilibrate_enable);
  // Keep the mixed equality/inequality initialization unchanged.
  // Overdetermined inequality QPs can also use the normwise test for
  // early predictors after initialization. This does not change the
  // outer checks on the original equations.
  const bool mixedInit = mixed && !restart && degree <= m;
  bool normwise = mixedInit || (fastQp && m > n && H.nonZeros());
  // Large equality rows can make refinement of the constant homogeneous
  // direction expensive near convergence. Require a large RHS even
  // after equilibration. A change of row units alone should not
  // enable this step. Ignore loose upper bounds.
  // Keep the full embedding if rounding a slack alone could exceed tol.
  const double rhsLimit = o.tol_feas / std::numeric_limits<double>::epsilon();
  bool largeEquality = false;
  if (fastQp && original && mixedInit && normb <= rhsLimit &&
      normb > rhsLimit / 8)
    for (int i = 0; i < m && !largeEquality; ++i)
      largeEquality = !inequality[i] && std::abs(b[i]) > rhsLimit / 8 &&
                      std::abs(f[i]) > o.equilibrate_max_scaling;
  // Small conic systems can also stall near a face or a separating ray.
  // Leave observed iterations and short custom budgets uninterrupted.
  const bool smallConic = conic && !termination_callback && !o.verbose &&
                          o.max_iter - first >= 2 * stallThreshold &&
                          n <= 128 && m <= 128 - n;
  const bool canRestart = !restart && (mixed || denseAsymmetric || smallConic) &&
                          o.equilibrate_enable && o.equilibrate_max_iter;
  const bool retryRows = qpRecovery && mode == IpmMode::Recovery;
  double best = std::numeric_limits<double>::infinity();
  unsigned lastProgress = 0;
  double objectiveScale = 1;
  I.sigma = 1;
  auto meetsTolerance = [&](double feasibility, double absolute,
                            double relative) {
    // A small gap can hide a large slack-multiplier product when the
    // constraint residual is tiny but its multiplier is large.
    return I.ktratio <= 1 &&
           std::max(I.res_primal, I.res_dual) <= feasibility &&
           std::max(I.gap_abs, s.dot(z)) <=
               std::max(absolute, relative * objectiveScale);
  };
  bool reducedFeasible = false;
  auto reducedStatus = Status::Unsolved;
  bool validIterate = false;
  // Reserve a full stall window for a return to the embedding. Never
  // switch again after a restart or during an observed iteration trace.
  const bool allowFixedTau = sc.positiveStandard && !restart && !first &&
                             o.presolve_enable && o.max_step_fraction >= .9 &&
                             o.max_iter >= 2 * stallThreshold &&
                             !termination_callback && !o.verbose;
  bool fixedTau = false;
  // An equality QP has a linear optimality system. If its initial
  // factorization fails or the initial point misses the original-unit
  // checks, try a pivoted solve before entering the embedding.
  auto recover = [&] {
    return !conic && ranges.empty() && m && I.iterations == first &&
           o.presolve_enable && !o.verbose && !termination_callback &&
           first < o.max_iter && elapsed() < o.time_limit &&
           recover_equalities();
  };
  try {
    V X(n), Z(m), S(m);
    if (conic) {
      X.setZero();
      S = h;
      cones.initialize(S, Z);
    } else if (!restart && mixed && ranges.size() == 1 &&
               ranges.front().second == m && f.minCoeff() >= 0 &&
               H.nonZeros() && H.coeffs().abs().maxCoeff() <
                   std::sqrt(std::numeric_limits<double>::epsilon()) *
                       g.lpNorm<Eigen::Infinity>()) {
      // If the scaled objective is almost linear and zero is feasible,
      // the initial least-squares solve can move far along nearly flat
      // directions. Start at the origin with strictly positive slacks.
      X.setZero();
      S = f.array() + 1;
      Z.setOnes();
    } else {
      // For a purely quadratic objective a large equality RHS can make
      // the initial least-squares point violate the lower bounds by
      // the same scale. Penalize bound residuals more heavily in this
      // first system. The subsequent Newton systems use the actual s/z.
      double initialRatio = 1;
      if (mixedInit && o.equilibrate_enable && o.equilibrate_max_iter &&
          H.nonZeros() && H.nonZeros() < n && g.isZero(0) && f.minCoeff() >= 0 &&
          f.maxCoeff() > std::sqrt(o.equilibrate_max_scaling)) {
        initialRatio = std::max(o.equilibrate_min_scaling, 1 / f.maxCoeff());
        h *= initialRatio;
      }
      kkt.factor(h, {}, rowOnly, mixedInit);
      V init = kkt.solve(constant);
      X = init.head(n);
      Z = init.tail(m);
      S.setZero();
      double shiftS = 0, shiftZ = 0;
      for (auto [i, count] : ranges) {
        const auto part = Z.segment(i, count);
        shiftS = std::max(shiftS, 1 + initialRatio * part.maxCoeff());
        shiftZ = std::max(shiftZ, 1 - part.minCoeff());
      }
      // A large common shift can make the initial complementarity
      // scale as the product of two outliers. When both shifts exceed
      // the equilibration range, limit this growth on rebalanced QPs
      // and when the equality multipliers dominate the dual scale.
      const double limit = o.equilibrate_max_scaling;
      const bool clip =
          mixedInit && o.equilibrate_enable && o.equilibrate_max_iter &&
          std::min(shiftS, shiftZ) > limit &&
          (sc.balanced || Z.lpNorm<Eigen::Infinity>() >
                              std::sqrt(limit) * std::max(shiftS, shiftZ));
      for (auto [i, count] : ranges) {
        S.segment(i, count).array() =
            shiftS - initialRatio * Z.segment(i, count).array();
        if (clip)
          // Floor each multiplier at the geometric mean of the
          // ordinary unit margin and the full global shift.
          Z.segment(i, count) = Z.segment(i, count).cwiseMax(std::sqrt(shiftZ));
        else
          Z.segment(i, count).array() += shiftZ;
      }
    }
    // Keep heap allocations out of the polyhedral iteration. Reuse the
    // residual vectors after the original-unit termination tests.
    V px(n), ax(m), atz(n), w(n + m), rx(n), diff(n), temp(n);
    V offset(m), rhs(n + m), v(n + m);
    Step affine, d;
    // Ruiz scaling preserves the sparsity pattern of P. A complete
    // diagonal puts its values in vector order in both P and H.
    // Check column offsets as well as row indices before mapping it.
    bool diagonal = H.nonZeros() == n;
    if (diagonal)
      for (int j = 0; j < n; ++j)
        if (H.outerIndexPtr()[j] != j || H.innerIndexPtr()[j] != j) {
          diagonal = false;
          break;
        }
    // Otherwise cache nonempty columns when most are empty.
    std::vector<int> active;
    if (!diagonal && n >= 64 && H.nonZeros() && H.nonZeros() < 4 * int64_t(n)) {
      for (int j = 0; j < n; ++j) {
        if (H.outerIndexPtr()[j + 1] != H.outerIndexPtr()[j]) {
          active.push_back(j);
          if (active.size() > size_t(n) / 4) {
            active.clear();
            break;
          }
        }
      }
    }
    auto multiply = [&](const M &matrix, const auto &u, V &out) {
      if (diagonal) {
        out.array() =
            Eigen::Map<const V>(matrix.valuePtr(), n).array() * u.array();
        return;
      }
      if (active.empty()) {
        out.noalias() = matrix * u;
        return;
      }
      out.setZero();
      auto *y = out.data();
      const auto *r = matrix.innerIndexPtr();
      const auto *col = matrix.outerIndexPtr();
      const auto *a = matrix.valuePtr();
      for (int j : active) {
        const double t = u[j];
        for (int p = col[j]; p < col[j + 1]; ++p)
          y[r[p]] += a[p] * t;
      }
    };
    double tau = 1, kappa = 1;
    bool reduceCentering = false;
    bool triedProjection = false, triedActive = false;
    for (;; ++I.iterations) {
      validIterate = false;
      if (!(tau > 0 && (fixedTau || kappa > 0)))
        throw Failure{};
      if (extremeScale) {
        // A normalized multiplier may exceed the binary64 range.
        // Divide before applying an extreme row scale and keep the
        // previous iterate if the result is still unrepresentable.
        ax = sc.e.cwiseProduct(Z / (tau * sc.cost));
        if (!ax.allFinite())
          throw Failure{};
        z.swap(ax);
      } else {
        z = sc.e.cwiseProduct(Z) / (tau * sc.cost);
      }
      x = sc.d.cwiseProduct(X) / tau;
      s = S.cwiseQuotient(sc.e) / tau;
      multiply(P, x, px);
      constraintProducts(A, x, z, ax, atz);
      ax += s;
      double quad = .5 * x.dot(px), qx = q.dot(x), bz = b.dot(z);
      I.cost_primal = quad + qx;
      I.cost_dual = -quad - bz;
      I.gap_abs = std::abs(I.cost_primal - I.cost_dual);
      objectiveScale = std::max(
          1., std::min(std::abs(I.cost_primal), std::abs(I.cost_dual)));
      I.gap_rel = I.gap_abs / objectiveScale;
      const double nx = norm2(x), ns = norm2(s), nz = norm2(z);
      const double npx = norm2(px), nax = norm2(ax), natz = norm2(atz);
      const double primal = norm2(ax - b), dual = norm2(px + q + atz);
      I.res_primal = primal / std::max(1., normb + nx + ns);
      I.res_dual = dual / std::max(1., normq + nx + nz);
      // Undo equilibration, keeping the homogeneous scale for ray residuals.
      I.res_primal_inf = natz * tau / std::max(1., nz * tau);
      I.res_dual_inf = std::max(npx * tau * sc.cost / std::max(1., nx * tau),
                                nax * tau / std::max(1., (nx + ns) * tau));
      // For a positive-cost QP on the nonnegative orthant the objective
      // is bounded below. Once feasibility and the gap are close, fix
      // tau and finish with ordinary primal-dual Newton steps. This
      // avoids a second predictor RHS and both Schur products.
      if (allowFixedTau && !fixedTau && I.iterations < stallThreshold &&
          kappa <= tau &&
          std::max({I.gap_rel, I.res_dual, I.res_primal}) < .1) {
        fixedTau = true;
        kappa = 0;
      }
      I.mu = (S.dot(Z) + tau * kappa) / (degree - int(fixedTau));
      // Large initial complementarity after reducing the linear cost can
      // cause repeated centering steps with little decrease in the gap.
      // Aim for a smaller fraction of the current complementarity in
      // this case. Keep the usual centering on recovery.
      if (I.iterations == first && mixedInit && sc.balanced &&
          I.mu > std::sqrt(o.equilibrate_max_scaling))
        reduceCentering = g.lpNorm<Eigen::Infinity>() < 1;
      I.solve_time = elapsed();
      I.ktratio = kappa / tau;
      if (!std::isfinite(I.res_primal + I.res_dual + I.gap_abs + I.ktratio +
                         I.mu + I.res_primal_inf + I.res_dual_inf))
        throw Failure{};
      if (o.verbose)
        *output << I.iterations << " primal " << I.res_primal << " dual "
                << I.res_dual << " gap " << I.gap_abs << '\n';
      if (termination_callback && termination_callback(I)) {
        I.status = Status::CallbackTerminated;
        break;
      }
      // A large point in a flat direction can mask errors in other rows.
      // Also test feasibility relative to the actual system products.
      auto productCheck = [&](double tol) {
        return (!mixed && !kkt.narrowEqualities()) ||
               (primal <= tol * std::max(1., normb + nax + ns) &&
                dual <= tol * std::max({1., normq, npx, natz}));
      };
      // Check rebalanced constraints individually. Large bounds can
      // otherwise mask violations of much smaller ones.
      auto rowCheck = [&](double tol) {
        // For pure equalities, reject gross local errors even when the
        // normwise test passes because of unrelated large components.
        if (!mixed && !conic) {
          const double local = std::max(o.reduced_tol_feas, tol);
          const double rounding = 16 * std::numeric_limits<double>::epsilon();
          if (primal > local)
            for (int i = 0; i < m; ++i)
              if (std::abs(ax[i] - b[i]) >
                  local + rounding * std::abs(b[i]))
                return false;
          if (dual > local)
            for (int j = 0; j < n; ++j)
              if (std::abs(px[j] + q[j] + atz[j]) >
                  local + rounding * std::abs(q[j]))
                return false;
        }
        if (sc.balanced || fixedTau)
          for (int i = 0; i < m; ++i) {
            const double error = ax[i] - b[i];
            // With tau fixed there is no certificate direction. Demand
            // equality accuracy close to roundoff before accepting this
            // shortcut, even for an inconsistency smaller than tol_feas.
            if (fixedTau && !inequality[i] &&
                std::abs(error) > 64 * std::numeric_limits<double>::epsilon() *
                                      std::max(1., std::abs(b[i])))
              return false;
            if ((inequality[i] ? error - s[i] : std::abs(error)) >
                tol + 16 * std::numeric_limits<double>::epsilon() * std::abs(b[i]))
              return false;
          }
        return true;
      };
      reducedFeasible = productCheck(o.reduced_tol_feas) &&
                        rowCheck(o.reduced_tol_feas);
      const bool canRefine = mixed && !fixedTau && I.iterations > first &&
                             o.iterative_refinement_enable &&
                             o.iterative_refinement_max_iter && !o.verbose &&
                             !termination_callback;
      const bool meets =
          meetsTolerance(o.tol_feas, o.tol_gap_abs, o.tol_gap_rel);
      if (meets) {
        const bool products = productCheck(o.tol_feas);
        const bool rows = rowCheck(o.tol_feas);
        if (products && rows &&
            (conic || std::max(primal, dual) <= o.tol_feas ||
             check_qp_solution(px, ax, atz, tau, sc.cost)) &&
            // Reduced QPs can have a shifted objective and tighter
            // internal tolerances. Check the restored problem instead.
            (!(checkCones || (original && mixed)) ||
             verify_equations(I, px, atz, false)) &&
            (!checkCones ||
             ConeSystem::verify(
                 cone_specs, s, z, b - A * x, o.tol_feas,
                 std::max(o.tol_gap_abs, o.tol_gap_rel * objectiveScale)))) {
          // Keep the verified iterate if a correction fails. A rounded
          // product can hide a large absolute error, so allow a few ulps
          // before skipping the compensated residual calculation.
          if (canRefine &&
              (std::max(
                   {normb, normq, npx, natz, maxEntry * std::max(nx, nz)}) *
                       (8 * std::numeric_limits<double>::epsilon()) >
                   o.tol_feas ||
               (std::max(primal, dual) > o.tol_feas &&
                ((ax - b).lpNorm<Eigen::Infinity>() > o.tol_feas ||
                 (px + q + atz).lpNorm<Eigen::Infinity>() > o.tol_feas))) &&
              elapsed() < o.time_limit)
            refine_qp(kkt, sc, o, tau, kappa, degree, o.time_limit - elapsed());
          I.status = Status::Solved;
          break;
        }
        // When only the product-scaled residual blocks convergence,
        // try correcting a complementary candidate with the existing
        // factors once before paying for another factorization.
        if (canRefine && !products && rows && !triedProjection &&
            elapsed() < o.time_limit) {
          triedProjection = true;
          if (refine_qp(kkt, sc, o, tau, kappa, degree,
                        o.time_limit - elapsed(), true)) {
            I.status = Status::Solved;
            break;
          }
        }
        // Let the current scaling finish a nearly converged solve.
        // This only controls the restart, never the acceptance threshold.
        if (canRestart && I.iterations < o.max_iter &&
            !productCheck(10 * o.tol_feas)) {
          I.status = Status::InsufficientProgress;
          break;
        }
      }
      if ((original || degree > m) && canRefine && I.step_length > .9 &&
          I.sigma <= std::sqrt(o.tol_feas) &&
          d.alpha >= 1. - std::sqrt(o.tol_feas) &&
          meetsTolerance(100 * o.tol_feas, 100 * o.tol_gap_abs,
                         100 * o.tol_gap_rel) &&
          elapsed() < o.time_limit) {
        // When lifting a reduced equality, a small endpoint error can
        // be magnified. Only try reduced problems with no equalities.
        // With negligible centering the last Newton direction can
        // already give an optimum at its endpoint. Test it on a copy
        // without changing the interior iterate or its step fraction.
        const double rest = 1. - I.step_length;
        const double t = tau + rest * d.tau;
        if (t > 0. && std::isfinite(t)) {
          V point = sc.d.cwiseProduct(X + rest * d.x) / t;
          V slack = (S + rest * d.s).cwiseQuotient(sc.e) / t;
          V dual = sc.e.cwiseProduct(Z + rest * d.z) / (t * sc.cost);
          if (point.allFinite() && slack.allFinite() && dual.allFinite()) {
            for (int i = 0; i < m; ++i) {
              slack[i] = inequality[i] ? std::max(0., slack[i]) : 0.;
              if (inequality[i])
                dual[i] = std::max(0., dual[i]);
            }
            if (accept_correction(point, slack, dual, sc, tau, kappa, degree)) {
              I.status = Status::Solved;
              break;
            }
            // The endpoint may still need a small correction in the
            // original units. Reuse the current factors, and restore
            // the interior iterate if any optimality test fails.
            x.swap(point);
            s.swap(slack);
            z.swap(dual);
            // Refining the equations alone cannot fix an excessive
            // complementarity gap. Project the endpoint first in that case.
            const bool project =
                s.dot(z) >
                std::max(o.tol_gap_abs, o.tol_gap_rel * objectiveScale);
            if (refine_qp(kkt, sc, o, tau, kappa, degree,
                          o.time_limit - elapsed(), project)) {
              I.status = Status::Solved;
              break;
            }
            x.swap(point);
            s.swap(slack);
            z.swap(dual);
          }
        }
      }
      // A solution along an almost flat direction can deteriorate before
      // full convergence. Try a verified active-set correction once.
      if (!meets && canRefine && !triedActive && smallQp && reducedFeasible &&
          std::max({normb, normq, nx, nz}) *
                  (8 * std::numeric_limits<double>::epsilon()) >
              o.tol_feas &&
          meetsTolerance(o.reduced_tol_feas, o.reduced_tol_gap_abs,
                         o.reduced_tol_gap_rel) &&
          elapsed() < o.time_limit) {
        triedActive = true;
        if (refine_qp(kkt, sc, o, tau, kappa, degree, o.time_limit - elapsed(),
                      true)) {
          I.status = Status::Solved;
          break;
        }
      }
      if (kkt.narrowEqualities())
        return Retry::Ordering;
      if (recover())
        return Retry::Done;
      // Normalize separating rays to b'z = -1 or q'x = -1.
      // As in Clarabel.rs, allow transient large ratios during convergence.
      // Check rays in both equilibrated and original coordinates. A large
      // linear cost can mask nonzero curvature after normalizing by -q'x.
      auto certificate = [&](double kt, double absolute, double relative) {
        if (I.ktratio <= 1000 / kt)
          return Status::Unsolved;
        const double fz = f.dot(Z), gx = g.dot(X);
        if (fz < -absolute && bz < 0 && natz <= -bz * relative &&
            norm2(B.transpose() * Z) <= -fz * relative) {
          if (!mixed && !conic)
            return Status::PrimalInfeasible;
          if (validQpRay(P, q, A, b, true, z / -bz, s, relative))
            return Status::PrimalInfeasible;
        }
        if (gx < -absolute && qx < 0 && std::max(npx, nax) <= -qx * relative &&
            std::max(norm2(H * X), norm2(B * X + S)) <= -gx * relative) {
          if (!mixed && !conic)
            return Status::DualInfeasible;
          // Scaling a large direction and its slack separately can spoil
          // cancellation. Verify the actual normalized vectors as well.
          if (validQpRay(P, q, A, b, false, x / -qx, s / -qx, relative,
                         mixed ? &inequality : nullptr))
            return Status::DualInfeasible;
        }
        return Status::Unsolved;
      };
      I.status = certificate(o.tol_ktratio, o.tol_infeas_abs, o.tol_infeas_rel);
      if (I.status != Status::Unsolved)
        break;
      reducedStatus =
          certificate(o.reduced_tol_ktratio, o.reduced_tol_infeas_abs,
                      o.reduced_tol_infeas_rel);
      validIterate = true;
      if (I.iterations >= o.max_iter) {
        I.status = Status::MaxIterations;
        break;
      }
      if (I.solve_time >= o.time_limit) {
        I.status = Status::MaxTime;
        break;
      }
      // Track the worst relative error. Restart only after a sustained
      // stall, with time and iterations charged to the original budget.
      if (canRestart || retryRows) {
        // The optimality gap need not shrink on an infeasible problem.
        // Once a QP ray meets the reduced checks, track its residual
        // after normalization by the separating linear form.
        double merit = std::max({I.gap_rel, I.res_primal, I.res_dual});
        if (qpRecovery && reducedStatus == Status::PrimalInfeasible)
          merit = natz / -bz;
        else if (qpRecovery && reducedStatus == Status::DualInfeasible)
          merit = std::max(npx, nax) / -qx;
        if (merit < .5 * best) {
          best = merit;
          lastProgress = I.iterations;
        } else {
          // A stalled primal-dual iteration may need a certificate.
          // Give the embedding its own stall window on re-entry.
          const auto stallStart = sc.positiveStandard || retryRows ? first : 0;
          const bool ready =
              fixedTau || I.iterations - stallStart >= stallThreshold;
          if (ready && I.iterations - lastProgress >= (fixedTau ? 5u : 12u)) {
            I.status = Status::InsufficientProgress;
            break;
          }
        }
      }
      for (auto [i, count] : ranges) {
        auto sl = S.segment(i, count), zl = Z.segment(i, count);
        if (!(sl.minCoeff() > 0 && zl.minCoeff() > 0))
          throw Failure{};
        h.segment(i, count) = sl.cwiseQuotient(zl);
      }
      if (conic)
        cones.scale(S, Z, h, I.mu);
      // Once the outer residuals and gap are small, keep the full RHS
      // tolerance through the final Newton solves, even after a setback.
      if (normwise && std::max({I.gap_rel, I.res_primal, I.res_dual}) <
                          o.reduced_tol_feas)
        normwise = false;
      // Once both residuals and the product checks pass, a small
      // remaining gap can be closed by a primal-dual step at fixed
      // scale. Re-evaluate the conditions before each step and keep
      // the embedding available for infeasibility and recovery.
      // rowCheck needs ax before it is reused for the scaled residual.
      const bool polish = largeEquality && !normwise && canRefine &&
                          meetsTolerance(o.tol_feas, 100 * o.tol_gap_abs,
                                         100 * o.tol_gap_rel) &&
                          productCheck(o.tol_feas) && rowCheck(o.tol_feas);
      kkt.factor(h, cones.values, rowOnly, normwise);
      V &HX = px;
      V &rz = ax;
      multiply(H, X, HX);
      constraintProducts(B, X, Z, rz, atz);
      rx = -HX - atz - tau * g;
      rz = rz + S - tau * f;
      // The affine RHS is known before the homogeneous scalar step.
      // The embedding also needs the constant RHS. Solve both in
      // one traversal of L when that scalar direction is active.
      rhs << rx, S - rz;
      if (fixedTau || polish) {
        kkt.solve(rhs, v);
      } else {
        // In the early normwise phase allow an approximate predictor.
        // Always refine the corrector and both solves near convergence.
        kkt.solvePair(constant, w, rhs, v, normwise);
      }
      auto wx = w.head(n), wz = w.tail(m);
      double rt = 0, den = 0;
      if (!fixedTau && !polish) {
        rt = g.dot(X) + f.dot(Z) + kappa + X.dot(HX) / tau;

        // Eliminate the homogeneous scalar via the Schur complement.
        // Both Newton steps share the constant solve and denominator.
        diff = X / tau - wx;
        multiply(H, diff, temp);
        den = kappa / tau - g.dot(wx) - f.dot(wz) + diff.dot(temp);
        multiply(H, wx, temp);
        den -= wx.dot(temp);
      }
      const double mu = polish ? S.dot(Z) / (degree - 1) : I.mu;
      auto direction = [&](Step &d, double sigma, const Step *pred) {
        double tk = tau * kappa;
        if (pred) {
          offset = S;
          double weight = I.iterations != first ? 1 : pred->alpha;
          tk += weight * pred->tau * pred->kappa - sigma * mu;
          for (auto [i, count] : ranges)
            offset.segment(i, count).array() +=
                (weight * pred->s.segment(i, count).array() *
                     pred->z.segment(i, count).array() -
                 sigma * mu) /
                Z.segment(i, count).array();
          if (conic)
            cones.correct(offset, Z, pred->s, pred->z, weight, sigma * mu);
          rhs << (1 - sigma) * rx, offset - (1 - sigma) * rz;
          kkt.solve(rhs, v);
        }
        if (fixedTau || polish) {
          d.tau = 0.;
          d.kappa = -kappa;
          d.x = v.head(n);
          d.z = v.tail(m);
        } else {
          d.tau = ((1 - sigma) * rt - tk / tau + g.dot(v.head(n)) +
                   f.dot(v.tail(m)) + 2 * HX.dot(v.head(n)) / tau) /
                  den;
          d.kappa = -(tk + kappa * d.tau) / tau;
          d.x = v.head(n) + d.tau * wx;
          d.z = v.tail(m) + d.tau * wz;
        }
        const V &shifted = pred ? offset : S;
        if (conic) {
          // Form the primal Newton step directly for every nonlinear cone.
          // This avoids cancellation in H*dz near the boundary and a
          // separate copy for each small cone. Restore linear rows below.
          d.s.noalias() = B * d.x;
          d.s = d.tau * f - (1 - sigma) * rz - d.s;
          for (auto [i, count] : linearRows)
            d.s.segment(i, count) = -shifted.segment(i, count) -
                h.segment(i, count).cwiseProduct(d.z.segment(i, count));
        } else {
          d.s = -shifted - h.cwiseProduct(d.z);
        }
        if (!std::isfinite(d.tau + d.kappa) ||
            !finiteEntries(d.x.data(), d.x.size()) ||
            !finiteEntries(d.s.data(), d.s.size()) ||
            !finiteEntries(d.z.data(), d.z.size()))
          throw Failure{};
        d.alpha = 1;
        if (d.tau < -tau)
          d.alpha = -tau / d.tau;
        if (d.kappa < -kappa)
          d.alpha = std::min(d.alpha, -kappa / d.kappa);
        // For each strictly positive entry v the largest step in [0,1]
        // is v / max(v, -dv). This form vectorizes without dividing by
        // zero or forming an unbounded ratio for nonlimiting entries.
        auto limit = [&](const V &v, const V &dv, int i, int count) {
          const auto part = v.segment(i, count);
          const auto denom = part.cwiseMax(-dv.segment(i, count));
          d.alpha = std::min(d.alpha, part.cwiseQuotient(denom).minCoeff());
        };
        for (auto [i, count] : ranges) {
          limit(S, d.s, i, count);
          limit(Z, d.z, i, count);
        }
        // Preserve the affine step used to determine centering. Refine
        // only the corrector step that advances the actual iterates.
        if (conic)
          d.alpha =
              cones.limit(S, Z, d.s, d.z, d.alpha, o.linesearch_backtrack_step,
                          pred && refineCorrector);
      };
      direction(affine, 0, nullptr);
      I.sigma = std::pow(1 - affine.alpha, 3);
      if (reduceCentering)
        I.sigma *= .75;
      direction(d, I.sigma, &affine);
      double a = o.max_step_fraction * d.alpha;
      if (cones.asymmetric && !cones.dual && a < o.min_switch_step_length) {
        cones.dual = true;
        I.step_length = 0;
        continue;
      }
      if (a <= o.min_terminate_step_length) {
        I.status = Status::InsufficientProgress;
        I.step_length = 0;
        break;
      }
      I.step_length = a;
      X += a * d.x;
      Z += a * d.z;
      S += a * d.s;
      tau += a * d.tau;
      kappa += a * d.kappa;
    }
  } catch (Failure &) {
    if (kkt.narrowEqualities())
      return Retry::Ordering;
    if (!validIterate && recover())
      return Retry::Done;
    I.status = Status::NumericalError;
  }
  // A stalled embedding may have a useful separating direction even
  // if cancellation prevents the homogeneous ratio from growing. Try
  // a bounded projection before discarding the iterate on a restart.
  const bool conicRay = smallConic && I.ktratio > 1;
  if ((mixed || conicRay) && !fixedTau && !termination_callback && !o.verbose &&
      (I.status == Status::InsufficientProgress ||
       I.status == Status::NumericalError) &&
      I.iterations > first && I.iterations < o.max_iter &&
      elapsed() < o.time_limit) {
    for (bool primal : {true, false}) {
      if (conicRay && !primal)
        break;
      if (!polishQpRay(P, q, A, b, inequality, sc, o, primal, x, s, z,
                       conicRay ? &cone_specs : nullptr))
        continue;
      I.status = primal ? Status::PrimalInfeasible : Status::DualInfeasible;
      if (primal)
        I.res_primal_inf = norm2(A.transpose() * z);
      else
        I.res_dual_inf = std::max(norm2(P * x), norm2(A * x + s));
      I.cost_primal = I.cost_dual = NAN;
      I.solve_time = elapsed();
      return Retry::Done;
    }
  }
  if ((I.status == Status::MaxIterations || I.status == Status::MaxTime ||
       I.status == Status::InsufficientProgress ||
       I.status == Status::NumericalError) &&
      validIterate && I.iterations > first) {
    if (reducedFeasible &&
        meetsTolerance(o.reduced_tol_feas, o.reduced_tol_gap_abs,
                       o.reduced_tol_gap_rel))
      I.status = Status::AlmostSolved;
    else if (reducedStatus == Status::PrimalInfeasible)
      I.status = Status::AlmostPrimalInfeasible;
    else if (reducedStatus == Status::DualInfeasible)
      I.status = Status::AlmostDualInfeasible;
  }
  if (I.status == Status::AlmostPrimalInfeasible ||
      I.status == Status::PrimalInfeasible) {
    z /= -b.dot(z);
    x.setZero();
    s.setZero();
    I.cost_primal = I.cost_dual = NAN;
  } else if (I.status == Status::AlmostDualInfeasible ||
             I.status == Status::DualInfeasible) {
    const double scale = -q.dot(x);
    x /= scale;
    s /= scale;
    z.setZero();
    I.cost_primal = I.cost_dual = NAN;
  }
  I.solve_time = elapsed();
  if (fixedTau && I.status != Status::Solved)
    return Retry::Embedding;
  if (canRestart && smallConic && !denseAsymmetric)
    return Retry::SmallConic;
  return canRestart || retryRows ? Retry::Recovery : Retry::Done;
}
} // namespace clarabel
