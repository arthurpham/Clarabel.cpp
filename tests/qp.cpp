#include <algorithm>
#include <clarabel.hpp>
#include <iostream>
#include <stdexcept>
using namespace clarabel;
using M = Eigen::SparseMatrix<double>;
using V = Eigen::VectorXd;
using Status = SolverStatus;
void check(bool ok, const char *msg) {
  if (!ok)
    throw std::runtime_error(msg);
}
void solved(DefaultSolver<> &solver) {
  solver.solve();
  auto r = solver.solution();
  std::cout << "status " << int(r.status) << " iterations " << r.iterations
            << " residuals " << r.r_prim << " " << r.r_dual << " objective "
            << r.obj_val << std::endl;
  check(r.status == Status::Solved && r.r_prim <= 1e-8 && r.r_dual <= 1e-8,
        "convergence");
  check(solver.info().gap_rel <= 1e-8, "gap");
}
// Use nonconsecutive Hessian columns and an off-diagonal entry.
// Check both sides of the sparse product threshold. The variables
// with positive cost attain their individual lower bounds at zero.
void sparseCosts() {
  constexpr int n = 64;
  for (int count : {3, n / 4, n / 4 + 1}) {
    M P(n, n), A(n + 2, n);
    V expected = V::Zero(n), q = V::Constant(n, 2.);
    for (int k = 0; k < count; ++k) {
      const int i = (n - 1 + 19 * k) % n;
      P.insert(i, i) = 2.;
      expected[i] = k + 1;
      q[i] = 0;
    }
    P.insert(37, n - 1) = .5;
    const V gradient = P.selfadjointView<Eigen::Upper>() * expected;
    q -= gradient;
    for (int j = 0; j < n; ++j) {
      A.insert(0, j) = 1.;
      A.insert(j + 1, j) = -1.;
    }
    A.insert(n + 1, n - 1) = 1.;
    V b = V::Zero(n + 2);
    b[0] = expected.sum();
    b[n + 1] = 9000.;
    DefaultSolver<> solver(P, q, A, b,
                           {ZeroConeT<>(1), NonnegativeConeT<>(n + 1)});
    solved(solver);
    const auto r = solver.solution();
    const double optimum = -.5 * expected.dot(gradient);
    check((r.x - expected).lpNorm<Eigen::Infinity>() < 1e-6 &&
              std::abs(r.obj_val - optimum) < 1e-8 * std::abs(optimum),
          "sparse quadratic objective");
  }
}

void diagonalCosts() {
  constexpr int n = 65;
  for (bool coupled : {false, true}) {
    M P(n, n), A(n, n);
    V expected = V::LinSpaced(n, 1., 2.);
    for (int j = 0; j < n; ++j) {
      A.insert(j, j) = -1.;
      if (!coupled || j < n - 2)
        P.insert(j, j) = 1. + j;
    }
    // Two missing diagonals and one symmetric pair still give n
    // stored values. The full matrix must determine the gradient.
    if (coupled) {
      P.insert(0, 1) = .25;
      expected.tail(2).setZero();
    }
    const V gradient = P.selfadjointView<Eigen::Upper>() * expected;
    V q = -gradient;
    if (coupled)
      q.tail(2).setOnes();
    DefaultSolver<> solver(P, q, A, V::Zero(n), {NonnegativeConeT<>(n)});
    solved(solver);
    const auto r = solver.solution();
    check((r.x - expected).lpNorm<Eigen::Infinity>() < 1e-5 &&
              std::abs(r.obj_val + .5 * expected.dot(gradient)) < 1e-5,
          "diagonal and coupled quadratic costs");
  }
}

void standardPositive() {
  constexpr int n = 64, m = 4;
  M P(n, n), A(m + n, n);
  P.setIdentity();
  V b = V::Zero(m + n);
  b.head(m) << 1, 2, 3, 4;
  for (int j = 0; j < n; ++j) {
    A.insert(j % m, j) = 1;
    A.insert(m + j, j) = -1;
  }
  std::vector<SupportedConeT<>> cones{ZeroConeT<>(m), NonnegativeConeT<>(n)};
  DefaultSolver<> solver(P, V::Ones(n), A, b, cones);
  solved(solver);
  // Within each equation the sum is fixed, so the diagonal quadratic
  // is minimized by an equal split among its 16 variables.
  check(std::abs(solver.solution().obj_val - (10 + 15. / 16)) < 1e-7,
        "positive standard-form objective");
  DefaultSettings<> opt;
  opt.max_iter = 1;
  DefaultSolver<> limited(P, V::Ones(n), A, b, cones, opt);
  limited.solve();
  check(limited.info().status == Status::MaxIterations &&
            limited.info().iterations == 1,
        "standard-form iteration budget");
  // Conservative steps can require more than a full stall window.
  opt.max_step_fraction = .4;
  opt.max_iter = 64;
  DefaultSolver<> slow(P, V::Ones(n), A, b, cones, opt);
  solved(slow);
  // The sum of nonnegative variables cannot be negative, even
  // if the contradiction is smaller than the feasibility tolerance.
  for (double rhs : {-1., -1e-6}) {
    b[0] = rhs;
    DefaultSolver<> conflict(P, V::Ones(n), A, b, cones);
    conflict.solve();
    const auto r = conflict.solution();
    check(r.status == Status::PrimalInfeasible &&
              std::abs(b.dot(r.z) + 1.) < 1e-8 &&
              (A.transpose() * r.z).norm() < 1e-8 &&
              r.z.tail(n).minCoeff() >= 0,
          "standard-form infeasibility");
  }
}

// Two copies of the same equation differ in the RHS by less than
// tol_feas. A fixed-tau iterate can satisfy the residual tolerance
// while the embedding still detects the conflicting equations.
void conflictingStandardRows() {
  constexpr int n = 64, m = 8;
  M P(n, n), A(m + n, n);
  P.setIdentity();
  for (int j = 0; j < n; ++j) {
    if (j % m == 0) {
      A.insert(0, j) = 1.;
      A.insert(1, j) = 1.;
    } else if (j % m > 1)
      A.insert(j % m, j) = 1.;
    A.insert(m + j, j) = -1.;
  }
  V b = V::Zero(n + m);
  b.head(m).setOnes();
  b[0] += std::ldexp(1., -33);
  DefaultSolver<> solver(P, V::Constant(n, .1), A, b,
                         {ZeroConeT<>(m), NonnegativeConeT<>(n)});
  solver.solve();
  const auto r = solver.solution();
  check(r.status == Status::PrimalInfeasible && !r.iterations &&
            b.dot(r.z) == -1. && (A.transpose() * r.z).isZero(0.) &&
            r.z.tail(n).minCoeff() >= 0.,
        "conflicting standard-form equations");
}

void small() {
  M P(2, 2), A(2, 2);
  P.insert(0, 0) = 2;
  P.insert(0, 1) = 1;
  P.insert(1, 1) = 2;
  A.insert(0, 0) = 1;
  A.insert(0, 1) = 1;
  A.insert(1, 0) = -1;
  V q = V::Zero(2), b(2);
  b << 1, -.7;
  std::vector<SupportedConeT<>> cones{ZeroConeT<>(1), NonnegativeConeT<>(1)};
  DefaultSolver<> solver(P, q, A, b, cones);
  for (int i = 0; i < 2; ++i) {
    solved(solver);
    auto r = solver.solution();
    check(std::abs(r.x[0] - .7) < 1e-7 && std::abs(r.obj_val - .79) < 1e-8 &&
              r.s[0] == 0 && r.z[1] > 0,
          "upper triangle and mixed cones");
  }
  DefaultSettings<> opt;
  opt.max_iter = 0;
  DefaultSolver<> limited(P, q, A, b, cones, opt);
  limited.solve();
  check(limited.info().status == Status::MaxIterations, "iteration limit");
  bool rejected = false;
  try {
    DefaultSolver<> invalid(P, q, A, b, {});
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  check(rejected, "invalid cones");
}
// A loose bound is six orders of magnitude larger than the curvature.
// The optimizer and both active multipliers are known in original units.
void largeBoundUnits() {
  M P(3, 3), A(4, 3);
  P.insert(0, 0) = 1;
  A.insert(0, 0) = 1;
  A.insert(0, 1) = -1;
  A.insert(1, 1) = 1;
  A.insert(2, 1) = -1;
  A.insert(3, 2) = 1;
  V q(3), b(4);
  q << 0, -1, -1;
  b << 0, 1e6, 0, 2;
  // Keep exercising IPM scaling independently of the direct box solve.
  DefaultSettings<> opt;
  opt.presolve_enable = false;
  const std::vector<SupportedConeT<>> cones{ZeroConeT<>(1),
                                            NonnegativeConeT<>(3)};
  DefaultSolver<> solver(P, q, A, b, cones, opt);
  solved(solver);
  auto r = solver.solution();
  check(r.x.isApprox((V(3) << 1, 1, 2).finished(), 1e-7) &&
            r.z.isApprox((V(4) << -1, 0, 0, 1).finished(), 1e-7) &&
            std::abs(r.s[1] - (1e6 - 1)) < 1e-6 &&
            std::abs(r.obj_val + 2.5) < 1e-7,
        "primal, dual and slack units for large bounds");

  // A dominant linear term and a nonzero equality require a different
  // objective scaling. In particular the active bound must stay tight.
  b << 1, 1000, 0, 2;
  q << 0, -2, -1000;
  DefaultSolver<> weak(P, q, A, b, cones, opt);
  solved(weak);
  r = weak.solution();
  check((A * r.x + r.s - b).lpNorm<Eigen::Infinity>() < 1e-6 &&
            (P * r.x + q + A.transpose() * r.z).norm() < 1e-5 &&
            r.x[2] <= 2 + 1e-8 && std::abs(r.obj_val + 2000) < 2e-5,
        "weak curvature with large linear cost");
}

// Loose bounds must not mask a weak objective on a linked coordinate.
void projectedIntervals() {
  M P(3, 3), A(4, 3);
  P.insert(0, 0) = 1e-9;
  A.insert(0, 0) = 1;
  A.insert(0, 1) = -1;
  A.insert(1, 1) = 1;
  A.insert(2, 1) = -1;
  A.insert(3, 2) = 1;
  const V b = Eigen::Vector4d(-1, 1e18, 0, 2);
  const V q = Eigen::Vector3d(0, -3e-9, -1);
  DefaultSolver<> solver(P, q, A, b, {ZeroConeT<>(1), NonnegativeConeT<>(3)});
  solved(solver);
  auto r = solver.solution();
  check(r.iterations == 0 && (r.x - Eigen::Vector3d(3, 4, 2)).norm() < 1e-12 &&
            (A * r.x + r.s - b).norm() < 1e-12 &&
            (P * r.x + q + A.transpose() * r.z).norm() < 1e-12,
        "weak curvature with a distant inactive bound");

  // The linear terms cancel exactly on x0 = x1. The uncertainty of
  // that slope is harmless over a bounded interval of width one.
  M flat(3, 3);
  flat.insert(2, 2) = 1;
  DefaultSolver<> tied(flat, Eigen::Vector3d(1, -1, -1), A,
                       Eigen::Vector4d(0, 2, -1, 1e18),
                       {ZeroConeT<>(1), NonnegativeConeT<>(3)});
  solved(tied);
  auto point = tied.solution();
  check(point.iterations == 0 && point.x[1] >= 1 && point.x[1] <= 2 &&
            std::abs(point.obj_val + .5) < 1e-12,
        "bounded interval with a flat projected objective");

  // Inconsistent and unbounded intervals still need certificates.
  P.coeffRef(0, 0) = 1;
  DefaultSolver<> empty(P, V::Zero(3), A, Eigen::Vector4d(0, 1, -2, 1e6),
                        {ZeroConeT<>(1), NonnegativeConeT<>(3)});
  empty.solve();
  check(empty.info().status == Status::PrimalInfeasible,
        "empty projected interval");
  DefaultSolver<> ray(P, Eigen::Vector3d(0, 0, -1), A.topRows(3),
                      Eigen::Vector3d(0, 1e6, 0),
                      {ZeroConeT<>(1), NonnegativeConeT<>(2)});
  ray.solve();
  check(ray.info().status == Status::DualInfeasible,
        "unbounded projected linear objective");

  // A negative substitution swaps lower and upper bounds. The tied
  // bounds on the last coordinate can support either sign of gradient.
  M H(5, 5), B(8, 5);
  H.insert(1, 1) = 2;
  H.insert(3, 3) = 1;
  B.insert(0, 0) = 2;
  B.insert(0, 1) = 1;
  B.insert(1, 1) = 1;
  B.insert(1, 2) = -1;
  B.insert(2, 3) = 3;
  B.insert(3, 0) = 4;
  B.insert(4, 2) = 1;
  B.insert(5, 3) = 1;
  B.insert(6, 4) = 1;
  B.insert(7, 4) = -2;
  V rhs(8), x(5);
  rhs << 4, -1, 6, 4, 1e12, 3, 2, -4;
  x << 1, 2, 3, 2, 2;
  for (double sign : {1., -1.}) {
    V g = V::Zero(5);
    g[4] = sign;
    DefaultSolver<> box(H, g, B, rhs, {ZeroConeT<>(3), NonnegativeConeT<>(5)});
    solved(box);
    auto result = box.solution();
    check(result.iterations == 0 && result.x.isApprox(x, 1e-12) &&
              result.z.tail(5).minCoeff() >= 0 &&
              (B * result.x + result.s - rhs).norm() < 1e-12 &&
              (H * result.x + g + B.transpose() * result.z).norm() < 1e-12,
          "projected interval signs and equality duals");
  }
}

// A contradiction of 0.25 at 1e14 is smaller than the relative
// rounding allowance on a single row. It still rules out every point.
void contradictoryFixedRows() {
  M P(2, 2), A(3, 2);
  P.insert(1, 1) = 1;
  A.insert(0, 0) = 1;
  A.insert(1, 0) = 1;
  A.insert(2, 1) = 1;
  V b(3);
  b << 1e14, 1e14 - .25, 1000;
  for (int eq : {1, 2}) {
    DefaultSolver<> solver(P, V::Zero(2), A, b,
                           {ZeroConeT<>(eq), NonnegativeConeT<>(3 - eq)});
    solver.solve();
    const auto r = solver.solution();
    check(r.status == Status::PrimalInfeasible &&
              std::abs(1. + b.dot(r.z)) <= 1e-8 &&
              (A.transpose() * r.z).norm() <= 1e-8,
          "contradiction on a projected fixed variable");
  }
}

void parallelBounds() {
  // With y = x1 - 2*x2, the first two rows imply
  // 3*y <= 3 - d and 7*y >= 7 - 2*d. Multipliers 7 and 3
  // give a contradiction of d. The other bounds are redundant.
  constexpr double d = 0x1p-38;
  for (int equalities : {0, 1, 2, 4}) {
    const double sign = equalities ? -1. : 1.;
    M P(3, 3), A(4, 3);
    P.setIdentity();
    A.insert(0, 0) = -0.;
    const V weights = Eigen::Vector4d(3 * sign, -7, 2, -4);
    for (int i = 0; i < 4; ++i) {
      A.insert(i, 1) = weights[i];
      A.insert(i, 2) = -2 * weights[i];
    }
    V b = weights;
    if (equalities < 4)
      b.tail(2) << 6, 0;
    const V feasible = b, target = Eigen::Vector3d(0, 1, 0);
    b[0] -= sign * d;
    b[1] += 2 * d;
    DefaultSolver<> solver(
        P, -target, A, b,
        {ZeroConeT<>(equalities), NonnegativeConeT<>(4 - equalities)});
    for (int pass = 0; pass < 2; ++pass) {
      solver.solve();
      const auto r = solver.solution();
      check(r.status == Status::PrimalInfeasible && !r.iterations &&
                r.z.allFinite() &&
                (r.z.tail(4 - equalities).array() >= 0).all() &&
                r.x.isZero(0.) && r.s.isZero(0.) && std::isnan(r.obj_val) &&
                std::isnan(r.obj_val_dual) && b.dot(r.z) == -1. &&
                (A.transpose() * r.z).isZero(0.),
            "narrow conflicting bounds");
      solver.update_b(feasible);
      solver.solve();
      check(solver.info().status == Status::Solved &&
                std::abs(solver.solution().obj_val + .5) <= 1e-8,
            "touching bounds after RHS update");
      solver.update_b(b);
    }
    unsigned calls = 0;
    solver.set_termination_callback([&](const DefaultInfo<> &) {
      ++calls;
      return true;
    });
    solver.solve();
    check(calls == 1 && solver.info().status == Status::CallbackTerminated,
          "parallel rows bypassed termination callback");
  }
}

void combinedBounds() {
  // x >= 0 and y <= 0 imply x - 2y >= 0. Test the same separation
  // with the compound row reversed and with the variables fixed.
  for (int equalities : {0, 1, 3}) {
    const double sign = equalities ? -1. : 1.;
    M P(2, 2), A(3, 2);
    P.setIdentity();
    A.insert(0, 0) = sign;
    A.insert(0, 1) = -2. * sign;
    A.insert(1, 0) = -3.;
    A.insert(2, 1) = 7.;
    const std::vector<SupportedConeT<>> cones{
        ZeroConeT<>(equalities), NonnegativeConeT<>(3 - equalities)};
    for (int mode = 0; mode < 4; ++mode) {
      DefaultSettings<> opt;
      const double gap = mode < 2 ? 0x1p-52 : 0x1p-38;
      const V b = Eigen::Vector3d(-sign * gap, 0., 0.);
      if (mode == 1)
        opt.tol_infeas_abs = 0.;
      if (mode == 3)
        opt.presolve_enable = false;
      DefaultSolver<> solver(P, V::Zero(2), A, b, cones, opt);
      solver.solve();
      const auto r = solver.solution();
      if (!mode) {
        // A displacement of less than one epsilon per variable can
        // account for this difference. Keep the requested tolerance.
        check(r.status == Status::Solved && r.r_prim <= opt.tol_feas &&
                  r.r_dual <= opt.tol_feas && std::abs(r.obj_val) < 1e-8,
              "roundoff-sized gap overrode numerical feasibility");
      } else {
        check(r.status == Status::PrimalInfeasible &&
                  (!opt.presolve_enable || !r.iterations) &&
                  (r.z.tail(3 - equalities).array() >= 0.).all() &&
                  std::abs(1. + b.dot(r.z)) <= opt.tol_infeas_rel &&
                  (A.transpose() * r.z).isZero(0.) && std::isnan(r.obj_val),
              "contradiction implied by several bounds");
      }
    }
  }
}

void rowCycle() {
  // x <= y <= z, but z <= x - gap. No two rows are proportional.
  for (bool equality : {false, true}) {
    M P(3, 3), A(3, 3);
    P.setIdentity();
    const double sign = equality ? -1. : 1.;
    A.insert(0, 0) = 3. * sign;
    A.insert(0, 1) = -3. * sign;
    A.insert(1, 1) = 5.;
    A.insert(1, 2) = -5.;
    A.insert(2, 0) = -7.;
    A.insert(2, 2) = 7.;
    V b = V::Zero(3);
    const std::vector<SupportedConeT<>> cones{
        ZeroConeT<>(int(equality)), NonnegativeConeT<>(3 - int(equality))};
    for (bool presolve : {false, true}) {
      DefaultSettings<> opt;
      opt.presolve_enable = presolve;
      b[2] = -7. * 0x1p-38;
      DefaultSolver<> solver(P, -V::Ones(3), A, b, cones, opt);
      solver.solve();
      const auto r = solver.solution();
      check(r.status == Status::PrimalInfeasible &&
                r.z.tail(3 - int(equality)).minCoeff() >= 0. &&
                r.x.isZero(0.) && r.s.isZero(0.) &&
                std::abs(1. + b.dot(r.z)) <= opt.tol_infeas_rel &&
                (A.transpose() * r.z).isZero(0.) && std::isnan(r.obj_val) &&
                std::isnan(r.obj_val_dual),
            "narrow inconsistent cycle");
      solver.set_termination_callback(
          [](const DefaultInfo<> &) { return true; });
      solver.solve();
      check(solver.info().status == Status::CallbackTerminated,
            "row cycle bypassed callback");
      solver.unset_termination_callback();
      b[2] = 0.;
      solver.update_b(b);
      solved(solver);
      check((solver.solution().x - V::Ones(3)).norm() < 1e-7,
            "touching cycle after RHS update");
    }
  }
}

void smallActiveSet() {
  M P(2, 2), A(3, 2);
  P.insert(0, 0) = 2.;
  P.insert(0, 1) = .5;
  P.insert(1, 1) = 2.;
  A.insert(0, 0) = 1.;
  A.insert(1, 0) = -1.;
  A.insert(0, 1) = 1.;
  A.insert(2, 1) = 1.;
  const V q = Eigen::Vector2d(-4., -5.5);
  V b = Eigen::Vector3d(3., -.75, 4.);
  DefaultSolver<> solver(P, q, A, b, {NonnegativeConeT<>(3)});
  solved(solver);
  auto r = solver.solution();
  check(!r.iterations && solver.info().linsolver.name == "lu" &&
            (r.x - Eigen::Vector2d(1., 2.)).norm() < 1e-14 &&
            (r.z - Eigen::Vector3d(1., 0., 0.)).norm() < 1e-14 &&
            (r.s - Eigen::Vector3d(0., .25, 2.)).norm() < 1e-14,
        "active inequality and slack reconstruction");
  b[0] = 5.;
  solver.update_b(b);
  solved(solver);
  check(!solver.info().iterations && solver.solution().z.isZero(0.) &&
            (solver.solution().x - Eigen::Vector2d(1.4, 2.4)).norm() < 1e-14,
        "stale active inequality after RHS update");
  solver.set_termination_callback([](const DefaultInfo<> &) { return true; });
  solver.solve();
  check(solver.info().status == Status::CallbackTerminated,
        "small active set bypassed termination callback");
  solver.unset_termination_callback();
  DefaultSettings<> opt;
  opt.max_iter = 1;
  solver.update_settings(opt);
  solver.solve();
  check(solver.info().iterations == 1 &&
            solver.info().status == Status::MaxIterations,
        "small active set ignored iteration limit");
  opt.time_limit = 0.;
  opt.max_iter = 200;
  solver.update_settings(opt);
  solver.solve();
  check(solver.info().status == Status::MaxTime,
        "small active set ignored time limit");
  opt.time_limit = std::numeric_limits<double>::infinity();
  opt.presolve_enable = false;
  solver.update_settings(opt);
  solved(solver);
  check(solver.info().iterations > 0, "active set used with presolve disabled");

  // A bound must enter the system before the KKT matrix is nonsingular.
  M H(2, 2), B(1, 2);
  H.insert(0, 0) = 1.;
  B.insert(0, 1) = -1.;
  DefaultSolver<> linear(H, Eigen::Vector2d(-2., 1.), B, -V::Ones(1),
                         {NonnegativeConeT<>(1)});
  solved(linear);
  check(!linear.info().iterations && linear.solution().z[0] == 1. &&
            (linear.solution().x - Eigen::Vector2d(2., 1.)).isZero(0.),
        "bound on a variable with linear cost");

  // Both bounds are tight at x = 1. Keeping just the upper bound
  // would discard the other multiplier and the full QDLDL diagnostics.
  M D(1, 1), C(2, 1);
  D.insert(0, 0) = C.insert(0, 0) = 1.;
  C.insert(1, 0) = -1.;
  DefaultSolver<> fixed(D, V::Constant(1, -2.), C, Eigen::Vector2d(1., -1.),
                        {NonnegativeConeT<>(2)});
  solved(fixed);
  check(fixed.info().linsolver.name == ClarabelDirectSolveMethods::QDLDL &&
            fixed.info().linsolver.nnzA == 5 &&
            std::abs(fixed.solution().x[0] - 1.) < 1e-8,
        "degenerate vertex lost the full factorization");
}

void certificates() {
  M P(1, 1), A(2, 1);
  A.insert(0, 0) = 1;
  A.insert(1, 0) = -1;
  V b(2);
  b << 0, -1;
  DefaultSolver<> infeasible(P, V::Zero(1), A, b, {NonnegativeConeT<>(2)});
  infeasible.solve();
  auto r = infeasible.solution();
  check(r.status == Status::PrimalInfeasible && r.z.minCoeff() >= 0 &&
            (A.transpose() * r.z).norm() < 1e-8 &&
            std::abs(b.dot(r.z) + 1) < 1e-8,
        "primal certificate");
  M lower(1, 1);
  lower.insert(0, 0) = -1;
  DefaultSolver<> unbounded(P, -V::Ones(1), lower, V::Zero(1),
                            {NonnegativeConeT<>(1)});
  unbounded.solve();
  auto u = unbounded.solution();
  check(u.status == Status::DualInfeasible && std::abs(u.x[0] - 1) < 1e-8 &&
            (lower * u.x + u.s).norm() < 1e-8,
        "dual certificate");

  // Force the limit between the full and reduced ray thresholds.
  DefaultSettings<> opt;
  opt.presolve_enable = false; // Exercise the IPM on the conflicting bounds.
  opt.max_iter = 5;
  opt.tol_ktratio = 1e-12;
  infeasible.update_settings(opt);
  unbounded.update_settings(opt);
  infeasible.solve();
  unbounded.solve();
  const auto p = infeasible.solution(), d = unbounded.solution();
  check(p.status == Status::AlmostPrimalInfeasible &&
            std::abs(b.dot(p.z) + 1) < 1e-8 && std::isnan(p.obj_val) &&
            (A.transpose() * p.z).norm() < opt.reduced_tol_infeas_rel,
        "reduced primal certificate");
  check(d.status == Status::AlmostDualInfeasible &&
            std::abs(d.x[0] - 1) < 1e-8 && std::isnan(d.obj_val) &&
            (lower * d.x + d.s).norm() < opt.reduced_tol_infeas_rel,
        "reduced dual certificate");
}

// Keep a good reduced certificate when the budget expires during recovery.
// The extreme ratio requirement prevents strict termination within 65 steps.
void certificateBudget() {
  constexpr int n = 80;
  M P(n, n), A(2 * n, n);
  V b = V::Ones(2 * n);
  b[0] = -2.;
  for (int j = 0; j < n; ++j) {
    A.insert(j, j) = -1.;
    A.insert(n + j, j) = 1.;
  }
  DefaultSettings<> opt;
  opt.presolve_enable = false;
  opt.max_iter = 65;
  opt.tol_ktratio = 1e-150;
  DefaultSolver<> solver(P, V::Zero(n), A, b, {NonnegativeConeT<>(2 * n)}, opt);
  auto checkRay = [&]() {
    solver.solve();
    const auto r = solver.solution();
    check(r.status == Status::AlmostPrimalInfeasible &&
              r.iterations <= opt.max_iter && r.z.minCoeff() >= 0. &&
              std::abs(1. + b.dot(r.z)) <= opt.reduced_tol_infeas_rel &&
              (A.transpose() * r.z).norm() <= opt.reduced_tol_infeas_rel &&
              r.x.isZero(0.) && r.s.isZero(0.) && std::isnan(r.obj_val),
          "lost a reduced certificate at the recovery limit");
    return r.iterations;
  };
  unsigned calls = 0;
  solver.set_termination_callback([&](const DefaultInfo<> &info) {
    check(info.iterations == calls++, "discontinuous certificate callback");
    return false;
  });
  const auto observed = checkRay();
  check(calls == observed + 1, "incorrect certificate callback count");
  solver.unset_termination_callback();
  check(checkRay() > observed, "certificate recovery skipped or uncharged");
}

// Weighted least squares with zero weights and total variation regularization.
// Neighboring rows couple coefficients. No dense matrices are constructed.
void synthetic() {
  constexpr int k = 1050;
  M P(2 * k, 2 * k), A(10 * k, 2 * k);
  V q = V::Zero(2 * k), b = V::Zero(10 * k);
  std::vector<Eigen::Triplet<double>> t;
  for (int i = 0; i < k; ++i) {
    double w = std::pow(10., (i % 7) - 3);
    if (i % 20) {
      P.insert(i, i) = w;
      q[i] = -w * (.1 + .05 * std::sin(i * .03));
    }
    q[k + i] = .001;
    int j = (i + 1) % k;
    for (int sign : {-1, 1}) {
      int row = 10 * i + (sign == 1);
      t.emplace_back(row, i, sign);
      t.emplace_back(row, j, -sign);
      t.emplace_back(row, k + i, -1);
      t.emplace_back(row + 2, i, sign);
      b[row + 2] = sign == 1 ? .5 : 0;
      for (int l = 1; l <= 3; ++l) {
        int r = row + 2 + 2 * l;
        t.emplace_back(r, i, sign);
        t.emplace_back(r, (i + l) % k, -sign);
        b[r] = .01 * l;
      }
    }
  }
  A.setFromTriplets(t.begin(), t.end());
  DefaultSolver<> solver(P, q, A, b, {NonnegativeConeT<>(10 * k)});
  solved(solver);
  auto r = solver.solution();
  check((A * r.x - b).maxCoeff() < 1e-7 && r.z.minCoeff() >= 0,
        "synthetic feasibility");
}
// Analytic oracle for min 0.5*k*x^2 + c*x subject to 0 <= a*x <= b.
// Includes equivalent row scalings, coincident bounds and flat objectives.
void scalingSweep() {
  for (double k : {0., 1e-10, 1e-6, 1., 1e6, 1e10})
    for (double a : {1e-6, 1e-3, 1., 1e3, 1e6})
      for (double c : {-1e4, -1., 0., 1.})
        for (double b : {0., 1., 1e3}) {
          M P(1, 1), A(2, 1);
          if (k)
            P.insert(0, 0) = k;
          A.insert(0, 0) = a;
          A.insert(1, 0) = -a;
          DefaultSolver<> solver(P, V::Constant(1, c), A, Eigen::Vector2d(b, 0),
                                 {NonnegativeConeT<>(2)});
          solver.solve();
          auto r = solver.solution();
          double x = k ? std::clamp(-c / k, 0., b / a) : (c < 0 ? b / a : 0.);
          double expected = x * (.5 * k * x + c);
          if (r.status != Status::Solved ||
              !(std::abs(r.obj_val - expected) <=
                1e-6 * std::max(1., std::abs(expected)))) {
            std::cerr << "k=" << k << " a=" << a << " c=" << c << " b=" << b
                      << " expected " << expected << " got " << r.obj_val
                      << " status " << int(r.status) << '\n';
            throw std::runtime_error("scaled box");
          }
        }
}

// Dimension checks and singleton cone partitioning from the upstream API tests.
void apiChecks() {
  M P(2, 2), A(2, 2);
  P.setIdentity();
  A.setIdentity();
  auto invalid = [](int rows, int cols, int m, int n) {
    try {
      DefaultSolver<> bad(M(rows, cols), V::Zero(2), M(m, n), V::Zero(2),
                          {NonnegativeConeT<>(2)});
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  };
  check(invalid(3, 3, 2, 2) && invalid(2, 3, 2, 2) && invalid(2, 2, 1, 2) &&
            invalid(2, 2, 2, 3),
        "invalid dimensions");
  V q = V::Constant(2, -2), b = V::Ones(2);
  DefaultSolver<> grouped(P, q, A, b, {NonnegativeConeT<>(2)});
  DefaultSolver<> split(P, q, A, b,
                        {NonnegativeConeT<>(1), NonnegativeConeT<>(1)});
  solved(grouped);
  solved(split);
  check(grouped.solution().x.isApprox(split.solution().x, 1e-8),
        "cone partition");
  auto info = split.info().linsolver;
  check(info.threads == 1 && info.nnzA == 6 && info.nnzL == 2,
        "factor statistics");
}
// Least-squares projection of a symmetric concave parabola onto convex
// sequences. By symmetry the optimum is symmetric, hence nondecreasing
// away from the center. Its target decreases there, so the best fit is
// constant at the mean. All second-difference constraints bind.
void convexRegression() {
  constexpr int n = 10000;
  M P(n, n), A(n - 2, n);
  P.setIdentity();
  V q = V::LinSpaced(n, -1., 1.).array().square() - 1.;
  std::vector<Eigen::Triplet<double>> entries;
  for (int i = 0; i < n - 2; ++i) {
    entries.emplace_back(i, i, -1);
    entries.emplace_back(i, i + 1, 2);
    entries.emplace_back(i, i + 2, -1);
  }
  A.setFromTriplets(entries.begin(), entries.end());
  DefaultSolver<> solver(P, q, A, V::Zero(n - 2), {NonnegativeConeT<>(n - 2)});
  solved(solver);
  double expected = -0.5 * n * q.mean() * q.mean();
  check(std::abs(solver.solution().obj_val - expected) <
            1e-7 * std::abs(expected),
        "convex regression objective");
}

// A weak control input makes the narrow order lose accuracy despite
// the singleton fixing the initial, unpenalized state. The original
// AMD initialization can solve this system without any IPM steps.
void weakControlEqualities() {
  constexpr int steps = 48, n = 2 * steps + 1, m = steps + 1;
  M P(n, n), A(m, n);
  P.setIdentity();
  P.coeffRef(0, 0) = 0.;
  V b = V::Zero(m);
  double weight = 0.;
  for (int i = 0; i < steps; ++i) {
    A.insert(i, i) = 1.;
    A.insert(i, i + 1) = -.5;
    A.insert(i, steps + 1 + i) = 1e-3;
    // Minimize (1 + weight) y^2 + u^2 subject to .5 y - .001 u = x.
    // The minimum is the next weight times x^2.
    weight = 1. / (.25 / (1. + weight) + 1e-6);
  }
  A.insert(steps, 0) = 1.;
  b[steps] = 1.;
  DefaultSolver<> solver(P, V::Zero(n), A, b, {ZeroConeT<>(m)});
  solved(solver);
  check(std::abs(solver.solution().obj_val - .5 * weight) < 1e-8 * weight,
        "weak control objective");
}

// A constrained variable has zero curvature, so the first diagonal
// requires a row interchange. Check both sides of the compact KKT limit
// and the fallback for a badly scaled but independent equation.
void compactEqualities() {
  constexpr int m = 12;
  for (int n : {20, 21}) {
    M P(n, n), A(m, n);
    for (int j = 1; j < n; ++j)
      P.insert(j, j) = 2.;
    P.insert(3, 5) = -.25;
    P.insert(5, 3) = -.25;
    for (int i = 0; i < m; ++i) {
      A.insert(i, i) = 1.;
      A.insert(i, m + i % (n - m)) = .5;
    }
    const V x = V::LinSpaced(n, -2., 2.), z = V::LinSpaced(m, -.5, .5);
    for (bool scaled : {false, true}) {
      if (scaled) {
        A.coeffRef(0, 0) *= 0x1p-30;
        A.coeffRef(0, m) *= 0x1p-30;
      }
      const V q = -P * x - A.transpose() * z, b = A * x;
      DefaultSolver<> solver(P, q, A, b, {ZeroConeT<>(m)});
      solver.solve();
      const auto r = solver.solution();
      const auto info = solver.info().linsolver;
      const bool compact = n + m == 32 && !scaled;
      const size_t nnz = compact ? P.nonZeros() + 2 * A.nonZeros()
                                 : A.nonZeros();
      check(r.status == Status::Solved && r.iterations == 0 &&
                info.name == "lu" && info.nnzA == nnz &&
                (r.x - x).norm() < 1e-10 && r.s.isZero(0.) &&
                (A * r.x - b).norm() < 1e-12 &&
                (P * r.x + q + A.transpose() * r.z).norm() < 1e-12,
            "compact equality solve or scaled basis fallback");
    }
  }
}

// Rank-two curvature leaves a singular KKT system even after imposing
// the equality. The feasible point (-1, 0, 0, 0, -1) minimizes the cost.
void singularEquality() {
  V u(5), v(5);
  u << -1, 1, -1, 2, 1;
  v << -1, 1, -2, -1, -2;
  M P = (u * u.transpose() / 16 + 16 * v * v.transpose()).sparseView();
  M A(1, 5);
  A.insert(0, 0) = -2;
  A.insert(0, 1) = 1;
  const V q = -48 * v, b = V::Constant(1, 2.);
  DefaultSolver<> solver(P, q, A, b, {ZeroConeT<>(1)});
  solved(solver);
  auto r = solver.solution();
  check(std::abs(r.obj_val + 72) < 1e-8 && (A * r.x - b).norm() < 1e-8 &&
            (P * r.x + q + A.transpose() * r.z).norm() < 1e-8,
        "singular equality solution in original units");
}

void largeEqualitySolutions() {
  const double eps = std::ldexp(1., -40);
  for (int n : {2, 3}) {
    M P(n, n), A(2, n);
    P.setIdentity();
    A.insert(0, 0) = 1;
    A.insert(0, 1) = 1;
    A.insert(1, 0) = 1;
    A.insert(1, 1) = n == 2 ? 1 + eps : 1;
    if (n == 3)
      A.insert(1, 2) = eps;
    V q = V::Zero(n), b(2), expected(n);
    b << 0, 1;
    if (n == 2)
      expected << -1 / eps, 1 / eps;
    else {
      q << -1, 1, 0;
      expected << 1, -1, 1 / eps;
    }
    DefaultSolver<> solver(P, q, A, b, {ZeroConeT<>(2)});
    solved(solver);
    const auto r = solver.solution();
    check((r.x - expected).norm() < 1e-8 && (A * r.x - b).norm() <= 1e-8 &&
              (P * r.x + q + A.transpose() * r.z).norm() <= 1e-8 &&
              r.s.isZero(0),
          "large solution to nearly parallel equations");
  }
}
// A large unrelated RHS can make even a unit contradiction disappear
// from the normwise residual. Check the returned rays in original units.
void scaledEqualityCertificates() {
  for (int n : {3, 80}) {
    for (double sign : {1., -1.}) {
      M P(n, n), A(3, n);
      P.setIdentity();
      A.insert(0, 0) = 1.;
      A.insert(1, 1) = 1.;
      A.insert(2, 1) = sign;
      A.insert(2, 2) = 0.; // a stored zero cannot distinguish the rows
      V b(3);
      b << 1e12, 0., 1.;
      const V q = V::Zero(n);
      auto checkPrimal = [&](DefaultSolver<> &solver) {
        solver.solve();
        auto r = solver.solution();
        check(r.status == Status::PrimalInfeasible && r.x.isZero(0.) &&
                  r.s.isZero(0.) && b.dot(r.z) == -1. &&
                  (A.transpose() * r.z).isZero(0.) && std::isnan(r.obj_val) &&
                  std::isnan(r.obj_val_dual),
              "masked contradiction");
      };
      DefaultSolver<> solver(P, q, A, b, {ZeroConeT<>(3)});
      checkPrimal(solver);
      DefaultSettings<> opt;
      opt.presolve_enable = false;
      DefaultSolver<> direct(P, q, A, b, {ZeroConeT<>(3)}, opt);
      direct.solve();
      check(direct.info().status != Status::Solved, "masked without presolve");
      int calls = 0;
      solver.set_termination_callback([&](const DefaultInfo<> &) {
        ++calls;
        return false;
      });
      checkPrimal(solver);
      check(calls > 0, "missing equality callback");
      solver.set_termination_callback(
          [](const DefaultInfo<> &) { return true; });
      solver.solve();
      check(solver.info().status == Status::CallbackTerminated,
            "overrode callback termination");
      A.coeffRef(2, 2) = std::ldexp(1., -35);
      DefaultSolver<> distinct(P, q, A, b, {ZeroConeT<>(3)});
      distinct.solve();
      check(distinct.info().status != Status::PrimalInfeasible,
            "small distinct coefficient lost");
      A.coeffRef(2, 1) = A.coeffRef(2, 2) = 0.;
      DefaultSolver<> empty(P, q, A, b, {ZeroConeT<>(3)});
      checkPrimal(empty);
    }

    M P(n, n), A(1, n);
    P.setIdentity();
    P.coeffRef(1, 1) = 0.;
    A.insert(0, 0) = 1.;
    A.insert(0, 1) = 0.;
    V q = V::Zero(n), b = V::Constant(1, 1e12);
    q[1] = -2.;
    DefaultSolver<> unbounded(P, q, A, b, {ZeroConeT<>(1)});
    unbounded.solve();
    auto r = unbounded.solution();
    check(r.status == Status::DualInfeasible && q.dot(r.x) == -1. &&
              (A * r.x).isZero(0.) && (P * r.x).isZero(0.) && r.z.isZero(0.) &&
              r.s.isZero(0.) && std::isnan(r.obj_val) &&
              std::isnan(r.obj_val_dual),
          "masked free direction");
    q[0] = 1e12;
    DefaultSolver<> free(P, q, M(0, n), V(0), {});
    free.solve();
    check(free.info().status == Status::DualInfeasible &&
              q.dot(free.solution().x) == -1.,
          "unconstrained free direction");
    q[0] = 0.;
    P.coeffRef(1, 1) = std::ldexp(1., -30);
    DefaultSolver<> bounded(P, q, A, b, {ZeroConeT<>(1)});
    bounded.solve();
    check(bounded.info().status != Status::DualInfeasible,
          "small curvature treated as zero");
  }
}

// A consistent singular system with a null column and zero-curvature
// state variables. Without pivot shifts LDL cannot eliminate the null
// column. Recover a solution without changing the configured settings.
void unshiftedEqualities() {
  constexpr int m = 48, n = 2 * m + 1;
  M P(n, n), A(m, n);
  for (int i = 0; i < m; ++i) {
    P.insert(m + i, m + i) = 1.;
    A.insert(i, i) = 1.;
    A.insert(i, m + i) = 1e-4;
  }
  V x = V::LinSpaced(n, -1., 1.), z = V::LinSpaced(m, 1., 2.);
  x[n - 1] = 0.;
  const V q = -P * x - A.transpose() * z, b = A * x;
  DefaultSettings<> opt;
  opt.static_regularization_enable = false;
  opt.dynamic_regularization_enable = false;
  DefaultSolver<> solver(P, q, A, b, {ZeroConeT<>(m)}, opt);
  solved(solver);
  auto r = solver.solution();
  check(solver.info().linsolver.name == "sparse_lu" && r.x.isApprox(x, 1e-10) &&
            r.z.isApprox(z, 1e-10) && (A * r.x - b).norm() < 1e-10 &&
            (P * r.x + q + A.transpose() * r.z).norm() < 1e-10,
        "singular equality recovery");
}

// Least squares on an inconsistent system can have a tiny normwise
// residual but a large error in one equation or cost component.
void inconsistentRecovery() {
  constexpr int n = 70;
  M P(n, n), A(3, n);
  P.setIdentity();
  A.insert(0, 0) = 1.;
  A.insert(1, 0) = 2.;
  A.insert(2, 2) = 1.;
  V b(3), q = V::Zero(n);
  b << 0., 1., 1e8;
  DefaultSolver<> primal(P, q, A, b, {ZeroConeT<>(3)});
  primal.solve();
  check(primal.info().status != Status::Solved, "inconsistent equality fit");

  P.coeffRef(0, 0) = P.coeffRef(1, 1) = 0.;
  q[0] = 1.;
  q[2] = 1e8;
  M B(1, n);
  B.insert(0, 0) = 1.;
  B.insert(0, 1) = 1.;
  DefaultSettings<> opt;
  opt.static_regularization_enable = opt.dynamic_regularization_enable = false;
  DefaultSolver<> dual(P, q, B, V::Zero(1), {ZeroConeT<>(1)}, opt);
  dual.solve();
  check(dual.info().status != Status::Solved, "inconsistent stationarity fit");

  // A relative check on each RHS can also hide a unit discrepancy
  // when all components are large.
  M H(2, 2), C(3, 2);
  H.setIdentity();
  C.insert(0, 0) = 1.;
  C.insert(1, 1) = 1.;
  C.insert(2, 0) = 1.;
  C.insert(2, 1) = 1.;
  b << 1e9, 1e9, 2e9 + 1.;
  DefaultSolver<> dependent(H, V::Constant(2, 1e9), C, b, {ZeroConeT<>(3)});
  dependent.solve();
  check(dependent.info().status == Status::PrimalInfeasible,
        "masked inconsistent row sum");
  M D(1, 2);
  D.insert(0, 0) = 1.;
  D.insert(0, 1) = -1.;
  DefaultSolver<> ray(M(2, 2), Eigen::Vector2d(1e9, 1. - 1e9), D, V::Zero(1),
                      {ZeroConeT<>(1)});
  ray.solve();
  check(ray.info().status == Status::DualInfeasible,
        "masked unbounded direction");

  // A rounded product makes [3, -1] appear to be a null vector.
  // The actual determinant of the input doubles is nonzero.
  M R(2, n);
  R.insert(0, 0) = 1.;
  R.insert(1, 0) = 3.;
  R.insert(0, 1) = .3;
  R.insert(1, 1) = 3. * .3;
  P.setIdentity();
  opt.max_iter = 1;
  DefaultSolver<> distinct(P, V::Zero(n), R, Eigen::Vector2d(0., 1.),
                           {ZeroConeT<>(2)}, opt);
  distinct.solve();
  check(distinct.info().status != Status::PrimalInfeasible,
        "rounded product accepted as an exact dependency");
}

void contradictoryEqualities() {
  // The nearly parallel middle row obscures an exact contradiction.
  // Changing the last row by a tiny amount restores feasibility at a
  // large x. A small normalized residual alone cannot tell them apart.
  V b(3);
  b << 0, 0, 1;
  DefaultSettings<> opt;
  opt.max_iter = 10;
  for (double sign : {1., -1.}) {
    M P(3, 3), A(3, 3);
    P.insert(1, 1) = 1;
    P.insert(2, 2) = 1;
    for (int j = 0; j < 2; ++j) {
      A.insert(0, j) = 1;
      A.insert(1, j) = j ? 1 + 1. / 65536 : 1;
      A.insert(2, j) = sign;
    }
    DefaultSolver<> bad(P, V::Zero(3), A, b, {ZeroConeT<>(3)}, opt);
    bad.solve();
    auto r = bad.solution();
    check(r.status == Status::PrimalInfeasible &&
              (A.transpose() * r.z).norm() <= opt.tol_infeas_rel &&
              std::abs(1 + b.dot(r.z)) <= opt.tol_infeas_rel,
          "contradictory equalities");
    A.insert(2, 2) = std::ldexp(1., -32);
    DefaultSolver<> large(P, V::Zero(3), A, b, {ZeroConeT<>(3)}, opt);
    large.solve();
    check(large.info().status != Status::PrimalInfeasible,
          "feasible nearly dependent equalities");
  }
}

void extremeEqualities() {
  // The first coefficient cannot be equilibrated with bounded row and
  // column factors alone. Both z and residuals must use input units.
  M P(2, 2), A(3, 2);
  P.setIdentity();
  A.insert(0, 0) = 1e12;
  A.insert(1, 1) = 1e3;
  // An identically zero row must be left alone.
  V b = Eigen::Vector3d(2e12, -3e3, 0);
  DefaultSolver<> solver(P, V::Zero(2), A, b, {ZeroConeT<>(3)});
  solved(solver);
  auto result = solver.solution();
  check((result.x - Eigen::Vector2d(2, -3)).norm() < 1e-8 &&
            (result.x + A.transpose() * result.z).norm() < 1e-8,
        "extreme equality unscaling");
}

void presolve() {
  M P(3, 3), A(6, 3);
  P.setIdentity();
  for (int i = 0; i < 3; ++i) {
    A.insert(i, i) = 2;
    A.insert(i + 3, i) = -2;
  }
  V q = Eigen::Vector3d(3, -2, 1);
  V b = V::Ones(6);
  b.head(3).setConstant(1e30);
  std::vector<SupportedConeT<>> cones{NonnegativeConeT<>(3),
                                      NonnegativeConeT<>(3)};
  DefaultSolver<> solver(P, q, A, b, cones);
  solved(solver);
  auto r = solver.solution();
  check(!solver.is_data_update_allowed() && r.z.head(3).isZero() &&
            r.s.head(3).isConstant(get_infinity()) &&
            (r.x - Eigen::Vector3d(-.5, 2, -.5)).norm() < 1e-6,
        "remove a complete cone");
  b.setConstant(std::numeric_limits<double>::infinity());
  DefaultSolver<> free(P, q, A, b, cones);
  solved(free);
  check((free.solution().x + q).norm() < 1e-8, "remove all constraints");
  b.setOnes();
  b[4] = 1e30;
  DefaultSolver<> mixed(P, q, A, b, {ZeroConeT<>(2), NonnegativeConeT<>(4)});
  solved(mixed);
  check(mixed.solution().s[4] == get_infinity() && mixed.solution().z[4] == 0 &&
            mixed.solution().s.head(2).isZero() &&
            mixed.info().linsolver.nnzA == 13,
        "remove inequality after equality rows");
}

// The equality fixes 2*x[1]+x[2] = -1/8, so the objective is
// (u - 3.25)^2 - 10.5, u = 2*x[0] + x[1] - 2*x[2].
// The independent last bound permits a huge x[3] which must not
// hide an equality error or an inaccurate objective.
void unpenalizedDirection() {
  const Eigen::Vector4d v(2, 1, -2, 0), q(-13, -7.5, 12.5, 0);
  M P = (2 * v * v.transpose()).sparseView(), A(5, 4);
  A.insert(0, 1) = 2;
  A.insert(0, 2) = 1;
  A.insert(1, 0) = .25;
  A.insert(2, 1) = 1. / 256;
  A.insert(4, 3) = 1. / 256;
  A.insert(3, 2) = 4;
  V b(5);
  b << -.125, .46875, 65. / 65536, 32765.5, -9. / 4096;
  DefaultSolver<> solver(P, q, A, b, {ZeroConeT<>(1), NonnegativeConeT<>(4)});
  unsigned calls = 0;
  double elapsed = 0;
  solver.set_termination_callback([&](const DefaultInfo<> &info) {
    check(info.iterations == calls++ && info.solve_time >= elapsed,
          "discontinuous iteration or time");
    elapsed = info.solve_time;
    return false;
  });
  solved(solver);
  auto r = solver.solution();
  check(std::abs(r.obj_val + 10.5) <= 1e-7 &&
            std::abs(2 * r.x[1] + r.x[2] + .125) <= 1e-7 &&
            (P * r.x + q + A.transpose() * r.z).norm() <= 1e-6,
        "unpenalized direction masked an inaccurate solution");
  auto limited = solver.get_settings();
  limited.max_iter = 26;
  solver.update_settings(limited);
  calls = 0;
  elapsed = 0;
  solver.solve();
  check(solver.info().iterations <= limited.max_iter &&
            calls <= limited.max_iter + 1,
        "iteration budget");
}

// Convexity makes the rightmost slope an upper bound and the leftmost
// a lower bound. Fit a line steeper than allowed in either direction.
void slopeBounds() {
  constexpr int n = 64, m = 3 * n - 4;
  M P(n, n), A(m, n);
  P.setIdentity();
  V b = V::Zero(m);
  b.head(2 * n - 2).setOnes();
  for (int j = 0; j < n - 1; ++j) {
    A.insert(j, j) = -1;
    A.insert(j, j + 1) = 1;
    A.insert(n - 1 + j, j) = 1;
    A.insert(n - 1 + j, j + 1) = -1;
    if (j < n - 2) {
      A.insert(2 * n - 2 + j, j) = -1;
      A.insert(2 * n - 2 + j, j + 1) = 2;
      A.insert(2 * n - 2 + j, j + 2) = -1;
    }
  }
  for (double sign : {-1., 1.}) {
    const V expected = sign * V::LinSpaced(n, -.5 * (n - 1), .5 * (n - 1));
    DefaultSolver<> solver(P, -2 * expected, A, b, {NonnegativeConeT<>(m)});
    solved(solver);
    const auto r = solver.solution();
    check((r.x - expected).lpNorm<Eigen::Infinity>() < 1e-5 &&
              r.z.head(n - 2).isZero(0) && r.z.segment(n, n - 2).isZero(0) &&
              (A * r.x + r.s - b).norm() < 1e-6 &&
              (r.x - 2 * expected + A.transpose() * r.z).norm() < 1e-6,
          "bounds implied by monotone first differences");
  }
  // The affine fit is tight at every second difference and at the
  // first lower slope bound. Row scaling amplifies small errors in
  // the multipliers by three orders of magnitude.
  A *= 1000.;
  b *= 24.;
  P *= .001;
  V point = V::LinSpaced(n, 0., -.024 * (n - 1));
  point.array() -= 5300.;
  V dual = V::Zero(m);
  dual[n - 1] = 4096.;
  for (int j = 0; j < n - 2; ++j)
    dual[2 * n - 2 + j] = 4096. * (n - j - 1.) / n;
  const V q = -.001 * point - A.transpose() * dual;
  DefaultSolver<> solver(P, q, A, b, {NonnegativeConeT<>(m)});
  solved(solver);
  const auto r = solver.solution();
  check((r.x - point).lpNorm<Eigen::Infinity>() < 1e-5 && r.z.minCoeff() >= 0 &&
            (A * r.x + r.s - b).lpNorm<Eigen::Infinity>() <= 1e-8 &&
            (P * r.x + q + A.transpose() * r.z).lpNorm<Eigen::Infinity>() <=
                1e-8,
        "stationarity with scaled slope constraints");
}

// Eliminate the third member of each independent box-constrained triple.
// The solution is interior with one multiplier of 1/2 per equality.
void affineBox() {
  constexpr int groups = 48, n = 3 * groups, m = groups + 2 * n;
  M P(n, n), A(m, n);
  P.setIdentity();
  V b = V::Zero(m), q(n);
  b.head(groups).setConstant(6.);
  b.segment(groups, n).setConstant(8.);
  for (int j = 0; j < n; ++j) {
    const double a = 1. + (j % 3);
    A.insert(j / 3, j) = a;
    A.insert(groups + j, j) = 1;
    A.insert(groups + n + j, j) = -1;
    q[j] = -1. - .5 * a;
  }
  DefaultSolver<> solver(P, q, A, b,
                         {ZeroConeT<>(groups), NonnegativeConeT<>(2 * n)});
  solved(solver);
  const auto r = solver.solution();
  check(solver.info().linsolver.nnzA < 4 * n &&
            (r.x.array() - 1.).abs().maxCoeff() < 1e-6 &&
            (r.z.head(groups).array() - .5).abs().maxCoeff() < 1e-6 &&
            (A * r.x + r.s - b).norm() < 1e-6 &&
            (r.x + q + A.transpose() * r.z).norm() < 1e-6,
        "affine box substitution and multiplier recovery");
}

// The first upper bound is x[0] <= 3/8, even when its entire row is
// smaller than the absolute infeasibility tolerance. A positive first
// coordinate cannot be a recession direction. Repeat beyond the dense
// correction limit and with a callback observing the IPM.
void weakLinearBounds() {
  for (int n : {1, 65})
    for (int exponent : {45, 80, 256, 700, 1022})
      for (bool observe : {false, true}) {
        const double f = std::ldexp(1., -exponent);
        M P(n, n), A(2 * n, n);
        V q = -V::Ones(n), b(2 * n);
        for (int j = 0; j < n; ++j) {
          const double a = j ? 1. : f;
          A.insert(j, j) = a;
          A.insert(n + j, j) = -1.;
          b[j] = .375 * a;
          b[n + j] = 1.;
        }
        DefaultSettings<> opt;
        opt.presolve_enable = !observe;
        for (bool inconsistent : {false, true}) {
          // A lower bound of 1/2 contradicts the small row.
          b[n] = inconsistent ? -.5 : 1.;
          DefaultSolver<> model(P, q, A, b, {NonnegativeConeT<>(2 * n)}, opt);
          int calls = 0;
          if (observe)
            model.set_termination_callback([&](const DefaultInfo<> &) {
              ++calls;
              return false;
            });
          model.solve();
          check(!observe || calls > 0, "row scaling bypassed callback");
          const auto sol = model.solution();
          check(sol.x.allFinite() && sol.s.allFinite() && sol.z.allFinite(),
                "nonfinite result for weak linear bound");
          if (!inconsistent) {
            check(sol.status == Status::Solved && sol.r_prim <= 1.e-8 &&
                      sol.r_dual <= 1.e-8 &&
                      std::abs(sol.x[0] - .375) <= 1.e-8 &&
                      std::abs(f * sol.z[0] - 1.) <= 1.e-8 &&
                      std::abs(sol.obj_val + .375 * n) <=
                          1.e-8 * std::max(1., .375 * n),
                  "weak bound misclassified as a recession direction");
          } else if (exponent == 1022) {
            // The first normalized coefficient must be at least 8/f.
            check(sol.status == Status::NumericalError,
                  "unrepresentable certificate");
          } else {
            check(sol.status == Status::PrimalInfeasible &&
                      sol.z.minCoeff() >= 0. &&
                      std::abs(1. + b.dot(sol.z)) <= 1.e-8 &&
                      (A.transpose() * sol.z).stableNorm() <= 1.e-8,
                  "weak bound certificate is invalid");
          }
        }
      }
}

// Recovering an affine coordinate one ulp from its exact value can
// change either an equality or a slack by more than tol_feas. Subtract
// the known point before applying the large row on binary64 platforms.
void affineRoundoff() {
  const double scale = 134217728.;
  {
    M P(2, 2), A(3, 2);
    P.insert(0, 0) = 1. / 16;
    P.insert(1, 1) = 1. / 64;
    A.insert(0, 0) = scale;
    A.insert(0, 1) = -1.75 * scale;
    A.insert(1, 1) = scale / 8;
    A.insert(2, 1) = -2048.;
    V q(2), b(3);
    q << 2.515625, -1.59375;
    b << 3.25 * scale, -scale / 4, 4096.;
    DefaultSolver<> solver(P, q, A, b, {ZeroConeT<>(1), NonnegativeConeT<>(2)});
    solved(solver);
    const auto &r = solver.solution();
    check(std::abs((r.x[0] + .25) - 1.75 * (r.x[1] + 2.)) * scale <= 1e-8 &&
              std::abs(r.x[1] + 2.) <= 1e-12,
          "rounded affine coordinate violates original equality");
  }
  {
    M P(2, 2), A(2, 2);
    P.insert(0, 0) = 4.;
    P.insert(1, 1) = 64.;
    A.insert(0, 0) = -3. / 256;
    A.insert(0, 1) = -2. / 256;
    A.insert(1, 1) = scale;
    V q(2), b(2);
    q << 6.625, -48.25;
    b << 15. / 1024, 8.75 * scale;
    DefaultSolver<> solver(P, q, A, b, {ZeroConeT<>(1), NonnegativeConeT<>(1)});
    solved(solver);
    const auto &r = solver.solution();
    check(std::abs((r.x[1] - .75) * scale + (r.s[1] - 8. * scale)) <= 1e-8 &&
              std::abs(r.x[0] + 1.75) <= 1e-12,
          "rounded affine coordinate loses inactive slack");
  }
}

// Single lower bounds leave some entries at their unconstrained minima
// and others exactly at zero. The remaining entries have active uppers.
void independentCoordinates() {
  constexpr int n = 96, m = n + n / 2;
  M P(n, n), A(m, n);
  P.setIdentity();
  V q(n), b = V::Zero(m);
  b.tail(n / 2).setConstant(2.);
  for (int j = 0; j < n; ++j) {
    A.insert(j, j) = -1;
    q[j] = j < n / 4 ? -1 : j < n / 2 ? 1 : -3;
    if (j >= n / 2)
      A.insert(j + n / 2, j) = 1;
  }
  DefaultSolver<> solver(P, q, A, b, {NonnegativeConeT<>(m)});
  solved(solver);
  const auto r = solver.solution();
  check(r.z.head(n / 4).isZero(0) && r.s.segment(n / 4, n / 4).isZero(0) &&
            (r.x.head(n / 4).array() - 1.).abs().maxCoeff() < 1e-8 &&
            (r.x.tail(n / 2).array() - 2.).abs().maxCoeff() < 1e-7 &&
            (A * r.x + r.s - b).norm() < 1e-6 &&
            (r.x + q + A.transpose() * r.z).norm() < 1e-6,
        "independent lower bound elimination");
}

void impliedUpperBounds() {
  // Nonnegative pairs with x + 2y = 4 imply x <= 4, y <= 2.
  // An explicit tighter bound must stay active. In the last pair x
  // can be negative, so the upper bound on y cannot be deduced.
  constexpr int pairs = 40, n = pairs * 2, m = pairs + 2 * n;
  M P(n, n), A(m, n);
  P.setIdentity();
  V q = V::Zero(n), b = V::Zero(m);
  b.head(pairs).setConstant(4.);
  b.segment(pairs, n).setConstant(8.);
  for (int j = 0; j < n; ++j) {
    A.insert(j / 2, j) = 1 + (j % 2);
    A.insert(pairs + j, j) = 1;
    A.insert(pairs + n + j, j) = -1;
  }
  b[pairs] = .5;
  q[0] = -4.;
  b[pairs + n - 1] = 3.;
  b[m - 2] = 5.;
  q[n - 1] = -20.;
  DefaultSolver<> solver(P, q, A, b,
                         {ZeroConeT<>(pairs), NonnegativeConeT<>(2 * n)});
  solved(solver);
  auto r = solver.solution();
  check(std::abs(r.x[0] - .5) < 1e-6 && std::abs(r.x[n - 1] - 3.) < 1e-6 &&
            r.z[pairs] > 0 && r.z[pairs + n - 1] > 0 &&
            r.z.segment(pairs + 1, n - 3).isZero(0) &&
            (A * r.x + r.s - b).norm() < 1e-7 &&
            (P * r.x + q + A.transpose() * r.z).norm() < 1e-7,
        "implied upper bounds");
}
void homogeneousPresolve() {
  // Interleave cone types. Each group has a fixed variable, two linked
  // substitutions, a bound implied by an equality, and an active bound.
  constexpr int groups = 16, n = 8 * groups, m = 14 * groups;
  M P(n, n), A(m, n);
  P.setIdentity();
  V optimum(n), b = V::Zero(m), z = V::Zero(m);
  std::vector<SupportedConeT<>> cones;
  for (int k = 0; k < groups; ++k) {
    const int i = 14 * k, j = 8 * k;
    optimum.segment(j, 8) << 0, 2, 1, 2, 3, 4, 1, 0;
    z.segment(i, 4) << 2, -3, 1, .5;
    z[i + 11] = 2;
    A.insert(i, j) = 1;
    A.insert(i + 1, j + 1) = 1;
    A.insert(i + 1, j + 2) = -2;
    A.insert(i + 2, j + 3) = 1;
    A.insert(i + 2, j + 1) = -1;
    A.insert(i + 2, j) = -1;
    A.insert(i + 3, j + 2) = 1;
    A.insert(i + 3, j + 4) = 1;
    A.insert(i + 3, j + 5) = -1;
    for (int h = 0; h < 8; ++h)
      A.insert(i + 4 + h, j + h) = -1;
    A.insert(i + 12, j + 1) = -2;
    b[i + 12] = 1;
    A.insert(i + 13, j + 7) = -2;
    cones.emplace_back(ZeroConeT<>(4));
    cones.emplace_back(NonnegativeConeT<>(10));
  }
  A.makeCompressed();
  V q = -optimum - A.transpose() * z;
  DefaultSolver<> solver(P, q, A, b, cones);
  for (bool enabled : {false, true, true}) {
    auto o = solver.get_settings();
    o.presolve_enable = enabled;
    solver.update_settings(o);
    solved(solver);
    auto r = solver.solution();
    check((r.x - optimum).norm() < 1e-5 && (A * r.x + r.s - b).norm() < 1e-7 &&
              (P * r.x + q + A.transpose() * r.z).norm() < 1e-7 &&
              std::abs(r.obj_val - (.5 * optimum + q).dot(optimum)) < 1e-5,
          "restored solution");
    for (int i = 0; i < m; i += 14)
      check(r.s.segment(i, 4).isZero(0) &&
                r.s.segment(i + 4, 10).minCoeff() >= 0 &&
                r.z.segment(i + 4, 10).minCoeff() >= 0 &&
                (!enabled ||
                 (r.z[i + 9] == 0 && r.z[i + 12] == 0 && r.z[i + 13] == 0)),
            "restored bounds");
    const auto nnz = solver.info().linsolver.nnzA;
    check(enabled ? nnz < size_t(n + m + A.nonZeros())
                  : nnz >= size_t(n + m + A.nonZeros()),
          "presolve should shrink the KKT system");
  }
  auto o = solver.get_settings();
  o.max_iter = 1;
  solver.update_settings(o);
  solver.solve();
  check(solver.info().iterations <= 1 &&
            solver.info().status == Status::MaxIterations,
        "presolve budget");
  // A contradictory row on a fixed zero must survive presolve.
  b[4] = -1;
  DefaultSolver<> infeasible(P, q, A, b, cones);
  infeasible.solve();
  auto ray = infeasible.solution();
  check(ray.status == Status::PrimalInfeasible &&
            std::abs(b.dot(ray.z) + 1) < 1e-8 &&
            (A.transpose() * ray.z).norm() <= 1e-8,
        "fixed-variable contradiction");
}

void nearlyDependentEqualities() {
  // Generate q and b from an exact complementary primal-dual pair.
  const double eps = std::ldexp(1., -23);
  Eigen::MatrixXd rows(6, 4);
  rows.row(0) << 1, -1, 2, -2;
  rows.row(1) << 1 + 3 * eps, -1 - 3 * eps, 2 + eps, -2 - eps;
  rows.bottomRows(4).setIdentity();
  M A = rows.sparseView(), P(4, 4);
  P.insert(0, 0) = .125;
  P.insert(1, 1) = 2;
  V x(4), z(6), s(6);
  x << -.5, -.375, -.25, 1.75;
  z << 1, .25, 0, 0, 0, 1;
  s << 0, 0, .125, 4, 32, 0;
  V q = -(P * x + A.transpose() * z), b = A * x + s;
  DefaultSolver<> solver(P, q, A, b, {ZeroConeT<>(2), NonnegativeConeT<>(4)});
  solved(solver);
  const auto r = solver.solution();
  check(std::abs(r.obj_val - x.dot(.5 * (P * x) + q)) <= 1e-7 &&
            (A * r.x + r.s - b).norm() <= 1e-7 &&
            (P * r.x + q + A.transpose() * r.z).norm() <= 1e-7,
        "nearly dependent equality rows");
}

void explicitSlacks() {
  // Each equation has two bounded slacks. Alternate active and
  // inactive equations, with the bounds on either side in row order.
  constexpr int groups = 24, n = 3 * groups, m = 3 * groups + 1;
  M P(n, n), A(m, n);
  V b = V::Zero(m), q = V::Zero(n);
  for (int i = 0; i < groups; ++i) {
    P.insert(i, i) = 1;
    q[i] = i % 2 ? -2 : 0;
    b[groups + i] = 1;
    A.insert(groups + i, i) = 1;
    A.insert(i, groups + i) = -3;
    A.insert(groups + i, groups + i) = 2;
    A.insert(groups + i, 2 * groups + i) = 4;
    A.insert(2 * groups + i, 2 * groups + i) = -5;
  }
  // With another coefficient in the bound row it is not a slack.
  A.insert(0, 0) = 1;
  // Retain an equality whose multiplier is negative.
  A.insert(m - 1, 0) = 1;
  b[m - 1] = .25;
  A.makeCompressed();
  std::vector<SupportedConeT<>> cones{
      NonnegativeConeT<>(groups), ZeroConeT<>(groups),
      NonnegativeConeT<>(groups), ZeroConeT<>(1)};
  DefaultSolver<> solver(P, q, A, b, cones);
  for (bool enabled : {false, true}) {
    auto o = solver.get_settings();
    o.presolve_enable = enabled;
    solver.update_settings(o);
    solved(solver);
    auto r = solver.solution();
    check((A * r.x + r.s - b).norm() < 1e-7 &&
              (P * r.x + q + A.transpose() * r.z).norm() < 1e-7 &&
              r.z[m - 1] < 0 && r.s[m - 1] == 0 &&
              r.s.segment(groups, groups).isZero(0) && r.s.minCoeff() >= 0 &&
              r.z.head(groups).minCoeff() >= 0 &&
              r.z.segment(2 * groups, groups).minCoeff() >= 0,
          "explicit slack recovery");
    check(std::abs(r.obj_val - (.03125 - 1.5 * (groups / 2))) < 1e-6,
          "explicit slack objective");
    if (enabled)
      check(solver.info().linsolver.nnzA < size_t(n + m),
            "explicit slacks should shrink the factorization");
  }
}

void weakCurvature() {
  M P(2, 2), A(4, 2);
  P.insert(0, 0) = 1e-10;
  P.insert(1, 1) = 1e-10;
  A.insert(0, 0) = A.insert(1, 1) = 1;
  A.insert(2, 0) = A.insert(3, 1) = -1;
  V b(4), q(2);
  b << 1, 2, 0, 0;
  q << -1, 1;
  DefaultSolver<> solver(P, q, A, b, {NonnegativeConeT<>(4)});
  solved(solver);
  auto r = solver.solution();
  check(std::abs(r.x[0] - 1) + std::abs(r.x[1]) < 1e-7 &&
            (A * r.x + r.s - b).norm() < 1e-7 &&
            (P * r.x + q + A.transpose() * r.z).norm() < 1e-7,
        "weak curvature with a feasible origin");
}

void signPresolve() {
  // Dense negative rows follow from the lower bounds. A mixed-sign
  // row is necessary for the optimum and must survive the reduction.
  {
    constexpr int n = 6, m = 100;
    M P(n, n), A(m, n);
    P.setIdentity();
    V q = V::Constant(n, -1), b = V::Zero(m);
    for (int j = 0; j < n; ++j) {
      A.insert(j, j) = -2;
      for (int i = n; i < m; ++i)
        A.insert(i, j) = i == n && j == 0 ? 1 : -0.1;
    }
    DefaultSolver<> solver(P, q, A, b, {NonnegativeConeT<>(m)});
    solved(solver);
    auto r = solver.solution();
    check((A * r.x + r.s - b).norm() < 1e-7 &&
              (r.x + q + A.transpose() * r.z).norm() < 1e-7 &&
              r.z[n] > .1 && r.z.tail(m - n - 1).isZero(0) &&
              r.s.minCoeff() >= 0,
          "redundant sign constraints");
  }
  // Recover multipliers on nonunit lower bounds. The last coordinate
  // has negative cost and must remain free to move away from zero.
  {
    constexpr int n = 80, m = n + 4;
    M P(n, n), A(m, n);
    P.setIdentity();
    V q = V::Constant(n, 2), b = V::Zero(m);
    q[n - 1] = -3;
    b.tail(4).setOnes();
    for (int j = 0; j < n; ++j) {
      A.insert(j, j) = -2;
      for (int i = n; i < m; ++i)
        A.insert(i, j) = 1;
    }
    DefaultSolver<> solver(P, q, A, b, {NonnegativeConeT<>(m)});
    solved(solver);
    auto r = solver.solution();
    check(r.x.head(n - 1).isZero(0) && std::abs(r.x[n - 1] - 1) < 1e-7 &&
              (r.x + q + A.transpose() * r.z).norm() < 1e-7 &&
              r.z.minCoeff() >= 0,
          "monotone variables and restored multipliers");
  }
}

void explicitResiduals() {
  // The repeated design rows fit their mean. The two residuals for
  // each fitted coordinate have opposite signs and magnitude one.
  constexpr int p = 24, m = 2 * p, n = p + m;
  M P(n, n), A(m, n);
  V b(m);
  for (int i = 0; i < m; ++i) {
    P.insert(p + i, p + i) = 1;
    A.insert(i, i % p) = 1;
    A.insert(i, p + i) = 1;
    b[i] = i % p + (i < p ? -1 : 1);
  }
  DefaultSolver<> solver(P, V::Zero(n), A, b, {ZeroConeT<>(m)});
  solved(solver);
  auto r = solver.solution();
  check(std::abs(r.obj_val - p) < 1e-10 &&
            (A * r.x - b).norm() < 1e-10 &&
            (P * r.x + A.transpose() * r.z).norm() < 1e-10,
        "least-squares residuals and multipliers");
}

void affinePresolve(bool mixedBounds) {
  // Fixed variables and two linked substitutions with nonzero RHS.
  // Cross terms in P and an active bound on a shifted variable exercise
  // both the translated linear cost and dual recovery.
  constexpr int groups = 16, n = 5 * groups, m = 5 * groups;
  M P(n, n), A(m, n);
  P.setIdentity();
  V point(n), z(m);
  for (int k = 0; k < groups; ++k) {
    const int j = 5 * k, i = 3 * k, r = 3 * groups + 2 * k;
    point.segment(j, 5) << 2, 1, 1, 3, .5;
    z.segment(i, 3) << 2, -3, 1;
    z.segment(r, 2) << .75, .5;
    P.insert(j, j + 4) = .25;
    P.insert(j + 1, j + 2) = .25;
    A.insert(i, j) = 1;
    A.insert(i + 1, j + 1) = 1;
    A.insert(i + 1, j + 2) = 2;
    A.insert(i + 2, j + 1) = 1;
    A.insert(i + 2, j + 3) = 1;
    A.insert(r, j + 3) = mixedBounds ? -1 : 1;
    A.insert(r + 1, j) = 1;
    A.insert(r + 1, j + 4) = 1;
  }
  const M full = P.selfadjointView<Eigen::Upper>();
  const V q = -(full * point + A.transpose() * z), b = A * point;
  DefaultSolver<> solver(P, q, A, b, {ZeroConeT<>(3 * groups),
                                     NonnegativeConeT<>(2 * groups)});
  solved(solver);
  auto r = solver.solution();
  check((r.x - point).norm() < 1e-6 && (A * r.x + r.s - b).norm() < 1e-7 &&
            (full * r.x + q + A.transpose() * r.z).norm() < 1e-7 &&
            r.z.tail(2 * groups).minCoeff() >= 0 &&
            solver.info().linsolver.nnzA < size_t(n + m),
        "affine variable recovery");
}

void singletonFallback() {
  // Nine fixed variables are below the usual threshold for linked
  // substitutions. Other equalities have three independent entries.
  constexpr int n = 96, m = 16;
  M P(n, n), A(m, n);
  P.setIdentity();
  V x = V::Zero(n), z = V::Zero(m);
  for (int j = 0; j < 9; ++j) {
    A.insert(j, j) = 2;
    z[j] = j - 4;
  }
  for (int i = 9; i < 12; ++i) {
    const int first = 9 + 3 * (i - 9);
    x.segment(first, 3) << 1, 1, -2;
    for (int j = first; j < first + 3; ++j)
      A.insert(i, j) = 1;
  }
  for (int i = 12; i < m; ++i) {
    A.insert(i, i + 6) = 1;
    z[i] = 1;
  }
  V q = -(x + A.transpose() * z);
  DefaultSolver<> solver(P, q, A, V::Zero(m),
                         {ZeroConeT<>(12), NonnegativeConeT<>(4)});
  solved(solver);
  auto r = solver.solution();
  check((r.x - x).norm() < 1e-6 && (A * r.x + r.s).norm() < 1e-7 &&
            (r.x + q + A.transpose() * r.z).norm() < 1e-7 &&
            solver.info().linsolver.nnzA < size_t(n + m),
        "singleton fallback and dual recovery");
}

// The pure quadratic has no curvature along the second coordinate.
// The least-squares bound weight changes the starting point only.
void weightedInitialBounds() {
  M P(2, 2), A(3, 2);
  P.insert(0, 0) = 1;
  A.insert(0, 0) = 1;
  A.insert(0, 1) = -1;
  A.insert(1, 0) = -1;
  A.insert(2, 1) = -1;
  V b(3);
  b << 1000, 0, 0;
  DefaultSettings<> opt;
  opt.presolve_enable = false;
  DefaultSolver<> solver(P, V::Zero(2), A, b,
                         {ZeroConeT<>(1), NonnegativeConeT<>(2)}, opt);
  solved(solver);
  auto r = solver.solution();
  check(std::abs(r.x[0] - b[0]) < 1e-7 && std::abs(r.x[1]) < 1e-7 &&
            std::abs(r.z[2] - b[0]) < 1e-7,
        "weighted initialization must preserve the bound and its dual");
}

void largeInitialShifts() {
  // The least-squares point lies below the lower bound while the
  // redundant nonnegativity row has a large positive slack.
  M P(2, 2), A(4, 2);
  P.insert(0, 0) = 1e-10;
  P.insert(1, 1) = 1e-10;
  A.insert(0, 0) = 1;
  A.insert(0, 1) = -1;
  A.insert(1, 0) = 1;
  A.insert(2, 0) = -1;
  A.insert(3, 1) = -1;
  V b(4);
  b << 0, 1e7, -9e6, 0;
  DefaultSettings<> opt;
  opt.presolve_enable = false;
  DefaultSolver<> solver(P, V::Ones(2), A, b,
                         {ZeroConeT<>(1), NonnegativeConeT<>(3)}, opt);
  solved(solver);
  auto r = solver.solution();
  check((r.x.array() - 9e6).abs().maxCoeff() < 1e-5 &&
            std::abs(r.z[2] - 2.0018) < 1e-8 &&
            r.z.tail(3).minCoeff() >= 0,
        "large initial shifts and active lower bound");
}

// A large linear cost in the first variable makes the overall dual
// residual small even when a bound multiplier in the second is inaccurate.
void boundStationarity() {
  for (double coefficient : {-1., 2.}) {
    M P(2, 2), A(1, 2);
    P.insert(0, 0) = 1.;
    A.insert(0, 1) = coefficient;
    V q(2);
    q << -1e4, (coefficient < 0 ? 1. : -1.);
    DefaultSolver<> solver(P, q, A, V::Zero(1), {NonnegativeConeT<>(1)});
    solved(solver);
    const auto r = solver.solution();
    check(std::abs(r.x[0] - 1e4) < 1e-7 && coefficient * r.x[1] <= 1e-8 &&
              r.z[0] >= 0 && std::abs(q[1] + coefficient * r.z[0]) <= 1e-8,
          "local stationarity at a variable bound");
    const double dual = std::hypot(r.x[0] + q[0], q[1] + coefficient * r.z[0]);
    check(std::abs(r.r_dual - dual / (1e4 + r.x.norm() + r.z.norm())) < 1e-15,
          "residual uses the returned multiplier");
  }
}

void originalUnits() {
  // Keep the IPM in use on these small systems. The same strongly
  // convex objective can have an independent bound or two coupled
  // active inequalities at the known solution (1, 2).
  DefaultSettings<> opt;
  opt.presolve_enable = false;
  M P(2, 2);
  P.setIdentity();
  const V point = Eigen::Vector2d(1., 2.);
  for (bool coupled : {false, true}) {
    M A = -P;
    V z = Eigen::Vector2d(8192., 0.);
    if (coupled) {
      A.insert(0, 1) = A.insert(1, 0) = .5;
      z << 1024., 2048.;
    }
    const V q = -point - A.transpose() * z;
    V b = A * point;
    if (!coupled)
      b[1] = 0.;
    DefaultSolver<> solver(P, q, A, b, {NonnegativeConeT<>(2)}, opt);
    solved(solver);
    const auto r = solver.solution();
    const V primal = A * r.x + r.s - b;
    const V dual = r.x + q + A.transpose() * r.z;
    check((r.x - point).lpNorm<Eigen::Infinity>() < 1e-6 &&
              r.z.minCoeff() >= 0. && r.s.minCoeff() >= 0. &&
              primal.lpNorm<Eigen::Infinity>() <= 1e-8 &&
              dual.lpNorm<Eigen::Infinity>() <= 1e-8,
          "unscaled inequality equations");
    const double rp =
        primal.norm() / (b.lpNorm<Eigen::Infinity>() + r.x.norm() + r.s.norm());
    const double rd =
        dual.norm() / (q.lpNorm<Eigen::Infinity>() + r.x.norm() + r.z.norm());
    check(std::abs(r.r_prim - rp) < 1e-15 && std::abs(r.r_dual - rd) < 1e-15,
          "refinement reports residuals of the returned vectors");
  }
  // Subtract the known solution before adding the terms, so that a
  // residual smaller than one ulp of b is visible on MSVC too.
  for (int n : {2, 4}) {
    M H(n, n), A(n + 1, n);
    H.setIdentity();
    const V expected = V::LinSpaced(n, 1., n);
    V b = V::Zero(n + 1);
    for (int j = 0; j < n; ++j) {
      const double scale = std::ldexp(1., 29 - 3 * j);
      A.insert(0, j) = scale;
      A.insert(j + 1, j) = -1.;
      b[0] += scale * expected[j];
    }
    DefaultSolver<> solver(H, -expected, A, b,
                           {ZeroConeT<>(1), NonnegativeConeT<>(n)}, opt);
    solved(solver);
    const auto r = solver.solution();
    check(
        std::abs((A * (r.x - expected))[0]) <= 1e-8 &&
            (r.x - expected + A.transpose() * r.z).lpNorm<Eigen::Infinity>() <=
                1e-8,
        "unscaled large equality");
  }
}

void largeRightHandSides() {
  // The solution (1, 2) is unchanged when we rescale the equality or
  // move the loose upper bound. Only the first inequality binds.
  DefaultSettings<> opt;
  opt.presolve_enable = false;
  const V expected = Eigen::Vector2d(1., 2.);
  M P(2, 2);
  P.setIdentity();
  P *= 16.;
  for (bool loose : {false, true}) {
    const double scale = loose ? 1. : 0x1p25;
    M A(4, 2);
    A.insert(0, 0) = -.25 * scale;
    A.insert(0, 1) = .5 * scale;
    A.insert(1, 0) = -1.;
    A.insert(1, 1) = .5;
    A.insert(2, 0) = .5;
    A.insert(2, 1) = -1.;
    A.insert(3, 1) = 1.;
    V multiplier(4), slack(4);
    multiplier << -.5 / scale, 1., 0., 0.;
    slack << 0., 0., 1., (loose ? 0x1p30 - 2. : 64.);
    const V q = -P * expected - A.transpose() * multiplier;
    const V b = A * expected + slack;
    DefaultSolver<> solver(P, q, A, b, {ZeroConeT<>(1), NonnegativeConeT<>(3)},
                           opt);
    solved(solver);
    const auto r = solver.solution();
    // Subtract the known values first to expose errors below an ulp
    // of the large RHS, even when long double has binary64 precision.
    const V primal = A * (r.x - expected) + (r.s - slack);
    const V dual = P * (r.x - expected) + A.transpose() * (r.z - multiplier);
    check((r.x - expected).norm() < 1e-6 && r.s[0] == 0. &&
              r.s.minCoeff() >= 0. && r.z.tail(3).minCoeff() >= 0. &&
              primal.lpNorm<Eigen::Infinity>() <= 1e-8 &&
              dual.lpNorm<Eigen::Infinity>() <= 1e-8,
          "large equality and loose upper bound in original units");
  }

  // The RHS looks large only because the entire equality is expressed
  // in different units. Holding the homogeneous scale fixed here can
  // leave the stationarity error above tolerance.
  Eigen::MatrixXd R = Eigen::MatrixXd::Zero(5, 5);
  R.diagonal() << 8., .125, .125, .5, .5;
  R(0, 1) = .5;
  R(1, 2) = 1.;
  R(2, 4) = .25;
  const M H = (R.transpose() * R).eval().sparseView();
  M A(2, 5);
  A.insert(0, 1) = -0x1p21;
  A.insert(0, 2) = -7. * 0x1p21;
  A.insert(0, 3) = 4. * 0x1p21;
  A.insert(1, 2) = 32.;
  A.insert(1, 4) = 64.;
  V point(5), multiplier(2), slack(2);
  point << 1.5, -1.5, 1., -1., .25;
  multiplier << 5. * 0x1p-25, 0.;
  slack << 0., 16.;
  const V q = -H * point - A.transpose() * multiplier;
  DefaultSolver<> solver(H, q, A, A * point + slack,
                         {ZeroConeT<>(1), NonnegativeConeT<>(1)});
  solved(solver);
  const auto r = solver.solution();
  check((A * (r.x - point) + (r.s - slack)).lpNorm<Eigen::Infinity>() <= 1e-8 &&
            (H * (r.x - point) + A.transpose() * (r.z - multiplier))
                    .lpNorm<Eigen::Infinity>() <= 1e-8,
        "stationarity after a change of equality units");
}

void complementaryRefinement() {
  // At (1, 2) the first inequality binds with multiplier 2^-22. A small
  // dual residual relative to ||x|| can still be large relative to Px.
  DefaultSettings<> opt;
  opt.presolve_enable = false;
  M P(2, 2), A(2, 2);
  P.setIdentity();
  P *= 0x1p-6;
  A.insert(0, 0) = -0x1p22;
  A.insert(1, 0) = A.insert(0, 1) = .5;
  A.insert(1, 1) = -1.;
  const V point = Eigen::Vector2d(1., 2.);
  const V normal = Eigen::Vector2d(0x1p-22, 0.);
  const V q = -P * point - A.transpose() * normal;
  V b = A * point;
  b[1] += 1.;
  DefaultSolver<> solver(P, q, A, b, {NonnegativeConeT<>(2)}, opt);
  solved(solver);
  const auto r = solver.solution();
  check(
      (r.x - point).norm() < 1e-7 &&
          (A * (r.x - point) + r.s - Eigen::Vector2d(0., 1.)).norm() <= 1e-8 &&
          (P * r.x + q + A.transpose() * r.z).norm() <= 1e-8 &&
          r.s.minCoeff() >= 0. && r.z.minCoeff() >= 0. && r.s.dot(r.z) <= 1e-8,
      "complementary correction with a large row");

  // Strongly convex and feasible. Restarting at a near-optimum can
  // incorrectly suggest an approximate ray when the rows are tiny.
  // The coupled system needs eight binding rows. Leave room to
  // solve the final system after adding the last violated row.
  for (int n : {3, 4, 16}) {
    const bool coupled = n == 16;
    M H(n, n), B(n, n);
    V expected = V::LinSpaced(n, 1., n), z = V::Zero(n);
    for (int j = 0; j < n; ++j) {
      const bool active = j % 2 == 0;
      const double scale = active ? (coupled ? 0x1p28 : 0x1p29) : 1.;
      H.insert(j, j) = (coupled ? 0x1p-12 : 0x1p-8) / scale;
      B.insert(j, j) = -1. / scale;
      if (coupled)
        B.insert(j, (j + 1) % n) = .5 / scale;
      expected[j] *= scale;
      if (active)
        z[j] = scale;
    }
    const V cost = -H * expected - B.transpose() * z;
    V slack = V::Zero(n);
    for (int j = 1; j < n; j += 2)
      slack[j] = 1.;
    const V bound = B * expected + slack;
    DefaultSolver<> qp(H, cost, B, bound, {NonnegativeConeT<>(n)}, opt);
    solved(qp);
    const auto solution = qp.solution();
    const double optimum = expected.dot(.5 * (H * expected) + cost);
    check((B * (solution.x - expected) + (solution.s - slack)).norm() <= 1e-8 &&
              (H * solution.x + cost + B.transpose() * solution.z).norm() <=
                  1e-8 &&
              solution.s.minCoeff() >= 0. && solution.z.minCoeff() >= 0. &&
              std::abs(solution.obj_val - optimum) <= 1e-8 * optimum,
          "feasible optimum with a tiny active bound");
  }
}

void componentwiseResiduals() {
  // A large inactive row can mask errors in the returned slack.
  {
    M P(2, 2), A(2, 2);
    P.setIdentity();
    A.insert(0, 0) = -1e5;
    A.insert(1, 1) = 1e4;
    V b = Eigen::Vector2d(0., 1e4);
    DefaultSolver<> solver(P, Eigen::Vector2d(1., -2.), A, b,
                           {NonnegativeConeT<>(2)});
    solved(solver);
    const auto r = solver.solution();
    const V residual = A * r.x + r.s - b;
    check(std::abs(residual[0]) <= 1e-8 &&
              std::abs(r.r_prim - residual.norm() /
                        (1e4 + r.x.norm() + r.s.norm())) <= 1e-15,
          "local slack and reported primal residual");
  }

  // The first lower bound makes the global residual small even when the
  // second variable violates its much smaller bound.
  M P(2, 2), A(2, 2);
  P.setIdentity();
  A = -P;
  V q(2), b(2);
  q << 0., 1e4;
  b << -1e5, 0.;
  DefaultSolver<> bounds(P, q, A, b, {NonnegativeConeT<>(2)});
  solved(bounds);
  check(bounds.solution().x[1] >= -1e-8, "small bound next to a large bound");

  // A shared multiplier cannot be corrected independently for one
  // variable. Both components must satisfy stationarity together.
  M H(3, 3), C(1, 3);
  H.setIdentity();
  C.insert(0, 1) = -1.;
  C.insert(0, 2) = -1.;
  V g(3);
  g << -1e3, 1., 1.;
  DefaultSolver<> coupled(H, g, C, V::Zero(1), {NonnegativeConeT<>(1)});
  solved(coupled);
  const auto r = coupled.solution();
  for (int j : {1, 2})
    check(std::abs(r.x[j] + g[j] - r.z[0]) <= 1e-8,
          "local stationarity with a shared multiplier");
}

// Dividing the first equation by its RHS would reduce both coefficients
// below the infeasibility tolerance. A separate small bound must not
// cause the solver to treat this feasible equation as a contradiction.
void largeForcingRow() {
  M P(2, 2), A(4, 2);
  P.setIdentity();
  A.insert(0, 0) = 1.;
  A.insert(0, 1) = 1.;
  A.insert(1, 0) = -1.;
  A.insert(2, 1) = -1.;
  A.insert(3, 1) = 1e-5;
  V q(2), b(4);
  q << 1e5, 0.;
  b << 1e9, 0., 0., 1e-5;
  for (bool presolve : {false, true}) {
    // Also exercise cancellation in A'z after eliminating x[0].
    if (presolve)
      A.coeffRef(1, 0) = -1e5;
    DefaultSettings<> opt;
    opt.presolve_enable = presolve;
    DefaultSolver<> solver(P, q, A, b, {ZeroConeT<>(1), NonnegativeConeT<>(3)},
                           opt);
    solved(solver);
    const auto r = solver.solution();
    check(std::abs(r.x.sum() - b[0]) <= 1e-8 * b[0] &&
              std::abs(r.x[1] - 1.) <= (presolve ? 1e-8 : 1e-4),
          "large equality with a small bound");
  }
}

int main() {
  largeForcingRow();
  componentwiseResiduals();
  originalUnits();
  largeRightHandSides();
  complementaryRefinement();
  boundStationarity();
  weightedInitialBounds();
  largeInitialShifts();
  singletonFallback();
  affinePresolve(false);
  affinePresolve(true);
  explicitResiduals();
  signPresolve();
  explicitSlacks();
  weakCurvature();
  slopeBounds();
  affineBox();
  weakLinearBounds();
  affineRoundoff();
  independentCoordinates();
  impliedUpperBounds();
  largeEqualitySolutions();
  contradictoryEqualities();
  scaledEqualityCertificates();
  unshiftedEqualities();
  inconsistentRecovery();
  nearlyDependentEqualities();
  homogeneousPresolve();
  unpenalizedDirection();
  weakControlEqualities();
  compactEqualities();
  singularEquality();
  extremeEqualities();
  presolve();
  convexRegression();
  apiChecks();
  scalingSweep();
  small();
  diagonalCosts();
  standardPositive();
  conflictingStandardRows();
  sparseCosts();
  projectedIntervals();
  contradictoryFixedRows();
  parallelBounds();
  combinedBounds();
  rowCycle();
  smallActiveSet();
  largeBoundUnits();
  certificates();
  certificateBudget();
  synthetic();
}
