// Fixtures adapted from Clarabel.rs tests/basic_{socp,expcone,powcone,
// genpowcone,sdp} and mixed_conic. Oxford Control Group, Apache-2.0.
#include "../src/conic.hpp"
#include <clarabel.hpp>
#include <iostream>
using namespace clarabel;
using D = Eigen::MatrixXd;
using V = Eigen::VectorXd;
using Cones = std::vector<SupportedConeT<>>;
using Status = SolverStatus;
namespace {
int failures = 0;
V check(const char *name, const D &P, const V &q, const D &A, const V &b,
        Cones cones, Status expected, double objective = 0, double tol = 1e-6,
        DefaultSettings<> opt = {}) {
  DefaultSolver<> solver(P.sparseView(), q, A.sparseView(), b, cones, opt);
  solver.solve();
  auto r = solver.solution();
  bool ok = r.status == expected;
  if (expected == Status::Solved) {
    ok &= std::abs(r.obj_val - objective) < tol &&
          std::abs(r.obj_val_dual - objective) < tol &&
          r.r_prim <= opt.tol_feas && r.r_dual <= opt.tol_feas;
  } else if (expected == Status::PrimalInfeasible) {
    ok &= std::isnan(r.obj_val) && std::abs(b.dot(r.z) + 1) < 1e-8 &&
          (A.transpose() * r.z).lpNorm<Eigen::Infinity>() < 1e-8;
  } else if (expected == Status::DualInfeasible) {
    ok &= std::isnan(r.obj_val) && std::abs(q.dot(r.x) + 1) < 1e-8 &&
          (A * r.x + r.s).lpNorm<Eigen::Infinity>() < 1e-8 &&
          (P * r.x).lpNorm<Eigen::Infinity>() < 1e-8;
  }
  if (!ok) {
    ++failures;
    std::cerr << name << " status " << int(r.status) << " obj " << r.obj_val
              << " dual " << r.obj_val_dual << " residuals " << r.r_prim << " "
              << r.r_dual << " iter " << r.iterations << "\n";
  }
  return r.x;
}

void closedConeChecks() {
  // Verify closed faces, including zero and singular slacks. Also
  // perturb only the implied slack or only the dual vector.
  auto test = [](const Cones &cones, const V &s, const V &z, const V &implied,
                 bool expected, double tol = 1e-8) {
    if (detail::ConeSystem::verify(cones, s, z, implied, tol, 1e-8) !=
        expected) {
      ++failures;
      std::cerr << "Unexpected cone check for " << s.transpose() << "\n";
    }
  };
  using V3 = Eigen::Vector3d;
  const V3 zero = V3::Zero(), edge(0., 0., 1.);
  const Cones exponential{ExponentialConeT<>()};
  test(exponential, edge, V3(0., 1., 0.), edge, true);
  test(exponential, edge, zero, V3(.01, 0., 1.), false);
  test(exponential, edge, V3(1., 0., 0.), edge, false);
  test(exponential, zero, zero, V3(1., 1e-300, 1.), false);

  const Cones power{PowerConeT<>(.25)};
  test(power, V3::Ones(), V3(.25, .75, -1.), V3::Ones(), true);
  test(power, zero, V3(.25, .75, -1.1), zero, false);
  const Cones general{GenPowerConeT<>({.5, .5}, 2)};
  const Eigen::Vector4d s(5., 5., 3., 4.), z(2.5, 2.5, -3., -4.);
  test(general, s, z, s, true);
  test(general, s, z, Eigen::Vector4d(5., 5., 4., 4.), false);

  const Cones psd{PSDTriangleConeT<>(2)};
  test(psd, edge, V3(1., 0., 0.), edge, true, 0.);
  test(psd, zero, zero, V3(1., 2., 1.), false);
  const Cones partial{PSDTriangleConeT<>(2), SecondOrderConeT<>(2)};
  const V zeros = V::Zero(5);
  V zPartial(5);
  zPartial << 1., 2., 1., 1., 0.;
  test(partial, zeros, zPartial, zeros, false);
  if (!detail::ConeSystem::verify(partial, zeros, zPartial, zeros, 1e-8, 1e-8,
                                  false))
    ++failures;
  zPartial[4] = 2.;
  if (detail::ConeSystem::verify(partial, zeros, zPartial, zeros, 1e-8, 1e-8,
                                 false))
    ++failures;

  // Opposite errors cancel in the full dot product. Their absolute
  // sum across the two cone blocks must still exceed the gap tolerance.
  const Cones pair{SecondOrderConeT<>(2), SecondOrderConeT<>(2)};
  const Eigen::Vector4d edgePair(1., 1., 1., 1.), dual(1., -1., 1., -1.);
  const Eigen::Vector4d perturbed(1. + 8e-9, 1., 1. - 8e-9, 1.);
  test(pair, edgePair, dual, edgePair, true);
  test(pair, perturbed, dual, edgePair, false);
  test(pair, edgePair, dual, perturbed, false);

  // Only share the check when the entire slack agrees. A change at
  // the far end of a long tail can break membership or complementarity.
  const Cones large{SecondOrderConeT<>(129)};
  V point = V::Zero(129), normal = V::Zero(129);
  point[0] = point[128] = normal[0] = 1.;
  normal[128] = -1.;
  V implied = point;
  test(large, point, normal, point, true);
  test(large, point, normal, implied, true);
  implied[128] += 1e-6;
  test(large, point, normal, implied, false);
  implied[128] -= 2e-6;
  test(large, point, normal, implied, false);
}

void spectralBounds() {
  // The constant matrix has eigenvalues -1 and 4. At x=(1,0) both
  // bounds are active and their multipliers are one and two. The
  // common supporting projector is [1,2][1,2]' / 5 in packed form.
  const double root2 = std::sqrt(2.);
  D A = D::Zero(6, 2), P = D::Identity(2, 2);
  V b(6), q(2), expected(6);
  A << -1., -2., 0., 0., -1., -2., -1., 1., 0., 0., -1., 1.;
  b << 3., -2. * root2, 0., 3., -2. * root2, 0.;
  q << 2., 0.;
  expected << .2, .4 * root2, .8, .4, .8 * root2, 1.6;
  const Cones pair{PSDTriangleConeT<>(2), PSDTriangleConeT<>(2)};
  DefaultSolver<> solver(P.sparseView(), q, A.sparseView(), b, pair);
  solver.solve();
  auto r = solver.solution();
  if (r.status != Status::Solved || r.iterations ||
      !r.x.isApprox(Eigen::Vector2d(1., 0.), 1e-12) ||
      !r.s.isApprox(b - A * r.x, 1e-12) || !r.z.isApprox(expected, 1e-12) ||
      (P * r.x + q + A.transpose() * r.z).norm() > 1e-12)
    ++failures;

  // Missing or unequal diagonal coefficients and a variable
  // off-diagonal entry all change the scalar lower bound.
  auto scalar = [&](Eigen::Vector3d column, double d, double optimum) {
    check("general PSD pencil", D::Zero(1, 1), V::Ones(1), column,
          Eigen::Vector3d(0., root2, d), {PSDTriangleConeT<>(2)},
          Status::Solved, optimum, 1e-7);
  };
  scalar({-1., 0., 0.}, 2., .5);
  scalar({-1., 0., -2.}, 0., 1. / root2);
  scalar({-1., .5 * root2, -1.}, 0., 2. / 3.);

  // A general block and three scalar identity shifts. At x=1/4
  // every slack is a positive multiple of ||v||² I - vv'. The two
  // opposite scalar bounds fix the point even if the first matrix
  // has a missing diagonal coefficient.
  A.setZero(151, 1);
  b.resize(151);
  Cones blocks;
  int row = 0;
  for (int order : {6, 7, 8, 11}) {
    blocks.emplace_back(PSDTriangleConeT<>(order));
    const double scale = order == 6 ? 8. : order == 8 ? .125 : 4.;
    const double a = order == 6   ? -.75
                     : order == 7 ? .5
                     : order == 8 ? -.25
                                  : -.5;
    V v = V::LinSpaced(order, 0., order - 1.);
    v[0] = 1.;
    for (int j = 0; j < order; ++j)
      for (int i = 0; i <= j; ++i, ++row) {
        if (i == j && !(order == 6 && j == 5))
          A(row, 0) = a;
        const double value = (i == j ? v.squaredNorm() : 0.) - v[i] * v[j];
        b[row] = (i == j ? 1. : root2) * scale * value + .25 * A(row, 0);
      }
  }
  const double linear = 11.885323660714286;
  check("mixed PSD bounds", D::Constant(1, 1, .3125), V::Constant(1, linear), A,
        b, blocks, Status::Solved, .25 * (linear + .125 * .3125), 1e-8);
}

// Each block has a known kernel vector v at the solution. A positive
// multiple of vv' is a complementary dual. The active normals have a
// positive dependence, so the same point also admits arbitrarily large
// multipliers with severe cancellation in the dual objective.
void dependentMatrices() {
  struct Block {
    std::vector<double> v;
    double scale, multiplier;
  };
  auto test = [&](const D &P, const V &point, const D &directions,
                  const std::vector<Block> &blocks, bool offDiagonal) {
    Cones cones;
    int rows = 0;
    for (const auto &block : blocks) {
      cones.emplace_back(PSDTriangleConeT<>(block.v.size()));
      rows += int(cones.back().dim);
    }
    D A = D::Zero(rows, point.size());
    V slack(rows), dual(rows);
    int i = 0, k = 0;
    for (const auto &block : blocks) {
      Eigen::Map<const V> v(block.v.data(), block.v.size());
      const double norm = v.squaredNorm();
      for (int j = 0; j < v.size(); ++j)
        for (int l = 0; l <= j; ++l, ++i) {
          if (l == j)
            A.row(i) = directions.row(k);
          const double h = (j == l ? 1. : std::sqrt(2.)) * v[j] * v[l];
          slack[i] = block.scale * ((j == l ? norm : 0.) - h);
          dual[i] = block.multiplier * h / norm;
        }
      ++k;
    }
    if (offDiagonal)
      A(1, 0) = .25;
    const V q = -P * point - A.transpose() * dual;
    const double optimum = point.dot(.5 * (P * point) + q);
    const V x = check("dependent matrix normals", P, q, A, A * point + slack,
                      cones, Status::Solved, optimum, 1e-8);
    if (!x.isApprox(point, 1e-7))
      ++failures;
  };
  D P(3, 3), directions(4, 3);
  P << .9375, .5625, .125, .5625, 1.9375, .75, .125, .75, 1.125;
  directions << .25, -1.25, 1.25, .25, 0., -.25, -.5, .25, .25, -1., .25, -1.25;
  test(P, Eigen::Vector3d(1.75, -1., -.25), directions,
       {{{1, 1, 1, 1, 1, -1, -1}, .25, .0625},
        {{1, 1, -1, -1, 1, 1, -1, -1}, .5, 4.},
        {{1, -1, -1, 1, 1, 1, -1, -1, 1, -1, -1}, 8., .5},
        {{1, -1}, 2., 2.}},
       false);
  P.setZero(2, 2);
  P.diagonal() << .5, .8125;
  directions.resize(3, 2);
  directions << -.75, -1., -.75, .75, 1., 0.;
  test(
      P, Eigen::Vector2d(1.5, -1.25), directions,
      {{{1, 1, 2, 3, 4, 5, 6, 7, 8}, 8., 8.}, {{1}, 1., 2.}, {{1, 1}, 8., .25}},
      true);
}

void linearSlices() {
  // Four independent cone bounds, one fixed and one bounded variable.
  // The gradients at the known optimum determine all the multipliers.
  D A = D::Zero(16, 6), P = D::Identity(6, 6);
  V b = V::Zero(16), q = V::Ones(6);
  A(0, 0) = A(3, 1) = A(4, 1) = A(6, 2) = A(7, 2) = A(8, 2) = -1.;
  A(13, 3) = A(14, 4) = A(15, 5) = -1.;
  b << 0., 3., -4., 0., 0., -2., 0., 0., 0., 3., 4., 0., 1., 0., 1., -.5;
  const Cones cones{SecondOrderConeT<>(3),
                    PowerConeT<>(.25),
                    GenPowerConeT<>({.125, .375, .5}, 2),
                    ExponentialConeT<>(),
                    ZeroConeT<>(1),
                    NonnegativeConeT<>(1)};
  V point(6), dual(16);
  point << 5., 2., 5., 1., -1., .5;
  dual << 6., -3.6, 4.8, .75, 2.25, 3., .75, 2.25, 3., -3.6, -4.8, -2., -2., 2.,
      0., 1.5;
  DefaultSolver<> solver(P.sparseView(), q, A.sparseView(), b, cones);
  solver.solve();
  auto r = solver.solution();
  if (r.status != Status::Solved || r.iterations ||
      !r.x.isApprox(point, 1e-12) || !r.z.isApprox(dual, 1e-12) ||
      !r.s.isApprox(b - A * point, 1e-12) ||
      std::abs(r.obj_val - r.obj_val_dual) > 1e-10) {
    std::cerr << "Incorrect solution on fixed cone slices\n";
    ++failures;
  }
  solver.set_termination_callback([](const DefaultInfo<> &) { return true; });
  solver.solve();
  if (solver.info().status != Status::CallbackTerminated)
    ++failures;
  solver.unset_termination_callback();
  DefaultSettings<> opt;
  opt.max_iter = 1;
  solver.update_settings(opt);
  solver.solve();
  if (solver.info().iterations != 1 ||
      solver.info().status != Status::MaxIterations)
    ++failures;
  opt.max_iter = 200;
  opt.time_limit = 0.;
  solver.update_settings(opt);
  solver.solve();
  if (solver.info().status != Status::MaxTime)
    ++failures;

  using V3 = Eigen::Vector3d;
  auto bound = [&](SupportedConeT<> cone, const V3 &a, const V3 &rhs,
                   double expected) {
    check("scalar cone bound", D::Zero(1, 1), V::Ones(1), a, rhs, {cone},
          Status::Solved, expected, 1e-7);
  };
  bound(ExponentialConeT<>(), V3(0., 0., -1.), V3(-1., 0., 0.), 0.);
  bound(SecondOrderConeT<>(3), V3(-1., 0., 0.), V3::Zero(), 0.);
  // A missing entry, a distinct coefficient or constant, a variable
  // tail or an affine exponential argument prevents the reduction.
  bound(PowerConeT<>(.5), V3(-1., 0., 0.), V3(0., 1., 2.), 4.);
  bound(PowerConeT<>(.5), V3(-1., -4., 0.), V3(0., 0., 2.), 1.);
  bound(PowerConeT<>(.5), V3(-1., -1., 0.), V3(0., 3., 2.), 1.);
  bound(SecondOrderConeT<>(3), V3(-1., -.5, 0.), V3(0., 1., 0.), 2.);
  bound(ExponentialConeT<>(), V3(1., 0., -1.), V3(1., 1., 0.), 1.);
  // The optimizing endpoint and its multiplier are not representable.
  bound(SecondOrderConeT<>(3), V3(-3., 0., 0.), V3(0., 1., 0.), 1. / 3.);

  // A single upper bound can have several repeated coefficients or
  // two fixed arguments before its only coefficient. Check the full
  // supporting normal, including its orientation along the fixed tail.
  auto upper = [&](SupportedConeT<> cone, const V &a, const V &rhs,
                   const V &normal) {
    DefaultSolver<> lp(D::Zero(1, 1).sparseView(), V::Constant(1, -8.),
                       a.sparseView(), rhs, {cone});
    lp.solve();
    const auto answer = lp.solution();
    if (answer.status != Status::Solved || answer.iterations ||
        answer.x[0] != 2. || answer.obj_val != -16. ||
        !(answer.s == rhs - 2. * a) || !answer.z.isApprox(normal, 1e-14) ||
        std::abs(answer.s.dot(answer.z)) > 1e-12 ||
        lp.info().linsolver.name != "presolve")
      ++failures;
  };
  upper(ExponentialConeT<>(), V3(0., 0., 2.), V3(0., 3., 7.), V3(-4., -4., 4.));
  using V5 = Eigen::Matrix<double, 5, 1>;
  upper(GenPowerConeT<>({.125, .375, .5}, 2), V5(2., 2., 2., 0., 0.),
        V5(9., 9., 9., 3., 4.), V5(.5, 1.5, 2., -2.4, -3.2));

  // Two coincident lower bounds and an upper bound give [2, 4].
  // Reverse the linear objective, then make the interval empty.
  const Cones interval{SecondOrderConeT<>(3), PowerConeT<>(.5),
                       NonnegativeConeT<>(1)};
  A.resize(7, 1);
  b.resize(7);
  A << -2., 0., 0., -1., -1., 0., 2.;
  b << 1., 3., 4., 1., 1., 3., 8.;
  for (double c : {3., -2.}) {
    DefaultSolver<> lp(D::Zero(1, 1).sparseView(), V::Constant(1, c),
                       A.sparseView(), b, interval);
    lp.solve();
    auto answer = lp.solution();
    if (answer.status != Status::Solved || answer.iterations ||
        answer.x[0] != (c > 0 ? 2. : 4.) || !(answer.s == b - A * answer.x) ||
        std::abs(c + A.col(0).dot(answer.z)) > 1e-12 ||
        std::abs(answer.s.dot(answer.z)) > 1e-12)
      ++failures;
  }
  b[6] = 2.;
  check("empty cone interval", D::Zero(1, 1), V::Ones(1), A, b, interval,
        Status::PrimalInfeasible);
  check("unbounded scalar cone", D::Zero(1, 1), -V::Ones(1), V3(-1., 0., 0.),
        V3(1., 3., 4.), {SecondOrderConeT<>(3)}, Status::DualInfeasible);
}

// Equal blocks can share a scaling even when their directions differ.
// Compare with independent barriers before and after the points diverge.
void repeatedBlocks() {
  const Cones cones = {ExponentialConeT<>(), ExponentialConeT<>(),
                       ExponentialConeT<>(), PowerConeT<>(.3),
                       PowerConeT<>(.3), PowerConeT<>(.6)};
  const int n = 3 * int(cones.size());
  Eigen::SparseMatrix<double> A(n, 1);
  V b = V::Zero(n), e = V::Ones(n), h = V::Zero(n);
  detail::ConeSystem system;
  int degree = 1;
  system.setup(cones, A, b, e, h, degree);
  V s = h, z = h, ds = V::Constant(n, .1), dz = V::Constant(n, -.2);
  system.initialize(s, z);
  // Same point, different power exponents.
  s.tail<3>() = s.segment<3>(9);
  z.tail<3>() = z.segment<3>(9);
  ds[6] += .25;
  dz[12] -= .125;
  for (bool split : {false, true}) {
    if (split) {
      s[3] -= .125;
      z[12] += .25;
    }
    for (bool dual : {false, true}) {
      system.dual = dual;
      system.scale(s, z, h, .5);
      V offset = s;
      system.correct(offset, z, ds, dz, .75, .2);
      const size_t owners[] = {0, 0, 0, 3, 3, 5};
      for (size_t k = 0; k < cones.size(); ++k) {
        const int i = 3 * int(k);
        detail::Barrier independent;
        const auto H = independent.scale(cones[k], s.segment<3>(i),
                                         z.segment<3>(i), .5, dual);
        const auto corr = independent.correction(
            cones[k], z.segment<3>(i), ds.segment<3>(i), .75 * dz.segment<3>(i));
        const Eigen::Vector3d expected =
            s.segment<3>(i) + (.2 * independent.grad - corr);
        if (system.blocks[k].scaling != (split ? k : owners[k]) ||
            !system.values[k].isApprox(H, 1e-13) ||
            !h.segment<3>(i).isApprox(H.diagonal(), 1e-13) ||
            !offset.segment<3>(i).isApprox(expected, 1e-13)) {
          ++failures;
          std::cerr << "Repeated cone mismatch at block " << k << "\n";
        }
      }
    }
  }
}
// Two interleaved upper envelopes, with a fixed variable in the first
// coordinate. Their active constraints have u = 1/4 and u = -1/8.
void exponentialEnvelopes() {
  constexpr int count = 32, m = 3 * count + 2;
  D A = D::Zero(m, 3);
  V b = V::Zero(m), q(3);
  q << 1, 1, 0;
  Cones cones;
  int row = 0;
  for (int k = 0; k < count; ++k) {
    if (k == 8) {
      cones.emplace_back(ZeroConeT<>(1));
      A(row, 2) = 1;
      b[row++] = .125;
    }
    if (k == 19) {
      cones.emplace_back(NonnegativeConeT<>(1));
      A(row++, 0) = -1;
    }
    cones.emplace_back(ExponentialConeT<>());
    A(row, 2) = k % 2 ? 1 : -1;
    b[row] = (k % 2 ? 0. : .125) - .125 * (k / 2);
    b[row + 1] = 1;
    A(row + 2, k % 2) = -1;
    row += 3;
  }
  DefaultSolver<> solver(D::Zero(3, 3).sparseView(), q, A.sparseView(), b,
                         cones);
  solver.solve();
  const auto r = solver.solution();
  bool ok = r.status == Status::Solved && solver.info().linsolver.nnzA < 150 &&
            std::abs(r.x[0] - std::exp(.25)) < 1e-7 &&
            std::abs(r.x[1] - std::exp(-.125)) < 1e-7 &&
            (A * r.x + r.s - b).norm() < 1e-7 &&
            (q + A.transpose() * r.z).norm() < 1e-7 &&
            std::abs(r.s.dot(r.z)) < 1e-7;
  row = 0;
  for (const auto &c : cones) {
    if (c.kind == ConeKind::Exponential) {
      const auto s = r.s.segment<3>(row), z = r.z.segment<3>(row);
      ok &= s[1] > 0 && s[1] * std::exp(s[0] / s[1]) <= s[2] + 1e-9 &&
            z[0] < 0 && -z[0] * std::exp(z[1] / z[0] - 1) <= z[2] + 1e-9;
    }
    row += int(c.dim);
  }
  auto limited = solver.get_settings();
  limited.max_iter = 2;
  solver.update_settings(limited);
  solver.solve();
  if (!ok || solver.info().status != Status::MaxIterations ||
      solver.info().iterations != 2) {
    std::cerr << "Shared exponential constraints or solve budget mismatch\n";
    ++failures;
  }
}

// Dyadic entries keep the fixtures identical across standard libraries.
double denseEntry(uint32_t &state) {
  state = 1664525u * state + 1013904223u;
  return .25 * (int(state >> 28) - 7.5);
}

// The first coordinates of two power cones require opposite linear
// forms to be at most -1. Check the original normalized separating ray.
void conflictingPowerHeads() {
  constexpr int n = 4, count = 8, m = 3 * count;
  uint32_t state = 943 * 97 + 19;
  D A(m, n);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j)
      A(i, j) = denseEntry(state);
  V q(n);
  for (int j = 0; j < n; ++j)
    q[j] = denseEntry(state);
  A.row(3) = -A.row(0);
  V b = A * V::LinSpaced(n, .25, 1.);
  Cones cones;
  for (int i = 0; i < count; ++i) {
    b.segment<2>(3 * i).array() += 1.;
    cones.emplace_back(PowerConeT<>(.25 * (1 + i % 3)));
  }
  b[0] = b[3] = -1.;
  check("conflicting power heads", D::Identity(n, n) + D::Constant(n, n, .125),
        q, A, b, cones, Status::PrimalInfeasible);
}

// Simultaneously active smooth faces. The constructed slacks and
// multipliers lie on complementary rays. Choosing b and q from these
// vectors makes the prescribed x optimal, with nonunique multipliers.
void activeFaces() {
  constexpr int n = 4, count = 16, m = 3 * count;
  for (bool power : {true, false}) {
    uint32_t state = (power ? 59 : 41) * 97 + 19;
    D A(m, n);
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j)
        A(i, j) = denseEntry(state);
    V x(n), s(m), z(m);
    x << .25, .5, .75, 1.;
    Cones cones;
    for (int i = 0; i < count; ++i) {
      const double u = 1 + .25 * (i % 5);
      if (power) {
        const double a = .25 * (1 + i % 3), sign = i % 2 ? 1. : -1.;
        s.segment<3>(3 * i) << u, u, sign * u;
        z.segment<3>(3 * i) << a, 1 - a, -sign;
        cones.emplace_back(PowerConeT<>(a));
      } else {
        s.segment<3>(3 * i) << 0., u, u;
        z.segment<3>(3 * i) << -1., -1., 1.;
        cones.emplace_back(ExponentialConeT<>());
      }
      // Rescale each complementary pair without changing stationarity.
      const double scale = std::ldexp(1., power ? i % 7 - 3 : i % 11 - 5);
      A.middleRows(3 * i, 3) *= scale;
      s.segment<3>(3 * i) *= scale;
      z.segment<3>(3 * i) /= scale;
    }
    D P = D::Identity(n, n) + D::Constant(n, n, .125);
    for (int j = 0; j < n; ++j) {
      const double scale = std::ldexp(1., 4 * j - 6);
      A.col(j) *= scale;
      P.col(j) *= scale;
      P.row(j) *= scale;
      x[j] /= scale;
    }
    const V q = -P * x - A.transpose() * z, b = A * x + s;
    const V result = check("simultaneously active cones", P, q, A, b, cones,
                           Status::Solved, x.dot(.5 * P * x + q));
    if ((result - x).norm() > 1e-6)
      ++failures;
  }
}
// u + log(1+u) = p is well conditioned even when 1+p rounds to 1.
void exponentialScaling() {
  auto checkOmega = [](double p) {
    const double u = detail::Barrier::omega_delta(p);
    if (!(u > 0 && std::abs(u + std::log1p(u) - p) <= 1e-15 * p)) {
      ++failures;
      std::cerr << "Wright omega residual at " << p << "\n";
    }
  };
  for (int i = 1; i <= 4096; ++i)
    checkOmega(i / 2048.);
  for (double p : {1e-300, 1e-20, std::nextafter(2., 0.),
                   std::nextafter(2., 3.), 3., 25., 1e30})
    checkOmega(p);

  detail::Barrier barrier;
  ExponentialConeT<> cone;
  // Margins from 80-digit arithmetic on the exact binary64 inputs.
  // Include non-unit ratios near the range reduction endpoints and
  // a case with a large exponent. The direct subtraction loses digits.
  auto checkMargin = [&](const Eigen::Vector3d &z, double expected) {
    barrier.scale(cone, Eigen::Vector3d(0., 1., 2.), z, 1., true);
    if (!(std::abs(barrier.psi - expected) <= 1e-8 * expected)) {
      ++failures;
      std::cerr << "Exponential margin mismatch " << barrier.psi << "\n";
    }
  };
  checkMargin({-1.2, -1.6158883083305005, 1.69705627484}, 1.204410554614607e-14);
  checkMargin({-.7, -.45743419926769296, .495}, 6.9842414501041855e-15);
  checkMargin({-8., 469.1525509322479, 1e-25}, 6.714732952221879e-14);

  // The scaling sends z to s. Reciprocal rescaling preserves s'z
  // and exercises the projection across a wide dynamic range.
  for (double margin : {1e-20, .5, 2., 3.}) {
    for (double k : {1e-40, 1., 1e40}) {
      const Eigen::Vector3d s(-k * margin, k, k), z(-1 / k, 2 / k, 1 / k);
      const auto H = barrier.scale(cone, s, z, s.dot(z) / 3, false);
      if (!H.allFinite() || !(H * z).isApprox(s, 1e-12)) {
        ++failures;
        std::cerr << "Exponential scaling mismatch " << margin << " " << k
                  << "\n";
      }
    }
  }
}
// With 85 decimal digits of working precision, evaluate the correction
// of -log(z1-z0+z0*log(-z0/z2)) - log(-z0) - log(z2). Differentiate
// H(z+t*v) at t=0, then multiply by H(z)^-1 ds / 2.
void exponentialCorrection() {
  detail::Barrier barrier;
  ExponentialConeT<> cone;
  const Eigen::Vector3d z(-2., 3., 1.), ds(1., -.5, .25), v(.75, -1., .5);
  // H(t*z) = H(z)/t^2. Contracting the third derivative with z
  // and H^{-1} ds must give -2 ds, even close to the boundary where
  // forming and factoring H can lose a pivot to cancellation.
  const Eigen::Vector3d near(-1., -1. + std::ldexp(1., -32), 1.);
  barrier.scale(cone, Eigen::Vector3d(0., 1., 2.), near, 1., true);
  if (!barrier.correction(cone, near, ds, near).isApprox(-ds, 1e-12)) {
    ++failures;
    std::cerr << "Exponential radial correction mismatch\n";
  }
  const Eigen::Vector3d expected(.5263600697625122, -.05347235341994248,
                                 -.1618628002151483);
  barrier.scale(cone, Eigen::Vector3d(0., 1., 2.), z, 1., true);
  const auto correction = barrier.correction(cone, z, ds, v);
  if (!correction.isApprox(expected, 1e-12)) {
    ++failures;
    std::cerr << "Exponential correction mismatch " << correction.transpose()
              << "\n";
  }
}
void socLimits() {
  for (int n : {3, 6}) {
    SecondOrderConeT<> cone(n);
    detail::ConeSystem::Block block(cone, 0);
    for (bool dual : {false, true}) {
      V p = V::Zero(n), d = V::Zero(n);
      // The determinant initially increases, but the head and first
      // tail coordinate meet before t=1. sqrt(b*b-a*c) rounds to b.
      p[0] = 1.;
      p[1] = -1. + std::ldexp(1., -28);
      d[0] = std::ldexp(1., 28);
      d[1] = d[0] + 4.;
      const double bound = (p[0] - p[1]) / 4.;
      if (!(std::abs(block.limit(p, d, dual, 1., .8) - bound) < 1e-15)) {
        std::cerr << "SOC outward step missed the boundary\n";
        ++failures;
      }
      // A second tail contributes 16 to a squared norm of order 2^60.
      // Even if that sum rounds to the head squared, the ray exits.
      p[1] = -p[1];
      d[0] = d[1] = std::ldexp(1., 30);
      d[2] = 4.;
      const double c = (1. - p[1]) * (1. + p[1]);
      const double exit = (4. + std::sqrt(16. + 16. * c)) / 16.;
      if (!(std::abs(block.limit(p, d, dual, 1., .8) - exit) < 1e-15)) {
        std::cerr << "SOC transverse component lost in squared norm\n";
        ++failures;
      }
      d[2] = 0.;
      // With only one nonzero tail entry the boundary is given by
      // two linear inequalities. The cap applies in original units.
      for (int e : {-600, 0, 600}) {
        p[0] = std::ldexp(1., e);
        p[1] = 0.;
        auto checkStep = [&](double u, double v, double expected) {
          d[0] = u * p[0];
          d[1] = v * p[0];
          if (block.limit(p, d, dual, .875, .8) != expected) {
            std::cerr << "Scaled SOC step mismatch at exponent " << e << "\n";
            ++failures;
          }
        };
        checkStep(0., 2., .5);
        checkStep(4., 6., .5);
        checkStep(-1., 1., .5);
        checkStep(-3., 1., .25);
        checkStep(-2., 0., .5);
        checkStep(1., 1., .875);
        checkStep(0., 0., .875);
      }
    }
  }
}

void exponentialLimits() {
  // w/y overflows and y/w underflows, but log(w)-log(y) is about 921.
  for (double t : {900., 1000.}) {
    const double y = 1e-200, w = 1e200;
    Eigen::Vector3d p(t * y, y, w), z(-y, -t * y, w);
    if (detail::Barrier::exponentialInterior(p, false) != (t < 921.) ||
        detail::Barrier::exponentialInterior(z, true) != (t < 922.)) {
      ++failures;
      std::cerr << "Extreme exponential ratio mismatch\n";
    }
  }
  // Retain the original strict test at and around both boundaries.
  for (bool dual : {false, true})
    for (double y : {1e-151, 1e-120, 1., 1e120, 1e151})
      for (double w : {.25 * y, y, 3 * y}) {
        const double edge =
            dual ? y * (std::log(y / w) - 1) : y * std::log(w / y);
        for (double d : {-1., -1e-13, 0., 1e-13, 1.}) {
          const double x = edge + d * y;
          const Eigen::Vector3d p(dual ? -y : x, dual ? x : y, w);
          const bool expected = dual ? x + y - y * std::log(y / w) > 0
                                     : x < y * std::log(w / y);
          if (detail::Barrier::exponentialInterior(p, dual) != expected) {
            ++failures;
            std::cerr << "Exponential membership mismatch\n";
          }
        }
      }
  // The compact map must skip all linear rows. Start at .75 and
  // halve until the first primal step and the second dual step fit.
  const Cones specs = {ZeroConeT<>(1), ExponentialConeT<>(),
                       NonnegativeConeT<>(2), ExponentialConeT<>()};
  detail::ConeSystem cones;
  Eigen::SparseMatrix<double> A(9, 1);
  V s = V::Zero(9), z = s, ds = s, dz = s, b = s, h = s, e = V::Ones(9);
  int degree = 1;
  cones.setup(specs, A, b, e, h, degree);
  for (int i : {1, 6}) {
    s.segment<3>(i) << 0., 1., 2.;
    z.segment<3>(i) << -1., 0., 1.;
  }
  ds[1] = 2.;
  dz[7] = -8.;
  if (cones.limit(s, z, ds, dz, .75, .5) != .09375) {
    ++failures;
    std::cerr << "Exponential step bound mismatch\n";
  }
}
// Strict primal and dual limits interspersed with linear rows. With
// enough blocks the geometric search should refine its first safe step.
void refinedLimits() {
  for (bool power : {true, false}) {
    Cones specs;
    for (int k = 0; k < 4; ++k) {
      specs.emplace_back(ZeroConeT<>(1));
      if (power)
        specs.emplace_back(PowerConeT<>(.5));
      else
        specs.emplace_back(ExponentialConeT<>());
    }
    detail::ConeSystem cones;
    Eigen::SparseMatrix<double> A(16, 1);
    V s = V::Zero(16), z = s, ds = s, dz = s, b = s, h = s, e = V::Ones(16);
    int degree = 1;
    cones.setup(specs, A, b, e, h, degree);
    for (int i : {1, 5, 9, 13}) {
      if (power) {
        s.segment<3>(i) << 1., 1., 0.;
        z.segment<3>(i) << .5, .5, 0.;
      } else {
        s.segment<3>(i) << 0., 1., 2.;
        z.segment<3>(i) << -1., 0., 1.;
      }
    }
    ds[power ? 3 : 1] = 2.;
    dz[power ? 15 : 14] = power ? 4. : -4.;
    const double a = cones.limit(s, z, ds, dz, .75, .8, true);
    if (!(a > .247 && a < .25)) {
      ++failures;
      std::cerr << "Refined asymmetric step bound mismatch\n";
    }
  }
}
// The fast arithmetic/harmonic bounds must preserve strict membership
// on both sides of the boundary, including when the bounds coincide.
void powerInterior() {
  detail::Barrier barrier;
  for (double scale : {1e-180, 1e155, 1e180}) {
    if (barrier.interior(PowerConeT<>(.1), Eigen::Vector3d::Constant(scale),
                         false)) {
      std::cerr << "Power boundary classified as interior\n";
      ++failures;
    }
  }
  GenPowerConeT<> general({.5, .5}, 2);
  for (bool dual : {false, true})
    for (double scale : {1e-180, 1e180})
      for (double factor : {.5, 1., 2.}) {
        const double head = dual ? .5 * scale : scale;
        V p(4);
        p << head, head, factor * scale, 0.;
        if (barrier.power_interior(general, p, dual) != (factor < 1.)) {
          std::cerr << "Scaled generalized power membership mismatch\n";
          ++failures;
        }
      }
  for (double a : {.05, .4, .5, .99}) {
    PowerConeT<> cone(a);
    for (bool dual : {false, true})
      for (double scale : {1e-180, 1e-151, 1., 1e151, 1e180})
        for (double ratio : {.25, 1., 3.}) {
          const double x = ratio * scale, y = scale;
          const double boundary = scale * std::pow(ratio, a);
          const double delta = scale == 1. ? 1e-13 : 1e-10;
          for (double factor : {.01, 1. - delta, 1. + delta, 5.}) {
            for (double sign : {-1., 1.}) {
              Eigen::Vector3d point(dual ? a * x : x, dual ? (1 - a) * y : y,
                                    sign * factor * boundary);
              if (barrier.interior(cone, point, dual) != (factor < 1.)) {
                std::cerr << "Power cone interior mismatch at "
                          << point.transpose() << " dual " << dual << "\n";
                ++failures;
              }
            }
          }
        }
  }
}
} // namespace
int main() {
  closedConeChecks();
  linearSlices();
  spectralBounds();
  dependentMatrices();
  repeatedBlocks();
  exponentialEnvelopes();
  exponentialScaling();
  activeFaces();
  conflictingPowerHeads();
  exponentialCorrection();
  socLimits();
  exponentialLimits();
  refinedLimits();
  powerInterior();
  D I = D::Identity(3, 3), O = D::Zero(3, 3);
  D P(3, 3), A(9, 3);
  P << 1.4652521089139698, .6137176286085666, -1.1527861771130112,
      .6137176286085666, 2.219109946678485, -1.4400420548730628,
      -1.1527861771130112, -1.4400420548730628, 1.6014483534926371;
  A << 2 * I, -2 * I, I;
  V b(9), q(3);
  q << .1, -2, 1;
  b << V::Ones(6), V::Zero(3);
  Cones soc{NonnegativeConeT<>(6), SecondOrderConeT<>(3)};
  V x = check("SOC", P, q, A, b, soc, Status::Solved, -.84590, 1e-4);
  if ((x - Eigen::Vector3d(-.5, .435603, -.245459)).norm() > 1e-4)
    ++failures;
  // Same data, with the last six rows forming one sparse SOC.
  check("sparse SOC", P, q, A, b,
        {NonnegativeConeT<>(3), SecondOrderConeT<>(6)}, Status::Solved,
        -.3032109473);
  b[6] = -10;
  check("SOC infeasible", P, q, A, b, soc, Status::PrimalInfeasible);
  A.resize(5, 3);
  A << -I, I.bottomRows(2);
  q << -1, 0, 0;
  b.resize(5);
  b << 0, 0, 0, 1, std::exp(5.);
  Cones exp{ExponentialConeT<>(), ZeroConeT<>(2)};
  x = check("exp", O, q, A, b, exp, Status::Solved, -5);
  if ((x - Eigen::Vector3d(5., 1., std::exp(5.))).norm() > 1e-6)
    ++failures;
  b[4] = -1;
  check("exp infeasible", O, q, A, b, exp, Status::PrimalInfeasible);
  check("exp unbounded", O, q, -I, V::Zero(3), {ExponentialConeT<>()},
        Status::DualInfeasible);
  D J = D::Identity(6, 6);
  A.resize(8, 6);
  A << -J, 1, 2, 0, 3, 0, 0, 0, 0, 0, 0, 1, 0;
  b.resize(8);
  b << V::Zero(6), 3, 1;
  q.resize(6);
  q << 0, 0, -1, 0, 0, -1;
  check("power", D::Zero(6, 6), q, A, b,
        {PowerConeT<>(.6), PowerConeT<>(.1), ZeroConeT<>(2)}, Status::Solved,
        -1.8458, 1e-3);
  check("generalized power", D::Zero(6, 6), q, A, b,
        {GenPowerConeT<>({.6, .4}, 1), GenPowerConeT<>({.1, .9}, 1),
         ZeroConeT<>(2)},
        Status::Solved, -1.8458, 1e-3);
  // Independent active exponential and power boundaries in one solve.
  // The exponential slacks (a,1,x) require x >= exp(a). A power
  // slack (x,x,r) requires x >= |r| regardless of the exponent.
  {
    constexpr int count = 24;
    Cones cones;
    D lhs = D::Zero(3 * count, count);
    V rhs = V::Zero(3 * count), expected(count);
    for (int i = 0; i < count; ++i) {
      double a = (i - 12.) / 8;
      if (i % 2 == 0) {
        lhs(3 * i + 2, i) = -1;
        rhs[3 * i] = a;
        rhs[3 * i + 1] = 1;
        expected[i] = std::exp(a);
        cones.emplace_back(ExponentialConeT<>());
      } else {
        lhs(3 * i, i) = lhs(3 * i + 1, i) = -1;
        rhs[3 * i + 2] = a;
        expected[i] = std::abs(a);
        cones.emplace_back(PowerConeT<>(double(i) / count));
      }
    }
    auto result = check("alternating cone boundaries", D::Zero(count, count),
                        V::Ones(count), lhs, rhs, cones, Status::Solved,
                        expected.sum());
    if ((result - expected).lpNorm<Eigen::Infinity>() > 1e-6)
      ++failures;
  }
  b.resize(6);
  b << -3, 1, 4, 1, 2, 5;
  x = check("SDP", J, V::Zero(6), J, b,
            {PSDTriangleConeT<>(3), PSDTriangleConeT<>(0)}, Status::Solved,
            4.840076866013861);
  V ref(6);
  ref << -3.0729833267361095, .3696004167288786, -.022226685581313674,
      .31441213129613066, -.026739700851545107, -.016084530571308823;
  if ((x - ref).norm() > 1e-6) {
    ++failures;
    std::cerr << "SDP x error " << (x - ref).norm() << "\n";
  }
  A.resize(12, 6);
  A << J, -J;
  b.conservativeResize(12);
  b.tail(6).setZero();
  check("SDP infeasible", J, V::Zero(6), A, b,
        {PSDTriangleConeT<>(3), PSDTriangleConeT<>(3)},
        Status::PrimalInfeasible);
  // For a unit vector v, xI - vv' and xI + vv' are both PSD iff x >= 1.
  // The first block reaches the boundary while the second stays interior.
  // Exercise scalar, fixed-size and dynamic kernels with dense off-diagonals.
  for (int order = 1; order <= 5; ++order) {
    const int m = order * (order + 1) / 2;
    A = D::Zero(2 * m, 1);
    b.resize(2 * m);
    int k = 0;
    for (int j = 0; j < order; ++j)
      for (int i = 0; i <= j; ++i, ++k) {
        if (i == j)
          A(k, 0) = A(k + m, 0) = -1;
        b[k + m] = (i == j ? 1. : std::sqrt(2.)) / order;
        b[k] = -b[k + m];
      }
    for (bool presolve : {true, false}) {
      DefaultSettings<> opt;
      opt.presolve_enable = presolve;
      check("PSD boundary", D::Zero(1, 1), V::Ones(1), A, b,
            {PSDTriangleConeT<>(order), PSDTriangleConeT<>(order)},
            Status::Solved, 1., 1e-6, opt);
    }
  }
  // xI + (11' - I) has eigenvalues x+5 and x-1 (multiplicity 5).
  // The optimal slack is rank one. Near the boundary the Hessian can
  // become large enough for a fixed absolute KKT shift to round away.
  A = D::Zero(21, 1);
  const double root2 = std::sqrt(2.);
  for (double off : {root2, std::nextafter(root2, 0.),
                     std::nextafter(root2, 2.)}) {
    b = V::Constant(21, off);
    for (int i = 0; i < 6; ++i) {
      const int diagonal = i * (i + 1) / 2 + i;
      A(diagonal, 0) = -1;
      b[diagonal] = 0;
    }
    for (bool presolve : {true, false}) {
      DefaultSettings<> opt;
      opt.presolve_enable = presolve;
      check("PSD repeated eigenvalues", D::Zero(1, 1), V::Ones(1), A, b,
            {PSDTriangleConeT<>(6)}, Status::Solved, off / root2, 1e-8, opt);
    }
  }
  A.resize(15, 3);
  A << I, I, I, I, I;
  for (double threshold : {.1, .999}) {
    DefaultSettings<> opt;
    opt.min_switch_step_length = threshold;
    check("mixed", I, V::Ones(3), A, V::Zero(15),
          {ZeroConeT<>(3), NonnegativeConeT<>(3), SecondOrderConeT<>(3),
           PowerConeT<>(.5), ExponentialConeT<>()},
          Status::Solved, 0, 1e-8, opt);
  }
  for (auto cone : Cones{PowerConeT<>(1.), GenPowerConeT<>({.1, .2}, 1),
                         GenPowerConeT<>({-.5, 1.5}, 1)}) {
    try {
      DefaultSolver<> invalid(I.sparseView(), V::Zero(3), I.sparseView(),
                              V::Zero(3), {cone});
      ++failures;
    } catch (const std::invalid_argument &) {
    }
  }
  // An expanded SOC uses two auxiliary rows, keeping storage linear.
  const int n = 2049;
  Eigen::SparseMatrix<double> lhs(n, 1), zero(1, 1);
  lhs.insert(0, 0) = -1;
  V rhs = V::Ones(n);
  rhs[0] = 0;
  DefaultSettings<> full;
  full.presolve_enable = false;
  DefaultSolver<> large(zero, V::Ones(1), lhs, rhs, {SecondOrderConeT<>(n)}, full);
  large.solve();
  if (large.info().status != Status::Solved ||
      std::abs(large.info().cost_primal - std::sqrt(n - 1.)) > 1e-6 ||
      large.info().linsolver.nnzA >= 4 * n) {
    std::cerr << "large SOC " << int(large.info().status) << " "
              << large.info().cost_primal << " " << large.info().linsolver.nnzA
              << "\n";
    ++failures;
  }
  // x + 3 >= norm(3, 2 - x, -4) has minimum x = 2. Only the
  // constant tail rows can be rotated into a single coordinate.
  lhs.insert(7, 0) = 1;
  rhs.setZero();
  rhs[0] = 3;
  rhs[1] = 3;
  rhs[7] = 2;
  rhs[n - 1] = -4;
  DefaultSolver<> reduced(zero, V::Ones(1), lhs, rhs, {SecondOrderConeT<>(n)});
  reduced.solve();
  const auto lifted = reduced.solution();
  if (lifted.status != Status::Solved || std::abs(lifted.x[0] - 2) > 1e-7 ||
      (lhs * lifted.x + lifted.s - rhs).norm() > 1e-7 ||
      std::abs(1 + lifted.z[7] - lifted.z[0]) > 1e-7 ||
      lifted.s[0] + 1e-8 < lifted.s.tail(n - 1).norm() ||
      lifted.z[0] + 1e-8 < lifted.z.tail(n - 1).norm() ||
      std::abs(lifted.s.dot(lifted.z)) > 1e-7 ||
      reduced.info().linsolver.nnzA >= 20)
    ++failures;
  // Rust sdp_chordal fixture with the same optimum for all decompositions.
  const double t = std::sqrt(2.);
  int outer[] = {0, 1, 4, 5, 8, 9, 10, 13, 16},
      inner[] = {24, 7, 10, 22, 8, 12, 15, 25, 9, 13, 18, 21, 26, 0, 23, 27};
  double data[] = {-1, -t, -1, -1, -t, -t, -1, -1,
                   -t, -t, -t, -1, -1, -1, -1, -1};
  A = Eigen::Map<Eigen::SparseMatrix<double>>(28, 8, 16, outer, inner, data);
  b = V::Zero(28);
  b.head(7) << 0, 3, 2 * t, 2, t, t, 3;
  q = V::Zero(8);
  q[0] = -1;
  for (bool compact : {false, true})
    for (bool complete : {false, true})
      for (auto merge : {"clique_graph", "parent_child", "none"}) {
        DefaultSettings<> opt;
        opt.chordal_decomposition_compact = compact;
        opt.chordal_decomposition_complete_dual = complete;
        opt.chordal_decomposition_merge_method = merge;
        opt.max_iter = 50;
        check("chordal", D::Zero(8, 8), q, A, b,
              {NonnegativeConeT<>(1), PSDTriangleConeT<>(6),
               PowerConeT<>(1. / 3), PowerConeT<>(.5)},
              Status::Solved, -std::cbrt(5.), 1e-6, opt);
      }
  // Keep the sparse expansion covered even with constant tail rows.
  // The norm of 1024 ones is 32.
  Eigen::SparseMatrix<double> gp(1026, 1);
  gp.insert(0, 0) = -1;
  gp.insert(1, 0) = -1;
  V gb = V::Ones(1026);
  gb.head(2).setZero();
  DefaultSolver<> gen(zero, V::Ones(1), gp, gb,
                      {GenPowerConeT<>({.4, .6}, 1024)}, full);
  gen.solve();
  if (gen.info().status != Status::Solved ||
      std::abs(gen.info().cost_primal - 32) > 1e-6 ||
      gen.info().linsolver.nnzA >= 5000) {
    std::cerr << "large generalized power " << int(gen.info().status) << " "
              << gen.info().cost_primal << " " << gen.info().linsolver.nnzA
              << "\n";
    ++failures;
  }
  // A fixed head must stay in the geometric mean. With the constant
  // tail (3, -4) the constraint is 5(x+3) >= 25 + (2-x)^2, so x >= 2.
  // Also exercise a zero constant tail with x >= |2-x|.
  for (bool zeros : {false, true}) {
    constexpr int m = 76;
    Eigen::SparseMatrix<double> rows(m, 1);
    V bounds = V::Zero(m);
    rows.insert(0, 0) = -1;
    bounds[0] = 1;
    rows.insert(1, 0) = -1;
    rows.insert(2, 0) = -1;
    if (zeros)
      rows.insert(3, 0) = -1;
    else {
      bounds.segment<3>(1) << 3, 3, 5;
      bounds[4] = 3;
      bounds[m - 1] = -4;
    }
    rows.insert(30, 0) = 1;
    bounds[30] = 2;
    DefaultSolver<> tail(zero, V::Ones(1), rows, bounds,
                         {NonnegativeConeT<>(1),
                          GenPowerConeT<>({.25, .25, .5}, m - 4)});
    tail.solve();
    const auto r = tail.solution();
    auto member = [&](const auto &v, bool dual) {
      if (v.head(4).minCoeff() < 0)
        return false;
      const auto a = v.template segment<3>(1);
      const double product = std::sqrt(a[0] * a[1]) * a[2];
      return v.tail(m - 4).squaredNorm() <= (dual ? 8 : 1) * product + 1e-8;
    };
    if (r.status != Status::Solved ||
        std::abs(r.x[0] - (zeros ? 1 : 2)) > 1e-7 ||
        (rows * r.x + r.s - bounds).norm() > 1e-7 ||
        std::abs(1 + (rows.transpose() * r.z)[0]) > 1e-8 ||
        std::abs(r.s.dot(r.z)) > 1e-7 || !member(r.s, false) ||
        !member(r.z, true) || tail.info().linsolver.nnzA >= 40) {
      std::cerr << "generalized power tail rotation " << zeros << "\n";
      ++failures;
    }
  }
  return failures != 0;
}
