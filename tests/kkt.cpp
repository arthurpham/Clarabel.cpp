#include "../src/kkt.hpp"
#include "../src/qp_ray.hpp"
#include <stdexcept>

using namespace clarabel;
using namespace clarabel::detail;

namespace {
// The ray x=1 decreases the objective. It is not a recession direction
// for f*x <= 0, even when f itself is below the residual tolerance.
void checkWeakDirection() {
  M P(1, 1), A(1, 1);
  const V q = V::Constant(1, -1.), x = V::Ones(1), b = V::Zero(1);
  const double f = std::ldexp(1., -70);
  std::vector<bool> inequality(1, true);
  A.insert(0, 0) = f;
  auto valid = [&](const V &s) {
    return validQpRay(P, q, A, b, false, x, s, 1.e-8, &inequality);
  };
  if (valid(b))
    throw std::runtime_error("weak row admitted a positive direction");
  A.coeffRef(0, 0) = -f;
  if (!valid(V::Constant(1, f)))
    throw std::runtime_error("valid weak recession direction rejected");
  inequality[0] = false;
  if (valid(b))
    throw std::runtime_error("weak equality admitted a negative direction");
}

// The first two right-hand sides agree after division by 3. Another
// adjacent pair agree after multiplication by 3. Both pairs still
// have exactly representable separating multipliers.
void checkRoundedBounds() {
  for (bool reverse : {false, true})
    for (double sign : {1., -1.})
      for (double scale : {.5, 1., 2.})
        for (int step = 0; step < 32; ++step) {
          M A(2, 1);
          A.insert(reverse, 0) = 3.;
          A.insert(!reverse, 0) = sign * scale * 3.;
          const std::vector<bool> rows(2, sign < 0);
          V b(2), z;
          b[reverse] = 0x1.cp32 + step * 0x1p-20;
          b[!reverse] = sign * scale * (b[reverse] + 0x1p-20);
          if (!boundRay(A, b, rows, 1e-8, z) || b.dot(z) != -1. ||
              !(A.transpose() * z).isZero(0.) || (sign < 0 && z.minCoeff() < 0))
            throw std::runtime_error("rounded comparison hid a bound conflict");
          b[!reverse] = sign * scale * b[reverse];
          if (boundRay(A, b, rows, 1e-8, z))
            throw std::runtime_error("touching bounds classified as empty");
        }
}

void checkParallelRays() {
  M A(2, 2);
  A.insert(0, 0) = 1.;
  A.insert(1, 0) = -3.;
  A.insert(0, 1) = .3;
  A.insert(1, 1) = -3. * .3;
  // Dividing by the respective pivots gives identical doubles, and
  // A' * [3, 1] rounds to zero. The actual rows are independent.
  V b = Eigen::Vector2d(0., -1.), z = V::Ones(2);
  if (boundRay(A, b, {true, true}, 1e-8, z) || !z.isOnes(0.))
    throw std::runtime_error("rounded ratio accepted as an exact dependency");

  // A rejected pair must not hide a different contradiction.
  M B = A;
  B.conservativeResize(4, 2);
  B.insert(2, 1) = 2.;
  B.insert(3, 1) = -2.;
  const V rhs = Eigen::Vector4d(0., -1., 0., -0x1p-38);
  V other;
  if (!boundRay(B, rhs, {true, true, true, true}, 1e-8, other) ||
      !other.head(2).isZero(0.) || rhs.dot(other) != -1.)
    throw std::runtime_error("rejected pair masked an independent certificate");

  // Neither a vanishing product nor an unrepresentable multiplier
  // establishes an exact normalized certificate.
  A.coeffRef(0, 1) = 0x1p-1020;
  A.coeffRef(1, 1) = -3. * 0x1p-1020;
  if (boundRay(A, b, {true, true}, 1e-8, z))
    throw std::runtime_error("tiny products in a parallel-row certificate");
  A.coeffRef(0, 1) = .5;
  A.coeffRef(1, 1) = -1.5;
  b << 1. - 0x1p-38, -3.;
  if (!boundRay(A, b, {true, true}, 1e-8, z) || z.minCoeff() < 0 ||
      !validQpRay(M(2, 2), V::Zero(2), A, b, true, z, V::Zero(2), 1e-8))
    throw std::runtime_error("shared multiplier for a fractional ratio");
  A.setZero();
  b[0] = 0.;
  b[1] = -std::numeric_limits<double>::denorm_min();
  z.setOnes();
  if (boundRay(A, b, {true, true}, 1e-8, z) || !z.isOnes(0.))
    throw std::runtime_error("nonfinite certificate on an empty row");
  for (bool positive : {false, true}) {
    b[1] = positive ? 0x1p-42 : -0x1p-42;
    if (!boundRay(A, b, {true, !positive}, 1e-8, z) || b.dot(z) != -1.)
      throw std::runtime_error("contradictory empty row");
  }
  // The multipliers can cancel exactly with two rounded products but
  // expose a large residual with one fused product. Check both orders.
  M C(2, 1);
  C.insert(0, 0) = 14.;
  C.insert(1, 0) = -10.;
  b << 10.5 - 0x1p-34, -7.5;
  if (!boundRay(C, b, {true, true}, 1e-8, z) ||
      std::fma(14., z[0], -10. * z[1]) != 0. ||
      std::fma(-10., z[1], 14. * z[0]) != 0. ||
      std::abs(1. + std::fma(b[0], z[0], b[1] * z[1])) > 1e-8 ||
      std::abs(1. + std::fma(b[1], z[1], b[0] * z[0])) > 1e-8)
    throw std::runtime_error("unstable fused dot product on parallel rows");
}

void checkCombinedBounds() {
  M A(4, 3);
  A.insert(0, 0) = 3.;
  A.insert(0, 1) = -2.;
  A.insert(1, 0) = -1.;
  A.insert(2, 1) = 1.;
  A.insert(3, 2) = -1.;
  A.insert(0, 2) = 0.;
  const std::vector<bool> rows(4, true);
  const V b = Eigen::Vector4d(-0x1p-32, 0., 0., 0.);
  V z;
  if (!boundRay(A, b, rows, 1e-8, z) || z.minCoeff() < 0 || b.dot(z) != -1. ||
      !(A.transpose() * z).isZero(0.))
    throw std::runtime_error("stored zero obscured a bound certificate");
  // A tiny coefficient of the opposite sign makes the variable
  // unbounded in the required direction and restores feasibility.
  A.coeffRef(0, 2) = -0x1p-64;
  if (boundRay(A, b, rows, 1e-8, z))
    throw std::runtime_error("unbounded coordinate used to infer a conflict");
  // The earlier single-variable constraint now couples two variables.
  A.coeffRef(0, 2) = 0.;
  A.coeffRef(1, 2) = -0x1p-64;
  if (boundRay(A, b, rows, 1e-8, z))
    throw std::runtime_error("weakly coupled constraint treated as a bound");

  // x >= 2^53 and y >= 1 contradict x + y <= 2^53. The rounded
  // endpoint equals the RHS, but all certificate products are exact.
  M B(3, 2);
  B.insert(0, 0) = 1.;
  B.insert(0, 1) = 1.;
  B.insert(1, 0) = -1.;
  B.insert(2, 1) = -1.;
  V rhs = Eigen::Vector3d(0x1p53, -0x1p53, -1.);
  if (!boundRay(B, rhs, {true, true, true}, 0., z) || rhs.dot(z) != -1. ||
      !(B.transpose() * z).isZero(0.))
    throw std::runtime_error("rounded sum obscured a bound certificate");
  rhs[2] = 0.;
  if (boundRay(B, rhs, {true, true, true}, 1e-8, z))
    throw std::runtime_error("touching variable bounds rejected");

  // Extra columns of stored zeros cannot establish independence.
  B.conservativeResize(3, 5);
  for (int i = 0; i < 3; ++i)
    B.insert(i, i + 2) = 0.;
  rhs[2] = -1.;
  if (!boundRay(B, rhs, {true, true, true}, 1e-8, z))
    throw std::runtime_error("stored zero used as a pivot");
  B.coeffRef(2, 4) = 0x1p-70;
  if (boundRay(B, rhs, {true, true, true}, 1e-8, z))
    throw std::runtime_error("triangular equations declared inconsistent");
  B.coeffRef(2, 4) = B.coeffRef(2, 1) = 0.;
  if (!boundRay(B, rhs, {true, true, true}, 1e-8, z) || z[2] != 1.)
    throw std::runtime_error("empty row omitted from independence check");

  // With two unit coefficients the cutoff is exactly twice the
  // requested resolution. Rounding the normalized multiplier for -3y
  // must not change the result at the cutoff.
  constexpr double eps = std::numeric_limits<double>::epsilon();
  B.coeffRef(2, 1) = -3.;
  rhs << -2. * eps, 0., 0.;
  if (boundRay(B, rhs, {true, true, true}, 1e-8, z, eps))
    throw std::runtime_error("rounded factor changed the bound cutoff");
  rhs[0] = std::nextafter(rhs[0], -1.);
  if (!boundRay(B, rhs, {true, true, true}, 1e-8, z, eps))
    throw std::runtime_error("separation above the bound cutoff missed");
}

void checkThreeRowRays() {
  M A(3, 4);
  A.insert(0, 0) = 1.;
  A.insert(2, 0) = -1.;
  A.insert(0, 1) = -1.;
  A.insert(1, 1) = 1.;
  A.insert(1, 2) = -1.;
  A.insert(2, 2) = 1.;
  A.insert(2, 3) = 0.;
  V b = V::Zero(3), z = V::Ones(3);
  std::vector<bool> rows(3, true);
  DefaultSettings<> opt;
  auto found = [&] { return threeRowRay(A, b, rows, opt, nullptr, z); };
  constexpr double eps = std::numeric_limits<double>::epsilon();
  b[2] = -3. * eps;
  if (found() || !z.isOnes(0.))
    throw std::runtime_error("row cycle crossed the resolution cutoff");
  b[2] = -4. * eps;
  if (!found() || b.dot(z) != -1. || !(A.transpose() * z).isZero(0.))
    throw std::runtime_error("inconsistent row cycle missed");
  b[2] = -0x1p-38;
  // Even a tiny coefficient on a free variable restores feasibility.
  A.coeffRef(2, 3) = 0x1p-480;
  if (found())
    throw std::runtime_error("free coordinate ignored in row cycle");
  A.coeffRef(2, 3) = 0.;
  A.coeffRef(2, 0) = std::nextafter(-1., 0.);
  if (found())
    throw std::runtime_error("nearly dependent triple treated as exact");
  // Reversing an inequality invalidates the direction. An equality
  // in its place admits the required negative multiplier.
  A.coeffRef(2, 0) = 1.;
  A.coeffRef(2, 2) = -1.;
  b[2] = 0x1p-38;
  if (found())
    throw std::runtime_error("negative inequality multiplier accepted");
  rows[2] = false;
  if (!found() || z[2] >= 0. || z.head(2).minCoeff() < 0.)
    throw std::runtime_error("negative equality multiplier rejected");

  // Many tight rows share a feasible point. Moving just the last row
  // separates it from the wedge implied by the first two.
  M B(12, 2);
  for (int i = 0; i < 11; ++i) {
    B.insert(i, 0) = 1.;
    B.insert(i, 1) = i + 1.;
  }
  B.insert(11, 0) = -2.;
  B.insert(11, 1) = -3.;
  const V point = Eigen::Vector2d(1., -2.);
  V rhs = B * point, slack = V::Zero(12);
  rows.assign(12, true);
  if (threeRowRay(B, rhs, rows, opt, &slack, z))
    throw std::runtime_error("feasible common face rejected");
  rhs[11] -= 0x1p-38;
  if (!threeRowRay(B, rhs, rows, opt, &slack, z) || z.minCoeff() < 0. ||
      rhs.dot(z) != -1. || !(B.transpose() * z).isZero(0.))
    throw std::runtime_error("narrow gap hidden by extra tight rows");
}

// Numerical rank alone cannot distinguish a recession direction from
// a weak constraint or positive curvature in that same direction.
void checkRayProjection() {
  const std::vector<bool> rows{false, true};
  DefaultSettings<> opt;
  for (int kind = 0; kind < 3; ++kind) {
    M P(2, 2), A(2, 2);
    A.insert(0, 0) = 1.;
    A.insert(0, 1) = 1.;
    const double next = std::nextafter(1., 2.);
    if (kind == 1) {
      P = Eigen::Matrix2d::Ones().sparseView();
      P.coeffRef(1, 1) = next;
    } else if (kind == 2) {
      A.insert(1, 0) = next;
      A.insert(1, 1) = 1.;
    }
    V x = Eigen::Vector2d(1., -1.), q = -x, b = V::Zero(2), s = b, z = b;
    M H = P, B = A;
    V g = q, f = b;
    Scaling sc(H, g, B, f, opt, rows);
    const bool found = polishQpRay(P, q, A, b, rows, sc, opt, false, x, s, z);
    if (found != (kind == 0) || (found && q.dot(x) != -1.))
      throw std::runtime_error("rank-deficient certificate projection");
  }

  // At this magnitude the small term disappears in the ordinary sum.
  // Its contribution to the returned certificate still exceeds 1e-8.
  M P(2, 2), A(1, 2);
  A.insert(0, 0) = -0x1p40;
  A.insert(0, 1) = -1.;
  V q = Eigen::Vector2d(-1., 0.), x = Eigen::Vector2d(1., 0x1p-20);
  if (validQpRay(P, q, A, V::Zero(1), false, x, V::Constant(1, 0x1p40),
                 opt.tol_infeas_rel))
    throw std::runtime_error("rounded slack hides certificate error");
}

// Construct A so that A'z = 0 and b'z = -1 exactly. The sign of the
// projection then depends on membership of the nonlinear dual block.
void checkConicProjection() {
  const DefaultSettings<> opt;
  const std::vector<bool> rows(3, false);
  auto check = [&](const SupportedConeT<> &cone, const Eigen::Vector3d &ray,
                   bool expected) {
    std::vector<SupportedConeT<>> cones{cone};
    M A(3, 2), P(2, 2);
    A.insert(0, 0) = -ray[1] / ray[0];
    A.insert(1, 0) = 1.;
    A.insert(0, 1) = -ray[2] / ray[0];
    A.insert(2, 1) = 1.;
    V x = V::Zero(2), q = x, s = V::Zero(3), b = s, z = ray;
    b[0] = -1. / ray[0];
    M H = P, B = A;
    V g = q, f = b;
    Scaling sc(H, g, B, f, opt);
    const bool found =
        polishQpRay(P, q, A, b, rows, sc, opt, true, x, s, z, &cones);
    if (found != expected || (!found && (z - ray).squaredNorm() != 0.))
      throw std::runtime_error("projected certificate dual cone membership");
  };
  check(SecondOrderConeT<>(3), {1., .5, .5}, true);
  // The exact squared tail exceeds one by about 9.2e-17.
  check(SecondOrderConeT<>(3), {1., .587851776217576, .808968657735169}, false);
  check(ExponentialConeT<>(), {-1., 0., 1.}, true);
  check(ExponentialConeT<>(), {-1., -1., 1.}, false);
  check(PowerConeT<>(.5), {.5, .5, .5}, true);
  check(PowerConeT<>(.5), {.5, .5, 1.}, false);
  check(GenPowerConeT<>({.5, .5}, 1), {.5, .5, .5}, true);
  check(GenPowerConeT<>({.5, .5}, 1), {.5, .5, 1.}, false);
  check(PSDTriangleConeT<>(2), {1., 1., 1.}, true);
  // Off-diagonal entries are packed with a sqrt(2) factor. Reject both
  // an exactly singular matrix and one with a negative determinant.
  check(PSDTriangleConeT<>(2), {1., 1., .5}, false);
  check(PSDTriangleConeT<>(2), {1., 1., .25}, false);
}

// Exercise both Ruiz limits, a stored zero and a structurally empty row.
// Extreme inequalities should not trigger the separate equality scaling.
void checkEquilibrationBounds() {
  M P(2, 2), A(4, 2);
  P.insert(0, 0) = 4.;
  P.insert(1, 1) = 1e-15;
  A.insert(0, 0) = 1e15;
  A.insert(1, 1) = 1e-15;
  A.insert(2, 1) = 0.;
  V q = V::Ones(2), b = V::Ones(4);
  DefaultSettings<> settings;
  settings.equilibrate_min_scaling = .125;
  settings.equilibrate_max_scaling = 8.;
  Scaling sc(P, q, A, b, settings, std::vector<bool>(4, true));
  if (sc.d[0] != settings.equilibrate_min_scaling ||
      sc.d[1] != settings.equilibrate_max_scaling ||
      sc.e[0] != settings.equilibrate_min_scaling ||
      sc.e[1] != settings.equilibrate_max_scaling ||
      sc.e[2] != 1. || sc.e[3] != 1.)
    throw std::runtime_error("incorrect equilibration limits or zero row");
}

// Compare the cached column norms with ordinary Ruiz passes. Omitting
// the row flags disables the equality shortcut. Keep the right-hand
// side small so neither path needs additional balancing.
void checkUnitRowScaling() {
  constexpr int m = 97, n = 3 * m;
  for (int mode = 0; mode < 6; ++mode) {
    M P(n, n), A(m, n);
    V q = V::Zero(n), b = V::LinSpaced(m, -1., 1.);
    for (int i = 0; i < m; ++i) {
      A.insert(i, i) = i % 2 ? -1. : 1.;
      A.insert(i, i + m) = .03125 * (i % 16);
      A.insert(i, i + 2 * m) = i * .000125;
      P.insert(i, i) = 1.;
      if (i % 7)
        P.insert(i + m, i + m) = i * .002;
    }
    if (mode == 1)
      P.coeffRef(2, 2) = 4.; // The only unit entry in row 2 shrinks.
    if (mode == 2)
      A.coeffRef(3, 3) = .5;
    if (mode == 3) {
      P.coeffRef(1, 2) = .25;
      P.coeffRef(2, 1) = .25;
    }
    if (mode == 4)
      q[3 * m - 1] = 1e-250;
    if (mode == 5)
      q = V::LinSpaced(n, -2., 3.);
    P.makeCompressed();
    A.makeCompressed();
    M H = P, B = A;
    V g = q, f = b;
    DefaultSettings<> opt;
    Scaling ref(P, q, A, b, opt);
    Scaling sc(H, g, B, f, opt, std::vector<bool>(m, false));
    if (ref.d != sc.d || ref.e != sc.e || ref.cost != sc.cost || q != g ||
        b != f ||
        !std::equal(P.valuePtr(), P.valuePtr() + P.nonZeros(), H.valuePtr()) ||
        !std::equal(A.valuePtr(), A.valuePtr() + A.nonZeros(), B.valuePtr()))
      throw std::runtime_error("cached Ruiz pass changed the scaling");
  }
}

// A contradictory sign rules out a nonnegative solution even for
// tiny right-hand sides. Keep the certificate direction in this case.
void checkStandardFormSigns() {
  constexpr int n = 64;
  for (double rhs : {1., 0., -3e-9}) {
    M P(n, n), A(n + 2, n);
    P.setIdentity();
    V q = V::Constant(n, 10.), b = V::Zero(n + 2);
    b[0] = rhs;
    b[1] = -1;
    std::vector<bool> inequality(n + 2, true);
    inequality[0] = inequality[1] = false;
    for (int j = 0; j < n; ++j) {
      A.insert(j % 2, j) = j % 2 ? -1. : 1.;
      A.insert(j + 2, j) = -1.;
    }
    Scaling sc(P, q, A, b, {}, inequality);
    if (sc.positiveStandard != (rhs > 0))
      throw std::runtime_error("incorrect standard-form sign check");
  }
}

// A mixed problem with a large nonzero equality RHS. The rows no
// longer share one scale, so check the full transformation explicitly.
void checkMixedScaling() {
  constexpr int n = 64;
  M P(n, n), A(n + 1, n);
  P.insert(1, 1) = 10.;
  P.makeCompressed();
  for (int j = 0; j < n; ++j) {
    A.insert(0, j) = 1.;
    A.insert(j + 1, j) = -1.;
  }
  V q = 10. * V::Unit(n, 0), b = V::Ones(n + 1);
  b[0] = 1000.;
  const V originalQ = q, originalB = b;
  std::vector<bool> inequalities(n + 1, true);
  inequalities[0] = false;
  Scaling sc(P, q, A, b, {}, inequalities);
  if (!sc.balanced || !b.isApprox(sc.e.cwiseProduct(originalB)) ||
      !q.isApprox(sc.cost * sc.d.cwiseProduct(originalQ)) ||
      std::abs(P.coeff(1, 1) - 10 * sc.cost * sc.d[1] * sc.d[1]) > 1e-12)
    throw std::runtime_error("inconsistent mixed QP scaling");
  for (int j = 0; j < n; ++j)
    if (std::abs(A.coeff(0, j) - sc.e[0] * sc.d[j]) > 1e-12 ||
        std::abs(A.coeff(j + 1, j) + sc.e[j + 1] * sc.d[j]) > 1e-12)
      throw std::runtime_error("inconsistent equality or inequality scaling");
}

// Protect a strongly downscaled equation while damping the others.
// A large upper bound should retain its original inequality scaling.
void checkWideRowScaling() {
  M P(3, 3), A(4, 3);
  P.setIdentity();
  A.insert(0, 0) = 1e6;
  A.insert(1, 1) = 1e-8;
  A.insert(2, 2) = 1;
  A.insert(3, 2) = 1;
  V b(4), q = V::Ones(3);
  b << 1e6, 1e-8, 1, 1e5;
  const V rhs = b;
  DefaultSettings<> settings;
  Scaling sc(P, q, A, b, settings, {false, true, false, true});
  if (std::abs(sc.e[0] - 1e-3) > 1e-14 || std::abs(sc.e[1] - 1e4) > 1e-10 ||
      sc.e[2] != .25 || sc.e[3] != 1 ||
      !b.isApprox(rhs.cwiseProduct(sc.e), 1e-14) ||
      !(A * sc.d.cwiseInverse()).head(3).isApprox(b.head(3), 1e-14))
    throw std::runtime_error("wide row scaling changed an equality");
}

// A row that hit the Ruiz limit must not be damped further. A large
// bound elsewhere can mask violations of this equation in relative norms.
void checkWeakEquations() {
  constexpr int n = 32;
  for (bool wide : {false, true}) {
    M P(n, n), A(n + 3, n);
    P.setIdentity();
    A.insert(0, 0) = 1e-13;
    A.insert(0, 1) = -1e-13;
    A.insert(1, 2) = wide ? 1e6 : 1;
    A.insert(1, 3) = wide ? -1e6 : -1;
    for (int j = 0; j < n; ++j)
      A.insert(j + 2, j) = -1;
    A.insert(n + 2, 0) = 1;
    A.insert(n + 2, 1) = 1;
    V q = V::Zero(n), b = V::Zero(n + 3);
    q[0] = 2;
    q[1] = -2;
    b[1] = wide ? 1e5 : 1;
    b[n + 2] = wide ? 1e7 : 1000;
    std::vector<bool> inequalities(b.size(), true);
    inequalities[0] = inequalities[1] = false;
    DefaultSettings<> settings;
    Scaling sc(P, q, A, b, settings, inequalities);
    if (std::abs(sc.e[0] - settings.equilibrate_max_scaling) > 1e-10)
      throw std::runtime_error("weakened an equation at the Ruiz limit");
  }
}

// The nearly singular block forces a retry because the initial shift
// rounds away. Its scale must not overwhelm the unrelated unit pivot.
void checkRetryScale() {
  M P(1, 1), A(2, 1);
  P.setIdentity();
  DefaultSettings<> settings;
  DefaultInfo<> info;
  KKT kkt(P, A, settings, info, {{0, 2}});
  const double large = std::ldexp(1., 54);
  kkt.factor(V::Constant(2, large), {Eigen::Matrix2d::Constant(large)});
  const V rhs = V::Unit(3, 0);
  if (!kkt.solve(rhs).isApprox(rhs, 1e-12))
    throw std::runtime_error("cone retry contaminated an independent pivot");
}

// On this rank-one Hessian the usual retry shift rounds away on both
// diagonals. Starting recovery at that shift should give the same
// direction as reaching it from below, even with no refinement.
void checkRecoveryShift() {
  const double large = std::ldexp(1., 28);
  M P = Eigen::Matrix2d::Constant(large).sparseView(), A(0, 2);
  const V rhs = (V(2) << 1., -1.).finished();
  auto direction = [&](double reg) {
    DefaultSettings<> settings;
    settings.iterative_refinement_enable = false;
    settings.static_regularization_constant = reg;
    settings.static_regularization_proportional = 0.;
    DefaultInfo<> info;
    KKT kkt(P, A, settings, info);
    kkt.factor(V(0), {}, true);
    return kkt.solve(rhs);
  };
  const V expected =
      direction(8 * std::sqrt(std::numeric_limits<double>::epsilon()));
  for (double shift : {1e-10, KKT::retryShift, 1.25 * KKT::retryShift})
    if (!direction(shift).isApprox(expected, 1e-12))
      throw std::runtime_error("recovery skipped a cancelled pivot");
}

// An inactive inequality can dominate the matrix norm. Its diagonal
// must not allow a large residual on a separate, weak primal pivot.
void checkRefinementScale() {
  M P(2, 2), A(2, 2);
  P.insert(0, 0) = 1.;
  P.insert(1, 1) = .01;
  DefaultSettings<> settings;
  settings.static_regularization_constant = 1e-4;
  DefaultInfo<> info;
  KKT kkt(P, A, settings, info);
  const V h = (V(2) << 0., 1e12).finished();
  const V a = V::Unit(4, 0), b = V::Unit(4, 1);
  V u, v;
  for (bool early : {true, false}) {
    kkt.factor(h, {}, false, early);
    kkt.solvePair(a, u, b, v);
    const double limit = early ? settings.tol_feas : 2e-12;
    if (!u.isApprox(kkt.solve(a), 1e-14) ||
        !v.isApprox(kkt.solve(b), 1e-14) ||
        !((u - a).norm() <= limit && (.01 * v - b).norm() <= limit))
      throw std::runtime_error("unrelated KKT diagonal masked a residual");
    kkt.solvePair(a, u, b, v, true);
    if ((u - a).norm() > limit || (.01 * v - b).norm() > limit)
      throw std::runtime_error("large shift contaminated a predictor");
  }
}

// The residual gather visits at least one entry per column. Include an
// empty equality row, whose only structural entry is its zero diagonal.
void checkDiagonalColumns() {
  M P(3, 3), A(2, 3);
  P.setIdentity();
  DefaultSettings<> settings;
  DefaultInfo<> info;
  KKT kkt(P, A, settings, info);
  kkt.factor((V(2) << 0., 4.).finished());
  V a(5), b(5), u, v;
  a << 2., 0., -3., 0., 4.;
  b << 0., 1., 0., 0., -8.;
  kkt.solvePair(a, u, b, v);
  a[4] = -1.;
  b[4] = 2.;
  if (!u.isApprox(a, 1e-13) || !v.isApprox(b, 1e-13))
    throw std::runtime_error("diagonal-only refinement failed");
}

// Count the fill independently, using a dense graph and a linear
// search. Include both threshold sizes and a vertex of degree 63.
void checkSmallOrdering() {
  for (int size : {31, 32, 33, 63, 64, 65})
    for (int n : {1, size / 2}) {
      const int m = size - n;
      M P(n, n), A(m, n);
      P.setIdentity();
      Eigen::MatrixXi edge = Eigen::MatrixXi::Zero(size, size);
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
          if (n == 1 || (j * 7 + i * 13 + i * j) % 19 < 3) {
            A.insert(i, j) = (j + 2 * i) % 5 ? .25 : -.5;
            edge(n + i, j) = edge(j, n + i) = 1;
          }
      A.makeCompressed();
      DefaultInfo<> info;
      DefaultSettings<> settings;
      settings.static_regularization_enable = false;
      settings.iterative_refinement_enable = false;
      KKT kkt(P, A, settings, info, {}, false, std::vector<bool>(m, true));
      if (size <= 64) {
        size_t fill = 0;
        for (int k = 0; k < size; ++k) {
          Eigen::Index v;
          fill += edge.colwise().sum().minCoeff(&v);
          for (int i = 0; i < size; ++i)
            if (edge(i, v))
              for (int j = 0; j < size; ++j)
                if (i != j && edge(j, v))
                  edge(i, j) = 1;
          edge.row(v).setZero();
          edge.col(v).setZero();
          edge(v, v) = size;
        }
        if (info.linsolver.nnzL != fill)
          throw std::runtime_error("unexpected minimum degree fill");
      }
      const V x = V::LinSpaced(n, 1., 2.), z = V::LinSpaced(m, -1., -.5);
      const V h = V::LinSpaced(m, 1., 2.);
      V rhs(size), expected(size);
      rhs << x + A.transpose() * z, A * x - h.cwiseProduct(z);
      expected << x, z;
      kkt.factor(h);
      if (!kkt.solve(rhs).isApprox(expected, 1e-12))
        throw std::runtime_error("incorrect small KKT solve");
    }
}

// Lower and upper bounds are interleaved with coupled rows. Include
// a free diagonal, a singleton equality, and an isolated dual row.
void checkBoundOrdering() {
  constexpr int n = 96, m = 3 * n + 2;
  M P(n, n), A(m, n);
  P.setIdentity();
  P.coeffRef(2, 2) = 0.;
  std::vector<bool> flags(m, true);
  flags[0] = false;
  A.insert(0, 0) = 1.;
  for (int j = 0; j < n; ++j) {
    A.insert(3 * j + 1, j) = -1.;
    A.insert(3 * j + 2, j) = .5;
    A.insert(3 * j + 2, (j + 1) % n) = -.25;
    A.insert(3 * j + 3, j) = 2.;
  }
  P.makeCompressed();
  A.makeCompressed();
  DefaultSettings<> settings;
  settings.static_regularization_enable = false;
  settings.dynamic_regularization_enable = false;
  settings.iterative_refinement_enable = false;
  DefaultInfo<> info, reference;
  KKT original(P, A, settings, reference);
  KKT grouped(P, A, settings, info, {}, false, flags);
  if (original.boundColumns() || grouped.boundColumns() <= (m + n) / 3 ||
      grouped.boundColumns() > 2 * n ||
      info.linsolver.nnzL != reference.linsolver.nnzL ||
      info.linsolver.nnzA != reference.linsolver.nnzA)
    throw std::runtime_error("unexpected bound ordering or fill");

  // Both solve widths must work without iterative refinement after
  // repeated changes to the diagonal.
  const V x = V::LinSpaced(n, -1., 2.), z = V::LinSpaced(m, 3., -2.);
  V expected(n + m), rhs(n + m), u, v;
  expected << x, z;
  for (double scale : {.25, 1., 16.}) {
    V h = V::LinSpaced(m, scale, 2. * scale);
    // Give the equality a nonzero diagonal when both pivot safeguards
    // are off. With refinement, exercise the actual zero diagonal.
    if (scale == 16.) {
      settings.static_regularization_enable = true;
      settings.dynamic_regularization_enable = true;
      settings.iterative_refinement_enable = true;
      h[0] = 0.;
    }
    rhs << P * x + A.transpose() * z, A * x - h.cwiseProduct(z);
    grouped.factor(h);
    grouped.solvePair(rhs, u, -rhs, v);
    if (!grouped.solve(rhs).isApprox(expected, 1e-12) ||
        !u.isApprox(expected, 1e-12) || !v.isApprox(-expected, 1e-12))
      throw std::runtime_error("inaccurate grouped bound solve");
  }

  std::fill(flags.begin(), flags.end(), false);
  DefaultInfo<> skipped;
  KKT fixed(P, A, settings, skipped, {}, false, flags);
  if (fixed.boundColumns())
    throw std::runtime_error("singleton equality moved as a bound");
}

// On denser problems the grouped prefix must not jump over another
// contribution to the same diagonal. Compare with plain AMD before
// refinement can correct a difference in the factorization.
void checkOrderedBounds() {
  constexpr int n = 96, m = 3 * n;
  M P(n, n), A(m, n);
  std::vector<bool> flags(m, true);
  for (int j = 0; j < n; ++j) {
    P.insert(j, j) = 2.;
    if (j % 4) {
      P.insert(j - 1, j) = .125;
      P.insert(j, j - 1) = .125;
    }
    A.insert(3 * j, j) = -1.;
    A.insert(3 * j + 2, j) = 1.;
    flags[3 * j + 2] = j % 8 != 0;
    for (int k = 0; k < 8; ++k)
      A.insert(3 * j + 1, (j + k) % n) = (k - 3.5) / 8.;
  }
  P.makeCompressed();
  A.makeCompressed();
  DefaultSettings<> settings;
  settings.static_regularization_enable = false;
  settings.dynamic_regularization_enable = false;
  settings.iterative_refinement_enable = false;
  DefaultInfo<> info, reference;
  KKT original(P, A, settings, reference);
  KKT grouped(P, A, settings, info, {}, false, flags);
  if (!grouped.boundColumns() ||
      info.linsolver.nnzL != reference.linsolver.nnzL)
    throw std::runtime_error("bound grouping or fill changed");
  const V a = V::LinSpaced(n + m, -1., 3.), b = V::LinSpaced(n + m, 2., -3.);
  auto compare = [&](const V &h) {
    original.factor(h);
    grouped.factor(h);
    V u, v, x, y;
    original.solvePair(a, u, b, v);
    grouped.solvePair(a, x, b, y);
    if (u != x || v != y || original.solve(a) != grouped.solve(a))
      throw std::runtime_error("bound grouping changed the solve order");
  };
  for (double scale : {.125, 1., 4.})
    compare(V::LinSpaced(m, scale, 3. * scale));

  // Exercise capped shifts, exact zero diagonals, and small pivots
  // which require the general dynamic regularization path. Leave
  // refinement off to compare the shifted systems directly.
  settings.static_regularization_enable = true;
  settings.dynamic_regularization_enable = true;
  for (double pivot : {1e-7, 0., 1e-20}) {
    V h = V::LinSpaced(m, .5, 2.);
    for (int j = 0; j < n; ++j)
      h[3 * j] = pivot;
    compare(h);
  }
}

// Four consecutive active rows, one fixed zero-curvature variable,
// a row with only a leaf and two isolated primals.
void checkEqualityOrdering() {
  constexpr int rows = 20, m = rows + 1, n = 2 * rows + 1;
  M P(n, n), A(m, n);
  for (int j = 1; j < n; ++j)
    P.insert(j, j) = 1.;
  for (int j = 0; j < rows - 1; ++j)
    for (int i = j; i < std::min(rows, j + 4); ++i)
      A.insert(i, j) = i == j ? 1. : -.25;
  for (int i = 1; i < m; ++i)
    A.insert(i, rows + i - 2) = 1.;
  P.makeCompressed();
  A.makeCompressed();
  DefaultSettings<> settings;
  DefaultInfo<> info;
  KKT kkt(P, A, settings, info, {}, true);
  // Fill joins each dual to at most the next three, with no gaps.
  if (info.linsolver.nnzL != size_t(A.nonZeros() + 3 * rows - 6))
    throw std::runtime_error("unexpected equality factor pattern");
  V x = V::LinSpaced(n, -1., 1.), z = V::LinSpaced(m, 1., 3.);
  V expected(n + m), rhs(n + m);
  expected << x, z;
  rhs << P * x + A.transpose() * z, A * x;
  kkt.factor(V::Zero(m));
  if (!kkt.solve(rhs).isApprox(expected, 1e-11))
    throw std::runtime_error("inaccurate equality solve");

  // An inconsistent empty row cannot converge on the first solve.
  // AMD must take over, without spending an IPM iteration or
  // counting the structural nonzeros of both factorizations.
  M inconsistent = A;
  inconsistent.conservativeResize(m + 1, n);
  inconsistent.makeCompressed();
  DefaultInfo<> reference;
  KKT original(P, inconsistent, settings, reference);
  DefaultSettings<> limited;
  limited.presolve_enable = false;
  limited.max_iter = 0;
  DefaultSolver<> solver(P, V::Zero(n), inconsistent, V::Ones(m + 1),
                         {ZeroConeT<>(m + 1)}, limited);
  solver.solve();
  auto result = solver.info();
  if (result.status != SolverStatus::MaxIterations || result.iterations != 0 ||
      result.linsolver.nnzL != reference.linsolver.nnzL ||
      result.linsolver.nnzA != reference.linsolver.nnzA)
    throw std::runtime_error("failed to retry equality initialization with AMD");

  auto checkAMD = [&] {
    DefaultInfo<> candidate, baseline;
    KKT ordered(P, A, settings, candidate, {}, true);
    KKT amd(P, A, settings, baseline);
    if (candidate.linsolver.nnzL != baseline.linsolver.nnzL)
      throw std::runtime_error("expected fallback to AMD");
  };
  settings.static_regularization_enable = false;
  checkAMD();
  settings.static_regularization_enable = true;
  settings.iterative_refinement_enable = false;
  checkAMD();
  settings.iterative_refinement_enable = true;
  P.coeffRef(2, 2) = 0.; // no singleton fixes this variable
  checkAMD();
  P.coeffRef(2, 2) = 1.;
  const M diagonal = P;
  P.insert(2, 1) = .125; // still only n entries, but off diagonal
  P.makeCompressed();
  checkAMD();
  P = diagonal;
  // Keep the second row active into the next window. The fifth
  // active row forces a fallback after partial permutation writes.
  A.coeffRef(1, rows - 2) = .25;
  A.makeCompressed();
  checkAMD();
}

// Duplicate constraint rows, explicit zeros and nontrivial AMD ordering.
// Reuse the symbolic pattern for distinct diagonal scalings.
void checkPermutedRows(int width) {
  constexpr int n = 13, m = 2 * n;
  M P(n, n), A(m, n);
  P.setIdentity();
  for (int i = m - 1; i >= 0; --i) {
    if (i == 0) {
      // Exercise either side of the direct permutation degree limit.
      // The diagonal adds one entry to this dual column.
      for (int j = 0; j < width; ++j)
        A.insert(i, j) = j % 3 ? -.25 : .5;
      continue;
    }
    A.insert(i, i % n) = (i % n) % 5 ? 2. : 0.;
    A.insert(i, (i + 5) % n) = .5;
  }
  A.makeCompressed();
  DefaultSettings<> settings;
  settings.static_regularization_constant = 1e-3;
  DefaultInfo<> info;
  KKT kkt(P, A, settings, info);
  if (info.linsolver.nnzA != size_t(n + m + 2 * (m - 1) + width))
    throw std::runtime_error("KKT lost a structural zero");
  const V x = V::LinSpaced(n, -1., 1.), z = V::LinSpaced(m, 2., -3.);
  V expected(n + m), rhs(n + m), second(n + m), u, v;
  expected << x, z;
  for (double scale : {1., 8.}) {
    const V h = V::LinSpaced(m, scale, 2. * scale);
    kkt.factor(h);
    rhs << x + A.transpose() * z, A * x - h.cwiseProduct(z);
    // Flip the dual sign in the second lane to catch incorrect strides.
    second << x - A.transpose() * z, A * x + h.cwiseProduct(z);
    kkt.solvePair(rhs, u, second, v);
    if (!kkt.solve(rhs).isApprox(expected, 1e-11) ||
        !u.isApprox(expected, 1e-11) || !v.head(n).isApprox(x, 1e-11) ||
        !v.tail(m).isApprox(-z, 1e-11))
      throw std::runtime_error("permuted KKT refinement failed");
  }
}

// Dense constraints over 3-row cone blocks form a dense trailing Schur
// complement. Straddle the ordering threshold (N=32), test both SIMD
// widths and compare to known directions before and after refinement.
void checkDenseTriples() {
  using Dense = Eigen::MatrixXd;
  for (int m : {12, 21, 36})
    for (int n : {10, 11, 12})
      for (bool refine : {false, true}) {
        Dense P = Dense::Constant(n, n, .125);
        P.diagonal().array() += 2.;
        Dense A(m, n);
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < m; ++i)
            A(i, j) = ((j + i * (j + 1)) % 11 - 5.5) * .125;
        std::vector<KKTBlock> pattern;
        for (int i = 0; i < m; i += 3)
          pattern.push_back({i, 3});
        DefaultSettings<> settings;
        settings.iterative_refinement_enable = refine;
        settings.static_regularization_enable = refine;
        settings.static_regularization_constant = 1e-7;
        DefaultInfo<> info;
        KKT kkt(P.sparseView(), A.sparseView(), settings, info, pattern);
        if (!kkt.denseTriples())
          throw std::runtime_error("dense triple layout not recognized");
        V expected = V::LinSpaced(n + m, -2., 1.);
        const auto x = expected.head(n), z = expected.tail(m);
        for (double scale : {.5, 2.}) {
          std::vector<Dense> updates;
          V h(m), rhs(n + m), other(n + m), u, v;
          rhs << P * x + A.transpose() * z, A * x;
          other << P * x - A.transpose() * z, A * x;
          for (int i = 0; i < m; i += 3) {
            Eigen::Matrix3d block;
            block << 2., -.5, .25, -.5, 3., -.125, .25, -.125, 1.;
            block *= scale * (i + 1);
            h.segment<3>(i) = block.diagonal();
            rhs.segment<3>(n + i) -= block * z.segment<3>(i);
            other.segment<3>(n + i) += block * z.segment<3>(i);
            updates.push_back(block);
          }
          kkt.factor(h, updates);
          kkt.solvePair(rhs, u, other, v);
          if (!kkt.solve(rhs).isApprox(expected, 1e-12) ||
              !u.isApprox(expected, 1e-12) || !v.head(n).isApprox(x, 1e-12) ||
              !v.tail(m).isApprox(-z, 1e-12))
            throw std::runtime_error("dense triple KKT direction mismatch");
        }
        // A single missing entry breaks the contiguous runs.
        A(0, 0) = 0;
        KKT sparse(P.sparseView(), A.sparseView(), settings, info, pattern);
        if (sparse.denseTriples())
          throw std::runtime_error("sparse matrix entered dense triple path");
      }
}

// Exercise column prefixes on both sides of the SIMD threshold, with
// odd tails and gaps in the sparse case. Use the unrefined direction so
// that iterative refinement cannot mask an incorrect factor update.
void checkFactorColumns() {
  DefaultSettings<> settings;
  settings.iterative_refinement_enable = false;
  settings.static_regularization_enable = false;
  for (int n : {9, 10, 11, 17, 18, 19, 20, 21, 22, 23, 24, 31, 34, 35, 36,
                48, 127}) {
    for (bool dense : {false, true}) {
      M P(n, n), A(0, n);
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
          if (i == j)
            P.insert(i, j) = 4 * n;
          else if (dense || (i + j) % 4 == 0 || (i - j) % 11 == 0 ||
                   std::abs(i - j) == 1)
            P.insert(i, j) = (i + j) % 7 - 3.5;
        }
      P.makeCompressed();
      DefaultInfo<> info;
      KKT kkt(P, A, settings, info);
      kkt.factor(V(0));
      const V rhs = V::LinSpaced(n, -1., 3.);
      const V solution = kkt.solve(rhs);
      if (!((P * solution - rhs).norm() <= 1e-12 * rhs.norm()))
        throw std::runtime_error("unrefined factor solve residual too large");

      // Long columns can share a tail after the leading 3x3 block.
      // Keep refinement off so an incorrect row offset or lane stride
      // cannot be hidden by a correction.
      const V second = rhs.reverse().eval();
      V u, v;
      kkt.solvePair(rhs, u, second, v);
      if (!u.isApprox(solution, 1e-13) ||
          !((P * v - second).norm() <= 1e-12 * second.norm()))
        throw std::runtime_error("unrefined paired factor solve failed");
      kkt.solvePair(V::Zero(n), v, rhs, u);
      if (!v.isZero(0) || !u.isApprox(solution, 1e-13))
        throw std::runtime_error("zero right-hand side affected paired solve");
    }
  }
}

// A sparse predecessor can interrupt a dense run, or share its first
// two columns with a triple. Reuse the symbolic plan with new pivots.
void checkInterruptedColumns() {
  DefaultSettings<> settings;
  settings.iterative_refinement_enable = false;
  settings.static_regularization_enable = false;
  for (int n : {67, 80, 85, 96}) {
    const int m = n + 19;
    M P(n, n), A(m, n);
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        if (i == j)
          P.insert(i, j) = 4.;
        else if ((7 * (i + j) + i * j) % 17)
          P.insert(i, j) = ((i + j) % 7 - 3.5) / 128.;
      }
      A.insert(j, j) = -1.;
      A.insert(n + (j % 19), j) = .25;
      if (j % 3)
        A.insert(n + ((j + 1) % 19), j) = -.125;
    }
    P.makeCompressed();
    A.makeCompressed();
    DefaultInfo<> info;
    KKT kkt(P, A, settings, info);
    const V expected = V::LinSpaced(n + m, -2., 3.);
    for (double scale : {.125, 1., 8.}) {
      const V h = V::LinSpaced(m, scale, 2 * scale);
      V rhs(n + m);
      rhs << P * expected.head(n) + A.transpose() * expected.tail(m),
          A * expected.head(n) - h.cwiseProduct(expected.tail(m));
      kkt.factor(h);
      if (!kkt.solve(rhs).isApprox(expected, 1e-12))
        throw std::runtime_error("interrupted dense factor update failed");
    }
  }
}

// Distinguish the dimension from the number of entries in L. The band
// needs more than 65536 slots even when all column indices fit 15 bits.
// A dense corner also exercises the grouped column updates.
void checkWideFactorIndices() {
  DefaultSettings<> settings;
  settings.iterative_refinement_enable = false;
  settings.static_regularization_enable = false;
  for (int n : {32768, 32769, 65539}) {
    M P(n, n), A(0, n);
    P.reserve(5 * n + 48 * 48);
    for (int j = 0; j < n; ++j) {
      P.startVec(j);
      const int first = j < 48 ? 0 : j - 2;
      const int end = j < 48 ? std::max(48, j + 3) : std::min(n, j + 3);
      for (int i = first; i < end; ++i)
        P.insertBack(i, j) = i == j ? 4. : ((i + j) % 7 - 3.5) / 64;
    }
    P.finalize();
    DefaultInfo<> info;
    KKT kkt(P, A, settings, info);
    if (info.linsolver.nnzL <= 65536)
      throw std::runtime_error("expected wide factor offsets");
    const V expected = V::LinSpaced(n, -1., 3.);
    const V rhs = P * expected;
    for (int pass = 0; pass < 2; ++pass) {
      kkt.factor(V(0));
      if (!((kkt.solve(rhs) - expected).lpNorm<Eigen::Infinity>() <= 1e-12))
        throw std::runtime_error("large unrefined factor solve failed");
    }
  }
}

// Compare the paired constant and predictor directions against two separate
// solves. A large static shift makes the refinement stopping points differ.
void checkPair(int n, unsigned refinements, bool expanded) {
  M P(n, n), A(n, n);
  P.setIdentity();
  A.setIdentity();
  for (int j = 0; j < n - 1; ++j)
    A.insert(j + 1, j) = -.5;
  A.makeCompressed();
  DefaultSettings<> settings;
  settings.static_regularization_constant = 1e-3;
  settings.iterative_refinement_max_iter = refinements;
  DefaultInfo<> info;
  std::vector<KKTBlock> pattern;
  std::vector<Eigen::MatrixXd> updates;
  if (expanded) {
    pattern.push_back({0, n, true, 0});
    updates.emplace_back(Eigen::MatrixXd::Zero(n, 2));
    updates[0](0, 1) = .5;
  }
  KKT kkt(P, A, settings, info, pattern);
  kkt.factor(V::Ones(n), updates);
  const V b = V::LinSpaced(2 * n, -3., 1.);
  const V single = kkt.solve(b);
  for (double scale : {0., 1e-12, 1., 1e8}) {
    V a = V::Constant(2 * n, scale);
    const V other = kkt.solve(a);
    V u, v;
    for (bool swap : {false, true}) {
      if (swap)
        kkt.solvePair(b, v, a, u);
      else
        kkt.solvePair(a, u, b, v);
      if (!((u - other).norm() <= 1e-13 * other.norm() &&
            (v - single).norm() <= 1e-13 * single.norm()))
        throw std::runtime_error("paired solve changed an independent direction");
    }
  }
  if (refinements >= 5) {
    const V x = single.head(n), z = single.tail(n);
    V residual(2 * n);
    residual << x + A.transpose() * z, A * x - z;
    if (expanded)
      residual[n] -= .25 * z[0];
    if (!((residual - b).norm() <= 1e-11 * b.norm()))
      throw std::runtime_error("unregularized system residual too large");
  }
}
} // namespace

int main() {
  checkWeakDirection();
  checkRoundedBounds();
  checkParallelRays();
  checkThreeRowRays();
  checkCombinedBounds();
  checkRayProjection();
  checkConicProjection();
  checkEquilibrationBounds();
  checkUnitRowScaling();
  checkMixedScaling();
  checkStandardFormSigns();
  checkWideRowScaling();
  checkWeakEquations();
  checkRetryScale();
  checkRecoveryShift();
  checkRefinementScale();
  checkFactorColumns();
  checkInterruptedColumns();
  checkWideFactorIndices();
  checkDenseTriples();
  checkDiagonalColumns();
  checkEqualityOrdering();
  checkSmallOrdering();
  checkBoundOrdering();
  checkOrderedBounds();
  for (int width : {2, 11, 12})
    checkPermutedRows(width);
  // Check each lane, misaligned starts, scalar tails and empty input.
  const double largest = std::numeric_limits<double>::max();
  const double inf = std::numeric_limits<double>::infinity();
  std::array<double, 10> data{};
  for (int start : {0, 1}) {
    double *p = data.data() + start;
    for (int count = 0; count <= 9; ++count) {
      data.fill(-largest);
      if (!finiteEntries(p, count))
        throw std::runtime_error("finite input rejected");
      for (int i = 0; i < count; ++i) {
        for (double v : {inf, -inf, std::numeric_limits<double>::quiet_NaN()}) {
          p[i] = v;
          if (finiteEntries(p, count))
            throw std::runtime_error("nonfinite input accepted");
        }
        p[i] = largest;
      }
    }
  }

  for (int n : {5, 47})
    for (unsigned steps : {0, 1, 5})
      for (bool expanded : {false, true})
        checkPair(n, steps, expanded);
}
