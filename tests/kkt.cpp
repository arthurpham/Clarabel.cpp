#include "../src/kkt.hpp"
#include "../src/scaling.hpp"
#include <stdexcept>

using namespace clarabel;
using namespace clarabel::detail;

namespace {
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

// A mixed problem with a large nonzero equality RHS. The rows no
// longer share one scale, so check the full transformation explicitly.
void checkMixedScaling() {
  constexpr int n = 64;
  M P(n, n), A(n + 1, n);
  P.insert(1, 1) = 10.;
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

// Duplicate constraint rows, explicit zeros and nontrivial AMD ordering.
// Reuse the symbolic pattern for distinct diagonal scalings.
void checkPermutedRows() {
  constexpr int n = 11, m = 2 * n;
  M P(n, n), A(m, n);
  P.setIdentity();
  for (int i = m - 1; i >= 0; --i) {
    A.insert(i, i % n) = (i % n) % 5 ? 2. : 0.;
    A.insert(i, (i + 5) % n) = .5;
  }
  A.makeCompressed();
  DefaultSettings<> settings;
  settings.static_regularization_constant = 1e-3;
  DefaultInfo<> info;
  KKT kkt(P, A, settings, info);
  if (info.linsolver.nnzA != n + m + 2 * m)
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

// Eliminate one scaled lower bound per primal, then recover the full
// solution. A second entry in a bound row must keep the full KKT.
void checkBoundPivots() {
  constexpr int n = 67, eq = 9, m = n + eq;
  for (bool coupled : {false, true}) {
    M P(n, n), A(m, n);
    for (int j = 0; j < n; ++j) {
      if (j % 4)
        P.insert(j, j) = 2.;
      A.insert(j % eq, j) = 1.;
      if (j % 3)
        A.insert((j + 4) % eq, j) = -.25;
      A.insert(eq + j, j) = -.5 * (1 + j % 4);
    }
    if (coupled)
      A.insert(eq + 3, 5) = .75;
    A.makeCompressed();
    P.makeCompressed();
    for (bool refine : {false, true}) {
      DefaultSettings<> settings;
      settings.static_regularization_enable = refine;
      settings.static_regularization_constant = 1e-4;
      settings.iterative_refinement_enable = refine;
      settings.iterative_refinement_max_iter = 10;
      DefaultInfo<> info;
      KKT kkt(P, A, settings, info, {}, true);
      if (info.linsolver.nnzA != n + m + A.nonZeros())
        throw std::runtime_error("incomplete bound KKT statistics");
      const V x = V::LinSpaced(n, -1., 1.), z = V::LinSpaced(m, 2., -3.);
      V u, v, a(n + m), b(n + m), h = V::Zero(m);
      for (double scale : {.125, 1., 4.}) {
        h.tail(n) = V::LinSpaced(n, scale, 2 * scale);
        kkt.factor(h, {}, false, refine);
        a << P * x + A.transpose() * z, A * x - h.cwiseProduct(z);
        b << P * x - A.transpose() * z, A * x + h.cwiseProduct(z);
        kkt.solvePair(a, u, b, v);
        if (!u.isApprox(kkt.solve(a), 1e-10) ||
            !v.isApprox(kkt.solve(b), 1e-10) ||
            !u.head(n).isApprox(x, 1e-10) || !v.head(n).isApprox(x, 1e-10) ||
            !u.tail(m).isApprox(z, 1e-10) || !v.tail(m).isApprox(-z, 1e-10))
          throw std::runtime_error("incorrect bound pivot or residual");
      }
    }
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
  for (int n : {9, 10, 11, 31, 34, 35, 36, 48, 127}) {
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
  checkEquilibrationBounds();
  checkMixedScaling();
  checkWideRowScaling();
  checkWeakEquations();
  checkRetryScale();
  checkRefinementScale();
  checkFactorColumns();
  checkDenseTriples();
  checkDiagonalColumns();
  checkPermutedRows();
  checkBoundPivots();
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
