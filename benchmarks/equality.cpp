// Equality QPs with constructed solutions and infeasibility certificates.
// Each case is indexed by (suite, settings mode, MT19937 seed). See README.md.
#include <algorithm>
#include <clarabel.hpp>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
namespace {
using namespace clarabel;
using M = Eigen::SparseMatrix<double>;
using V = Eigen::VectorXd;
// Use the same MT19937 draws and polar transform on every platform.
// The standard library distributions differ between MSVC and GCC.
struct Random {
  std::mt19937 engine;
  bool saved = false;
  double spare = 0.;

  double uniform() {
    constexpr double unit = 1. / 4294967296.;
    const double low = engine() * unit;
    return std::min((engine() + low) * unit, std::nextafter(1., 0.));
  }
  double symmetric() { return 2. * uniform() - 1.; }
  double normal() {
    if (saved) {
      saved = false;
      return spare;
    }
    double x, y, d;
    do {
      x = symmetric();
      y = symmetric();
      d = x * x + y * y;
    } while (d > 1. || d == 0.);
    const double scale = std::sqrt(-2. * std::log(d) / d);
    spare = x * scale;
    saved = true;
    return y * scale;
  }
};

int run(int suite, int steps, int cases) {
  int failed = 0;
  int numModes = suite == 0   ? 3
                 : suite == 1 ? 5
                 : suite == 2 ? 1
                 : suite < 5  ? 4
                 : suite < 7  ? 2
                              : 1;
  for (int mode = 0; mode < numModes; ++mode) {
    DefaultSettings<> opt;
    if (suite == 0) {
      if (mode > 0)
        opt.static_regularization_enable = false;
      if (mode > 1)
        opt.dynamic_regularization_enable = false;
    } else if (suite == 1) {
      if (mode == 1)
        opt.static_regularization_constant = 1e-14;
      if (mode == 2)
        opt.iterative_refinement_enable = false;
      if (mode == 3)
        opt.dynamic_regularization_enable = false;
      if (mode == 4)
        opt.equilibrate_enable = false;
    } else if (suite >= 3) {
      if (mode == 1)
        opt.static_regularization_constant = 1e-14;
      if (mode == 2)
        opt.equilibrate_enable = false;
      if (mode == 3)
        opt.dynamic_regularization_enable = false;
    }
    for (int k = 0; k < cases; ++k) {
      Random rng{std::mt19937(k)};
      int kind = k % 5, width = 2 + k / 35 % 2;
      bool infeas = kind == 1, unbounded = kind == 2;
      if (suite >= 3) {
        if (unbounded) {
          kind = 4;
          unbounded = false;
        }
        width = 2;
      }
      std::vector<int> anchors;
      if (suite >= 3) {
        // Fix individual variables with independent singleton equations.
        int scheme = k / 5 % (suite < 5 ? 7 : 8);
        if (suite >= 5) {
          int cnt = scheme % 4 + 1;
          int start = ((k / 40) % 3 == 0)
                          ? 0
                          : ((k / 40) % 3 == 1 ? steps + 1 - cnt : steps / 2);
          for (int i = 0; i < cnt; ++i)
            anchors.push_back(scheme < 4 ? start + i : (i * (steps / cnt)));
        } else if (scheme < 2)
          anchors.push_back(1);
        else if (scheme < 4)
          anchors = {0, steps};
        else {
          int stride = (scheme == 4 ? 15 : scheme == 5 ? 3 : 1);
          for (int i = 1; i < steps; i += stride)
            anchors.push_back(i);
        }
      }
      int m = steps + infeas + anchors.size(), n = steps * 2 + 2;
      V x(n), z(m), p(n);
      int c = k / 5 % 7, spread = k / 70 % 6;
      if (suite == 1)
        spread = k / 70 % 4 + (mode == 0 ? 6 : 2);
      if (suite == 2)
        spread = k / 70 % 8;
      if (suite == 3)
        spread = k / 35 % 7;
      if (suite == 4)
        spread = k / 35 % 5;
      if (suite >= 5)
        spread = (k / 120) % (suite < 7 ? 4 : 5);
      for (int i = 0; i < n; ++i) {
        x[i] = rng.normal();
        if (suite >= 2) {
          p[i] = std::pow(10., rng.symmetric() * std::min(spread, 2));
          if (suite == 4 || suite == 6 || suite == 8)
            p[i] = 1.;
          continue;
        }
        p[i] = std::pow(10., rng.symmetric() * spread);
        if (c == 1 && i <= steps)
          p[i] = 0.;
        if (c == 2 && i > steps)
          p[i] = 0.;
        if (c == 3 && i <= steps)
          p[i] *= 1e-14;
        if (c == 4 && i > steps)
          p[i] *= 1e-12;
        if (c == 5 && rng.engine() % 3 == 0)
          p[i] = 0;
        if (c == 6 && rng.engine() % 2 == 0)
          p[i] *= 1e-11;
      }
      if (suite == 2)
        for (int l = 0; l <= c % 4; ++l) {
          int j = (k % 3 == 0) ? (l + 1)
                               : ((k % 3 == 1) ? steps - l : rng.engine() % n);
          p[j] = c < 4 ? 0. : 1e-14;
        }
      for (int j : anchors)
        p[j] = (k / 35 % 2) ? 1e-15 : 0;
      if (unbounded)
        p[n - 1] = 0;
      for (int i = 0; i < m; ++i)
        z[i] = rng.normal();
      M P(n, n), A(m, n);
      P.setIdentity();
      P.diagonal() = p;
      std::vector<Eigen::Triplet<double>> t;
      for (int i = 0; i < steps; ++i) {
        auto add = [&](int j, double v) {
          t.emplace_back(i, j, v);
          if (infeas && i == steps / 2)
            t.emplace_back(m - 1, j, v);
        };
        add(i, 1.);
        for (int j = 1; j < width; ++j)
          add(i + j,
              kind == 3 ? -1. : -std::pow(10., spread * rng.symmetric()));
        double control;
        if (suite < 5)
          control = kind == 3 ? 1e-6 : std::pow(10., spread * rng.symmetric());
        else if (suite < 7)
          control = (kind == 3 || suite == 6)
                        ? std::pow(10., -3 - k / 120 % 5)
                        : std::pow(10., spread * rng.symmetric());
        else
          control = std::pow(10., -2 - k / 600 % 6);
        add(steps + 2 + i, control);
      }
      for (int idx = 0; idx < (int)anchors.size(); ++idx) {
        double coeff =
            (k % 2 ? 1. : -1.) * (suite == 4 && (k / 175) % 2 ? 1e3 : 1.);
        t.emplace_back(steps + idx, anchors[idx], coeff);
      }
      A.setFromTriplets(t.begin(), t.end());
      // Construct a primal-dual optimum for each feasible test.
      V q = -P * x - A.transpose() * z, b = A * x;
      if (suite >= 8) {
        // Singleton multipliers can absorb the stationarity residual
        // on the weak variables. Keep the corresponding primal values.
        V aty = A.transpose() * z;
        for (int j = 0; j < n; ++j)
          if (p[j] >= 1e-10)
            x[j] = -aty[j] / p[j];
        q.setZero();
        b = A * x;
      }
      // Contradict a duplicate row or create a linear, unconstrained ray.
      if (infeas)
        b[m - 1] += 1.;
      if (unbounded) {
        for (M::InnerIterator a(A, n - 1); a; ++a)
          a.valueRef() = 0.;
        A.prune(0.);
        q[n - 1] = 1.;
      }
      double exact = x.dot(.5 * (P * x) + q);
      DefaultSolver<> solver(P, q, A, b, {ZeroConeT<>(m)}, opt);
      solver.solve();
      const auto r = solver.solution();
      bool ok = r.x.allFinite() && r.s.isZero(0.) && r.z.allFinite();
      if (infeas || unbounded) {
        ok &= std::isnan(r.obj_val) && std::isnan(r.obj_val_dual);
        if (infeas)
          ok &= r.status == SolverStatus::PrimalInfeasible && r.x.isZero(0.) &&
                std::abs(1. + b.dot(r.z)) <= opt.tol_infeas_rel &&
                (A.transpose() * r.z).stableNorm() <= opt.tol_infeas_rel;
        else
          ok &= r.status == SolverStatus::DualInfeasible && r.z.isZero(0.) &&
                std::abs(1. + q.dot(r.x)) <= opt.tol_infeas_rel &&
                (P * r.x).stableNorm() <= opt.tol_infeas_rel &&
                (A * r.x).stableNorm() <= opt.tol_infeas_rel;
      } else {
        const double scale = std::max(1., std::abs(exact));
        ok &= r.status == SolverStatus::Solved && r.r_prim <= opt.tol_feas &&
              r.r_dual <= opt.tol_feas &&
              std::abs(exact - r.obj_val) <= 1e-6 * scale &&
              std::abs(exact - r.obj_val_dual) <= 1e-6 * scale;
      }
      if (!ok && ++failed <= 10)
        std::cerr << "suite " << suite << " mode " << mode << " seed " << k
                  << " status " << int(r.status) << " residuals " << r.r_prim
                  << ' ' << r.r_dual << " objective " << r.obj_val << " target "
                  << exact << '\n';
    }
  }
  std::cout << "Suite " << suite << " passed " << cases * numModes - failed
            << " / " << cases * numModes << '\n';
  return failed;
}
// A unit mismatch can be small relative to every component. Combine
// three rows for a contradiction or two columns for a descent ray.
bool dependent(int n, int mode, double scale, double a, int kind) {
  DefaultSettings<> opt;
  if (mode)
    opt.static_regularization_enable = false;
  if (mode == 2)
    opt.dynamic_regularization_enable = false;

  const int m = kind == 2 ? 1 : 3;
  M P(n, n), A(m, n);
  V b(m), q = V::Zero(n);
  if (kind == 2) {
    A.insert(0, 0) = a;
    A.insert(0, 1) = -1.;
    b.setZero();
    q[0] = a * scale;
    q[1] = 1. - scale;
  } else {
    if (kind == 1)
      P.setIdentity();
    A.insert(0, 0) = 1.;
    A.insert(1, 1) = 1.;
    A.insert(2, 0) = a;
    A.insert(2, 1) = 1.;
    b << scale, scale, (1. + a) * scale + 1.;
    q.setConstant(scale);
  }
  DefaultSolver<> solver(P, q, A, b, {ZeroConeT<>(m)}, opt);
  solver.solve();
  const auto r = solver.solution();
  if (!std::isnan(r.obj_val) || !std::isnan(r.obj_val_dual) || !r.s.isZero(0.))
    return false;
  // With extra free variables and zero curvature both rays can exist.
  if (kind != 2 && r.status == SolverStatus::PrimalInfeasible)
    return r.x.isZero(0.) && r.z.allFinite() &&
           std::abs(1. + b.dot(r.z)) <= opt.tol_infeas_rel &&
           (A.transpose() * r.z).isZero(0.);
  return (kind == 2 || (kind == 0 && n > 2)) &&
         r.status == SolverStatus::DualInfeasible && r.z.isZero(0.) &&
         r.x.allFinite() && std::abs(1. + q.dot(r.x)) <= opt.tol_infeas_rel &&
         (A * r.x).isZero(0.) && (P * r.x).isZero(0.);
}
} // namespace

int main() {
  const int seeds[] = {420, 280, 1120, 490, 350, 1200, 1200, 3600, 3600, 3600};
  int failures = 0;
  for (int suite = 0; suite < 10; ++suite)
    failures += run(suite,
                    suite < 5   ? 352
                    : suite < 7 ? 116
                                : 76,
                    seeds[suite]);
  int checked = 0;
  for (int n : {2, 70})
    for (double scale : {1e9, 1e10, 1e11, 1e12, 1e13})
      for (int mode : {0, 1, 2})
        for (double a : {1., 2., 3., 5., 8., .5})
          for (int kind : {0, 1, 2}) {
            ++checked;
            if (!dependent(n, mode, scale, a, kind) && ++failures <= 10)
              std::cerr << "dependent n " << n << " mode " << mode << " scale "
                        << scale << " coefficient " << a << " kind " << kind
                        << '\n';
          }
  std::cout << "Checked " << checked << " dependent cases, total failures "
            << failures << '\n';
  return failures ? 1 : 0;
}
