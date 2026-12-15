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

int main() {
  convexRegression();
  apiChecks();
  scalingSweep();
  small();
  certificates();
  synthetic();
}
