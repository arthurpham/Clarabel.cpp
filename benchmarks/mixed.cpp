// Randomized polyhedral QPs with exact optimality or infeasibility witnesses.
#include <algorithm>
#include <clarabel.hpp>
#include <cmath>
#include <iostream>
#include <random>

namespace {
using namespace clarabel;
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
using Status = SolverStatus;

// Use raw MT19937 draws and dyadic data for identical problems on every build.
struct Random {
  std::mt19937 engine;
  int draw(int n) { return int(engine() % n); }
  double scale(int spread) {
    return std::ldexp(1., draw(2 * spread + 1) - spread);
  }

  Matrix rows(int count, int n) {
    Matrix a = Matrix::Zero(count, n);
    for (int i = 0; i < count; ++i) {
      for (int j = 0; j < n; ++j)
        if (draw(n) < 3)
          a(i, j) = draw(5) - 2;
      a(i, draw(n)) = 1;
    }
    return a;
  }
};

bool run(unsigned seed, Status &status) {
  Random rng{std::mt19937(seed)};
  const int kind = seed % 4;
  const int n = 3 + rng.draw(14), e = rng.draw(n), m = e + 3 + rng.draw(n);
  const int spread = (seed / 4) % 4 * 3;
  const int rank = kind == 0 ? 0 : 1 + rng.draw(n);
  Matrix h = rng.rows(rank, n), a = rng.rows(m, n);
  Vector x(n), z(m), slack = Vector::Zero(m);
  for (int j = 0; j < n; ++j)
    x[j] = (rng.draw(33) - 16) / 8.;
  for (int i = 0; i < rank; ++i)
    h.row(i) *= rng.scale(3);
  for (int i = 0; i < m; ++i) {
    z[i] = (rng.draw(9) - 4) / 4.;
    if (i >= e && z[i] <= 0.) {
      z[i] = 0.;
      slack[i] = rng.scale(3);
    }
  }

  if (kind == 2) {
    // The final inequality contradicts a nonnegative combination of
    // earlier rows. Give it zero weight in the dual feasible point.
    a.row(m - 1) = -a.row(0) - 2 * a.row(m - 2);
    slack[0] = slack[m - 2] = 0.;
    slack[m - 1] = -1.;
    z[m - 1] = 0.;
  } else if (kind == 3) {
    // e0 - e1 is a recession direction from the feasible point x.
    h.col(1) = h.col(0);
    a.col(1) = a.col(0);
    for (int i = e; i < m; ++i)
      a(i, 1) += rng.draw(3);
    z.setZero();
  }
  Vector b = a * x + slack;
  for (int i = 0; i < m; ++i) {
    const double factor = rng.scale(spread);
    a.row(i) *= factor;
    b[i] *= factor;
    z[i] /= factor;
  }
  Matrix p = h.transpose() * h;
  Vector q = -p * x - a.transpose() * z;
  if (kind == 3)
    q[0] -= 1.;
  const double optimum = x.dot(.5 * (p * x) + q);
  DefaultSolver<> solver(p.sparseView(), q, a.sparseView(), b,
                         {ZeroConeT<>(e), NonnegativeConeT<>(m - e)}, {});
  solver.solve();
  auto sol = solver.solution();
  status = sol.status;
  const double tol = 1e-8;
  if (!sol.x.allFinite() || !sol.z.allFinite() || !sol.s.allFinite() ||
      !sol.s.head(e).isZero(0.) || sol.s.tail(m - e).minCoeff() < 0 ||
      sol.z.tail(m - e).minCoeff() < 0)
    return false;

  // Recompute the certificate and KKT conditions from the original data.
  const Vector ax = a * sol.x, px = p * sol.x, atz = a.transpose() * sol.z;
  if (kind >= 2) {
    if (!std::isnan(sol.obj_val) || !std::isnan(sol.obj_val_dual))
      return false;
    if (kind == 2)
      return status == Status::PrimalInfeasible && sol.x.isZero(0.) &&
             sol.s.isZero(0.) && std::abs(1. + b.dot(sol.z)) <= tol &&
             atz.norm() <= tol;
    return status == Status::DualInfeasible && sol.z.isZero(0.) &&
           std::abs(1. + q.dot(sol.x)) <= tol && px.norm() <= tol &&
           (ax + sol.s).norm() <= tol;
  }
  const double cost = sol.x.dot(.5 * px + q),
               dual = -.5 * sol.x.dot(px) - b.dot(sol.z);
  const double scale = std::max(1., std::abs(optimum));
  if (!(status == Status::Solved && sol.r_prim <= tol && sol.r_dual <= tol &&
        std::abs(cost - optimum) <= 1e-6 * scale &&
        std::abs(cost - dual) <= 1e-6 * scale &&
        sol.s.dot(sol.z) <= 1e-6 * scale))
    return false;
  const Vector rows = a.cwiseAbs() * sol.x.cwiseAbs() + b.cwiseAbs();
  const Vector cols = p.cwiseAbs() * sol.x.cwiseAbs() + q.cwiseAbs() +
                      a.cwiseAbs().transpose() * sol.z.cwiseAbs();
  for (int i = 0; i < m; ++i) {
    const double error = std::abs(ax[i] + sol.s[i] - b[i]);
    if (error > tol * std::max(1., rows[i]))
      return false;
  }
  for (int j = 0; j < n; ++j)
    if (std::abs(px[j] + q[j] + atz[j]) > tol * std::max(1., cols[j]))
      return false;
  return true;
}
} // namespace

int main() {
  int failed = 0;
  constexpr unsigned count = 100000;
  for (unsigned seed = 0; seed < count; ++seed) {
    Status status;
    if (!run(seed, status)) {
      ++failed;
      if (failed <= 20)
        std::cerr << "seed " << seed << " status " << int(status) << '\n';
    }
  }
  std::cout << "Checked " << count << " mixed QPs, failures " << failed << '\n';
  return failed ? 1 : 0;
}
