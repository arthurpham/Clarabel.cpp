// Randomized polyhedral QPs with exact optimality or infeasibility witnesses.
#include <algorithm>
#include <charconv>
#include <clarabel.hpp>
#include <cmath>
#include <iostream>
#include <random>
#include <string_view>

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

  // Give each variable a bound, with short bands coupling neighbours.
  Matrix banded(int m, int n, int e) {
    Matrix a = Matrix::Zero(m, n);
    for (int i = 0; i < m; ++i) {
      if (i >= e && i < e + n) {
        a(i, i - e) = -1.;
        continue;
      }
      const int start = draw(n);
      const int length = i < e ? 2 + draw(3) : 1 + draw(4);
      for (int j = 0; j < length; ++j) {
        const double sign = draw(2) ? 1. : -1.;
        a(i, (start + j) % n) = sign * (1 + draw(4)) * .25;
      }
    }
    return a;
  }
};

enum class Suite {
  Small,
  Sparse,
  LargeSparse,
  Parallel,
  Bounds,
  Triples,
  Scaled,
  ScaledLp
};

// A caller may fuse a multiply-add or combine several partial sums.
// Check both choices explicitly on every architecture.
bool fusedCertificate(const Matrix &a, const Vector &b, const Vector &z,
                      double tol) {
  Vector residual = Vector::Zero(a.cols());
  for (int j = 0; j < a.cols(); ++j)
    for (int i = 0; i < a.rows(); ++i)
      residual[j] = std::fma(a(i, j), z[i], residual[j]);
  if (!(residual.norm() <= tol))
    return false;
  for (int width : {1, 2, 4, 8}) {
    double partial[8]{};
    for (int i = 0; i < b.size(); ++i)
      partial[i % width] = std::fma(b[i], z[i], partial[i % width]);
    double total = 0.;
    for (double value : partial)
      total += value;
    if (!(std::abs(1. + total) <= tol))
      return false;
  }
  return true;
}

// Rank-deficient Gram matrices can have large families of optimal
// solutions. Pick a primal and dual pair first, then construct the
// objective and right-hand side. Powers of two, small integers and
// quarter-integers keep the exact KKT witness representable.
bool scaled(unsigned seed, Status &status, bool linear) {
  Random rng{std::mt19937(seed)};
  auto small = [&]() { return (rng.draw(17) - 8) * .25; };
  const int n = 1 + rng.draw(32), m = 1 + rng.draw(64 - n);
  const int e = rng.draw(std::min(m, n + 1));
  const int spread = 3 * ((seed / 6) % 10), kind = seed % 6;
  const int rank = kind == 2 || kind == 4 ? 1 + rng.draw(n) : n;
  Vector x(n), slack = Vector::Zero(m), z(m);
  Matrix h = Matrix::Zero(rank, n), a = Matrix::Zero(m, n);
  for (int j = 0; j < n; ++j) {
    x[j] = small();
    if (j >= rank)
      continue;
    h(j, j) = rng.scale(3);
    if (kind == 1 || kind == 2 || kind == 4)
      for (int k = j + 1; k < n; ++k)
        if (!rng.draw(3))
          h(j, k) = small();
  }
  for (int i = 0; i < m; ++i) {
    z[i] = small();
    if (i >= e && z[i] <= 0.) {
      z[i] = 0.;
      if (kind != 5 || rng.draw(3))
        slack[i] = rng.scale(4);
    }
    if (i < e || kind < 3)
      for (int j = 0; j < n; ++j)
        if (rng.draw(n) < 3)
          a(i, j) = small();
    const double sign = rng.draw(2) ? 1. : -1.;
    a(i, rng.draw(n)) = sign;
    const double scale = rng.scale(spread);
    a.row(i) *= scale;
    z[i] /= scale;
    slack[i] *= scale;
  }
  // Draw the same rows for the LP and QP versions of each seed.
  Matrix p = h.transpose() * h;
  if (linear)
    p.setZero();
  const Vector q = -p * x - a.transpose() * z, b = a * x + slack;
  const double optimum = x.dot(.5 * p * x + q);
  DefaultSolver<> model(p.sparseView(), q, a.sparseView(), b,
                        {ZeroConeT<>(e), NonnegativeConeT<>(m - e)});
  model.solve();
  const auto &sol = model.solution();
  status = sol.status;
  constexpr double tol = 1e-8;
  const double budget = tol * std::max(1., std::abs(optimum));
  if (!(status == Status::Solved && sol.r_prim <= tol && sol.r_dual <= tol &&
        sol.s.head(e).isZero(0.) && sol.s.tail(m - e).minCoeff() >= 0. &&
        sol.z.tail(m - e).minCoeff() >= 0. && sol.s.dot(sol.z) <= budget &&
        std::abs(sol.obj_val - optimum) <= budget &&
        std::abs(sol.obj_val_dual - optimum) <= budget))
    return false;

  // Accumulate the absolute errors with Neumaier sums and product
  // remainders. On MSVC long double alone loses the small terms.
  struct Sum {
    double sum, low = 0.;
    void add(double a, double v) {
      const double p = a * v, next = sum + p;
      low += std::abs(sum) >= std::abs(p) ? (sum - next) + p : (p - next) + sum;
      low += std::fma(a, v, -p);
      sum = next;
    }
    double value() const { return sum + low; }
  };
  double products = 0.;
  for (int i = 0; i < m; ++i) {
    Sum row{-b[i]};
    double scale = std::abs(b[i]);
    for (int j = 0; j < n; ++j) {
      row.add(a(i, j), sol.x[j]);
      scale += std::abs(a(i, j) * sol.x[j]);
    }
    const double violation =
        i < e ? std::abs(row.value()) : std::max(row.value(), 0.);
    scale = std::max(scale, a.row(i).cwiseAbs().maxCoeff());
    if (!(violation <= tol * std::min(1., scale)))
      return false;
    if (i >= e)
      products += std::abs(row.value() * sol.z[i]);
    row.add(1., sol.s[i]);
    if (!(std::abs(row.value()) <= tol))
      return false;
  }
  Sum primal{0.}, dual{0.};
  for (int j = 0; j < n; ++j) {
    Sum g{0.};
    for (int k = 0; k < n; ++k)
      g.add(p(j, k), sol.x[k]);
    for (double v : {g.sum, g.low}) {
      primal.add(.5 * sol.x[j], v);
      dual.add(-.5 * sol.x[j], v);
    }
    primal.add(q[j], sol.x[j]);
    g.add(1., q[j]);
    for (int i = 0; i < m; ++i)
      g.add(a(i, j), sol.z[i]);
    if (!(std::abs(g.value()) <= tol))
      return false;
  }
  for (int i = 0; i < m; ++i)
    dual.add(-b[i], sol.z[i]);
  return products <= budget && std::abs(primal.value() - optimum) <= budget &&
         std::abs(dual.value() - optimum) <= budget &&
         std::abs(primal.value() - dual.value()) <= budget;
}

bool run(unsigned seed, Status &status, Suite suite) {
  if (suite == Suite::Scaled || suite == Suite::ScaledLp)
    return scaled(seed, status, suite == Suite::ScaledLp);
  const bool sparse = suite == Suite::Sparse || suite == Suite::LargeSparse;
  const bool parallel = suite == Suite::Parallel;
  const bool bounds = suite == Suite::Bounds;
  const bool triples = suite == Suite::Triples;
  const bool narrow = parallel || bounds || triples;
  Random rng{std::mt19937(seed)};
  const int kind = narrow ? (seed % 2 ? 1 : 2) : seed % 4;
  const int n = suite == Suite::LargeSparse ? 180 + rng.draw(81)
                : sparse                    ? 96 + rng.draw(45)
                                            : 3 + rng.draw(14);
  const int e = bounds   ? ((seed / 128) % 3 == 0 ? 0 : 1 + rng.draw(n))
                : sparse ? ((seed / 16) % 2 ? 0 : n / 8)
                         : rng.draw(n);
  const int m = bounds   ? 2 * n + 1
                : sparse ? e + n + n / 2 + n / 4
                         : e + 3 + rng.draw(n);
  const int spread = (seed / (narrow ? 32 : 4)) % 4 * 3;
  const int rank = narrow ? n : (kind == 0 ? 0 : 1 + rng.draw(n));
  Matrix h, a;
  if (sparse) {
    h = Matrix::Zero(rank, n);
    for (int i = 0; i < rank; ++i)
      h(i, (3 * i + 1) % n) = 1.;
    a = rng.banded(m, n, e);
  } else if (bounds) {
    h = Matrix::Identity(n, n);
    a = Matrix::Zero(m, n);
    a.row(0) = rng.rows(1, n);
    a(0, 0) = 1.;
    a(0, 1) = -2.;
    for (int j = 0; j < n; ++j) {
      a(1 + j, j) = a(0, j) < 0 ? 1. : -1.;
      a(1 + n + j, j) = -a(1 + j, j);
    }
  } else {
    h = narrow ? Matrix::Identity(n, n).eval() : rng.rows(rank, n);
    a = rng.rows(m, n);
  }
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

  const double gap = std::ldexp(1., -8 - 2 * int((seed / 2) % 16));
  if (bounds) {
    // The first n bounds force row zero to attain its minimum at x.
    // Reversing an equality tests the other endpoint as well.
    z.setZero();
    slack.setZero();
    slack.tail(n).setOnes();
    slack[0] = kind == 2 ? -gap : (e ? 0. : gap);
    if (e && (seed / 64) % 2) {
      a.row(0) *= -1.;
      slack[0] *= -1.;
    }
  } else if (parallel || triples) {
    // Alternate narrow conflicts and feasible witnesses. All input
    // coefficients remain exact dyadic numbers after row scaling.
    if (triples) {
      // Combine the penultimate inequality with the first constraint
      // (possibly an equality) or another inequality.
      const int i = (seed / 32) % 3 == 0 ? 0 : m - 3;
      const int factor = 1 + (seed / 96) % 3;
      a.row(m - 1) = -factor * a.row(i) - 2 * a.row(m - 2);
      slack[i] = 0.;
    } else
      a.row(m - 1) = -a.row(m - 2);
    slack[m - 2] = 0.;
    slack[m - 1] = kind == 2 ? -gap : gap;
    z[m - 1] = 0.;
  } else if (kind == 2) {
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
      if (!sparse || a(i, 0) != 0. || i % 13 == 0)
        a(i, 1) += rng.draw(3);
    z.setZero();
  }
  Vector b = a * x + slack;
  for (int i = 0; i < m; ++i) {
    // Apply odd factors to rows with zero witness multipliers. Rounding
    // the certificate multipliers separately can break cancellation.
    double factor = rng.scale(spread);
    if (bounds)
      factor *= 1 + 2 * ((i + seed / 2) % 4);
    else if ((parallel || triples) && i == m - 1)
      factor *= 1 + 2 * ((seed / 128) % 8);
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
             atz.norm() <= tol &&
             (!narrow || fusedCertificate(a, b, sol.z, tol));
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

int main(int argc, char **argv) {
  Suite suite = Suite::Small;
  unsigned count = 100000;
  if (argc > 1) {
    const std::string_view option(argv[1]);
    if (option == "--scaled-lp")
      suite = Suite::ScaledLp;
    if (option == "--scaled")
      suite = Suite::Scaled;
    if (option == "--sparse")
      suite = Suite::Sparse;
    if (option == "--large-sparse")
      suite = Suite::LargeSparse;
    if (option == "--parallel-rows")
      suite = Suite::Parallel;
    if (option == "--bound-combinations")
      suite = Suite::Bounds;
    if (option == "--row-triples")
      suite = Suite::Triples;
    const std::string_view input(argv[argc - 1]);
    const auto end = input.data() + input.size();
    const auto parsed = std::from_chars(input.data(), end, count);
    if (argc != 3 || suite == Suite::Small || parsed.ec != std::errc{} ||
        parsed.ptr != end || !count) {
      std::cerr
          << "Usage: mixed_stress [--sparse COUNT | --large-sparse COUNT "
             "| --parallel-rows COUNT | --bound-combinations COUNT "
             "| --row-triples COUNT | --scaled COUNT | --scaled-lp COUNT]\n";
      return 2;
    }
  }
  unsigned checked = 0, failed = 0;
  auto test = [&](unsigned seed, Suite family) {
    ++checked;
    Status status;
    if (!run(seed, status, family)) {
      ++failed;
      if (failed <= 20)
        std::cerr << (family == Suite::LargeSparse ? "large " : "")
                  << "seed " << seed << " status " << int(status) << '\n';
    }
  };
  for (unsigned seed = 0; seed < count; ++seed)
    test(seed, suite);
  // Cover slow rays and cancellation after changing the elimination
  // order. The short CI run also exercises the larger systems.
  if (suite == Suite::Sparse)
    for (unsigned seed : {27811u, 52578u, 62759u, 74543u, 198919u})
      if (seed >= count)
        test(seed, suite);
  if (suite == Suite::Sparse || suite == Suite::LargeSparse)
    for (unsigned seed : {1703u, 3019u, 10114u})
      if (suite != Suite::LargeSparse || seed >= count)
        test(seed, Suite::LargeSparse);
  // Include difficult systems beyond the short CI sweep. These cover
  // weak rows, affine recovery, singular active sets and inactive bounds.
  if (suite == Suite::Scaled)
    for (unsigned seed : {2698u,   3712u,   9356u,   12954u,  18086u,  19558u,
                          21772u,  27772u,  33536u,  34372u,  37186u,  37954u,
                          40978u,  44098u,  45598u,  51838u,  52556u,  53870u,
                          63656u,  112736u, 115918u, 183358u, 188698u, 212158u,
                          317278u, 389156u, 433076u, 565676u, 905576u, 949197u})
      if (seed >= count)
        test(seed, suite);
  if (suite == Suite::ScaledLp)
    for (unsigned seed :
         {23156u, 31136u, 149877u, 176214u, 268659u, 429835u, 581996u, 642774u,
          707154u, 724256u, 795115u, 1075016u, 1118876u})
      if (seed >= count)
        test(seed, suite);
  const char *label = suite == Suite::Small ? "mixed"
                      : (suite == Suite::Scaled || suite == Suite::ScaledLp)
                          ? "scaled"
                      : suite == Suite::Parallel ? "parallel-row"
                      : suite == Suite::Bounds   ? "combined-bound"
                      : suite == Suite::Triples  ? "three-row"
                                                 : "sparse";
  const char *kind = suite == Suite::ScaledLp ? "LPs" : "QPs";
  std::cout << "Checked " << checked << ' ' << label << ' ' << kind
            << ", failures " << failed << '\n';
  return failed ? 1 : 0;
}
