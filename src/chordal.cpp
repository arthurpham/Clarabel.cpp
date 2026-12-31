// Chordal PSD decomposition. Split sparse positive semidefinite slack into
// a sum of clique-local PSD matrices. See also Clarabel.rs src/solver/chordal.
#include "clarabel.hpp"
#include "conic.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <chrono>
#include <numeric>
namespace clarabel {
namespace {
using V = Eigen::VectorXd;
using M = Eigen::SparseMatrix<double>;
using D = Eigen::MatrixXd;
using Clique = std::vector<int>;
int triangle(int i, int j) {
  if (i > j)
    std::swap(i, j);
  return int(size_t(j) * (j + 1) / 2 + i);
}
struct Decomposition {
  int row, order;
  std::vector<Clique> cliques;
  std::vector<Clique> separators;
  Clique pivots;
  Decomposition(int r, int n, const std::vector<bool> &present,
                const std::string &merge)
      : row(r), order(n) {
    // Minimum-degree elimination produces a chordal extension and
    // perfect elimination order. Fill edges are constrained to sum to zero.
    std::vector<std::vector<bool>> graph(n, std::vector<bool>(n));
    Clique active(n);
    std::iota(active.begin(), active.end(), 0);
    std::vector<int> degree(n);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < j; ++i)
        if (present[row + triangle(i, j)]) {
          graph[i][j] = graph[j][i] = true;
          ++degree[i];
          ++degree[j];
        }
    while (!active.empty()) {
      auto it =
          std::min_element(active.begin(), active.end(),
                           [&](int i, int j) { return degree[i] < degree[j]; });
      int p = *it;
      active.erase(it);
      pivots.push_back(p);
      Clique neighbors;
      for (int i : active)
        if (graph[p][i])
          neighbors.push_back(i);
      // Amalgamate adjacent cliques by adding an edge before elimination.
      // Limit growth to one vertex, using a cubic factorization cost model.
      if (merge != "none" && !neighbors.empty()) {
        int best = -1, score = 0;
        for (int q : neighbors) {
          int extra = -1;
          for (int i : active)
            if (i != q && graph[q][i] && !graph[p][i]) {
              if (extra != -1) {
                extra = -1;
                break;
              }
              extra = i;
            }
          double k = neighbors.size() + 1.;
          if (extra != -1 && degree[q] > score &&
              std::pow(k + 1, 3) <
                  std::pow(k, 3) + std::pow(double(degree[q]), 3)) {
            best = extra;
            score = degree[q];
          }
          if (merge == "parent_child")
            break;
        }
        if (best != -1) {
          neighbors.push_back(best);
          std::sort(neighbors.begin(), neighbors.end());
          ++degree[best];
        }
      }
      for (int i : neighbors) {
        --degree[i];
        for (int j : neighbors)
          if (i < j && !graph[i][j]) {
            graph[i][j] = graph[j][i] = true;
            ++degree[i];
            ++degree[j];
          }
      }
      separators.push_back(neighbors);
      neighbors.insert(std::lower_bound(neighbors.begin(), neighbors.end(), p),
                       p);
      bool subset = false;
      for (const auto &c : cliques)
        if (std::includes(c.begin(), c.end(), neighbors.begin(),
                          neighbors.end())) {
          subset = true;
          break;
        }
      if (!subset)
        cliques.push_back(std::move(neighbors));
    }
  }
  void complete(V &z) const {
    // Complete in reverse elimination order. The unknown row is the
    // minimum-norm projection through the already completed separator.
    auto get = [&](int i, int j) {
      return z[row + triangle(i, j)] / (i == j ? 1. : std::sqrt(2.));
    };
    for (int k = order - 1; k >= 0; --k) {
      const auto &sep = separators[k];
      int d = static_cast<int>(sep.size()), p = pivots[k];
      if (!d || d == order - 1 - k)
        continue;
      D G(d, d);
      V y(d);
      for (int i = 0; i < d; ++i) {
        y[i] = get(p, sep[i]);
        for (int j = 0; j < d; ++j)
          G(i, j) = get(sep[i], sep[j]);
      }
      Eigen::LDLT<D> ldlt(G);
      if (ldlt.info() != Eigen::Success)
        continue;
      V coeff = ldlt.solve(y);
      for (int l = k + 1; l < order; ++l) {
        int j = pivots[l];
        if (std::binary_search(sep.begin(), sep.end(), j))
          continue;
        double sum = 0;
        for (int i = 0; i < d; ++i)
          sum += coeff[i] * get(sep[i], j);
        z[row + triangle(p, j)] = std::sqrt(2.) * sum;
      }
    }
  }
};
} // namespace
template <> bool DefaultSolver<double>::solve_chordal() {
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();
  std::vector<bool> present(b.size());
  for (int i = 0; i < b.size(); ++i)
    present[i] = b[i] != 0;
  for (int i = 0; i < A.nonZeros(); ++i)
    present[A.innerIndexPtr()[i]] = true;
  std::vector<Decomposition> parts;
  std::vector<SupportedConeT<>> cones;
  std::vector<int> first(b.size(), -1), source;
  std::vector<Eigen::Triplet<double>> coeffs;
  int row = 0, cols = int(q.size());
  auto append = [&](int orig, bool separate) {
    if (source.size() >= size_t(std::numeric_limits<int>::max() - cols))
      throw std::length_error("chordal expansion");
    int dest = int(source.size());
    source.push_back(orig);
    if (separate || first[orig] >= 0) {
      if (first[orig] < 0)
        throw std::logic_error("missing link row");
      coeffs.emplace_back(first[orig], cols, 1);
      coeffs.emplace_back(dest, cols++, -1);
    } else
      first[orig] = dest;
  };
  for (const auto &c : cone_specs) {
    if (c.kind == ConeKind::PSDTriangle && c.order > 1) {
      Decomposition part(row, int(c.order), present,
                         settings.chordal_decomposition_merge_method);
      if (part.cliques.size() > 1) {
        bool separate = !settings.chordal_decomposition_compact;
        if (separate) {
          // One linking equality per distinct entry in the extension.
          int count = 0;
          for (const auto &clique : part.cliques)
            for (int j : clique)
              for (int i : clique)
                if (i <= j) {
                  int orig = row + triangle(i, j);
                  if (first[orig] < 0) {
                    append(orig, false);
                    source.back() = -1;
                    ++count;
                  }
                }
          cones.emplace_back(ZeroConeT<>(count));
        }
        for (const auto &clique : part.cliques) {
          cones.emplace_back(PSDTriangleConeT<>(clique.size()));
          for (int j : clique)
            for (int i : clique)
              if (i <= j)
                append(row + triangle(i, j), separate);
        }
        parts.push_back(std::move(part));
        row += int(c.dim);
        continue;
      }
    }
    cones.push_back(c);
    for (size_t j = 0; j < c.dim; ++j)
      append(row++, false);
  }
  if (parts.empty())
    return false;
  M H = P;
  H.conservativeResize(cols, cols);
  V cost = V::Zero(cols);
  cost.head(q.size()) = q;
  V rhs = V::Zero(source.size());
  for (int i = 0; i < b.size(); ++i)
    if (first[i] >= 0)
      rhs[first[i]] = b[i];
  for (int j = 0; j < A.cols(); ++j)
    for (M::InnerIterator it(A, j); it; ++it)
      coeffs.emplace_back(first[it.row()], j, it.value());
  M B(source.size(), cols);
  B.setFromTriplets(coeffs.begin(), coeffs.end());
  auto opt = settings;
  opt.chordal_decomposition_enable = false;
  auto elapsed = [&] {
    return std::chrono::duration<double>(Clock::now() - start).count();
  };
  opt.time_limit = std::max(0., opt.time_limit - elapsed());
  DefaultSolver<> sub(H, cost, B, rhs, cones, opt, infinity_limit);
  if (termination_callback)
    sub.termination_callback = std::ref(termination_callback);
  sub.output = output;
  sub.solve();
  stats = sub.stats;
  x = sub.x.head(q.size());
  s.setZero();
  z.setZero();
  for (int i = 0; i < sub.s.size(); ++i)
    if (source[i] >= 0)
      s[source[i]] += sub.s[i];
  for (int i = 0; i < b.size(); ++i)
    if (first[i] >= 0)
      z[i] = sub.z[first[i]];
  if (settings.chordal_decomposition_complete_dual)
    for (const auto &p : parts)
      p.complete(z);
  if (stats.status == SolverStatus::Solved ||
      stats.status == SolverStatus::AlmostSolved) {
    auto norm = [](const V &v) { return v.stableNorm(); };
    stats.res_primal =
        norm(A * x + s - b) /
        std::max(1., norm(x) + norm(s) + b.lpNorm<Eigen::Infinity>());
    stats.res_dual =
        norm(P * x + q + A.transpose() * z) /
        std::max(1., q.lpNorm<Eigen::Infinity>() + norm(x) + norm(z));
    if (!z.allFinite())
      stats.status = SolverStatus::NumericalError;
    else if (std::max(stats.res_primal, stats.res_dual) > settings.tol_feas)
      stats.status = std::max(stats.res_primal, stats.res_dual) <=
                             settings.reduced_tol_feas
                         ? SolverStatus::AlmostSolved
                         : SolverStatus::InsufficientProgress;
  }
  // Shared entries are accumulated across cliques. Check the original
  // equations and cone blocks after restoring the full solution.
  if (stats.status == SolverStatus::Solved) {
    const double scale = std::max(
        1., std::min(std::abs(stats.cost_primal), std::abs(stats.cost_dual)));
    const double gap =
        std::max(settings.tol_gap_abs, settings.tol_gap_rel * scale);
    if (!verify_equations(stats, P * x, A.transpose() * z, false) ||
        !detail::ConeSystem::verify(
            cone_specs, s, z, b - A * x, settings.tol_feas, gap,
            settings.chordal_decomposition_complete_dual)) {
      // Preserve the work already charged to both budgets. Never
      // restart after exposing a solve to a termination callback.
      if (!termination_callback && !settings.verbose &&
          stats.iterations < settings.max_iter &&
          elapsed() < settings.time_limit) {
        const auto used = stats.iterations;
        stats = {};
        stats.iterations = used;
        return false;
      }
      stats.status = SolverStatus::AlmostSolved;
    }
  }
  stats.solve_time = elapsed();
  return true;
}
} // namespace clarabel
