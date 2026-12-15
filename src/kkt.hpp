#pragma once
#include "clarabel.hpp"
#include <stdexcept>
namespace clarabel::detail {
using V = Eigen::VectorXd;
using M = Eigen::SparseMatrix<double>;
struct Failure {};
// Row-oriented QDLDL factorization. Each column of unit L stores only
// entries below its diagonal. The elimination tree gives the dependency
// order for each sparse triangular solve, independent of the cone scaling.
class KKT {
  const DefaultSettings<> &opt;
  int n, N;
  M K;
  Eigen::PermutationMatrix<Eigen::Dynamic> perm;
  std::vector<std::vector<int>> reach;
  struct Entry {
    int row;
    double value;
  };
  std::vector<std::vector<Entry>> L;
  V D;
  V substitute(const V &rhs) const {
    V y = perm.inverse() * rhs;
    for (int j = 0; j < N; ++j)
      for (auto e : L[j])
        y[e.row] -= e.value * y[j];
    y.array() /= D.array();
    for (int j = N - 1; j >= 0; --j)
      for (auto e : L[j])
        y[j] -= e.value * y[e.row];
    return perm * y;
  }

public:
  KKT(const M &P, const M &A, const DefaultSettings<> &cfg, DefaultInfo<> &info)
      : opt(cfg), n(P.cols()), N(n + A.rows()), K(N, N), perm(N), reach(N),
        L(N), D(N) {
    std::vector<Eigen::Triplet<double>> t;
    for (int j = 0; j < N; ++j)
      t.emplace_back(j, j, 0);
    for (int j = 0; j < n; ++j) {
      for (M::InnerIterator it(P, j); it; ++it)
        t.emplace_back(it.row(), j, it.value());
      for (M::InnerIterator it(A, j); it; ++it) {
        t.emplace_back(j, n + it.row(), it.value());
        t.emplace_back(n + it.row(), j, it.value());
      }
    }
    M full(N, N);
    full.setFromTriplets(t.begin(), t.end());
    Eigen::AMDOrdering<int>{}(full, perm);
    K = perm.inverse() * full * perm;
    std::vector<int> parent(N, -1), seen(N, -1), path;
    for (int k = 0; k < N; ++k) {
      seen[k] = k;
      for (M::InnerIterator it(K, k); it && it.row() <= k; ++it) {
        ++info.linsolver.nnzA;
        path.clear();
        for (int i = it.row(); seen[i] != k; i = parent[i]) {
          seen[i] = k;
          if (parent[i] < 0)
            parent[i] = k;
          path.push_back(i);
        }
        reach[k].insert(reach[k].end(), path.rbegin(), path.rend());
      }
      std::reverse(reach[k].begin(), reach[k].end());
      info.linsolver.nnzL += reach[k].size();
    }
  }
  void factor(const V &h) {
    for (int j = 0; j < N; ++j) {
      int i = perm.indices()[j];
      if (i >= n)
        K.coeffRef(j, j) = -h[i - n];
    }
    double reg = opt.static_regularization_enable
                     ? opt.static_regularization_constant +
                           opt.static_regularization_proportional *
                               K.diagonal().lpNorm<Eigen::Infinity>()
                     : 0;
    // An unexpected pivot sign can signal cancellation in a nearly
    // singular Schur complement. Retry once with a stronger signed shift
    // before replacing individual pivots. Refinement still uses K.
    constexpr double retryShift = 1e-8;
    const bool retry = opt.static_regularization_enable &&
                       opt.dynamic_regularization_enable && reg < retryShift;
    if (!factorNumeric(reg, retry))
      factorNumeric(retryShift, false);
  }

private:
  bool factorNumeric(double reg, bool retry) {
    for (auto &column : L)
      column.clear();
    V y = V::Zero(N);
    for (int k = 0; k < N; ++k) {
      for (M::InnerIterator it(K, k); it && it.row() <= k; ++it)
        y[it.row()] = it.value();
      int sign = perm.indices()[k] < n ? 1 : -1;
      // For nearly active inequalities a fixed shift can dominate s/z
      // and prevent refinement from recovering the unshifted solution.
      // Limit the first shift to 1% of s/z. Keep the full shift on zero
      // (equality) diagonals and on the safety retry.
      double shift = reg;
      if (retry && sign < 0 && y[k] < 0)
        shift = std::min(reg, -0.01 * y[k]);
      double d = y[k] + sign * shift;
      y[k] = 0;
      for (int i : reach[k]) {
        double v = y[i];
        y[i] = 0;
        for (auto e : L[i])
          y[e.row] -= e.value * v;
        double l = v / D[i];
        d -= v * l;
        L[i].push_back({k, l});
      }
      if (retry && (!std::isfinite(d) || sign * d <= 0))
        return false;
      if (!std::isfinite(d))
        throw Failure{};
      if (opt.dynamic_regularization_enable &&
          sign * d < opt.dynamic_regularization_eps)
        d = sign * opt.dynamic_regularization_delta;
      if (sign * d <= 0)
        throw Failure{};
      D[k] = d;
    }
    return true;
  }

public:
  V solve(const V &rhs) const {
    V x = substitute(rhs);
    // Refine against the unregularized matrix in permuted coordinates.
    if (opt.iterative_refinement_enable) {
      auto residual = [&](const V &u) -> V {
        return rhs - perm * (K * (perm.inverse() * u));
      };
      V r = residual(x);
      double tol =
          opt.iterative_refinement_abstol +
          opt.iterative_refinement_reltol * rhs.lpNorm<Eigen::Infinity>();
      // Try one correction even for small residuals. The global RHS norm
      // can mask a regularization error in a much smaller equation.
      for (unsigned i = 0; i < opt.iterative_refinement_max_iter &&
                           (i == 0 || r.lpNorm<Eigen::Infinity>() > tol);
           ++i) {
        V trial = x + substitute(r), next = residual(trial);
        if (!next.allFinite() ||
            next.lpNorm<Eigen::Infinity>() >= r.lpNorm<Eigen::Infinity>())
          break;
        x.swap(trial);
        r.swap(next);
      }
    }
    if (!x.allFinite())
      throw Failure{};
    return x;
  }
};
} // namespace clarabel::detail
