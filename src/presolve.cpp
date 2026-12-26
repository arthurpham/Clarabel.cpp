#include "clarabel.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>

namespace clarabel {
namespace {
using M = Eigen::SparseMatrix<double>;
using V = Eigen::VectorXd;

// In the current coordinates, row gives x[col] = scale * x[target].
// A missing target denotes a fixed zero. Dependencies record how earlier
// substitutions changed this row, to undo them in the dual solve.
struct Substitution {
  int row, col, target;
  double pivot, scale;
  size_t begin, end;
};

struct Projection {
  std::vector<Substitution> steps;
  std::vector<std::pair<int, double>> dependencies;
  M transpose;

  bool build(const M &rows, const V &b, const std::vector<bool> &inequality,
             std::vector<bool> &drop) {
    const int n = rows.rows();
    // During elimination index[j] points to the substitution for column j.
    // Once elimination ends reuse the buffer for the reduced column number.
    std::vector<int> index(n, -1);
    std::vector<int> touched;
    std::vector<bool> seen(n);
    V coeff = V::Zero(n);
    // Prefer fixed variables to pairs. Bound both the number of passes
    // and chain depth so a long chain cannot make presolve quadratic.
    for (int pass = 0; pass < 8; ++pass) {
      size_t previous = steps.size();
      for (int i = 0; i < rows.cols(); ++i) {
        if (drop[i] || inequality[i] || b[i] != 0)
          continue;
        const auto begin = dependencies.size();
        int col = -1, target = -1;
        double pivot = 0, other = 0;
        touched.clear();
        for (M::InnerIterator it(rows, i); it; ++it) {
          int j = it.row();
          double value = it.value();
          if (!value)
            continue;
          for (int depth = 0; j >= 0 && index[j] >= 0; ++depth) {
            if (depth == 64 ||
                dependencies.size() >= size_t(rows.nonZeros()) * 4)
              return false;
            const auto &step = steps[index[j]];
            dependencies.emplace_back(j, value);
            value *= step.scale;
            j = step.target;
          }
          if (j < 0)
            continue;
          if (!std::isnormal(value))
            return false;
          if (!seen[j]) {
            touched.push_back(j);
            seen[j] = true;
          }
          coeff[j] += value;
          if (!std::isfinite(coeff[j]))
            return false;
        }
        bool skip = false;
        for (int j : touched) {
          const double value = coeff[j];
          seen[j] = false;
          coeff[j] = 0;
          if (!value)
            continue;
          if (col < 0) {
            col = j;
            pivot = value;
          } else if (pass && target < 0) {
            target = j;
            other = value;
          } else
            skip = true;
        }
        if (skip || col < 0) {
          dependencies.resize(begin);
          continue;
        }
        if (std::abs(pivot) < std::abs(other) ||
            (std::abs(pivot) == std::abs(other) && col > target)) {
          std::swap(col, target);
          std::swap(pivot, other);
        }
        const double scale = -other / pivot;
        if (target >= 0 && !std::isnormal(scale))
          return false;
        drop[i] = true;
        index[col] = int(steps.size());
        steps.push_back(
            {i, col, target, pivot, scale, begin, dependencies.size()});
      }
      if (pass && steps.size() == previous)
        break;
    }
    const int reduced = n - int(steps.size());
    if (!reduced || int(steps.size()) < n / 8)
      return false;
    int k = 0;
    for (int &j : index)
      if (j < 0)
        j = k++;
    V weight = V::Ones(n);
    for (auto it = steps.rbegin(); it != steps.rend(); ++it) {
      const int j = it->target;
      index[it->col] = j < 0 ? -1 : index[j];
      weight[it->col] = j < 0 ? 0 : it->scale * weight[j];
      if (index[it->col] >= 0 && !std::isnormal(weight[it->col]))
        return false;
    }
    // x = T y has at most one nonzero in each row of T.
    transpose.resize(reduced, n);
    transpose.reserve(n);
    for (int j = 0; j < n; ++j) {
      transpose.startVec(j);
      if (index[j] >= 0)
        transpose.insertBack(index[j], j) = weight[j];
    }
    transpose.finalize();
    return true;
  }

  void recoverDual(V &gradient, V &z) const {
    // First apply each substitution to the Lagrangian gradient, then
    // recover the multiplier for its pivot in reverse elimination order.
    for (const auto &step : steps)
      if (step.target >= 0)
        gradient[step.target] += step.scale * gradient[step.col];
    for (auto it = steps.rbegin(); it != steps.rend(); ++it) {
      z[it->row] = -gradient[it->col] / it->pivot;
      for (size_t k = it->begin; k < it->end; ++k)
        gradient[dependencies[k].first] += dependencies[k].second * z[it->row];
    }
  }
};

// A zero bound implies all weaker bounds in the same direction.
bool removeRedundant(const M &rows, const V &b,
                     const std::vector<bool> &inequality,
                     std::vector<bool> &drop) {
  std::vector<int> lower(rows.rows(), -1), upper(rows.rows(), -1);
  for (int i = 0; i < rows.cols(); ++i) {
    if (drop[i])
      continue;
    M::InnerIterator it(rows, i);
    if (!it) {
      if (b[i] < 0 || (!inequality[i] && b[i] != 0))
        return false;
      drop[i] = true;
    } else if (inequality[i] && b[i] == 0) {
      const int j = it.row();
      const bool negative = it.value() < 0;
      int &bound = (negative ? lower : upper)[j];
      if (bound < 0 && !(++it))
        bound = i;
    }
  }
  for (int i = 0; i < rows.cols(); ++i) {
    if (drop[i] || !inequality[i] || b[i] < 0)
      continue;
    M::InnerIterator it(rows, i);
    const int bound = (it.value() < 0 ? lower : upper)[it.row()];
    if (bound >= 0 && bound != i && !(++it))
      drop[i] = true;
  }
  // x + y <= z, x >= 0, y >= 0 imply z >= 0. Only use live lower
  // bounds so a cycle cannot drop all of its supporting constraints.
  for (int i = int(rows.cols()) - 1; i >= 0; --i) {
    if (drop[i] || b[i] != 0)
      continue;
    int pos = -1, neg = -1, count = 0;
    for (M::InnerIterator it(rows, i); it; ++it) {
      if (lower[it.row()] < 0) {
        count = 0;
        break;
      }
      ++count;
      int &unique = it.value() < 0 ? neg : pos;
      unique = unique == -1 ? int(it.row()) : -2;
    }
    const int j = neg >= 0 ? neg : (inequality[i] ? -1 : pos);
    if (count > 1 && j >= 0) {
      drop[lower[j]] = true;
      lower[j] = -1;
    }
  }
  return true;
}
} // namespace

template <> bool DefaultSolver<double>::solve_reduced(double alreadyElapsed) {
  const auto start = std::chrono::steady_clock::now();
  const int m = b.size();
  int candidates = 0;
  bool mixed = false;
  for (int i = 0; i < m; ++i) {
    mixed |= inequality[i];
    candidates += !inequality[i] && b[i] == 0;
  }
  // Only form the sparse projection if at least one eighth of the
  // columns could be eliminated. Check the actual count in build().
  if (!mixed || candidates < q.size() / 8)
    return false;

  std::vector<bool> drop(m, false);
  Projection projection;
  const M rows = A.transpose();
  if (!projection.build(rows, b, inequality, drop))
    return false;
  const auto &t = projection.transpose;
  M reducedRows = t * rows;
  if (!reducedRows.coeffs().allFinite())
    return false;
  reducedRows.prune(0.);
  if (!removeRedundant(reducedRows, b, inequality, drop))
    return false;

  const int kept = int(std::count(drop.begin(), drop.end(), false));
  V rhs(kept);
  M compact(t.rows(), kept);
  compact.reserve(reducedRows.nonZeros());
  auto cones = cone_specs;
  int i = 0, k = 0;
  for (auto &cone : cones) {
    const int end = i + int(cone.dim);
    for (; i < end; ++i) {
      if (drop[i]) {
        --cone.dim;
        continue;
      }
      compact.startVec(k);
      for (M::InnerIterator it(reducedRows, i); it; ++it)
        compact.insertBack(it.row(), k) = it.value();
      rhs[k++] = b[i];
    }
  }
  compact.finalize();
  const M hessian = t * P * t.transpose();
  const V linear = t * q;
  if (!linear.allFinite() || !hessian.coeffs().allFinite())
    return false;

  DefaultSolver<> sub(hessian, linear, compact.transpose(), rhs, cones,
                      settings, infinity_limit);
  sub.settings.presolve_enable = false;
  sub.settings.time_limit =
      settings.time_limit - alreadyElapsed -
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  if (sub.settings.time_limit <= 0)
    return false;
  sub.solve();
  // Charge an unsuccessful reduction to the same iteration budget.
  stats.iterations = sub.stats.iterations;
  if (sub.stats.status != SolverStatus::Solved)
    return false;
  x = t.transpose() * sub.x;
  z.setZero();
  s.setZero();
  const V px = P * x;
  const V ax = A * x;
  k = 0;
  for (i = 0; i < m; ++i) {
    if (drop[i]) {
      if (inequality[i])
        s[i] = std::max(0., b[i] - ax[i]);
    } else {
      z[i] = sub.z[k];
      s[i] = sub.s[k++];
      if (inequality[i] && (z[i] < 0 || s[i] < 0))
        return false;
    }
  }
  V gradient = px + q + A.transpose() * z;
  projection.recoverDual(gradient, z);

  // The reduced stopping test does not imply the original one. Validate
  // the restored KKT system and report residuals in original coordinates.
  const V atz = A.transpose() * z;
  auto result = sub.stats;
  const double quad = .5 * x.dot(px);
  result.cost_primal = quad + q.dot(x);
  result.cost_dual = -quad - b.dot(z);
  result.gap_abs = std::abs(result.cost_primal - result.cost_dual);
  const double scale = std::max(
      1., std::min(std::abs(result.cost_primal), std::abs(result.cost_dual)));
  result.gap_rel = result.gap_abs / scale;
  const double nb = b.lpNorm<Eigen::Infinity>(),
               nq = q.lpNorm<Eigen::Infinity>();
  const double nx = x.norm(), ns = s.norm(), nz = z.norm();
  const double npx = px.norm(), natz = atz.norm(), nax = (ax + s).norm();
  const double primal = (ax + s - b).norm(), dual = (px + q + atz).norm();
  result.res_primal = primal / std::max(1., nb + nx + ns);
  result.res_dual = dual / std::max(1., nq + nx + nz);
  const double tol = settings.tol_feas;
  const double complementarity = s.dot(z);
  if (!std::isfinite(nx + ns + nz + npx + natz + nax + primal + dual +
                     complementarity + result.gap_abs + result.cost_primal +
                     result.cost_dual) ||
      std::max(result.res_primal, result.res_dual) > tol ||
      primal > tol * std::max(1., nb + nax + ns) ||
      dual > tol * std::max({1., nq, npx, natz}) ||
      std::max(result.gap_abs, complementarity) >
          std::max(settings.tol_gap_abs, settings.tol_gap_rel * scale))
    return false;
  stats = result;
  return true;
}
} // namespace clarabel
