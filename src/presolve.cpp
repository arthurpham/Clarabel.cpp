#include "clarabel.hpp"
#include "compensated.hpp"
#include "conic.hpp"
#include <Eigen/LU>
#include <Eigen/QR>
#include <algorithm>
#include <chrono>
#include <cmath>

namespace clarabel {
namespace {
using M = Eigen::SparseMatrix<double>;
using V = Eigen::VectorXd;

// In the current coordinates, row gives x[col] = offset[col] + scale * x[target].
// A missing target denotes a fixed value. Dependencies record how earlier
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
  V offset;

  bool build(const M &rows, const V &b, const std::vector<bool> &inequality,
             std::vector<bool> &drop, bool allEquations = false) {
    const int n = rows.rows();
    // During elimination index[j] points to the substitution for column j.
    // Once elimination ends reuse the buffer for the reduced column number.
    std::vector<int> index(n, -1);
    std::vector<int> touched;
    std::vector<bool> seen(n);
    V coeff = V::Zero(n);
    // Prefer the homogeneous projection when most short equations
    // have zero RHS. It avoids translating the remaining constraints.
    int fixed = 0, homogeneous = 0;
    for (int i = 0; i < rows.cols(); ++i)
      if (!inequality[i] && rows.innerVector(i).nonZeros() <= 2) {
        if (b[i] == 0)
          ++homogeneous;
        else
          ++fixed;
      }
    const bool affine =
        allEquations || (fixed >= n / 16 && fixed >= homogeneous);
    if (affine)
      offset = V::Zero(n);
    // Prefer fixed variables to pairs. Bound both the number of passes
    // and chain depth so a long chain cannot make presolve quadratic.
    for (int pass = 0; pass < 8; ++pass) {
      size_t previous = steps.size();
      for (int i = 0; i < rows.cols(); ++i) {
        if (drop[i] || inequality[i] || (!affine && b[i] != 0))
          continue;
        const auto begin = dependencies.size();
        int col = -1, target = -1;
        double pivot = 0, other = 0, rhs = b[i];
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
            if (affine)
              rhs -= value * offset[j];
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
        if (affine) {
          offset[col] = rhs / pivot;
          if (!std::isfinite(offset[col]))
            return false;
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
    // If too few linked equations survived, keep only the cheap
    // singleton substitutions. These fix variables directly at zero
    // without introducing fill or scaling chains. Leave one pivot in
    // any row that would otherwise become an inconsistent constant.
    int minimum = allEquations ? 1 : n / 8;
    if (!affine && int(steps.size()) < minimum) {
      minimum = n / 16;
      int directCount = 0;
      for (const auto &step : steps) {
        if (step.target >= 0 || step.begin != step.end) {
          index[step.col] = -1;
          drop[step.row] = false;
        } else
          ++directCount;
      }
      if (directCount < minimum)
        return false;
      for (int i = 0; i < rows.cols(); ++i) {
        if (drop[i] || b[i] == 0 || (inequality[i] && b[i] > 0))
          continue;
        int first = -1;
        for (M::InnerIterator a(rows, i); a; ++a) {
          if (!a.value())
            continue;
          if (index[a.row()] < 0) {
            first = -1;
            break;
          }
          if (first < 0)
            first = a.row();
        }
        if (first >= 0) {
          drop[steps[index[first]].row] = false;
          index[first] = -1;
        }
      }
      steps.erase(std::remove_if(steps.begin(), steps.end(), [&](auto &s) {
                    return index[s.col] < 0;
                  }), steps.end());
    }
    const int reduced = n - int(steps.size());
    if (!reduced || int(steps.size()) < minimum)
      return false;
    int k = 0;
    for (int &j : index)
      if (j < 0)
        j = k++;
    V weight = V::Ones(n);
    for (auto it = steps.rbegin(); it != steps.rend(); ++it) {
      const int j = it->target;
      if (affine && j >= 0)
        offset[it->col] += it->scale * offset[j];
      index[it->col] = j < 0 ? -1 : index[j];
      weight[it->col] = j < 0 ? 0 : it->scale * weight[j];
      if (index[it->col] >= 0 && !std::isnormal(weight[it->col]))
        return false;
    }
    // x = offset + T y has at most one nonzero in each row of T.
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

  // For a box with short equality rows, eliminate a variable occurring
  // in only one equality. With at most two other variables in the row,
  // each original box bound gains at most one extra coefficient.
  bool affineBox(const M &rows, const V &b, const std::vector<bool> &inequality,
                 std::vector<bool> &drop) {
    const int n = rows.rows();
    std::vector<int> count(n), index(n, -1);
    for (int i = 0; i < rows.cols(); ++i) {
      const auto length = rows.innerVector(i).nonZeros();
      if (inequality[i]) {
        if (length != 1)
          return false;
      } else {
        if (length < 2 || length > 3)
          return false;
        for (M::InnerIterator a(rows, i); a; ++a)
          ++count[a.row()];
      }
    }
    for (int i = 0; i < rows.cols(); ++i) {
      if (inequality[i])
        continue;
      int col = -1;
      double pivot = 0, norm = 0;
      for (M::InnerIterator a(rows, i); a; ++a) {
        norm = std::max(norm, std::abs(a.value()));
        if (count[a.row()] == 1 && std::abs(a.value()) > std::abs(pivot)) {
          col = a.row();
          pivot = a.value();
        }
      }
      if (col >= 0 && std::isnormal(pivot) && std::abs(pivot) >= .25 * norm) {
        index[col] = int(steps.size());
        steps.push_back({i, col, -1, pivot, 0, 0, 0});
      }
    }
    if (int(steps.size()) < n / 8)
      return false;
    int kept = 0;
    // Every other column of a selected equation is retained. Reuse
    // the occurrence counts for their reduced column numbers.
    for (int j = 0; j < n; ++j)
      if (index[j] < 0)
        count[j] = kept++;
    offset = V::Zero(n);
    transpose.resize(kept, n);
    transpose.reserve(n + steps.size());
    for (int j = 0; j < n; ++j) {
      transpose.startVec(j);
      if (index[j] < 0) {
        transpose.insertBack(count[j], j) = 1;
        continue;
      }
      const auto &step = steps[index[j]];
      drop[step.row] = true;
      offset[j] = b[step.row] / step.pivot;
      for (M::InnerIterator a(rows, step.row); a; ++a)
        if (a.row() != j)
          transpose.insertBack(count[a.row()], j) = -a.value() / step.pivot;
    }
    transpose.finalize();
    return true;
  }

  // If x[j] >= 0 and increasing x[j] can only increase the cost
  // and tighten inequalities, an optimum with x[j] = 0 exists.
  // Treat its lower bound as the pivot for dual reconstruction.
  bool fixMonotone(const M &P, const V &q, const M &A, const M &rows,
                   const V &b, std::vector<bool> &drop, bool isolated) {
    const int n = q.size();
    std::vector<bool> fixed(n);
    for (int j = 0; j < n; ++j) {
      if (q[j] < 0 && (!isolated || A.innerVector(j).nonZeros() != 1))
        continue;
      M::InnerIterator p(P, j);
      const double diagonal = p ? p.value() : 0;
      if (p && (p.row() != j || p.value() < 0 || ++p))
        continue;
      int bound = -1;
      double pivot = 0;
      for (M::InnerIterator a(A, j); a; ++a) {
        if (a.value() >= 0)
          continue;
        const int i = a.row();
        if (bound >= 0 || b[i] != 0 || rows.innerVector(i).nonZeros() != 1) {
          bound = -1;
          break;
        }
        bound = i;
        pivot = a.value();
      }
      if (bound >= 0) {
        if (q[j] < 0) {
          // A strictly convex scalar objective with only x[j] >= 0
          // has its unconstrained optimum in the interior. Its bound
          // multiplier is zero; only the active bounds need a pivot.
          if (!std::isnormal(diagonal) || !std::isnormal(-q[j] / diagonal))
            continue;
          if (!offset.size())
            offset = V::Zero(n);
          offset[j] = -q[j] / diagonal;
          drop[bound] = true;
        } else
          steps.push_back({bound, j, -1, pivot, 0, 0, 0});
        fixed[j] = true;
      }
    }
    const int kept = int(std::count(fixed.begin(), fixed.end(), false));
    if (!kept || kept > (isolated ? n - n / 4 : n / 2))
      return false;
    transpose.resize(kept, n);
    transpose.reserve(kept);
    int k = 0;
    for (int j = 0; j < n; ++j) {
      transpose.startVec(j);
      if (!fixed[j])
        transpose.insertBack(k++, j) = 1;
    }
    transpose.finalize();
    for (const auto &step : steps)
      drop[step.row] = true;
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

// A diagonal cost stays diagonal when each original coordinate depends
// on at most one free variable. Translate the bounds through x = c + T y,
// then minimize each scalar quadratic on its own interval.
bool solveBox(const M &P, const V &q, const M &A, const V &b,
              const std::vector<bool> &inequality, const DefaultSettings<> &opt,
              V &x, V &s, V &z) {
  const M rows = A.transpose();
  std::vector<bool> drop(b.size());
  for (int i = 0; i < b.size(); ++i)
    if (rows.innerVector(i).nonZeros() > (inequality[i] ? 1 : 2))
      return false;
  Projection projection;
  if (!projection.build(rows, b, inequality, drop, true) ||
      !projection.offset.allFinite())
    return false;
  const auto &t = projection.transpose;
  const auto &c = projection.offset;
  // Every remaining row must be an interval bound or a satisfied
  // constant. Even a small contradiction on a fixed coordinate needs
  // the full solver's infeasibility check.
  for (int i = 0; i < b.size(); ++i) {
    if (!inequality[i]) {
      if (!drop[i])
        return false;
      continue;
    }
    M::InnerIterator a(rows, i);
    if (!a ? b[i] < 0
           : !t.innerVector(a.row()).nonZeros() && a.value() * c[a.row()] > b[i])
      return false;
  }
  struct Bound {
    double value, scale = 0;
    int row = -1;
  };
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<Bound> lower(t.rows(), {-inf}), upper(t.rows(), {inf});
  V curvature = V::Zero(t.rows());
  for (int j = 0; j < q.size(); ++j) {
    M::InnerIterator p(P, j), w(t, j);
    if (p && (p.row() != j || p.value() < 0 || P.innerVector(j).nonZeros() > 1))
      return false;
    if (!w)
      continue;
    const int k = w.row();
    if (p && p.value()) {
      const double h = p.value() * w.value() * w.value();
      if (!std::isnormal(h))
        return false;
      curvature[k] += h;
    }
    for (M::InnerIterator a(A, j); a; ++a) {
      const int i = a.row();
      if (drop[i])
        continue;
      const double scale = a.value() * w.value();
      if (!std::isnormal(scale))
        return false;
      const double bound = (b[i] - a.value() * c[j]) / scale;
      if (!std::isfinite(bound))
        return false;
      if (scale > 0 && bound < upper[k].value)
        upper[k] = {bound, scale, i};
      if (scale < 0 && bound > lower[k].value)
        lower[k] = {bound, scale, i};
    }
  }
  const V shift = P * c;
  const V cost = t * (q + shift);
  // Estimate the error in each projected linear coefficient.
  const V magnitude = t.cwiseAbs() * (q.cwiseAbs() + shift.cwiseAbs());
  const double roundoff =
      (q.size() + 2.) * std::numeric_limits<double>::epsilon();
  double loss = 0;
  if (!curvature.allFinite() || !cost.allFinite() || !magnitude.allFinite())
    return false;
  V y(t.rows());
  z.setZero();
  for (int k = 0; k < t.rows(); ++k) {
    const auto &lo = lower[k], &hi = upper[k];
    if (lo.value > hi.value)
      return false;
    const double h = curvature[k], g = cost[k];
    if (!h && g)
      y[k] = g > 0 ? lo.value : hi.value;
    else
      y[k] = std::clamp(h ? -g / h : 0., lo.value, hi.value);
    if (!std::isfinite(y[k]))
      return false;
    const double gradient = h * y[k] + g;
    // A perturbation d of the slope costs at most |d| times the interval
    // width, or d^2/(2h) by strong convexity. A bound with multiplier
    // larger than the perturbation remains optimal.
    const double error = roundoff * magnitude[k];
    if (error && std::abs(gradient) <= error) {
      double range = hi.value - lo.value;
      if (h)
        range = std::min(range, .5 * error / h);
      loss += error * range;
    }
    const auto &active = gradient > 0 ? lo : hi;
    if (gradient && y[k] == active.value)
      z[active.row] = -gradient / active.scale;
  }
  x = c + t.transpose() * y;
  // Rounding the recovered coordinate can move a short equation
  // several ulps of b. Compare the changes actually representable
  // at each endpoint before reconstructing the multipliers.
  const double ulps = 8 * std::numeric_limits<double>::epsilon();
  if (opt.iterative_refinement_enable && opt.iterative_refinement_max_iter)
    for (int i = 0; i < b.size(); ++i) {
      if (std::abs(b[i]) * ulps <= opt.tol_feas)
        continue;
      detail::CompensatedDot residual{b[i]};
      for (M::InnerIterator a(rows, i); a; ++a)
        residual.add(-a.value(), x[a.row()]);
      if (inequality[i])
        residual.add(-1., std::max(0., residual.value()));
      const double r = residual.value();
      if (std::abs(r) <= opt.tol_feas)
        continue;
      double best = std::abs(r), proposal = 0.;
      int column = -1;
      for (M::InnerIterator a(rows, i); a; ++a) {
        const double current = x[a.row()];
        if (!a.value())
          continue;
        const double next = current + r / a.value(), delta = next - current;
        const double error = std::abs(std::fma(-a.value(), delta, r));
        if (error < best &&
            std::abs(delta) <= ulps * std::max(1., std::abs(current))) {
          best = error;
          proposal = next;
          column = a.row();
        }
      }
      if (column >= 0)
        x[column] = proposal;
    }
  const V px = P * x;
  V gradient = px + q + A.transpose() * z;
  projection.recoverDual(gradient, z);
  s = b - A * x;
  // Decompose the duality gap as x'(Px + q + A'z) + z'(b - Ax).
  // Cancellation across coordinates must not hide large local errors.
  const V atz = A.transpose() * z;
  gradient = px + q + atz;
  const double quad = .5 * x.dot(px);
  const double scale = std::max(1., std::abs(quad + q.dot(x)));
  // Leave room for summation errors when the objective nearly cancels.
  loss += (roundoff + b.size() * std::numeric_limits<double>::epsilon()) *
          (quad + x.cwiseAbs().dot(q.cwiseAbs()) +
           z.cwiseAbs().dot(b.cwiseAbs()));
  const double gap = x.cwiseAbs().dot(gradient.cwiseAbs()) +
                     z.cwiseAbs().dot(s.cwiseAbs());
  if (!(gap + loss <= std::max(opt.tol_gap_abs, opt.tol_gap_rel * scale)))
    return false;
  for (int j = 0; j < q.size(); ++j) {
    const double limit =
        opt.tol_feas * std::max({1., std::abs(px[j]), std::abs(q[j]),
                                 std::abs(atz[j])});
    if (std::abs(gradient[j]) <= limit)
      continue;
    // Large, opposing bound and equality multipliers can cancel in
    // A'z. Allow roundoff in this dot product. The restored solution
    // still has to pass the componentwise and global KKT checks.
    double magnitude = 0;
    for (M::InnerIterator a(A, j); a; ++a)
      magnitude += std::abs(a.value() * z[a.row()]);
    if (std::abs(gradient[j]) > limit + roundoff * magnitude)
      return false;
  }
  for (int i = 0; i < b.size(); ++i) {
    if ((inequality[i] ? -s[i] : std::abs(s[i])) > opt.tol_feas)
      return false;
    s[i] = inequality[i] ? std::max(0., s[i]) : 0;
  }
  return true;
}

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

// A convex sequence has nondecreasing first differences. If d[j] <=
// d[j+1], an upper bound on the latter also bounds the former. Lower
// bounds propagate in the opposite direction. Both chains are acyclic.
bool removeSlopeBounds(const M &rows, const V &b, std::vector<bool> &drop) {
  struct Edge {
    int upper = -1, lower = -1;
    bool convex = false;
  };
  std::vector<Edge> edges(rows.rows());
  const auto *col = rows.outerIndexPtr(), *r = rows.innerIndexPtr();
  const auto *v = rows.valuePtr();
  for (int i = 0; i < rows.cols(); ++i) {
    const int p = col[i], count = col[i + 1] - p;
    if ((count != 2 && count != 3) || r[p + 1] != r[p] + 1)
      continue;
    auto &edge = edges[r[p]];
    if (count == 2 && v[p] != 0 && v[p] == -v[p + 1])
      (v[p] < 0 ? edge.upper : edge.lower) = i;
    else if (count == 3 && b[i] == 0 && r[p + 2] == r[p] + 2 && v[p] < 0 &&
             v[p + 2] == v[p] && v[p + 1] == -2 * v[p])
      edge.convex = true;
  }
  int removed = 0;
  auto imply = [&](int witness, int target) {
    if (witness >= 0 && target >= 0 && b[witness] <= b[target] &&
        v[col[witness]] == v[col[target]]) {
      drop[target] = true;
      ++removed;
    }
  };
  for (int j = 0; j + 2 < rows.rows(); ++j)
    if (edges[j].convex) {
      imply(edges[j + 1].upper, edges[j].upper);
      imply(edges[j].lower, edges[j + 1].lower);
    }
  return removed >= rows.rows() / 8;
}

// If the retained constraints are exactly the two endpoint slope
// bounds and the intervening second differences, stationarity can be
// integrated twice. The first prefix sum gives forces on the edges.
// The second determines their multipliers up to a common offset after
// row scaling. Choose the smallest offset keeping every multiplier
// nonnegative. Translation is free, so subtract the mean gradient to
// avoid concentrating its rounding error on the last variable.
bool slopeDual(const M &rows, const V &b, const std::vector<bool> &drop,
               const V &gradient, V &dual) {
  const int n = rows.rows();
  std::vector<int> index(n, -1);
  V scale(n);
  for (int i = 0; i < rows.cols(); ++i) {
    if (drop[i])
      continue;
    const int first = rows.outerIndexPtr()[i];
    const int size = rows.outerIndexPtr()[i + 1] - first;
    if (size != 2 && size != 3)
      return false;
    const int *j = rows.innerIndexPtr() + first;
    const double *v = rows.valuePtr() + first;
    if (j[1] != j[0] + 1 || !v[0])
      return false;
    int k;
    if (size == 3 && j[2] == j[0] + 2 && v[0] < 0 && v[2] == v[0] &&
        v[1] == -2 * v[0] && b[i] == 0)
      k = j[1];
    else if (size == 2 && v[0] == -v[1] &&
             (v[0] > 0 ? j[0] == 0 : j[1] == n - 1))
      k = v[0] > 0 ? 0 : n - 1;
    else
      return false;
    if (index[k] >= 0)
      return false;
    index[k] = i;
    scale[k] = std::abs(v[0]);
  }
  if (std::find(index.begin(), index.end(), -1) != index.end())
    return false;
  detail::CompensatedDot sum, edge, integral;
  for (double value : gradient)
    sum.add(1., value);
  const double mean = sum.value() / n;
  V force = V::Zero(n);
  for (int j = 0; j + 1 < n; ++j) {
    edge.add(1., gradient[j]);
    edge.add(-1., mean);
    integral.add(1., edge.value());
    force[j + 1] = integral.value();
  }
  const double base = force.minCoeff();
  dual.setZero(b.size());
  for (int j = 0; j < n; ++j)
    dual[index[j]] = (force[j] - base) / scale[j];
  return dual.allFinite();
}

// Given nonnegative variables and a positive row a'x = b, each term
// satisfies a_j x_j <= b. A looser singleton upper bound is redundant.
bool removeLooseBounds(const M &rows, const V &b,
                       const std::vector<bool> &inequality,
                       std::vector<bool> &drop) {
  std::vector<bool> nonnegative(rows.rows(), false);
  for (int i = 0; i < rows.cols(); ++i) {
    if (!inequality[i] || b[i] > 0)
      continue;
    M::InnerIterator it(rows, i);
    if (it && it.value() < 0) {
      const int j = it.row();
      if (!(++it))
        nonnegative[j] = true;
    }
  }
  // A nonpositive row over nonnegative variables is redundant
  // whenever its RHS is nonnegative. Preserve the singleton bounds
  // themselves as witnesses for every such removal.
  int removed = 0;
  for (int i = 0; i < rows.cols(); ++i) {
    if (!inequality[i] || b[i] < 0 || rows.innerVector(i).nonZeros() < 2)
      continue;
    M::InnerIterator it(rows, i);
    for (; it; ++it)
      if (it.value() > 0 || !nonnegative[it.row()])
        break;
    if (!it) {
      drop[i] = true;
      ++removed;
    }
  }
  V upper = V::Constant(rows.rows(), std::numeric_limits<double>::infinity());
  for (int i = 0; i < rows.cols(); ++i) {
    if (inequality[i] || b[i] <= 0)
      continue;
    M::InnerIterator check(rows, i);
    for (; check; ++check)
      if (check.value() <= 0 || !nonnegative[check.row()])
        break;
    if (check)
      continue;
    for (M::InnerIterator it(rows, i); it; ++it) {
      double &u = upper[it.row()];
      u = std::min(u, b[i] / it.value());
    }
  }
  for (int i = 0; i < rows.cols(); ++i) {
    if (!inequality[i] || b[i] <= 0)
      continue;
    M::InnerIterator it(rows, i);
    if (!it || it.value() <= 0)
      continue;
    const double limit = upper[it.row()], bound = b[i] / it.value();
    if (!(++it) && std::isnormal(limit) && std::isnormal(bound) &&
        bound > limit * (1 + 16 * std::numeric_limits<double>::epsilon())) {
      drop[i] = true;
      ++removed;
    }
  }
  return removed >= std::max<Eigen::Index>(1, rows.rows() / 8);
}

// Solve a small, well-conditioned equality KKT system in one elimination.
// The last column holds the right-hand side. Propagate a bound on the
// sensitivity of the solution alongside it. If the bound is too large,
// leave the problem to the rank-revealing null space solver.
template <int limit = 32>
bool compactEquality(const M &P, const V &q, const M &A, const V &b, V &point,
                     V &multiplier, size_t &entries,
                     const int *active = nullptr, int count = 0) {
  const int n = q.size(), m = active ? count : b.size(), size = n + m;
  // Square constraints only need a solve with A. For m < n the
  // curvature must have rank at least n - m for K to be invertible.
  if (size > limit || m > n || (!active && m == n) || P.nonZeros() < n - m)
    return false;

  double data[limit][limit + 1];
  for (int i = 0; i < size; ++i)
    std::fill_n(data[i], size, 0.);
  double *row[limit], bound[limit];
  for (int j = 0; j < n; ++j) {
    for (M::InnerIterator p(P, j); p; ++p)
      data[p.row()][j] = p.value();
    for (M::InnerIterator a(A, j); a; ++a) {
      const int i = active ? active[a.row()] : int(a.row());
      if (i >= 0)
        data[j][n + i] = data[n + i][j] = a.value();
    }
    data[j][size] = -q[j];
  }
  for (int i = 0; i < b.size(); ++i) {
    const int k = active ? active[i] : i;
    if (k >= 0)
      data[n + k][size] = b[i];
  }
  double norm = 0.;
  for (int i = 0; i < size; ++i) {
    row[i] = data[i];
    double sum = 0.;
    for (int j = 0; j < size; ++j)
      sum += std::abs(row[i][j]);
    norm = std::max(norm, sum);
  }
  std::fill_n(bound, size, norm);
  for (int k = 0; k < size; ++k) {
    int pivot = k;
    for (int i = k + 1; i < size; ++i)
      if (std::abs(row[i][k]) > std::abs(row[pivot][k]))
        pivot = i;
    std::swap(row[k], row[pivot]);
    std::swap(bound[k], bound[pivot]);
    const double diag = row[k][k];
    if (!std::isnormal(diag))
      return false;
    for (int i = k + 1; i < size; ++i) {
      if (!row[i][k])
        continue;
      const double scale = row[i][k] / diag;
      ++entries;
      bound[i] += std::abs(scale) * bound[k];
      for (int j = k + 1; j <= size; ++j)
        row[i][j] -= scale * row[k][j];
    }
  }

  // Taking absolute values through both triangular solves bounds
  // ||K||_inf * ||K^-1||_inf without estimating the inverse explicitly.
  const double cap = 1. / std::sqrt(std::numeric_limits<double>::epsilon());
  for (int k = size - 1; k >= 0; --k) {
    for (int j = k + 1; j < size; ++j) {
      row[k][size] -= row[k][j] * row[j][size];
      bound[k] += std::abs(row[k][j]) * bound[j];
    }
    bound[k] /= std::abs(row[k][k]);
    if (!(bound[k] <= cap))
      return false;
    row[k][size] /= row[k][k];
  }
  for (int i = 0; i < n; ++i)
    point[i] = row[i][size];
  for (int i = 0; i < b.size(); ++i) {
    const int k = active ? active[i] : i;
    multiplier[i] = k >= 0 ? row[n + k][size] : 0.;
  }
  return true;
}

struct SimpleDot {
  double sum = 0.;
  static constexpr double error = 0.;
  void add(double a, double v) { sum += a * v; }
  double value() const { return sum; }
};
} // namespace

// For small mixed QPs, first minimize over the equalities. Add the
// most violated inequality or release a row with a negative multiplier.
// Each candidate is checked against every original equation.
template <> bool DefaultSolver<double>::solve_small_active() {
  const int m = A.rows(), n = A.cols();
  if (m + n > 64 || n > 32)
    return false;
  constexpr double eps = 64 * std::numeric_limits<double>::epsilon();
  bool selected[64];
  double scale[64]{};
  for (int i = 0; i < m; ++i)
    selected[i] = !inequality[i];
  for (int j = 0; j < n; ++j)
    for (M::InnerIterator a(A, j); a; ++a)
      scale[a.row()] = std::max(scale[a.row()], std::abs(a.value()));

  auto rowTolerance = [&](int i) {
    return std::min(settings.tol_feas, eps * std::max(1., std::abs(b[i])));
  };
  for (int attempt = 0; attempt < 8; ++attempt) {
    int active[64], count = 0;
    for (int i = 0; i < m; ++i)
      active[i] = selected[i] ? count++ : -1;
    size_t entries = 0;
    const bool solved =
        n + count <= 32
            ? compactEquality(P, q, A, b, x, z, entries, active, count)
            : compactEquality<64>(P, q, A, b, x, z, entries, active, count);
    if (!solved) {
      // Linear cost on an unpenalized variable may need one bound
      // before the KKT system has full rank.
      if (attempt || count)
        return false;
      int bound = -1;
      for (int j = 0; j < n && bound < 0; ++j)
        if (P.coeff(j, j) == 0. && q[j])
          for (M::InnerIterator a(A, j); a; ++a)
            if (a.value() * q[j] < 0.) {
              bound = a.row();
              break;
            }
      if (bound < 0)
        return false;
      selected[bound] = true;
      continue;
    }
    const V ax = A * x;
    int add = -1, drop = -1;
    double worst = 0., negative = 0.;
    for (int i = 0; i < m; ++i) {
      if (!inequality[i])
        continue;
      if (selected[i]) {
        if (z[i] < 0. && (drop < 0 || z[i] * scale[i] < negative)) {
          negative = z[i] * scale[i];
          drop = i;
        }
      } else if (ax[i] > b[i] && ax[i] - b[i] > rowTolerance(i)) {
        if (!scale[i])
          return false;
        const double violation = (ax[i] - b[i]) / scale[i];
        if (add < 0 || violation > worst) {
          worst = violation;
          add = i;
        }
      }
    }
    if (drop >= 0) {
      selected[drop] = false;
      continue;
    }
    if (add >= 0) {
      if (count == n)
        return false;
      selected[add] = true;
      continue;
    }
    // When inequalities enter the basis and fix a vertex, every extra
    // tight row has a dependent normal. Leave the multiplier split
    // and factor diagnostics to the full sparse solver. The initial
    // equality solution needs no inequality multipliers.
    if (attempt && count == n) {
      for (int i = 0; i < m; ++i)
        if (!selected[i] && b[i] - ax[i] <= rowTolerance(i))
          return false;
    }
    for (int i = 0; i < m; ++i) {
      s[i] = selected[i] ? 0. : std::max(0., b[i] - ax[i]);
      if (!(std::abs(ax[i] + s[i] - b[i]) <= rowTolerance(i)))
        return false;
    }
    auto info = stats;
    info.status = SolverStatus::Solved;
    info.linsolver.name = "lu";
    info.linsolver.nnzA = P.nonZeros();
    info.linsolver.nnzL = entries;
    for (int k = 0; k < A.nonZeros(); ++k)
      if (selected[A.innerIndexPtr()[k]])
        info.linsolver.nnzA += 2;
    return accept_reduced(info, P * x, ax, Reduction::ActiveSet);
  }
  return false;
}

// Nearly dependent equations can admit a large solution even when the
// embedding appears to have found a separating ray. For small equality
// problems find a feasible basis, then minimize over its null space.
template <> bool DefaultSolver<double>::solve_small_equalities() {
  using D = Eigen::MatrixXd;
  const int m = A.rows(), n = A.cols();
  size_t entries = 0;
  if (compactEquality(P, q, A, b, x, z, entries)) {
    const V px = P * x, ax = A * x;
    s.setZero();
    auto info = stats;
    info.status = SolverStatus::Solved;
    info.linsolver.name = "lu";
    info.linsolver.nnzA = P.nonZeros() + 2 * A.nonZeros();
    info.linsolver.nnzL = entries;
    // Only take the shortcut when both unscaled residuals are close to
    // roundoff. Large coefficients may need the scaled basis below.
    const double tol = std::min(settings.tol_feas,
                                64 * std::numeric_limits<double>::epsilon());
    if ((ax - b).stableNorm() <= tol &&
        (px + q + A.transpose() * z).stableNorm() <= tol &&
        accept_reduced(info, px, ax))
      return true;
  }
  int rank = m;
  Eigen::VectorXi rows = Eigen::VectorXi::LinSpaced(m, 0, m - 1);
  D equations(A);
  V values = b;
  // Expose fixed variables before forming the null space. Otherwise a
  // roundoff-sized component of a basis vector can become significant
  // when divided by a tiny column scale. Undo the same row operations
  // in reverse order when restoring multipliers.
  std::vector<std::pair<int, int>> differences;
  for (int i = 1; i < m; ++i) {
    for (int j = 0; j < i; ++j) {
      if ((equations.row(i).array() != equations.row(j).array()).count() != 1)
        continue;
      equations.row(i) -= equations.row(j);
      values[i] -= values[j];
      differences.emplace_back(i, j);
      break;
    }
  }
  if (!equations.allFinite() || !values.allFinite())
    return false;
  D basis = equations;
  V columnScale = V::Ones(n);
  Eigen::VectorXi order = Eigen::VectorXi::LinSpaced(n, 0, n - 1);
  if (m < n) {
    // Normalize before selecting columns so a tiny independent column
    // can still enter the basis. Factor the basis in original column order.
    for (int j = 0; j < n; ++j) {
      double largest = basis.col(j).cwiseAbs().maxCoeff();
      if (largest > 0) {
        columnScale[j] = largest;
        basis.col(j) /= largest;
      }
    }
    Eigen::FullPivLU<D> select(basis);
    rank = select.rank();
    if (!rank)
      return false;
    order = select.permutationQ().indices();
    rows = (select.permutationP() * rows).eval();
    std::sort(rows.data(), rows.data() + rank);
    std::sort(order.data(), order.data() + rank);
    basis = basis(rows.head(rank), order.head(rank)).eval();
  }
  Eigen::PartialPivLU<D> lu(basis);
  if (!(lu.matrixLU().diagonal().cwiseAbs().minCoeff() > 0))
    return false;
  const int free = n - rank;
  const auto basic = order.head(rank);
  const auto active = rows.head(rank);
  V point = V::Zero(n);
  point(basic) = lu.solve(values(active)).cwiseQuotient(columnScale(basic));
  if (free) {
    // x = point + N y, where A N = 0. The reduced Hessian can
    // also be singular. Verify stationarity before accepting its solution.
    D kernel = D::Zero(n, free);
    const auto rest = order.tail(free);
    kernel(rest, Eigen::all).setIdentity();
    const D rhs = -(equations * kernel);
    kernel(basic, Eigen::all) = lu.solve(rhs(active, Eigen::all)).eval();
    for (int i = 0; i < rank; ++i)
      kernel.row(basic[i]) /= columnScale[basic[i]];
    const D h = kernel.transpose() * (P * kernel);
    if (!kernel.allFinite() || !h.allFinite() || !point.allFinite())
      return false;
    Eigen::FullPivLU<D> reduced(h);
    const V gradient = kernel.transpose() * (P * point + q);
    const V y = reduced.solve(-gradient);
    if (!y.allFinite() ||
        (h * y + gradient).stableNorm() >
            settings.tol_feas * std::max(1., gradient.stableNorm()))
      return false;
    point.noalias() += kernel * y;
  }
  const V px = P * point;
  const V rhs = -(px + q).cwiseQuotient(columnScale);
  V multiplier = V::Zero(m);
  multiplier(active) = lu.transpose().solve(rhs(basic)).eval();
  for (auto it = differences.rbegin(); it != differences.rend(); ++it)
    multiplier[it->second] -= multiplier[it->first];
  const V atz = A.transpose() * multiplier;
  const double nb = b.lpNorm<Eigen::Infinity>(),
               nq = q.lpNorm<Eigen::Infinity>();
  const double primal = (A * point - b).stableNorm();
  const double dual = (px + q + atz).stableNorm();
  const double nx = point.stableNorm(), nz = multiplier.stableNorm();
  // Include the magnitudes of individual products in the backward error.
  // Entries of A' z can nearly cancel when the two rows are almost parallel.
  const double npx = px.stableNorm();
  const double products =
      (A.cwiseAbs().transpose() * multiplier.cwiseAbs()).eval().stableNorm();
  const double quad = .5 * point.dot(px);
  const double cost = quad + q.dot(point), bound = -quad - b.dot(multiplier);
  const double gap = std::abs(cost - bound);
  const double scale = std::max(1., std::min(std::abs(cost), std::abs(bound)));
  if (!std::isfinite(nx + nz + npx + products + primal + dual + gap) ||
      primal > settings.tol_feas * std::max(1., nb) ||
      dual > settings.tol_feas * std::max({1., nq, npx, products}) ||
      dual > settings.tol_feas * std::max(1., nq + nx + nz) ||
      gap > std::max(settings.tol_gap_abs, settings.tol_gap_rel * scale))
    return false;

  x = point;
  z = multiplier;
  s.setZero();
  stats.status = SolverStatus::Solved;
  stats.cost_primal = cost;
  stats.cost_dual = bound;
  stats.gap_abs = gap;
  stats.gap_rel = gap / scale;
  stats.res_primal = primal / std::max(1., nb + nx);
  stats.res_dual = dual / std::max(1., nq + nx + nz);
  stats.linsolver.name = "lu";
  stats.linsolver.nnzA = A.nonZeros();
  for (int j = 0; j < rank; ++j)
    stats.linsolver.nnzL +=
        (lu.matrixLU().col(j).tail(rank - j - 1).array() != 0).count();
  return true;
}

// A failed presolve still consumes part of the original solve budget.
template <>
bool DefaultSolver<double>::run_reduced(DefaultSolver &sub, double elapsed) {
  if (stats.iterations >= settings.max_iter)
    return false;
  sub.settings.presolve_enable = false;
  sub.settings.max_iter = settings.max_iter - stats.iterations;
  sub.settings.time_limit = settings.time_limit - elapsed;
  if (sub.settings.time_limit <= 0)
    return false;
  // Substitutions can round two coincident bounds in opposite directions.
  // Test exact contradictions only on the original rows. The caller also
  // validates the reconstructed solution against those rows.
  sub.solve_impl(false);
  stats.iterations += sub.stats.iterations;
  sub.stats.iterations = stats.iterations;
  return sub.stats.status == SolverStatus::Solved;
}

// An explicit slack has zero cost and curvature and occurs only in
// a'x + c*t = b and -d*t <= 0, with c,d > 0. Keep just a'x <= b.
// Several slacks in one equation all share its one reduced multiplier.
template <> bool DefaultSolver<double>::solve_slacks(double alreadyElapsed) {
  const auto start = std::chrono::steady_clock::now();
  const int n = q.size(), m = b.size();
  struct Slack {
    int col, eq, bound;
    double c, d;
  };
  std::vector<Slack> slacks;
  const auto *col = A.outerIndexPtr(), *row = A.innerIndexPtr();
  const auto *v = A.valuePtr();
  for (int j = 0; j < n; ++j) {
    if (q[j] || col[j + 1] - col[j] != 2 ||
        P.outerIndexPtr()[j + 1] != P.outerIndexPtr()[j])
      continue;
    int a = col[j], k = a + 1;
    if (inequality[row[a]])
      std::swap(a, k);
    if (!inequality[row[a]] && inequality[row[k]] && !b[row[k]] &&
        v[a] > 0 && v[k] < 0)
      slacks.push_back({j, row[a], row[k], v[a], -v[k]});
  }
  if (int(slacks.size()) < n / 8)
    return false;
  std::vector<int> counts(m), index(m), columns(n);
  for (int k = 0; k < A.nonZeros(); ++k)
    ++counts[row[k]];
  slacks.erase(std::remove_if(slacks.begin(), slacks.end(),
                              [&](auto &t) { return counts[t.bound] != 1; }),
               slacks.end());
  const int removed = int(slacks.size());
  if (removed < n / 8 || removed == n)
    return false;
  std::fill(counts.begin(), counts.end(), 0);
  for (const auto &t : slacks) {
    ++counts[t.eq];
    index[t.bound] = -1;
    columns[t.col] = -1;
  }
  std::vector<SupportedConeT<>> cones;
  V rhs(m - removed), cost(n - removed);
  int k = 0;
  for (int i = 0; i < m; ++i) {
    if (index[i] < 0)
      continue;
    const bool linear = inequality[i] || counts[i];
    if (cones.empty() || (cones.back().kind == ConeKind::Nonnegative) != linear)
      cones.emplace_back(linear ? SupportedConeT<>(NonnegativeConeT<>(0))
                                : SupportedConeT<>(ZeroConeT<>(0)));
    ++cones.back().dim;
    index[i] = k;
    rhs[k++] = b[i];
  }
  k = 0;
  M compact(rhs.size(), cost.size()), hessian(cost.size(), cost.size());
  compact.reserve(A.nonZeros() - 2 * removed);
  hessian.reserve(P.nonZeros());
  for (int &j : columns)
    if (j >= 0)
      j = k++;
  for (int j = 0; j < n; ++j) {
    const int dest = columns[j];
    if (dest < 0)
      continue;
    cost[dest] = q[j];
    compact.startVec(dest);
    hessian.startVec(dest);
    for (M::InnerIterator it(A, j); it; ++it)
      compact.insertBack(index[it.row()], dest) = it.value();
    for (M::InnerIterator it(P, j); it; ++it)
      hessian.insertBack(columns[it.row()], dest) = it.value();
  }
  compact.finalize();
  hessian.finalize();
  DefaultSolver<> sub(hessian, cost, compact, rhs, cones, settings,
                      infinity_limit);
  const std::chrono::duration<double> setup =
      std::chrono::steady_clock::now() - start;
  if (!run_reduced(sub, alreadyElapsed + setup.count()))
    return false;
  for (int j = 0; j < n; ++j)
    if (columns[j] >= 0)
      x[j] = sub.x[columns[j]];
  for (int i = 0; i < m; ++i) {
    if (index[i] < 0)
      continue;
    z[i] = sub.z[index[i]];
    s[i] = counts[i] ? 0 : sub.s[index[i]];
  }
  // Split the available slack equally in equation units. Recover the
  // bound multipliers by stationarity in each eliminated coordinate.
  for (const auto &t : slacks) {
    x[t.col] = sub.s[index[t.eq]] / counts[t.eq] / t.c;
    s[t.bound] = t.d * x[t.col];
    z[t.bound] = t.c * z[t.eq] / t.d;
  }
  for (int i = 0; i < m; ++i)
    if (inequality[i] && (s[i] < 0 || z[i] < 0))
      return false;
  return accept_reduced(sub.stats, P * x, A * x);
}

template <> bool DefaultSolver<double>::solve_reduced(double alreadyElapsed) {
  const auto start = std::chrono::steady_clock::now();
  const int m = b.size();
  int candidates = 0, upper = 0, lower = 0, positive = 0, zero = 0;
  for (int i = 0; i < m; ++i) {
    if (inequality[i]) {
      zero += b[i] == 0;
      if (b[i] > 0)
        ++upper;
      else
        ++lower;
    } else {
      candidates += b[i] == 0;
      positive += b[i] > 0;
    }
  }
  const int n = q.size();
  // Loose bounds can overwhelm weak curvature even after equilibration.
  // Try the separable solution only for sparse mixed systems with large RHS.
  const int equalities = m - upper - lower;
  if (equalities && upper + lower && P.nonZeros() <= n &&
      A.nonZeros() <= int64_t(m) + equalities &&
      b.lpNorm<Eigen::Infinity>() > std::sqrt(settings.equilibrate_max_scaling) &&
      solveBox(P, q, A, b, inequality, settings, x, s, z)) {
    auto info = stats;
    info.status = SolverStatus::Solved;
    info.linsolver.name = "diagonal";
    info.linsolver.nnzA = size_t(P.nonZeros()) + A.nonZeros();
    if (accept_reduced(info, P * x, A * x))
      return true;
  }
  // For min ||r||^2/2 subject to B u + r = b, use pivoted QR on B
  // directly. Bound the dense work and fall back to the full KKT solve
  // if the design is rank deficient or the original residuals fail.
  const int free = n - m;
  if (!upper && !lower && n > 64 && n <= 256 && free > 0 && free <= m &&
      P.nonZeros() == m && q.isZero(0) && alreadyElapsed < settings.time_limit) {
    for (int i = 0; i < m; ++i) {
      const int j = free + i;
      M::InnerIterator a(A, j), p(P, j);
      if (!a || a.row() != i || a.value() != 1 || ++a ||
          !p || p.row() != j || p.value() != 1)
        return false;
    }
    const Eigen::MatrixXd design(A.leftCols(free));
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(design);
    qr.setThreshold(std::sqrt(std::numeric_limits<double>::epsilon()));
    if (qr.rank() != free)
      return false;
    x.head(free) = qr.solve(b);
    x.tail(m).noalias() = b - design * x.head(free);
    z = -x.tail(m);
    s.setZero();
    auto info = stats;
    info.status = SolverStatus::Solved;
    info.linsolver.name = "qr";
    info.linsolver.nnzA = A.nonZeros();
    for (int j = 0; j < free; ++j)
      info.linsolver.nnzL +=
          (qr.matrixR().col(j).head(j).array() != 0).count();
    return accept_reduced(info, P * x, A * x);
  }
  // Require a substantial reduction to offset the second setup. Check
  // signs for problems with many zero bounds and relatively dense rows.
  const int minimum = std::max(1, n / 8);
  const bool signs = m >= 64 && zero >= m / 2 && A.nonZeros() / m >= 4;
  if (n < 64 && !signs)
    return false;
  if (n >= 64 && lower >= minimum && upper + lower < m) {
    const std::chrono::duration<double> setup =
        std::chrono::steady_clock::now() - start;
    if (solve_slacks(alreadyElapsed + setup.count()))
      return true;
  }
  const bool isolated = !signs && n >= 64 && upper >= minimum &&
                        zero >= n / 2 && P.nonZeros() >= n / 2 && m / 2 < n;
  const bool monotone = (signs || isolated) && upper + lower == m && m / 2 <= n;
  // Keep the existing loose-bound pass when both lower and upper
  // bounds are abundant and few homogeneous equations are available.
  const bool translated = equalities >= minimum &&
                          equalities - candidates >= n / 16 &&
                          (upper < minimum || lower < minimum);
  const bool slopes = !monotone && n >= 64 && equalities == 0 &&
                      upper >= minimum && zero >= minimum &&
                      A.nonZeros() / m <= 3;
  bool linked =
      monotone || (n >= 64 && (candidates >= minimum || translated));
  if (!(upper + lower) || (!linked && !slopes && !(signs && m / 2 > n) &&
                           (!positive || upper < minimum || lower < minimum)))
    return false;

  std::vector<bool> drop(m, false);
  Projection projection;
  const auto &t = projection.transpose;
  M reducedRows = A.transpose(), hessian;
  V linear, shifted;
  bool box = false;
  // Keep the loose-bound pass on boxes. For general inequalities, a
  // substantial number of short equations can make the affine projection
  // worthwhile even with many positive and negative bounds.
  if (!linked && n >= 64 && equalities - candidates >= minimum) {
    int shortRows = 0;
    bool general = false;
    for (int i = 0; i < m; ++i) {
      const auto count = reducedRows.innerVector(i).nonZeros();
      if (inequality[i])
        general |= count > 1;
      else if (b[i] != 0 && count <= 2)
        ++shortRows;
    }
    linked = general && shortRows >= minimum;
  }
  if (linked) {
    const bool built =
        monotone
            ? projection.fixMonotone(P, q, A, reducedRows, b, drop, isolated)
            : projection.build(reducedRows, b, inequality, drop);
    if (!built)
      return false;
  } else if (slopes) {
    if (!removeSlopeBounds(reducedRows, b, drop))
      return false;
  } else {
    if (!removeLooseBounds(reducedRows, b, inequality, drop))
      return false;
    // At most two entries in each row of T, so the Hessian product
    // can have up to four entries per original nonzero.
    // On small boxes the extra sparse products exceed the saving.
    if (n >= 128 && positive >= minimum &&
        P.nonZeros() <= std::numeric_limits<int>::max() / 4 &&
        A.nonZeros() <= std::numeric_limits<int>::max() / 2)
      box = projection.affineBox(reducedRows, b, inequality, drop);
  }
  const bool project = linked || box;
  if (project) {
    reducedRows = t * reducedRows;
    if (!reducedRows.coeffs().allFinite())
      return false;
    reducedRows.prune(0.);
    if (projection.offset.size()) {
      // x = offset + T y. The gradient at the offset supplies the
      // reduced linear cost. Restoring x recovers the constant term.
      if (!projection.offset.allFinite())
        return false;
      shifted = b - A * projection.offset;
      if (!shifted.allFinite() || shifted.maxCoeff() > infinity_limit)
        return false;
      linear = t * (q + P * projection.offset);
    } else
      linear = t * q;
    if (!removeRedundant(reducedRows, shifted.size() ? shifted : b,
                         inequality, drop))
      return false;
    hessian = t * P * t.transpose();
    if (!linear.allFinite() || !hessian.coeffs().allFinite())
      return false;
  }

  const int kept = int(std::count(drop.begin(), drop.end(), false));
  V rhs(kept);
  M compact(reducedRows.rows(), kept);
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
      rhs[k++] = shifted.size() ? shifted[i] : b[i];
    }
  }
  compact.finalize();
  DefaultSolver<> sub(project ? hessian : P, project ? linear : q,
                      compact.transpose(), rhs, cones, settings,
                      infinity_limit);
  // Leave margin for the objective offset and for reconstruction of
  // omitted bounds. Still validate the result in original coordinates.
  if (shifted.size() && !monotone)
    sub.settings.tol_gap_rel /= 16;
  if (slopes) {
    // Implications can span an entire chain of slope differences.
    sub.settings.tol_feas /= 16;
    sub.settings.tol_gap_rel /= 256;
    sub.settings.tol_gap_abs /= 16;
  }
  const std::chrono::duration<double> setup =
      std::chrono::steady_clock::now() - start;
  if (!run_reduced(sub, alreadyElapsed + setup.count()))
    return false;
  if (project) {
    x = t.transpose() * sub.x;
    if (shifted.size())
      x += projection.offset;
  } else
    x = sub.x;
  z.setZero();
  s.setZero();
  const V px = P * x;
  const V ax = A * x;
  k = 0;
  for (i = 0; i < m; ++i) {
    if (shifted.size()) {
      const double error = ax[i] - b[i];
      if ((inequality[i] ? error : std::abs(error)) >
          settings.tol_feas * std::max(1., std::abs(b[i])))
        return false;
    }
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
  if (project) {
    V gradient = px + q + A.transpose() * z;
    projection.recoverDual(gradient, z);
    if (monotone && z.minCoeff() < 0)
      return false;
  } else if (slopes && settings.iterative_refinement_enable &&
             settings.iterative_refinement_max_iter &&
             (px + q + A.transpose() * z).lpNorm<Eigen::Infinity>() >
                 settings.tol_feas &&
             std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                           start)
                     .count() < settings.time_limit - alreadyElapsed) {
    V candidate;
    if (slopeDual(reducedRows, b, drop, px + q, candidate) &&
        (px + q + A.transpose() * candidate).lpNorm<Eigen::Infinity>() <=
            settings.tol_feas) {
      z.swap(candidate);
      if (accept_reduced(sub.stats, px, ax, Reduction::Refinement))
        return true;
      z.swap(candidate);
    }
  }

  return accept_reduced(sub.stats, px, ax);
}

// A global residual can be small because of large entries in unrelated
// rows or columns. Test backward errors in the original coordinates. Use
// cheap lower bounds on the denominators before computing absolute products.
template <>
bool DefaultSolver<double>::check_qp_solution(const V &px, const V &ax,
                                              const V &atz, double tau,
                                              double costScale) {
  const double tol = settings.tol_feas;
  V rowScale, corrected, product;
  for (int i = 0; i < A.rows(); ++i) {
    // Check Ax + s = b, including the slack returned to the caller.
    const double error = std::abs(ax[i] - b[i]);
    if (error <= tol * std::max(1., std::abs(b[i])))
      continue;
    if (!rowScale.size())
      rowScale = A.cwiseAbs() * x.cwiseAbs() + b.cwiseAbs();
    const double limit = tol * std::max(1., rowScale[i]);
    if (error <= limit)
      continue;
    if (!inequality[i] || !tau || termination_callback || settings.verbose)
      return false;
    if (!corrected.size()) {
      product = A * x;
      corrected = s;
    }
    const double value = b[i] - product[i];
    if (value < -limit)
      return false;
    corrected[i] = std::max(0., value);
  }
  // Update the diagnostics only after both candidate vectors pass.
  auto commitSlack = [&](const V &multipliers, double scale) {
    if (!corrected.size())
      return true;
    product += corrected;
    const double nx = x.norm(), ns = corrected.norm(), nax = product.norm();
    const double nb = b.lpNorm<Eigen::Infinity>();
    const double primal = (product - b).norm();
    const double residual = primal / std::max(1., nb + nx + ns);
    const double ray = std::max(px.norm() * tau * costScale / std::max(1., nx * tau),
                                nax * tau / std::max(1., (nx + ns) * tau));
    if (!std::isfinite(residual + ns + nax + ray) ||
        primal > tol * std::max(1., nb + nax + ns) || residual > stats.res_primal ||
        !(corrected.dot(multipliers) <=
          std::max(settings.tol_gap_abs, settings.tol_gap_rel * scale)))
      return false;
    s.swap(corrected);
    stats.res_primal = residual;
    stats.res_dual_inf = ray;
    return true;
  };
  auto accurate = [&](int j, double v, const V &multipliers) {
    const double error = std::abs(px[j] + q[j] + v);
    const double scale = std::abs(px[j]) + std::abs(q[j]) + std::abs(v);
    if (error <= tol * std::max(1., scale))
      return true;
    double sum = std::abs(q[j]);
    for (M::InnerIterator p(P, j); p; ++p)
      sum += std::abs(p.value() * x[p.row()]);
    for (M::InnerIterator a(A, j); a; ++a)
      sum += std::abs(a.value() * multipliers[a.row()]);
    return error <= tol * std::max(1., sum);
  };
  // Each singleton bound changes exactly one gradient component.
  // Minimize the combined changes to the dual cost and complementarity.
  // If a column cannot be repaired, keep iterating.
  V candidate;
  std::vector<int> counts;
  for (int j = 0; j < A.cols(); ++j) {
    if (accurate(j, atz[j], z))
      continue;
    // Restored points (tau == 0) and observed iterates are read-only.
    if (!tau || termination_callback || settings.verbose)
      return false;
    if (!candidate.size()) {
      counts.resize(A.rows());
      for (int k = 0; k < A.nonZeros(); ++k)
        ++counts[A.innerIndexPtr()[k]];
      candidate = z;
    }
    const double error = px[j] + q[j] + atz[j];
    int best = -1;
    double change = std::numeric_limits<double>::infinity(), delta = 0;
    for (M::InnerIterator a(A, j); a; ++a) {
      const int i = a.row();
      if (counts[i] != 1 || !inequality[i] || a.value() == 0)
        continue;
      const double decrement = error / a.value();
      const double impact = std::abs(decrement) * (std::abs(b[i]) + s[i]);
      if (decrement <= z[i] && impact < change) {
        best = i;
        change = impact;
        delta = decrement;
      }
    }
    if (best < 0)
      return false;
    candidate[best] -= delta;
  }
  if (!candidate.size())
    return commitSlack(z, std::max(1., std::min(std::abs(stats.cost_primal),
                                               std::abs(stats.cost_dual))));

  // Check the rounded update in the original coordinates before committing.
  const V updated = A.transpose() * candidate;
  for (int j = 0; j < A.cols(); ++j)
    if (!accurate(j, updated[j], candidate))
      return false;
  const double nz = candidate.norm(), natz = updated.norm();
  const double nq = q.lpNorm<Eigen::Infinity>();
  const double dual = (px + q + updated).norm();
  const double residual = dual / std::max(1., nq + x.norm() + nz);
  const double cost = -.5 * x.dot(px) - b.dot(candidate);
  const double gap = std::abs(stats.cost_primal - cost);
  const double scale =
      std::max(1., std::min(std::abs(stats.cost_primal), std::abs(cost)));
  const double relative = gap / scale;
  const double complementarity = s.dot(candidate);
  const double ray = natz * tau / std::max(1., nz * tau);
  if (!std::isfinite(dual + nz + natz + gap + ray + complementarity) ||
      dual > tol * std::max({1., nq, px.norm(), natz}) ||
      residual >= stats.res_dual || cost < stats.cost_dual ||
      gap > stats.gap_abs || relative > stats.gap_rel ||
      complementarity >
          std::max(settings.tol_gap_abs, settings.tol_gap_rel * scale) ||
      !commitSlack(candidate, scale))
    return false;
  z.swap(candidate);
  stats.cost_dual = cost;
  stats.gap_abs = gap;
  stats.gap_rel = relative;
  stats.res_dual = residual;
  stats.res_primal_inf = ray;
  return true;
}

// Near a flat direction x'Px may lose accuracy even when the reported
// gap is small. Carry error bounds through the final cost products and
// check the equations on the original rows. Direct active-set solutions
// also have to pass the tighter roundoff tests before bypassing the IPM.
template <>
bool DefaultSolver<double>::verify_equations(const DefaultInfo<> &info,
                                             const V &px, const V &atz,
                                             bool active, bool absolute) const {
  auto verify = [&](auto cost, double margin) {
    using Dot = decltype(cost);
    double weight = 1.;
    constexpr double roundoff = 64 * std::numeric_limits<double>::epsilon();
    struct Row {
      Dot residual;
      double scale;
      double unit = 0.;
    };
    std::vector<Row> rows(b.size());
    Dot dual, stationarity, feasibility;
    for (int i = 0; i < b.size(); ++i) {
      rows[i].residual.sum = -b[i];
      rows[i].scale = std::abs(b[i]);
      dual.add(-b[i], z[i]);
    }
    for (int j = 0; j < q.size(); ++j) {
      Dot gradient;
      double size = std::abs(q[j]);
      for (M::InnerIterator p(P, j); p; ++p) {
        const double v = x[p.row()];
        gradient.add(p.value(), v);
        size += std::abs(p.value() * v);
      }
      cost.add(q[j], x[j]);
      auto quadratic = [&](double v) {
        cost.add(.5 * x[j], v);
        dual.add(-.5 * x[j], v);
      };
      quadratic(gradient.sum);
      if (!margin)
        quadratic(gradient.error);
      gradient.add(q[j], 1.);
      for (M::InnerIterator a(A, j); a; ++a) {
        const int i = a.row();
        rows[i].residual.add(a.value(), x[j]);
        rows[i].scale += std::abs(a.value() * x[j]);
        rows[i].unit = std::max(rows[i].unit, std::abs(a.value()));
        gradient.add(a.value(), z[i]);
        size += std::abs(a.value() * z[i]);
      }
      stationarity.add(gradient.value(), x[j]);
      if (margin)
        weight += size * std::abs(x[j]);
      double limit = (settings.tol_feas - margin) * std::max(1., size);
      if (active) {
        const double scale =
            std::max({1., std::abs(px[j]), std::abs(q[j]), std::abs(atz[j])});
        limit = std::min(settings.tol_feas, roundoff * scale);
        if (!(std::abs(px[j] + q[j] + atz[j]) <= limit))
          return false;
      }
      if (absolute)
        limit = settings.tol_feas;
      if (!(std::abs(gradient.value()) <= limit))
        return false;
    }
    // The gap is x' (Px + q + A'z) - z' (Ax - b). Check each term
    // separately so cancellation between the two cannot hide drift.
    // Inequality products use b - Ax as well as the stored slack
    // already checked by the caller.
    double products = 0.;
    for (int i = 0; i < b.size(); ++i) {
      feasibility.add(rows[i].residual.value(), z[i]);
      if (margin)
        weight += rows[i].scale * std::abs(z[i]);
      if (inequality[i])
        products += std::abs(rows[i].residual.value() * z[i]);
      // A tiny row can meet an absolute tolerance while still
      // excluding the reported point in the original variable units.
      // Test feasibility before adding the slack. Ignore zero rows
      // here and keep the original absolute check for them below.
      if (!conic && rows[i].unit > 0 && rows[i].unit < 1. &&
          rows[i].scale < 1.) {
        const double test = inequality[i] ? rows[i].residual.value()
                                          : std::abs(rows[i].residual.value());
        if (!(test <= (settings.tol_feas - margin) *
                          std::max(rows[i].unit, rows[i].scale)))
          return false;
      }
      rows[i].residual.add(1., s[i]);
      const double limit =
          active ? std::min(settings.tol_feas,
                            roundoff * std::max(1., std::abs(b[i])))
                 : (settings.tol_feas - margin) * std::max(1., rows[i].scale);
      if (!(std::abs(rows[i].residual.value()) <=
            (absolute ? settings.tol_feas : limit)))
        return false;
    }
    if (!std::isfinite(weight) || !std::isfinite(cost.value()) ||
        !std::isfinite(dual.value()))
      return false;
    const double budget = margin * weight;
    const double scale = std::max(
        1., std::min(std::abs(cost.value()), std::abs(dual.value())) - budget);
    const double tol =
        std::max(settings.tol_gap_abs, settings.tol_gap_rel * scale) - budget;
    if (!(std::abs((cost.sum - dual.sum) + (cost.error - dual.error)) <= tol &&
          std::abs((cost.sum - info.cost_primal) + cost.error) <= tol &&
          std::abs((dual.sum - info.cost_dual) + dual.error) <= tol))
      return false;
    // At a nonlinear cone face the stored and implied slack can differ
    // in the direction of z. Check the gap decomposition with each
    // slack, without cancellation against the stationarity error.
    const double station = std::abs(stationarity.value());
    const double rowsError = std::abs(feasibility.value());
    if (conic)
      return station + std::max(rowsError, std::abs(s.dot(z))) <= tol;
    return products <= tol && std::max(station, rowsError) <= tol;
  };

  // With ordinary sums the longest accumulation chain has at most
  // n products for a Hessian column followed by 2n additions to the
  // cost, or n + m products followed by n or m additions for a
  // weighted residual. Allow 4 eps per dimension, including rounding
  // the absolute sums themselves. Their weighted sum bounds the
  // absolute terms in both costs, the gap and the residual products.
  // Reserve that error in the acceptance tests. If the result is
  // ambiguous, repeat with compensated products and the full tolerance.
  const double margin =
      4 * std::numeric_limits<double>::epsilon() * (8. + q.size() + b.size());
  if (!active && !absolute && margin < settings.tol_feas &&
      verify(SimpleDot{}, margin))
    return true;
  return verify(detail::CompensatedDot{}, 0.);
}

template <>
bool DefaultSolver<double>::accept_reduced(const DefaultInfo<> &info,
                                           const V &px, const V &ax,
                                           Reduction mode) {
  // The reduced stopping test does not imply the original one. Validate
  // the restored KKT system and report residuals in original coordinates.
  const bool active = mode == Reduction::ActiveSet;
  const bool exact = mode == Reduction::ExactRows;
  const V atz = A.transpose() * z;
  auto result = info;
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
  const double npx = px.norm(), natz = atz.norm();
  const double nax = exact ? b.norm() : (ax + s).norm();
  const double primal = exact ? 0. : (ax + s - b).norm();
  const double dual = (px + q + atz).norm();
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
  if (std::max(primal, dual) > tol &&
      !check_qp_solution(px, exact ? b : (ax + s).eval(), atz, 0, 1))
    return false;
  if (conic) {
    // Check the lifted vectors too. Restoring a compressed tail or
    // splitting multipliers can change the cone inner products.
    // A zero residual alone does not guarantee exact agreement
    // after subtracting Ax. Compare directly before reusing the slack.
    V scratch;
    const bool same = exact || (primal == 0. && s == b - ax);
    if (!same)
      scratch = b - ax;
    const V &implied = same ? s : scratch;
    const double gap =
        std::max(settings.tol_gap_abs, settings.tol_gap_rel * scale);
    const double effect =
        same ? std::abs(complementarity)
             : std::max(std::abs(z.dot(implied)), std::abs(complementarity));
    if (!(std::abs(x.dot(px + q + atz)) + effect <= gap) ||
        !detail::ConeSystem::verify(cone_specs, s, z, implied, tol, gap))
      return false;
  } else if ((active || std::find(inequality.begin(), inequality.end(), true) !=
                            inequality.end()) &&
             !verify_equations(result, px, atz, active,
                               mode == Reduction::Refinement))
    return false;
  stats = result;
  return true;
}
} // namespace clarabel
