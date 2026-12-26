#include "asymmetric.hpp"
#include "clarabel.hpp"
#include <chrono>
#include <map>

namespace clarabel {
// For shared affine v,w the constraints (u_i,v,w) in K_exp are
// equivalent to t >= u_i and (t,v,w) in K_exp. This also holds on
// the closed face v = 0. Only combine exactly matching affine rows.
template <> bool DefaultSolver<double>::solve_envelopes(double alreadyElapsed) {
  const auto start = std::chrono::steady_clock::now();
  const int n = q.size();
  int count = 0;
  for (const auto &c : cone_specs) {
    if (c.kind == ConeKind::Exponential)
      ++count;
    else if (c.kind != ConeKind::Nonnegative && c.kind != ConeKind::Zero)
      return false;
  }
  if (count < 16)
    return false;

  const M rows = A.transpose();
  auto less = [&](int i, int j) {
    for (int k : {1, 2}) {
      if (b[i + k] != b[j + k])
        return b[i + k] < b[j + k];
      M::InnerIterator a(rows, i + k), d(rows, j + k);
      for (; a && d; ++a, ++d) {
        if (a.row() != d.row())
          return a.row() < d.row();
        if (a.value() != d.value())
          return a.value() < d.value();
      }
      if (a || d)
        return !a;
    }
    return false;
  };
  std::map<int, int, decltype(less)> groups(less);
  std::vector<int> owners, index, representatives;
  owners.reserve(count);
  int row = 0;
  for (const auto &c : cone_specs) {
    if (c.kind == ConeKind::Exponential) {
      auto entry = groups.emplace(row, int(groups.size()));
      if (entry.second)
        representatives.push_back(row);
      owners.push_back(entry.first->second);
      index.push_back(row);
      if (groups.size() > size_t(count / 4))
        return false;
    }
    row += int(c.dim);
  }

  const int ng = groups.size(), linear = row - 3 * count;
  const int offset = linear + count, m = offset + 3 * ng;
  if (rows.nonZeros() > std::numeric_limits<int>::max() - count - ng)
    return false;
  M compact(n + ng, m);
  compact.reserve(rows.nonZeros() + count + ng);
  V rhs(m);
  auto copyRow = [&](int src, int dst, double sign = 1.) {
    compact.startVec(dst);
    for (M::InnerIterator it(rows, src); it; ++it)
      compact.insertBack(it.row(), dst) = sign * it.value();
    rhs[dst] = sign * b[src];
  };
  std::vector<SupportedConeT<>> cones;
  int j = 0;
  row = 0;
  for (const auto &c : cone_specs) {
    if (c.kind != ConeKind::Exponential) {
      cones.push_back(c);
      for (int k = 0; k < int(c.dim); ++k)
        copyRow(row + k, j++);
    }
    row += int(c.dim);
  }
  cones.emplace_back(NonnegativeConeT<>(count));
  for (int k = 0; k < count; ++k) {
    // Slack t - (b_i - A_i x) has the negated original row and RHS.
    if (-b[index[k]] > infinity_limit)
      return false;
    copyRow(index[k], j, -1.);
    compact.insertBack(n + owners[k], j++) = -1;
  }
  // The first slack of each new exponential cone equals t.
  for (int g = 0; g < ng; ++g) {
    cones.emplace_back(ExponentialConeT<>());
    compact.startVec(j);
    compact.insertBack(n + g, j) = -1;
    rhs[j++] = 0;
    copyRow(representatives[g] + 1, j++);
    copyRow(representatives[g] + 2, j++);
  }
  compact.finalize();
  M hessian = P;
  hessian.conservativeResize(n + ng, n + ng);
  V cost = V::Zero(n + ng);
  cost.head(n) = q;
  DefaultSolver<> sub(hessian, cost, compact.transpose(), rhs, cones, settings,
                      infinity_limit);
  auto run = [&] {
    const std::chrono::duration<double> setup =
        std::chrono::steady_clock::now() - start;
    return run_reduced(sub, alreadyElapsed + setup.count());
  };
  if (!run()) {
    // At active exponential boundaries the scaled solve can stall just
    // above the gap tolerance. Retry the smaller system in input units
    // before falling back to the full system, within the same budget.
    if (!settings.equilibrate_enable || !settings.equilibrate_max_iter ||
        sub.stats.status != SolverStatus::AlmostSolved)
      return false;
    sub.settings.equilibrate_enable = false;
    if (!run())
      return false;
  }

  // Stationarity in t makes the sum of the bound multipliers equal to
  // minus the first cone multiplier. Split the whole dual cone vector
  // proportionally, so its components still satisfy the dual cone.
  V total = V::Zero(ng);
  for (int k = 0; k < count; ++k)
    total[owners[k]] += sub.z[linear + k];
  if (!(total.minCoeff() > 0) || !total.allFinite())
    return false;
  x = sub.x.head(n);
  row = j = 0;
  int k = 0;
  for (const auto &c : cone_specs) {
    if (c.kind == ConeKind::Exponential) {
      const int g = owners[k], i = offset + 3 * g;
      const double weight = sub.z[linear + k] / total[g];
      s.segment<3>(row) = sub.s.segment<3>(i);
      s[row] -= sub.s[linear + k];
      z.segment<3>(row) = weight * sub.z.segment<3>(i);
      if (!detail::Barrier::exponentialInterior(s.segment<3>(row), false) ||
          !detail::Barrier::exponentialInterior(z.segment<3>(row), true))
        return false;
      ++k;
    } else {
      s.segment(row, c.dim) = sub.s.segment(j, c.dim);
      z.segment(row, c.dim) = sub.z.segment(j, c.dim);
      if (c.kind == ConeKind::Nonnegative && c.dim &&
          (s.segment(row, c.dim).minCoeff() < 0 ||
           z.segment(row, c.dim).minCoeff() < 0))
        return false;
      j += int(c.dim);
    }
    row += int(c.dim);
  }
  return accept_reduced(sub.stats, P * x, A * x);
}

// Constant coordinates in a Lorentz cone tail span one known direction.
// Rotate just that subspace onto a single axis, then omit its zero rows.
template <>
bool DefaultSolver<double>::solve_reduced_soc(double alreadyElapsed) {
  const auto start = std::chrono::steady_clock::now();
  const int m = b.size(), n = q.size();
  auto cones = cone_specs;
  std::vector<int> index(m, -1);
  for (int k = 0; k < A.nonZeros(); ++k)
    index[A.innerIndexPtr()[k]] = 0;
  V rhs(m), weight = V::Ones(m);
  int row = 0, kept = 0;
  for (auto &cone : cones) {
    const int end = row + int(cone.dim);
    const int tail = cone.kind == ConeKind::SecondOrder ? row + 1 : end;
    int axis = -1;
    double radius = 0;
    if (end - tail >= 16) {
      auto v = weight.segment(tail, end - tail);
      for (int i = tail; i < end; ++i)
        weight[i] = index[i] < 0 ? b[i] : 0.;
      radius = v.stableNorm();
      if ((radius && !std::isnormal(radius)) || radius > infinity_limit)
        return false;
      v.setOnes();
    }
    for (; row < end; ++row) {
      if (row >= tail && end - tail >= 16 && index[row] < 0) {
        // At zero radius any unit vector is valid. Choose the first axis.
        weight[row] = radius > 0 ? b[row] / radius : double(axis < 0);
        if (axis < 0) {
          axis = kept++;
          rhs[axis] = radius;
        } else {
          --cone.dim;
        }
        index[row] = axis;
      } else {
        rhs[kept] = b[row];
        index[row] = kept++;
      }
    }
  }
  if (m - kept < 16)
    return false;
  M compact(kept, n);
  compact.reserve(A.nonZeros());
  for (int j = 0; j < n; ++j) {
    compact.startVec(j);
    for (M::InnerIterator it(A, j); it; ++it)
      compact.insertBack(index[it.row()], j) = it.value();
  }
  compact.finalize();
  DefaultSolver<> sub(P, q, compact, rhs.head(kept), cones, settings,
                      infinity_limit);
  const std::chrono::duration<double> setup =
      std::chrono::steady_clock::now() - start;
  if (!run_reduced(sub, alreadyElapsed + setup.count()))
    return false;
  x = sub.x;
  for (int i = 0; i < m; ++i) {
    s[i] = weight[i] * sub.s[index[i]];
    z[i] = weight[i] * sub.z[index[i]];
  }
  return accept_reduced(sub.stats, P * x, A * x);
}
} // namespace clarabel
