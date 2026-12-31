#include "asymmetric.hpp"
#include "clarabel.hpp"
#include <Eigen/QR>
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

// In a second-order or generalized power cone both primal and dual
// membership depend on the tail only through its Euclidean norm.
// Rotate its constant coordinates onto one axis and omit the zero rows.
// Applying the same inverse rotation to the primal and dual tails also
// preserves their inner product.
template <>
bool DefaultSolver<double>::solve_reduced_tails(double alreadyElapsed) {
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
    int tail = end;
    if (cone.kind == ConeKind::SecondOrder)
      tail = row + 1;
    else if (cone.kind == ConeKind::GenPower)
      tail = row + int(cone.alpha.size());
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

// Several simultaneously active smooth cones can fix a small primal
// vector while leaving many dual solutions. On a stalled solve, fit all
// boundary equations by Newton least squares and correct stationarity
// with the minimum change to the estimated normal multipliers.
template <> bool DefaultSolver<double>::polish_active(double alreadyElapsed) {
  const int n = q.size(), k = cone_specs.size();
  if (k <= n || k > 256 || n > 64 || !x.allFinite() || !z.allFinite())
    return false;
  for (const auto &c : cone_specs)
    if (c.kind != ConeKind::Power && c.kind != ConeKind::Exponential)
      return false;
  const auto start = std::chrono::steady_clock::now();
  auto expired = [&] {
    return alreadyElapsed + std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - start)
                                .count() >=
           settings.time_limit;
  };
  using D = Eigen::MatrixXd;
  V point = x, slack(3 * k), normal(3 * k), residual(k), lambda(k);
  D jac(k, n);
  Eigen::ColPivHouseholderQR<D> qr;
  // With the inward normal g = grad F, homogeneity gives F(s)=g's.
  // Hence the linearization of F(b-Ax)=0 is (g'A) dx = F(s).
  for (int iter = 0; iter <= 3; ++iter) {
    if (expired())
      return false;
    slack = b - A * point;
    for (int i = 0; i < k; ++i) {
      auto r = slack.segment<3>(3 * i), g = normal.segment<3>(3 * i);
      const auto &c = cone_specs[i];
      if (c.kind == ConeKind::Exponential) {
        if (!(r[1] > 0 && r[2] > 0))
          return false;
        g << -1., std::log(r[2] / r[1]) - 1., r[1] / r[2];
      } else {
        if (!(r[0] > 0 && r[1] > 0 && r[2] != 0))
          return false;
        const double t =
            std::exp(c.alpha[0] * std::log(r[0]) + c.alpha[1] * std::log(r[1]));
        g << c.alpha[0] * t / r[0], c.alpha[1] * t / r[1],
            -std::copysign(1., r[2]);
      }
      residual[i] = g.dot(r);
      if (!std::isfinite(residual[i]) ||
          std::abs(residual[i]) > 1e-3 * std::max(1., r.cwiseAbs().maxCoeff()))
        return false;
    }
    jac.setZero();
    for (int j = 0; j < n; ++j)
      for (M::InnerIterator it(A, j); it; ++it)
        jac(it.row() / 3, j) += it.value() * normal[it.row()];
    if (!jac.allFinite())
      return false;
    qr.compute(jac);
    if (qr.rank() != n)
      return false;
    if (iter < 3) {
      if (stats.iterations >= settings.max_iter)
        return false;
      ++stats.iterations;
      point += qr.solve(residual);
      if (!point.allFinite())
        return false;
    }
  }

  for (int i = 0; i < k; ++i) {
    auto g = normal.segment<3>(3 * i);
    lambda[i] = z.segment<3>(3 * i).dot(g) / g.squaredNorm();
  }
  // With J Pi = Q R, the least-norm correction satisfying J' dl = rhs
  // is Q [R_top^(-T) Pi' rhs; 0]. Reject changes of active set.
  const V px = P * point;
  V adj = V::Zero(k);
  adj.head(n) =
      -(qr.colsPermutation().transpose() * (px + q + jac.transpose() * lambda));
  qr.matrixR()
      .topLeftCorner(n, n)
      .transpose()
      .triangularView<Eigen::Lower>()
      .solveInPlace(adj.head(n));
  lambda += qr.householderQ() * adj;
  if (!lambda.allFinite() || !(lambda.minCoeff() > 0))
    return false;
  // Move a few ulps inside both cones to absorb rounding of the tangent.
  constexpr double guard = 64 * std::numeric_limits<double>::epsilon();
  detail::Barrier barrier;
  for (int i = 0; i < k; ++i) {
    auto r = slack.segment<3>(3 * i), g = normal.segment<3>(3 * i);
    const auto &c = cone_specs[i];
    if (c.kind == ConeKind::Exponential) {
      r[0] = r[1] * (1 + g[1] - guard * (1 + std::abs(g[1])));
      g[1] += guard * (1 + std::abs(g[1]));
    } else {
      r[2] = -g[2] * (g[0] * r[0] + g[1] * r[1]) * (1 - guard);
      g[2] *= 1 - guard;
    }
    g *= lambda[i];
    if (!barrier.interior(c, r, false) || !barrier.interior(c, g, true))
      return false;
  }
  if (expired())
    return false;
  x.swap(point);
  s.swap(slack);
  z.swap(normal);
  auto info = stats;
  info.status = SolverStatus::Solved;
  if (accept_reduced(info, px, A * x))
    return true;
  x.swap(point);
  s.swap(slack);
  z.swap(normal);
  return false;
}
} // namespace clarabel
