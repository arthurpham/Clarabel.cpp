#include "asymmetric.hpp"
#include "clarabel.hpp"
#include "psd.hpp"
#include <Eigen/QR>
#include <chrono>
#include <map>
#include <numeric>

namespace clarabel {
namespace {
bool minimumProjector(Eigen::Ref<const detail::V> packed, int order,
                      double &value, detail::V &normal) {
  using detail::psd::D;
  Eigen::SelfAdjointEigenSolver<D> eig(detail::psd::unpack<D>(packed, order));
  if (eig.info() != Eigen::Success || !std::isfinite(eig.eigenvalues()[0]))
    return false;
  value = eig.eigenvalues()[0];
  const auto u = eig.eigenvectors().col(0);
  normal = detail::psd::pack<D>(u * u.transpose());
  return normal.allFinite();
}
} // namespace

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
  index.reserve(count);
  int row = 0;
  for (const auto &c : cone_specs) {
    if (c.kind == ConeKind::Exponential) {
      auto entry = groups.try_emplace(row, int(groups.size()));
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

namespace {
// A fixed tail or a fixed pair of exponential arguments leaves
// a single scalar bound. Both presolve paths use the same normal.
struct Slice {
  double radius = 0., slope = 0., intercept = 0.;
  static int offset(const SupportedConeT<> &cone) {
    return cone.kind == ConeKind::Exponential ? 2 : 0;
  }
  static int width(const SupportedConeT<> &cone) {
    if (cone.kind == ConeKind::SecondOrder ||
        cone.kind == ConeKind::Exponential)
      return 1;
    return int(cone.alpha.size());
  }
  bool evaluate(const SupportedConeT<> &cone, const detail::V &b, int row) {
    const int end = row + int(cone.dim);
    if (cone.kind == ConeKind::Exponential) {
      const double u = b[row], v = b[row + 1];
      if (v > 0) {
        const double t = u / v;
        slope = std::exp(t);
        intercept = (1 - t) * slope;
        radius = v * slope;
        if (!std::isnormal(slope) || !std::isnormal(radius) ||
            !std::isfinite(intercept))
          return false;
      } else if (v < 0 || u > 0)
        return false;
    } else {
      const int head = width(cone);
      const int tail = row + head;
      for (int i = row + 1; i < tail; ++i)
        if (b[i] != b[row])
          return false;
      if (!cone.alpha.empty() &&
          std::accumulate(cone.alpha.begin(), cone.alpha.end(), 0.) != 1.)
        return false;
      const auto fixed = b.segment(tail, end - tail);
      const double squared = fixed.squaredNorm();
      // Scale the norm explicitly if the sum of squares is out of range.
      if (tail < end)
        radius =
            std::isnormal(squared) ? std::sqrt(squared) : fixed.stableNorm();
      if (radius && !std::isnormal(radius))
        return false;
    }
    return true;
  }
  bool lift(const SupportedConeT<> &cone, const detail::V &b, int row,
            double value, double lambda, detail::V &s, detail::V &z) const {
    const int end = row + int(cone.dim);
    if (cone.kind == ConeKind::Exponential) {
      s.segment<3>(row) << b[row], b[row + 1], value;
      // Negative gradient of the perspective at the fixed arguments.
      z.segment<3>(row) << -lambda * slope, -lambda * intercept, lambda;
      if (lambda && slope && !std::isnormal(z[row]))
        return false;
    } else {
      const int head = width(cone);
      const int tail = row + head;
      s.segment(row, head).setConstant(value);
      for (int i = 0; i < head; ++i) {
        z[row + i] =
            lambda * (cone.kind == ConeKind::SecondOrder ? 1. : cone.alpha[i]);
        if (lambda && !std::isnormal(z[row + i]))
          return false;
      }
      // The opposite unit tail supports the norm at the fixed point.
      // At zero radius the zero subgradient is valid.
      s.segment(tail, end - tail) = b.segment(tail, end - tail);
      auto normal = z.segment(tail, end - tail);
      const auto fixed = b.segment(tail, end - tail);
      if (!radius || !lambda)
        normal.setZero();
      else if (const double ratio = -lambda / radius; std::isnormal(ratio))
        normal = ratio * fixed;
      else
        normal = (-lambda) * (fixed / radius);
    }
    return true;
  }
};

bool exactEndpoint(double q, double coefficient, double rhs, double bound,
                   double &dual) {
  if (!std::isnormal(coefficient) || !std::isfinite(bound))
    return false;
  dual = -q / coefficient;
  return dual > 0 && std::isnormal(dual) &&
         std::fma(bound, coefficient, -rhs) == 0. &&
         std::fma(dual, coefficient, q) == 0.;
}
} // namespace

// When only the head of a norm cone varies, the block is equivalent
// to one linear inequality. This also applies to a geometric mean
// of identical affine expressions and to an exponential epigraph
// with fixed arguments. An affine scalar multiple of the identity
// shifts every eigenvalue of a fixed PSD block equally. Keep other
// PSD blocks in the smaller conic problem.
template <>
bool DefaultSolver<double>::solve_linear_slices(double alreadyElapsed) {
  const auto start = std::chrono::steady_clock::now();
  const int m = b.size(), n = q.size();
  if (A.innerVector(0).nonZeros() == m)
    return false;
  auto elapsed = [&] {
    return alreadyElapsed + std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - start)
                                .count();
  };
  // One cone on a scalar LP needs no row maps or reduced matrix.
  // Check every nonzero, including each repeated coefficient, before
  // treating the remaining rows as constant.
  if (n == 1 && !P.nonZeros() && cone_specs.size() == 1 &&
      cone_specs[0].kind != ConeKind::PSDTriangle && std::isnormal(q[0]) &&
      A.nonZeros()) {
    const auto &cone = cone_specs[0];
    const int first = Slice::offset(cone), width = Slice::width(cone);
    const double a = A.valuePtr()[0];
    if (A.nonZeros() != width)
      return false;
    for (int j = 0; j < width; ++j)
      if (A.innerIndexPtr()[j] != first + j || A.valuePtr()[j] != a)
        return false;
    Slice block;
    if (!block.evaluate(cone, b, 0))
      return false;
    if (std::isnormal(a)) {
      const double rhs = b[first] - block.radius, bound = rhs / a;
      double dual;
      if (exactEndpoint(q[0], a, rhs, bound, dual)) {
        if (elapsed() >= settings.time_limit ||
            !block.lift(cone, b, 0, block.radius, dual, s, z))
          return false;
        x[0] = bound;
        DefaultInfo<> info;
        info.status = SolverStatus::Solved;
        info.iterations = stats.iterations;
        info.linsolver.name = "presolve";
        const double product = a * x[0];
        if (s[first] == b[first] - product && product + s[first] == b[first])
          return accept_reduced(info, V::Zero(1), {}, Reduction::ExactRows);
        return accept_reduced(info, V::Zero(1), A * x);
      }
    }
  }
  // Reject variable exponential arguments before allocating any
  // row maps. Large groups with a shared epigraph are common.
  if (cone_specs.front().kind == ConeKind::Exponential) {
    for (int k = 0; k < n; ++k)
      if (A.outerIndexPtr()[k] < A.outerIndexPtr()[k + 1] &&
          A.innerIndexPtr()[A.outerIndexPtr()[k]] < 2)
        return false;
  }
  int count = 0, offset = 0;
  M rows;
  auto identityShift = [&](int start, int order) {
    if (!rows.cols())
      rows = A.transpose();
    int diagonal = start;
    for (int j = 1; j < order; ++j) {
      for (int i = 1; i <= j; ++i)
        if (rows.innerVector(diagonal + i).nonZeros())
          return false;
      diagonal += j + 1;
      M::InnerIterator a(rows, start), b(rows, diagonal);
      for (; a && b; ++a, ++b)
        if (a.row() != b.row() || a.value() != b.value())
          return false;
      if (a || b)
        return false;
    }
    return true;
  };
  std::vector<char> keep;
  keep.reserve(cone_specs.size());
  for (const auto &cone : cone_specs) {
    const bool retain = cone.kind == ConeKind::Zero ||
                        cone.kind == ConeKind::Nonnegative ||
                        (cone.kind == ConeKind::PSDTriangle && cone.dim &&
                         !identityShift(offset, int(cone.order)));
    keep.push_back(retain);
    count += retain ? int(cone.dim) : int(cone.dim != 0);
    offset += int(cone.dim);
  }
  if (count == m)
    return false;

  // Every retained row produces one scalar bound. A nonzero in
  // any omitted row must be an exact copy of the preceding head.
  struct Repeat {
    int count = 1;
    bool diagonal = false;
  };
  std::vector<int> source(count);
  std::vector<Repeat> repeat(count);
  V rhs(count);
  std::vector<SupportedConeT<>> cones;
  std::vector<Slice> slices;
  struct MatrixBound {
    int index, size;
    V normal;
  };
  std::vector<MatrixBound> matrices;
  int row = 0, j = 0;
  auto copy = [&](int i, double shift) {
    source[j] = i;
    rhs[j++] = b[i] - shift;
  };
  for (size_t blockIndex = 0; blockIndex < cone_specs.size(); ++blockIndex) {
    const auto &cone = cone_specs[blockIndex];
    if (!cone.dim)
      continue;
    const int end = row + int(cone.dim);
    if (keep[blockIndex]) {
      cones.push_back(cone);
      for (; row < end; ++row)
        copy(row, 0.);
      continue;
    }
    Slice block{};
    if (cone.kind == ConeKind::PSDTriangle) {
      repeat[j] = {int(cone.order), true};
      matrices.push_back({j, int(cone.dim), {}});
      copy(row, 0.);
    } else {
      if (!block.evaluate(cone, b, row))
        return false;
      repeat[j].count = Slice::width(cone);
      copy(row + Slice::offset(cone), block.radius);
    }
    if (!std::isfinite(rhs[j - 1]))
      return false;
    cones.emplace_back(NonnegativeConeT<>(1));
    slices.push_back(block);
    row = end;
  }
  // Store only the retained row numbers, in order. A long constant
  // tail adds no entries to the map. Adjacent nonzeros can use the
  // next entry directly. Reject missing or extra head coefficients.
  M compact(count, n);
  compact.reserve(A.nonZeros());
  for (int k = 0; k < n; ++k) {
    compact.startVec(k);
    int dest = 0;
    for (M::InnerIterator a(A, k); a; ++dest) {
      const int i = a.row();
      if (dest >= count)
        return false;
      if (source[dest] != i) {
        const auto pos =
            std::lower_bound(source.begin() + dest, source.end(), i);
        if (pos == source.end() || *pos != i)
          return false;
        dest = int(pos - source.begin());
      }
      const double v = a.value();
      compact.insertBack(dest, k) = v;
      ++a;
      int expected = i;
      for (int r = 1; r < repeat[dest].count; ++r) {
        // The diagonal of a packed triangle is at offsets 0, 2, 5, 9, ...
        expected += repeat[dest].diagonal ? r + 1 : 1;
        if (!a || a.row() != expected || a.value() != v)
          return false;
        ++a;
      }
    }
  }
  compact.finalize();
  // Only compute eigenvectors after checking the whole sparsity
  // pattern. C - (a'x) I is PSD exactly when a'x <= lambda_min(C).
  // A unit eigenvector u for the smallest eigenvalue gives a normal
  // uu' of trace one, including when that eigenvalue is repeated.
  const MatrixBound *last = nullptr;
  for (auto &matrix : matrices) {
    if (elapsed() >= settings.time_limit)
      return false;
    const int k = matrix.index;
    const auto fixed = b.segment(source[k], matrix.size);
    if (last && last->size == matrix.size &&
        fixed == b.segment(source[last->index], last->size)) {
      rhs[k] = rhs[last->index];
      matrix.normal = last->normal;
    } else if (!minimumProjector(fixed, repeat[k].count, rhs[k], matrix.normal))
      return false;
    last = &matrix;
  }
  if (elapsed() >= settings.time_limit)
    return false;
  DefaultInfo<> info;
  V px, multipliers, slacks;
  // With a linear objective in one variable the tightest bound in
  // the improving direction is optimal. Use it only when the two
  // active equations hold exactly, including product roundoff.
  auto endpoint = [&] {
    if (n != 1 || P.nonZeros() || !std::isnormal(q[0]))
      return false;
    for (const auto &c : cones)
      if (c.kind != ConeKind::Nonnegative)
        return false;
    int active = -1;
    double bound = 0., coefficient = 0.;
    const bool lower = q[0] > 0.;
    for (M::InnerIterator a(compact, 0); a; ++a) {
      if (!(lower ? a.value() < 0 : a.value() > 0))
        continue;
      const double v = rhs[a.row()] / a.value();
      if (active < 0 || (lower ? v > bound : v < bound)) {
        bound = v;
        coefficient = a.value();
        active = int(a.row());
      }
    }
    double dual;
    if (active < 0 ||
        !exactEndpoint(q[0], coefficient, rhs[active], bound, dual))
      return false;
    x[0] = bound;
    slacks = rhs - compact * x;
    if (!slacks.allFinite() || slacks.minCoeff() < 0)
      return false;
    multipliers.setZero(count);
    multipliers[active] = dual;
    px.setZero(1);
    info.status = SolverStatus::Solved;
    info.iterations = stats.iterations;
    info.linsolver.name = "presolve";
    return true;
  };
  if (!endpoint()) {
    DefaultSolver<> sub(P, q, compact, rhs, cones, settings, infinity_limit);
    if (elapsed() >= settings.time_limit)
      return false;
    const bool direct =
        !sub.conic && (P.nonZeros() || n == 1) && sub.solve_small_active();
    if (!direct) {
      // The full duality gap and the cone boundary tests can be more
      // sensitive than the single inequality after projection.
      sub.settings.tol_feas *= .1;
      sub.settings.tol_gap_abs *= .1;
      sub.settings.tol_gap_rel *= .1;
      if (!run_reduced(sub, elapsed()))
        return false;
    }
    px = P * sub.x;
    // The direct solve already checked weighted residuals. Otherwise
    // check them now, before expanding the constant rows.
    if (!direct &&
        !sub.verify_equations(sub.stats, px, sub.A.transpose() * sub.z, false))
      return false;
    x.swap(sub.x);
    multipliers.swap(sub.z);
    slacks.swap(sub.s);
    info = sub.stats;
  }

  V ax;
  if (!matrices.empty())
    ax.noalias() = A * x;
  row = j = 0;
  int which = 0, matrix = 0;
  for (size_t blockIndex = 0; blockIndex < cone_specs.size(); ++blockIndex) {
    const auto &cone = cone_specs[blockIndex];
    if (!cone.dim)
      continue;
    const int end = row + int(cone.dim);
    if (keep[blockIndex]) {
      s.segment(row, cone.dim) = slacks.segment(j, cone.dim);
      z.segment(row, cone.dim) = multipliers.segment(j, cone.dim);
      j += int(cone.dim);
      row = end;
      continue;
    }
    const auto &block = slices[which++];
    const double lambda = multipliers[j], value = slacks[j] + block.radius;
    if (lambda < 0 || slacks[j] < 0)
      return false;
    if (cone.kind == ConeKind::PSDTriangle) {
      s.segment(row, cone.dim) =
          b.segment(row, cone.dim) - ax.segment(row, cone.dim);
      z.segment(row, cone.dim) = lambda * matrices[matrix++].normal;
    } else if (!block.lift(cone, b, row, value, lambda, s, z))
      return false;
    row = end;
    ++j;
  }
  // Avoid allocating an entire product vector for long constant
  // tails. Every omitted row is constant or an exact copy of a
  // retained row. Check both rounded equations for every retained
  // row before using b and s directly in the original KKT checks.
  if (!ax.size() && count <= m / 4) {
    const V reduced = compact * x;
    int i = 0;
    for (; i < count; ++i) {
      const int k = source[i];
      if (s[k] != b[k] - reduced[i] || reduced[i] + s[k] != b[k])
        break;
    }
    if (i == count)
      return accept_reduced(info, px, ax, Reduction::ExactRows);
  }
  if (!ax.size())
    ax.noalias() = A * x;
  return accept_reduced(info, px, ax);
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
// with the estimated normal multipliers. For a matrix inequality
// the smallest eigenvalue supplies a supporting hyperplane. This
// can be nonunique, so always verify the full lifted solution.
template <> bool DefaultSolver<double>::polish_active(double alreadyElapsed) {
  const int n = q.size(), k = cone_specs.size();
  if (k <= n || k > 256 || n > 64 || !x.allFinite() || !z.allFinite())
    return false;
  std::vector<int> offset(k + 1), block(b.size());
  bool spectral = false;
  for (int i = 0; i < k; ++i) {
    const auto &c = cone_specs[i];
    if (c.kind == ConeKind::PSDTriangle && c.order)
      spectral = true;
    else if (c.kind != ConeKind::Power && c.kind != ConeKind::Exponential &&
             !(c.kind == ConeKind::Nonnegative && c.dim == 1))
      return false;
    offset[i + 1] = offset[i] + int(c.dim);
    std::fill(block.begin() + offset[i], block.begin() + offset[i + 1], i);
  }
  const auto start = std::chrono::steady_clock::now();
  auto expired = [&] {
    return alreadyElapsed + std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - start)
                                .count() >=
           settings.time_limit;
  };
  using D = Eigen::MatrixXd;
  V point = x, slack(b.size()), normal(b.size()), residual(k), lambda(k);
  D jac(k, n);
  Eigen::ColPivHouseholderQR<D> qr;
  // With the inward normal g = grad F, homogeneity gives F(s)=g's.
  // Hence the linearization of F(b-Ax)=0 is (g'A) dx = F(s).
  for (int iter = 0; iter <= 3; ++iter) {
    if (expired())
      return false;
    slack = b - A * point;
    for (int i = 0; i < k; ++i) {
      const auto &c = cone_specs[i];
      auto r = slack.segment(offset[i], c.dim),
           g = normal.segment(offset[i], c.dim);
      if (c.kind == ConeKind::PSDTriangle) {
        double value;
        V projector;
        if (!minimumProjector(r, int(c.order), value, projector))
          return false;
        g = projector;
      } else if (c.kind == ConeKind::Nonnegative) {
        g[0] = 1.;
      } else if (c.kind == ConeKind::Exponential) {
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
        jac(block[it.row()], j) += it.value() * normal[it.row()];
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
    auto g = normal.segment(offset[i], cone_specs[i].dim);
    lambda[i] = z.segment(offset[i], g.size()).dot(g) / g.squaredNorm();
  }
  // With J Pi = Q R, the least-norm correction satisfying J' dl = rhs
  // is Q [R_top^(-T) Pi' rhs; 0].
  const V px = P * point;
  V adj = V::Zero(k);
  V target = px + q;
  if (!spectral)
    target.noalias() += jac.transpose() * lambda;
  adj.head(n) = -(qr.colsPermutation().transpose() * target);
  qr.matrixR()
      .topLeftCorner(n, n)
      .transpose()
      .triangularView<Eigen::Lower>()
      .solveInPlace(adj.head(n));
  if (spectral) {
    // Opposing normals can have large cancelling multipliers. The
    // last k-n columns of Q span the null space of J'. Keep only
    // as much of the old null-space component as is needed to make
    // the minimum-norm solution nonnegative.
    V kernel = qr.householderQ().adjoint() * lambda;
    kernel.head(n).setZero();
    kernel = (qr.householderQ() * kernel).eval();
    lambda = qr.householderQ() * adj;
    double step = 0, upper = std::numeric_limits<double>::infinity();
    for (int i = 0; i < k; ++i)
      if (lambda[i] < 0) {
        if (!(kernel[i] > 0))
          return false;
        step = std::max(step, -lambda[i] / kernel[i]);
      } else if (kernel[i] < 0)
        upper = std::min(upper, -lambda[i] / kernel[i]);
    if (step > upper)
      return false;
    lambda += step * kernel;
    if (!lambda.allFinite())
      return false;
    lambda = lambda.cwiseMax(0.);
  } else
    lambda += qr.householderQ() * adj;
  if (!lambda.allFinite() || (!spectral && !(lambda.minCoeff() > 0)))
    return false;
  // Move a few ulps inside both cones to absorb rounding of the tangent.
  constexpr double guard = 64 * std::numeric_limits<double>::epsilon();
  detail::Barrier barrier;
  for (int i = 0; i < k; ++i) {
    const auto &c = cone_specs[i];
    auto r = slack.segment(offset[i], c.dim),
         g = normal.segment(offset[i], c.dim);
    if (c.kind == ConeKind::PSDTriangle || c.kind == ConeKind::Nonnegative) {
      g *= lambda[i];
      continue;
    }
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
