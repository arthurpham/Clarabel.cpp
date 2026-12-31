// Nesterov-Todd scaling and Jordan products adapted from Clarabel.rs.
// Copyright 2022 University of Oxford Control Group, Apache-2.0.
#include "conic.hpp"
#include "compensated.hpp"
#include "psd.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
namespace clarabel::detail {
using D = Eigen::MatrixXd;
using Kind = ConeKind;
namespace {
double lorentz(Eigen::Ref<const V> x) {
  double r = x.tail(x.size() - 1).norm();
  if (!(x[0] > r))
    throw Failure{};
  return (x[0] - r) * (x[0] + r);
}

double lorentzProduct(Eigen::Ref<const V> x, Eigen::Ref<const V> y) {
  CompensatedDot dot;
  dot.add(x[0], y[0]);
  for (int i = 1; i < x.size(); ++i)
    dot.add(-x[i], y[i]);
  return dot.value();
}

// Test closed cone membership in input units. An IPM slack can be
// strictly interior while b - Ax is on or outside the boundary.
bool member(const SupportedConeT<> &spec, Eigen::Ref<const V> v, double tol,
            bool dual) {
  // Reuse the tail norm for the relative tolerance and the cone test.
  int head = 0;
  if (spec.kind == ConeKind::SecondOrder)
    head = 1;
  else if (spec.kind == ConeKind::Power || spec.kind == ConeKind::GenPower)
    head = int(spec.alpha.size());
  const double tailSq = head ? v.tail(v.size() - head).squaredNorm() : 0.;
  const double norm =
      head ? std::sqrt(v.head(head).squaredNorm() + tailSq) : v.norm();
  const double eps = tol * std::max(1., norm);
  if (!std::isfinite(norm) || !std::isfinite(eps))
    return false;
  switch (spec.kind) {
  case ConeKind::SecondOrder:
    return v[0] + eps >= std::sqrt(tailSq);
  case ConeKind::Exponential: {
    // Map the dual to (-v, -u, e*w) and compare in log space.
    const double x = dual ? -v[1] : v[0];
    const double y = dual ? -v[0] : v[1];
    const double z = dual ? std::exp(1.) * v[2] : v[2];
    if (y <= 0)
      return y >= -eps && z >= -eps && x <= eps;
    if (Barrier::exponentialLowerBound(v.head<3>(), dual))
      return true;
    return z + eps > 0 && x <= y * Barrier::logRatio(z + eps, y);
  }
  case ConeKind::Power:
  case ConeKind::GenPower: {
    const int k = spec.alpha.size();
    double logProduct = 0.;
    for (int j = 0; j < k; ++j) {
      const double a = spec.alpha[j], h = v[j];
      if (h < -(dual ? a * eps : eps))
        return false;
      if (h <= 0)
        logProduct = -std::numeric_limits<double>::infinity();
      else
        logProduct += a * (dual ? Barrier::logRatio(h, a) : std::log(h));
    }
    const double radius = std::sqrt(tailSq);
    return radius <= eps || logProduct >= std::log(radius - eps);
  }
  case ConeKind::PSDTriangle: {
    auto matrix = psd::unpack<psd::D>(v, int(spec.order));
    matrix.diagonal().array() += eps;
    Eigen::LLT<D> chol(matrix);
    if (chol.info() == Eigen::Success &&
        chol.matrixLLT().diagonal().allFinite())
      return true;
    // At zero tolerance the matrix may be singular, including the
    // all-zero matrix. A failed Cholesky test is then inconclusive.
    if (eps != 0)
      return false;
    Eigen::SelfAdjointEigenSolver<D> eig(matrix, Eigen::EigenvaluesOnly);
    return eig.info() == Eigen::Success && eig.eigenvalues().minCoeff() >= 0;
  }
  default:
    return true;
  }
}
} // namespace

bool ConeSystem::verify(const std::vector<SupportedConeT<>> &cones, const V &s,
                        const V &z, const V &implied, double tol, double gap,
                        bool completePSD) {
  // Coordinates can cancel within a cone's inner product, not
  // between distinct blocks or individual nonnegative rows.
  double products = 0., returned = 0.;
  int i = 0;
  for (const auto &spec : cones) {
    const int n = int(spec.dim);
    if (!n)
      continue;
    if (spec.kind == ConeKind::Zero) {
      if (!s.segment(i, n).isZero(0))
        return false;
    } else {
      const auto a = s.segment(i, n), b = z.segment(i, n),
                 c = implied.segment(i, n);
      if (spec.kind == ConeKind::Nonnegative) {
        for (int k = 0; k < n; ++k) {
          if (a[k] < 0 || b[k] < 0)
            return false;
          products += std::abs(c[k] * b[k]);
          returned += std::abs(a[k] * b[k]);
        }
      } else {
        const bool same = &s == &implied || (n >= 64 && a == c);
        const double inner = std::abs(a.dot(b));
        products += same ? inner : std::abs(c.dot(b));
        returned += inner;
        // An explicitly incomplete PSD multiplier is only specified
        // on clique entries. The primal and other dual blocks are full.
        const bool partial = spec.kind == ConeKind::PSDTriangle && !completePSD;
        if ((!same && !member(spec, c, tol, false)) ||
            !member(spec, a, tol, false) ||
            (!partial && !member(spec, b, tol, true)))
          return false;
      }
    }
    i += n;
  }
  return products <= gap && returned <= gap;
}

// For a primal certificate only the nonnegative rows need sign constraints
// in the projection. Reject a correction that leaves any other dual cone.
bool ConeSystem::nonlinearDualInterior(
    const std::vector<SupportedConeT<>> &cones, const V &z) {
  // Keep the projection strictly inside the nonlinear dual blocks.
  // A rounded norm or weighted product can put an exterior ray a few
  // ulps inside, even with exact homogeneous equations.
  constexpr double guard = 1e-12;
  Barrier barrier;
  int row = 0;
  for (const auto &cone : cones) {
    const int n = static_cast<int>(cone.dim);
    if (!n)
      continue;
    const auto v = z.segment(row, n);
    row += n;
    switch (cone.kind) {
    case Kind::Zero:
    case Kind::Nonnegative:
      break;
    case Kind::SecondOrder:
      if (!(v[0] > (1 + guard) * v.tail(n - 1).stableNorm()))
        return false;
      break;
    case Kind::Exponential:
    case Kind::Power: {
      Eigen::Vector3d point = v;
      if (cone.kind == Kind::Exponential)
        point[1] -= guard * std::max(std::abs(v[0]), std::abs(v[1]));
      else
        point[2] *= 1 + guard;
      if (!barrier.interior(cone, point, true))
        return false;
      break;
    }
    case Kind::GenPower: {
      V point = v;
      point.tail(n - int(cone.alpha.size())) *= 1 + guard;
      if (!barrier.power_interior(cone, point, true))
        return false;
      break;
    }
    case Kind::PSDTriangle: {
      // A positive definite factor after a relative diagonal shift
      // certifies a margin even if the ray has a very large norm.
      const double largest = v.lpNorm<Eigen::Infinity>();
      if (!(largest > 0) || !v.allFinite())
        return false;
      auto matrix = psd::unpack<psd::D>(v / largest, int(cone.order));
      matrix.diagonal().array() -= guard;
      if (Eigen::LLT<psd::D>(matrix).info() != Eigen::Success)
        return false;
      break;
    }
    }
  }
  return true;
}

bool ConeSystem::Block::symmetric() const {
  return cone.kind == Kind::SecondOrder || cone.kind == Kind::PSDTriangle;
}
void ConeSystem::setup(const std::vector<SupportedConeT<>> &specs, M &A, V &b,
                       V &e, V &h, int &degree) {
  int row = 0;
  V adjust = V::Ones(e.size());
  const auto count = std::count_if(specs.begin(), specs.end(), [](const auto &c) {
    return c.dim && c.kind != Kind::Zero && c.kind != Kind::Nonnegative;
  });
  blocks.reserve(count);
  pattern.reserve(count);
  for (const auto &c : specs) {
    int n = static_cast<int>(c.dim);
    if (!n)
      continue;
    if (c.kind == Kind::Nonnegative) {
      h.segment(row, n).setOnes();
      degree += n;
    } else if (c.kind != Kind::Zero) {
      blocks.emplace_back(c, row);
      onlyExponential &= c.kind == Kind::Exponential;
      onlyPower &= c.kind == Kind::Power;
      int split = c.kind == Kind::GenPower ? int(c.alpha.size()) : 0;
      pattern.push_back(
          {row, n, split != 0 || blocks.back().expanded(), split});
      asymmetric |= !blocks.back().symmetric();
      dual |= c.kind == Kind::GenPower;
      degree += c.kind == Kind::SecondOrder   ? 1
                : c.kind == Kind::PSDTriangle ? int(c.order)
                : c.kind == Kind::Exponential ? 3
                                              : int(c.alpha.size() + 1);
      // Arbitrary componentwise scaling would change cone membership.
      auto scales = e.segment(row, n);
      double common = scales.mean();
      adjust.segment(row, n) = common / scales.array();
      scales.setConstant(common);
    }
    row += n;
  }
  values.resize(blocks.size());
  b.array() *= adjust.array();
  for (int j = 0; j < A.cols(); ++j)
    for (M::InnerIterator it(A, j); it; ++it)
      it.valueRef() *= adjust[it.row()];
}
void ConeSystem::initialize(V &s, V &z) const {
  for (const auto &block : blocks) {
    const auto &c = block.cone;
    auto v = s.segment(block.row, block.n);
    switch (c.kind) {
    case Kind::SecondOrder:
      v[0] = 1;
      break;
    case Kind::PSDTriangle:
      for (size_t j = 0; j < c.order; ++j)
        v[j * (j + 1) / 2 + j] = 1;
      break;
    case Kind::Exponential:
      v << -1.051383945322714, .556409619469370, 1.258967884768947;
      break;
    default:
      for (size_t i = 0; i < c.alpha.size(); ++i)
        v[i] = std::sqrt(1 + c.alpha[i]);
    }
  }
  z = s;
}
void ConeSystem::Block::scale(Eigen::Ref<const V> s, Eigen::Ref<const V> z,
                              double mu, bool dual, D &H) {
  if (!symmetric()) {
    if (cone.kind == Kind::GenPower)
      barrier.power_scale(cone, z, mu, H);
    else
      H = barrier.scale(cone, s.head<3>(), z.head<3>(), mu, dual);
    return;
  }
  if (cone.kind == Kind::SecondOrder) {
    double a = std::sqrt(lorentz(s)), b = std::sqrt(lorentz(z));
    eta = std::sqrt(a / b);
    w = s / a - z / b;
    w[0] = s[0] / a + z[0] / b;
    double norm = std::sqrt(lorentz(w)), gamma = norm / 2;
    w /= norm;
    auto tail = w.tail(n - 1);
    w[0] = std::sqrt(1 + tail.squaredNorm());
    // Compute lambda = W z without subtracting nearly equal terms.
    lambda.resize(n);
    lambda[0] = gamma;
    lambda.tail(n - 1) = ((gamma + z[0] / b) / a * s.tail(n - 1) +
                          (gamma + s[0] / a) / b * z.tail(n - 1)) /
                         (s[0] / a + z[0] / b + norm);
    lambda *= std::sqrt(a * b);
    if (expanded()) {
      // H = eta² (diag(0.5 / ||w||², I) + u*u' - v*v').
      // Pass the two vectors to KKT in the order of its auxiliary rows.
      double wsq = w.squaredNorm(), inv = 1 / wsq;
      H.resize(n, 2);
      auto &vu = H;
      vu(0, 0) = 0;
      vu(0, 1) = std::sqrt(wsq - .5 * inv);
      vu.col(0).tail(n - 1) = std::sqrt(2 * (2 + inv) / (2 * wsq - inv)) * tail;
      vu.col(1).tail(n - 1) = (2 * w[0] / vu(0, 1)) * tail;
      return;
    }
    H.noalias() = 2 * w * w.transpose();
    H.diagonal().array() += 1;
    H(0, 0) -= 2;
    H *= a / b;
    return;
  }
  psd::scale(s, z, static_cast<int>(cone.order), R, Rinv, lambda, H);
}
V ConeSystem::Block::shift(Eigen::Ref<const V> z, Eigen::Ref<const V> ds,
                           Eigen::Ref<const V> dz, double target) const {
  if (cone.kind == Kind::SecondOrder) {
    // Apply W^-1 and W using the Lorentz scaling vector.
    auto mul = [&](Eigen::Ref<const V> x, double sign, double alpha) {
      double dot = w.tail(n - 1).dot(x.tail(n - 1));
      V out(n);
      out[0] = w[0] * x[0] + sign * dot;
      out.tail(n - 1) =
          x.tail(n - 1) + (sign * x[0] + dot / (1 + w[0])) * w.tail(n - 1);
      out *= alpha;
      return out;
    };
    V a = mul(ds, -1, 1 / eta), b = mul(dz, 1, eta);
    V y = a[0] * b + b[0] * a;
    y[0] = a.dot(b) - target;
    // W times the solution of lambda o v = y, avoiding a potentially
    // ill-conditioned division by the Lorentz determinant of lambda.
    double dot = w.tail(n - 1).dot(y.tail(n - 1));
    double c = lambda[0] * y[0] - lambda.tail(n - 1).dot(y.tail(n - 1));
    V out = (-c / lorentz(z)) * z;
    out[0] = -out[0] + eta * dot;
    out.tail(n - 1) +=
        eta * (y.tail(n - 1) + (dot / (1 + w[0])) * w.tail(n - 1));
    return out / lambda[0];
  }
  return psd::shift(ds, dz, static_cast<int>(cone.order), R, Rinv, lambda,
                    target);
}
double ConeSystem::Block::limit(Eigen::Ref<const V> p, Eigen::Ref<const V> dp,
                                bool dual, double step,
                                double backtrack) const {
  if (!symmetric()) {
    for (int k = 0; k < 256 && step > 1e-15; ++k) {
      if (cone.kind == Kind::GenPower
              ? barrier.power_interior(cone, p + step * dp, dual)
              : barrier.interior(cone, p.head<3>() + step * dp.head<3>(), dual))
        return step;
      step *= backtrack;
    }
    return 0;
  }
  if (cone.kind == Kind::SecondOrder) {
    const double head2 = dp[0] * dp[0];
    const double tail2 = dp.tail(n - 1).squaredNorm();
    // The discriminant is quartic in the data. At extreme scales bring
    // both vectors into range with exact binary shifts. The transformed
    // point has head in [1,2), so this path runs at most once.
    if (!(p[0] >= 1e-60 && p[0] <= 1e60 && head2 + tail2 <= 1e120)) {
      if (!(p[0] > 0 && std::isfinite(p[0])) || !dp.allFinite())
        throw Failure{};
      const double speed = dp.lpNorm<Eigen::Infinity>();
      const int ep = std::ilogb(p[0]), ed = speed ? std::ilogb(speed) : 0;
      V u(n), v(n);
      for (int i = 0; i < n; ++i) {
        u[i] = std::ldexp(p[i], -ep);
        v[i] = std::ldexp(dp[i], -ed);
      }
      const double t = limit(u, v, dual, std::numeric_limits<double>::infinity(),
                             backtrack);
      return std::min(step, std::ldexp(t, ep - ed));
    }
    double a = head2 - tail2;
    double b = p[0] * dp[0] - p.tail(n - 1).dot(dp.tail(n - 1));
    // A direction nearly tangent to the cone can lose an entire tail
    // component in the sum of squares. Recover the low parts only when
    // the direction's Lorentz determinant is susceptible to cancellation.
    if (std::abs(a) < 1e-12 * (head2 + tail2)) {
      a = lorentzProduct(dp, dp);
      b = lorentzProduct(p, dp);
    }
    const double c = lorentz(p);
    const double disc = std::sqrt(std::max(0., b * b - a * c));
    // First positive root of a*t^2 + 2*b*t + c. When b > 0 the
    // subtraction disc - b can round to zero even for a finite step.
    if (b > 0 && a < 0)
      step = std::min(step, (disc + b) / -a);
    else if (b <= 0 && disc > b)
      step = std::min(step, c / (disc - b));
    if (dp[0] < 0)
      step = std::min(step, -p[0] / dp[0]);
    return step;
  }
  return psd::limit(p, dp, static_cast<int>(cone.order), step);
}
void ConeSystem::scale(Eigen::Ref<const V> s, Eigen::Ref<const V> z, V &h,
                       double mu) {
  for (size_t i = 0; i < blocks.size(); ++i) {
    auto &b = blocks[i];
    D &H = values[i];
    b.scaling = i;
    // Many equal blocks share a starting point. Reuse a barrier only
    // while both vectors and all cone parameters still match exactly.
    if (i && (b.cone.kind == Kind::Exponential || b.cone.kind == Kind::Power)) {
      const auto &prev = blocks[i - 1];
      if (b.cone.kind == prev.cone.kind &&
          s.segment<3>(b.row) == s.segment<3>(prev.row) &&
          z.segment<3>(b.row) == z.segment<3>(prev.row) &&
          b.cone.alpha == prev.cone.alpha) {
        b.scaling = prev.scaling;
        H = values[b.scaling];
        h.segment<3>(b.row) = h.segment<3>(prev.row);
        continue;
      }
    }
    b.scale(s.segment(b.row, b.n), z.segment(b.row, b.n), mu, dual, H);
    if (!finiteEntries(H.data(), H.size()))
      throw Failure{};
    if (b.cone.kind == Kind::GenPower) {
      h.segment(b.row, b.n) = b.barrier.diagonal;
    } else if (b.expanded()) {
      h.segment(b.row, b.n).setConstant(b.eta * b.eta);
      h[b.row] *= .5 / b.w.squaredNorm();
    } else {
      h.segment(b.row, b.n) = H.diagonal();
    }
  }
}
void ConeSystem::correct(V &offset, Eigen::Ref<const V> z,
                         Eigen::Ref<const V> ds, Eigen::Ref<const V> dz,
                         double weight, double target) const {
  Eigen::Vector3d correction = Eigen::Vector3d::Zero();
  for (size_t k = 0; k < blocks.size(); ++k) {
    const auto &b = blocks[k];
    const int i = b.row;
    if (b.cone.kind == Kind::GenPower) {
      // Generalized power cones only use dual scaling.
      offset.segment(i, b.n) += target * b.barrier.power_grad;
    } else if (!b.symmetric()) {
      if (b.scaling == k ||
          ds.segment<3>(i) != ds.segment<3>(blocks[k - 1].row) ||
          dz.segment<3>(i) != dz.segment<3>(blocks[k - 1].row)) {
        const auto &barrier = blocks[b.scaling].barrier;
        correction = target * barrier.grad -
                     barrier.correction(b.cone, z.segment<3>(i), ds.segment<3>(i),
                                        weight * dz.segment<3>(i));
      }
      offset.segment<3>(i) += correction;
    } else {
      auto p = z.segment(i, b.n), u = ds.segment(i, b.n),
           v = dz.segment(i, b.n);
      // Only the first corrector scales the affine dual direction.
      offset.segment(i, b.n) += weight == 1 ? b.shift(p, u, v, target)
                                            : b.shift(p, u, weight * v, target);
    }
  }
}
double ConeSystem::limit(Eigen::Ref<const V> s, Eigen::Ref<const V> z,
                         Eigen::Ref<const V> ds, Eigen::Ref<const V> dz,
                         double step, double backtrack, bool refine) const {
  if (asymmetric && (onlyExponential || onlyPower)) {
    // All nonlinear cones have three rows. Use the compact row map
    // instead of traversing each block's full scaling workspace twice.
    step =
        std::min(step, 1 - std::sqrt(std::numeric_limits<double>::epsilon()));
    for (size_t i = 0; i < pattern.size(); ++i) {
      const int row = pattern[i].start;
      auto search = [&](const Eigen::Ref<const V> &p,
                        const Eigen::Ref<const V> &dp, bool dual) {
        auto accepts = [&](double alpha) {
          const Eigen::Vector3d v =
              p.segment<3>(row) + alpha * dp.segment<3>(row);
          return onlyExponential
                     ? Barrier::exponentialInterior(v, dual)
                     : blocks[i].barrier.interior(blocks[i].cone, v, dual);
        };
        double upper = step;
        for (int k = 0; k < 256 && step > 1e-15; ++k) {
          if (accepts(step)) {
            // Recover some of the distance lost to geometric backtracking
            // when many cones compete to limit the step. The previous trial
            // is infeasible. Retain the feasible endpoint of the bracket.
            // Each search only decreases the incoming step, so convexity
            // keeps earlier blocks feasible. Skip extra probes on tiny jobs.
            if (refine && k && pattern.size() >= 4) {
              for (int j = 0; j < 5; ++j) {
                const double trial = .5 * (step + upper);
                if (accepts(trial))
                  step = trial;
                else
                  upper = trial;
              }
            }
            return;
          }
          upper = step;
          step *= backtrack;
        }
        step = 0;
      };
      search(z, dz, true);
      search(s, ds, false);
    }
    return step;
  }
  for (bool sym : {true, false}) {
    if (!sym && asymmetric)
      step =
          std::min(step, 1 - std::sqrt(std::numeric_limits<double>::epsilon()));
    for (const auto &b : blocks)
      if (b.symmetric() == sym) {
        step = b.limit(z.segment(b.row, b.n), dz.segment(b.row, b.n), true,
                       step, backtrack);
        step = b.limit(s.segment(b.row, b.n), ds.segment(b.row, b.n), false,
                       step, backtrack);
      }
  }
  return step;
}
} // namespace clarabel::detail
