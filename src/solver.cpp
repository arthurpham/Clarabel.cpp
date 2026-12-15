// Adapted from Clarabel.rs default solver, Copyright 2022 University of
// Oxford Control Group, Apache-2.0. Specialized to polyhedral cones in C++.
#include "kkt.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
namespace clarabel {
using namespace detail;
using Status = SolverStatus;
namespace {
bool finite(const M &a) {
  return Eigen::Map<const V>(a.valuePtr(), a.nonZeros()).allFinite();
}
double inf(const V &a) { return a.size() ? a.lpNorm<Eigen::Infinity>() : 0; }
struct Scaling {
  V d, e;
  double cost = 1;
  Scaling(M &P, V &q, M &A, V &b, const DefaultSettings<> &opt)
      : d(V::Ones(q.size())), e(V::Ones(b.size())) {
    if (!opt.equilibrate_enable)
      return;
    auto scale = [&](double norm, double previous) {
      return std::clamp(previous / std::sqrt(norm > 0 ? norm : 1),
                        opt.equilibrate_min_scaling,
                        opt.equilibrate_max_scaling) /
             previous;
    };
    for (unsigned k = 0; k < opt.equilibrate_max_iter; ++k) {
      V dx = V::Zero(d.size()), de = V::Zero(e.size());
      for (int j = 0; j < A.cols(); ++j) {
        for (M::InnerIterator it(P, j); it; ++it)
          dx[j] = std::max(dx[j], std::abs(it.value()));
        for (M::InnerIterator it(A, j); it; ++it) {
          dx[j] = std::max(dx[j], std::abs(it.value()));
          de[it.row()] = std::max(de[it.row()], std::abs(it.value()));
        }
      }
      for (int i = 0; i < dx.size(); ++i)
        dx[i] = scale(dx[i], d[i]);
      for (int i = 0; i < de.size(); ++i)
        de[i] = scale(de[i], e[i]);
      d.array() *= dx.array();
      e.array() *= de.array();
      q.array() *= dx.array();
      b.array() *= de.array();
      double total = 0;
      for (int j = 0; j < A.cols(); ++j) {
        double norm = 0;
        for (M::InnerIterator it(P, j); it; ++it) {
          it.valueRef() *= dx[j] * dx[it.row()];
          norm = std::max(norm, std::abs(it.value()));
        }
        total += norm;
        for (M::InnerIterator it(A, j); it; ++it)
          it.valueRef() *= dx[j] * de[it.row()];
      }
      double norm = std::max(total / q.size(), inf(q));
      if (norm > 0) {
        double c = std::clamp(cost / norm, opt.equilibrate_min_scaling,
                              opt.equilibrate_max_scaling) /
                   cost;
        P *= c;
        q *= c;
        cost *= c;
      }
    }
  }
};
struct Step {
  V x, z, s;
  double tau, kappa, alpha;
};
} // namespace
template <>
DefaultSolver<double>::DefaultSolver(
    const M &p, const V &linear, const M &a, const V &rhs,
    const std::vector<SupportedConeT<double>> &cones, DefaultSettings<> opt)
    : A(a), q(linear), b(rhs), x(V::Zero(q.size())), z(V::Zero(b.size())), s(z),
      settings(opt) {
  if (!q.size() || p.cols() != q.size() || p.rows() != q.size() ||
      A.cols() != q.size() || A.rows() != b.size())
    throw std::invalid_argument("QP dimensions");
  for (auto cone : cones) {
    if (cone.dim > size_t(b.size()) - inequality.size())
      throw std::invalid_argument("cone size");
    inequality.insert(inequality.end(), cone.dim, !cone.equality);
  }
  if (inequality.size() != size_t(b.size()))
    throw std::invalid_argument("cone coverage");
  A.makeCompressed();
  P = p.selfadjointView<Eigen::Upper>();
  if (!finite(P) || !finite(A) || !q.allFinite() || !b.allFinite())
    throw std::invalid_argument("nonfinite QP data");
  if (!(opt.max_step_fraction > 0 && opt.max_step_fraction < 1 &&
        opt.equilibrate_min_scaling > 0 && opt.equilibrate_min_scaling <= 1 &&
        opt.equilibrate_max_scaling >= 1 && opt.max_threads <= 1))
    throw std::invalid_argument("invalid solver settings");
  for (double value :
       {opt.tol_feas, opt.tol_gap_abs, opt.tol_gap_rel, opt.tol_infeas_abs,
        opt.tol_infeas_rel, opt.reduced_tol_feas, opt.reduced_tol_gap_abs,
        opt.reduced_tol_gap_rel, opt.static_regularization_constant,
        opt.static_regularization_proportional, opt.dynamic_regularization_eps,
        opt.dynamic_regularization_delta, opt.iterative_refinement_abstol,
        opt.iterative_refinement_reltol}) {
    if (!std::isfinite(value) || value < 0)
      throw std::invalid_argument("invalid tolerance or regularization");
  }
  if (!(opt.tol_ktratio > 0 && opt.tol_ktratio < 1 &&
        std::isfinite(opt.equilibrate_max_scaling)))
    throw std::invalid_argument("invalid scaling or kappa/tau tolerance");
}
template <> void DefaultSolver<double>::solve() {
  auto start = std::chrono::steady_clock::now();
  stats = {};
  auto &I = stats;
  const auto &o = settings;
  const int n = q.size(), m = b.size();
  M H = P, B = A;
  V g = q, f = b;
  Scaling sc(H, g, B, f, o);
  KKT kkt(H, B, o, I);
  V h = V::Zero(m), constant(n + m);
  constant << -g, f;
  int degree = 1;
  for (int i = 0; i < m; ++i)
    if (inequality[i]) {
      h[i] = 1;
      ++degree;
    }
  x.setZero();
  s.setZero();
  z.setZero();
  double objectiveScale = 1;
  auto meetsTolerance = [&](double feasibility, double absolute,
                            double relative) {
    // A small gap can hide a large slack-multiplier product when the
    // constraint residual is tiny but its multiplier is large.
    return I.ktratio <= 1 &&
           std::max(I.res_primal, I.res_dual) <= feasibility &&
           std::max(I.gap_abs, s.dot(z)) <=
               std::max(absolute, relative * objectiveScale);
  };
  try {
    kkt.factor(h);
    V init = kkt.solve(constant);
    V X = init.head(n), Z = init.tail(m), S = -Z;
    double shiftS = 0, shiftZ = 0;
    for (int i = 0; i < m; ++i)
      if (inequality[i]) {
        shiftS = std::max(shiftS, 1 - S[i]);
        shiftZ = std::max(shiftZ, 1 - Z[i]);
      }
    for (int i = 0; i < m; ++i)
      if (inequality[i]) {
        S[i] += shiftS;
        Z[i] += shiftZ;
      } else
        S[i] = 0;
    double tau = 1, kappa = 1;
    for (;; ++I.iterations) {
      if (!(tau > 0 && kappa > 0))
        throw Failure{};
      x = sc.d.cwiseProduct(X) / tau;
      s = S.cwiseQuotient(sc.e) / tau;
      z = sc.e.cwiseProduct(Z) / (tau * sc.cost);
      V px = P * x, ax = A * x + s, atz = A.transpose() * z;
      double quad = .5 * x.dot(px), qx = q.dot(x), bz = b.dot(z);
      I.cost_primal = quad + qx;
      I.cost_dual = -quad - bz;
      I.gap_abs = std::abs(I.cost_primal - I.cost_dual);
      objectiveScale = std::max(
          1., std::min(std::abs(I.cost_primal), std::abs(I.cost_dual)));
      I.gap_rel = I.gap_abs / objectiveScale;
      I.res_primal = inf(ax - b) / std::max(1., inf(b) + inf(x) + inf(s));
      I.res_dual = inf(px + q + atz) / std::max(1., inf(q) + inf(x) + inf(z));
      I.ktratio = kappa / tau;
      if (!std::isfinite(I.res_primal + I.res_dual + I.gap_abs + I.ktratio))
        throw Failure{};
      if (o.verbose)
        std::cout << I.iterations << " primal " << I.res_primal << " dual "
                  << I.res_dual << " gap " << I.gap_abs << '\n';
      if (meetsTolerance(o.tol_feas, o.tol_gap_abs, o.tol_gap_rel)) {
        I.status = Status::Solved;
        break;
      }
      // Normalize separating rays to b'z = -1 or q'x = -1.
      // As in Clarabel.rs, allow transient large ratios during convergence.
      // Check rays in both equilibrated and original coordinates. A large
      // linear cost can mask nonzero curvature after normalizing by -q'x.
      if (I.ktratio > 1000 / o.tol_ktratio) {
        const double fz = f.dot(Z), gx = g.dot(X);
        if (fz < -o.tol_infeas_abs &&
            inf(B.transpose() * Z) <= -fz * o.tol_infeas_rel &&
            inf(atz) <= -bz * o.tol_infeas_rel) {
          I.status = Status::PrimalInfeasible;
          z /= -bz;
          x.setZero();
          s.setZero();
        } else if (gx < -o.tol_infeas_abs &&
                   std::max(inf(H * X), inf(B * X + S)) <=
                       -gx * o.tol_infeas_rel &&
                   std::max(inf(px), inf(ax)) <= -qx * o.tol_infeas_rel) {
          I.status = Status::DualInfeasible;
          x /= -qx;
          s /= -qx;
          z.setZero();
        }
        if (I.status != Status::Unsolved) {
          I.cost_primal = I.cost_dual = NAN;
          break;
        }
      }
      if (I.iterations >= o.max_iter) {
        I.status = Status::MaxIterations;
        break;
      }
      for (int i = 0; i < m; ++i)
        if (inequality[i]) {
          if (!(S[i] > 0 && Z[i] > 0))
            throw Failure{};
          h[i] = S[i] / Z[i];
        }
      kkt.factor(h);
      V w = kkt.solve(constant), wx = w.head(n), wz = w.tail(m);
      V HX = H * X, rx = -HX - B.transpose() * Z - tau * g,
        rz = B * X + S - tau * f;
      double rt = g.dot(X) + f.dot(Z) + kappa + X.dot(HX) / tau;
      double mu = (S.dot(Z) + tau * kappa) / degree;
      // Eliminate the homogeneous scalar via the Schur complement.
      // Both Newton steps share the constant solve and denominator.
      V diff = X / tau - wx;
      double den = kappa / tau - g.dot(wx) - f.dot(wz) + diff.dot(H * diff) -
                   wx.dot(H * wx);
      auto direction = [&](double sigma, const Step *pred) {
        V offset = S;
        double tk = tau * kappa;
        if (pred) {
          double weight = I.iterations ? 1 : pred->alpha;
          tk += weight * pred->tau * pred->kappa - sigma * mu;
          for (int i = 0; i < m; ++i)
            if (inequality[i])
              offset[i] +=
                  (weight * pred->s[i] * pred->z[i] - sigma * mu) / Z[i];
        }
        V rhs(n + m);
        rhs << (1 - sigma) * rx, offset - (1 - sigma) * rz;
        V v = kkt.solve(rhs);
        Step d;
        d.tau = ((1 - sigma) * rt - tk / tau + g.dot(v.head(n)) +
                 f.dot(v.tail(m)) + 2 * HX.dot(v.head(n)) / tau) /
                den;
        d.kappa = -(tk + kappa * d.tau) / tau;
        d.x = v.head(n) + d.tau * wx;
        d.z = v.tail(m) + d.tau * wz;
        d.s = -offset - h.cwiseProduct(d.z);
        if (!std::isfinite(d.tau + d.kappa) || !d.x.allFinite() ||
            !d.s.allFinite() || !d.z.allFinite())
          throw Failure{};
        d.alpha = 1;
        auto limit = [&](double val, double delta) {
          if (delta < 0)
            d.alpha = std::min(d.alpha, -val / delta);
        };
        limit(tau, d.tau);
        limit(kappa, d.kappa);
        for (int i = 0; i < m; ++i)
          if (inequality[i]) {
            limit(S[i], d.s[i]);
            limit(Z[i], d.z[i]);
          }
        return d;
      };
      Step affine = direction(0, nullptr);
      Step d = direction(std::pow(1 - affine.alpha, 3), &affine);
      double a = o.max_step_fraction * d.alpha;
      X += a * d.x;
      Z += a * d.z;
      S += a * d.s;
      tau += a * d.tau;
      kappa += a * d.kappa;
    }
  } catch (Failure &) {
    I.status = Status::NumericalError;
  }
  if ((I.status == Status::MaxIterations ||
       I.status == Status::NumericalError) &&
      I.iterations > 0 &&
      meetsTolerance(o.reduced_tol_feas, o.reduced_tol_gap_abs,
                     o.reduced_tol_gap_rel))
    I.status = Status::AlmostSolved;
  I.solve_time =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
}
} // namespace clarabel
