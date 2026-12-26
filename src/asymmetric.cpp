// Based on Clarabel.rs nonsymmetric_common, expcone, powcone and genpowcone.
// Copyright 2022 University of Oxford Control Group, Apache-2.0.
#include "asymmetric.hpp"
#include "kkt.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Geometry>
namespace clarabel::detail {
using V = Eigen::VectorXd;
using D = Eigen::MatrixXd;
using Cone = SupportedConeT<>;
namespace {
double expMargin(Eigen::Ref<const V> z) {
  return z[1] - z[0] + z[0] * std::log(-z[0] / z[2]);
}
double powerProduct(const Cone &c, Eigen::Ref<const V> z, bool dual) {
  double logp = 0;
  for (size_t i = 0; i < c.alpha.size(); ++i)
    logp += c.alpha[i] * std::log(z[i] / (dual ? c.alpha[i] : 1.));
  return std::exp(2 * logp);
}
Eigen::Vector3d primalGradient(const Cone &c, Eigen::Ref<const V> s) {
  Eigen::Vector3d g;
  if (c.kind == ConeKind::Exponential) {
    // Wright omega on [1,infinity), solving w + log(w) = t.
    double t = 1 - s[0] / s[1] + std::log(s[2] / s[1]), w = t;
    for (int i = 0; i < 20; ++i) {
      double dw = (w + std::log(w) - t) * w / (w + 1);
      w -= dw;
      if (std::abs(dw) < 1e-15 * w)
        break;
    }
    g[0] = 1 / ((w - 1) * s[1]);
    g[1] = g[0] * (1 + std::log(w * s[1] / s[2])) - 1 / s[1];
    g[2] = w / ((1 - w) * s[2]);
  } else {
    double a = c.alpha[0], b = c.alpha[1], r = std::abs(s[2]),
           phi = powerProduct(c, s, false);
    double x = 0;
    if (r > std::numeric_limits<double>::epsilon()) {
      // Rationalize the initial guess to avoid cancellation for small r.
      x = 3 * r * (1 + phi / (std::sqrt(phi * phi + 3 * phi * r * r) + phi)) /
          (phi - r * r);
      for (int it = 0; it < 100; ++it) {
        double v = x * r;
        double f = 2 * a * std::log(v + (1 + a) / a) +
                   2 * b * std::log(v + (1 + b) / b) - std::log(phi) -
                   std::log(x * x + 2 * x / r);
        double df = 2 * a * r / (v + (1 + a) / a) +
                    2 * b * r / (v + (1 + b) / b) - 2 * (v + 1) / (x * (v + 2));
        double step = -f / df;
        if (!(step > 1e-10 * x))
          break;
        x += step;
      }
    }
    g[2] = std::copysign(x, s[2]);
    for (int i = 0; i < 2; ++i)
      g[i] = -(1 + c.alpha[i] * (1 + x * r)) / s[i];
  }
  return g;
}
} // namespace
bool Barrier::interior(const Cone &c, Eigen::Ref<const V> p, bool dual) const {
  if (c.kind == ConeKind::Exponential) {
    if (!(p[2] > 0))
      return false;
    return dual ? (p[0] < 0 && expMargin(p) > 0)
                : (p[1] > 0 && p[1] * std::log(p[2] / p[1]) > p[0]);
  }
  int k = static_cast<int>(c.alpha.size());
  return p.head(k).minCoeff() > 0 &&
         powerProduct(c, p, dual) > p.tail(p.size() - k).squaredNorm();
}
// Generalized power barrier Hessian H = mu*(D + pp' - qq' - rr').
// Pack sqrt(mu)*q and sqrt(mu)*r together, since q has only head entries
// and r only tail entries. The second column contains sqrt(mu)*p.
D Barrier::power_scale(const Cone &c, Eigen::Ref<const V> z, double mu) {
  const int n = int(z.size()), k = int(c.alpha.size());
  const double product = powerProduct(c, z, true);
  const double norm2 = z.tail(n - k).squaredNorm(), margin = product - norm2;
  if (!(margin > 0))
    throw Failure{};
  const double p0 = std::sqrt(product * .5 * (product + norm2));
  const double p1 = -2 * product / p0;
  const double q0 = std::sqrt(margin * .5 * product);
  const double r1 = 2 * std::sqrt(margin / (product + norm2));
  const double scale = std::sqrt(mu) / margin;
  grad.resize(n);
  diagonal.resize(n);
  D qr_p(n, 2);
  for (int i = 0; i < k; ++i) {
    double tau = 2 * c.alpha[i] / z[i];
    grad[i] = -tau * product / margin - (1 - c.alpha[i]) / z[i];
    diagonal[i] = -mu * grad[i] / z[i];
    qr_p(i, 0) = scale * q0 * tau;
    qr_p(i, 1) = scale * p0 * tau;
  }
  grad.tail(n - k) = (2 / margin) * z.tail(n - k);
  diagonal.tail(n - k).setConstant(2 * mu / margin);
  qr_p.col(0).tail(n - k) = scale * r1 * z.tail(n - k);
  qr_p.col(1).tail(n - k) = scale * p1 * z.tail(n - k);
  return qr_p;
}
D Barrier::scale(const Cone &c, Eigen::Ref<const V> s, Eigen::Ref<const V> z,
                 double mu, bool dual) {
  if (c.kind == ConeKind::GenPower)
    return power_scale(c, z, mu);
  // F(z) = -log(psi(z)) - sum weights[i] log |z[i]|.
  int n = static_cast<int>(z.size());
  weights.setZero();
  ddpsi.setZero();

  if (c.kind == ConeKind::Exponential) {
    psi = expMargin(z);
    dpsi << std::log(-z[0] / z[2]), 1, -z[0] / z[2];
    ddpsi(0, 0) = 1 / z[0];
    ddpsi(0, 2) = ddpsi(2, 0) = -1 / z[2];
    ddpsi(2, 2) = z[0] / (z[2] * z[2]);
    weights << 1, 0, 1;
  } else {
    int k = static_cast<int>(c.alpha.size());
    phi = powerProduct(c, z, true);
    psi = phi - z.tail(n - k).squaredNorm();
    dpsi = -2 * z;
    for (int i = 0; i < k; ++i) {
      dpsi[i] = 2 * c.alpha[i] * phi / z[i];
      weights[i] = 1 - c.alpha[i];
    }
    ddpsi.topLeftCorner(k, k) = dpsi.head(k) * dpsi.head(k).transpose() / phi;
    ddpsi.diagonal().head(k) -= dpsi.head(k).cwiseQuotient(z.head(k));
    ddpsi.diagonal().tail(n - k).setConstant(-2);
  }
  grad = -dpsi / psi;
  hess = grad * grad.transpose() - ddpsi / psi;
  for (int i = 0; i < n; ++i)
    if (weights[i]) {
      grad[i] -= weights[i] / z[i];
      hess(i, i) += weights[i] / (z[i] * z[i]);
    }
  if (dual)
    return mu * hess;
  Eigen::Vector3d gp = primalGradient(c, s);
  double sz = s.dot(z), local = sz / 3, mt = grad.dot(gp) / 3;
  Eigen::Vector3d ds = s + local * grad, dz = z + local * gp;
  double denom = gp.dot(hess * gp) - 3 * mt * mt;
  if (std::abs(local * mt - 1) > 1.49e-8 && std::abs(denom) > 2.22e-16 &&
      sz > 0 && ds.dot(dz) > 0) {
    Eigen::Vector3d tmp = mt * grad - hess * gp;
    double t = local * (hess - grad * grad.transpose() / 3 -
                        tmp * tmp.transpose() / denom)
                           .norm();
    Eigen::Vector3d axis = z.head<3>().cross(gp.head<3>()).normalized();
    return s * s.transpose() / sz + ds * ds.transpose() / ds.dot(dz) +
           t * axis * axis.transpose();
  }
  return local * hess;
}
V Barrier::correction(const Cone &c, Eigen::Ref<const V> z,
                      Eigen::Ref<const V> ds, Eigen::Ref<const V> v) const {
  if (c.kind == ConeKind::GenPower)
    return V::Zero(z.size());
  Eigen::LLT<Eigen::Matrix3d> chol(hess);
  if (chol.info() != Eigen::Success)
    return V::Zero(3);
  // Half the third derivative of F contracted with H^{-1} ds and dz.
  Eigen::Vector3d u = chol.solve(ds), third;
  if (c.kind == ConeKind::Exponential) {
    double r = z[2] * z[2];
    third << -u[0] * v[0] / (z[0] * z[0]) + u[2] * v[2] / r, 0,
        (u[2] * v[0] + u[0] * v[2] - 2 * z[0] * u[2] * v[2] / z[2]) / r;
  } else {
    double a = c.alpha[0];
    double d = 4 * a * (2 * a - 1) * (1 - a) * phi *
               (u[0] / z[0] - u[1] / z[1]) * (v[0] / z[0] - v[1] / z[1]);
    third << -d / z[0], d / z[1], 0;
  }
  double du = dpsi.dot(u) / psi, dv = dpsi.dot(v) / psi;
  Eigen::Vector3d eta = ((u.dot(ddpsi * v) / psi - 2 * du * dv) * dpsi +
                         ddpsi * (du * v + dv * u) - third) /
                        psi;
  for (int i = 0; i < 3; ++i)
    if (weights[i])
      eta[i] -= 2 * weights[i] * u[i] * v[i] / (z[i] * z[i] * z[i]);
  return eta * .5;
}
} // namespace clarabel::detail
