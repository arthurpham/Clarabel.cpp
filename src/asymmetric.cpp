// Based on Clarabel.rs nonsymmetric_common, expcone, powcone and genpowcone.
// Copyright 2022 University of Oxford Control Group, Apache-2.0.
#include "asymmetric.hpp"
#include "kkt.hpp"
#include <Eigen/Geometry>
namespace clarabel::detail {
using V = Eigen::VectorXd;
using D = Eigen::MatrixXd;
using Cone = SupportedConeT<>;
// Compute omega(1 + p) - 1 directly. Near the boundary adding 1
// would round a small positive primal margin to zero.
double Barrier::omega_delta(double p) {
  if (p >= 0 && p <= 2) {
    // Approximate (u-p/2)/p^2 as a polynomial in x=p-1. To
    // reproduce the coefficients use x_k=cos(pi*(k+.5)/16),
    // u_k=W_0(exp(2+x_k))-1, and interpolate at these 16 nodes
    // with e.g. 75 decimal digits before rounding to binary64.
    constexpr double coeff[16] = {
        0.057145598997611416, -0.005352231200369664,
        0.00012099533785588731, 9.18380245350072e-05,
        -2.4169508790460418e-05, 3.0213675967692564e-06,
        4.895267112908436e-08, -1.2087990226367902e-07,
        3.044625254780013e-08, -3.581846317121659e-09,
        -2.2984574956497476e-10, 2.1131011585196345e-10,
        -5.0597964096645565e-11, 5.2861907322871326e-12,
        1.0085679246845976e-12, -4.4446322153166027e-13};
    const double x = p - 1, y = x * x;
    double even = coeff[14], odd = coeff[15];
    for (int i = 12; i >= 0; i -= 2) {
      even = even * y + coeff[i];
      odd = odd * y + coeff[i + 1];
    }
    return p * (.5 + p * (even + x * odd));
  }
  // Beyond the interpolation interval Newton converges quickly.
  const double t = 1 + p;
  double w = t;
  for (int i = 0; i < 20; ++i) {
    double dw = (w + std::log(w) - t) * w / (w + 1);
    w -= dw;
    if (std::abs(dw) < 1e-15 * w)
      break;
  }
  return w - 1;
}
namespace {
// Near the dual boundary compute z1 + x * (1 + log(w / x))
// with enough guard digits to preserve a small positive margin.
// Write w = 2^k m with m/x in [1/sqrt(2), sqrt(2)]. Then
// log(m/x) = 2 atanh(u), |u| <= 3 - sqrt(8). The series remainder
// after u^31 is below 4e-27. Keep the low parts of terms through
// u^11 and fold in the error of u via the derivative of atanh.
double dualMargin(double x, double w, double z1, double fast) {
  if (!(x > 1e-150 && x < 1e150 && w > 1e-150 && w < 1e150))
    return fast;
  int k;
  if (std::frexp(w / x, &k) < std::sqrt(.5))
    --k;
  const double m = std::ldexp(w, -k);
  const double sum = m + x, diff = m - x;
  const double err = std::min(m, x) - (sum - std::max(m, x));
  const double u = diff / sum, s = u * u;
  const double du = (std::fma(-u, sum, diff) - u * err) / sum;
  const double ds = std::fma(u, u, -s);
  double tail = 1. / 31, low = 0;
  for (int i = 29; i >= 3; i -= 2) {
    const double c = 1. / i;
    const double t = c + s * tail;
    if (i <= 11)
      low = (std::fma(-c, i, 1.) / i + std::fma(s, tail, c - t)) +
            (ds * tail + s * low);
    tail = t;
  }
  const double v = u * s;
  const double t = u + v * tail;
  const double dt = std::fma(v, tail, u - t) + v * low +
                    (std::fma(u, s, -v) + u * ds) * tail + du / (1 - s);
  // Split ln(2) so 1 + k*hi is exact.
  constexpr double hi = 0.6931471803691238, lo = 1.9082149292705877e-10;
  const double a = 1 + k * hi, b = 2 * t;
  const double h = a + b, r = h - a;
  const double l = ((a - (h - r)) + (b - r)) + k * lo + 2 * dt;
  // The step search uses the ordinary logarithm for membership. If
  // rounding puts the two tests on opposite sides, retain its positive
  // margin rather than using a nonpositive denominator in the Hessian.
  const double value = std::fma(x, h, z1) + x * l;
  return value > 0 ? value : fast;
}
double powerProduct(const Cone &c, double x, double y) {
  return std::exp(2 * (c.alpha[0] * std::log(x) + c.alpha[1] * std::log(y)));
}
double genPowerProduct(const Cone &c, Eigen::Ref<const V> z, bool dual) {
  double logp = 0;
  for (size_t i = 0; i < c.alpha.size(); ++i)
    logp += c.alpha[i] * std::log(z[i] / (dual ? c.alpha[i] : 1.));
  return std::exp(2 * logp);
}
Eigen::Vector3d primalGradient(const Cone &c, const Eigen::Vector3d &s) {
  Eigen::Vector3d g;
  if (c.kind == ConeKind::Exponential) {
    // u = omega(1+p) - 1 solves u + log(1+u) = p. Form the
    // margin before dividing to limit cancellation near p = 0.
    const double ratio = Barrier::logRatio(s[2], s[1]);
    // Use the same margin as the interior test unless the product
    // or subtraction could overflow at extreme scales.
    const double p = s[1] < 1e300 && std::abs(s[0]) < 1e300
                         ? (s[1] * ratio - s[0]) / s[1]
                         : ratio - s[0] / s[1];
    const double u = Barrier::omega_delta(p);
    g[0] = 1 / (u * s[1]);
    // log((1+u) s1/s2) = p - u - ratio. Keep the logarithm for
    // large p where p - u can lose precision.
    const double logterm = p <= 2 ? p - u - ratio
                                  : std::log((1 + u) * s[1] / s[2]);
    g[1] = g[0] * (1 + logterm) - 1 / s[1];
    g[2] = -(1 + u) / (u * s[2]);
  } else {
    double a = c.alpha[0], b = c.alpha[1], r = std::abs(s[2]);
    double x = 0;
    if (r > std::numeric_limits<double>::epsilon()) {
      double phi = powerProduct(c, s[0], s[1]);
      // Rationalize the initial guess to avoid cancellation for small r.
      x = 3 * r * (1 + phi / (std::sqrt(phi * phi + 3 * phi * r * r) + phi)) /
          (phi - r * r);
      const double logphi = std::log(phi);
      const double shiftA = (1 + a) / a, shiftB = (1 + b) / b;
      for (int it = 0; it < 100; ++it) {
        double v = x * r;
        double f = 2 * a * std::log(v + shiftA) + 2 * b * std::log(v + shiftB) -
                   logphi - std::log(x * x + 2 * x / r);
        double df = 2 * a * r / (v + shiftA) + 2 * b * r / (v + shiftB) -
                    2 * (v + 1) / (x * (v + 2));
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
bool Barrier::interior(const Cone &c, const Eigen::Vector3d &p,
                       bool dual) const {
  if (c.kind == ConeKind::Exponential)
    return exponentialInterior(p, dual);
  if (!(p[0] > 0 && p[1] > 0))
    return false;
  // Bound the weighted geometric mean by the weighted harmonic and
  // arithmetic means. Keep the original logarithmic test near either
  // bound, or when products might overflow or underflow.
  const double a = c.alpha[0], b = c.alpha[1];
  const double x = dual ? p[0] / a : p[0], y = dual ? p[1] / b : p[1];
  constexpr double guard = 1e-12;
  const double r = std::abs(p[2]);
  if (std::min(x, y) > 1e-150 && std::max(x, y) < 1e150) {
    if (r > (a * x + b * y) * (1 + guard))
      return false;
    if (r * (a * y + b * x) < x * y * (1 - guard))
      return true;
  } else {
    // At extreme scales both sides of the squared test can round to
    // infinity or zero. Avoid forming an overflowing dual head as well.
    if (r == 0)
      return true;
    if (std::isfinite(x) && std::isfinite(y))
      return a * logRatio(x, r) + b * logRatio(y, r) > 0;
    const double lx = dual ? logRatio(p[0], a) : std::log(p[0]);
    const double ly = dual ? logRatio(p[1], b) : std::log(p[1]);
    return a * lx + b * ly > std::log(r);
  }
  return powerProduct(c, x, y) > p[2] * p[2];
}
bool Barrier::power_interior(const Cone &c, Eigen::Ref<const V> p,
                             bool dual) const {
  int k = static_cast<int>(c.alpha.size());
  if (!(p.head(k).minCoeff() > 0))
    return false;
  const auto tail = p.tail(p.size() - k);
  const double product = genPowerProduct(c, p, dual);
  if (product >= std::numeric_limits<double>::min() && std::isfinite(product))
    return product > tail.squaredNorm();
  const double radius = tail.stableNorm();
  if (radius == 0)
    return true;
  double margin = 0;
  for (int i = 0; i < k; ++i) {
    const double w = c.alpha[i], head = dual ? p[i] / w : p[i];
    margin += w * (std::isfinite(head) ? logRatio(head, radius)
                                       : logRatio(p[i], w) - std::log(radius));
  }
  return margin > 0;
}
// Generalized power barrier Hessian H = mu*(D + pp' - qq' - rr').
// Pack sqrt(mu)*q and sqrt(mu)*r together, since q has only head entries
// and r only tail entries. The second column contains sqrt(mu)*p.
void Barrier::power_scale(const Cone &c, Eigen::Ref<const V> z, double mu,
                          D &qr_p) {
  const int n = int(z.size()), k = int(c.alpha.size());
  const double product = genPowerProduct(c, z, true);
  const double norm2 = z.tail(n - k).squaredNorm(), margin = product - norm2;
  if (!(margin > 0))
    throw Failure{};
  const double p0 = std::sqrt(product * .5 * (product + norm2));
  const double p1 = -2 * product / p0;
  const double q0 = std::sqrt(margin * .5 * product);
  const double r1 = 2 * std::sqrt(margin / (product + norm2));
  const double scale = std::sqrt(mu) / margin;
  power_grad.resize(n);
  diagonal.resize(n);
  qr_p.resize(n, 2);
  for (int i = 0; i < k; ++i) {
    double tau = 2 * c.alpha[i] / z[i];
    power_grad[i] = -tau * product / margin - (1 - c.alpha[i]) / z[i];
    diagonal[i] = -mu * power_grad[i] / z[i];
    qr_p(i, 0) = scale * q0 * tau;
    qr_p(i, 1) = scale * p0 * tau;
  }
  power_grad.tail(n - k) = (2 / margin) * z.tail(n - k);
  diagonal.tail(n - k).setConstant(2 * mu / margin);
  qr_p.col(0).tail(n - k) = scale * r1 * z.tail(n - k);
  qr_p.col(1).tail(n - k) = scale * p1 * z.tail(n - k);
}
Eigen::Matrix3d Barrier::scale(const Cone &c, const Eigen::Vector3d &s,
                               const Eigen::Vector3d &z, double mu, bool dual) {
  // F(z) = -log(psi(z)) - sum weights[i] log |z[i]|.
  if (c.kind == ConeKind::Exponential) {
    const double r = -z[0] / z[2];
    const double logR = logRatio(-z[0], z[2]);
    dpsi << logR, 1., r;
    psi = z[1] - z[0] + z[0] * logR;
    // Only pay for the compensated calculation when cancellation
    // can consume roughly half the significand.
    if (psi < -1e-7 * z[0])
      psi = dualMargin(-z[0], z[2], z[1], psi);
    const double a = -logR / psi, b = -1. / psi, d = -r / psi;
    const double iz0 = 1. / z[0], iz2 = 1. / z[2];
    const double z00 = z[0] * z[0], z22 = z[2] * z[2];
    grad << a - iz0, b, d - iz2;
    hess(0, 0) = a * a - iz0 / psi + 1. / z00;
    hess(1, 1) = b * b;
    hess(2, 2) = d * d - (z[0] / z22) / psi + 1. / z22;
    hess(0, 1) = hess(1, 0) = a * b;
    hess(1, 2) = hess(2, 1) = b * d;
    hess(0, 2) = hess(2, 0) = a * d + iz2 / psi;
  } else {
    weights.setZero();
    ddpsi.setZero();
    constexpr int k = 2;
    phi = powerProduct(c, z[0] / c.alpha[0], z[1] / c.alpha[1]);
    psi = phi - z[2] * z[2];
    dpsi = -2 * z;
    for (int i = 0; i < k; ++i) {
      dpsi[i] = 2 * c.alpha[i] * phi / z[i];
      weights[i] = 1 - c.alpha[i];
    }
    ddpsi.topLeftCorner<k, k>() =
        dpsi.head<k>() * dpsi.head<k>().transpose() / phi;
    ddpsi.diagonal().head<k>() -= dpsi.head<k>().cwiseQuotient(z.head<k>());
    ddpsi(2, 2) = -2;
    grad = -dpsi / psi;
    hess = grad * grad.transpose() - ddpsi / psi;
    for (int i = 0; i < 3; ++i)
      if (weights[i]) {
        grad[i] -= weights[i] / z[i];
        hess(i, i) += weights[i] / (z[i] * z[i]);
      }
  }
  if (dual)
    return mu * hess;
  Eigen::Vector3d gp = primalGradient(c, s);
  double sz = s.dot(z), local = sz / 3, mt = grad.dot(gp) / 3;
  Eigen::Vector3d ds = s + local * grad, dz = z + local * gp;
  const Eigen::Vector3d hgp = hess * gp;
  const double denom = gp.dot(hgp) - 3 * mt * mt, dsdz = ds.dot(dz);
  if (std::abs(local * mt - 1) > 1.49e-8 && std::abs(denom) > 2.22e-16 &&
      sz > 0 && dsdz > 0) {
    if (c.kind == ConeKind::Exponential) {
      // Projecting H away from span(z, gp) leaves rank one. With
      // axis orthogonal to that span, the remainder is exactly
      // axis * axis' / (axis' * inv(H) * axis). Evaluate the inverse
      // quadratic form as a sum of squares in the scaled coordinates
      // used by correction() to avoid subtracting large matrices.
      const Eigen::Vector3d axis = z.cross(gp);
      const double a = z[0] * (axis[0] - dpsi[0] * axis[1]);
      const double b = z[2] * (axis[2] - dpsi[2] * axis[1]);
      const double middle = psi * axis[1];
      const double sum = a + b, diff = a - b;
      const double quadratic = middle * middle +
          .5 * (sum * sum + diff * diff * (psi / (psi - 2 * z[0])));
      if (quadratic > 0 && std::isfinite(quadratic)) {
        const double weight = local / quadratic;
        if (weight > 0 && std::isfinite(weight))
          return s * s.transpose() / sz + ds * ds.transpose() / dsdz +
                 weight * axis * axis.transpose();
      }
    }
    Eigen::Vector3d tmp = mt * grad - hgp;
    double t = local * (hess - grad * grad.transpose() / 3 -
                        tmp * tmp.transpose() / denom)
                           .norm();
    Eigen::Vector3d axis = z.head<3>().cross(gp.head<3>()).normalized();
    return s * s.transpose() / sz + ds * ds.transpose() / dsdz +
           t * axis * axis.transpose();
  }
  return local * hess;
}
Eigen::Vector3d Barrier::correction(const Cone &c, const Eigen::Vector3d &z,
                                    const Eigen::Vector3d &ds,
                                    const Eigen::Vector3d &v) const {
  // Half the third derivative of F contracted with H^{-1} ds and v.
  if (c.kind == ConeKind::Exponential) {
    // Solve H*u=ds with H=dpsi*dpsi'/psi^2 + D. D is zero
    // on row 1. In coordinates u[i]/z[i] its (0,2) block has
    // eigenvalues 1 and 1-2*z[0]/psi for the sum and difference.
    const double a = z[0] * (ds[0] - dpsi[0] * ds[1]);
    const double b = z[2] * (ds[2] - dpsi[2] * ds[1]);
    const double delta = (a - b) / (psi - 2 * z[0]);
    const double split = z[0] * delta;
    const double u0 = a + split, u2 = b - split;
    const double v0 = v[0] / z[0], v2 = v[2] / z[2];
    // Row 1 gives dpsi.dot(u)/psi = psi*ds[1], so u[1] is
    // unnecessary. Compute (u0-u2)/psi as delta to avoid cancellation.
    const double du = psi * ds[1], dv = dpsi.dot(v) / psi;
    const double diff = (v0 - v2) / psi;
    const double g = split * diff - 2 * ds[1] * dv;
    const double h = du * diff + (dv + v2) * delta;
    Eigen::Vector3d eta;
    eta[0] = g * dpsi[0] + h + u0 * diff - 2 * u0 * v0 / z[0];
    eta[1] = g;
    eta[2] = (g + h + u2 * diff) * dpsi[2] - 2 * u2 * v2 / z[2];
    return .5 * eta;
  }
  // Explicit three-row Cholesky solve, as in Clarabel.rs. A failed pivot
  // drops the higher-order term, leaving the centering step intact.
  if (!(hess(0, 0) > 0))
    return Eigen::Vector3d::Zero();
  const double l00 = std::sqrt(hess(0, 0));
  const double l10 = hess(1, 0) / l00, l20 = hess(2, 0) / l00;
  const double d1 = hess(1, 1) - l10 * l10;
  if (!(d1 > 0))
    return Eigen::Vector3d::Zero();
  const double l11 = std::sqrt(d1);
  const double l21 = (hess(2, 1) - l20 * l10) / l11;
  const double d2 = hess(2, 2) - (l20 * l20 + l21 * l21);
  if (!(d2 > 0))
    return Eigen::Vector3d::Zero();
  const double l22 = std::sqrt(d2);
  const double y0 = ds[0] / l00;
  const double y1 = (ds[1] - l10 * y0) / l11;
  const double y2 = (ds[2] - (l20 * y0 + l21 * y1)) / l22;
  Eigen::Vector3d u, third;
  u[2] = y2 / l22;
  u[1] = (y1 - l21 * u[2]) / l11;
  u[0] = (y0 - (l10 * u[1] + l20 * u[2])) / l00;
  const double a = c.alpha[0];
  const double d = 4 * a * (2 * a - 1) * (1 - a) * phi *
                   (u[0] / z[0] - u[1] / z[1]) * (v[0] / z[0] - v[1] / z[1]);
  third << -d / z[0], d / z[1], 0;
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
