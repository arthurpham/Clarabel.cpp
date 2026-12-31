#pragma once
#include "cones.hpp"
#include <cmath>
#include <limits>
namespace clarabel::detail {
// Differential of the dual logarithmic barrier at the current iterate.
struct Barrier {
  static double omega_delta(double p);
  double psi, phi;
  // Exponential and power cones both have exactly three entries.
  Eigen::Vector3d grad, dpsi, weights;
  Eigen::Matrix3d ddpsi, hess;
  static double logRatio(double a, double b) {
    const double ratio = a / b;
    return ratio >= std::numeric_limits<double>::min() && std::isfinite(ratio)
               ? std::log(ratio)
               : std::log(a) - std::log(b);
  }
  static bool exponentialLowerBound(const Eigen::Vector3d &p, bool dual) {
    const double y = dual ? -p[0] : p[1], w = p[2];
    // From log(w/y) >= 1 - y/w, certify strict membership well
    // inside either cone without a division or logarithm. Retain the
    // original test near the bound and at extreme scales.
    if (y > 1e-150 && y < 1e150 && w > 1e-150 && w < 1e150) {
      const double lhs = dual ? p[1] + (2 - 1e-12) * y
                              : (1 - 1e-12) * y - p[0];
      if (lhs < 1e150 && lhs > 0 && lhs * w > y * y)
        return true;
    }
    return false;
  }
  static bool exponentialInterior(const Eigen::Vector3d &p, bool dual) {
    const double y = dual ? -p[0] : p[1], w = p[2];
    if (!(y > 0 && w > 0))
      return false;
    if (exponentialLowerBound(p, dual))
      return true;
    return dual ? p[1] - p[0] + p[0] * logRatio(y, w) > 0
                : y * logRatio(w, y) > p[0];
  }
  bool interior(const SupportedConeT<> &, const Eigen::Vector3d &,
                bool dual) const;
  Eigen::Matrix3d scale(const SupportedConeT<> &, const Eigen::Vector3d &s,
                        const Eigen::Vector3d &z, double mu, bool dual);
  Eigen::Vector3d correction(const SupportedConeT<> &, const Eigen::Vector3d &z,
                             const Eigen::Vector3d &ds,
                             const Eigen::Vector3d &dz) const;
  // Generalized powers have a variable number of entries.
  Eigen::VectorXd power_grad, diagonal;
  bool power_interior(const SupportedConeT<> &,
                      Eigen::Ref<const Eigen::VectorXd>, bool dual) const;
  void power_scale(const SupportedConeT<> &,
                   Eigen::Ref<const Eigen::VectorXd> z, double mu,
                   Eigen::MatrixXd &qr_p);
};
} // namespace clarabel::detail
