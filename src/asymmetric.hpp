#pragma once
#include "cones.hpp"
namespace clarabel::detail {
// Differential of the dual logarithmic barrier at the current iterate.
struct Barrier {
  double psi, phi;
  // Exponential and power cones both have exactly three entries.
  Eigen::Vector3d grad, dpsi, weights;
  Eigen::Matrix3d ddpsi, hess;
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
