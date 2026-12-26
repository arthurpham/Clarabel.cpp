#pragma once
#include "cones.hpp"
namespace clarabel::detail {
// Differential of the dual logarithmic barrier at the current iterate.
struct Barrier {
  double psi, phi;
  Eigen::VectorXd dpsi, grad, weights, diagonal;
  Eigen::MatrixXd power_scale(const SupportedConeT<> &,
                              const Eigen::VectorXd &z, double mu);
  Eigen::MatrixXd ddpsi, hess;
  bool interior(const SupportedConeT<> &, const Eigen::VectorXd &,
                bool dual) const;
  Eigen::MatrixXd scale(const SupportedConeT<> &, const Eigen::VectorXd &s,
                        const Eigen::VectorXd &z, double mu, bool dual);
  Eigen::VectorXd correction(const SupportedConeT<> &, const Eigen::VectorXd &z,
                             const Eigen::VectorXd &ds,
                             const Eigen::VectorXd &dz) const;
};
} // namespace clarabel::detail
