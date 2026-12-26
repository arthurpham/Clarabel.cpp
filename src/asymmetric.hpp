#pragma once
#include "cones.hpp"
namespace clarabel::detail {
// Differential of the dual logarithmic barrier at the current iterate.
struct Barrier {
  double psi, phi;
  Eigen::VectorXd grad, diagonal;
  Eigen::Vector3d dpsi, weights;
  Eigen::MatrixXd power_scale(const SupportedConeT<> &,
                              Eigen::Ref<const Eigen::VectorXd> z, double mu);
  Eigen::Matrix3d ddpsi, hess;
  bool interior(const SupportedConeT<> &, Eigen::Ref<const Eigen::VectorXd>,
                bool dual) const;
  Eigen::MatrixXd scale(const SupportedConeT<> &,
                        Eigen::Ref<const Eigen::VectorXd> s,
                        Eigen::Ref<const Eigen::VectorXd> z, double mu,
                        bool dual);
  Eigen::VectorXd correction(const SupportedConeT<> &,
                             Eigen::Ref<const Eigen::VectorXd> z,
                             Eigen::Ref<const Eigen::VectorXd> ds,
                             Eigen::Ref<const Eigen::VectorXd> dz) const;
};
} // namespace clarabel::detail
