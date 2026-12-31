#pragma once
#include "asymmetric.hpp"
#include "kkt.hpp"
namespace clarabel::detail {
// Only nonpolyhedral blocks need workspace. Linear rows keep their
// diagonal representation even in mixed problems.
struct ConeSystem {
  struct Block {
    const SupportedConeT<> &cone;
    int row, n;
    Barrier barrier;
    // Index of the block that computed this iteration's scaling.
    size_t scaling = 0;
    Eigen::MatrixXd R, Rinv;
    V lambda, w;
    double eta = 1;
    Block(const SupportedConeT<> &spec, int start)
        : cone(spec), row(start), n(static_cast<int>(spec.dim)) {}
    bool expanded() const {
      return cone.kind == ConeKind::SecondOrder && n > 4;
    }
    bool symmetric() const;
    void scale(Eigen::Ref<const V> s, Eigen::Ref<const V> z, double mu,
               bool dual, Eigen::MatrixXd &H);
    V shift(Eigen::Ref<const V> z, Eigen::Ref<const V> ds,
            Eigen::Ref<const V> dz, double target) const;
    double limit(Eigen::Ref<const V> p, Eigen::Ref<const V> dp, bool dual,
                 double step, double backtrack) const;
  };
  std::vector<Block> blocks;
  std::vector<KKTBlock> pattern;
  std::vector<Eigen::MatrixXd> values;
  bool asymmetric = false, dual = false, onlyExponential = true;
  bool onlyPower = true;
  static bool verify(const std::vector<SupportedConeT<>> &cones, const V &s,
                     const V &z, const V &implied, double tol, double gap,
                     bool completePSD = true);
  static bool nonlinearDualInterior(const std::vector<SupportedConeT<>> &cones,
                                    const V &z);
  void setup(const std::vector<SupportedConeT<>> &, M &A, V &b, V &e, V &h,
             int &degree);
  void initialize(V &s, V &z) const;
  void scale(Eigen::Ref<const V> s, Eigen::Ref<const V> z, V &h, double mu);
  void correct(V &offset, Eigen::Ref<const V> z, Eigen::Ref<const V> ds,
               Eigen::Ref<const V> dz, double weight, double target) const;
  double limit(Eigen::Ref<const V> s, Eigen::Ref<const V> z,
               Eigen::Ref<const V> ds, Eigen::Ref<const V> dz, double step,
               double backtrack, bool refine = false) const;
};
} // namespace clarabel::detail
