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
    Eigen::MatrixXd R, Rinv;
    V lambda, w;
    double eta = 1;
    bool expanded() const {
      return cone.kind == ConeKind::SecondOrder && n > 4;
    }
    bool symmetric() const;
    Eigen::MatrixXd scale(const V &s, const V &z, double mu, bool dual);
    V shift(const V &z, const V &ds, const V &dz, double target) const;
    double limit(const V &p, const V &dp, bool dual, double step,
                 double backtrack) const;
  };
  std::vector<Block> blocks;
  std::vector<KKTBlock> pattern;
  std::vector<Eigen::MatrixXd> values;
  bool asymmetric = false, dual = false;
  void setup(const std::vector<SupportedConeT<>> &, M &A, V &b, V &e, V &h,
             int &degree);
  void initialize(V &s, V &z) const;
  void scale(const V &s, const V &z, V &h, double mu);
  void correct(V &offset, const V &z, const V &ds, const V &dz, double weight,
               double target) const;
  void delta(V &ds, const V &offset, const V &dz) const;
  double limit(const V &s, const V &z, const V &ds, const V &dz, double step,
               double backtrack) const;
};
} // namespace clarabel::detail
