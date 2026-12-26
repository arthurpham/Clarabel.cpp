// Adapted from Clarabel.rs, Copyright 2022 University of Oxford Control
// Group, Apache-2.0.
#pragma once
#include "kkt.hpp"
#include <algorithm>
#include <cmath>
namespace clarabel::detail {
struct Scaling {
  V d, e;
  double cost = 1;
  bool balanced = false;
  Scaling(M &P, V &q, M &A, V &b, const DefaultSettings<> &opt,
          const std::vector<bool> &inequality = {},
          bool rowOnly = false)
      : d(V::Ones(q.size())), e(V::Ones(b.size())) {
    if (!opt.equilibrate_enable || !opt.equilibrate_max_iter)
      return;
    if (rowOnly) {
      // A Ruiz column multiplier can swamp the original curvature
      // along weakly constrained directions. On restart leave primal
      // variables and the objective in their original units and reduce
      // only the rows whose largest coefficient exceeds one.
      for (int j = 0; j < A.cols(); ++j)
        for (M::InnerIterator it(A, j); it; ++it)
          e[it.row()] = std::max(e[it.row()], std::abs(it.value()));
      e = e.cwiseInverse();
      b.array() *= e.array();
      for (int j = 0; j < A.cols(); ++j)
        for (M::InnerIterator it(A, j); it; ++it)
          it.valueRef() *= e[it.row()];
      return;
    }
    // An equality whose largest coefficient exceeds 1/min_scale^2
    // cannot be brought to unit norm even with maximal row AND column
    // downscaling. Normalize large equations together before Ruiz so
    // these coefficients don't set the scale of all incident columns.
    // Track this change of units separately from the bounded Ruiz steps.
    V rowScale;
    const double limit = 1 / opt.equilibrate_min_scaling;
    if (limit > 1 &&
        std::find(inequality.begin(), inequality.end(), false) !=
            inequality.end() &&
        A.nonZeros() &&
        Eigen::Map<const V>(A.valuePtr(), A.nonZeros())
                .lpNorm<Eigen::Infinity>() > limit * limit) {
      V norms = V::Zero(A.rows());
      for (int j = 0; j < A.cols(); ++j)
        for (M::InnerIterator it(A, j); it; ++it)
          if (!inequality[it.row()])
            norms[it.row()] = std::max(norms[it.row()], std::abs(it.value()));
      if (norms.maxCoeff() > limit * limit) {
        rowScale = norms.cwiseMax(1.).cwiseInverse();
        b.array() *= rowScale.array();
        for (int j = 0; j < A.cols(); ++j)
          for (M::InnerIterator it(A, j); it; ++it)
            it.valueRef() *= rowScale[it.row()];
      }
    }
    auto scale = [&](V &delta, const V &previous) {
      // Handle empty rows and columns as unit norms before taking roots.
      auto x = delta.array();
      // Keep Eigen's scalar select out of the vectorized square roots
      // and divisions. Most matrices have no empty rows or columns.
      if (x.size() && !(x.minCoeff() > 0.))
        x = (x > 0.).select(x, 1.);
      x = (previous.array() / x.sqrt())
              .max(opt.equilibrate_min_scaling)
              .min(opt.equilibrate_max_scaling) /
          previous.array();
    };
    V dx(d.size()), de(e.size());
    for (unsigned k = 0; k < opt.equilibrate_max_iter; ++k) {
      de.setZero();
      for (int j = 0; j < A.cols(); ++j) {
        double norm = 0;
        for (M::InnerIterator it(P, j); it; ++it)
          norm = std::max(norm, std::abs(it.value()));
        for (M::InnerIterator it(A, j); it; ++it) {
          norm = std::max(norm, std::abs(it.value()));
          de[it.row()] = std::max(de[it.row()], std::abs(it.value()));
        }
        dx[j] = norm;
      }
      scale(dx, d);
      scale(de, e);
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
      double norm = std::max(total / q.size(), q.lpNorm<Eigen::Infinity>());
      double c = 1;
      if (norm > 0) {
        c = std::clamp(cost / norm, opt.equilibrate_min_scaling,
                       opt.equilibrate_max_scaling) /
            cost;
        P *= c;
        q *= c;
        cost *= c;
      }
      // Only an exact fixed point can safely skip the remaining passes.
      if (c == 1. && (dx.array() == 1.).all() && (de.array() == 1.).all())
        break;
    }
    if (rowScale.size())
      e.array() *= rowScale.array();
    if (!inequality.empty() && P.nonZeros() && b.size())
      balanceRhs(P, q, b, opt, inequality);
  }

private:
  // Ruiz equilibrates the matrix. Large right-hand sides can still leave
  // a badly scaled initial point for the homogeneous embedding.
  void balanceRhs(M &P, V &q, V &b, const DefaultSettings<> &opt,
                  const std::vector<bool> &inequality) {
    const double rhs = b.lpNorm<Eigen::Infinity>();
    const double threshold = std::sqrt(opt.equilibrate_max_scaling);
    if (!(rhs > threshold))
      return;
    bool equations = false, bounds = false, homogeneous = true;
    for (int i = 0; i < b.size(); ++i) {
      if (inequality[i]) {
        bounds = true;
        homogeneous &= b[i] >= 0;
      } else {
        equations = true;
        homogeneous &= std::abs(b[i]) <= opt.tol_feas;
      }
    }
    if (!equations || !bounds)
      return;
    const double peak = P.coeffs().abs().maxCoeff();
    if (!(peak > 0))
      return;
    const double cap = std::min(opt.equilibrate_max_scaling / d.maxCoeff(),
                                e.minCoeff() / opt.equilibrate_min_scaling);
    // x = t y, constraint rows divided by t, so A is unchanged. For
    // homogeneous equations divide the cost by t as well to balance the
    // Hessian and bounds. If the quadratic term is weak, keep the cost
    // multiplier and damp the change of units to limit Hessian growth.
    // If even the scaled RHS admits unit-size errors at the requested
    // tolerance, retain the original Ruiz scaling.
    if (homogeneous && rhs > opt.equilibrate_max_scaling) {
      const double t = std::min({std::sqrt(rhs / peak), cap,
                                 cost / opt.equilibrate_min_scaling});
      if (t > 1 && std::isfinite(t) && (rhs / t) * opt.tol_feas <= 1) {
        P *= t;
        balanced = true;
        b /= t;
        d *= t;
        e /= t;
        cost /= t;
      }
    } else if (peak * threshold < q.lpNorm<Eigen::Infinity>()) {
      const double t = std::min(std::sqrt(std::sqrt(rhs)), cap);
      if (t > 1 && std::isfinite(t) && (rhs / t) * opt.tol_feas <= 1) {
        P *= t * t;
        q *= t;
        balanced = true;
        b /= t;
        d *= t;
        e /= t;
      }
    }
  }
};
} // namespace clarabel::detail
