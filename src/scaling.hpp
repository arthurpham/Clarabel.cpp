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
  }
};
} // namespace clarabel::detail
