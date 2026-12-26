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
          const std::vector<bool> &inequality = {})
      : d(V::Ones(q.size())), e(V::Ones(b.size())) {
    if (!opt.equilibrate_enable)
      return;
    // An equality whose largest coefficient exceeds 1/min_scale^2
    // cannot be brought to unit norm even with maximal row AND column
    // downscaling. Normalize large equations together before Ruiz so
    // these coefficients don't set the scale of all incident columns.
    // Track this change of units separately from the bounded Ruiz steps.
    V rowScale;
    const double limit = 1 / opt.equilibrate_min_scaling;
    if (opt.equilibrate_max_iter && limit > 1 &&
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
    auto scale = [&](double norm, double previous) {
      return std::clamp(previous / std::sqrt(norm > 0 ? norm : 1),
                        opt.equilibrate_min_scaling,
                        opt.equilibrate_max_scaling) /
             previous;
    };
    for (unsigned k = 0; k < opt.equilibrate_max_iter; ++k) {
      V dx = V::Zero(d.size()), de = V::Zero(e.size());
      for (int j = 0; j < A.cols(); ++j) {
        for (M::InnerIterator it(P, j); it; ++it)
          dx[j] = std::max(dx[j], std::abs(it.value()));
        for (M::InnerIterator it(A, j); it; ++it) {
          dx[j] = std::max(dx[j], std::abs(it.value()));
          de[it.row()] = std::max(de[it.row()], std::abs(it.value()));
        }
      }
      for (int i = 0; i < dx.size(); ++i)
        dx[i] = scale(dx[i], d[i]);
      for (int i = 0; i < de.size(); ++i)
        de[i] = scale(de[i], e[i]);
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
      if (norm > 0) {
        double c = std::clamp(cost / norm, opt.equilibrate_min_scaling,
                              opt.equilibrate_max_scaling) /
                   cost;
        P *= c;
        q *= c;
        cost *= c;
      }
    }
    if (rowScale.size())
      e.array() *= rowScale.array();
  }
};
} // namespace clarabel::detail
