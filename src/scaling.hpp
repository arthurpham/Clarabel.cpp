// Adapted from Clarabel.rs, Copyright 2022 University of Oxford Control
// Group, Apache-2.0.
#pragma once
#include "kkt.hpp"
#include <algorithm>
#include <cmath>
namespace clarabel::detail {
// Normalize rows with powers of two to avoid introducing new
// rounding in the original coefficients. Limit both the multiplier
// and its inverse for rows near the ends of the exponent range.
inline double rowMultiplier(double norm) {
  constexpr int limit = 1 - std::numeric_limits<double>::min_exponent;
  return norm > 0.
             ? std::ldexp(1., std::clamp(-std::ilogb(norm), -limit, limit))
             : 1.;
}

inline V rowMagnitudes(const M &A) {
  V norms = V::Zero(A.rows());
  for (int j = 0; j < A.cols(); ++j)
    for (M::InnerIterator a(A, j); a; ++a)
      norms[a.row()] = std::max(norms[a.row()], std::abs(a.value()));
  return norms;
}

// A small constraint can remain below the working scale even at the
// Ruiz scaling limit. Change the row units before equilibration. Use
// the whole row [A b] first, then just extreme coefficients on recovery.
// Leave large forcing terms and constant constraints alone.
inline V normalizeWeakRows(M &A, V &b, double limit, bool recovery,
                           double &maxEntry) {
  V norms = rowMagnitudes(A);
  maxEntry = norms.maxCoeff();
  const double small = 1. / limit;
  bool weak = false;
  for (int i = 0; i < b.size(); ++i)
    if (norms[i] > 0. && norms[i] <= small &&
        std::abs(b[i]) <= limit * norms[i]) {
      weak = true;
      break;
    }
  if (!weak)
    return {};
  for (int i = 0; i < b.size(); ++i) {
    const double norm = norms[i], rhs = std::abs(b[i]);
    if (rhs > limit * norm || (recovery && norm >= small && norm <= limit))
      norms[i] = 1.;
    else
      norms[i] = rowMultiplier(recovery ? norm : std::max(norm, rhs));
  }
  b.array() *= norms.array();
  for (int j = 0; j < A.cols(); ++j)
    for (M::InnerIterator a(A, j); a; ++a)
      a.valueRef() *= norms[a.row()];
  return norms;
}

struct Scaling {
  V d, e;
  double cost = 1;
  bool balanced = false;
  bool positiveStandard = false;
  Scaling(M &P, V &q, M &A, V &b, const DefaultSettings<> &opt,
          const std::vector<bool> &inequality = {},
          bool rowOnly = false, bool scaleRhs = false)
      : d(V::Ones(q.size())), e(V::Ones(b.size())) {
    if (!opt.equilibrate_enable || !opt.equilibrate_max_iter)
      return;
    // On recovery keep the primal variables and curvature in their
    // original units. On mixed QPs also consider row scaling if both
    // the constraint matrix and the RHS exceed the scaling range.
    const double maxScale = opt.equilibrate_max_scaling;
    const bool extreme = !rowOnly && !inequality.empty() &&
                         b.lpNorm<Eigen::Infinity>() > maxScale &&
                         std::find(inequality.begin(), inequality.end(), false) !=
                             inequality.end() &&
                         std::find(inequality.begin(), inequality.end(), true) !=
                             inequality.end();
    if (extreme || scaleRhs)
      e.setZero();
    if (rowOnly || extreme) {
      for (int j = 0; j < A.cols(); ++j)
        for (M::InnerIterator it(A, j); it; ++it)
          e[it.row()] = std::max(e[it.row()], std::abs(it.value()));
    }
    if (scaleRhs) {
      // Normalize loose bounds along with their slacks. Keep large
      // forcing rows visible to the certificate tests.
      for (int i = 0; i < e.size(); ++i) {
        const double rhs = std::abs(b[i]);
        if ((inequality[i] && b[i] >= 0) || rhs <= maxScale * e[i])
          e[i] = std::max(e[i], rhs);
      }
      e = e.cwiseMax(1 / maxScale);
      const double norm = std::max(1., q.lpNorm<Eigen::Infinity>());
      cost = std::max(opt.equilibrate_min_scaling, 1 / std::sqrt(norm) / std::sqrt(std::sqrt(norm)));
      q *= cost;
      P *= cost;
    }
    if (extreme) {
      // A large RHS on an equality or a negative upper bound can
      // force large variables. Scaling such a row by the RHS could
      // shrink all its coefficients to the certificate tolerance.
      bool safe = e.maxCoeff() > maxScale, weak = false;
      for (int i = 0; i < e.size(); ++i) {
        const double rhs = std::abs(b[i]);
        if ((!inequality[i] || b[i] < 0) && rhs > maxScale * e[i])
          safe = false;
        e[i] = std::max(e[i], rhs);
        weak |= e[i] > 0 && e[i] < opt.equilibrate_min_scaling;
      }
      // If rows of [A b] span both ends of the scaling range, Ruiz
      // column scaling can suppress curvature in weak directions. Scale
      // the entire row together and damp the cost by its square root.
      // Retain ordinary Ruiz scaling when the cost is already bounded.
      const double norm = q.lpNorm<Eigen::Infinity>();
      if (safe && weak && norm > 1) {
        cost = std::max(opt.equilibrate_min_scaling, 1 / std::sqrt(norm));
        q *= cost;
        P *= cost;
        e = e.cwiseMax(1 / maxScale);
        rowOnly = true;
      } else
        e.setOnes();
    }
    if (rowOnly) {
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
    V diagonal, columns;
    const bool cached =
        A.cols() >= 256 && A.cols() > A.rows() && A.rows() && P.nonZeros() &&
        P.nonZeros() <= A.cols() && opt.equilibrate_max_iter > 1 &&
        opt.equilibrate_min_scaling <= 1 && opt.equilibrate_max_scaling >= 1 &&
        // Squaring a column scale must also be safe at an implicit
        // zero on the Hessian diagonal.
        maxScale <= std::sqrt(std::numeric_limits<double>::max()) *
                        opt.equilibrate_min_scaling &&
        !rowScale.size() && !scaleRhs && !inequality.empty() &&
        std::find(inequality.begin(), inequality.end(), true) ==
            inequality.end() &&
        unitRows(P, A, de, diagonal, columns);
    const bool linear = !cached || (q.array() != 0.).any();
    auto scaleCost = [&](auto &matrix, double total) {
      double norm =
          std::max(total / q.size(), linear ? q.lpNorm<Eigen::Infinity>() : 0.);
      double c = 1;
      if (norm > 0) {
        c = std::clamp(cost / norm, opt.equilibrate_min_scaling,
                       opt.equilibrate_max_scaling) /
            cost;
        matrix *= c;
        if (linear)
          q *= c;
        cost *= c;
      }
      return c;
    };

    // If every row has infinity norm one, de is identically one.
    // Reuse the column maxima until a unit coefficient could change
    // or a scaled coefficient can exceed one. Update A on each pass
    // to retain the rounding of the general iteration.
    unsigned k = 0;
    if (cached) {
      bool unit = true;
      while (unit && k < opt.equilibrate_max_iter) {
        ++k;
        dx = columns.cwiseMax(diagonal.cwiseAbs());
        scale(dx, d);
        d.array() *= dx.array();
        if (linear)
          q.array() *= dx.array();
        diagonal.array() *= dx.array().square();
        double total = 0;
        for (int j = 0; j < A.cols(); ++j) {
          total += std::abs(diagonal[j]);
          const double t = dx[j];
          if (t == 1.)
            continue;
          if (columns[j] == 1.)
            unit = false;
          columns[j] *= t;
          if (!(columns[j] <= 1.))
            unit = false;
          for (M::InnerIterator a(A, j); a; ++a)
            a.valueRef() *= t;
        }
        if (scaleCost(diagonal, total) == 1. && (dx.array() == 1.).all())
          k = opt.equilibrate_max_iter;
      }
      for (int j = 0; j < P.cols(); ++j)
        for (M::InnerIterator p(P, j); p; ++p)
          p.valueRef() = diagonal[j];
    }
    for (; k < opt.equilibrate_max_iter; ++k) {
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
      const double c = scaleCost(P, total);
      // Only an exact fixed point can safely skip the remaining passes.
      if (c == 1. && (dx.array() == 1.).all() && (de.array() == 1.).all())
        break;
    }
    if (rowScale.size())
      e.array() *= rowScale.array();
    if (!inequality.empty() && P.nonZeros() && b.size())
      balanceRhs(P, q, A, b, opt, inequality);
  }

private:
  // Check for a diagonal Hessian and a unit entry in each row.
  // Empty columns and explicit zeros retain their original pattern.
  static bool unitRows(const M &P, const M &A, V &seen, V &diagonal,
                       V &columns) {
    diagonal.setZero(P.cols());
    columns.resize(A.cols());
    seen.setZero();
    for (int j = 0; j < A.cols(); ++j) {
      M::InnerIterator p(P, j);
      if (p) {
        if (p.row() != j)
          return false;
        diagonal[j] = p.value();
        if (++p)
          return false;
      }
      double norm = 0;
      for (M::InnerIterator a(A, j); a; ++a) {
        const double v = std::abs(a.value());
        if (v > 1.)
          return false;
        if (v == 1.)
          seen[a.row()] = 1.;
        norm = std::max(norm, v);
      }
      columns[j] = norm;
    }
    return seen.minCoeff() == 1.;
  }

  // Ruiz equilibrates the matrix. Large right-hand sides can still leave
  // a badly scaled initial point for the homogeneous embedding.
  void balanceRhs(M &P, V &q, M &A, V &b, const DefaultSettings<> &opt,
                  const std::vector<bool> &inequality) {
    const double rhs = b.lpNorm<Eigen::Infinity>();
    const double threshold = std::sqrt(opt.equilibrate_max_scaling);
    if (rhs <= threshold) {
      // For an underdetermined standard-form QP with positive costs,
      // spread the RHS scale over the variables per equation. This
      // starts the embedding closer to the nonnegative boundary.
      const int n = q.size(), equations = b.size() - n;
      if (n < 64 || equations <= 0 || equations >= n || !(rhs > 0) ||
          rhs * equations >= n || !(q.minCoeff() > 0) ||
          std::count(inequality.begin(), inequality.end(), true) != n)
        return;
      constexpr unsigned char positive = 1, negative = 2;
      std::vector<unsigned char> signs(b.size());
      for (int j = 0; j < n; ++j) {
        bool bound = false;
        for (M::InnerIterator a(A, j); a; ++a)
          if (inequality[a.row()]) {
            if (bound || signs[a.row()] || a.value() >= 0 || b[a.row()] != 0)
              return;
            bound = true;
            signs[a.row()] = negative;
          } else if (a.value() != 0) {
            signs[a.row()] |= a.value() > 0 ? positive : negative;
          }
        if (!bound)
          return;
      }
      const double t = rhs * equations / n;
      if (std::isnormal(t) && t >= opt.equilibrate_min_scaling / d.minCoeff() &&
          t >= e.maxCoeff() / opt.equilibrate_max_scaling &&
          t >= cost / opt.equilibrate_max_scaling) {
        // A strictly positive solution requires each equation to
        // support the sign of its RHS, and both signs for zero RHS.
        // Otherwise keep the embedding for infeasibility detection.
        positiveStandard = true;
        for (int i = 0; i < b.size(); ++i)
          if (!inequality[i] && ((b[i] >= 0 && !(signs[i] & positive)) ||
                                 (b[i] <= 0 && !(signs[i] & negative))))
            positiveStandard = false;
        P *= t;
        b /= t;
        d *= t;
        e /= t;
        cost /= t;
      }
      return;
    }
    bool equations = false, bounds = false, homogeneous = true;
    double maxEquationScale = 0;
    for (int i = 0; i < b.size(); ++i) {
      if (inequality[i]) {
        bounds = true;
        homogeneous &= b[i] >= 0;
      } else {
        equations = true;
        maxEquationScale = std::max(maxEquationScale, e[i]);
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
    // A row still weak at the Ruiz limit can disappear into the
    // regularization if we damp it again. Leave some headroom for
    // roundoff in the accumulated scaling factors.
    const bool canDamp = !homogeneous &&
                         maxEquationScale < .99 * opt.equilibrate_max_scaling;
    // Scale equality coefficients and their RHS together. Leave
    // heavily contracted rows alone when they need absolute accuracy.
    auto dampEquations = [&](double floor) {
      for (int j = 0; j < A.cols(); ++j)
        for (M::InnerIterator a(A, j); a; ++a)
          if (!inequality[a.row()] && e[a.row()] >= floor)
            a.valueRef() /= 4;
      for (int i = 0; i < b.size(); ++i)
        if (!inequality[i] && e[i] >= floor) {
          b[i] /= 4;
          e[i] /= 4;
        }
    };
    // With a wide spread in Ruiz row scaling (over six orders
    // by default), damp the equations to limit Schur growth. Preserve
    // rows already scaled down heavily to protect absolute accuracy.
    const double cutoff = std::sqrt(opt.equilibrate_min_scaling);
    if (canDamp && rhs > opt.equilibrate_max_scaling &&
        e.maxCoeff() * cutoff > opt.equilibrate_max_scaling * e.minCoeff() &&
        cutoff >= 4 * opt.equilibrate_min_scaling &&
        4 * peak >= q.lpNorm<Eigen::Infinity>()) {
      dampEquations(cutoff);
      return;
    }
    // With appreciable curvature, avoid growing the Hessian quadratically.
    // If Ruiz contracted the cost without enlarging any columns, use a
    // binary change of units to bring down the RHS. Scale equations down
    // further to limit Schur growth from regularization-only pivots.
    if (canDamp && rhs <= opt.equilibrate_max_scaling && cost <= .5 &&
        d.maxCoeff() <= 1 && q.size() >= 32 &&
        4 * peak >= q.lpNorm<Eigen::Infinity>()) {
      // x = 8 y. Divide all rows by 8, equality rows by another 4
      // and the objective by 32, so the Hessian grows only twofold.
      if (cap < 32 || cost / opt.equilibrate_min_scaling < 32 ||
          (rhs / 8) * opt.tol_feas > 1)
        return;
      dampEquations(0.);
      P *= 2;
      q /= 4;
      b /= 8;
      d *= 8;
      e /= 8;
      cost /= 32;
      balanced = true;
      return;
    }
    // x = t y and row scaling by 1/t leave A unchanged. With
    // homogeneous equations also divide the cost by t to balance
    // the Hessian against the bounds. For weak curvature damp the
    // change of units, since the Hessian then grows as t squared.
    const bool divideCost = homogeneous && rhs > opt.equilibrate_max_scaling;
    double t;
    if (divideCost) {
      t = std::min({std::sqrt(rhs / peak), cap,
                    cost / opt.equilibrate_min_scaling});
    } else {
      if (!(peak * threshold < q.lpNorm<Eigen::Infinity>()))
        return;
      // If Ruiz already enlarged the primal coordinates, increase
      // only the objective scale to avoid amplifying row errors.
      if (d.maxCoeff() > 1) {
        const double u = std::min(std::sqrt(threshold),
                                  opt.equilibrate_max_scaling / cost);
        if (u > 1 && std::isfinite(u) && rhs * opt.tol_feas <= 1) {
          P *= u;
          q *= u;
          cost *= u;
          balanced = true;
        }
        return;
      }
      t = std::min(std::sqrt(std::sqrt(rhs)), cap);
    }
    // Retain Ruiz scaling when even the new RHS could mask a
    // unit-sized error at the requested relative tolerance.
    if (!(t > 1 && std::isfinite(t) && (rhs / t) * opt.tol_feas <= 1))
      return;
    if (divideCost)
      cost /= t;
    else
      q *= t;
    P *= divideCost ? t : t * t;
    b /= t;
    d *= t;
    e /= t;
    balanced = true;
  }
};
} // namespace clarabel::detail
