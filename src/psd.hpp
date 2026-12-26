// Nesterov-Todd scaling and Jordan products adapted from Clarabel.rs.
// Copyright 2022 University of Oxford Control Group, Apache-2.0.
#pragma once
#include "kkt.hpp"
#include <Eigen/Eigenvalues>

namespace clarabel::detail::psd {
using D = Eigen::MatrixXd;

// Use stack storage for the frequent small blocks, including cliques from
// chordal decomposition. Both paths use Eigen's iterative eigenvalue solver.
// Analytic cubic roots can lose accuracy close to a multiple eigenvalue.

// svec stores the upper triangle in column order, with off-diagonals
// multiplied by sqrt(2) so vector dot products equal trace products.
template <class Mat> Mat unpack(Eigen::Ref<const V> x, int order) {
  Mat a(order, order);
  int k = 0;
  for (int j = 0; j < order; ++j)
    for (int i = 0; i <= j; ++i)
      a(i, j) = a(j, i) = x[k++] / (i == j ? 1. : std::sqrt(2.));
  return a;
}

template <class Mat> V pack(const Mat &a) {
  V x(a.rows() * (a.rows() + 1) / 2);
  int k = 0;
  for (int j = 0; j < a.rows(); ++j)
    for (int i = 0; i <= j; ++i)
      x[k++] = a(i, j) * (i == j ? 1. : std::sqrt(2.));
  return x;
}

template <class Mat>
void scaleImpl(Eigen::Ref<const V> s, Eigen::Ref<const V> z, int order, D &R,
               D &Rinv, V &lambda, D &H) {
  // R' Z R = R^-1 S R^-T = diag(lambda).
  Eigen::LLT<Mat> chol(unpack<Mat>(s, order));
  if (chol.info() != Eigen::Success)
    throw Failure{};
  Mat L = chol.matrixL();
  Eigen::SelfAdjointEigenSolver<Mat> eig(L.transpose() * unpack<Mat>(z, order) *
                                         L);
  if (eig.info() != Eigen::Success || eig.eigenvalues().minCoeff() <= 0)
    throw Failure{};
  lambda = eig.eigenvalues().cwiseSqrt();
  Eigen::Matrix<double, Mat::RowsAtCompileTime, 1> root = lambda.cwiseSqrt();
  Mat r = L * eig.eigenvectors() * root.cwiseInverse().asDiagonal();
  R = r;
  Rinv = root.asDiagonal() * eig.eigenvectors().transpose() *
         chol.matrixL().solve(Mat::Identity(order, order));
  Mat G = r * r.transpose();
  H.resize(s.size(), s.size());
  int k = 0;
  for (int j = 0; j < order; ++j)
    for (int i = 0; i <= j; ++i) {
      // Generate svec(G * E_ij * G) directly in packed column order.
      // Avoid constructing an order-by-order temporary for every column.
      int t = 0;
      for (int b = 0; b < order; ++b)
        for (int a = 0; a <= b; ++a) {
          double entry = G(a, i) * G(b, j);
          if (i != j)
            entry = (entry + G(b, i) * G(a, j)) / std::sqrt(2.);
          H(t++, k) = a == b ? entry : std::sqrt(2.) * entry;
        }
      ++k;
    }
}

inline void scale(Eigen::Ref<const V> s, Eigen::Ref<const V> z, int order, D &R,
                  D &Rinv, V &lambda, D &H) {
  if (order == 1) {
    // A scalar PSD block is the nonnegative cone.
    if (!(s[0] > 0 && z[0] > 0))
      throw Failure{};
    H.resize(1, 1);
    H(0, 0) = s[0] / z[0];
    // Only z is needed to form the scalar corrector below.
    lambda.resize(1);
    lambda[0] = z[0];
  } else if (order == 2)
    scaleImpl<Eigen::Matrix2d>(s, z, order, R, Rinv, lambda, H);
  else if (order == 3)
    scaleImpl<Eigen::Matrix3d>(s, z, order, R, Rinv, lambda, H);
  else
    scaleImpl<D>(s, z, order, R, Rinv, lambda, H);
}

template <class Mat>
V shiftImpl(Eigen::Ref<const V> ds, Eigen::Ref<const V> dz, int order,
            const Mat &R, const Mat &Rinv, const V &lambda, double target) {
  Mat a = Rinv * unpack<Mat>(ds, order) * Rinv.transpose(),
      b = R.transpose() * unpack<Mat>(dz, order) * R;
  Mat y = a * b + b * a;
  y.diagonal().array() -= 2 * target;
  for (int j = 0; j < order; ++j)
    for (int i = 0; i < order; ++i)
      y(i, j) /= lambda[i] + lambda[j];
  return pack(Mat(R * y * R.transpose()));
}

inline V shift(Eigen::Ref<const V> ds, Eigen::Ref<const V> dz, int order,
               const D &R, const D &Rinv, const V &lambda, double target) {
  if (order == 1)
    return V::Constant(1, (ds[0] * dz[0] - target) / lambda[0]);
  if (order == 2)
    return shiftImpl<Eigen::Matrix2d>(ds, dz, order, R, Rinv, lambda, target);
  if (order == 3)
    return shiftImpl<Eigen::Matrix3d>(ds, dz, order, R, Rinv, lambda, target);
  return shiftImpl<D>(ds, dz, order, R, Rinv, lambda, target);
}

template <class Mat>
double limitImpl(Eigen::Ref<const V> p, Eigen::Ref<const V> dp, int order,
                 double step) {
  const Mat a = unpack<Mat>(dp, order), b = unpack<Mat>(p, order);
  // The PSD cone is convex. If the trial point is safely in the interior,
  // this block cannot restrict the step. Allow for cancellation in b+step*a.
  Mat trial = b + step * a;
  trial.diagonal().array() -=
      16 * order * std::numeric_limits<double>::epsilon() *
      (b.cwiseAbs().maxCoeff() + step * a.cwiseAbs().maxCoeff());
  Eigen::LLT<Mat> chol(trial);
  if (chol.info() == Eigen::Success && chol.matrixLLT().diagonal().allFinite())
    return step;
  Eigen::GeneralizedSelfAdjointEigenSolver<Mat> eig(a, b,
                                                    Eigen::EigenvaluesOnly);
  if (eig.info() != Eigen::Success)
    throw Failure{};
  double minEig = eig.eigenvalues().minCoeff();
  if (!std::isfinite(minEig))
    throw Failure{};
  return minEig < 0 ? std::min(step, -1 / minEig) : step;
}

inline double limit(Eigen::Ref<const V> p, Eigen::Ref<const V> dp, int order,
                    double step) {
  if (order == 1)
    return dp[0] < 0 ? std::min(step, -p[0] / dp[0]) : step;
  if (order == 2)
    return limitImpl<Eigen::Matrix2d>(p, dp, order, step);
  if (order == 3)
    return limitImpl<Eigen::Matrix3d>(p, dp, order, step);
  return limitImpl<D>(p, dp, order, step);
}
} // namespace clarabel::detail::psd
