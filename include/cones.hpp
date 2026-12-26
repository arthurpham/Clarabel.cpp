#pragma once
#include <Eigen/Core>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
namespace clarabel {
enum class ConeKind {
  Zero,
  Nonnegative,
  SecondOrder,
  Exponential,
  Power,
  GenPower,
  PSDTriangle
};

template <class T = double> struct SupportedConeT {
  size_t dim;
  bool equality;
  ConeKind kind;
  std::vector<T> alpha;
  size_t order = 0;
  SupportedConeT(size_t n, ConeKind k)
      : dim(n), equality(k == ConeKind::Zero), kind(k) {}
  SupportedConeT(size_t n, bool eq)
      : SupportedConeT(n, eq ? ConeKind::Zero : ConeKind::Nonnegative) {}
  size_t nvars() const { return dim; }
  size_t dimension() const {
    return kind == ConeKind::PSDTriangle ? order : dim;
  }
};
template <class T = double> struct ZeroConeT : SupportedConeT<T> {
  explicit ZeroConeT(size_t n) : SupportedConeT<T>(n, ConeKind::Zero) {}
};
template <class T = double> struct NonnegativeConeT : SupportedConeT<T> {
  explicit NonnegativeConeT(size_t n)
      : SupportedConeT<T>(n, ConeKind::Nonnegative) {}
};
template <class T = double> struct SecondOrderConeT : SupportedConeT<T> {
  explicit SecondOrderConeT(size_t n)
      : SupportedConeT<T>(n, ConeKind::SecondOrder) {}
};
template <class T = double> struct ExponentialConeT : SupportedConeT<T> {
  ExponentialConeT() : SupportedConeT<T>(3, ConeKind::Exponential) {}
};
template <class T = double> struct PowerConeT : SupportedConeT<T> {
  explicit PowerConeT(T p) : SupportedConeT<T>(3, ConeKind::Power) {
    this->alpha = {p, 1 - p};
  }
  T power() const { return this->alpha.front(); }
};
template <class T = double> struct GenPowerConeT : SupportedConeT<T> {
  GenPowerConeT(std::vector<T> weights, size_t tail)
      : SupportedConeT<T>(weights.size() + tail, ConeKind::GenPower) {
    this->alpha = std::move(weights);
  }
  GenPowerConeT(std::initializer_list<T> weights, size_t tail)
      : GenPowerConeT(std::vector<T>(weights), tail) {}
  GenPowerConeT(const Eigen::Ref<const Eigen::VectorX<T>> &weights, size_t tail)
      : GenPowerConeT(std::vector<T>(weights.begin(), weights.end()), tail) {}
};
template <class T = double> struct PSDTriangleConeT : SupportedConeT<T> {
  explicit PSDTriangleConeT(size_t n)
      : SupportedConeT<T>(0, ConeKind::PSDTriangle) {
    if (n > 65535)
      throw std::invalid_argument("PSD dimension exceeds sparse index range");
    this->order = n;
    this->dim = n * (n + 1) / 2;
  }
};
template <class T> void validate_cone(const SupportedConeT<T> &c) {
  if (c.equality != (c.kind == ConeKind::Zero))
    throw std::invalid_argument("inconsistent cone type");
  switch (c.kind) {
  case ConeKind::Zero:
  case ConeKind::Nonnegative:
  case ConeKind::SecondOrder:
    return;
  case ConeKind::Exponential:
    if (c.dim == 3)
      return;
    break;
  case ConeKind::PSDTriangle:
    if (c.order <= 65535 && c.dim == c.order * (c.order + 1) / 2)
      return;
    break;
  case ConeKind::Power:
    if (c.dim != 3 || c.alpha.size() != 2)
      break;
    [[fallthrough]];
  case ConeKind::GenPower: {
    if (c.alpha.empty() || c.dim <= c.alpha.size())
      break;
    double sum = 0;
    for (T a : c.alpha) {
      if (!(a > 0))
        throw std::invalid_argument("power weights must be positive");
      sum += a;
    }
    if (std::abs(sum - 1) <=
        std::numeric_limits<T>::epsilon() * c.alpha.size() * 2)
      return;
    break;
  }
  }
  throw std::invalid_argument("invalid cone dimensions or weights");
}
} // namespace clarabel
