#pragma once
#include "clarabel.hpp"
#include <algorithm>
#include <cmath>

namespace clarabel {
namespace detail {
// Matrix offsets refer to compressed column order, with only the upper
// triangle counted for P. Validate a whole request before writing any value.
template <class T> class ValueUpdate {
  const uintptr_t *index;
  const T *values;
  uintptr_t count;

public:
  ValueUpdate(const T *v, uintptr_t n) : index(nullptr), values(v), count(n) {}
  ValueUpdate(const uintptr_t *i, const T *v, uintptr_t n)
      : index(i), values(v), count(n) {
    if (count && !index)
      throw std::invalid_argument("missing update indices");
  }
  void apply(bool allowed, T *target, uintptr_t size, bool rhs = false) const {
    if (!allowed)
      throw std::logic_error("problem structure changed during preprocessing");
    if (!count)
      return;
    if (!values || (!index && size != count))
      throw std::invalid_argument("incorrect number of values");
    const T bound =
        rhs ? T(get_infinity()) : std::numeric_limits<T>::infinity();
    for (uintptr_t k = 0; k < count; ++k) {
      if (index && index[k] >= size)
        throw std::invalid_argument("update index out of range");
      if (!std::isfinite(std::min(values[k], bound)))
        throw std::invalid_argument("nonfinite update value");
    }
    for (uintptr_t k = 0; k < count; ++k)
      target[index ? index[k] : k] = std::min(values[k], bound);
  }
  void apply_upper(bool allowed, Eigen::SparseMatrix<T> &matrix) const {
    Eigen::SparseMatrix<T> upper =
        matrix.template triangularView<Eigen::Upper>();
    apply(allowed, upper.valuePtr(), upper.nonZeros());
    if (count)
      matrix = upper.template selfadjointView<Eigen::Upper>();
  }
};

template <class T>
void check_pattern(const Eigen::SparseMatrix<T> &current,
                   const Eigen::SparseMatrix<T> &next) {
  if (current.rows() != next.rows() || current.cols() != next.cols() ||
      current.nonZeros() != next.nonZeros() ||
      !std::equal(current.outerIndexPtr(),
                  current.outerIndexPtr() + current.outerSize() + 1,
                  next.outerIndexPtr()) ||
      (current.nonZeros() &&
       !std::equal(current.innerIndexPtr(),
                   current.innerIndexPtr() + current.nonZeros(),
                   next.innerIndexPtr())))
    throw std::invalid_argument(
        "update must preserve the CSC sparsity pattern");
}
inline void check_lengths(Eigen::Index indices, Eigen::Index values) {
  if (indices != values)
    throw std::invalid_argument("update index and value lengths differ");
}
} // namespace detail

template <class T> bool DefaultSolver<T>::is_data_update_allowed() const {
  if (dropped_zeros)
    return false;
  if (settings.presolve_enable) {
    const double cutoff =
        get_infinity() * (1 - 10 * std::numeric_limits<double>::epsilon());
    Eigen::Index row = 0;
    for (const auto &cone : cone_specs) {
      if (cone.kind == ConeKind::Nonnegative && cone.dim &&
          b.segment(row, cone.dim).maxCoeff() > cutoff)
        return false;
      row += cone.dim;
    }
  }
  return true;
}

template <class T> void DefaultSolver<T>::update_P(const M &matrix) {
  if (!is_data_update_allowed())
    throw std::logic_error("problem structure changed during preprocessing");
  M next = matrix.template triangularView<Eigen::Upper>();
  M current = P.template triangularView<Eigen::Upper>();
  detail::check_pattern(current, next);
  if (!Eigen::Map<const V>(next.valuePtr(), next.nonZeros()).allFinite())
    throw std::invalid_argument("nonfinite P update");
  P = next.template selfadjointView<Eigen::Upper>();
}
template <class T> void DefaultSolver<T>::update_A(const M &matrix) {
  if (!is_data_update_allowed())
    throw std::logic_error("problem structure changed during preprocessing");
  M next = matrix;
  next.makeCompressed();
  detail::check_pattern(A, next);
  if (!Eigen::Map<const V>(next.valuePtr(), next.nonZeros()).allFinite())
    throw std::invalid_argument("nonfinite A update");
  A.swap(next);
}

template <class T> void DefaultSolver<T>::update_P(Values values) {
  update_P(values.data(), values.size());
}
template <class T>
void DefaultSolver<T>::update_P(const T *values, uintptr_t count) {
  detail::ValueUpdate<T>(values, count)
      .apply_upper(is_data_update_allowed(), P);
}
template <class T>
void DefaultSolver<T>::update_P(Indices index, Values values) {
  detail::check_lengths(index.size(), values.size());
  update_P(index.data(), values.data(), values.size());
}
template <class T>
void DefaultSolver<T>::update_P(const uintptr_t *index, const T *values,
                                uintptr_t count) {
  detail::ValueUpdate<T>(index, values, count)
      .apply_upper(is_data_update_allowed(), P);
}

template <class T> void DefaultSolver<T>::update_A(Values values) {
  update_A(values.data(), values.size());
}
template <class T>
void DefaultSolver<T>::update_A(const T *values, uintptr_t count) {
  detail::ValueUpdate<T>(values, count)
      .apply(is_data_update_allowed(), A.valuePtr(), A.nonZeros());
}
template <class T>
void DefaultSolver<T>::update_A(Indices index, Values values) {
  detail::check_lengths(index.size(), values.size());
  update_A(index.data(), values.data(), values.size());
}
template <class T>
void DefaultSolver<T>::update_A(const uintptr_t *index, const T *values,
                                uintptr_t count) {
  detail::ValueUpdate<T>(index, values, count)
      .apply(is_data_update_allowed(), A.valuePtr(), A.nonZeros());
}

template <class T> void DefaultSolver<T>::update_q(Values values) {
  update_q(values.data(), values.size());
}
template <class T>
void DefaultSolver<T>::update_q(const T *values, uintptr_t count) {
  detail::ValueUpdate<T>(values, count)
      .apply(is_data_update_allowed(), q.data(), q.size());
}
template <class T>
void DefaultSolver<T>::update_q(Indices index, Values values) {
  detail::check_lengths(index.size(), values.size());
  update_q(index.data(), values.data(), values.size());
}
template <class T>
void DefaultSolver<T>::update_q(const uintptr_t *index, const T *values,
                                uintptr_t count) {
  detail::ValueUpdate<T>(index, values, count)
      .apply(is_data_update_allowed(), q.data(), q.size());
}

template <class T> void DefaultSolver<T>::update_b(Values values) {
  update_b(values.data(), values.size());
}
template <class T>
void DefaultSolver<T>::update_b(const T *values, uintptr_t count) {
  detail::ValueUpdate<T>(values, count)
      .apply(is_data_update_allowed(), b.data(), b.size(), true);
}
template <class T>
void DefaultSolver<T>::update_b(Indices index, Values values) {
  detail::check_lengths(index.size(), values.size());
  update_b(index.data(), values.data(), values.size());
}
template <class T>
void DefaultSolver<T>::update_b(const uintptr_t *index, const T *values,
                                uintptr_t count) {
  detail::ValueUpdate<T>(index, values, count)
      .apply(is_data_update_allowed(), b.data(), b.size(), true);
}

template <class T>
template <class PData, class QData, class AData, class BData>
void DefaultSolver<T>::update_data(const PData &p, const QData &linear,
                                   const AData &a, const BData &rhs) {
  // Stage the complete change so an invalid final argument cannot leave
  // the solver holding inputs from two different problems.
  auto staged = *this;
  staged.update_P(p);
  staged.update_q(linear);
  staged.update_A(a);
  staged.update_b(rhs);
  P.swap(staged.P);
  q.swap(staged.q);
  A.swap(staged.A);
  b.swap(staged.b);
}
} // namespace clarabel
