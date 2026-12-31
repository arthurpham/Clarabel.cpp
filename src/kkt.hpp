#pragma once
#include "clarabel.hpp"
#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#ifdef EIGEN_VECTORIZE_SSE2
#include <emmintrin.h>
#endif
namespace clarabel::detail {
using V = Eigen::VectorXd;
using M = Eigen::SparseMatrix<double>;
struct Failure {};
// NaNs and infinities are exactly the binary64 values with all exponent
// bits set. Test two entries at once without floating-point arithmetic.
inline bool finiteEntries(const double *x, Eigen::Index count) {
  Eigen::Index i = 0;
#ifdef EIGEN_VECTORIZE_SSE2
  const auto exponent = _mm_set1_epi32(0x7ff00000);
  auto bad = _mm_setzero_si128();
  for (; i < count - 1; i += 2) {
    const auto v = _mm_castpd_si128(_mm_loadu_pd(x + i));
    bad = _mm_or_si128(bad,
                       _mm_cmpeq_epi32(_mm_and_si128(v, exponent), exponent));
  }
  // Only the high 32 bits of each 64-bit value contain the exponent.
  if (_mm_movemask_pd(_mm_castsi128_pd(bad)))
    return false;
#endif
  for (; i < count; ++i)
    if (!std::isfinite(x[i]))
      return false;
  return true;
}
// Large second-order cones and generalized powers use a diagonal plus
// low-rank representation. A positive split means the negative update
// consists of two disjoint vectors occupying the head and tail rows.
struct KKTBlock {
  int start, length;
  bool expanded = false;
  int split = 0;
  int rank() const { return split ? 3 : expanded ? 2 : 0; }
};

// Row-oriented QDLDL factorization. Each column of unit L stores only
// entries below its diagonal. The elimination tree gives the dependency
// order for each sparse triangular solve, independent of the cone scaling.
class KKT {
  const DefaultSettings<> &opt;
  int n, original, N;
  std::vector<KKTBlock> pattern;
  std::vector<int> auxSign;
  bool hasDenseBlocks = false;
  bool narrow = false;
  int leadingBounds = 0;
  bool retried = false, cancelledBorder = false, perturbed = false;
  bool hasLongColumns = false;
  double diagNorm = 0;
  static int extendedSize(int size, const std::vector<KKTBlock> &blocks) {
    for (const auto &block : blocks) {
      if (!block.expanded)
        continue;
      if (size > std::numeric_limits<int>::max() - block.rank())
        throw std::length_error(
            "expanded KKT dimension exceeds sparse index range");
      size += block.rank();
    }
    // Two interleaved right-hand sides share each workspace. Check
    // both the element count and the byte count on 32-bit targets.
    if (int64_t(size) > std::numeric_limits<Eigen::Index>::max() / 2 ||
        size_t(size) >
            std::numeric_limits<size_t>::max() / (2 * sizeof(double)))
      throw std::length_error("KKT workspace exceeds addressable size");
    return size;
  }
  M K;
  Eigen::PermutationMatrix<Eigen::Dynamic> perm;
  std::vector<int> diag, blockIndex;
  std::vector<size_t> reachPtr, colPtr, next;
  // One word per dependency. The top bit marks a grouped update.
  // Packed words use 15 bits for the index and bit 15 for a dense run.
  // The upper 15 payload bits hold the position within a column or the
  // run length. Absolute offsets can still be larger than 65535.
  static constexpr int packedLimit = 1 << 15;
  static constexpr uint32_t denseFlag = uint32_t(1) << 15;
  static constexpr uint32_t groupFlag = uint32_t(1) << 31;
  std::vector<uint32_t> reach;
  std::vector<int> row;
#ifdef EIGEN_VECTORIZE_SSE2
  std::vector<int> triples;
#endif
  std::vector<double> value;
  V D, work, x, residual, trial;
  // Number of independent dual rows before the dense primal columns.
  // At most one triple follows the primals. Zero selects the sparse path.
  int primalStart = 0;
  Eigen::MatrixXd schur;
  // If all primal columns are dense and every cone has exactly three
  // rows, the dual triples are independent. Eliminating them first
  // creates no fill, and the remaining primal block is already dense.
  bool hasDenseTriples(const M &lower) const {
    const int m = N - n;
    if (N != original || m < 12 || n < 4 || n > 64 || n > m || m % 3 ||
        pattern.size() != size_t(m / 3))
      return false;
    for (const auto &block : pattern)
      if (block.length != 3 || block.expanded)
        return false;
    for (int j = 0; j < n; ++j)
      if (lower.outerIndexPtr()[j + 1] - lower.outerIndexPtr()[j] != N - j)
        return false;
    return true;
  }

  // With diagonal P, eliminating a primal incident on just one row
  // changes only that dual diagonal. Remove these leaves first. Visit
  // the other primals in input order and eliminate a dual after its
  // last primal. Fill can only join active duals, so bounding the size
  // of that set also bounds every column of L.
  bool orderNarrowEqualities(const M &lower) {
    constexpr int maxWidth = 4;
    auto *order = perm.indices().data();
    const auto *col = lower.outerIndexPtr();
    const auto *row = lower.innerIndexPtr();
    const auto *val = lower.valuePtr();
    // Borrow the zero-initialized diagonal offsets until permutation.
    // The two arrays fit because there are fewer rows than variables.
    auto *degree = diag.data();
    auto *last = degree + n;
    for (int j = 0; j < n; ++j) {
      const int first = col[j] + 1, end = col[j + 1];
      if (end - first > maxWidth || (first < end && row[first] < n))
        return false; // too wide or off-diagonal P
      for (int p = first; p < end; ++p) {
        const int i = row[p] - n;
        ++degree[i];
        if (end - first > 1)
          last[i] = j + 1;
      }
    }
    int count = 0;
    for (int j = 0; j < n; ++j) {
      const int first = col[j] + 1, end = col[j + 1];
      // A regularization-sized primal pivot can spoil the Schur
      // complement. Only allow one if a singleton fixes this variable.
      if (val[col[j]] <= opt.static_regularization_constant) {
        bool fixed = false;
        for (int p = first; p < end; ++p)
          fixed |= degree[row[p] - n] == 1 && std::abs(val[p]) >= 1.;
        if (!fixed)
          return false;
      }
      if (end - first <= 1)
        order[count++] = j;
    }
    for (int i = 0; i < N - n; ++i)
      if (!last[i])
        order[count++] = n + i;

    int active = 0;
    for (int j = 0; j < n; ++j) {
      const int first = col[j] + 1, end = col[j + 1];
      if (end - first <= 1)
        continue;
      order[count++] = j;
      int leaving = 0;
      for (int p = first; p < end; ++p) {
        auto &endColumn = last[row[p] - n];
        if (endColumn > 0) {
          endColumn = -endColumn; // first visit
          if (++active > maxWidth)
            return false;
        }
        if (endColumn == -(j + 1)) {
          order[count++] = row[p];
          ++leaving;
        }
      }
      active -= leaving;
    }
    return true;
  }

  static constexpr int exactLimit = 32;
  // The caller supplies a nonempty mask. A single bit can denote the
  // last row of a 64 by 64 system, even on a 32-bit target.
  static int firstBit(uint64_t mask) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(mask);
#else
    return int(std::bitset<64>((mask & (~mask + 1)) - 1).count());
#endif
  }

  // Bucket the active columns by exact degree. Elimination changes
  // only the neighbors of the pivot, which form a clique afterwards.
  // Choose the first column on ties, preserving the original ordering
  // for systems up to exactLimit.
  void orderSmall(const M &lower) {
    uint64_t neighbors[64]{}, bucket[64]{};
    int degree[64];
    uint64_t present = 0;
    for (int j = 0; j < N; ++j) {
      const auto bit = uint64_t{1} << j;
      // The diagonal is always the first entry.
      for (int p = lower.outerIndexPtr()[j] + 1;
           p < lower.outerIndexPtr()[j + 1]; ++p) {
        const int i = lower.innerIndexPtr()[p];
        neighbors[j] |= uint64_t{1} << i;
        neighbors[i] |= bit;
      }
      degree[j] = int(std::bitset<64>(neighbors[j]).count());
      bucket[degree[j]] |= bit;
      present |= uint64_t{1} << degree[j];
    }
    for (int k = 0; k < N; ++k) {
      const int least = firstBit(present);
      const int v = firstBit(bucket[least]);
      perm.indices()[k] = v;
      const uint64_t drop = uint64_t{1} << v;
      bucket[least] ^= drop;
      if (!bucket[least])
        present ^= uint64_t{1} << least;
      const auto active = neighbors[v];
      for (uint64_t row = active; row; row &= row - 1) {
        const int j = firstBit(row);
        const uint64_t bit = uint64_t{1} << j;
        const int before = degree[j];
        neighbors[j] = (neighbors[j] | active) & ~(bit | drop);
        const int after = int(std::bitset<64>(neighbors[j]).count());
        if (before == after)
          continue;
        bucket[before] ^= bit;
        if (!bucket[before])
          present ^= uint64_t{1} << before;
        bucket[after] |= bit;
        present |= uint64_t{1} << after;
        degree[j] = after;
      }
    }
  }

  void order(const M &lower, bool equalityOnly, bool mixed) {
    if (N <= exactLimit || (mixed && N <= 64)) {
      orderSmall(lower);
      return;
    }
    // Equality QPs can finish after just one factorization. Avoid
    // building the AMD graph if the input order has a small front.
    if (equalityOnly && n < N && n > N - n && pattern.empty() &&
        opt.static_regularization_enable &&
        opt.static_regularization_constant > 0 &&
        opt.iterative_refinement_enable && opt.iterative_refinement_max_iter &&
        orderNarrowEqualities(lower)) {
      narrow = true;
      return;
    }
    Eigen::AMDOrdering<int>{}(lower.selfadjointView<Eigen::Lower>(), perm);
  }

  // A dual leaf with its only neighbor still active has no incoming
  // edges in L. Moving these leaves first groups one-entry columns
  // together in both triangular solves. Each update only changes its
  // neighbor's diagonal, preserving AMD fill. On denser systems
  // retain the order of contributions to each diagonal as well.
  void groupLeaves(const M &lower, const std::vector<bool> &bounds) {
    // Use the diagonal scratch space for the only neighbor (plus one)
    // or -1 for a row with multiple neighbors. Primal slots start at
    // zero and become negative when visited in the AMD order.
    auto *mark = diag.data();
    const auto *col = lower.outerIndexPtr(), *row = lower.innerIndexPtr();
    for (int j = 0; j < n; ++j)
      for (int p = col[j] + 1; p < col[j + 1]; ++p) {
        const int i = row[p];
        if (i >= n)
          mark[i] = mark[i] ? -1 : j + 1;
      }
    auto *order = perm.indices().data();
    const bool preserve = lower.nonZeros() > 3 * int64_t(N);
    if (preserve) {
      // Stop at the first non-bound neighbor or the primal itself.
      // No fill update can reach a primal before one such neighbor
      // is eliminated. Borrow the reach offsets until partitioning.
      auto *rank = reachPtr.data() + 1;
      for (int j = 0; j < N; ++j)
        rank[order[j]] = size_t(j);
      for (int j = 0; j < n; ++j)
        mark[j] = int(rank[j]);
      for (int j = 0; j < n; ++j)
        for (int p = col[j] + 1; p < col[j + 1]; ++p) {
          const int i = row[p];
          if (i < n)
            mark[i] = std::min(mark[i], int(rank[j]));
          if (i < n || mark[i] < 0 || !bounds[i - n])
            mark[j] = std::min(mark[j], int(rank[i]));
        }
    }
    int leaves = 0;
    for (int j = 0; j < N; ++j) {
      const int i = order[j];
      if (i < n)
        mark[i] = -1;
      else if (mark[i] > 0) {
        const int stop = mark[mark[i] - 1];
        if (!bounds[i - n] || (preserve ? j >= stop : stop != 0))
          mark[i] = -1;
        else
          ++leaves;
      }
    }
    // Only partition when singleton columns make up a substantial
    // fraction of the sweeps. Use a lower threshold for the initial
    // subset of bounds and keep each group's relative order.
    if (leaves <= N / (preserve ? 5 : 3))
      return;
    // The symbolic pass writes every reach offset except offset zero
    // before reading it. Borrow this space for the remaining columns.
    size_t *rest = reachPtr.data() + 1;
    int count = 0;
    for (int j = 0; j < N; ++j) {
      const int i = order[j];
      if (mark[i] > 0)
        order[leadingBounds++] = i;
      else
        rest[count++] = size_t(i);
    }
    for (int j = 0; j < count; ++j)
      order[leadingBounds + j] = int(rest[j]);
  }

  // For low-degree KKT graphs insert each edge into both permuted
  // columns directly. A short insertion sort restores CSC row order
  // without a second full matrix and transpose. Fall back before
  // sorting when a large front would make this path quadratic.
  bool permuteSparse(const M &lower, const int *index) {
    const int *outer = lower.outerIndexPtr();
    const int *inner = lower.innerIndexPtr();
    for (int j = 0; j < N; ++j) {
      const int count = outer[j + 1] - outer[j];
      if (count > 12)
        return false;
      diag[index[j]] = count;
    }
    for (int j = 0; j < N; ++j)
      for (int p = outer[j] + 1; p < outer[j + 1]; ++p)
        if (++diag[index[inner[p]]] > 12)
          return false;
    auto *col = K.outerIndexPtr();
    col[0] = 0;
    for (int j = 0; j < N; ++j) {
      col[j + 1] = col[j] + diag[j];
      diag[j] = col[j];
    }
    K.resizeNonZeros(col[N]);
    auto *row = K.innerIndexPtr();
    auto *val = K.valuePtr();
    auto insert = [&](int j, int r, double v) {
      int p = diag[j]++;
      while (p > col[j] && row[p - 1] > r) {
        row[p] = row[p - 1];
        val[p] = val[p - 1];
        --p;
      }
      row[p] = r;
      val[p] = v;
    };
    for (int j = 0; j < N; ++j) {
      int c = index[j];
      insert(c, c, lower.valuePtr()[outer[j]]);
      for (int p = outer[j] + 1; p < outer[j + 1]; ++p) {
        int r = index[inner[p]];
        insert(c, r, lower.valuePtr()[p]);
        insert(r, c, lower.valuePtr()[p]);
      }
    }
    return true;
  }

  template <int Width>
  using Panel = Eigen::Map<Eigen::Array<double, Width, Eigen::Dynamic>>;

  // Scan both residuals in a single pass. Separate row reductions
  // would stride over interleaved data and inhibit SIMD on x86.
  template <int Width>
  static Eigen::Array<double, Width, 1> residualNorm(Panel<Width> res) {
    Eigen::Array<double, Width, 1> norm;
    if constexpr (Width == 1)
      norm[0] = res.abs().maxCoeff();
    else {
      norm.setZero();
      for (Eigen::Index j = 0; j < res.cols(); ++j)
        norm = norm.max(res.col(j).abs());
    }
    return norm;
  }

#ifdef EIGEN_VECTORIZE_SSE2
  // Combine three consecutive column updates. A single RHS uses two
  // adjacent rows per packet, a pair uses two lanes of the same row.
  // Keep the original accumulation order even for asymmetric blocks.
  template <int Width, bool Subtract>
  static void updateThree(double *out, int count, const double *a,
                          const double *b, const double *c, const double *x,
                          const double *y, const double *z) {
    auto rhs = [](const double *p) {
      if constexpr (Width == 2)
        return _mm_loadu_pd(p);
      else
        return _mm_set1_pd(*p);
    };
    auto coeff = [](const double *p) {
      if constexpr (Width == 2)
        return _mm_set1_pd(*p);
      else
        return _mm_loadu_pd(p);
    };
    auto update = [](__m128d t, __m128d delta) {
      if constexpr (Subtract)
        return _mm_sub_pd(t, delta);
      else
        return _mm_add_pd(t, delta);
    };
    const auto u = rhs(x), v = rhs(y), w = rhs(z);
    constexpr int stride = 2 / Width;
    int k = 0;
    for (; k <= count - stride; k += stride) {
      auto t = _mm_loadu_pd(out + Width * k);
      t = update(t, _mm_mul_pd(u, coeff(a + k)));
      t = update(t, _mm_mul_pd(v, coeff(b + k)));
      t = update(t, _mm_mul_pd(w, coeff(c + k)));
      _mm_storeu_pd(out + Width * k, t);
    }
    if constexpr (Width == 1) {
      if (k < count) {
        if constexpr (Subtract)
          out[k] = out[k] - *x * a[k] - *y * b[k] - *z * c[k];
        else
          out[k] = out[k] + *x * a[k] + *y * b[k] + *z * c[k];
      }
    }
  }

  template <int Width>
  void denseResidual(const double *sol, double *out) const {
    const auto *col = K.outerIndexPtr();
    const auto *a = K.valuePtr();
    const int m = primalStart;
    std::fill_n(out, N * Width, 0.);
    auto add = [&](int j, int skip, int start, int count) {
      const auto *v = sol + Width * j;
      updateThree<Width, false>(out + Width * start, count, a + col[j] + skip,
                                a + col[j + 1] + skip, a + col[j + 2] + skip, v,
                                v + Width, v + 2 * Width);
    };
    for (int i = 0; i < m; i += 3) {
      add(i, 0, i, 3);
      add(i, 3, m, n);
    }
    int j = m;
    for (; j + 2 < m + n; j += 3)
      add(j, 0, 0, N);
    for (; j < m + n; ++j)
      for (int i = 0; i < N; ++i)
        for (int lane = 0; lane < Width; ++lane)
          out[Width * i + lane] += a[col[j] + i] * sol[Width * j + lane];
    if (j < N)
      add(j, 0, m, N - m);
  }

  template <int Width> void denseSubstitute(double *data) const {
    const double *pivot = D.data();
    const double *l = value.data();
    const auto *col = colPtr.data();
    const int m = primalStart;
    for (int i = 0; i < m; i += 3) {
      const double *a = l + col[i], *b = l + col[i + 1], *c = l + col[i + 2];
      double *u = data + Width * i, *v = u + Width, *w = v + Width;
      for (int lane = 0; lane < Width; ++lane) {
        v[lane] -= a[0] * u[lane];
        w[lane] = w[lane] - a[1] * u[lane] - b[0] * v[lane];
      }
      updateThree<Width, true>(data + Width * m, n, a + 2, b + 1, c, u, v, w);
    }
    for (int j = m; j < N; ++j)
      for (int k = j + 1; k < N; ++k)
        for (int lane = 0; lane < Width; ++lane)
          data[Width * k + lane] -=
              l[col[j] + (k - j - 1)] * data[Width * j + lane];
    for (int j = N - 1; j >= 0; --j) {
      const auto count = int(col[j + 1] - col[j]);
      const auto small = j < m ? count - n : 0;
      const int first = j < m ? m : j + 1;
      const double *a = l + col[j];
      if constexpr (Width == 2) {
        auto x = _mm_div_pd(_mm_loadu_pd(data + 2 * j), _mm_set1_pd(pivot[j]));
        for (int k = 0; k < small; ++k)
          x = _mm_sub_pd(x, _mm_mul_pd(_mm_set1_pd(a[k]),
                                       _mm_loadu_pd(data + 2 * (j + 1 + k))));
        for (int k = 0; k < count - small; ++k)
          x = _mm_sub_pd(x, _mm_mul_pd(_mm_set1_pd(a[k + small]),
                                       _mm_loadu_pd(data + 2 * (first + k))));
        _mm_storeu_pd(data + 2 * j, x);
      } else {
        double x = data[j] / pivot[j];
        for (int k = 0; k < small; ++k)
          x -= a[k] * data[j + 1 + k];
        for (int k = 0; k < count - small; ++k)
          x -= a[small + k] * data[first + k];
        data[j] = x;
      }
    }
  }

  template <int Width> void forwardSubstitute(double *data) const {
    const auto *l = value.data();
    const auto *r = row.data();
    const auto *col = colPtr.data();
    // Process ungrouped columns normally. For each triple, solve
    // the leading 3x3 block first, then visit the common rows once.
    // Apply the three subtractions in their original column order.
    int j = 0;
    // Each leading bound has a single entry at offset j of L.
    for (; j < leadingBounds; ++j) {
      if constexpr (Width == 2) {
        auto *out = data + size_t(2) * r[j];
        const auto v =
            _mm_mul_pd(_mm_loadu_pd(data + size_t(2) * j), _mm_set1_pd(l[j]));
        _mm_storeu_pd(out, _mm_sub_pd(_mm_loadu_pd(out), v));
      } else {
        data[r[j]] -= l[j] * data[j];
      }
    }
    for (size_t k = 0;; ++k) {
      const int stop = k < triples.size() ? triples[k] : N;
      for (; j < stop; ++j) {
        if constexpr (Width == 1) {
          const double v = data[j];
          const size_t end = col[j + 1];
          for (size_t p = col[j]; p < end; ++p)
            data[r[p]] -= l[p] * v;
        } else {
          const auto v = _mm_loadu_pd(data + size_t(2) * j);
          const size_t end = col[j + 1];
          for (size_t p = col[j]; p < end; ++p) {
            double *out = data + size_t(2) * r[p];
            _mm_storeu_pd(out, _mm_sub_pd(_mm_loadu_pd(out),
                                          _mm_mul_pd(v, _mm_set1_pd(l[p]))));
          }
        }
      }
      if (j == N)
        break;
      double *u = data + size_t(Width) * j, *v = u + Width, *w = v + Width;
      const double *a = l + col[j], *b = l + col[j + 1], *c = l + col[j + 2];
      for (int lane = 0; lane < Width; ++lane) {
        v[lane] -= a[0] * u[lane];
        w[lane] = w[lane] - a[1] * u[lane] - b[0] * v[lane];
      }
      const auto len = col[j + 1] - col[j] - 2;
      const auto *indices = r + col[j] + 2;
      if constexpr (Width == 1) {
        updateTriple(data, indices, len, a + 2, *u, b + 1, *v, c, *w);
      } else {
        const auto x0 = _mm_loadu_pd(u), x1 = _mm_loadu_pd(v),
                   x2 = _mm_loadu_pd(w);
        for (size_t p = 0; p < len; ++p) {
          double *out = data + size_t(2) * indices[p];
          auto x = _mm_sub_pd(_mm_loadu_pd(out),
                              _mm_mul_pd(_mm_set1_pd(a[p + 2]), x0));
          x = _mm_sub_pd(x, _mm_mul_pd(_mm_set1_pd(b[p + 1]), x1));
          _mm_storeu_pd(out, _mm_sub_pd(x, _mm_mul_pd(_mm_set1_pd(c[p]), x2)));
        }
      }
      j += 3;
    }
  }
#endif
  // Keep the multiplication and subtraction separate for backward
  // substitution. Otherwise GCC can fuse just the independent bound
  // updates, changing the result when they move to the grouped loop.
  template <class T> static T roundedProduct(T value) {
#if defined(__FMA__) && defined(__GNUC__) && __GNUC__ >= 12 &&                 \
    !defined(__clang__)
    return __builtin_assoc_barrier(value);
#else
    return value;
#endif
  }

  // Interleave the constant and affine RHS. The two independent
  // substitutions then take one pass through the sparse columns.
  template <int Width> void substitute(double *data) const {
#ifdef EIGEN_VECTORIZE_SSE2
    if (primalStart)
      return denseSubstitute<Width>(data);
    forwardSubstitute<Width>(data);
#endif
    const auto *pivot = D.data();
    const auto *l = value.data();
    const auto *r = row.data();
    const auto *col = colPtr.data();
#ifdef EIGEN_VECTORIZE_SSE2
    // Keep each dot product in registers. Divide by the diagonal on
    // entry to the backward sweep and store only the final result.
    if constexpr (Width == 2) {
      for (int j = N - 1; j >= leadingBounds; --j) {
        auto v = _mm_div_pd(_mm_loadu_pd(data + 2 * j), _mm_set1_pd(pivot[j]));
        const size_t end = col[j + 1];
        for (size_t p = col[j]; p < end; ++p)
          v = _mm_sub_pd(
              v, roundedProduct(_mm_mul_pd(_mm_set1_pd(l[p]),
                                           _mm_loadu_pd(data + 2 * r[p]))));
        _mm_storeu_pd(data + 2 * j, v);
      }
    } else {
      for (int j = N - 1; j >= leadingBounds; --j) {
        auto v = data[j] / pivot[j];
        const size_t end = col[j + 1];
        for (size_t p = col[j]; p < end; ++p)
          v -= roundedProduct(l[p] * data[r[p]]);
        data[j] = v;
      }
    }
    // All parents have already been solved and the bound columns
    // are independent. There is one multiply and subtract per lane.
    for (int j = 0; j < leadingBounds; ++j) {
      if constexpr (Width == 2) {
        auto *out = data + size_t(2) * j;
        const auto v = _mm_mul_pd(_mm_loadu_pd(data + size_t(2) * r[j]),
                                  _mm_set1_pd(l[j]));
        const auto t = _mm_div_pd(_mm_loadu_pd(out), _mm_set1_pd(pivot[j]));
        _mm_storeu_pd(out, _mm_sub_pd(t, roundedProduct(v)));
      } else {
        data[j] = data[j] / pivot[j] - roundedProduct(l[j] * data[r[j]]);
      }
    }
#else
    Panel<Width> y(data, Width, N);
    for (int j = 0; j < N; ++j) {
      const auto v = y.col(j).eval();
      for (size_t p = col[j]; p < col[j + 1]; ++p)
        y.col(r[p]) -= l[p] * v;
    }
    for (int j = N - 1; j >= 0; --j) {
      auto v = (y.col(j) / pivot[j]).eval();
      for (size_t p = col[j]; p < col[j + 1]; ++p)
        v -= l[p] * y.col(r[p]);
      y.col(j) = v;
    }
#endif
  }

  template <int Width>
  Eigen::Array<double, Width, 1>
  computeResidual(Panel<Width> sol, Panel<Width> rhs, Panel<Width> res) const {
    const auto *col = K.outerIndexPtr();
    const auto *r = K.innerIndexPtr();
    const auto *a = K.valuePtr();
#ifdef EIGEN_VECTORIZE_SSE2
    if (primalStart) {
      denseResidual<Width>(sol.data(), res.data());
      res = rhs - res;
      return residualNorm<Width>(res);
    }
#endif
    if (!hasDenseBlocks) {
      // In polyhedral and expanded KKT matrices both triangles are
      // identical. Gather each row from its sorted CSC column.
#ifdef EIGEN_VECTORIZE_SSE2
      const double *point = sol.data(), *base = rhs.data();
      double *out = res.data();
      if constexpr (Width == 2) {
        auto largest = _mm_setzero_pd();
        const auto sign = _mm_set1_pd(-0.);
        for (int j = 0; j < N; ++j) {
          auto v = _mm_setzero_pd();
          int p = col[j];
          const int end = col[j + 1];
          do {
            v = _mm_add_pd(v, _mm_mul_pd(_mm_set1_pd(a[p]),
                                         _mm_loadu_pd(point + 2 * r[p])));
          } while (++p < end);
          v = _mm_sub_pd(_mm_loadu_pd(base + 2 * j), v);
          _mm_storeu_pd(out + 2 * j, v);
          largest = _mm_max_pd(_mm_andnot_pd(sign, v), largest);
        }
        Eigen::Array2d norm;
        _mm_storeu_pd(norm.data(), largest);
        return norm;
      } else {
        for (int j = 0; j < N; ++j) {
          double v = 0;
          int p = col[j];
          const int end = col[j + 1];
          do {
            v += a[p] * point[r[p]];
          } while (++p < end);
          out[j] = base[j] - v;
        }
        return residualNorm<Width>(res);
      }
#else
      Eigen::Array<double, Width, 1> norm;
      norm.setZero();
      for (int j = 0; j < N; ++j) {
        Eigen::Array<double, Width, 1> t;
        t.setZero();
        // Each column contains its diagonal, including explicit zeros.
        int p = col[j];
        const int end = col[j + 1];
        do {
          t += a[p] * sol.col(r[p]);
        } while (++p < end);
        res.col(j) = rhs.col(j) - t;
        // For paired directions reduce both residuals in registers.
        if constexpr (Width == 2)
          norm = norm.max(res.col(j).abs());
      }
      if constexpr (Width == 2)
        return norm;
      return residualNorm<Width>(res);
#endif
    }
    // Cone Hessians can be asymmetric at machine precision. Retain the
    // original column traversal and evaluate both products together.
    res.setZero();
    for (int j = 0; j < N; ++j) {
      const auto v = sol.col(j).eval();
      for (int p = col[j]; p < col[j + 1]; ++p)
        res.col(r[p]) += a[p] * v;
    }
    res = rhs - res;
    return residualNorm<Width>(res);
  }

public:
  int boundColumns() const { return leadingBounds; }
  bool narrowEqualities() const { return narrow; }
  bool denseTriples() const { return primalStart != 0; }
  static constexpr double retryShift = 1e-8;
  KKT(const M &P, const M &A, const DefaultSettings<> &cfg, DefaultInfo<> &info,
      const std::vector<KKTBlock> &blocks = {}, bool equalityOnly = false,
      const std::vector<bool> &bounds = {})
      : opt(cfg), n(P.cols()), original(n + A.rows()),
        N(extendedSize(original, blocks)), pattern(blocks), K(N, N), perm(N),
        diag(N), reachPtr(size_t(N) + 1), colPtr(size_t(N) + 1), D(N),
        work(2 * Eigen::Index(N)), x(work.size()), residual(work.size()),
        trial(work.size()) {
    // Assemble only the lower triangle. Include all diagonal slots so that
    // the sparsity pattern is independent of the numerical cone scaling.
    const uint64_t fixed = uint64_t(N) + P.nonZeros() + 2 * uint64_t(A.nonZeros());
    uint64_t count = fixed;
    int end = 0;
    for (auto [start, length, expanded, split] : blocks) {
      if (start < end || length < (expanded ? 2 : 1) ||
          length > A.rows() - start || split < 0 || split >= length ||
          (split && !expanded))
        throw std::invalid_argument("invalid KKT block");
      end = start + length;
      count += uint64_t(length) * (expanded ? 4 : length - 1);
    }
    if (count > uint64_t(std::numeric_limits<int>::max()))
      throw std::length_error("KKT exceeds sparse index capacity");
    M lower(N, N);
    lower.reserve((count + N) / 2);
    for (int j = 0; j < n; ++j) {
      lower.startVec(j);
      M::InnerIterator it(P, j);
      while (it && it.row() < j)
        ++it;
      if (!it || it.row() != j)
        lower.insertBack(j, j) = 0;
      for (; it; ++it)
        lower.insertBack(it.row(), j) = it.value();
      for (M::InnerIterator a(A, j); a; ++a)
        lower.insertBack(n + a.row(), j) = a.value();
    }
    auto block = blocks.begin();
    end = n;
    int aux = original;
    int split = 0;
    bool sparse = false;
    for (int j = n; j < N; ++j) {
      if (block != blocks.end() && j == n + block->start) {
        end = j + block->length;
        sparse = block->expanded;
        if (sparse) {
          split = block->split ? j + block->split : 0;
          aux += block->rank();
        }
        ++block;
      }
      lower.startVec(j);
      lower.insertBack(j, j) = 0;
      if (sparse && j < end) {
        lower.insertBack(aux - (j < split ? 3 : 2), j) = 0;
        lower.insertBack(aux - 1, j) = 0;
      } else {
        for (int i = j + 1; i < end; ++i)
          lower.insertBack(i, j) = 0;
      }
    }
    lower.finalize();
    auto symmetric = lower.selfadjointView<Eigen::Lower>();
    if (hasDenseTriples(lower)) {
      // Preserve the sparse solver's order. For exact minimum degree,
      // the primals win the final tie against the last three dual rows.
      primalStart = N - n - (N <= exactLimit ? 3 : 0);
      for (int i = 0; i < primalStart; ++i)
        perm.indices()[i] = n + i;
      for (int i = 0; i < n; ++i)
        perm.indices()[primalStart + i] = i;
      for (int i = primalStart + n; i < N; ++i)
        perm.indices()[i] = i;
    } else {
      order(lower, equalityOnly && P.nonZeros() && P.nonZeros() <= n,
            !bounds.empty());
      if (!equalityOnly && pattern.empty() && N >= 256 &&
          bounds.size() == size_t(N - n) && N - n > N / 3 &&
          lower.nonZeros() <= 8 * int64_t(N))
        groupLeaves(lower, bounds);
    }
    Eigen::PermutationMatrix<Eigen::Dynamic> inverse(perm.inverse());
    if (lower.nonZeros() > 4 * int64_t(N) ||
        !permuteSparse(lower, inverse.indices().data()))
      K = symmetric.twistedBy(inverse);
    // Cache permuted offsets for the two update vectors per block, their
    // transposes and the auxiliary pivots. The negative updates share one
    // column of numerical data when their supports do not overlap.
    auto remember = [&](int i, int j) {
      const int r = inverse.indices()[i], c = inverse.indices()[j];
      blockIndex.push_back(int(&K.coeffRef(r, c) - K.valuePtr()));
    };
    // Include a slot for each auxiliary diagonal in addition to the
    // cone off-diagonals counted above.
    blockIndex.reserve(size_t(count - fixed) + (N - original));
    aux = original;
    for (auto [start, length, expanded, cut] : blocks) {
      if (expanded) {
        const int last = aux + (cut ? 2 : 1);
        for (int j = 0; j < 2; ++j)
          for (int i = 0; i < length; ++i) {
            const int target = j ? last : last - (i < cut ? 2 : 1);
            remember(n + start + i, target);
            remember(target, n + start + i);
          }
        for (; aux <= last; ++aux) {
          remember(aux, aux);
          auxSign.push_back(aux == last ? 1 : -1);
        }
      } else {
        hasDenseBlocks = true;
        for (int j = 0; j < length; ++j)
          for (int i = 0; i < length; ++i)
            if (i != j)
              remember(n + start + i, n + start + j);
      }
    }
    // Flatten the symbolic reach and allocate the CSC factor once. Row k
    // appends one entry to each column touched in the elimination tree.
    std::vector<int> parent(N, -1), seen(N, -1);
    reach.reserve(K.nonZeros() / 2);
    for (int k = 0; k < N; ++k) {
      seen[k] = k;
      int p = K.outerIndexPtr()[k];
      while (K.innerIndexPtr()[p] < k) {
        size_t begin = reach.size();
        for (int i = K.innerIndexPtr()[p]; seen[i] != k; i = parent[i]) {
          seen[i] = k;
          if (parent[i] < 0)
            parent[i] = k;
          reach.push_back(uint32_t(i));
          ++colPtr[i + 1];
        }
        std::reverse(reach.begin() + begin, reach.end());
        ++p;
      }
      diag[k] = p;
      info.linsolver.nnzA += p + 1 - K.outerIndexPtr()[k];
      std::reverse(reach.begin() + reachPtr[k], reach.end());
      reachPtr[k + 1] = reach.size();
    }
    info.linsolver.nnzL = reach.size();
    for (int i = 0; i < N; ++i) {
      // The last entry has one fewer predecessor than the row count.
      hasLongColumns |= colPtr[i + 1] > 17;
      colPtr[i + 1] += colPtr[i];
    }
    row.resize(reach.size());
    value.resize(reach.size());
    // Reuse the marks as per-column counts. Every earlier row of
    // column i is already in place when processing row k.
    std::fill(seen.begin(), seen.end(), 0);
#ifdef EIGEN_VECTORIZE_SSE2
    // Mark only the first entry of each group. A preceding triple
    // can span the start of a dense run.
    size_t groupEnd = 0;
#endif
    for (int k = 0; k < N; ++k)
      for (size_t p = reachPtr[k]; p < reachPtr[k + 1]; ++p) {
        const int i = int(reach[p]);
        const int length = seen[i]++;
        const size_t start = colPtr[i];
        row[start + length] = k;
        if (N <= packedLimit)
          reach[p] |= uint32_t(length) << 16;
#ifdef EIGEN_VECTORIZE_SSE2
        // Every later reach containing i also contains its parent,
        // the first row in its column. The parent's active rows thus
        // include the tail of i. Matching counts prove identical tails
        // for three consecutive ancestors. Mark the first update once.
        if (!primalStart && length > 16 && p >= groupEnd &&
            row[start] == i + 1 && row[start + 1] == i + 2 &&
            p + 2 < reachPtr[k + 1] && reach[p + 1] == uint32_t(i + 1) &&
            reach[p + 2] == uint32_t(i + 2) && seen[i + 1] == length - 1 &&
            seen[i + 2] == length - 2) {
          // A full prefix covers every row from i+1 through k-1.
          // Its ancestors therefore have full prefixes too. Stop at
          // the next intervening dependency to preserve update order.
          const size_t last = reachPtr[k + 1];
          if (N <= packedLimit && length == k - i - 1 && p + 3 < last &&
              reach[p + 3] == uint32_t(i + 3)) {
            size_t count = 4;
            while (p + count < last && reach[p + count] == uint32_t(i) + count)
              ++count;
            count -= count % 4;
            reach[p] =
                uint32_t(i) | groupFlag | denseFlag | (uint32_t(count) << 16);
            groupEnd = p + count;
          } else {
            reach[p] |= groupFlag;
            groupEnd = p + 3;
          }
        }
#endif
      }
    if (primalStart)
      schur.resize(n, n);
#ifdef EIGEN_VECTORIZE_SSE2
    if (!primalStart && hasLongColumns) {
      // The first row in a column of L is its elimination-tree parent.
      // All later rows in that column also occur in the parent. Thus,
      // for three consecutive ancestors, matching lengths prove that
      // the row lists after the 3x3 triangular block are identical.
      size_t covered = 0;
      // Keep short columns on the simple loop. At length 16 the
      // common tail contains at least 14 entries per column.
      for (int j = 0; j < N - 2; ++j) {
        const size_t p = colPtr[j], length = colPtr[j + 1] - p;
        if (length >= 16 && row[p] == j + 1 && row[p + 1] == j + 2 &&
            colPtr[j + 2] - colPtr[j + 1] == length - 1 &&
            colPtr[j + 3] - colPtr[j + 2] == length - 2) {
          triples.push_back(j);
          covered += 3 * length - 3;
          j += 2;
        }
      }
      // Keep the simple traversal if few entries would share updates.
      if (covered < value.size() / 4)
        triples.clear();
    }
#endif
  }

  void factor(const V &h, const std::vector<Eigen::MatrixXd> &blocks = {},
              bool recovery = false, bool normwise = false) {
    if (blocks.size() != pattern.size())
      throw std::invalid_argument("missing KKT block values");
    size_t pos = 0, aux = 0;
    for (size_t k = 0; k < blocks.size(); ++k) {
      const auto &block = blocks[k];
      const auto &[start, length, expanded, cut] = pattern[k];
      if (block.rows() != length || block.cols() != (expanded ? 2 : length))
        throw std::invalid_argument("wrong KKT block shape");
      if (expanded) {
        // SOC stores unscaled [v u] with pivots ±eta². Generalized
        // power stores sqrt(mu)*[q+r p] with normalized pivots ±1.
        double scale = cut ? 1. : h[start + 1];
        for (int j = 0; j < 2; ++j)
          for (int i = 0; i < length; ++i) {
            double v = -scale * block(i, j);
            K.valuePtr()[blockIndex[pos++]] = v;
            K.valuePtr()[blockIndex[pos++]] = v;
          }
        for (int j = 0; j < pattern[k].rank(); ++j)
          K.valuePtr()[blockIndex[pos++]] = auxSign[aux++] * scale;
      } else if (length == 3) {
        // Exponential, power and other small blocks dominate many
        // mixed problems. Skip loop/diagonal checks in the 3x3 case.
        auto *data = K.valuePtr();
        for (int i : {1, 2, 3, 5, 6, 7})
          data[blockIndex[pos++]] = -block.data()[i];
      } else {
        for (int j = 0; j < length; ++j)
          for (int i = 0; i < length; ++i)
            if (i != j)
              K.valuePtr()[blockIndex[pos++]] = -block(i, j);
      }
    }
    double norm = 0;
    for (int j = 0; j < N; ++j) {
      int i = perm.indices()[j];
      auto &d = K.valuePtr()[diag[j]];
      if (i >= n && i < original)
        d = -h[i - n];
      norm = std::max(norm, std::abs(d));
    }
    diagNorm = normwise ? norm : 0;
    perturbed = false;
    double reg = opt.static_regularization_enable
                     ? opt.static_regularization_constant +
                           opt.static_regularization_proportional * norm
                     : 0;
    // An unexpected pivot sign can signal cancellation in a nearly
    // singular Schur complement. Retry with a stronger signed shift
    // before replacing individual pivots. Refinement still uses K.
    const double recoveryShift =
        8 * std::sqrt(std::numeric_limits<double>::epsilon());
    const bool retry = opt.static_regularization_enable &&
                       opt.dynamic_regularization_enable &&
                       reg < (recovery ? recoveryShift : retryShift);
    if (!factorNumeric(reg, retry)) {
      perturbed = true;
      if (normwise)
        retried = true;
      // A redundant equality can expose cancellation in a zero pivot's
      // Schur update, whose roundoff can be O(eps / shift). If the usual
      // retry still loses the expected pivot sign, raise the signed shift
      // above sqrt(eps) before allowing individual pivot replacements.
      const bool tryAgain = recovery || (blocks.empty() && h.isZero(0));
      // Row-scaled recovery may already start at or above retryShift.
      // A cancelled pivot there still needs the stronger fallback.
      if (reg >= retryShift ||
          !factorNumeric(retryShift, tryAgain, !blocks.empty()))
        factorNumeric(recoveryShift, false);
    }
  }

private:
  // After eliminating the independent 3x3 blocks, evaluate the remaining
  // columns of L and form the dense Schur complement. As in the generic
  // reach, process triples in reverse order but rows within each in
  // ascending order. Each subtraction contributes in the same order.
  void formSchur(double reg, bool localFloor) {
    const int m = primalStart;
    const auto *a = K.valuePtr();
    const auto *outer = K.outerIndexPtr();
    for (int j = 0; j < n; ++j) {
      auto *col = schur.data() + j * n;
      for (int k = 0; k <= j; ++k)
        col[k] = a[outer[m + j] + m + k];
      double shift = reg;
      if (localFloor)
        shift = std::max(shift, 16 * std::numeric_limits<double>::epsilon() *
                                    std::abs(col[j]));
      col[j] += shift;
    }
    double *v1 = x.data(), *v2 = v1 + n;
    for (int i = m - 3; i >= 0; i -= 3) {
      const double *v0 = a + outer[i] + 3;
      const double *b1 = a + outer[i + 1] + 3;
      const double *b2 = a + outer[i + 2] + 3;
      double *l0 = value.data() + colPtr[i] + 2;
      double *l1 = value.data() + colPtr[i + 1] + 1;
      double *l2 = value.data() + colPtr[i + 2];
      const auto count = n;
      int j = 0;
#ifdef EIGEN_VECTORIZE_SSE2
      for (; j + 1 < count; j += 2) {
        const auto z0 = _mm_loadu_pd(v0 + j);
        const auto z1 = _mm_sub_pd(_mm_loadu_pd(b1 + j),
                                   _mm_mul_pd(z0, _mm_set1_pd(l0[-2])));
        const auto z2 =
            _mm_sub_pd(_mm_sub_pd(_mm_loadu_pd(b2 + j),
                                  _mm_mul_pd(z0, _mm_set1_pd(l0[-1]))),
                       _mm_mul_pd(z1, _mm_set1_pd(l1[-1])));
        _mm_storeu_pd(v1 + j, z1);
        _mm_storeu_pd(v2 + j, z2);
        _mm_storeu_pd(l0 + j, _mm_div_pd(z0, _mm_set1_pd(D[i])));
        _mm_storeu_pd(l1 + j, _mm_div_pd(z1, _mm_set1_pd(D[i + 1])));
        _mm_storeu_pd(l2 + j, _mm_div_pd(z2, _mm_set1_pd(D[i + 2])));
      }
#endif
      for (; j < count; ++j) {
        v1[j] = b1[j] - v0[j] * l0[-2];
        v2[j] = b2[j] - v0[j] * l0[-1] - v1[j] * l1[-1];
        l0[j] = v0[j] / D[i];
        l1[j] = v1[j] / D[i + 1];
        l2[j] = v2[j] / D[i + 2];
      }
      for (j = 0; j < count; ++j) {
        auto *col = schur.data() + j * count;
#ifdef EIGEN_VECTORIZE_SSE2
        updateThree<1, true>(col, j + 1, l0, l1, l2, v0 + j, v1 + j, v2 + j);
#else
        for (int k = 0; k <= j; ++k)
          col[k] = col[k] - v0[j] * l0[k] - v1[j] * l1[k] - v2[j] * l2[k];
#endif
      }
    }
  }

#ifdef EIGEN_VECTORIZE_SSE2
  // Eliminate four consecutive columns at a time in a dense prefix.
  // L stores only the rows strictly below the diagonal. Divisions are
  // independent, but each row and diagonal must retain subtraction order.
  static double denseRun(double *y, int k, int i, int last, double d,
                         const size_t *col, double *a, const double *pivot) {
    for (; i < last; i += 4) {
      double *l0 = a + col[i], *l1 = a + col[i + 1];
      double *l2 = a + col[i + 2], *l3 = a + col[i + 3];
      const double v0 = y[i];
      const double v1 = y[i + 1] - l0[0] * v0;
      const double v2 = y[i + 2] - l0[1] * v0 - l1[0] * v1;
      const double v3 = y[i + 3] - l0[2] * v0 - l1[1] * v1 - l2[0] * v2;
      y[i] = y[i + 1] = y[i + 2] = y[i + 3] = 0;
      const int count = k - i - 4;
      auto storePair = [&](double *lo, double *hi, double x, double z, int j) {
        const auto v = _mm_set_pd(z, x);
        const auto l = _mm_div_pd(v, _mm_loadu_pd(pivot + j));
        _mm_storel_pd(lo, l);
        _mm_storeh_pd(hi, l);
        const auto product = _mm_mul_pd(v, l);
        d -= _mm_cvtsd_f64(product);
        d -= _mm_cvtsd_f64(_mm_unpackhi_pd(product, product));
      };
      // Skip the 4x4 triangular block. The next count entries
      // occupy the same rows, followed by the new entry at row k.
      l0 += 3;
      l1 += 2;
      ++l2;
      storePair(l0 + count, l1 + count, v0, v1, i);
      storePair(l2 + count, l3 + count, v2, v3, i + 2);
      auto *out = y + i + 4;
      const auto z0 = _mm_set1_pd(v0), z1 = _mm_set1_pd(v1);
      const auto z2 = _mm_set1_pd(v2), z3 = _mm_set1_pd(v3);
      auto update = [&](int j) {
        auto x = _mm_loadu_pd(out + j);
        x = _mm_sub_pd(x, _mm_mul_pd(_mm_loadu_pd(l0 + j), z0));
        x = _mm_sub_pd(x, _mm_mul_pd(_mm_loadu_pd(l1 + j), z1));
        x = _mm_sub_pd(x, _mm_mul_pd(_mm_loadu_pd(l2 + j), z2));
        x = _mm_sub_pd(x, _mm_mul_pd(_mm_loadu_pd(l3 + j), z3));
        _mm_storeu_pd(out + j, x);
      };
      int j = 0;
      for (; j + 7 < count; j += 8)
        for (int q = 0; q < 8; q += 2)
          update(j + q);
      for (; j + 1 < count; j += 2)
        update(j);
      if (j < count)
        out[j] = out[j] - v0 * l0[j] - v1 * l1[j] - v2 * l2[j] - v3 * l3[j];
    }
    return d;
  }

  // Apply three columns of L with the same row pattern. Each target is
  // read once, and all three subtractions retain their original order.
  static void updateTriple(double *y, const int *rows, size_t count,
                           const double *a, double v, const double *b, double w,
                           const double *c, double u) {
    const auto z0 = _mm_set1_pd(v), z1 = _mm_set1_pd(w), z2 = _mm_set1_pd(u);
    size_t j = 0;
    while (j + 8 <= count) {
      // Gaps in a long column need only interrupt the affected chunk.
      if (rows[j + 7] - rows[j] == 7) {
        double *out = y + rows[j];
        for (int q = 0; q < 8; q += 2) {
          const auto t0 = _mm_mul_pd(_mm_loadu_pd(a + j + q), z0);
          const auto t1 = _mm_mul_pd(_mm_loadu_pd(b + j + q), z1);
          const auto t2 = _mm_mul_pd(_mm_loadu_pd(c + j + q), z2);
          const auto x = _mm_sub_pd(_mm_loadu_pd(out + q), t0);
          _mm_storeu_pd(out + q, _mm_sub_pd(_mm_sub_pd(x, t1), t2));
        }
        j += 8;
      } else {
        y[rows[j]] = y[rows[j]] - a[j] * v - b[j] * w - c[j] * u;
        ++j;
      }
    }
    for (; j < count; ++j)
      y[rows[j]] = y[rows[j]] - a[j] * v - b[j] * w - c[j] * u;
  }
#endif

  bool factorNumeric(double reg, bool retry, bool localFloor = false) {
    if (N <= packedLimit)
      return factorDispatch<true>(reg, retry, localFloor);
    return factorDispatch<false>(reg, retry, localFloor);
  }

  template <bool Packed>
  bool factorDispatch(double reg, bool retry, bool localFloor) {
#ifdef EIGEN_VECTORIZE_SSE2
    if (hasLongColumns && !primalStart)
      return factorSweep<Packed, true>(reg, retry, localFloor);
#endif
    return factorSweep<Packed, false>(reg, retry, localFloor);
  }

  template <bool Packed, bool GroupColumns>
  bool factorSweep(double reg, bool retry, bool localFloor) {
    const bool limitShift = retry && reg < retryShift;
    double primalShift = reg, equalityShift = reg;
    if (limitShift && retried) {
      if (cancelledBorder) {
        equalityShift = 8 * std::sqrt(std::numeric_limits<double>::epsilon());
      } else {
        primalShift = std::sqrt(reg * retryShift);
        equalityShift = std::sqrt(primalShift * retryShift);
        // Near a solution, active inequalities can drive the same
        // small pivots through zero repeatedly. Once refinement uses
        // the stricter RHS test, advance both shifts one stage while
        // retaining the cap on near-boundary inequalities.
        if (!diagNorm) {
          primalShift = equalityShift;
          equalityShift = retryShift;
        }
      }
    }
    if constexpr (!Packed)
      next = colPtr;
    work.head(N).setZero();
    // Cache the sparse buffers across the numeric sweep.
    double *const y = work.data();
    const int *const outer = K.outerIndexPtr(), *const inner = K.innerIndexPtr();
    const double *const a = K.valuePtr();
    const int *const permuted = perm.indices().data();
    const size_t *const rp = reachPtr.data(), *const col = colPtr.data();
    const auto *const dep = reach.data();
    const int *const r = row.data();
    double *const values = value.data(), *const dval = D.data();
    auto *const offsets = next.data();
    const auto *const diagIndex = diag.data();
    // A leading bound pivot has no incoming updates. Apply the same
    // capped shift, falling back to the full pivot checks at the
    // first exceptional entry or when a local shift floor is needed.
    int first = 0;
    if (leadingBounds && !localFloor) {
      const double threshold = opt.dynamic_regularization_enable
                                   ? opt.dynamic_regularization_eps
                                   : 0.;
      for (; first < leadingBounds; ++first) {
        const double input = a[diagIndex[first]];
        const double d =
            input - (limitShift ? std::min(reg, -.01 * input) : reg);
        if (!(input < 0 && d <= -threshold && std::isfinite(d)))
          break;
        dval[first] = d;
      }
    }
    for (int k = first; k < N; ++k) {
      const bool tail = primalStart && k >= primalStart && k < primalStart + n;
      // All leading triples have already contributed to each primal
      // column in formSchur. Skip that prefix of the symbolic reach.
      if (tail) {
        if (k == primalStart)
          formSchur(reg, localFloor);
        const int j = k - primalStart;
        for (int p = 0; p < j; ++p)
          y[primalStart + p] = schur(p, j);
      } else {
        for (int p = outer[k]; p < diagIndex[k]; ++p)
          y[inner[p]] = a[p];
      }
      int index = permuted[k];
      int sign = index < n          ? 1
                 : index < original ? -1
                                    : auxSign[index - original];
      double d;
      if (tail) {
        d = schur(k - primalStart, k - primalStart);
      } else {
        // For nearly active inequalities a fixed shift can dominate s/z
        // and prevent refinement from recovering the unshifted solution.
        // Limit the first shift to 1% of s/z. Keep the full shift on zero
        // (equality) diagonals and on the safety retry.
        d = a[diagIndex[k]];
        double shift = reg;
        // Consecutive Newton systems often lose the same pivot sign.
        // On mixed QPs reuse a stronger shift after a failed sweep,
        // keeping the active-inequality cap and the full safety retry.
        if (sign > 0)
          shift = primalShift;
        else if (!d)
          shift = equalityShift;
        if (limitShift && sign < 0 && d < 0)
          shift = std::min(reg, -0.01 * d);
        // Near a cone boundary the largest curvature can be many orders
        // above other pivots. Keep the retry shift representable on each
        // diagonal without perturbing every row by the largest scale.
        if (localFloor)
          shift = std::max(shift, 16 * std::numeric_limits<double>::epsilon() *
                                      std::abs(d));
        d += sign * shift;
      }
      for (size_t p = rp[k] + (tail ? primalStart : 0); p < rp[k + 1]; ++p) {
        const uint32_t entry = dep[p];
        const int i = int(entry & (Packed ? denseFlag - 1 : ~groupFlag));
        double v = y[i];
        // The column update below is independent of this division.
        const double l = v / dval[i];
        const size_t start = col[i];
        const size_t end =
            Packed ? start + ((entry & ~groupFlag) >> 16) : offsets[i];
        size_t t = start;
#ifdef EIGEN_VECTORIZE_SSE2
        const size_t length = end - start;
        if (GroupColumns && (entry & groupFlag)) {
          if (Packed && (entry & denseFlag)) {
            const int count = int(length);
            d = denseRun(y, k, i, i + count, d, col, values, dval);
            p += count - 1;
            continue;
          }
          const double w = y[i + 1] - values[start] * v;
          const double u = w / dval[i + 1];
          y[i] = y[i + 1] = 0;
          const double q =
              y[i + 2] - values[start + 1] * v - values[col[i + 1]] * w;
          const double e = q / dval[i + 2];
          y[i + 2] = 0;
          updateTriple(y, r + start + 2, length - 2, values + start + 2, v,
                       values + col[i + 1] + 1, w, values + col[i + 2], q);
          d -= v * l;
          d -= w * u;
          d -= q * e;
          values[end] = l;
          values[col[i + 1] + length - 1] = u;
          values[col[i + 2] + length - 2] = e;
          if constexpr (!Packed) {
            offsets[i] = end + 1;
            ++offsets[i + 1];
            ++offsets[i + 2];
          }
          p += 2;
          continue;
        }
        // Rows strictly increase in each column of L. If the two ends
        // span exactly the active length, there are no gaps.
        if (length >= 8 && r[end - 1] - r[start] == int(length - 1)) {
          auto *out = y + r[start];
          const auto scale = _mm_set1_pd(v);
          for (; t + 1 < end; t += 2, out += 2) {
            const auto update = _mm_mul_pd(_mm_loadu_pd(values + t), scale);
            _mm_storeu_pd(out, _mm_sub_pd(_mm_loadu_pd(out), update));
          }
        }
#endif
        for (; t < end; ++t)
          y[r[t]] -= values[t] * v;
        y[i] = 0;
        d -= v * l;
        values[end] = l;
        if constexpr (!Packed)
          offsets[i] = end + 1;
      }
      // Compare once per pivot. An unordered comparison also fails.
      if (!(std::abs(d) <= std::numeric_limits<double>::max())) {
        if (retry)
          return false;
        throw Failure{};
      }
      if (retry && sign * d <= 0) {
        // A cancelled final equality pivot can lose O(eps / shift)
        // after all eliminations. Use the existing recovery floor on
        // subsequent equality diagonals only.
        if (limitShift && diagNorm && k == N - 1 && sign < 0 &&
            a[diagIndex[k]] == 0)
          cancelledBorder = true;
        if (k >= primalStart)
          return false;
        // A cancelled pivot in an isolated dual triple can be shifted
        // locally. Retrying the whole KKT matrix can perturb the other
        // near-boundary blocks by far more than this individual shift.
        d = sign * retryShift;
      }
      if (opt.dynamic_regularization_enable &&
          sign * d < opt.dynamic_regularization_eps) {
        d = sign * opt.dynamic_regularization_delta;
        perturbed = true;
      }
      if (sign * d <= 0)
        throw Failure{};
      dval[k] = d;
    }
    return true;
  }

public:
  V solve(const V &rhs) {
    V result(original);
    solve(rhs, result);
    return result;
  }
  void solve(const V &rhs, V &result) { solvePanel<1>({&rhs}, {&result}); }
  // A correction to an already converged point is checked against
  // the original equations directly. Avoid nested refinement here.
  void solveCorrection(const V &rhs, V &result) {
    solvePanel<1>({&rhs}, {&result}, false);
  }
  void solvePair(const V &a, V &u, const V &b, V &v,
                 bool earlyPredictor = false) {
    // A large regularization shift can swamp a weak pivot even when an
    // unrelated diagonal makes the normwise residual appear small.
    const double shift = opt.static_regularization_constant +
                         opt.static_regularization_proportional * diagNorm;
    const bool refine = !earlyPredictor || !diagNorm || perturbed ||
                        cancelledBorder || shift > opt.tol_feas;
    solvePanel<2>({&a, &b}, {&u, &v}, refine);
  }

private:
  template <int Width>
  void solvePanel(std::array<const V *, Width> rhs,
                  std::array<V *, Width> result, bool refine = true) {
    Panel<Width> base(work.data(), Width, N), sol(x.data(), Width, N),
        res(residual.data(), Width, N), tmp(trial.data(), Width, N);
    // Cache the buffers across the permutation loops. The paired RHS
    // uses consecutive slots, including two zeros for auxiliary pivots.
    const int *index = perm.indices().data();
    const double *left = rhs.front()->data(), *right = rhs.back()->data();
    double *start = sol.data(), *saved = base.data();
    for (int j = 0; j < N; ++j) {
      const int i = index[j];
      start[Width * j] = saved[Width * j] = i < original ? left[i] : 0;
      if constexpr (Width == 2)
        start[2 * j + 1] = saved[2 * j + 1] = i < original ? right[i] : 0;
    }
    auto *currentPoint = &sol, *candidatePoint = &tmp;
    substitute<Width>(sol.data());
    if (refine && opt.iterative_refinement_enable &&
        opt.iterative_refinement_max_iter) {
      auto norm = computeResidual<Width>(sol, base, res);
      std::array<double, Width> tol, guard{};
      tol.fill(opt.iterative_refinement_abstol);
      // Try the first correction even below tolerance. Refine each RHS
      // independently: a zero norm freezes an accepted or rejected result,
      // since no subsequent candidate can be strictly smaller than zero.
      for (unsigned i = 0; i < opt.iterative_refinement_max_iter; ++i) {
        substitute<Width>(res.data());
        *candidatePoint = *currentPoint + res;
        const auto nextNorm = computeResidual<Width>(*candidatePoint, base, res);
        bool more = false;
        std::array<bool, Width> accept{};
        const bool finite = finiteEntries(res.data(), res.size());
        for (int c = 0; c < Width; ++c) {
          const double candidate = nextNorm[c];
          accept[c] =
              candidate < norm[c] && (finite || res.row(c).isFinite().all());
          if (!accept[c]) {
            norm[c] = 0;
            continue;
          }

          // Most corrections already meet absolute tolerance. Only
          // scan an RHS for its norm if relative tolerance can matter.
          if (i == 0 && candidate > tol[c]) {
            const double b = rhs[c]->template lpNorm<Eigen::Infinity>();
            tol[c] += opt.iterative_refinement_reltol * b;
            const double cap = std::min(
                opt.tol_feas, std::sqrt(std::numeric_limits<double>::epsilon()));
            guard[c] = cap * std::max(1., b);
          }
          // On mixed QPs a shrinking slack may coexist with a large
          // diagonal on another row. Use a conservative normwise
          // backward error test: max |diag(K)| is a lower bound for
          // ||K||_inf. Recheck the scale on each improved candidate.
          double limit = tol[c];
          if (candidate > limit && candidate <= guard[c] && diagNorm > 0) {
            // The backward error alone can hide a large correction
            // when disjoint rows have very different magnitudes.
            double point = 0, step = 0;
            const double *a = candidatePoint->data() + c;
            const double *b = currentPoint->data() + c;
            for (int k = 0; k < N; ++k) {
              point = std::max(point, std::abs(a[Width * k]));
              step = std::max(step, std::abs(a[Width * k] - b[Width * k]));
            }
            const double scale =
                opt.iterative_refinement_reltol * diagNorm * point;
            if (std::isfinite(scale) &&
                step <= std::sqrt(opt.tol_feas) * std::max(1., point))
              limit += scale;
          }
          if (candidate > limit &&
              opt.iterative_refinement_stop_ratio * candidate <= norm[c]) {
            more = true;
            norm[c] = candidate;
          } else
            norm[c] = 0;
        }
        if (accept.front() && accept.back()) {
          // A whole panel can be accepted without copying it. Partial
          // acceptance must leave the other direction untouched.
          std::swap(currentPoint, candidatePoint);
        } else {
          for (int c = 0; c < Width; ++c)
            if (accept[c])
              currentPoint->row(c) = candidatePoint->row(c);
        }
        if (!more)
          break;
      }
    }
    if (!finiteEntries(currentPoint->data(), sol.size()))
      throw Failure{};
    for (int c = 0; c < Width; ++c)
      result[c]->resize(original);
    double *u = result.front()->data(), *v = result.back()->data();
    const double *out = currentPoint->data();
    for (int j = 0; j < N; ++j) {
      const int i = index[j];
      if (i < original) {
        u[i] = out[Width * j];
        if constexpr (Width == 2)
          v[i] = out[2 * j + 1];
      }
    }
  }
};
} // namespace clarabel::detail
