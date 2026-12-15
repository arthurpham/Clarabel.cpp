#pragma once
#include <Eigen/Sparse>
#include <cstdint>
#include <type_traits>
#include <vector>
namespace clarabel {
enum class SolverStatus {
  Unsolved,
  Solved,
  PrimalInfeasible,
  DualInfeasible,
  AlmostSolved,
  AlmostPrimalInfeasible,
  AlmostDualInfeasible,
  MaxIterations,
  MaxTime,
  NumericalError,
  InsufficientProgress
};
template <class T = double> struct SupportedConeT {
  size_t dim;
  bool equality;
};
template <class T = double> struct ZeroConeT : SupportedConeT<T> {
  explicit ZeroConeT(size_t n) : SupportedConeT<T>{n, true} {}
};
template <class T = double> struct NonnegativeConeT : SupportedConeT<T> {
  explicit NonnegativeConeT(size_t n) : SupportedConeT<T>{n, false} {}
};
template <class T = double> struct DefaultSettings {
  uint32_t max_iter = 200, max_threads = 1, equilibrate_max_iter = 10,
           iterative_refinement_max_iter = 10;
  bool verbose = false, equilibrate_enable = true,
       static_regularization_enable = true,
       dynamic_regularization_enable = true, iterative_refinement_enable = true;
  T tol_feas = 1e-8, tol_gap_abs = 1e-8, tol_gap_rel = 1e-8,
    tol_infeas_abs = 1e-8, tol_infeas_rel = 1e-8, tol_ktratio = 1e-6;
  T reduced_tol_feas = 1e-4, reduced_tol_gap_abs = 5e-5,
    reduced_tol_gap_rel = 5e-5;
  T max_step_fraction = .99, equilibrate_min_scaling = 1e-4,
    equilibrate_max_scaling = 1e4;
  T static_regularization_constant = 1e-10,
    static_regularization_proportional = 5e-32,
    dynamic_regularization_eps = 1e-13, dynamic_regularization_delta = 2e-7;
  T iterative_refinement_abstol = 1e-12, iterative_refinement_reltol = 1e-13;
  static DefaultSettings default_settings() { return {}; }
};
template <class T = double> struct DefaultInfo {
  SolverStatus status = SolverStatus::Unsolved;
  T cost_primal = 0, cost_dual = 0, res_primal = 0, res_dual = 0, gap_abs = 0,
    gap_rel = 0, ktratio = 0, solve_time = 0;
  uint32_t iterations = 0;
  struct {
    int threads = 1;
    size_t nnzA = 0, nnzL = 0;
  } linsolver;
};
template <class T = double> struct DefaultSolution {
  Eigen::Map<Eigen::VectorX<T>> x, z, s;
  SolverStatus status;
  T obj_val, obj_val_dual, solve_time;
  uint32_t iterations;
  T r_prim, r_dual;
};
template <class T = double> class DefaultSolver {
  static_assert(std::is_same_v<T, double>);
  using V = Eigen::VectorX<T>;
  using M = Eigen::SparseMatrix<T>;
  M P, A;
  V q, b, x, z, s;
  std::vector<bool> inequality;
  DefaultSettings<T> settings;
  DefaultInfo<T> stats;

public:
  DefaultSolver(const M &, const V &, const M &, const V &,
                const std::vector<SupportedConeT<T>> &,
                DefaultSettings<T> = {});
  void solve();
  DefaultInfo<T> info() const { return stats; }
  DefaultSolution<T> solution() {
    return {{x.data(), x.size()}, {z.data(), z.size()}, {s.data(), s.size()},
            stats.status,         stats.cost_primal,    stats.cost_dual,
            stats.solve_time,     stats.iterations,     stats.res_primal,
            stats.res_dual};
  }
};
template <>
DefaultSolver<double>::DefaultSolver(
    const Eigen::SparseMatrix<double> &, const Eigen::VectorXd &,
    const Eigen::SparseMatrix<double> &, const Eigen::VectorXd &,
    const std::vector<SupportedConeT<double>> &, DefaultSettings<double>);
template <> void DefaultSolver<double>::solve();
} // namespace clarabel
