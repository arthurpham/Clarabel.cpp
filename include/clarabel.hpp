#pragma once
#include "cones.hpp"
#include <Eigen/Sparse>
#include <atomic>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <type_traits>
#include <utility>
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
  InsufficientProgress,
  CallbackTerminated
};
inline std::atomic<double> infinity_bound{1e20};
inline double get_infinity() { return infinity_bound.load(); }
inline void set_infinity(double x) {
  if (!(x > 0))
    throw std::invalid_argument("infinity bound");
  infinity_bound = x;
}
inline void default_infinity() { set_infinity(1e20); }
inline void reset_infinity() { set_infinity(1e20); }
struct ClarabelDirectSolveMethods : std::string {
  using std::string::string;
  static constexpr auto AUTO = "auto", QDLDL = "qdldl";
};
struct ClarabelCliqueMergeMethods : std::string {
  using std::string::string;
  static constexpr auto CLIQUE_GRAPH = "clique_graph",
                        PARENT_CHILD = "parent_child", NONE = "none";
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
  double time_limit = std::numeric_limits<double>::infinity();
  T reduced_tol_infeas_abs = 5e-12, reduced_tol_infeas_rel = 5e-5,
    reduced_tol_ktratio = 1e-4, min_terminate_step_length = 0,
    min_switch_step_length = .1, linesearch_backtrack_step = .8,
    iterative_refinement_stop_ratio = 1;
  bool presolve_enable = true, input_sparse_dropzeros = false,
       direct_kkt_solver = true;
  bool chordal_decomposition_enable = true,
       chordal_decomposition_compact = true,
       chordal_decomposition_complete_dual = true;
  std::string chordal_decomposition_merge_method = "clique_graph";
  std::string direct_solve_method = "qdldl";
  static DefaultSettings default_settings() { return {}; }
};
template <class T = double> struct DefaultInfo {
  SolverStatus status = SolverStatus::Unsolved;
  T cost_primal = 0, cost_dual = 0, res_primal = 0, res_dual = 0, gap_abs = 0,
    gap_rel = 0, ktratio = 0, solve_time = 0;
  T mu = 0, sigma = 0, step_length = 0, res_primal_inf = 0, res_dual_inf = 0;
  uint32_t iterations = 0;
  struct {
    int threads = 1;
    bool direct = true;
    std::string name = "qdldl";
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
namespace detail {
class KKT;
struct Scaling;
void validate_settings(const DefaultSettings<> &);
}
template <class T = double> class DefaultSolver {
  static_assert(std::is_same_v<T, double>);
  using V = Eigen::VectorX<T>;
  using M = Eigen::SparseMatrix<T>;
  M P, A;
  V q, b, x, z, s;
  std::vector<bool> inequality;
  DefaultSettings<T> settings;
  // A later set_infinity() must not change the meaning of stored bounds.
  double infinity_limit;
  DefaultInfo<T> stats;
  std::vector<SupportedConeT<T>> cone_specs;
  bool conic = false;
  void solve_impl(bool original);
  bool solve_chordal();
  bool solve_slacks(double alreadyElapsed);
  bool solve_reduced(double alreadyElapsed);
  bool qp_certificate(bool equalities);
  bool recover_equalities();
  bool solve_small_equalities();
  bool solve_small_active();
  bool solve_linear_slices(double alreadyElapsed);
  bool solve_envelopes(double alreadyElapsed);
  bool polish_active(double alreadyElapsed);
  bool solve_reduced_tails(double alreadyElapsed);
  bool run_reduced(DefaultSolver &sub, double elapsed);
  bool check_qp_solution(const V &px, const V &ax, const V &atz, double tau,
                         double costScale);
  bool verify_equations(const DefaultInfo<T> &info, const V &px, const V &atz,
                        bool active, bool absolute = false) const;
  bool accept_correction(V &, V &, V &, const detail::Scaling &, double tau,
                         double kappa, int degree);
  bool refine_qp(detail::KKT &, const detail::Scaling &,
                 const DefaultSettings<> &, double tau, double kappa,
                 int degree, double remaining, bool project = false);
  enum class Reduction { General, ActiveSet, ExactRows, Refinement };
  bool accept_reduced(const DefaultInfo<T> &info, const V &px, const V &ax,
                      Reduction mode = Reduction::General);
  enum class Retry { Done, Ordering, Embedding, Recovery, SmallConic };
  enum class IpmMode { Automatic, Standard, Recovery, ScaleRhs };
  Retry solve_ipm(IpmMode, double alreadyElapsed, const DefaultSettings<> &,
                  bool original);
  bool dropped_zeros = false;
  std::function<bool(const DefaultInfo<T> &)> termination_callback;
  // Only print_to_buffer() exposes an internal buffer. A supplied stream
  // can also be an ostringstream, but belongs to the caller.
  struct PrintBuffer final : std::ostringstream {};
  std::shared_ptr<std::ostream> owned_output;
  std::ostream *output = &std::cout;
  DefaultSolver(const M &, const V &, const M &, const V &,
                const std::vector<SupportedConeT<T>> &, DefaultSettings<T>,
                double bound);

public:
  DefaultSolver(const M &, const V &, const M &, const V &,
                const std::vector<SupportedConeT<T>> &,
                DefaultSettings<T> = {});
  void solve();
  using Values = Eigen::Ref<const V>;
  using Indices = Eigen::Ref<const Eigen::VectorX<uintptr_t>>;
  bool is_data_update_allowed() const;
  void update_P(const M &matrix);
  void update_P(Values values);
  void update_P(const T *values, uintptr_t count);
  void update_P(Indices index, Values values);
  void update_P(const uintptr_t *index, const T *values, uintptr_t count);
  void update_A(const M &matrix);
  void update_A(Values values);
  void update_A(const T *values, uintptr_t count);
  void update_A(Indices index, Values values);
  void update_A(const uintptr_t *index, const T *values, uintptr_t count);
  void update_q(Values values);
  void update_q(const T *values, uintptr_t count);
  void update_q(Indices index, Values values);
  void update_q(const uintptr_t *index, const T *values, uintptr_t count);
  void update_b(Values values);
  void update_b(const T *values, uintptr_t count);
  void update_b(Indices index, Values values);
  void update_b(const uintptr_t *index, const T *values, uintptr_t count);
  template <class PData, class QData, class AData, class BData>
  void update_data(const PData &, const QData &, const AData &, const BData &);
#ifdef FEATURE_SERDE
  void save_to_file(const std::string &) const;
  static DefaultSolver load_from_file(
      const std::string &,
      std::optional<DefaultSettings<T>> override_settings = std::nullopt);
#endif
  void set_termination_callback(
      std::function<bool(const DefaultInfo<T> &)> callback) {
    termination_callback = std::move(callback);
  }
  void set_termination_callback(int (*callback)(DefaultInfo<T> &, void *),
                                void *data) {
    if (!callback)
      throw std::invalid_argument("null callback");
    termination_callback = [callback, data](DefaultInfo<T> info) {
      return callback(info, data) != 0;
    };
  }
  void unset_termination_callback() { termination_callback = {}; }
  void print_to_stdout() {
    owned_output.reset();
    output = &std::cout;
  }
  void print_to_stream(std::shared_ptr<std::ostream> stream) {
    if (!stream)
      throw std::invalid_argument("null print stream");
    owned_output = std::move(stream);
    output = owned_output.get();
  }
  void print_to_sink() {
    // An ostream without a stream buffer discards writes without storing them.
    print_to_stream(std::make_shared<std::ostream>(nullptr));
  }
  void print_to_buffer() { print_to_stream(std::make_shared<PrintBuffer>()); }
  void print_to_file(const std::string &path) {
    auto file = std::make_shared<std::ofstream>(path);
    if (!*file)
      throw std::runtime_error("cannot open log file");
    file->setf(std::ios::unitbuf);
    print_to_stream(std::move(file));
  }
  std::string get_print_buffer() const {
    auto buf = dynamic_cast<PrintBuffer *>(output);
    if (!buf)
      throw std::logic_error("no print buffer");
    return buf->str();
  }
  DefaultSettings<T> get_settings() const { return settings; }
  void update_settings(const DefaultSettings<T> &value) {
    detail::validate_settings(value);
    settings = value;
  }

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
template <>
DefaultSolver<double>::DefaultSolver(
    const Eigen::SparseMatrix<double> &, const Eigen::VectorXd &,
    const Eigen::SparseMatrix<double> &, const Eigen::VectorXd &,
    const std::vector<SupportedConeT<double>> &, DefaultSettings<double>,
    double);
template <> void DefaultSolver<double>::solve();
template <> void DefaultSolver<double>::solve_impl(bool original);
template <> bool DefaultSolver<double>::solve_chordal();
template <> bool DefaultSolver<double>::solve_slacks(double);
template <> bool DefaultSolver<double>::solve_reduced(double);
template <> bool DefaultSolver<double>::qp_certificate(bool equalities);
template <> bool DefaultSolver<double>::recover_equalities();
template <> bool DefaultSolver<double>::solve_small_equalities();
template <> bool DefaultSolver<double>::solve_small_active();
template <> bool DefaultSolver<double>::solve_linear_slices(double);
template <> bool DefaultSolver<double>::solve_envelopes(double);
template <> bool DefaultSolver<double>::polish_active(double);
template <> bool DefaultSolver<double>::solve_reduced_tails(double);
template <> bool DefaultSolver<double>::run_reduced(DefaultSolver &, double);
template <>
bool DefaultSolver<double>::check_qp_solution(const V &, const V &, const V &,
                                              double, double);
template <>
bool DefaultSolver<double>::verify_equations(const DefaultInfo<> &, const V &,
                                             const V &, bool, bool) const;
template <>
bool DefaultSolver<double>::accept_correction(V &, V &, V &,
                                              const detail::Scaling &, double,
                                              double, int);
template <>
bool DefaultSolver<double>::refine_qp(detail::KKT &, const detail::Scaling &,
                                      const DefaultSettings<> &, double, double,
                                      int, double, bool);
template <>
bool DefaultSolver<double>::accept_reduced(const DefaultInfo<> &, const V &,
                                           const V &, Reduction);
#ifdef FEATURE_SERDE
template <> void DefaultSolver<double>::save_to_file(const std::string &) const;
template <>
DefaultSolver<double>
DefaultSolver<double>::load_from_file(const std::string &,
                                      std::optional<DefaultSettings<double>>);
#endif
} // namespace clarabel
#include "updates.hpp"

#include "builder.hpp"
#include "float_solver.hpp"
