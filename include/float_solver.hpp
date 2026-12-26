#pragma once
#include "clarabel.hpp"

namespace clarabel {
// Preserve the float interface while using the same double-precision KKT
// factorization, stopping criteria and certificate checks as DefaultSolver<>.
template <> class DefaultSolver<float> {
  using V = Eigen::VectorXf;
  using M = Eigen::SparseMatrix<float>;
  DefaultSolver<double> core;
  V x, z, s;
  explicit DefaultSolver(DefaultSolver<double> solver);
  void copy_solution();

public:
  using Values = Eigen::Ref<const V>;
  using Indices = Eigen::Ref<const Eigen::VectorX<uintptr_t>>;
  DefaultSolver(const M &, const V &, const M &, const V &,
                const std::vector<SupportedConeT<float>> &,
                DefaultSettings<float> = {});
  void solve();
  DefaultInfo<float> info() const;
  DefaultSolution<float> solution();
  DefaultSettings<float> get_settings() const;
  void update_settings(const DefaultSettings<float> &);
  void
      set_termination_callback(std::function<bool(const DefaultInfo<float> &)>);
  void set_termination_callback(int (*)(DefaultInfo<float> &, void *), void *);
  void unset_termination_callback() { core.unset_termination_callback(); }
  void print_to_stdout() { core.print_to_stdout(); }
  void print_to_stream(std::shared_ptr<std::ostream> stream) {
    core.print_to_stream(std::move(stream));
  }
  void print_to_sink() { core.print_to_sink(); }
  void print_to_buffer() { core.print_to_buffer(); }
  void print_to_file(const std::string &path) { core.print_to_file(path); }
  std::string get_print_buffer() const { return core.get_print_buffer(); }
  bool is_data_update_allowed() const { return core.is_data_update_allowed(); }

  void update_P(const M &matrix);
  void update_A(const M &matrix);
  void update_P(Values values);
  void update_P(const float *values, uintptr_t count);
  void update_P(Indices index, Values values);
  void update_P(const uintptr_t *index, const float *values, uintptr_t count);
  void update_A(Values values);
  void update_A(const float *values, uintptr_t count);
  void update_A(Indices index, Values values);
  void update_A(const uintptr_t *index, const float *values, uintptr_t count);
  void update_q(Values values);
  void update_q(const float *values, uintptr_t count);
  void update_q(Indices index, Values values);
  void update_q(const uintptr_t *index, const float *values, uintptr_t count);
  void update_b(Values values);
  void update_b(const float *values, uintptr_t count);
  void update_b(Indices index, Values values);
  void update_b(const uintptr_t *index, const float *values, uintptr_t count);
  template <class PData, class QData, class AData, class BData>
  void update_data(const PData &p, const QData &linear, const AData &a,
                   const BData &rhs) {
    core.update_data(
        p.template cast<double>().eval(), linear.template cast<double>().eval(),
        a.template cast<double>().eval(), rhs.template cast<double>().eval());
  }
#ifdef FEATURE_SERDE
  void save_to_file(const std::string &path) const { core.save_to_file(path); }
  static DefaultSolver load_from_file(
      const std::string &,
      std::optional<DefaultSettings<float>> override_settings = std::nullopt);
#endif
};
} // namespace clarabel
