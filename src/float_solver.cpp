#include "float_solver.hpp"
#include "settings_fields.hpp"

namespace clarabel {
namespace {
template <class To, class From>
DefaultSettings<To> convert_settings(const DefaultSettings<From> &src) {
  DefaultSettings<To> result;
  detail::visit_settings(
      [](const char *, const auto &value, auto &out) {
        out = static_cast<std::decay_t<decltype(out)>>(value);
      },
      src, result);
  return result;
}

DefaultInfo<float> convert_info(const DefaultInfo<> &src) {
  DefaultInfo<float> dst;
  dst.status = src.status;
  dst.iterations = src.iterations;
  dst.linsolver = {src.linsolver.threads, src.linsolver.direct,
                   src.linsolver.name, src.linsolver.nnzA, src.linsolver.nnzL};
  dst.cost_primal = static_cast<float>(src.cost_primal);
  dst.cost_dual = static_cast<float>(src.cost_dual);
  dst.res_primal = static_cast<float>(src.res_primal);
  dst.res_dual = static_cast<float>(src.res_dual);
  dst.gap_abs = static_cast<float>(src.gap_abs);
  dst.gap_rel = static_cast<float>(src.gap_rel);
  dst.ktratio = static_cast<float>(src.ktratio);
  dst.solve_time = static_cast<float>(src.solve_time);
  dst.mu = static_cast<float>(src.mu);
  dst.sigma = static_cast<float>(src.sigma);
  dst.step_length = static_cast<float>(src.step_length);
  dst.res_primal_inf = static_cast<float>(src.res_primal_inf);
  dst.res_dual_inf = static_cast<float>(src.res_dual_inf);
  return dst;
}

std::vector<SupportedConeT<>>
widen(const std::vector<SupportedConeT<float>> &input) {
  std::vector<SupportedConeT<>> result;
  result.reserve(input.size());
  for (const auto &cone : input) {
    validate_cone(cone);
    auto &c = result.emplace_back(cone.dim, cone.kind);
    c.order = cone.order;
    c.alpha.assign(cone.alpha.begin(), cone.alpha.end());
    // A sum equal to one at float precision can fail the double test.
    if (cone.kind == ConeKind::Power) {
      c.alpha[1] = 1. - c.alpha[0];
    } else if (cone.kind == ConeKind::GenPower) {
      double sum = 0;
      for (double v : c.alpha)
        sum += v;
      for (double &v : c.alpha)
        v /= sum;
    }
  }
  return result;
}

Eigen::VectorXd widen(const float *v, uintptr_t count) {
  if ((!v && count) || count > std::numeric_limits<int>::max())
    throw std::invalid_argument("invalid float update");
  return Eigen::Map<const Eigen::VectorXf>(v, count).cast<double>();
}
} // namespace

DefaultSolver<float>::DefaultSolver(DefaultSolver<double> solver)
    : core(std::move(solver)) {
  copy_solution();
}

DefaultSolver<float>::DefaultSolver(
    const M &p, const V &linear, const M &a, const V &rhs,
    const std::vector<SupportedConeT<float>> &cones,
    DefaultSettings<float> settings)
    : DefaultSolver(DefaultSolver<double>(
          p.cast<double>(), linear.cast<double>(), a.cast<double>(),
          rhs.cast<double>(), widen(cones),
          convert_settings<double>(settings))) {}

void DefaultSolver<float>::copy_solution() {
  auto r = core.solution();
  x = r.x.cast<float>();
  z = r.z.cast<float>();
  s = r.s.cast<float>();
}

void DefaultSolver<float>::solve() {
  core.solve();
  copy_solution();
}

DefaultInfo<float> DefaultSolver<float>::info() const {
  return convert_info(core.info());
}

DefaultSolution<float> DefaultSolver<float>::solution() {
  auto r = info();
  return {{x.data(), x.size()}, {z.data(), z.size()},
          {s.data(), s.size()}, r.status,
          r.cost_primal,        r.cost_dual,
          r.solve_time,         r.iterations,
          r.res_primal,         r.res_dual};
}

DefaultSettings<float> DefaultSolver<float>::get_settings() const {
  return convert_settings<float>(core.get_settings());
}

void DefaultSolver<float>::update_settings(
    const DefaultSettings<float> &value) {
  core.update_settings(convert_settings<double>(value));
}

void DefaultSolver<float>::set_termination_callback(
    std::function<bool(const DefaultInfo<float> &)> callback) {
  if (!callback)
    return unset_termination_callback();
  core.set_termination_callback(
      [fn = std::move(callback)](const DefaultInfo<> &i) {
        return fn(convert_info(i));
      });
}

void DefaultSolver<float>::set_termination_callback(
    int (*callback)(DefaultInfo<float> &, void *), void *data) {
  if (!callback)
    throw std::invalid_argument("null callback");
  set_termination_callback([callback, data](DefaultInfo<float> info) {
    return callback(info, data) != 0;
  });
}

void DefaultSolver<float>::update_P(const M &matrix) {
  core.update_P(Eigen::SparseMatrix<double>(matrix.cast<double>()));
}
void DefaultSolver<float>::update_A(const M &matrix) {
  core.update_A(Eigen::SparseMatrix<double>(matrix.cast<double>()));
}
void DefaultSolver<float>::update_P(Values values) {
  update_P(values.data(), values.size());
}
void DefaultSolver<float>::update_P(const float *values, uintptr_t count) {
  core.update_P(widen(values, count));
}
void DefaultSolver<float>::update_P(Indices indices, Values values) {
  detail::check_lengths(indices.size(), values.size());
  update_P(indices.data(), values.data(), values.size());
}
void DefaultSolver<float>::update_P(const uintptr_t *indices,
                                    const float *values, uintptr_t count) {
  core.update_P(indices, widen(values, count).data(), count);
}
void DefaultSolver<float>::update_A(Values values) {
  update_A(values.data(), values.size());
}
void DefaultSolver<float>::update_A(const float *values, uintptr_t count) {
  core.update_A(widen(values, count));
}
void DefaultSolver<float>::update_A(Indices indices, Values values) {
  detail::check_lengths(indices.size(), values.size());
  update_A(indices.data(), values.data(), values.size());
}
void DefaultSolver<float>::update_A(const uintptr_t *indices,
                                    const float *values, uintptr_t count) {
  core.update_A(indices, widen(values, count).data(), count);
}
void DefaultSolver<float>::update_q(Values values) {
  update_q(values.data(), values.size());
}
void DefaultSolver<float>::update_q(const float *values, uintptr_t count) {
  core.update_q(widen(values, count));
}
void DefaultSolver<float>::update_q(Indices indices, Values values) {
  detail::check_lengths(indices.size(), values.size());
  update_q(indices.data(), values.data(), values.size());
}
void DefaultSolver<float>::update_q(const uintptr_t *indices,
                                    const float *values, uintptr_t count) {
  core.update_q(indices, widen(values, count).data(), count);
}
void DefaultSolver<float>::update_b(Values values) {
  update_b(values.data(), values.size());
}
void DefaultSolver<float>::update_b(const float *values, uintptr_t count) {
  core.update_b(widen(values, count));
}
void DefaultSolver<float>::update_b(Indices indices, Values values) {
  detail::check_lengths(indices.size(), values.size());
  update_b(indices.data(), values.data(), values.size());
}
void DefaultSolver<float>::update_b(const uintptr_t *indices,
                                    const float *values, uintptr_t count) {
  core.update_b(indices, widen(values, count).data(), count);
}
#ifdef FEATURE_SERDE
DefaultSolver<float> DefaultSolver<float>::load_from_file(
    const std::string &path, std::optional<DefaultSettings<float>> settings) {
  if (settings)
    return DefaultSolver(DefaultSolver<double>::load_from_file(
        path, convert_settings<double>(*settings)));
  return DefaultSolver(DefaultSolver<double>::load_from_file(path));
}
#endif
} // namespace clarabel
