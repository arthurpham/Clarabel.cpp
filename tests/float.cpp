#include <clarabel.hpp>
#include <cstdio>
#include <stdexcept>
#include <type_traits>

using namespace clarabel;
using M = Eigen::SparseMatrix<float>;
using V = Eigen::VectorXf;
using Solver = DefaultSolver<float>;

int main() {
  M P(1, 1), A(1, 1);
  P.setIdentity();
  A.setIdentity();
  V q = V::Constant(1, -2.f), b = V::Ones(1);
  DefaultSettings<float> settings;
  settings.verbose = true;
  settings.max_iter = 100;
  Solver solver(P, q, A, b, {NonnegativeConeT<float>(1)}, settings);
  solver.print_to_buffer();
  solver.set_termination_callback(
      [](const DefaultInfo<float> &info) { return info.iterations == 1; });
  solver.solve();
  if (solver.info().status != SolverStatus::CallbackTerminated ||
      solver.get_print_buffer().empty() ||
      solver.get_settings().max_iter != 100)
    throw std::runtime_error("float callback or settings");
  solver.unset_termination_callback();
  solver.solve();
  auto r = solver.solution();
  static_assert(std::is_same_v<decltype(r), DefaultSolution<float>>);
  if (r.status != SolverStatus::Solved || std::abs(r.x[0] - 1) > 1e-6 ||
      std::abs(r.obj_val + 1.5f) > 1e-6 || solver.info().linsolver.nnzA != 3)
    throw std::runtime_error("float bound");
  solver.update_data(P, q, A, b);
  solver.update_P(P);
  solver.update_A(A);
  Eigen::VectorX<uintptr_t> indices = Eigen::VectorX<uintptr_t>::Zero(1);
  solver.update_b(indices, V::Constant(1, 5.f));
  float value = -3.f;
  solver.update_q(&value, 1);
  solver.solve();
  if (solver.info().status != SolverStatus::Solved ||
      std::abs(solver.solution().x[0] - 3) > 1e-6)
    throw std::runtime_error("float update");

#ifdef FEATURE_SERDE
  const char *path = "clarabel_float_problem.json";
  solver.save_to_file(path);
  settings.verbose = false;
  auto copy = Solver::load_from_file(path, settings);
  copy.solve();
  if (copy.info().status != SolverStatus::Solved ||
      !copy.solution().x.isApprox(solver.solution().x))
    throw std::runtime_error("float JSON");
  std::remove(path);
#endif
  // The sum of these weights differs from one after widening to double.
  M coneA(3, 1);
  coneA.insert(2, 0) = -1.f;
  Solver cone(M(1, 1), -V::Ones(1), coneA, Eigen::Vector3f(1, 1, 0),
              {GenPowerConeT<float>({.1f, .9f}, 1)});
  cone.solve();
  if (cone.info().status != SolverStatus::Solved ||
      std::abs(cone.solution().x[0] - 1) > 1e-6)
    throw std::runtime_error("float generalized power cone");
}
