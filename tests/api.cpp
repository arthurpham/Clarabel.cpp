#include <clarabel.hpp>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>

using namespace clarabel;
using M = Eigen::SparseMatrix<double>;
using V = Eigen::VectorXd;
using Status = SolverStatus;

namespace {
void check(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
template <class F> void rejected(F attempt) {
  try {
    attempt();
  } catch (const std::logic_error &) {
    return;
  }
  throw std::runtime_error("expected invalid API request to be rejected");
}

void infinitySnapshot() {
  M P(1, 1), A(1, 1), B(2, 1);
  P.setIdentity();
  A.setIdentity();
  B.insert(0, 0) = 1;
  B.insert(1, 0) = 1;
  const V q = V::Constant(1, -50);
  const double inf = std::numeric_limits<double>::infinity();
  DefaultSolver<> reduced(P, q, B, Eigen::Vector2d(inf, 40),
                          {NonnegativeConeT<>(2)});
  DefaultSolver<> updated(P, q, A, V::Ones(1), {NonnegativeConeT<>(1)});
  set_infinity(10);
  DefaultSolver<> unboundedRow(P, q, A, V::Constant(1, inf),
                               {NonnegativeConeT<>(1)});
  auto expect = [](DefaultSolver<> &solver, double expected) {
    solver.solve();
    check(solver.info().status == Status::Solved &&
              std::abs(solver.solution().x[0] - expected) < 1e-5,
          "solver infinity bound changed");
  };
  // The reduced subproblem must retain the original finite upper bound.
  expect(reduced, 40);
  updated.update_b(V::Constant(1, 40));
  expect(updated, 40);
  uintptr_t index = 0;
  const double limit = 30;
  updated.update_b(&index, &limit, 1);
  expect(updated, 30);
  expect(unboundedRow, 50);
  default_infinity();
  expect(unboundedRow, 50);
  check(!unboundedRow.is_data_update_allowed() &&
            unboundedRow.solution().s[0] == 10,
        "presolve map uses original infinity bound");
}

template <class T> void printTargets() {
  Eigen::SparseMatrix<T> eye(1, 1);
  eye.setIdentity();
  DefaultSettings<T> settings;
  settings.verbose = true;
  DefaultSolver<T> solver(eye, Eigen::VectorX<T>::Zero(1), eye,
                          Eigen::VectorX<T>::Ones(1), {NonnegativeConeT<T>(1)},
                          settings);
  auto log = std::make_shared<std::ostringstream>();
  std::weak_ptr<std::ostringstream> lifetime = log;
  solver.print_to_stream(log);
  rejected([&] { solver.print_to_stream(nullptr); });
  rejected([&] { solver.get_print_buffer(); });
  auto copy = solver;
  log.reset();
  solver.print_to_sink();
  copy.solve();
  check(!lifetime.expired() && !lifetime.lock()->str().empty(),
        "copy lost the supplied print stream");
  copy.print_to_stdout();
  check(lifetime.expired(), "redirect retained old stream");

  struct Capture : std::ostringstream {
    std::streambuf *previous = std::cout.rdbuf(rdbuf());
    ~Capture() { std::cout.rdbuf(previous); }
  } captured;
  solver.solve();
  check(solver.info().status == Status::Solved && captured.str().empty() &&
            solver.get_settings().verbose,
        "sink emitted output or disabled verbosity");
  rejected([&] { solver.get_print_buffer(); });
  solver.print_to_stdout();
  solver.solve();
  check(!captured.str().empty(), "stdout redirect after sink");
}

void controls() {
  M P(1, 1), A(1, 1);
  P.setIdentity();
  A.setIdentity();
  auto builder = DefaultSettingsBuilder<>::default_settings();
  auto settings =
      builder.max_iter(40)
          .verbose(true)
          .time_limit(20)
          .max_threads(1)
          .direct_solve_method(ClarabelDirectSolveMethods::QDLDL)
          .tol_gap_abs(1e-9)
          .chordal_decomposition_merge_method(ClarabelCliqueMergeMethods::NONE)
          .build();
  builder.max_iter(0);
  check(settings.max_iter == 40 && settings.time_limit == 20 &&
            settings.tol_gap_abs == 1e-9 && settings.verbose &&
            settings.direct_solve_method == ClarabelDirectSolveMethods::QDLDL &&
            settings.chordal_decomposition_merge_method ==
                ClarabelCliqueMergeMethods::NONE &&
            builder.build().max_iter == 0,
        "settings builder");
  DefaultSolver<> solver(P, V::Zero(1), A, V::Ones(1), {NonnegativeConeT<>(1)},
                         settings);
  solver.print_to_buffer();
  unsigned calls = 0;
  solver.set_termination_callback([&](const DefaultInfo<> &info) {
    check(info.iterations == calls++ && info.status == Status::Unsolved &&
              info.mu > 0 && info.sigma >= 0 && info.sigma <= 1 &&
              info.solve_time >= 0 &&
              (info.step_length > 0) == (info.iterations > 0) &&
              std::isfinite(info.res_primal_inf + info.res_dual_inf),
          "callback diagnostics");
    return info.iterations == 3;
  });
  solver.solve();
  check(solver.info().status == Status::CallbackTerminated && calls == 4 &&
            solver.info().iterations == 3 && !solver.get_print_buffer().empty(),
        "callback or output buffer");
  int counter = 0;
  solver.set_termination_callback(
      [](DefaultInfo<> &, void *ptr) { return ++*static_cast<int *>(ptr); },
      &counter);
  solver.solve();
  check(solver.info().status == Status::CallbackTerminated &&
            solver.info().iterations == 0 && counter == 1,
        "stateful callback");
  solver.unset_termination_callback();
  const char *path = "clarabel_api_test.log";
  solver.print_to_file(path);
  solver.solve();
  solver.print_to_stdout();
  {
    std::ifstream log(path);
    check(solver.info().status == Status::Solved && log &&
              log.peek() != std::char_traits<char>::eof(),
          "log output");
  }
  std::remove(path);
  rejected([&] { solver.get_print_buffer(); });

  settings.verbose = false;
  settings.time_limit = 0;
  solver.update_settings(settings);
  solver.solve();
  check(solver.info().status == Status::MaxTime &&
            solver.solution().iterations == 0,
        "time limit");
  settings.time_limit = -1;
  rejected([&] { solver.update_settings(settings); });
  check(solver.get_settings().time_limit == 0,
        "invalid setting changed solver");
  settings.time_limit = 1e5;
  settings.min_terminate_step_length = 1;
  solver.update_settings(settings);
  solver.solve();
  check(solver.info().status == Status::InsufficientProgress, "short step");
}

// At iteration zero both residuals are nonzero, so this tests the norms
// directly without differences getting lost in the final solve tolerance.
void residuals() {
  M P(2, 2), A(2, 2);
  P.setIdentity();
  A.insert(0, 0) = 2;
  A.insert(1, 1) = -3;
  const V q = Eigen::Vector2d(2, -4), b = Eigen::Vector2d(-1, -2);
  DefaultSettings<> opt;
  opt.max_iter = 0;
  DefaultSolver<> solver(P, q, A, b, {NonnegativeConeT<>(2)}, opt);
  solver.solve();
  auto r = solver.solution();
  const double primal = (A * r.x + r.s - b).norm() /
                        (b.lpNorm<Eigen::Infinity>() + r.x.norm() + r.s.norm());
  const double dual = (P * r.x + q + A.transpose() * r.z).norm() /
                      (q.lpNorm<Eigen::Infinity>() + r.x.norm() + r.z.norm());
  check(r.status == Status::MaxIterations && primal > 1e-3 && dual > 1e-3 &&
            std::abs(primal - r.r_prim) < 1e-12 &&
            std::abs(dual - r.r_dual) < 1e-12,
        "residuals use Euclidean variable norms and infinity data norms");
}

void updates() {
  M P(2, 2), A(4, 2);
  P.insert(0, 0) = 4;
  P.insert(0, 1) = .25;
  P.insert(1, 1) = 2;
  for (int i = 0; i < 2; ++i) {
    A.insert(i, i) = -1;
    A.insert(i + 2, i) = 1;
  }
  V q = Eigen::Vector2d(8, -3), b = V::Ones(4);
  std::vector<SupportedConeT<>> cones{NonnegativeConeT<>(2),
                                      NonnegativeConeT<>(2)};
  DefaultSolver<> solver(P, q, A, b, cones);
  auto compare = [&] {
    DefaultSolver<> fresh(P, q, A, b, cones);
    fresh.solve();
    solver.solve();
    const auto actual = solver.solution(), expected = fresh.solution();
    check(actual.status == Status::Solved &&
              expected.status == Status::Solved &&
              (actual.x - expected.x).norm() < 1e-7 &&
              (actual.z - expected.z).norm() < 1e-7 &&
              (actual.s - expected.s).norm() < 1e-7 &&
              std::abs(actual.obj_val - expected.obj_val) < 1e-7,
          "updated problem differs from fresh construction");
  };
  check(solver.is_data_update_allowed(), "no presolve reductions");
  compare();
  P.coeffRef(0, 0) = 6;
  solver.update_P(P);
  A.coeffRef(0, 0) = -2;
  solver.update_A(A);
  compare();

  P.makeCompressed();
  A.makeCompressed();
  P.valuePtr()[2] = 3;
  A.valuePtr()[3] = 2;
  b[0] = 2;
  q[1] = -4;
  solver.update_P(P.valuePtr(), P.nonZeros());
  solver.update_A(A.valuePtr(), A.nonZeros());
  solver.update_q(q.data(), q.size());
  solver.update_b(b.data(), b.size());
  compare();

  P.valuePtr()[1] = -1;
  A.valuePtr()[2] = -3;
  b[0] = 1;
  q[0] = 5;
  solver.update_P(Eigen::Map<const V>(P.valuePtr(), P.nonZeros()));
  solver.update_A(Eigen::Map<const V>(A.valuePtr(), A.nonZeros()));
  solver.update_q(q);
  solver.update_b(b);
  compare();

  Eigen::Vector<uintptr_t, 2> indices(1, 0);
  Eigen::Vector2d values(.25, 3);
  P.valuePtr()[1] = values[0];
  P.valuePtr()[0] = values[1];
  solver.update_P(indices, values);
  values << 3, -4;
  A.valuePtr()[1] = values[0];
  A.valuePtr()[0] = values[1];
  solver.update_A(indices, values);
  q << -1, -1;
  b << .5, .75, 1, 1;
  solver.update_q(indices, Eigen::Vector2d(q[1], q[0]));
  solver.update_b(indices, Eigen::Vector2d(b[1], b[0]));
  compare();

  uintptr_t index = 1;
  P.valuePtr()[index] = .7;
  A.valuePtr()[index] = 1.5;
  q[index] = 1.5;
  b[index] = .2;
  solver.update_P(&index, P.valuePtr() + index, 1);
  solver.update_A(&index, A.valuePtr() + index, 1);
  solver.update_q(&index, q.data() + index, 1);
  solver.update_b(&index, b.data() + index, 1);
  compare();

  q *= 3;
  b *= .5;
  solver.update_data(P, q, A, b);
  solver.update_data(V(), V(), V(), V());
  compare();
  // A different sparsity pattern with unchanged dimensions and nnz.
  M changed = A;
  changed.innerIndexPtr()[0] = 1;
  rejected([&] { solver.update_A(changed); });
  rejected([&] { solver.update_P(M(2, 2)); });
  rejected([&] { solver.update_P(nullptr, 3); });
  rejected([&] { solver.update_b(nullptr, b.data(), 1); });
  rejected([&] { solver.update_q(V::Constant(2, NAN)); });
  rejected([&] { solver.update_A(indices, V::Ones(1)); });
  indices[1] = 2;
  rejected([&] { solver.update_q(indices, values); });
  rejected([&] { solver.update_data(P, V::Zero(2), A, V::Ones(1)); });
  compare();

  DefaultSettings<> opt;
  opt.input_sparse_dropzeros = true;
  P.valuePtr()[1] = 0;
  DefaultSolver<> pruned(P, q, A, b, cones, opt);
  check(!pruned.is_data_update_allowed(), "structural zero removal");
  rejected([&] { pruned.update_q(q); });
  b[0] = 1e30;
  DefaultSolver<> presolved(P, q, A, b, cones);
  rejected([&] { presolved.update_A(A); });
  opt.input_sparse_dropzeros = false;
  opt.presolve_enable = false;
  DefaultSolver<> unreduced(P, q, A, b, cones, opt);
  check(unreduced.is_data_update_allowed(), "disabled presolve");
}
} // namespace

int main() {
  infinitySnapshot();
  controls();
  printTargets<double>();
  printTargets<float>();
  residuals();
  updates();
}
