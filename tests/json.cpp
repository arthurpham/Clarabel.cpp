#include <clarabel.hpp>
#include <cstdio>
#include <fstream>
#include <stdexcept>

using namespace clarabel;
using Solver = DefaultSolver<>;

int main(int argc, char **argv) {
  if (argc == 3) {
    // External reference test asks us to re-encode a Rust problem.
    auto solver = Solver::load_from_file(argv[1]);
    solver.save_to_file(argv[2]);
    return 0;
  }

  const char *path = "clarabel_test_problem.json";
  Eigen::SparseMatrix<double> P(1, 1), A(1, 1);
  P.insert(0, 0) = 2.;
  A.insert(0, 0) = -1.;
  DefaultSettings<> settings;
  settings.max_iter = 123;
  Solver original(P, Eigen::VectorXd::Ones(1), A,
                  Eigen::VectorXd::Constant(1, -2.), {NonnegativeConeT<>(1)},
                  settings);
  original.solve();
  original.save_to_file(path);
  auto reloaded = Solver::load_from_file(path);
  reloaded.solve();
  if (reloaded.info().status != SolverStatus::Solved ||
      !reloaded.solution().x.isApprox(original.solution().x, 1e-12) ||
      reloaded.get_settings().max_iter != 123 ||
      !std::isinf(reloaded.get_settings().time_limit))
    throw std::runtime_error("failed JSON round trip");

  settings.max_iter = 1;
  auto limited = Solver::load_from_file(path, settings);
  limited.solve();
  if (limited.info().status != SolverStatus::MaxIterations)
    throw std::runtime_error("ignored settings override");

  auto reject = [path](const std::string &json) {
    std::ofstream(path) << json;
    try {
      Solver::load_from_file(path);
    } catch (const std::invalid_argument &) {
      return;
    }
    throw std::runtime_error("accepted invalid problem");
  };
  reject("invalid JSON");
  const std::string prefix = R"({"P":{"m":1,"n":1,"nzval":[2],)";
  const std::string suffix =
      R"(},"q":[1],"b":[-2],"cones":[{"NonnegativeConeT":1}],
    "A":{"m":1,"n":1,"colptr":[0,1],"rowval":[0],"nzval":[-1]}})";
  reject(prefix + R"("colptr":[0,1],"rowval":[1])" + suffix);
  reject(prefix + R"("colptr":[0,2],"rowval":[0])" + suffix);
  reject(prefix + R"("colptr":[0,1],"rowval":[4294967296])" + suffix);
  std::remove(path);
}
