// Read one sparse QP in coordinate form. Keep parsing outside the solver timer.
#include <chrono>
#include <clarabel.hpp>
#include <iomanip>
#include <iostream>
#include <string_view>

using Matrix = Eigen::SparseMatrix<double>;

Matrix readMatrix(int rows, int cols) {
  int count;
  std::cin >> count;
  std::vector<Eigen::Triplet<double>> entries;
  entries.reserve(count);
  for (int j = 0; j < count; ++j) {
    int row, col;
    double value;
    std::cin >> row >> col >> value;
    entries.emplace_back(row, col, value);
  }
  Matrix result(rows, cols);
  result.setFromTriplets(entries.begin(), entries.end());
  return result;
}

int main(int argc, char **argv) {
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);
  std::cin.exceptions(std::ios::failbit | std::ios::badbit);
  const std::string_view mode = argc == 2 ? argv[1] : "";
  const bool full = mode == "--full";
  if (full)
    std::cout << 8 * sizeof(void *) << '\n' << std::flush;
  int n, m, e;
  std::cin >> n >> m >> e;
  auto P = readMatrix(n, n);
  auto A = readMatrix(m, n);
  Eigen::VectorXd q(n), b(m);
  for (auto &v : q)
    std::cin >> v;
  for (auto &v : b)
    std::cin >> v;
  std::vector<clarabel::SupportedConeT<>> cones{
      clarabel::ZeroConeT<>(e), clarabel::NonnegativeConeT<>(m - e)};
  // In streaming mode each line after the problem requests a fresh solver
  // with the specified time limit. EOF closes the session.
  const bool stream = full || mode == "--stream";
  if (stream)
    std::cin.exceptions(std::ios::badbit);
  clarabel::DefaultSettings<> options;
  do {
    if (stream && !(std::cin >> options.time_limit))
      return std::cin.eof() ? 0 : 1;
    // Match Clarabel.rs's setup + solve timer. Exclude parsing and formatting.
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    clarabel::DefaultSolver<> solver(P, q, A, b, cones, options);
    solver.solve();
    const auto r = solver.solution();
    const auto seconds = std::chrono::duration<double>(Clock::now() - start);
    std::cout << std::setprecision(17) << int(r.status) << ' ' << r.obj_val
              << ' ' << r.r_prim << ' ' << r.r_dual << ' ' << r.iterations
              << ' ' << seconds.count() << '\n';
    if (full || mode == "--vectors") {
      for (auto value : r.x)
        std::cout << value << ' ';
      for (auto value : r.z)
        std::cout << value << ' ';
      if (full)
        for (auto value : r.s)
          std::cout << value << ' ';
      std::cout << '\n';
    }
    std::cout.flush();
  } while (stream);
}
