// Read one sparse QP in coordinate form. Keep parsing outside the solver timer.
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
  int n, m, e;
  std::cin >> n >> m >> e;
  auto P = readMatrix(n, n);
  auto A = readMatrix(m, n);
  Eigen::VectorXd q(n), b(m);
  for (auto &v : q)
    std::cin >> v;
  for (auto &v : b)
    std::cin >> v;
  clarabel::DefaultSolver<> solver(
      P, q, A, b,
      {clarabel::ZeroConeT<>(e), clarabel::NonnegativeConeT<>(m - e)});
  solver.solve();
  const auto r = solver.solution();
  std::cout << std::setprecision(17) << int(r.status) << ' ' << r.obj_val << ' '
            << r.r_prim << ' ' << r.r_dual << ' ' << r.iterations << ' '
            << r.solve_time << '\n';
  if (argc == 2 && std::string_view(argv[1]) == "--vectors") {
    for (auto value : r.x)
      std::cout << value << ' ';
    for (auto value : r.z)
      std::cout << value << ' ';
    std::cout << '\n';
  }
}
