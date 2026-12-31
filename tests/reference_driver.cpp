#include <chrono>
#include <clarabel.hpp>
#include <iostream>
#include <string_view>
using namespace clarabel;
using namespace Eigen;
int main(int argc, char **argv) {
  const std::string_view mode = argc == 2 ? argv[1] : "";
  const bool full = mode == "--full";
  const bool timing = full || mode == "--timing";
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);
  std::cout.precision(17);
  if (full)
    std::cout << 8 * sizeof(void *) << std::endl;
  int n, m, e;
  while (std::cin >> n >> m >> e) {
    int runs = 1;
    if (timing && !(std::cin >> runs))
      return 1;
    MatrixXd P(n, n), A(m, n);
    VectorXd q(n), b(m);
    for (auto d : {&P, &A})
      for (int i = 0; i < d->size(); ++i)
        std::cin >> d->data()[i];
    for (auto d : {&q, &b})
      for (auto &v : *d)
        std::cin >> v;
    std::vector<SupportedConeT<>> cones;
    if (e >= 0)
      cones = {ZeroConeT<>(e), NonnegativeConeT<>(m - e)};
    else
      for (int i = 0; i < -e; ++i) {
        char type;
        int dim;
        if (!(std::cin >> type >> dim))
          return 1;
        switch (type) {
        case 'z':
          cones.emplace_back(ZeroConeT<>(dim));
          break;
        case 'n':
          cones.emplace_back(NonnegativeConeT<>(dim));
          break;
        case 's':
          cones.emplace_back(SecondOrderConeT<>(dim));
          break;
        case 'e':
          cones.emplace_back(ExponentialConeT<>());
          break;
        case 'd':
          cones.emplace_back(PSDTriangleConeT<>(dim));
          break;
        case 'p': {
          double alpha;
          std::cin >> alpha;
          cones.emplace_back(PowerConeT<>(alpha));
          break;
        }
        case 'g': {
          int tail;
          std::cin >> tail;
          std::vector<double> weights(dim - tail);
          for (double &a : weights)
            std::cin >> a;
          cones.emplace_back(GenPowerConeT<>(weights, tail));
          break;
        }
        default:
          return 1;
        }
      }
    SparseMatrix<double> H = P.sparseView(), B = A.sparseView();
    for (int i = 0; i < runs; ++i) {
      char request;
      if (timing && (!(std::cin >> request) || request != '!'))
        return 1;
      using Clock = std::chrono::steady_clock;
      auto start = Clock::now();
      DefaultSolver<> sol(H, q, B, b, cones);
      sol.solve();
      auto r = sol.solution();
      double elapsed =
          std::chrono::duration<double>(Clock::now() - start).count();
      std::cout << int(r.status) << " " << r.obj_val << " ";
      if (timing) {
        std::cout << r.obj_val_dual << " " << r.r_prim << " " << r.r_dual << " "
                  << r.iterations << " " << elapsed << " " << r.x.transpose();
        // The full audit checks both cone vectors on every repeat.
        // Keep the compact timing protocol for paired build comparisons.
        if (full || runs == 1)
          std::cout << " " << r.z.transpose() << " " << r.s.transpose();
      } else
        std::cout << r.r_prim << " " << r.r_dual << " " << r.obj_val_dual << " "
                  << r.x.transpose() << " " << r.z.transpose() << " "
                  << r.s.transpose();
      std::cout << std::endl;
    }
  }
  return std::cin.eof() ? 0 : 1;
}
