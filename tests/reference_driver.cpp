#include <chrono>
#include <clarabel.hpp>
#include <iostream>
#include <string_view>
using namespace clarabel;
using namespace Eigen;
int main(int argc, char **argv) {
  const bool timing = argc == 2 && std::string_view(argv[1]) == "--timing";
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);
  std::cout.precision(17);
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
      DefaultSettings<> settings;
      int mode;
      std::cin >> mode;
      if (mode > 0) {
        settings.equilibrate_enable = (mode - 1) & 1;
        settings.max_step_fraction = std::array<double, 4>{.99, .95, .9, .8}[((mode-1)/2)%4];
        if ((mode-1)/8 == 1) settings.static_regularization_constant = 1e-8;
        if ((mode-1)/8 == 2) settings.static_regularization_constant = 1e-12;
        if ((mode-1)/8 == 3) settings.min_switch_step_length = .999;
        if ((mode-1)/8 == 4) settings.static_regularization_enable = false;
        if ((mode-1)/8 == 5) settings.min_switch_step_length = 0.;
        if ((mode-1)/8 == 6) settings.linesearch_backtrack_step = .9;
        if ((mode-1)/8 == 7) settings.linesearch_backtrack_step = .7;
        settings.max_iter = 55;
      }
      DefaultSolver<> sol(H, q, B, b, cones, settings);
      sol.solve();
      auto r = sol.solution();
      double elapsed =
          std::chrono::duration<double>(Clock::now() - start).count();
      std::cout << int(r.status) << " " << r.obj_val << " ";
      if (timing) {
        std::cout << r.obj_val_dual << " " << r.r_prim << " " << r.r_dual << " "
                  << r.iterations << " " << sol.info().ktratio << " " << r.x.transpose();
        // Single runs are untimed stress tests. Return both cone vectors
        // for independent KKT checks, including when the reference fails.
        if (runs == 1)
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
