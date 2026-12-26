#include <clarabel.hpp>
#include <iostream>
using namespace clarabel;
using namespace Eigen;
int main() {
  int n, m, e;
  while (std::cin >> n >> m >> e) {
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
    DefaultSolver<> sol(P.sparseView(), q, A.sparseView(), b, cones);
    sol.solve();
    auto r = sol.solution();
    std::cout.precision(17);
    std::cout << int(r.status) << " " << r.obj_val << " " << r.r_prim << " "
              << r.r_dual << " " << r.obj_val_dual << " " << r.x.transpose()
              << " " << r.z.transpose() << " " << r.s.transpose() << std::endl;
  }
}
