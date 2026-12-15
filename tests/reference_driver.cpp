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
    DefaultSolver<> sol(P.sparseView(), q, A.sparseView(), b,
                        {ZeroConeT<>(e), NonnegativeConeT<>(m - e)});
    sol.solve();
    auto r = sol.solution();
    std::cout.precision(17);
    std::cout << int(r.status) << " " << r.obj_val << " " << r.r_prim << " "
              << r.r_dual << " " << r.obj_val_dual << " " << r.x.transpose()
              << " " << r.z.transpose() << " " << r.s.transpose() << std::endl;
  }
}
