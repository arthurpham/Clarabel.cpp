"""Instrument a disposable source tree and aggregate exclusive MSVC phase timings."""
from pathlib import Path
import sys
import subprocess
import numpy as np
import maros

labels = 'other scaling symbolic factor residuals rhs direction step products norms update pair_io single_io pair_LD single_LD pair_LT single_LT pair_mat single_mat pair_check single_check'.split()


def instrument():
    header = """
#pragma once
#include <chrono>
#include <array>
namespace phases {
enum Part { """ + ', '.join(labels) + """ };
struct Stats {
  std::array<double, """+str(len(labels))+"""> times{};
  std::array<unsigned, """+str(len(labels))+"""> counts{};
  Part current = other;
  using Clock = std::chrono::steady_clock;
  Clock::time_point last = Clock::now();
  Part enter(Part p) {
    auto before = current;
    auto t = Clock::now();
    times[current] += std::chrono::duration<double, std::micro>(t - last).count();
    last = t;
    current = p;
    return before;
  }
};
inline Stats timer;
struct Scope {
  Part prior;
  explicit Scope(Part p) : prior(timer.enter(p)) { ++timer.counts[p]; }
  ~Scope() { timer.enter(prior); }
};
}
"""
    Path("src/phases.hpp").write_text(header)
    for file,changes in {
        'src/kkt.hpp':[
            ('template <int Width> void substitute(double *data) const {','template <int Width> void substitute(double *data) const {\n    phases::Scope clock(Width==2 ? phases::pair_LD : phases::single_LD);'),
            ('for (int j = N - 1; j >= 0; --j) {', 'phases::Scope back(Width==2 ? phases::pair_LT : phases::single_LT);\n    for (int j = N - 1; j >= 0; --j) {'),
            ('Panel<Width> res) const {', 'Panel<Width> res) const {\n    phases::Scope multiply(Width==2 ? phases::pair_mat : phases::single_mat);'),
            ('Panel<Width> base(work', 'phases::Scope io(Width==2 ? phases::pair_io : phases::single_io);\n    Panel<Width> base(work'),
            ('const auto nextNorm = computeResidual', 'phases::Scope check(Width==2 ? phases::pair_check : phases::single_check);\n      const auto nextNorm = computeResidual'),
            ('if (blocks.size() != pattern.size())','phases::Scope timing(phases::factor);\n    if (blocks.size() != pattern.size())')],
        'src/solver.cpp':[
            ('      multiply(P, x, px);','      phases::timer.enter(phases::products);\n      multiply(P, x, px);'),
            ('      const double nx = norm2(x)', '      phases::timer.enter(phases::norms);\n      const double nx = norm2(x)'),
            ('      I.res_primal = primal /', '      phases::timer.enter(phases::residuals);\n      I.res_primal = primal /'),
            ('      multiply(H, X, HX);','      phases::timer.enter(phases::products);\n      multiply(H, X, HX);'),
            ('      rx = -HX - atz - tau * g;', '      phases::timer.enter(phases::rhs);\n      rx = -HX - atz - tau * g;'),
            ('      double a = o.max_step_fraction', '      phases::timer.enter(phases::update);\n      double a = o.max_step_fraction'),
            ('Scaling sc(H,','phases::timer.enter(phases::scaling);\n  Scaling sc(H,'),
            ('KKT kkt(H,', 'phases::timer.enter(phases::symbolic);\n  KKT kkt(H,'),
            ('  const bool denseAsymmetric =','  phases::timer.enter(phases::other);\n  const bool denseAsymmetric ='),
            ('      validIterate = false;', '      phases::timer.enter(phases::residuals);\n      validIterate = false;'),
            ('      for (auto [i, count] : ranges) {\n        auto sl', '      phases::timer.enter(phases::rhs);\n      for (auto [i, count] : ranges) {\n        auto sl'),
            ('      auto wx =', '      phases::timer.enter(phases::direction);\n      auto wx ='),
            ('        d.alpha = 1;', '        phases::Scope line(phases::step);\n        d.alpha = 1;')],
        'benchmarks/driver.cpp':[
            ('    auto start = Clock::now();','    phases::timer = {};\n    auto start = Clock::now();'),
            ('    std::cout << std::setprecision', '''    phases::timer.enter(phases::other);
    for (auto v : phases::timer.times) std::cerr << v << ' ';
    for (auto v : phases::timer.counts) std::cerr << v << ' ';
    std::cerr << '\\n';
    std::cout << std::setprecision''')]
    }.items():
        path = Path(file)
        text = path.read_text()
        for key,value in changes:
            assert key in text, (file,key)
            text = text.replace(key,value)
        path.write_text('#include "'+('../src/' if file.startswith('bench') else '')+'phases.hpp"\n'+text)


def report(exe,data):
    print("PROW problem,microseconds,iters,"+",".join(labels)+","+",".join("n_"+k for k in labels))
    for name in ['QGFRDXPN', 'Q25FV47', 'QISRAEL', 'PRIMAL1', 'QPCBOEI1', 'QPILOTNO', 'QGROW15', 'QRECIPE', 'QSC205', 'QSCFXM2', 'DTOC3', 'QFORPLAN', 'QSCSD1', 'QSCSD6']:
        problem = maros.load(Path(data)/(name+'.mat'))
        args = maros.encode(*problem)+'120\n'*9
        run = subprocess.run([str(Path(exe).resolve()),'--stream'],input=args,capture_output=True,text=True,check=True)
        checks = [maros.parse_result(l) for l in run.stdout.splitlines()]
        assert len(checks)==9 and all(row[0]=='Solved' and max(row[2:4])<=1.e-8 and row[:5]==checks[0][:5] for row in checks)
        stats = np.array([list(map(float,l.split())) for l in run.stderr.splitlines()])[2:]
        assert stats.shape==(7,2*len(labels))
        t = np.median(stats,axis=0)
        print('PROFILE',name,*checks[0][:5],'microseconds',round(np.median([r[5]*1e6 for r in checks[2:]]),2))
        print('PROW',','.join(map(str,[name,round(np.median([r[5]*1e6 for r in checks[2:]]),2),checks[0][4],*t])))

if __name__=='__main__':
    if len(sys.argv)==1: instrument()
    else: report(*sys.argv[1:])
