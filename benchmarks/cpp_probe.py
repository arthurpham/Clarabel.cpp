"""Instrument a disposable source tree and aggregate exclusive MSVC phase timings."""
from pathlib import Path
import sys




labels = 'other scaling symbolic factor residuals rhs direction step pair_io single_io pair_LD single_LD pair_LT single_LT pair_mat single_mat pair_check single_check'.split()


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
            ('const auto *l = value.data();', 'phases::Scope clock(Width==2 ? phases::pair_LD : phases::single_LD);\n    const auto *l = value.data();'),
            ('for (int j = N - 1; j >= 0; --j) {', 'phases::Scope back(Width==2 ? phases::pair_LT : phases::single_LT);\n    for (int j = N - 1; j >= 0; --j) {'),
            ('Panel<Width> res) const {', 'Panel<Width> res) const {\n    phases::Scope multiply(Width==2 ? phases::pair_mat : phases::single_mat);'),
            ('Panel<Width> base(work', 'phases::Scope io(Width==2 ? phases::pair_io : phases::single_io);\n    Panel<Width> base(work'),
            ('auto norm = computeResidual<Width>', 'phases::Scope check(Width==2 ? phases::pair_check : phases::single_check);\n      auto norm = computeResidual<Width>'),
            ('if (blocks.size() != pattern.size())','phases::Scope timing(phases::factor);\n    if (blocks.size() != pattern.size())')],
        'src/solver.cpp':[
            ('Scaling sc(H,','phases::timer.enter(phases::scaling);\n  Scaling sc(H,'),
            ('KKT kkt(H,', 'phases::timer.enter(phases::symbolic);\n  KKT kkt(H,'),
            ('  x.setZero();\n  s.setZero();','  phases::timer.enter(phases::other);\n  x.setZero();\n  s.setZero();'),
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
            assert text.count(key)==1, (file,key)
            text = text.replace(key,value)
        path.write_text('#include "'+('../src/' if file.startswith('bench') else '')+'phases.hpp"\n'+text)



if __name__ == '__main__':
    instrument()
    p=Path('benchmarks/driver.cpp')
    s=p.read_text().replace('  do {','''  if (const char *v=std::getenv("STOP")) options.iterative_refinement_stop_ratio=std::atof(v);
  if (const char *v=std::getenv("SHIFT")) options.static_regularization_constant=std::atof(v);
  do {''')
    p.write_text(s)
