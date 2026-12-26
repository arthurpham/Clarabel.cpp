"""Experimental, throwaway builds on one Win32 host."""
from pathlib import Path
from statistics import median
import subprocess
from contextlib import ExitStack
import random
import sys
import maros

versions = ['original','candidate','local','back','mapback','mat','both','scan']

def adjust(text, op):
    if op in ['back','mapback','both']:
        text = text.replace('      y.col(j) = v / D[j];','').replace(
            '      auto v = y.col(j).eval();','      auto v = (y.col(j) / D[j]).eval();')
    if op in ['local','mapback','mat','both']:
        text = text.replace('void substitute(Panel<Width> y) const {','''void substitute(double *data) const {
    Panel<Width> y(data,Width,N);
    const auto *pivot = D.data();''').replace(' / D[j]', ' / pivot[j]').replace('substitute<Width>(sol);','substitute<Width>(sol.data());').replace('substitute<Width>(res);','substitute<Width>(res.data());')
    if op in ['mat','both']:
        text = text.replace('computeResidual(Panel<Width> sol, Panel<Width> rhs, Panel<Width> res) const {','''computeResidual(double *cx, double *cb, double *cr) const {
    Panel<Width> sol(cx,Width,N), rhs(cb,Width,N), res(cr,Width,N);''').replace('computeResidual<Width>(sol, base, res)','computeResidual<Width>(sol.data(), base.data(), res.data())').replace('computeResidual<Width>(tmp, base, res)','computeResidual<Width>(tmp.data(), base.data(), res.data())')
    if op == 'scan':
        text=text.replace('if constexpr (Width == 2)\n          norm = norm.max(res.col(j).abs());','').replace('if constexpr (Width == 2)\n        return norm;', '')
    return text


def generate():
    for name in versions[1:]:
        root=Path(name)
        root.mkdir(exist_ok=True)
        for f in ['solver.cpp','kkt.hpp','scaling.hpp','conic.hpp']:
            text = (Path('candidate-src/src')/f).read_text()
            if f == 'kkt.hpp':
                text=adjust(text,name)
            if f=='solver.cpp':
                text='#define KKT VariantKKT\n'+text
            (root/f).write_text(text)
        with open('CMakeLists.txt','a') as out:
            print(f"""
add_executable({name} benchmarks/driver.cpp {name}/solver.cpp)
target_include_directories({name} PRIVATE src)
target_compile_options({name} PRIVATE /bigobj /Ob3)
target_link_libraries({name} PRIVATE clarabel)""",file=out)


def measure():
    base=Path('build/Release')
    rng=random.Random(173)
    for problem in ['QRECIPE','QSC205','QPCBLEND','CVXQP1_S','DUAL1','PRIMAL1','AUG3DQP']:
        data=maros.encode(*maros.load(Path('maros-data/data')/(problem+'.mat')))
        with ExitStack() as stack:
            drivers={}
            for name in versions:
                exe = ('benchmark_driver' if name=='original' else name)+'.exe'
                child=stack.enter_context(subprocess.Popen([str(base/exe),'--stream'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True))
                child.stdin.write(data)
                drivers[name]=child
            times={name:[] for name in versions}
            expected=None
            for k in range(60 if problem!='AUG3DQP' else 24):
                for name in rng.sample(versions,len(versions)):
                    child=drivers[name]
                    print(120, file=child.stdin,flush=True)
                    r=maros.parse_result(child.stdout.readline())
                    if expected is None: expected=r[:5]
                    if r[:5]!=expected or r[0] != 'Solved' or max(r[2:4])>1e-8:
                        raise ValueError((problem,name,r,expected))
                    if k>=4: times[name].append(r[5])
            print('TIMES',problem,' '.join(f'{name}={median(t)*1e3:.5f}' for name,t in times.items()))
            print('RATIO',problem,' '.join(f'{name}={median(t)/median(times["original"]):.5f}' for name,t in times.items()))

if __name__=='__main__':
    if len(sys.argv)==1: generate()
    else: measure()
