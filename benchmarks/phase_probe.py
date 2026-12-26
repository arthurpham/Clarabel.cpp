"""Instrument a disposable checkout, build once, distribute profiles to Windows runners."""
from pathlib import Path
import subprocess,sys,statistics

phases=['setup','status','scaling','factor','rhs','substitute','residual','direction','correct','line','finish']

def instrument():
    pre=r"""
#include <intrin.h>
#include <cstdint>
#include <iostream>
inline uint64_t stamp, counter[11], calls[11];
inline int stage;
inline void switch_to(int i) {
  unsigned aux;
  uint64_t now=__rdtscp(&aux);
  counter[stage] += now-stamp;
  stamp=now; stage=i; ++calls[i];
}
inline void begin_solve(){
  for(auto &c:counter)c=0;
  for(auto &c:calls)c=0;
  unsigned aux; stage=0;stamp=__rdtscp(&aux);
}
inline void finish_solve(){
  switch_to(0);
  for(unsigned k=0;k<11;k++)std::cout << counter[k] << ' ' << calls[k] << ' ';
}
"""
    src=Path('src/solver.cpp')
    t=src.read_text()
    for before,phase in [('validIterate = false;\n      if','status'),('for (auto [i, count] : ranges) {\n        auto sl','scaling'),('kkt.factor(h, cones.values, rowOnly);','factor'),('V &HX = px;','rhs'),('auto wx = w.head','direction'),('offset = S;','correct'),('d.tau = ((1 - sigma)','direction'),('d.alpha = 1;','line'),('X += a * d.x;','finish')]:
        assert t.count(before)==1, before
        t=t.replace(before,'switch_to('+str(phases.index(phase))+'); '+before)
    src.write_text(t)
    h=Path('src/kkt.hpp')
    t=h.read_text().replace('const auto *pivot = D.data();','switch_to(5); const auto *pivot = D.data();').replace('computeResidual(Panel<Width> sol, Panel<Width> rhs, Panel<Width> res) const {','computeResidual(Panel<Width> sol, Panel<Width> rhs, Panel<Width> res) const { switch_to(6);')
    h.write_text(pre+t)
    p=Path('tests/reference_driver.cpp')
    t=p.read_text().replace('auto start = Clock::now();','begin_solve(); auto start = Clock::now();').replace('std::cout << int(r.status)','finish_solve(); std::cout << int(r.status)')
    p.write_text('#include "../src/kkt.hpp"\n'+t)

def prepare():
    from conic import varied,driver_payload,np
    for case in varied():
        label,cones,p,q,a,b,_=case
        if not label.startswith(('varied-power','varied-exponential')) or '-1-' in label: continue
        Path('bin',label+'.in').write_text(driver_payload(np.triu(p),q,a,b,[c[0] for c in cones],120))

def measure():
    for path in sorted(Path('.').glob('varied*.in')):
        rows=[]
        run=subprocess.run(['profile.exe','--timing'],text=True,input=path.read_text()+'!\n'*120,capture_output=True,check=True)
        for line in run.stdout.splitlines()[8:]:
            a=list(map(float,line.split()))
            assert a[22]==1 and max(a[25],a[26])<=1e-8
            rows.append(a)
        assert len(rows)==112
        pct=[statistics.median(100*r[i]/sum(r[0:22:2]) for r in rows) for i in range(0,22,2)]
        print('PROFILE',path.stem,'us',round(statistics.median(r[28]*1e6 for r in rows),2),'iter',int(rows[0][27]),'subcalls',int(rows[0][11]),' '.join(f'{key}={n:.2f}' for key,n in zip(phases,pct)))
if __name__=="__main__":
    if len(sys.argv)>1: measure()
    else: prepare(); instrument()
