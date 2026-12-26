"""Balanced validation of native i686 builds. All timers are inside the drivers."""
from contextlib import ExitStack
from itertools import permutations
import math, json, statistics, subprocess, sys
from pathlib import Path

solvers=['original','direct','refine','official']
order=list(permutations(solvers))
runs=order[:4]+order
def prepare():
    from conic import varied,driver_payload,np,check_generated
    from native32 import csc,cone
    for case in varied():
        label,cones,p,q,a,b,_=case
        if not label.startswith(('varied-power','varied-exponential')):continue
        p=np.triu(p)
        specs=[c[0] for c in cones]
        Path('bin',label+'.in').write_text(driver_payload(p,q,a,b,specs,len(runs)))
        Path('bin',label+'.json').write_text(json.dumps([csc(p),q.tolist(),csc(a),b.tolist(),[cone(spec) for spec in specs]],allow_nan=False))
        for name in solvers[:-1]:
            result=subprocess.run([str(Path('bin',name+'.exe').resolve()),'--timing'],text=True,input=driver_payload(p,q,a,b,specs,1)+'!\n',capture_output=True,check=True)
            out=np.fromstring(result.stdout,sep=' ')
            assert out[0]==1 and max(out[3:5])<=1.e-8
            check_generated(case,out)

def measure():
    for path in sorted(Path('.').glob('varied*.in')):
        with ExitStack() as stack:
            sol={}
            for name in solvers:
                exe=str(Path(name+'.exe').resolve())
                rust=name=='official'
                p=stack.enter_context(subprocess.Popen([exe] if rust else [exe,'--timing'],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE))
                p.stdin.write(path.with_suffix('.json').read_text()+'\n' if rust else path.read_text())
                sol[name]=p
            values={name:[] for name in solvers}
            maxerr=maxres=0.
            for k,perm in enumerate(runs):
                costs={};iters={}
                for name in perm:
                    p=sol[name]
                    print('!',file=p.stdin,flush=True)
                    line=p.stdout.readline()
                    if name=='official':
                        status,cost,rp,rd,it,t,x=json.loads(line)
                        assert status=='Solved'
                    else:
                        status,cost,dual,rp,rd,it,t,*x=map(float,line.split())
                        assert status==1. and abs(dual-cost)<=1.e-8*max(1.,abs(cost))
                    assert all(map(math.isfinite,x)) and math.isfinite(cost)
                    assert 0<=rp<=1e-8 and 0<=rd<=1e-8 and 0<t<20
                    maxres=max(maxres,rp,rd)
                    costs[name]=cost
                    iters[name]=int(it)
                    if k>=4:values[name].append(t*1e6)
                maxerr=max(maxerr,max(abs(c-costs['official']) for c in costs.values())/max(1,abs(costs['official'])))
                assert maxerr<=1e-6
            print('TIMES',path.stem,*(round(statistics.median(values[name]),4) for name in solvers),*(iters[name] for name in solvers),maxres,maxerr)
            for name in solvers:
                print('RAW',path.stem,name,*[round(x,4) for x in values[name]])
if __name__=="__main__":
    if len(sys.argv)>1:measure()
    else:prepare()
