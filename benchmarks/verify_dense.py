"""Generate dense three-row cone systems with known KKT solutions or feasible interiors."""
import argparse, csv
from contextlib import ExitStack
from pathlib import Path
import subprocess
from collections import Counter
import clarabel as cb
import numpy as np
from scipy.sparse import csc_matrix
import conic

def sample(family,i,active):
    rng=np.random.default_rng(744175+i+100000*active+200000*(family=="power"))
    count=[4,5,8,12,16,24][i%6]
    n=min([4,7,9,12,14,17,21][(i//6)%7],count*3)
    v=rng.normal(size=(n,n))
    p=v.T@v+.5*np.eye(n)
    x=rng.normal(size=n)
    a=rng.normal(size=(3*count,n))
    if family=='power':
        w=rng.uniform(.1,.9,count)
        cones=[(f'p 3 {a}',cb.PowerConeT(a)) for a in w]
        X,Y=np.exp(rng.uniform(-1,1,(2,count)))
        t=X**w*Y**(1-w)*rng.choice([-1.,1.],count)
        s=np.column_stack([X,Y,t if active else .25*t])
        z=np.column_stack([w*abs(t)/X,(1-w)*abs(t)/Y,-np.sign(t)])
    else:
        cones=[('e 3',cb.ExponentialConeT()) for _ in range(count)]
        u=rng.uniform(-1,1,count)
        t=np.exp(u)
        s=np.column_stack([u,np.ones(count),t if active else t+1])
        z=np.column_stack([-t,(u-1)*t,np.ones(count)])
    s*=rng.uniform(.5,2.,(count,1))
    z*=rng.uniform(.5,2.,(count,1))
    b=a@x+s.ravel()
    q=-p@x-a.T@z.ravel() if active else rng.normal(size=n)
    target=x@(.5*p@x+q) if active else None
    return (family+'-'+str(i),cones,p,q,a,b,target)

def solve(proc,case):
    label,cones,p,q,a,b,target=case
    if proc is None:
        opt=cb.DefaultSettings()
        opt.verbose=False
        opt.max_threads=1
        opt.direct_solve_method='qdldl'
        r=cb.DefaultSolver(csc_matrix(np.triu(p)),q,csc_matrix(a),b,[c[1] for c in cones],opt).solve()
        res=np.r_[int(r.status),r.obj_val,r.obj_val_dual,r.r_prim,r.r_dual,r.iterations,0.,r.x,r.z,r.s]
    else:
        payload=conic.driver_payload(np.triu(p),q,a,b,[c[0] for c in cones],1)
        print(payload+'!',file=proc.stdin,flush=True)
        res=np.fromstring(proc.stdout.readline(),sep=' ')
    assert len(res)==7+len(q)+2*len(b)
    err=abs(res[1]-target)/max(1.,abs(target)) if target is not None else 0.
    valid=int(res[0])==1 and max(res[3:5])<=1.e-8 and err<=1.e-6
    gap=None
    if valid:
        try:gap=conic.check_generated(case,res)
        except RuntimeError as e:
            print(e,flush=True)
            valid=False
    return [int(valid),int(res[0]),int(res[5]),res[1],res[3],res[4],err,gap]

def run():
    arg=argparse.ArgumentParser()
    arg.add_argument('base')
    arg.add_argument('candidate')
    arg.add_argument('output')
    arg.add_argument('--count',type=int,default=800)
    args=arg.parse_args()
    with ExitStack() as stack:
        solvers=[stack.enter_context(subprocess.Popen([str(Path(p).resolve()),'--timing'],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)) for p in (args.base,args.candidate)]+[None]
        wr=csv.writer(stack.enter_context(open(args.output,'w',newline='')))
        wr.writerow(['family','active','i','n','blocks','known']+[impl+'_'+s for impl in ['base','candidate','rust'] for s in ['ok','status','iters','cost','rp','rd','cost_error','gap']])
        for family in ['power','exp']:
            for active in [True,False]:
                counts=Counter()
                for i in range(args.count):
                    case=sample(family,i,active)
                    a,b,c=(solve(p,case) for p in solvers)
                    wr.writerow([family,int(active),i,len(case[3]),len(case[1]),case[-1],*a,*b,*c])
                    counts[a[0],b[0],c[0]]+=1
                    if a[0] and not b[0]:print('REGRESSION',family,active,i,a[:4],b[:4],flush=True)
                print(family,active,counts,flush=True)
if __name__=='__main__':run()
