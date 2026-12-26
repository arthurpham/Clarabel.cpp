"""Dense systems with two impossible opposite inequalities in the cone heads."""
from verify_dense import *
import sys
def verify(proc,case):
    label,cones,p,q,a,b,target=case
    if proc:
        print(conic.driver_payload(np.triu(p),q,a,b,[c[0] for c in cones],1)+'!',file=proc.stdin,flush=True)
        res=np.fromstring(proc.stdout.readline(),sep=' ')
        status=int(res[0])
        z=res[7+len(q):7+len(q)+len(b)]
    else:
        opt=cb.DefaultSettings()
        opt.verbose=False
        opt.max_threads=1
        opt.direct_solve_method='qdldl'
        r=cb.DefaultSolver(csc_matrix(np.triu(p)),q,csc_matrix(a),b,[c[1] for c in cones],opt).solve()
        status=int(r.status)
        z=np.array(r.z)
        # Rust returns a ray in its own scale. Compare b'z = -1 on both.
        if status==2 and b@z<0:
            z=z/(-b@z)
    ray=abs(b@z+1)
    stat=np.linalg.norm(a.T@z)
    violations=[]
    for j,(spec,c) in enumerate(cones):
        v=z[3*j:3*j+3]
        if spec.startswith('p'):
            w=float(spec.split()[-1])
            lower=max(0.,v[0]/w)**w*max(0.,v[1]/(1.-w))**(1.-w)
            violations.append(max(0.,-v[0],-v[1],abs(v[2])-lower))
        else:
            x,y,t=-v[1],-v[0],np.e*v[2]
            margin=x-y*(np.log(t)-np.log(y)) if y>0 and t>0 else x
            violations.append(max(0.,-y,-t,margin))
    return status,ray,stat,max(violations)
with ExitStack() as stack:
    procs=[stack.enter_context(subprocess.Popen([p,'--timing'],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)) for p in sys.argv[1:3]]+[None]
    wr=csv.writer(stack.enter_context(open('infeasible.csv','w',newline='')))
    wr.writerow(['family','i']+[name+'_'+s for name in ['base','candidate','rust'] for s in ['status','ray','stat','cone']])
    for family in ['exp','power']:
        counts=Counter()
        for i in range(500):
            case=sample(family,8200+i,False)
            a,b=case[4:6]
            row=int(family=='exp')
            a[3+row]=-a[row]
            b[row]=b[3+row]=-1.
            result=[verify(p,case) for p in procs]
            counts[tuple((r[0]==2 and max(r[1:])<=1.e-8) for r in result)]+=1
            wr.writerow([family,i]+[x for r in result for x in r])
        print('CERTIFICATES',family,counts,flush=True)
