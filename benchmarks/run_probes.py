"""Measure unchanged Win32 binaries and separately instrumented variants."""
from pathlib import Path
import os,json,statistics,random,subprocess,tempfile,math
from contextlib import ExitStack
from statistics import median
from cpp_probe import labels
import sys

def session(stack,exe,name,lang,env):
    data=Path(name+('.json' if lang=='rs' else '.txt')).read_text().rstrip()+'\n'
    log=stack.enter_context(tempfile.TemporaryFile(mode='w+'))
    cmd=[str(Path(exe+'.exe').resolve())]+([] if lang=='rs' else ['--stream'])
    child=stack.enter_context(subprocess.Popen(cmd,text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,env={**os.environ,**env}))
    child.stdin.write(data)
    def step():
        print('!' if lang=='rs' else 120,file=child.stdin,flush=True)
        line=child.stdout.readline()
        if not line:
            log.seek(0)
            raise RuntimeError((cmd,log.read()[-1500:]))
        if lang=='rs':
            status,cost,rp,rd,it,t,x=json.loads(line)
            assert all(map(math.isfinite,x))
        else:
            status,cost,rp,rd,it,t=map(float,line.split())
        assert status in (1,'Solved') and math.isfinite(cost) and 0<=rp<=1e-8 and 0<=rd<=1e-8 and 0<t<120, line[:180]
        return cost,rp,rd,int(it),t*1e6
    return step,log

def phases(name,exe,lang,env):
    with ExitStack() as stack:
        step,log=session(stack,exe,name,lang,env)
        rows=[step() for _ in range(55)]
        log.seek(0)
        lines=log.read().splitlines()[5:]
        assert len(lines)==50,(exe,len(lines),lines[:2])
        if lang=='cpp':
            measurements=[list(map(float,l.split())) for l in lines]
            t=dict(zip(labels, map(median,zip(*measurements))))
            n=dict(zip(labels, map(median,zip(*(r[len(labels):] for r in measurements)))))
            setup=t['symbolic']+t['scaling']+t['other']
            sub=sum(t[k] for k in labels if k.endswith(('_LD','_LT')))
            res=t['pair_mat']+t['single_mat']
            check=sum(t[k] for k in labels if k.endswith(('_io','_check')))
            calls=n['pair_LD']+n['single_LD']
            corr=calls-n['pair_io']-n['single_io']
            parts=[setup,t['factor'],sub,res,check,calls,corr,n['pair_LD'],n['single_LD']]
        else:
            measurements=[list(map(int,l.split()[1:])) for l in lines if l.startswith('RUST_NS ')]
            assert len(measurements)==50
            m=list(map(median,zip(*measurements)))
            parts=[m[k]/1e3 for k in [1,3,4,5,6]]+[m[8],m[11],m[13],m[14]]
        print('PHASE',name,lang,env or 'default',rows[0][3],round(median(r[-1] for r in rows[5:]),3),*[round(v,3) for v in parts],flush=True)
        return rows[0]

def measure(name):
    with ExitStack() as stack:
        cpp,_=session(stack,'plain',name,'cpp',{})
        rs,_=session(stack,'official',name,'rs',{})
        samples=[]
        for i in range(46):
            if i%2:a,b=cpp(),rs()
            else:b,a=rs(),cpp()
            assert abs(a[0]-b[0])<=1.e-6*max(1.,abs(b[0]))
            if i>=6:samples.append([a[-1],b[-1]])
        c,r=map(median,zip(*samples))
        print('TIME',name,c,r,c/r,a[3],b[3],a[0],b[0],flush=True)
    for exe,lang,results in [('prof','cpp',a),('ref','rs',b)]:
        row=phases(name,exe,lang,{})
        if row[:4]!=results[:4]:
            print('DIFF',name,lang,row[:4],results[:4])
    if name in ['QRECIPE','QSC205']:
        phases(name,'prof','cpp',{'STOP':'5'})
        phases(name,'prof','cpp',{'STOP':'5','SHIFT':'1e-8'})

for name in ['QRECIPE','QSC205','QPCBLEND','CVXQP1_S','PRIMAL1','DUAL1']:
    measure(name)
