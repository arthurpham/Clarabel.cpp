"""Interleave experimental orderings of the same solver on one machine."""
from contextlib import ExitStack
from pathlib import Path
import math, json, os, sys, random, argparse, subprocess
from statistics import median
import native_qp as probe
import maros

def trial(problem, label, args):
    p,q,a,b,e = problem
    pipes=dict(stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    with ExitStack() as stack:
        calls={}
        payload=maros.encode(*problem)
        for key in args.trials:
            path=args.cpp
            if '=' in key:
                key,path=key.split('=')
            child=stack.enter_context(subprocess.Popen(
                [str(Path(path).resolve()),'--full'],env=dict(os.environ,CLARABEL_ORDER_TRIAL=key),**pipes))
            assert child.stdout.readline().strip()==str(args.bits)
            child.stdin.write(payload)
            calls[key]=lambda c=child:probe.solve_cpp(c,len(q))
        if args.rust:
            rust=stack.enter_context(subprocess.Popen([str(args.rust.resolve()),'--full'],**pipes))
            assert rust.stdout.readline().strip()==str(args.bits)
            probe.send_problem(rust,p,q,a,b,[{'ZeroConeT':e},{'NonnegativeConeT':len(b)-e}])
            calls['rust']=lambda:probe.solve_rust(rust)
        order=list(calls)
        samples={k:[] for k in order}
        results={}
        rng=random.Random(9102)
        for j in range(args.count+2):
            if j%2==0:
                rng.shuffle(order)
            else:
                order.reverse()
            for k in order:
                answer=calls[k]()
                row=probe.audit(problem,answer)
                if j==0:
                    results[k]=row
                elif row!=results[k]:
                    raise RuntimeError(f'Inconsistent repeat on {label} {k} {row}')
                if not row['reported_ok'] or (k!='rust' and not row['checked']):
                    raise RuntimeError(f'Invalid result {label} {k} {row}')
                if j>=2:
                    samples[k].append(answer[0][-1])
    expected=results.get('rust',results['base'])['objective']
    for k in order:
        num=results[k]['objective']
        if abs(num-expected)>1e-6*max(1.,abs(expected)):
            raise ValueError(f'Cost mismatch on {label} {k} {num}')
    for k in calls:
        t=median(samples[k])
        result=dict(case=label,trial=k,repeats=args.count,seconds=t,**results[k])
        print('RESULT '+json.dumps(result,allow_nan=False),flush=True)
    print('TIMING',label,*[k+'='+str(round(median(samples[k])*1000,5)) for k in calls],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cpp')
    parser.add_argument('data',type=Path)
    parser.add_argument('--bits',type=int,default=64)
    parser.add_argument('--rust',type=Path)
    parser.add_argument('--trials',nargs='+',default=['base','amd','core','rank','sorted'])
    parser.add_argument('--cases',nargs='+',required=True)
    parser.add_argument('--count',type=int,default=16)
    args=parser.parse_args()
    for name in args.cases:
        trial(maros.load(args.data/(name+'.mat')),name,args)
