"""Paired setup + solve measurements with exact C++ output comparisons."""
from contextlib import ExitStack
from itertools import permutations
from statistics import median
from pathlib import Path
import math
import subprocess
from run_probes import session

for name in ['QRECIPE','QSC205','QPCBLEND','CVXQP1_S','PRIMAL1','DUAL1']:
    data = Path(name+'.txt').read_text()
    vectors = []
    for exe in ['base','candidate']:
        result = subprocess.run([str(Path(exe+'.exe').resolve()),'--vectors'],
                                text=True, input=data, capture_output=True, check=True)
        values = result.stdout.splitlines()[1:]
        assert len(' '.join(values).split()) == sum(map(int, data.split()[:2]))
        assert all(map(math.isfinite, map(float,' '.join(values).split())))
        vectors.append(values)
    assert vectors[0] == vectors[1], name
    with ExitStack() as stack:
        drivers = [session(stack,exe,name,lang,{})[0] for exe,lang in
                   [('base','cpp'),('candidate','cpp'),('official','rs')]]
        samples = []
        states = [None]*3
        for k in range(9):
            for order in permutations(range(3)):
                for i in order:
                    states[i] = drivers[i]()
                a,b,r = states
                assert a[:4] == b[:4], (name,a,b)
                assert abs(b[0]-r[0]) <= 1e-6*max(1.,abs(r[0]))
                if k:
                    samples.append([s[4] for s in states])
        print('RESULT',name,*b[:4],*r[:4])
        base,new,rust = map(median,zip(*samples))
        print('MEDIAN',name,base,new,rust,new/base,new/rust,flush=True)
        for k,s in enumerate(samples):
            print('SAMPLE',name,k,*s)
