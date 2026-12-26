"""Measure analytic and varied cases and check all generated solutions."""
import csv, subprocess, json, sys, os
from pathlib import Path
import native32 as n
import numpy as np
import clarabel as cb
import conic
from types import SimpleNamespace

def spec(text):
    kind, dim, *args = text.split()
    if kind == 'd':
        return {"PSDTriangleConeT": int(dim)}
    if kind == 'g':
        return {"GenPowerConeT": [list(map(float,args[1:])), int(args[0])]}
    return n.cone(text)

def compare(rust, cpp, case, repeats):
    label, cones, p, q, a, b, _ = case
    print(json.dumps([n.csc(np.triu(p)),q.tolist(),n.csc(a),b.tolist(),[spec(s) for s,_ in cones]],allow_nan=False),file=rust.stdin,flush=True)
    def solve():
        print('!',file=rust.stdin,flush=True)
        line = rust.stdout.readline()
        if line.strip() == 'panic' and any(s.startswith('g ') for s,_ in cones):
            return None
        status,cost,rp,rd,iters,seconds,x = json.loads(line)
        return SimpleNamespace(status=getattr(cb.SolverStatus,status),obj_val=cost,r_prim=rp,r_dual=rd,iterations=iters,solve_time=seconds,x=x)
    return conic.compare(cpp,case,None,repeats,solve)

pipes=dict(text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
with subprocess.Popen([str(Path('sdp.exe').resolve())],**pipes) as rust, subprocess.Popen([str(Path('reference_driver.exe').resolve()),'--timing'],**pipes) as cpp, open('allcones.csv','w',newline='') as out:
    def emit(row):
        csv.writer(out).writerow(row)
        print("CROW",",".join('' if x is None else str(x) for x in row),flush=True)
        out.flush()
    writer=None
    errors=0
    for case, repeats in conic.problems(12):
        try:
            row=compare(rust,cpp,case,repeats)
        except Exception as exc:
            print("error in", case[0],repr(exc),flush=True)
            errors += 1
            if rust.poll() is not None or cpp.poll() is not None or errors>5:
                raise
            continue
        if not writer:
            writer=True
            emit(row.keys())
        emit(row.values())
    if errors:
        sys.exit(1)
