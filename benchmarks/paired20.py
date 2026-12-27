"""Interleave fresh MSVC and Rust solvers on every previously slower QP."""
import sys, csv, subprocess, pathlib, os
import maros, native32, compare_qp32
from statistics import median
from pathlib import Path
targets = ['QSCSD6', 'QSCSD8', 'QSCFXM2', 'QAFIRO', 'QSCORPIO', 'QPCBOEI1', 'DTOC3']
controls = ['QSCSD1', 'QGFRDXPN', 'QPILOTNO', 'QGROW15', 'QSCFXM1', 'QSCFXM3', 'QBANDM', 'QSHARE2B', 'QSC205', 'QRECIPE', 'Q25FV47', 'CONT-050', 'AUG3DCQP']
def run(exe, names):
    with subprocess.Popen([str(Path("official.exe").resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE,text=True) as rust, open(exe+'.csv','w',newline='') as out:
        def emit(row):
            print("PAIR",exe,",".join(map(str,row)),flush=True)
            csv.writer(out).writerow(row)
            out.flush()
        emit(["problem","samples","original","candidate","rust","base_iters","new_iters","rust_iters","base_ratio","ratio","vs_base","primal","dual","cost_error","identical"])
        for name in names:
            prob=maros.load(Path("data")/(name+".mat"))
            repeats=48 if name in ['QPCBOEI1','QSCORPIO'] else (36 if len(prob[1])<260 else 24 if name in ['QPILOTNO','Q25FV47'] else 12)
            pairs=list(compare_qp32.compare(rust,(Path('baseline.exe'),Path(exe+'.exe')),prob,repeats))
            times=[median(s[5] for s in solver) for solver in zip(*pairs)]
            o,c,r=times
            emit([name,repeats,*times,*(s[4] for s in pairs[0]),o/r,c/r,c/o,max(a[2] for _,a,_ in pairs),max(a[3] for _,a,_ in pairs),max(abs(a[1]-b[1])/max(1.,abs(b[1])) for _,a,b in pairs),int(all(o[:5]==a[:5] for o,a,_ in pairs))])

for exe in sys.argv[1:]:
    run(exe,targets+controls)
