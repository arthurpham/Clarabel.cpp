"""Interleave fresh MSVC and Rust solvers on every previously slower QP."""
import sys, csv, subprocess, pathlib, os
import maros, native32, compare_qp32
from statistics import median
from pathlib import Path
targets = ['QSHARE2B', 'QSCFXM1', 'QSCFXM3', 'QGFRDXPN', 'QSCFXM2', 'QBANDM', 'QFFFFF80', 'LOTSCHD', 'QCAPRI', 'QSCSD8', 'QPILOTNO', 'QSCSD6', 'QSCORPIO', 'QAFIRO', 'QPCBOEI1', 'DTOC3', 'QBRANDY']
controls = "QGROW15 QRECIPE QSC205 QSCSD1 QADLITTL CVXQP1_M".split()
def run(exe, names):
    with subprocess.Popen([str(Path("official.exe").resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE,text=True) as rust, open(exe+'.csv','w',newline='') as out:
        def emit(row):
            print("PAIR",exe,",".join(map(str,row)),flush=True)
            csv.writer(out).writerow(row)
            out.flush()
        emit(["problem","samples","original","candidate","rust","base_iters","new_iters","rust_iters","base_ratio","ratio","vs_base","primal","dual","cost_error","identical"])
        for name in names:
            prob=maros.load(Path("data")/(name+".mat"))
            repeats=36 if len(prob[1])<260 else 12
            pairs=list(compare_qp32.compare(rust,(Path('baseline.exe'),Path(exe+'.exe')),prob,repeats))
            times=[median(s[5] for s in solver) for solver in zip(*pairs)]
            o,c,r=times
            emit([name,repeats,*times,*(s[4] for s in pairs[0]),o/r,c/r,c/o,max(a[2] for _,a,_ in pairs),max(a[3] for _,a,_ in pairs),max(abs(a[1]-b[1])/max(1.,abs(b[1])) for _,a,b in pairs),int(all(o[:5]==a[:5] for o,a,_ in pairs))])

for exe in sys.argv[1:]:
    run(exe,targets+controls if exe=="test" else "QSCSD1 QSCSD6 QSCSD8 QPILOTNO QSCFXM2 QSCORPIO QCAPRI QBRANDY QPCBOEI1 DTOC3".split())
