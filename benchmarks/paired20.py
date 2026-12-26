"""Interleave fresh MSVC and Rust solvers on every previously slower QP."""
import sys, csv, subprocess, pathlib, os
import maros, native32, compare_qp32
from statistics import median
from pathlib import Path
targets = """QGFRDXPN QPILOTNO QGROW15 QPCSTAIR CVXQP1_M QSHARE2B QSCSD1 QADLITTL QSCFXM3 QSCFXM1 QGROW22 STADAT1 QSCSD6 QGROW7 LOTSCHD QSCFXM2 QBANDM MOSARQP2 QSHIP12S MOSARQP1 QFFFFF80 QCAPRI STCQP1 QSCSD8 QSHIP04L QSCORPIO QSHIP08S QAFIRO QSHIP04S QSC205 QPCBOEI1 DTOC3""".split()
controls = "AUG3DQP QRECIPE DUAL1 HS35 PRIMAL1 CVXQP1_S QBEACONF Q25FV47 QSHIP12L".split()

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
            pairs=list(compare_qp32.compare(rust,(Path('benchmark_driver.exe'),Path(exe+'.exe')),prob,repeats))
            times=[median(s[5] for s in solver) for solver in zip(*pairs)]
            o,c,r=times
            emit([name,repeats,*times,*(s[4] for s in pairs[0]),o/r,c/r,c/o,max(a[2] for _,a,_ in pairs),max(a[3] for _,a,_ in pairs),max(abs(a[1]-b[1])/max(1.,abs(b[1])) for _,a,b in pairs),int(all(o[:5]==a[:5] for o,a,_ in pairs))])

for exe in sys.argv[1:]:
    run(exe,targets+controls)
