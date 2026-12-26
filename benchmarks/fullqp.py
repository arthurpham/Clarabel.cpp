"""Measure additional Win32 QPs including non-convergence, without ranking failures."""
import csv, json, subprocess, sys
from pathlib import Path
from statistics import median
import native32 as n
import maros

large = set('CVXQP3_L CVXQP1_L CONT-300 BOYD2 CVXQP2_L EXDATA BOYD1 CONT-200 CONT-201'.split())

def test(file):
    p, q, a, b, e = problem = maros.load(file)
    data = [n.csc(p), q.tolist(), n.csc(a), b.tolist(), [{"ZeroConeT": e}, {"NonnegativeConeT": b.size - e}]]
    pipes = dict(text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    with subprocess.Popen([str(Path('benchmark_driver.exe').resolve()), '--stream'], **pipes) as cpp, \
         subprocess.Popen([str(Path('official.exe').resolve())], **pipes) as rust:
        print(json.dumps(data, allow_nan=False), file=rust.stdin, flush=True)
        cpp.stdin.write(maros.encode(*problem))
        def c():
            print(360, file=cpp.stdin, flush=True)
            return list(maros.parse_result(cpp.stdout.readline()))
        def r():
            print('!', file=rust.stdin, flush=True)
            return json.loads(rust.stdout.readline())[:6]
        times = []
        ok = True
        i = 0
        while True:
            if i % 2:
                ri, ci = r(), c()
            else:
                ci, ri = c(), r()
            if not i:
                t = max(ci[5], ri[5])
                repeats = 40 if t < .001 else 16 if t < .01 else 6 if t < .055 else 2 if t < .25 else 0
            ok &= (ci[0] == ri[0] == 'Solved' and abs(ci[1]-ri[1]) <= 1e-6 * max(1,abs(ri[1]))
                   and all(x is not None and 0 <= x <= 1e-8 for x in ci[2:4]+ri[2:4]) and min(ci[5],ri[5]) > 0)
            if i or not repeats:
                times.append((ci[5], ri[5]))
            if i == repeats:
                break
            i += 1
        ci[5], ri[5] = map(median, zip(*times))
        return [file.stem,len(times),int(ok),*ci,*ri,ci[5]/ri[5] if ok else '']

extra = sys.argv[1] == "refinement"
with open("refinement.csv" if extra else "extended.csv", "w", newline="") as out:
    def emit(row):
        csv.writer(out).writerow(row)
        out.flush()
        print("RROW" if extra else "MROW", ",".join(map(str,row)), flush=True)
    emit("problem,repeats,match,cpp_status,cpp_objective,cpp_primal,cpp_dual,cpp_iterations,cpp_seconds,rust_status,rust_objective,rust_primal,rust_dual,rust_iterations,rust_seconds,cpp_over_rust".split(","))
    for f in sorted(Path('data').glob('*.mat')):
        if extra and f.stem not in "QPCSTAIR QGFRDXPN QSCTAP2 QRECIPE QSC205 QAFIRO QSHARE2B QBANDM Q25FV47 QSCFXM3 QADLITTL QGROW7 QSCFXM2 QSCFXM1 QPILOTNO QGROW22 QGROW15 QFFFFF80 QSCSD1 QCAPRI QSHIP08L PRIMALC5 QSTAIR STADAT1 QSCORPIO DUALC1 QE226 QBEACONF".split():
            continue
        if (f.stem in large) == (sys.argv[1] == 'large'):
            try:
                emit(test(f))
            except Exception as exc:
                print(f.stem, repr(exc), flush=True)
                emit([f.stem,0,0,'Error'])
