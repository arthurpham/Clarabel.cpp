"""Measure the 20 cases separately, without treating Rust retries as defaults."""
import csv
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from statistics import median
import maros

cases = ('Q25FV47 QADLITTL QBANDM QBRANDY QCAPRI QETAMACR QFORPLAN QISRAEL '
         'QPCBOEI1 QPILOTNO QSCAGR25 QSCFXM1 QSCFXM2 QSCFXM3 QSEBA QSHARE2B '
         'QSHIP04S QSHIP08L QSHIP12L QSTAIR').split()
with open('components.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['case', 'sample', 'solver', 'status', 'objective', 'rp', 'rd', 'iterations', 'seconds'])
    for idx, name in enumerate(cases):
        payload = maros.encode(*maros.load(Path(sys.argv[1]) / (name + '.mat')))
        with ExitStack() as stack:
            drivers = []
            for exe in ['baseline.exe', 'benchmark_driver.exe']:
                process = stack.enter_context(subprocess.Popen(
                    [str(Path(exe).resolve()), '--stream'], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE))
                process.stdin.write(payload)
                drivers.append(process)
            times = [[], []]
            count = 12 if name in ('Q25FV47','QSHIP12L','QSHIP08L') else 24
            for j in range(-2, count):
                pair = [None, None]
                for k in (j % 2, 1 - j % 2):
                    print(180, file=drivers[k].stdin, flush=True)
                    v = pair[k] = maros.parse_result(drivers[k].stdout.readline())
                    assert v[0] == 'Solved' and 0 <= v[2] <= 1e-8 and 0 <= v[3] <= 1e-8 and v[5] > 0, v
                    if j >= 0:
                        times[k].append(v[5])
                        writer.writerow([name, j, ('base', 'candidate')[k], *v])
                assert abs(pair[0][1]-pair[1][1]) <= 1e-8 * max(1.,abs(pair[0][1])), pair
            b, c = map(median, times)
            print('COMPONENT', name, count, b, c, c/b, pair[0][4], pair[1][4], pair[0][1], pair[1][1], flush=True)
