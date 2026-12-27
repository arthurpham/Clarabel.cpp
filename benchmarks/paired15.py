"""Measure the 15 cases separately, without treating Rust retries as defaults."""
import csv
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from statistics import median
import maros

cases = 'QSIERRA QBORE3D QSHARE1B UBH1 YAO POWELL20 LISWET1 LISWET7 LISWET8 LISWET9 LISWET10 LISWET11 LISWET12 BOYD1 BOYD2'.split()
with open('disputed.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['case', 'sample', 'solver', 'status', 'objective', 'rp', 'rd', 'iterations', 'seconds'])
    for idx, name in enumerate(cases):
        if idx and (idx - 1) % 3 != int(sys.argv[1]):
            continue
        payload = maros.encode(*maros.load(Path('data') / (name + '.mat')))
        with ExitStack() as stack:
            drivers = []
            for exe in ['baseline.exe', 'benchmark_driver.exe']:
                process = stack.enter_context(subprocess.Popen(
                    [str(Path(exe).resolve()), '--stream'], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE))
                process.stdin.write(payload)
                drivers.append(process)
            times = [[], []]
            count = 36 if not idx else 4 if name.startswith('BOYD') else 10
            for j in range(-2, count):
                pair = [None, None]
                for k in (j % 2, 1 - j % 2):
                    print(180, file=drivers[k].stdin, flush=True)
                    v = pair[k] = maros.parse_result(drivers[k].stdout.readline())
                    assert v[0] == 'Solved' and 0 <= v[2] <= 1e-8 and 0 <= v[3] <= 1e-8 and v[5] > 0, v
                    if j >= 0:
                        times[k].append(v[5])
                        writer.writerow([name, j, ('base', 'candidate')[k], *v])
                assert pair[0][1:3] == pair[1][1:3] and pair[0][4] == pair[1][4] and pair[1][3] <= pair[0][3], pair
            b, c = map(median, times)
            print('DISPUTED', name, count, b, c, c/b, pair[0][3], pair[1][3], flush=True)
