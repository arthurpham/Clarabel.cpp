"""Interleave builds on this runner. Fail if performance work changed an answer."""
from compare_builds import *
import sys
import random

def test(bins, payload, target, repeats):
    times = {key: [] for key in bins}
    with ExitStack() as stack:
        children = {}
        for path in bins:
            driver, mode = (("benchmark_driver", "--stream") if target is None
                            else ("reference_driver", "--timing"))
            exe = Path(path) / (driver + (".exe" if os.name == "nt" else ""))
            child = stack.enter_context(subprocess.Popen(
                [str(exe.resolve()), mode], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True))
            child.stdin.write(payload)
            children[path] = child
        order = list(bins)
        rnd = random.Random(138)
        max_residual = max_cost = 0.
        for k in range(repeats+2):
            if k%2==0:
                rnd.shuffle(order)
            else:
                order.reverse()
            results = {}
            for key in order:
                r = results[key] = run(children[key], target)
                if r[0] != "Solved" or not math.isfinite(r[1]) or not all(0 <= v <= 1e-8 for v in r[2:4]) or not 0 < r[5] < math.inf:
                    raise ValueError(f"{key}: {r}")
                if k>=2:
                    times[key].append(r[5])
                max_residual = max(max_residual,r[2],r[3])
            base = results[bins[0]]
            for key,r in results.items():
                if key != "old" and base[:5] != r[:5]:
                    raise ValueError(f"Different at {key}: {base} vs {r}")
                max_cost = max(max_cost, abs(r[1]-base[1])/max(1., abs(base[1])))
                if max_cost>1e-6:
                    raise ValueError(max_cost)
    if any(c.returncode for c in children.values()):
        raise RuntimeError("Bad exit code")
    return [median(times[key]) for key in bins],max_residual,max_cost

if __name__=="__main__":
    repeats = int(sys.argv[1])
    bins=sys.argv[2:]
    SMOKE.extend("QISRAEL QGROW15 QGFRDXPN QPCBOEI1 QPILOTNO".split())
    print('TEST',*bins)
    ratios = []
    with open("ratios.csv","w",newline="") as out:
        writer=csv.writer(out)
        writer.writerow(["family","case","max_residual","max_delta",*bins])
        for family,name,payload,target in problems(Path("data"),repeats+2):
            times,r,d=test(bins,payload,target,repeats)
            row=[round(x/times[0],5) for x in times]
            writer.writerow([family,name,r,d,*times])
            print("TIMES",family,name,f"{r:.4g}",f"{d:.4g}",*times)
            ratios.append(row)
        print("MEDIAN", *np.median(ratios,axis=0))
