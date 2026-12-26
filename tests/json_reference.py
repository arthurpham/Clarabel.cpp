"""Verify the official Rust solver can reload every cone serialized by C++."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import clarabel

cones = [
    ({"ZeroConeT": 1}, [0]),
    ({"NonnegativeConeT": 1}, [1]),
    ({"SecondOrderConeT": 3}, [2, 0, 1]),
    ({"ExponentialConeT": []}, [0, 1, 2]),
    ({"PowerConeT": 0.3}, [1, 1, 0]),
    ({"GenPowerConeT": [[0.25, 0.75], 2]}, [1, 1, 0, 0]),
    ({"PSDTriangleConeT": 2}, [1, 0, 1]),
]
b = [value for _, block in cones for value in block]
problem = {
    "P": {"m": 2, "n": 2, "colptr": [0, 1, 3],
          "rowval": [0, 0, 1], "nzval": [2, 1, 2]},
    "q": [0, -2],
    "A": {"m": len(b), "n": 2, "colptr": [0, 1, 2],
          "rowval": [0, 1], "nzval": [1, -1]},
    "b": b,
    "cones": [cone for cone, _ in cones],
}
with tempfile.TemporaryDirectory() as folder:
    source = Path(folder) / "input.json"
    target = Path(folder) / "output.json"
    source.write_text(json.dumps(problem))
    subprocess.run([sys.argv[1], source, target], check=True)
    saved = json.loads(target.read_text())
    if any(saved[k] != v for k, v in problem.items()):
        raise RuntimeError("changed problem data during JSON round trip")
    result = clarabel.load_from_file(str(target)).solve()
    if result.status != clarabel.SolverStatus.Solved or abs(result.obj_val + 1) > 1e-7:
        raise RuntimeError(f"Rust could not reproduce the optimum: {result}")
