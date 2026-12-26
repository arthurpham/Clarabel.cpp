"""Instrument a disposable Rust 0.11.1 copy in the current benchmark checkout."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

# Each phase has a separate accumulator. Nested elapsed times are subtracted
# when reading the totals. A guard also covers early returns from refinement.
MODULE = """
#[doc(hidden)]
pub mod phase_probe {
    use std::{cell::RefCell, time::Instant};

    pub const SYMBOLIC: usize = 0;
    pub const FACTOR: usize = 1;
    pub const SUBSTITUTE: usize = 2;
    pub const RESIDUAL: usize = 3;
    pub const PANEL: usize = 4;
    pub const SCALING: usize = 5;

    std::thread_local! {
        static STATS: RefCell<[(u64, u64); 6]> = RefCell::new([(0, 0); 6]);
    }
    pub struct Scope(usize, Instant);
    #[inline]
    pub fn enter(index: usize) -> Scope {
        Scope(index, Instant::now())
    }
    impl Drop for Scope {
        #[inline]
        fn drop(&mut self) {
            let dt = self.1.elapsed().as_nanos() as u64;
            STATS.with(|cell| {
                let mut m = cell.borrow_mut();
                m[self.0].0 += dt;
                m[self.0].1 += 1;
            });
        }
    }
    pub fn reset() {
        STATS.with(|cell| *cell.borrow_mut() = [(0, 0); 6]);
    }
    pub fn report(total: u64, setup: u64, a: usize, l: usize) {
        STATS.with(|cell| {
            let p = cell.borrow();
            let extra = p[PANEL].0.saturating_sub(p[SUBSTITUTE].0 + p[RESIDUAL].0);
            let corrections = p[SUBSTITUTE].1 - p[PANEL].1;
            eprintln!("RUST_NS {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}",
                total, setup, p[SYMBOLIC].0, p[FACTOR].0, p[SUBSTITUTE].0, p[RESIDUAL].0, extra,
                p[FACTOR].1, p[SUBSTITUTE].1, p[RESIDUAL].1, p[PANEL].1, corrections,
                p[SCALING].0, a, l);
        });
    }
}
"""


def replace(path, needle, value):
    src = path.read_text(encoding="utf-8")
    if src.count(needle) != 1:
        raise ValueError(f"{path} expected unique marker {needle}")
    path.write_text(src.replace(needle, value), encoding="utf-8")


def guard(path, signature, category):
    text = path.read_text(encoding="utf-8")
    if text.count(signature) != 1:
        raise ValueError(f"{path} expected one {signature}")
    pos = text.index("{", text.index(signature)) + 1
    stmt = f"\n    let _phase_guard = crate::phase_probe::enter(crate::phase_probe::{category});"
    path.write_text(text[:pos]+stmt+text[pos:], encoding="utf-8")


def main():
    adapter = Path("benchmarks/rust32")
    manifest = adapter / "Cargo.toml"
    if len(sys.argv) > 1:
        src = Path(sys.argv[1])
    else:
        metadata = json.loads(subprocess.check_output([
            "cargo", "metadata", "--format-version=1", "--manifest-path", str(manifest)]))
        src, = [Path(p["manifest_path"]).parent for p in metadata["packages"]
                if p["name"] == "clarabel" and p["version"] == "0.11.1"]
    dst = adapter / "instrumented"
    shutil.copytree(src, dst, copy_function=shutil.copyfile, ignore=shutil.ignore_patterns(
        ".git", "target", ".cargo-checksum.json"))
    replace(manifest, 'clarabel = "=0.11.1"', 'clarabel = { path = "instrumented" }')
    lib = dst / "src"
    with (lib / "lib.rs").open("a", encoding="utf-8") as f:
        f.write(MODULE)
    direct = lib / "solver/core/kktsolvers/direct/quasidef/directldlkktsolver.rs"
    guard(direct, "pub fn new(", "SYMBOLIC")
    guard(direct, "fn update(", "FACTOR")
    guard(direct, "fn solve(", "PANEL")
    guard(direct, "fn _get_refine_error<", "RESIDUAL")
    guard(lib / "qdldl/qdldl.rs", "fn _solve<", "SUBSTITUTE")
    marker = "data.equilibrate(&cones,&settings);"
    replace(lib / "solver/implementations/default/solver.rs", marker, """{
                let _phase_guard = crate::phase_probe::enter(crate::phase_probe::SCALING);
                data.equilibrate(&cones,&settings);
            }""")
    driver = adapter / "src/main.rs"
    replace(driver, "let start = Instant::now();", """clarabel::phase_probe::reset();
        let start = Instant::now();""")
    replace(driver, "solver.solve();", """let setup_ns = start.elapsed().as_nanos() as u64;
        solver.solve();""")
    replace(driver, "let seconds = start.elapsed().as_secs_f64();", """let elapsed = start.elapsed();
        let seconds = elapsed.as_secs_f64();
        clarabel::phase_probe::report(elapsed.as_nanos() as u64, setup_ns,
            solver.info.linsolver.nnzA, solver.info.linsolver.nnzL);""")


if __name__ == "__main__":
    main()
