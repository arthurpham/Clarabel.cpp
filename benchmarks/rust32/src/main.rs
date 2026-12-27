// Benchmark-only adapter for the official Rust crate. The C++ build never uses it.
use clarabel::algebra::CscMatrix;
use clarabel::solver::{DefaultSettings, DefaultSolver, IPSolver, SupportedConeT};
use std::io::{self, BufRead, Write};
use std::time::Instant;

type Problem = (
    CscMatrix<f64>,
    Vec<f64>,
    CscMatrix<f64>,
    Vec<f64>,
    Vec<SupportedConeT<f64>>,
);

fn main() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(usize::BITS, 64, "expected a 64-bit Rust executable");
    let mut data: Option<Problem> = None;
    let mut stdout = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let line = line?;
        if line != "!" {
            data = Some(serde_json::from_str(&line)?);
            continue;
        }
        let (p, q, a, b, cones) = data.as_ref().expect("missing benchmark input");
        let settings = DefaultSettings {
            verbose: false,
            max_threads: 1,
            direct_solve_method: "qdldl".into(),
            time_limit: 360.,
            ..DefaultSettings::default()
        };
        let run = std::panic::catch_unwind(|| -> Result<String, Box<dyn std::error::Error>> {
        let start = Instant::now();
        let mut solver = DefaultSolver::new(p, q, a, b, cones, settings)?;
        solver.solve();
        let seconds = start.elapsed().as_secs_f64();
        let s = &solver.solution;
        let row = (
            format!("{:?}", s.status),
            s.obj_val,
            s.r_prim,
            s.r_dual,
            s.iterations,
            seconds,
            &s.x,
        );
        Ok(serde_json::to_string(&row)?)
        });
        let result = match run {
            Ok(answer) => answer?,
            Err(panic) => {
                if panic.downcast_ref::<&str>().copied() == Some("assertion failed: ζ > T::zero()") {
                    String::from("panic")
                } else {
                    std::panic::resume_unwind(panic)
                }
            }
        };
        writeln!(stdout, "{}", result)?;
        stdout.flush()?;
    }
    Ok(())
}
