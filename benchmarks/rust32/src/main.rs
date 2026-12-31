// Benchmark-only adapter for the official Rust crate. The C++ build never uses it.
use clarabel::algebra::CscMatrix;
use clarabel::solver::{DefaultSettings, DefaultSolver, IPSolver, SupportedConeT};
use std::io::{self, BufRead, Write};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::time::Instant;

type Problem = (
    CscMatrix<f64>,
    Vec<f64>,
    CscMatrix<f64>,
    Vec<f64>,
    Vec<SupportedConeT<f64>>,
);

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The full QP audit requests primal, dual and slack vectors and
    // verifies the target width. Keep the 32-bit smoke protocol intact.
    let full = std::env::args().nth(1).as_deref() == Some("--full");
    if !full {
        assert_eq!(usize::BITS, 32, "expected a 32-bit Rust executable");
    }
    let mut data: Option<Problem> = None;
    let mut stdout = io::stdout().lock();
    if full {
        writeln!(stdout, "{}", usize::BITS)?;
        stdout.flush()?;
    }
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
            time_limit: 120.,
            ..DefaultSettings::default()
        };
        let start = Instant::now();
        let mut solver = DefaultSolver::new(p, q, a, b, cones, settings)?;
        if let Err(cause) = catch_unwind(AssertUnwindSafe(|| solver.solve())) {
            // As in the Python wheel comparison, record only the known
            // 0.11.1 generalized-power assertion. Discard this solver.
            if full
                && cones
                    .iter()
                    .any(|c| matches!(c, SupportedConeT::GenPowerConeT(..)))
                && cause.downcast_ref::<&str>() == Some(&"assertion failed: ζ > T::zero()")
            {
                writeln!(stdout, "\"ReferencePanic\"")?;
                stdout.flush()?;
                continue;
            }
            resume_unwind(cause);
        }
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
        if full {
            writeln!(stdout, "{}", serde_json::to_string(&(row, &s.z, &s.s))?)?;
        } else {
            writeln!(stdout, "{}", serde_json::to_string(&row)?)?;
        }
        stdout.flush()?;
    }
    Ok(())
}
