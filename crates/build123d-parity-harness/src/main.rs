//! CLI runner for the `build123d-parity-harness`.

use std::process::ExitCode;

use build123d_parity_harness::{detect_parity_mode, run_harness, ParityMode};

fn main() -> ExitCode {
    let mut mode = detect_parity_mode();
    let mut json_output = false;

    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--json" => json_output = true,
            "--mode=analytic" | "--analytic" => mode = ParityMode::GoldenAnalytic,
            "--mode=python" | "--python" => mode = ParityMode::LivePython,
            "--mode=auto" => mode = detect_parity_mode(),
            "--help" | "-h" => {
                println!("Usage: build123d-parity-harness [--mode=auto|analytic|python] [--json]");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let report = run_harness(mode);

    if json_output {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("Failed to serialize report: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        println!(
            "=== build123d-rs Golden Differential Parity Harness (mode: {}) ===",
            report.mode
        );
        println!(
            "{:<28} {:<6} {:>12} {:>12} {:>15} {:>10}  NOTE",
            "SCENE", "STATUS", "VOLUME", "AREA", "V/E/W/F/Sh/So", "MAX_DELTA"
        );
        println!("{}", "-".repeat(110));
        for s in &report.scenes {
            let status = if s.passed { "PASS" } else { "FAIL" };
            let (vol, area, euler) = match &s.actual {
                Some(a) => (
                    format!("{:.4}", a.volume),
                    format!("{:.4}", a.area),
                    a.euler.to_string(),
                ),
                None => ("-".to_owned(), "-".to_owned(), "-".to_owned()),
            };
            let delta = if s.max_delta.is_finite() {
                format!("{:.2e}", s.max_delta)
            } else {
                "-".to_owned()
            };
            println!(
                "{:<28} {:<6} {:>12} {:>12} {:>15} {:>10}  {}",
                s.name, status, vol, area, euler, delta, s.note
            );
            for err in &s.errors {
                eprintln!("  [FAIL {}] {err}", s.name);
            }
        }
        println!("{}", "-".repeat(110));
        println!(
            "Summary: {}/{} passed (mode: {})",
            report.passed, report.total, report.mode
        );
    }

    if report.all_passed() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
