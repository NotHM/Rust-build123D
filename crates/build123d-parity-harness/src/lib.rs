//! Golden Differential Parity Harness for `build123d-rs`.
//!
//! Evaluates canonical CAD scenes and verifies geometric invariants:
//! - Volume
//! - Surface area
//! - Axis-aligned bounding box (`min` / `max`)
//! - Center of mass
//! - Euler topological counts (`V / E / W / F / Sh / So`)
//! - B-Rep validity (`is_valid`)
//!
//! When Python `build123d` is available in `PATH` (`python3 -c "import build123d"`),
//! the harness runs in [`ParityMode::LivePython`] and compares Rust outputs live
//! against Python `build123d` within `<= 1e-5 mm`. Otherwise it runs in
//! [`ParityMode::GoldenAnalytic`] against embedded exact analytical / golden JSON
//! expectations so verification is deterministic and works offline.

pub mod scenes;

use std::fmt;
use std::process::Command;

use build123d::prelude::*;
use serde::{Deserialize, Serialize};

/// Embedded golden analytical reference dataset (`src/golden.json`).
pub const GOLDEN_JSON: &str = include_str!("golden.json");

/// Live Python differential comparison tolerance (mm).
pub const LIVE_PYTHON_TOL: f64 = 1e-5;

/// Execution mode of the differential parity harness.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ParityMode {
    /// Live side-by-side comparison against Python `build123d` (`<= 1e-5 mm`).
    LivePython,
    /// Deterministic offline comparison against embedded analytical golden JSON.
    GoldenAnalytic,
}

impl ParityMode {
    /// Short human-readable tag (`"live-python"` or `"golden-analytic"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LivePython => "live-python",
            Self::GoldenAnalytic => "golden-analytic",
        }
    }
}

impl fmt::Display for ParityMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Topological entity counts `(V, E, W, F, Sh, So)` for a B-Rep shape.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EulerCounts {
    pub vertices: usize,
    pub edges: usize,
    pub wires: usize,
    pub faces: usize,
    pub shells: usize,
    pub solids: usize,
}

impl fmt::Display for EulerCounts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}/{}/{}/{}/{}/{}",
            self.vertices, self.edges, self.wires, self.faces, self.shells, self.solids
        )
    }
}

/// Axis-aligned bounding box snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BBoxSnapshot {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

/// Extracted geometric invariant snapshot for a shape.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeometrySnapshot {
    pub volume: f64,
    pub area: f64,
    pub bbox: BBoxSnapshot,
    pub center_of_mass: [f64; 3],
    pub euler: EulerCounts,
    pub is_valid: bool,
}

/// Per-scene comparison tolerances and enabled checks.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneTolerance {
    pub scalar: f64,
    pub coord: f64,
    pub check_volume: bool,
    pub check_area: bool,
    pub check_bbox: bool,
    pub check_center: bool,
    pub check_euler: bool,
}

/// Golden expectation entry loaded from `golden.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GoldenExpectation {
    pub name: String,
    pub category: String,
    pub volume: f64,
    pub area: f64,
    pub bbox: BBoxSnapshot,
    pub center_of_mass: [f64; 3],
    pub euler: EulerCounts,
    pub tolerance: SceneTolerance,
}

/// Per-scene comparison result.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SceneResult {
    pub name: String,
    pub category: String,
    pub reference_source: String,
    pub passed: bool,
    pub max_delta: f64,
    pub note: String,
    pub actual: Option<GeometrySnapshot>,
    pub expected: Option<GeometrySnapshot>,
    pub errors: Vec<String>,
}

/// Full parity harness report across all canonical scenes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParityReport {
    pub mode: ParityMode,
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub scenes: Vec<SceneResult>,
}

impl ParityReport {
    /// Returns `true` when every scene passed.
    pub fn all_passed(&self) -> bool {
        self.failed == 0 && self.passed == self.total
    }
}

/// Probe whether `python3` can import `build123d` in the current environment.
pub fn is_python_build123d_available() -> bool {
    Command::new("python3")
        .args(["-c", "import build123d"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Auto-detect the harness execution mode (`LivePython` if available, else
/// `GoldenAnalytic`). Honors `B123D_PARITY_MODE=analytic|python`.
pub fn detect_parity_mode() -> ParityMode {
    if let Ok(val) = std::env::var("B123D_PARITY_MODE") {
        match val.to_ascii_lowercase().as_str() {
            "analytic" | "golden" | "golden-analytic" => return ParityMode::GoldenAnalytic,
            "python" | "live" | "live-python" => return ParityMode::LivePython,
            _ => {}
        }
    }
    if is_python_build123d_available() {
        ParityMode::LivePython
    } else {
        ParityMode::GoldenAnalytic
    }
}

/// Load embedded golden analytical expectations from [`GOLDEN_JSON`].
pub fn load_golden_expectations() -> std::result::Result<Vec<GoldenExpectation>, serde_json::Error>
{
    serde_json::from_str(GOLDEN_JSON)
}

/// Extract a full [`GeometrySnapshot`] from a Rust `build123d` [`Shape`].
pub fn extract_snapshot(shape: &Shape) -> Result<GeometrySnapshot> {
    let bb = shape.bounding_box()?;
    let min = bb.min();
    let max = bb.max();

    let com = shape
        .center_of_mass()
        .unwrap_or_else(|_| Vector::new(0.0, 0.0, 0.0));

    let euler = EulerCounts {
        vertices: shape.vertices().len(),
        edges: shape.edges().len(),
        wires: shape.wires().len(),
        faces: shape.faces().len(),
        shells: shape.shells().len(),
        solids: shape.solids().len(),
    };

    Ok(GeometrySnapshot {
        volume: shape.volume(),
        area: shape.area(),
        bbox: BBoxSnapshot {
            min: [min.x, min.y, min.z],
            max: [max.x, max.y, max.z],
        },
        center_of_mass: [com.x, com.y, com.z],
        euler,
        is_valid: shape.is_valid(),
    })
}

/// Run a Python `build123d` snippet via `python3` and parse its [`GeometrySnapshot`].
pub fn run_python_scene(script: &str) -> std::result::Result<GeometrySnapshot, String> {
    let driver = format!(
        r#"
import json
from build123d import *

{script}

bb = shape.bounding_box()
try:
    c = shape.center()
    com = [float(c.X), float(c.Y), float(c.Z)]
except Exception:
    com = [0.0, 0.0, 0.0]

payload = {{
    "volume": float(getattr(shape, "volume", 0.0) or 0.0),
    "area": float(getattr(shape, "area", 0.0) or 0.0),
    "bbox": {{
        "min": [float(bb.min.X), float(bb.min.Y), float(bb.min.Z)],
        "max": [float(bb.max.X), float(bb.max.Y), float(bb.max.Z)],
    }},
    "center_of_mass": com,
    "euler": {{
        "vertices": len(shape.vertices()),
        "edges": len(shape.edges()),
        "wires": len(shape.wires()),
        "faces": len(shape.faces()),
        "shells": len(shape.shells()),
        "solids": len(shape.solids()),
    }},
    "is_valid": bool(shape.is_valid),
}}
print(json.dumps(payload))
"#
    );

    let out = Command::new("python3")
        .args(["-c", &driver])
        .output()
        .map_err(|e| format!("failed to spawn python3: {e}"))?;

    if !out.status.success() {
        return Err(format!(
            "python3 exited with {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let last_line = stdout
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("");
    serde_json::from_str::<GeometrySnapshot>(last_line)
        .map_err(|e| format!("failed parsing python snapshot JSON ({e}): {last_line}"))
}

/// Compare two [`GeometrySnapshot`]s under `tol`, returning `(max_delta, errors)`.
pub fn compare_snapshots(
    actual: &GeometrySnapshot,
    expected: &GeometrySnapshot,
    tol: &SceneTolerance,
) -> (f64, Vec<String>) {
    let mut errors = Vec::new();
    let mut max_delta = 0.0_f64;

    if !actual.is_valid {
        errors.push("actual shape is not valid (is_valid == false)".to_owned());
    }

    if tol.check_volume {
        let d = (actual.volume - expected.volume).abs();
        max_delta = max_delta.max(d);
        if d > tol.scalar {
            errors.push(format!(
                "volume mismatch: actual={:.6}, expected={:.6}, diff={d:.3e} > {:.1e}",
                actual.volume, expected.volume, tol.scalar
            ));
        }
    }

    if tol.check_area {
        let d = (actual.area - expected.area).abs();
        max_delta = max_delta.max(d);
        if d > tol.scalar {
            errors.push(format!(
                "area mismatch: actual={:.6}, expected={:.6}, diff={d:.3e} > {:.1e}",
                actual.area, expected.area, tol.scalar
            ));
        }
    }

    if tol.check_bbox {
        for axis in 0..3 {
            let dmin = (actual.bbox.min[axis] - expected.bbox.min[axis]).abs();
            let dmax = (actual.bbox.max[axis] - expected.bbox.max[axis]).abs();
            max_delta = max_delta.max(dmin).max(dmax);
            if dmin > tol.coord || dmax > tol.coord {
                errors.push(format!(
                    "bbox[{axis}] mismatch: actual=[{:.5}, {:.5}], expected=[{:.5}, {:.5}] (tol={:.1e})",
                    actual.bbox.min[axis],
                    actual.bbox.max[axis],
                    expected.bbox.min[axis],
                    expected.bbox.max[axis],
                    tol.coord
                ));
            }
        }
    }

    if tol.check_center {
        for axis in 0..3 {
            let dc = (actual.center_of_mass[axis] - expected.center_of_mass[axis]).abs();
            max_delta = max_delta.max(dc);
            if dc > tol.coord {
                errors.push(format!(
                    "center_of_mass[{axis}] mismatch: actual={:.6}, expected={:.6}, diff={dc:.3e} > {:.1e}",
                    actual.center_of_mass[axis], expected.center_of_mass[axis], tol.coord
                ));
            }
        }
    }

    if tol.check_euler && actual.euler != expected.euler {
        errors.push(format!(
            "Euler (V/E/W/F/Sh/So) mismatch: actual={}, expected={}",
            actual.euler, expected.euler
        ));
    }

    (max_delta, errors)
}

/// Run all canonical CAD parity scenes under `mode`.
pub fn run_harness(mode: ParityMode) -> ParityReport {
    let expectations = load_golden_expectations().expect("embedded golden.json must parse");
    let mut results = Vec::with_capacity(scenes::SCENES.len());

    for def in scenes::SCENES {
        let Some(golden) = expectations.iter().find(|g| g.name == def.name) else {
            results.push(SceneResult {
                name: def.name.to_owned(),
                category: "unknown".to_owned(),
                reference_source: mode.as_str().to_owned(),
                passed: false,
                max_delta: f64::NAN,
                note: String::new(),
                actual: None,
                expected: None,
                errors: vec![format!(
                    "missing golden expectation for scene '{}'",
                    def.name
                )],
            });
            continue;
        };

        let built = match (def.build)() {
            Ok(b) => b,
            Err(err) => {
                results.push(SceneResult {
                    name: def.name.to_owned(),
                    category: golden.category.clone(),
                    reference_source: mode.as_str().to_owned(),
                    passed: false,
                    max_delta: f64::NAN,
                    note: String::new(),
                    actual: None,
                    expected: None,
                    errors: vec![format!("Rust scene build failed: {err}")],
                });
                continue;
            }
        };

        let actual = match extract_snapshot(&built.shape) {
            Ok(s) => s,
            Err(err) => {
                results.push(SceneResult {
                    name: def.name.to_owned(),
                    category: golden.category.clone(),
                    reference_source: mode.as_str().to_owned(),
                    passed: false,
                    max_delta: f64::NAN,
                    note: built.note,
                    actual: None,
                    expected: None,
                    errors: vec![format!("snapshot extraction failed: {err}")],
                });
                continue;
            }
        };

        let golden_snap = GeometrySnapshot {
            volume: golden.volume,
            area: golden.area,
            bbox: golden.bbox,
            center_of_mass: golden.center_of_mass,
            euler: golden.euler,
            is_valid: true,
        };

        let (reference_source, expected, tol) = match (mode, built.python_script) {
            (ParityMode::LivePython, Some(py_src)) => match run_python_scene(py_src) {
                Ok(py_snap) => (
                    "live-python".to_owned(),
                    py_snap,
                    SceneTolerance {
                        scalar: LIVE_PYTHON_TOL,
                        coord: LIVE_PYTHON_TOL,
                        ..golden.tolerance
                    },
                ),
                Err(py_err) => {
                    results.push(SceneResult {
                        name: def.name.to_owned(),
                        category: golden.category.clone(),
                        reference_source: "live-python".to_owned(),
                        passed: false,
                        max_delta: f64::NAN,
                        note: built.note,
                        actual: Some(actual),
                        expected: Some(golden_snap),
                        errors: vec![format!("live-python execution failed: {py_err}")],
                    });
                    continue;
                }
            },
            _ => ("golden-analytic".to_owned(), golden_snap, golden.tolerance),
        };

        let (max_delta, errors) = compare_snapshots(&actual, &expected, &tol);
        results.push(SceneResult {
            name: def.name.to_owned(),
            category: golden.category.clone(),
            reference_source,
            passed: errors.is_empty(),
            max_delta,
            note: built.note,
            actual: Some(actual),
            expected: Some(expected),
            errors,
        });
    }

    let total = results.len();
    let passed = results.iter().filter(|r| r.passed).count();
    let failed = total - passed;

    ParityReport {
        mode,
        total,
        passed,
        failed,
        scenes: results,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn golden_json_parses_and_matches_scene_registry() {
        let golden = load_golden_expectations().expect("golden.json parses");
        assert_eq!(golden.len(), scenes::SCENES.len());
        for def in scenes::SCENES {
            assert!(
                golden.iter().any(|g| g.name == def.name),
                "missing golden expectation for {}",
                def.name
            );
        }
    }

    #[test]
    fn all_canonical_parity_scenes_pass() {
        let mode = detect_parity_mode();
        let report = run_harness(mode);
        for scene in &report.scenes {
            assert!(
                scene.passed,
                "scene '{}' failed ({}): {:?}\nactual={:?}\nexpected={:?}",
                scene.name, scene.reference_source, scene.errors, scene.actual, scene.expected
            );
        }
        assert!(report.all_passed());
        assert_eq!(report.total, scenes::SCENES.len());
    }

    #[test]
    fn compare_snapshots_flags_volume_and_euler_mismatches() {
        let base = GeometrySnapshot {
            volume: 100.0,
            area: 60.0,
            bbox: BBoxSnapshot {
                min: [0.0, 0.0, 0.0],
                max: [10.0, 10.0, 1.0],
            },
            center_of_mass: [5.0, 5.0, 0.5],
            euler: EulerCounts {
                vertices: 8,
                edges: 12,
                wires: 6,
                faces: 6,
                shells: 1,
                solids: 1,
            },
            is_valid: true,
        };
        let mut drifted = base.clone();
        drifted.volume += 0.5;
        drifted.euler.faces = 7;

        let tol = SceneTolerance {
            scalar: 1e-5,
            coord: 1e-5,
            check_volume: true,
            check_area: true,
            check_bbox: true,
            check_center: true,
            check_euler: true,
        };
        let (delta, errs) = compare_snapshots(&drifted, &base, &tol);
        assert!((delta - 0.5).abs() < 1e-12);
        assert_eq!(errs.len(), 2);
    }
}
