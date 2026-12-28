//! Shared integration test helpers for the `build123d` Rust test suite.
//!
//! Designed for reuse across all integration tests (`crates/build123d/tests/*.rs`)
//! via `mod common;`.

#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use build123d::prelude::*;

/// Default geometric comparison tolerance (mm).
pub const DEFAULT_TOL: f64 = 1e-5;

/// Loose tolerance for complex boolean / tessellated assertions.
pub const LOOSE_TOL: f64 = 1e-3;

/// Topological entity counts `(V, E, W, F, Sh, So)` of a B-Rep [`Shape`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EulerCounts {
    pub vertices: usize,
    pub edges: usize,
    pub wires: usize,
    pub faces: usize,
    pub shells: usize,
    pub solids: usize,
}

impl EulerCounts {
    /// Return counts as a `(V, E, W, F, Sh, So)` tuple.
    pub const fn as_tuple(self) -> (usize, usize, usize, usize, usize, usize) {
        (
            self.vertices,
            self.edges,
            self.wires,
            self.faces,
            self.shells,
            self.solids,
        )
    }

    /// Euler characteristic `V - E + F` for a single genus-0 closed polyhedral surface.
    pub const fn euler_characteristic(self) -> isize {
        self.vertices as isize - self.edges as isize + self.faces as isize
    }
}

/// Extract the `(V, E, W, F, Sh, So)` topological counts of `shape`.
pub fn euler_counts(shape: &Shape) -> EulerCounts {
    EulerCounts {
        vertices: shape.vertices().len(),
        edges: shape.edges().len(),
        wires: shape.wires().len(),
        faces: shape.faces().len(),
        shells: shape.shells().len(),
        solids: shape.solids().len(),
    }
}

/// Assert `|actual - expected| <= tol` with a diagnostic message.
#[track_caller]
pub fn assert_close(actual: f64, expected: f64, tol: f64) {
    assert!(
        actual.is_finite() && expected.is_finite(),
        "non-finite comparison: actual={actual}, expected={expected}"
    );
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "expected {expected} ± {tol}, got {actual} (diff={diff:.3e})"
    );
}

/// Assert `|actual - expected| <= tol` with a custom context label.
#[track_caller]
pub fn assert_close_msg(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        actual.is_finite() && expected.is_finite(),
        "{label}: non-finite comparison: actual={actual}, expected={expected}"
    );
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: expected {expected} ± {tol}, got {actual} (diff={diff:.3e})"
    );
}

/// Assert floating-point equality to `places` decimal places (mirrors Python
/// `unittest.TestCase.assertAlmostEqual(..., places)`).
#[track_caller]
pub fn assert_places(actual: f64, expected: f64, places: i32) {
    let tol = 0.5 * 10_f64.powi(-places);
    assert_close(actual, expected, tol);
}

/// Assert two 3D vectors agree component-wise within `tol`.
#[track_caller]
pub fn assert_vec_close(actual: impl VectorLike, expected: impl VectorLike, tol: f64) {
    let a = actual.to_vector();
    let e = expected.to_vector();
    let dx = (a.x - e.x).abs();
    let dy = (a.y - e.y).abs();
    let dz = (a.z - e.z).abs();
    assert!(
        dx <= tol && dy <= tol && dz <= tol,
        "vector mismatch: actual=({}, {}, {}), expected=({}, {}, {}), tol={tol} (delta=({dx:.3e}, {dy:.3e}, {dz:.3e}))",
        a.x,
        a.y,
        a.z,
        e.x,
        e.y,
        e.z
    );
}

/// Assert that `actual`'s `min` and `max` corners match `expected_min` and
/// `expected_max` component-wise within `tol`.
#[track_caller]
pub fn assert_bbox_close(
    actual: &BoundBox,
    expected_min: impl VectorLike,
    expected_max: impl VectorLike,
    tol: f64,
) {
    let emin = expected_min.to_vector();
    let emax = expected_max.to_vector();
    let amin = actual.min();
    let amax = actual.max();
    assert!(
        (amin.x - emin.x).abs() <= tol
            && (amin.y - emin.y).abs() <= tol
            && (amin.z - emin.z).abs() <= tol
            && (amax.x - emax.x).abs() <= tol
            && (amax.y - emax.y).abs() <= tol
            && (amax.z - emax.z).abs() <= tol,
        "bbox mismatch:\n  actual:   min=({}, {}, {}), max=({}, {}, {})\n  expected: min=({}, {}, {}), max=({}, {}, {})\n  tol={tol}",
        amin.x,
        amin.y,
        amin.z,
        amax.x,
        amax.y,
        amax.z,
        emin.x,
        emin.y,
        emin.z,
        emax.x,
        emax.y,
        emax.z,
    );
}

/// Assert that `actual.size()` matches `expected_size` component-wise within `tol`.
#[track_caller]
pub fn assert_bbox_size_close(actual: &BoundBox, expected_size: impl VectorLike, tol: f64) {
    assert_vec_close(actual.size(), expected_size, tol);
}

/// Assert that `shape` has exact `(V, E, W, F, Sh, So)` counts.
#[track_caller]
pub fn assert_euler(shape: &Shape, expected: (usize, usize, usize, usize, usize, usize)) {
    let got = euler_counts(shape);
    assert_eq!(
        got.as_tuple(),
        expected,
        "Euler (V,E,W,F,Sh,So) mismatch: got {:?}, expected {:?}",
        got.as_tuple(),
        expected
    );
}

/// Assert that `shape` is non-null and geometrically valid (`shape.is_valid()`).
#[track_caller]
pub fn assert_valid(shape: &Shape) {
    assert!(!shape.is_null(), "expected non-null shape");
    assert!(shape.is_valid(), "expected valid B-Rep shape");
}

/// Assert that `shape.volume()` matches `expected` within `tol`.
#[track_caller]
pub fn assert_volume_close(shape: &Shape, expected: f64, tol: f64) {
    assert_close_msg(shape.volume(), expected, tol, "volume");
}

/// Assert that `shape.area()` matches `expected` within `tol`.
#[track_caller]
pub fn assert_area_close(shape: &Shape, expected: f64, tol: f64) {
    assert_close_msg(shape.area(), expected, tol, "area");
}

/// RAII temporary directory automatically deleted on drop.
pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    /// Borrow the directory path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Join a relative path inside this temporary directory.
    pub fn join(&self, rel: impl AsRef<Path>) -> PathBuf {
        self.path.join(rel)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Create a unique RAII temporary directory under `std::env::temp_dir()`.
pub fn tmp_dir(prefix: &str) -> TempDir {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("b123d_test_{prefix}_{pid}_{seq}"));
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    TempDir { path: dir }
}
