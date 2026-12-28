//! Unified error and result types for `build123d-rs`.
//!
//! `B123dError` maps both OpenCASCADE (`Standard_Failure` / `StdFail_NotDone`
//! surfaced across the FFI boundary via `cxx::Exception`) and upstream Python
//! `build123d` exception patterns (`DraftAngleError`, `NotAllLocationLikeError`,
//! `ValueError`, `TypeError`, `RuntimeError`, `NotImplementedError`, and I/O or
//! serialization errors) into a single, structured, `Send + Sync + 'static` Rust
//! error enum.
//!
//! To preserve the acyclic crate boundary of `b123d-core` (which must not depend
//! on `b123d-topology`), error variants carry descriptive messages rather than
//! topological `Shape` handles.

use std::collections::BTreeSet;
use std::fmt;

use thiserror::Error;

/// Convenience result alias used throughout `build123d-rs`.
pub type Result<T> = std::result::Result<T, B123dError>;

/// Primary error type for all `build123d-rs` crates.
#[derive(Debug, Error)]
pub enum B123dError {
    /// OpenCASCADE kernel or C++/Rust FFI (`cxx::Exception` / `Standard_Failure`) error.
    #[error("OCCT error: {0}")]
    Occt(String),

    /// Caller supplied an invalid argument value, dimension, or out-of-range index.
    ///
    /// Corresponds to upstream `ValueError`, `TypeError`, and `IndexError` checks.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Geometric construction or invariant failed (e.g., zero-length normal,
    /// collinear points for a plane, degenerate curve or surface).
    #[error("invalid geometry: {0}")]
    InvalidGeometry(String),

    /// Operation encountered a null or empty underlying `TopoDS_Shape`.
    #[error("null shape")]
    NullShape,

    /// Shape kind or topological cardinality did not match what an operation required.
    #[error("topology mismatch: expected {expected}, found {found}")]
    TopologyMismatch {
        /// Expected topological shape kind or requirement (e.g. `"Solid"`, `"single Face"`).
        expected: &'static str,
        /// Actual shape kind or description encountered.
        found: String,
    },

    /// Solid draft-angle operation failed.
    ///
    /// Corresponds to upstream `DraftAngleError` (`topology/three_d.py` and
    /// `operations_part.py`).
    #[error("draft angle failed: {0}")]
    DraftAngle(String),

    /// One or more items could not be interpreted as a `Location` or `Plane`.
    ///
    /// Corresponds to upstream `NotAllLocationLikeError` (`geometry.py`).
    #[error("not all items are location-like: {0}")]
    NotAllLocationLike(String),

    /// Boolean operation (`fuse`, `cut`, `intersect`, `split`) failed.
    #[error("boolean operation failed: {0}")]
    BooleanFailure(String),

    /// Fillet or chamfer operation failed.
    #[error("fillet/chamfer operation failed: {0}")]
    FilletFailure(String),

    /// 2D/3D offset, hollow/shell, thicken, or UV surface offset operation failed.
    ///
    /// Covers upstream `BRepOffsetAPI` failures as well as `uv_offset._NoRoom`.
    #[error("offset operation failed: {0}")]
    OffsetFailure(String),

    /// Sweep, loft, pipe, extrude, or revolve operation failed.
    #[error("sweep operation failed: {0}")]
    SweepFailure(String),

    /// Sheet-metal unfold, bend, flange, jog, hem, or miter operation failed.
    #[error("unfold/sheet-metal operation failed: {0}")]
    UnfoldFailure(String),

    /// Builder context, active scope, pending geometry, or mode state error.
    ///
    /// Corresponds to upstream `Builder` / `BuildPart` / `BuildSketch` /
    /// `BuildLine` / `BuildSheet` state checks in `build_common.py`.
    #[error("builder state error: {0}")]
    BuilderState(String),

    /// Requested import, export, or binary/text format or version is unsupported.
    #[error("unsupported format: {0}")]
    UnsupportedFormat(String),

    /// Underlying filesystem or stream I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization error.
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    /// Value, unit, color, matrix, or representation conversion failed.
    #[error("conversion error: {0}")]
    Conversion(String),

    /// Operation or method is intentionally unimplemented or not applicable.
    ///
    /// Corresponds to upstream `NotImplementedError` (e.g., `BuildLine::faces()`).
    #[error("not implemented: {0}")]
    NotImplemented(&'static str),
}

// Note: Once `b123d-occt-sys` re-exports `cxx` (e.g. `pub use cxx;`), a direct
// `impl From<b123d_occt_sys::cxx::Exception> for B123dError` can delegate to
// `B123dError::occt(err)`. Until then, callers can use `.map_err(B123dError::occt)`.

impl B123dError {
    /// Construct a [`B123dError::Occt`] from any displayable OCCT / `cxx::Exception` error.
    #[inline]
    pub fn occt(err: impl fmt::Display) -> Self {
        Self::Occt(err.to_string())
    }

    /// Construct a [`B123dError::InvalidArgument`] from a message.
    #[inline]
    pub fn invalid_argument(msg: impl Into<String>) -> Self {
        Self::InvalidArgument(msg.into())
    }

    /// Construct a [`B123dError::InvalidGeometry`] from a message.
    #[inline]
    pub fn invalid_geometry(msg: impl Into<String>) -> Self {
        Self::InvalidGeometry(msg.into())
    }

    /// Construct a [`B123dError::TopologyMismatch`] error.
    #[inline]
    pub fn topology_mismatch(expected: &'static str, found: impl Into<String>) -> Self {
        Self::TopologyMismatch {
            expected,
            found: found.into(),
        }
    }

    /// Construct a [`B123dError::DraftAngle`] from a message.
    #[inline]
    pub fn draft_angle(msg: impl Into<String>) -> Self {
        Self::DraftAngle(msg.into())
    }

    /// Construct a [`B123dError::NotAllLocationLike`] from a message.
    #[inline]
    pub fn not_all_location_like(msg: impl Into<String>) -> Self {
        Self::NotAllLocationLike(msg.into())
    }

    /// Construct a [`B123dError::NotAllLocationLike`] by deduplicating and sorting
    /// invalid type names, matching upstream `NotAllLocationLikeError`.
    pub fn not_all_location_like_types<I, S>(wrong_types: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let unique_sorted: BTreeSet<String> = wrong_types
            .into_iter()
            .map(|s| s.as_ref().to_owned())
            .collect();
        let joined = unique_sorted.into_iter().collect::<Vec<_>>().join(", ");
        Self::NotAllLocationLike(joined)
    }

    /// Construct a [`B123dError::BooleanFailure`] from a message.
    #[inline]
    pub fn boolean_failure(msg: impl Into<String>) -> Self {
        Self::BooleanFailure(msg.into())
    }

    /// Construct a [`B123dError::FilletFailure`] from a message.
    #[inline]
    pub fn fillet_failure(msg: impl Into<String>) -> Self {
        Self::FilletFailure(msg.into())
    }

    /// Construct a [`B123dError::OffsetFailure`] from a message.
    #[inline]
    pub fn offset_failure(msg: impl Into<String>) -> Self {
        Self::OffsetFailure(msg.into())
    }

    /// Construct a [`B123dError::SweepFailure`] from a message.
    #[inline]
    pub fn sweep_failure(msg: impl Into<String>) -> Self {
        Self::SweepFailure(msg.into())
    }

    /// Construct a [`B123dError::UnfoldFailure`] from a message.
    #[inline]
    pub fn unfold_failure(msg: impl Into<String>) -> Self {
        Self::UnfoldFailure(msg.into())
    }

    /// Construct a [`B123dError::BuilderState`] from a message.
    #[inline]
    pub fn builder_state(msg: impl Into<String>) -> Self {
        Self::BuilderState(msg.into())
    }

    /// Construct a [`B123dError::UnsupportedFormat`] from a message.
    #[inline]
    pub fn unsupported_format(msg: impl Into<String>) -> Self {
        Self::UnsupportedFormat(msg.into())
    }

    /// Construct a [`B123dError::Conversion`] from a message.
    #[inline]
    pub fn conversion(msg: impl Into<String>) -> Self {
        Self::Conversion(msg.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_error_bounds<T: std::error::Error + Send + Sync + 'static>() {}

    #[test]
    fn error_is_send_sync_static() {
        assert_error_bounds::<B123dError>();
    }

    #[test]
    fn display_formatting() {
        assert_eq!(
            B123dError::occt("StdFail_NotDone").to_string(),
            "OCCT error: StdFail_NotDone"
        );
        assert_eq!(B123dError::NullShape.to_string(), "null shape");
        assert_eq!(
            B123dError::topology_mismatch("Solid", "Face").to_string(),
            "topology mismatch: expected Solid, found Face"
        );
        assert_eq!(
            B123dError::DraftAngle("could not add face".into()).to_string(),
            "draft angle failed: could not add face"
        );
        assert_eq!(
            B123dError::not_all_location_like_types(["Vector", "int", "Vector"]).to_string(),
            "not all items are location-like: Vector, int"
        );
        assert_eq!(
            B123dError::NotImplemented("BuildLine::faces").to_string(),
            "not implemented: BuildLine::faces"
        );
    }

    #[test]
    fn from_conversions() {
        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "missing.step");
        let err: B123dError = io_err.into();
        assert!(matches!(err, B123dError::Io(_)));
        assert!(err.to_string().contains("missing.step"));

        let json_err = serde_json::from_str::<serde_json::Value>("{bad json").unwrap_err();
        let err: B123dError = json_err.into();
        assert!(matches!(err, B123dError::Serialization(_)));
    }
}
