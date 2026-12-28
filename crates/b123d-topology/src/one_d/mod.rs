//! 1-dimensional B-Rep topology (`Mixin1D`, `Edge`, `Wire`) and shared curve
//! evaluation, moving-frame, and hidden-line-removal helper types.
//!
//! This module ports upstream `build123d/topology/one_d.py`, decomposing it
//! cleanly into focused submodules:
//!
//! - [`mixin_1d`]: [`Mixin1D`] trait, default `Edge`/`Wire` implementations,
//!   and HLR viewport projection helpers ([`project_to_viewport`],
//!   [`drawing_view`]).
//! - Future Wave 2A-1 / 2B submodules (`curve_math`, `edge`, `edge_factories`,
//!   `wire`, `wire_factories`, `wire_fillet`) will be enabled below as they
//!   land.

use b123d_core::constants::TOLERANCE;
use b123d_core::geometry::{Location, Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::hlr_extrema::ffi::HlrCamera;

pub mod curve_math;
pub mod edge;
pub mod edge_factories;
pub mod mixin_1d;
pub mod wire;
pub mod wire_factories;
pub mod wire_fillet;

pub use mixin_1d::{drawing_view, project_to_viewport, Mixin1D};

/// Threshold below which curvature is treated as zero (infinite radius).
pub(crate) const ZERO_CURVATURE_EPS: f64 = 1e-12;

// ---------------------------------------------------------------------------
// Shared 1D curve-geometry helper structs
// ---------------------------------------------------------------------------

/// Orthonormal Frenet–Serret (or rotation-minimizing) moving frame attached to
/// a point on a 1D curve or wire.
///
/// The basis `(tangent, normal, binormal)` is right-handed:
/// `tangent × normal = binormal`.
///
/// When mapped to a `build123d` [`Location`] or [`Plane`] (matching upstream
/// `Mixin1D.location_at`), the curve's `tangent` forms local `+Z`, `normal`
/// forms local `+X`, and `binormal` forms local `+Y`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrenetFrame {
    /// 3D point on the curve where this frame is attached.
    pub origin: Vector,
    /// Unit tangent vector `T` along the traversal direction of the curve.
    pub tangent: Vector,
    /// Unit principal normal vector `N` (orthogonal to `T`, pointing toward
    /// the center of curvature where curvature is non-zero).
    pub normal: Vector,
    /// Unit binormal vector `B = T × N`.
    pub binormal: Vector,
    /// Unsigned scalar curvature `κ >= 0.0` at `origin` (`0.0` for straight segments).
    pub curvature: f64,
}

impl FrenetFrame {
    /// Construct a [`FrenetFrame`] from its basis components.
    #[inline]
    pub const fn new(
        origin: Vector,
        tangent: Vector,
        normal: Vector,
        binormal: Vector,
        curvature: f64,
    ) -> Self {
        Self {
            origin,
            tangent,
            normal,
            binormal,
            curvature,
        }
    }

    /// Radius of curvature `1 / κ`, or [`f64::INFINITY`] when `κ` is zero.
    #[inline]
    pub fn radius_of_curvature(&self) -> f64 {
        if self.curvature.is_finite() && self.curvature > ZERO_CURVATURE_EPS {
            1.0 / self.curvature
        } else {
            f64::INFINITY
        }
    }

    /// Convert this frame into a right-handed [`Plane`] whose local Z axis is
    /// `tangent`, local X axis is `normal`, and local Y axis is `binormal`.
    #[inline]
    pub fn to_plane(&self) -> Result<Plane> {
        Plane::new(self.origin, Some(self.normal), self.tangent)
    }

    /// Convert this frame into a rigid [`Location`] matching upstream
    /// `Mixin1D.location_at` (`z_axis = tangent`, `x_axis = normal`,
    /// `y_axis = binormal`).
    #[inline]
    pub fn to_location(&self) -> Result<Location> {
        Ok(Location::from_plane(self.to_plane()?))
    }
}

/// Complete differential sample evaluated at a point along an [`crate::Edge`]
/// or [`crate::Wire`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurveSample {
    /// Normalized arc-length fraction in `[0.0, 1.0]` along the 1D shape.
    pub fraction: f64,
    /// Native OCCT curve parameter on the underlying edge (or cumulative arc
    /// length for a composite wire).
    pub parameter: f64,
    /// Evaluated 3D position on the curve.
    pub point: Vector,
    /// Unit tangent vector along the traversal direction.
    pub tangent: Vector,
    /// Unit principal normal vector (or deterministic perpendicular on straight
    /// segments).
    pub normal: Vector,
    /// Unit binormal vector (`tangent × normal`).
    pub binormal: Vector,
    /// Unsigned scalar curvature `κ >= 0.0`.
    pub curvature: f64,
}

impl CurveSample {
    /// Extract the [`FrenetFrame`] at this sample point.
    #[inline]
    pub const fn frenet_frame(&self) -> FrenetFrame {
        FrenetFrame {
            origin: self.point,
            tangent: self.tangent,
            normal: self.normal,
            binormal: self.binormal,
            curvature: self.curvature,
        }
    }

    /// Radius of curvature `1 / κ`, or [`f64::INFINITY`] when `κ` is zero.
    #[inline]
    pub fn radius_of_curvature(&self) -> f64 {
        self.frenet_frame().radius_of_curvature()
    }

    /// Convert this sample's moving frame into a [`Location`].
    #[inline]
    pub fn location(&self) -> Result<Location> {
        self.frenet_frame().to_location()
    }
}

/// Camera and extraction options for hidden-line-removal (HLR) drawing
/// projection ([`drawing_view`]).
///
/// Mirrors the arguments of upstream `Mixin1D.drawing_view` and
/// `Shape.project_to_viewport`, plus OCCT `HLRBRep_Algo` extraction knobs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectionOptions {
    /// World-space position of the camera / viewpoint.
    pub viewpoint: Vector,
    /// World-space up direction defining the projected drawing's `+Y` axis.
    /// Defaults to `+Z` `(0, 0, 1)`.
    pub up: Vector,
    /// Optional target point the view is centered on. When `None`, defaults to
    /// the projected shape's center.
    pub look_at: Option<Vector>,
    /// Optional focal length for perspective projection. `None` (or `<= 0.0`)
    /// selects orthographic projection.
    pub focus: Option<f64>,
    /// Number of isoparametric curves per face (`0` disables iso-lines).
    pub nb_iso: i32,
    /// Whether OCCT should call `BRepLib::BuildCurves3d` on extracted 2D edges.
    pub build_3d_curves: bool,
    /// Tolerance for `BRepLib::BuildCurves3d` (`<= 0.0` defaults to [`TOLERANCE`]).
    pub curve_3d_tol: f64,
    /// Minimum projected edge length retained (drops near-zero-length specks,
    /// matching upstream `#1639`).
    pub min_edge_length: f64,
}

impl Default for ProjectionOptions {
    #[inline]
    fn default() -> Self {
        Self {
            viewpoint: Vector::new(0.0, 0.0, 100.0),
            up: Vector::Y,
            look_at: None,
            focus: None,
            nb_iso: 0,
            build_3d_curves: true,
            curve_3d_tol: TOLERANCE,
            min_edge_length: TOLERANCE,
        }
    }
}

impl ProjectionOptions {
    /// Construct orthographic projection options from `viewpoint` with upstream
    /// default `up = (0, 0, 1)` and `look_at = None`.
    #[inline]
    pub fn new(viewpoint: impl VectorLike) -> Self {
        Self {
            viewpoint: viewpoint.to_vector(),
            up: Vector::Z,
            look_at: None,
            focus: None,
            nb_iso: 0,
            build_3d_curves: true,
            curve_3d_tol: TOLERANCE,
            min_edge_length: TOLERANCE,
        }
    }

    /// Override the view up direction.
    #[inline]
    pub fn with_up(mut self, up: impl VectorLike) -> Self {
        self.up = up.to_vector();
        self
    }

    /// Override the target `look_at` point.
    #[inline]
    pub fn with_look_at(mut self, look_at: impl VectorLike) -> Self {
        self.look_at = Some(look_at.to_vector());
        self
    }

    /// Enable perspective projection with the given positive focal length.
    #[inline]
    pub fn with_focus(mut self, focus: f64) -> Self {
        self.focus = Some(focus);
        self
    }

    /// Set the number of isoparametric curves to extract per face.
    #[inline]
    pub fn with_nb_iso(mut self, nb_iso: i32) -> Self {
        self.nb_iso = nb_iso.max(0);
        self
    }

    /// Control whether `BRepLib::BuildCurves3d` is run on extracted edges.
    #[inline]
    pub fn with_build_3d_curves(mut self, build_3d_curves: bool) -> Self {
        self.build_3d_curves = build_3d_curves;
        self
    }

    /// Set the tolerance passed to `BRepLib::BuildCurves3d`.
    #[inline]
    pub fn with_curve_3d_tol(mut self, curve_3d_tol: f64) -> Self {
        self.curve_3d_tol = curve_3d_tol;
        self
    }

    /// Set the minimum projected edge length kept in the drawing output.
    #[inline]
    pub fn with_min_edge_length(mut self, min_edge_length: f64) -> Self {
        self.min_edge_length = min_edge_length.max(0.0);
        self
    }

    /// Build an OCCT [`HlrCamera`] using `default_look_at` whenever
    /// `self.look_at` is `None`.
    pub fn to_hlr_camera(&self, default_look_at: Vector) -> Result<HlrCamera> {
        let target = self.look_at.unwrap_or(default_look_at);
        let view_vec = self.viewpoint - target;
        let dir = view_vec.try_normalized().map_err(|_| {
            B123dError::invalid_geometry("projection viewpoint and look_at point must be distinct")
        })?;
        let up = self.up.try_normalized().map_err(|_| {
            B123dError::invalid_geometry("projection up vector must have non-zero length")
        })?;
        // Right-handed camera basis: x_dir = up × dir, y_dir = dir × x_dir (aligned with up).
        let x_dir = up.cross(dir).try_normalized().map_err(|_| {
            B123dError::invalid_geometry(
                "projection up vector must not be parallel to view direction",
            )
        })?;

        let focus = match self.focus {
            Some(f) if !f.is_finite() => {
                return Err(B123dError::invalid_argument(
                    "projection focus must be finite",
                ));
            }
            Some(f) if f > 0.0 => f,
            _ => 0.0,
        };

        Ok(HlrCamera {
            origin: self.viewpoint.to_array(),
            dir: dir.to_array(),
            x_dir: x_dir.to_array(),
            focus,
            nb_iso: self.nb_iso.max(0),
            build_3d_curves: self.build_3d_curves,
            curve_3d_tol: if self.curve_3d_tol > 0.0 {
                self.curve_3d_tol
            } else {
                TOLERANCE
            },
        })
    }
}
