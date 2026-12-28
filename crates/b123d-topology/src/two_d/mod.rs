//! Two-dimensional B-Rep topology (`Face`, `Shell`, and [`Mixin2D`]) for `build123d-rs`.
//!
//! Mirrors upstream `build123d/topology/two_d.py`, decomposing surface mixins,
//! face methods/factories, Gordon curve-network interpolation, and shell
//! operations into focused submodules while sharing lightweight surface
//! evaluation types ([`SurfaceSample`], [`UvBounds`], [`FaceNormalOptions`]).

pub mod face;
pub mod face_factories;
#[allow(
    clippy::cloned_ref_to_slice_refs,
    clippy::needless_range_loop,
    clippy::type_complexity
)]
pub mod gordon;
pub mod mixin_2d;
pub mod shell;

pub use mixin_2d::Mixin2D;

use b123d_core::constants::TOLERANCE;
use b123d_core::geometry::{Location, Plane, Vector};
use b123d_core::{B123dError, Result};

/// Threshold above which an OCCT surface parameter bound is treated as infinite
/// (`Precision::Infinite()` is `2.0e100`).
pub(crate) const OCCT_INFINITE_BOUND: f64 = 1.0e90;

/// Parametric `(U, V)` domain bounds of a trimmed 2D surface or shell.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UvBounds {
    /// Minimum `U` parameter.
    pub u_min: f64,
    /// Maximum `U` parameter.
    pub u_max: f64,
    /// Minimum `V` parameter.
    pub v_min: f64,
    /// Maximum `V` parameter.
    pub v_max: f64,
}

impl UvBounds {
    /// Construct [`UvBounds`] from explicit `(u_min, u_max, v_min, v_max)` bounds.
    #[inline]
    pub const fn new(u_min: f64, u_max: f64, v_min: f64, v_max: f64) -> Self {
        Self {
            u_min,
            u_max,
            v_min,
            v_max,
        }
    }

    /// Construct [`UvBounds`] from OCCT's `[u1, u2, v1, v2]` array layout.
    #[inline]
    pub const fn from_array([u_min, u_max, v_min, v_max]: [f64; 4]) -> Self {
        Self {
            u_min,
            u_max,
            v_min,
            v_max,
        }
    }

    /// Convert to OCCT's `[u_min, u_max, v_min, v_max]` array layout.
    #[inline]
    pub const fn to_array(self) -> [f64; 4] {
        [self.u_min, self.u_max, self.v_min, self.v_max]
    }

    /// Convert to `(u_min, u_max, v_min, v_max)`.
    #[inline]
    pub const fn to_tuple(self) -> (f64, f64, f64, f64) {
        (self.u_min, self.u_max, self.v_min, self.v_max)
    }

    /// Parametric extent in `U` (`u_max - u_min`).
    #[inline]
    pub fn u_span(self) -> f64 {
        self.u_max - self.u_min
    }

    /// Parametric extent in `V` (`v_max - v_min`).
    #[inline]
    pub fn v_span(self) -> f64 {
        self.v_max - self.v_min
    }

    /// Midpoint in `U`.
    #[inline]
    pub fn u_mid(self) -> f64 {
        0.5 * (self.u_min + self.u_max)
    }

    /// Midpoint in `V`.
    #[inline]
    pub fn v_mid(self) -> f64 {
        0.5 * (self.v_min + self.v_max)
    }

    /// Area of the parametric UV bounding rectangle (`u_span * v_span`).
    #[inline]
    pub fn area(self) -> f64 {
        (self.u_span() * self.v_span()).abs()
    }

    /// Returns `true` if all four bounds are finite and below OCCT's infinite
    /// sentinel (`Precision::Infinite()`).
    #[inline]
    pub fn is_finite(self) -> bool {
        [self.u_min, self.u_max, self.v_min, self.v_max]
            .into_iter()
            .all(|v| v.is_finite() && v.abs() < OCCT_INFINITE_BOUND)
    }

    /// Returns `true` if the bounds are non-finite or collapsed along either
    /// parameter axis within [`TOLERANCE`].
    #[inline]
    pub fn is_degenerate(self) -> bool {
        !self.is_finite() || self.u_span().abs() <= TOLERANCE || self.v_span().abs() <= TOLERANCE
    }

    /// Map normalized `(u_norm, v_norm)` fractions in `[0.0, 1.0]` to raw
    /// surface `(u, v)` coordinates.
    #[inline]
    pub fn denormalize(self, u_norm: f64, v_norm: f64) -> (f64, f64) {
        (
            self.u_min + u_norm * self.u_span(),
            self.v_min + v_norm * self.v_span(),
        )
    }

    /// Map raw surface `(u, v)` coordinates into normalized `[0.0, 1.0]`
    /// fractions of this domain.
    pub fn normalize(self, u: f64, v: f64) -> Result<(f64, f64)> {
        let u_span = self.u_span();
        let v_span = self.v_span();
        if !self.is_finite() || u_span.abs() <= TOLERANCE || v_span.abs() <= TOLERANCE {
            return Err(B123dError::invalid_geometry(
                "cannot normalize UV coordinates against degenerate UV bounds",
            ));
        }
        Ok(((u - self.u_min) / u_span, (v - self.v_min) / v_span))
    }

    /// Clamp raw `(u, v)` coordinates to `[u_min, u_max] × [v_min, v_max]`.
    #[inline]
    pub fn clamp(self, u: f64, v: f64) -> (f64, f64) {
        (
            u.clamp(self.u_min, self.u_max),
            v.clamp(self.v_min, self.v_max),
        )
    }

    /// Returns `true` if raw `(u, v)` lies within this UV rectangle expanded by `tol`.
    #[inline]
    pub fn contains(self, u: f64, v: f64, tol: f64) -> bool {
        let pad = tol.max(0.0);
        u >= self.u_min - pad
            && u <= self.u_max + pad
            && v >= self.v_min - pad
            && v <= self.v_max + pad
    }

    /// Expand these bounds in place to include `(u, v)`.
    #[inline]
    pub fn expand(&mut self, u: f64, v: f64) {
        if u.is_finite() && u.abs() < OCCT_INFINITE_BOUND {
            self.u_min = self.u_min.min(u);
            self.u_max = self.u_max.max(u);
        }
        if v.is_finite() && v.abs() < OCCT_INFINITE_BOUND {
            self.v_min = self.v_min.min(v);
            self.v_max = self.v_max.max(v);
        }
    }

    /// Return the smallest [`UvBounds`] enclosing both `self` and `other`.
    #[inline]
    pub fn union(self, other: Self) -> Self {
        Self {
            u_min: self.u_min.min(other.u_min),
            u_max: self.u_max.max(other.u_max),
            v_min: self.v_min.min(other.v_min),
            v_max: self.v_max.max(other.v_max),
        }
    }
}

/// Point, unit outward normal, and parametric `(u, v)` coordinates evaluated on
/// a 2D surface (`Face` or `Shell`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SurfaceSample {
    /// Evaluated 3D point on the surface.
    pub point: Vector,
    /// Unit surface normal at [`Self::point`].
    pub normal: Vector,
    /// Raw surface `U` parameter corresponding to [`Self::point`].
    pub u: f64,
    /// Raw surface `V` parameter corresponding to [`Self::point`].
    pub v: f64,
}

impl SurfaceSample {
    /// Construct a new [`SurfaceSample`].
    #[inline]
    pub const fn new(point: Vector, normal: Vector, u: f64, v: f64) -> Self {
        Self {
            point,
            normal,
            u,
            v,
        }
    }

    /// Construct a right-handed tangent [`Plane`] at [`Self::point`] with
    /// `z_dir = self.normal`.
    #[inline]
    pub fn plane(self) -> Result<Plane> {
        Plane::from_normal(self.point, self.normal)
    }

    /// Construct a rigid [`Location`] at [`Self::point`] aligned with [`Self::normal`].
    #[inline]
    pub fn location(self) -> Result<Location> {
        Ok(Location::from_plane(self.plane()?))
    }

    /// Return a copy of this sample with its normal vector negated.
    #[inline]
    pub fn flipped(self) -> Self {
        Self {
            point: self.point,
            normal: -self.normal,
            u: self.u,
            v: self.v,
        }
    }
}

/// Options controlling surface normal evaluation on a [`crate::Face`] or [`crate::Shell`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceNormalOptions {
    /// Flip the raw `Geom_Surface` normal when the topological face has
    /// `ShapeOrientation::Reversed` (default: `true`, matching OCCT
    /// `BRepGProp_Face::Normal` and upstream `Face.normal_at`).
    pub respect_orientation: bool,
    /// Interpret `(u, v)` arguments as normalized `[0.0, 1.0]` fractions of
    /// [`UvBounds`] when `true`, or pass raw surface `(u, v)` parameters
    /// directly when `false` (default: `true`).
    pub normalized_uv: bool,
    /// Geometric tolerance used for degeneracy checks and projection fallback
    /// (default: [`TOLERANCE`]).
    pub tolerance: f64,
}

impl FaceNormalOptions {
    /// Construct default [`FaceNormalOptions`] (`respect_orientation = true`,
    /// `normalized_uv = true`, `tolerance = TOLERANCE`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            respect_orientation: true,
            normalized_uv: true,
            tolerance: TOLERANCE,
        }
    }

    /// Interpret `(u, v)` as raw surface parameters rather than normalized
    /// `[0.0, 1.0]` fractions.
    #[inline]
    pub const fn raw_uv(mut self) -> Self {
        self.normalized_uv = false;
        self
    }

    /// Ignore the topological `TopAbs_Orientation` flag and return the raw
    /// underlying `Geom_Surface` normal.
    #[inline]
    pub const fn ignore_orientation(mut self) -> Self {
        self.respect_orientation = false;
        self
    }

    /// Override the evaluation tolerance.
    #[inline]
    pub const fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }
}

impl Default for FaceNormalOptions {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}
