//! Surface-intrinsic UV offsetting architecture for `b123d-topology`.
//!
//! Ports the differential-geometry architecture of upstream
//! `build123d/topology/uv_offset.py` (`_NoRoom`, `_Sector`, `_Chart`, `_Sample`,
//! and `offset_face_2d`) into type-safe, acyclic Rust.
//!
//! ## Offset Strategy by Surface Class
//!
//! Growing or shrinking a [`Face`] within its carrier surface moves its boundary
//! along the surface orthogonal to itself by signed geodesic distance `offset`:
//!
//! 1. **Developable analytic surfaces** ([`ChartKind::Plane`],
//!    [`ChartKind::Cylinder`], [`ChartKind::Cone`]): unroll without intrinsic
//!    metric distortion into a flat pattern (`Plane` and `Cylinder` via an affine
//!    parameter map; `Cone` into a [`Sector`] about its apex), offset in the
//!    plane (preserving [`Kind::Arc`], [`Kind::Intersection`], and
//!    [`Kind::Tangent`] corners), and map back onto the carrier surface.
//! 2. **Non-developable & freeform surfaces** ([`ChartKind::Sphere`],
//!    [`ChartKind::Torus`], [`ChartKind::FreeformBSpline`]): follow surface
//!    geodesics normal to each boundary edge and build geodesic discs about
//!    non-smooth corners on a metric-stretched work plane ([`Chart::stretch`]),
//!    combine them via planar booleans, and write the result back to `(u, v)`.
//!    Non-developable surfaces only support [`Kind::Arc`] corners.
//! 3. **Analytic fast paths**: zero offsets, planar faces, full-turn
//!    iso-parametric bands on cylinders/cones/spheres/tori, and inward/sharp
//!    iso-parametric cylindrical patches execute directly without geodesic ODE
//!    integration.
//!
//! ## Wave 2B Handoff (`sampling.rs`)
//!
//! Adaptive boundary curve sampling, `ode_solvers`-backed geodesic marching,
//! corner-disc construction, and flat-outline wire mending live in the sibling
//! `sampling` submodule (wired in Wave 2B by `Carbon-W2-17`).

// Wave 2B (`Carbon-W2-17`): adaptive boundary sampling, geodesic ODE integration,
// band/disc margin synthesis, and flat-wire mending.
pub mod sampling;

use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::fmt;

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{GeomType, Kind, ShapeOrientation, ShapeType};
use b123d_core::geometry::{Matrix, Plane, Vector};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_algo::ffi::BoolOpOptions;
use b123d_occt_sys::brep_algo::{self, AlgoResult};
use b123d_occt_sys::brep_builder;
use b123d_occt_sys::common::OcctGeomSurface;
use b123d_occt_sys::fillet_offset::{self, join_type};
use b123d_occt_sys::geom;
use b123d_occt_sys::shape_clean_gordon;
use b123d_occt_sys::topo_ds;

use crate::types::{Face, Shape, ShapeList};

// ---------------------------------------------------------------------------
// Upstream tuning constants (`uv_offset.py`)
// ---------------------------------------------------------------------------

/// Default 3D interpolation tolerance for UV offsetting (`1e-4`).
pub const DEFAULT_TOLERANCE: f64 = 1e-4;

/// Area threshold below which a flat face is treated as degenerate/empty
/// (upstream `_NO_AREA = TOLERANCE`).
pub const NO_AREA: f64 = TOLERANCE;

/// Tolerance for classifying a flat face or edge relative to a period boundary
/// (upstream `_AT_START = 1e-6`).
pub const AT_START: f64 = 1e-6;

/// Angular margin below a full `2π` circle that unrolled cone layouts must
/// preserve so neighbouring turns do not collide (upstream `_SHORT_OF_A_CIRCLE`).
pub const SHORT_OF_A_CIRCLE: f64 = 1e-3;

/// Minimum angular width (radians about the apex) of neighbouring cone turns
/// laid out beside a full-turn conical face (upstream `_NEIGHBOUR`).
pub const NEIGHBOUR_ARC: f64 = 0.05;

/// Tangent turning angle (radians) below which two consecutive boundary edges
/// meet smoothly enough to omit a corner geodesic disc (upstream `_SMOOTH`).
pub const SMOOTH_ANGLE: f64 = 0.02;

/// Maximum angular turning (radians) allowed across a single self-crossing fan
/// wedge between consecutive boundary samples (upstream `_FAN`).
pub const FAN_ANGLE: f64 = 0.5;

/// Maximum adaptive subdivision count for an edge or geodesic disc rim
/// (upstream `_MOST_SAMPLES`).
pub const MOST_SAMPLES: usize = 512;

/// Endpoint gap below which consecutive flat outline edges already meet
/// (upstream `_MEETING`).
pub const MEETING_TOL: f64 = 1e-9;

/// Minimum flat outline edge length preserved during wire mending
/// (upstream `_TOO_SHORT`).
pub const TOO_SHORT: f64 = 1e-5;

/// Relative determinant guard for singular surface metrics / poles
/// (`det <= SINGULAR_METRIC_EPS * max(E, G)^2`, matching upstream `_components`).
pub const SINGULAR_METRIC_EPS: f64 = 1e-16;

/// Parameter magnitude above which an OCCT surface bound is treated as infinite.
const UNBOUNDED_PARAM_LIMIT: f64 = 1e90;

/// Finite-difference step used when sampling OCCT `Geom_Surface` derivatives.
const FINITE_DIFF_STEP: f64 = 1e-5;

// ---------------------------------------------------------------------------
// Error types (`NoRoom`, `UvOffsetError`) -> `B123dError::OffsetFailure`
// ---------------------------------------------------------------------------

/// Error raised when a conical face cannot be unrolled flat with enough angular
/// room around its apex to hold its neighbouring turns and offset margin.
///
/// Mirrors upstream `uv_offset._NoRoom(ValueError)`. When `Kind::Arc` corners
/// are requested, [`NoRoom`] signals that the dispatcher should fall back to
/// geodesic offsetting rather than aborting immediately.
#[derive(Clone, Debug, PartialEq)]
pub struct NoRoom {
    /// Human-readable description of why the unrolled sector does not fit.
    pub reason: String,
    /// Required half-angle (radians) for neighbouring cone turns, if known.
    pub required_angle: Option<f64>,
    /// Available half-angle (radians) before the sector wraps onto itself, if known.
    pub available_angle: Option<f64>,
}

impl NoRoom {
    /// Construct a [`NoRoom`] error with a descriptive reason.
    pub fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            required_angle: None,
            available_angle: None,
        }
    }

    /// Construct a [`NoRoom`] error for an unrolled cone whose required
    /// neighbour half-angle exceeds the spare angular room below `2π`.
    pub fn cone_angular_limit(required_angle: f64, available_angle: f64) -> Self {
        Self {
            reason: format!(
                "the cone is too nearly flat for a face that goes round it to be offset by this \
                 much (need {required_angle:.4} rad beside the sector, only {available_angle:.4} \
                 rad available)"
            ),
            required_angle: Some(required_angle),
            available_angle: Some(available_angle),
        }
    }

    /// Construct a [`NoRoom`] error when the offset margin reaches too close to
    /// the apex of the cone for a planar sector layout (`1.5 * |offset| >= nearest`).
    pub fn near_apex(offset: f64, nearest_apex_distance: f64) -> Self {
        Self {
            reason: format!(
                "the offset ({offset:.6}) reaches too near the apex of the cone \
                 (nearest distance {nearest_apex_distance:.6})"
            ),
            required_angle: None,
            available_angle: None,
        }
    }
}

impl fmt::Display for NoRoom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.reason)
    }
}

impl std::error::Error for NoRoom {}

impl From<NoRoom> for B123dError {
    #[inline]
    fn from(err: NoRoom) -> Self {
        B123dError::OffsetFailure(err.to_string())
    }
}

/// Structured error enum for surface-intrinsic UV offsetting.
///
/// Every variant converts cleanly into [`B123dError::OffsetFailure`] via `From`.
#[derive(Clone, Debug, PartialEq)]
pub enum UvOffsetError {
    /// Unrolled cone lacks angular room around its apex (triggers geodesic
    /// fallback when [`Kind::Arc`] is requested).
    NoRoom(NoRoom),
    /// Inward offset consumed the entire face ("nothing is left of the face").
    EmptyResult { offset: f64 },
    /// Non-arc corner style requested on a non-developable surface.
    UnsupportedCornerKind { surface: GeomType, kind: Kind },
    /// Face or offset reaches the singular apex of a conical surface.
    ReachesApex {
        distance_to_apex: f64,
        offset: f64,
        tolerance: f64,
    },
    /// Face or geodesic reaches a degenerate pole of a surface (e.g., sphere
    /// pole `|v| = π/2` or singular B-spline boundary).
    ReachesPole { u: f64, v: f64, metric_det: f64 },
    /// Caller supplied a non-finite or geometrically invalid offset distance.
    InvalidOffset { offset: f64, reason: String },
    /// Caller supplied a non-finite or non-positive tolerance.
    InvalidTolerance(f64),
    /// First fundamental form `EG - F²` vanished or became non-positive.
    DegenerateMetric { e: f64, f: f64, g: f64 },
    /// Adaptive boundary or disc sampling failed to converge within `MOST_SAMPLES`.
    SamplingNotConverged {
        achieved_error: f64,
        tolerance: f64,
        samples: usize,
    },
    /// Planar boolean assembly, wire mending, or post-offset verification failed.
    OffsetNotBuilt(String),
    /// Surface geometry kind is not supported by the requested path.
    UnsupportedSurface(GeomType),
    /// Underlying OpenCASCADE or geometric kernel failure.
    Kernel(String),
}

impl UvOffsetError {
    /// Returns `true` when upstream `uv_offset._by_surface` permits falling back
    /// from an unrolled developable offset to geodesic offsetting.
    #[inline]
    pub fn allows_geodesic_fallback(&self, kind: Kind) -> bool {
        kind == Kind::Arc && matches!(self, Self::NoRoom(_) | Self::OffsetNotBuilt(_))
    }
}

impl fmt::Display for UvOffsetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoRoom(nr) => write!(f, "{nr}"),
            Self::EmptyResult { offset } => {
                write!(f, "nothing is left of the face after offset {offset}")
            }
            Self::UnsupportedCornerKind { surface, kind } => write!(
                f,
                "only Kind::Arc corners can be made on a non-developable {surface:?} surface \
                 (requested {kind:?})"
            ),
            Self::ReachesApex {
                distance_to_apex,
                offset,
                tolerance,
            } => write!(
                f,
                "the face or offset ({offset}) reaches the apex of its cone \
                 (distance {distance_to_apex}, tolerance {tolerance})"
            ),
            Self::ReachesPole { u, v, metric_det } => write!(
                f,
                "the face or offset reaches a pole of its surface at ({u:.6}, {v:.6}) \
                 (metric det = {metric_det:.3e})"
            ),
            Self::InvalidOffset { offset, reason } => {
                write!(f, "invalid UV offset {offset}: {reason}")
            }
            Self::InvalidTolerance(tol) => {
                write!(f, "tolerance must be finite and positive, got {tol}")
            }
            Self::DegenerateMetric { e, f: f_coef, g } => write!(
                f,
                "degenerate surface first fundamental form (E={e:.3e}, F={f_coef:.3e}, \
                 G={g:.3e}, det={:.3e})",
                e * g - f_coef * f_coef
            ),
            Self::SamplingNotConverged {
                achieved_error,
                tolerance,
                samples,
            } => write!(
                f,
                "boundary/disc sampling did not converge within {samples} intervals \
                 (error {achieved_error:.3e} > tolerance {tolerance:.3e})"
            ),
            Self::OffsetNotBuilt(msg) => {
                write!(f, "the offset could not be built on this surface: {msg}")
            }
            Self::UnsupportedSurface(surface) => {
                write!(f, "unsupported surface type for UV offset: {surface:?}")
            }
            Self::Kernel(msg) => write!(f, "kernel error during UV offset: {msg}"),
        }
    }
}

impl std::error::Error for UvOffsetError {}

impl From<NoRoom> for UvOffsetError {
    #[inline]
    fn from(err: NoRoom) -> Self {
        Self::NoRoom(err)
    }
}

impl From<UvOffsetError> for B123dError {
    #[inline]
    fn from(err: UvOffsetError) -> Self {
        B123dError::OffsetFailure(err.to_string())
    }
}

// ---------------------------------------------------------------------------
// Differential-geometry metric & curvature primitives
// ---------------------------------------------------------------------------

/// First fundamental form `I = E du² + 2 F du dv + G dv²` of a regular surface
/// at `(u, v)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FirstFundamentalForm {
    /// `E = S_u · S_u` (squared speed along `u`).
    pub e: f64,
    /// `F = S_u · S_v` (parametric shear coupling).
    pub f: f64,
    /// `G = S_v · S_v` (squared speed along `v`).
    pub g: f64,
}

impl FirstFundamentalForm {
    /// Construct directly from `(E, F, G)` coefficients.
    #[inline]
    pub const fn new(e: f64, f: f64, g: f64) -> Self {
        Self { e, f, g }
    }

    /// Compute the first fundamental form from first partial derivatives
    /// `S_u` and `S_v`.
    #[inline]
    pub fn from_partials(s_u: Vector, s_v: Vector) -> Self {
        Self {
            e: s_u.dot(s_u),
            f: s_u.dot(s_v),
            g: s_v.dot(s_v),
        }
    }

    /// Metric determinant `det(g) = E G - F² = ‖S_u × S_v‖²`.
    #[inline]
    pub fn determinant(&self) -> f64 {
        self.e * self.g - self.f * self.f
    }

    /// Surface area element `dA / (du dv) = sqrt(max(E G - F², 0))`.
    #[inline]
    pub fn area_element(&self) -> f64 {
        self.determinant().max(0.0).sqrt()
    }

    /// Returns `true` if the metric is singular, non-positive-definite, or
    /// non-finite (e.g., at a cone apex or sphere pole).
    #[inline]
    pub fn is_degenerate(&self) -> bool {
        if !self.e.is_finite() || !self.f.is_finite() || !self.g.is_finite() {
            return true;
        }
        let max_diag = self.e.max(self.g);
        if max_diag <= 0.0 || self.e < 0.0 || self.g < 0.0 {
            return true;
        }
        self.determinant() <= SINGULAR_METRIC_EPS * max_diag * max_diag
    }

    /// Squared intrinsic arc-length rate `E du² + 2 F du dv + G dv²`.
    #[inline]
    pub fn norm_squared(&self, du: f64, dv: f64) -> f64 {
        self.e * du * du + 2.0 * self.f * du * dv + self.g * dv * dv
    }

    /// Intrinsic tangent-vector length `sqrt(max(E du² + 2 F du dv + G dv², 0))`.
    #[inline]
    pub fn norm(&self, du: f64, dv: f64) -> f64 {
        self.norm_squared(du, dv).max(0.0).sqrt()
    }

    /// Intrinsic Riemannian inner product `g(a, b)` of two UV tangent vectors.
    #[inline]
    pub fn inner_product(&self, a: (f64, f64), b: (f64, f64)) -> f64 {
        self.e * a.0 * b.0 + self.f * (a.0 * b.1 + a.1 * b.0) + self.g * a.1 * b.1
    }

    /// Contravariant inverse metric tensor `g^{ij} = (1 / det) [[G, -F], [-F, E]]`.
    pub fn inverse(&self) -> std::result::Result<[[f64; 2]; 2], UvOffsetError> {
        if self.is_degenerate() {
            return Err(UvOffsetError::DegenerateMetric {
                e: self.e,
                f: self.f,
                g: self.g,
            });
        }
        let inv_det = 1.0 / self.determinant();
        Ok([
            [self.g * inv_det, -self.f * inv_det],
            [-self.f * inv_det, self.e * inv_det],
        ])
    }

    /// Solve for `(a, b)` such that `a S_u + b S_v` is the orthogonal projection
    /// of `vec` onto the tangent plane spanned by `(S_u, S_v)`.
    ///
    /// Exact Rust port of upstream `uv_write._components`.
    pub fn tangent_components(
        &self,
        s_u: Vector,
        s_v: Vector,
        vec: Vector,
    ) -> std::result::Result<(f64, f64), UvOffsetError> {
        if self.is_degenerate() {
            return Err(UvOffsetError::DegenerateMetric {
                e: self.e,
                f: self.f,
                g: self.g,
            });
        }
        let det = self.determinant();
        let p = vec.dot(s_u);
        let q = vec.dot(s_v);
        Ok((
            (self.g * p - self.f * q) / det,
            (self.e * q - self.f * p) / det,
        ))
    }

    /// Coordinate stretch factors `(‖S_u‖, ‖S_v‖) = (sqrt(E), sqrt(G))`.
    #[inline]
    pub fn stretch(&self) -> (f64, f64) {
        (self.e.max(0.0).sqrt(), self.g.max(0.0).sqrt())
    }
}

/// Second fundamental form `II = L du² + 2 M du dv + N dv²` of a regular surface
/// with respect to its unit normal `N = (S_u × S_v) / ‖S_u × S_v‖`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SecondFundamentalForm {
    /// `L = S_uu · N`.
    pub l: f64,
    /// `M = S_uv · N`.
    pub m: f64,
    /// `N = S_vv · N`.
    pub n: f64,
}

impl SecondFundamentalForm {
    /// Construct directly from `(L, M, N)` coefficients.
    #[inline]
    pub const fn new(l: f64, m: f64, n: f64) -> Self {
        Self { l, m, n }
    }

    /// Compute `(L, M, N)` from second partial derivatives and unit surface normal.
    #[inline]
    pub fn from_partials(s_uu: Vector, s_uv: Vector, s_vv: Vector, normal: Vector) -> Self {
        Self {
            l: s_uu.dot(normal),
            m: s_uv.dot(normal),
            n: s_vv.dot(normal),
        }
    }

    /// Mean curvature `H = (E N - 2 F M + G L) / (2 (E G - F²))`.
    pub fn mean_curvature(
        &self,
        metric: &FirstFundamentalForm,
    ) -> std::result::Result<f64, UvOffsetError> {
        if metric.is_degenerate() {
            return Err(UvOffsetError::DegenerateMetric {
                e: metric.e,
                f: metric.f,
                g: metric.g,
            });
        }
        let det = metric.determinant();
        Ok((metric.e * self.n - 2.0 * metric.f * self.m + metric.g * self.l) / (2.0 * det))
    }

    /// Gaussian curvature `K = (L N - M²) / (E G - F²)`.
    pub fn gaussian_curvature(
        &self,
        metric: &FirstFundamentalForm,
    ) -> std::result::Result<f64, UvOffsetError> {
        if metric.is_degenerate() {
            return Err(UvOffsetError::DegenerateMetric {
                e: metric.e,
                f: metric.f,
                g: metric.g,
            });
        }
        Ok((self.l * self.n - self.m * self.m) / metric.determinant())
    }

    /// Principal curvatures `(k1, k2)` ordered `k1 >= k2`, solving
    /// `k² - 2 H k + K = 0`.
    pub fn principal_curvatures(
        &self,
        metric: &FirstFundamentalForm,
    ) -> std::result::Result<PrincipalCurvatures, UvOffsetError> {
        let h = self.mean_curvature(metric)?;
        let k = self.gaussian_curvature(metric)?;
        let disc = (h * h - k).max(0.0).sqrt();
        Ok(PrincipalCurvatures::new(h + disc, h - disc))
    }
}

/// Ordered principal curvatures `(k1, k2)` with `k1 >= k2`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PrincipalCurvatures {
    /// Maximum principal curvature `k1`.
    pub k1: f64,
    /// Minimum principal curvature `k2`.
    pub k2: f64,
}

impl PrincipalCurvatures {
    /// Construct ordered principal curvatures (`k1 >= k2`).
    #[inline]
    pub fn new(a: f64, b: f64) -> Self {
        if a >= b {
            Self { k1: a, k2: b }
        } else {
            Self { k1: b, k2: a }
        }
    }

    /// Mean curvature `H = (k1 + k2) / 2`.
    #[inline]
    pub fn mean(&self) -> f64 {
        0.5 * (self.k1 + self.k2)
    }

    /// Gaussian curvature `K = k1 * k2`.
    #[inline]
    pub fn gaussian(&self) -> f64 {
        self.k1 * self.k2
    }

    /// Largest magnitude principal curvature `max(|k1|, |k2|)`.
    #[inline]
    pub fn max_abs(&self) -> f64 {
        self.k1.abs().max(self.k2.abs())
    }

    /// Minimum radius of normal curvature `1 / max(|k1|, |k2|)`, or `None` if flat.
    #[inline]
    pub fn min_radius_of_curvature(&self) -> Option<f64> {
        let max_k = self.max_abs();
        if max_k > TOLERANCE * 1e-6 {
            Some(1.0 / max_k)
        } else {
            None
        }
    }

    /// Returns `true` if Gaussian curvature `|K| <= tol` (locally developable).
    #[inline]
    pub fn is_developable(&self, tol: f64) -> bool {
        self.gaussian().abs() <= tol
    }
}

/// Right-handed orthonormal surface tangent frame `{tangent_u, tangent_v, normal}`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TangentFrame {
    /// Unit tangent vector aligned with `S_u`.
    pub tangent_u: Vector,
    /// Unit tangent vector `normal × tangent_u` completing the right-handed tangent basis.
    pub tangent_v: Vector,
    /// Unit surface normal `(S_u × S_v) / ‖S_u × S_v‖`.
    pub normal: Vector,
}

impl TangentFrame {
    /// Build an orthonormal tangent frame from surface first partial derivatives
    /// `S_u` and `S_v`.
    pub fn from_partials(s_u: Vector, s_v: Vector) -> std::result::Result<Self, UvOffsetError> {
        let metric = FirstFundamentalForm::from_partials(s_u, s_v);
        if metric.is_degenerate() {
            return Err(UvOffsetError::DegenerateMetric {
                e: metric.e,
                f: metric.f,
                g: metric.g,
            });
        }
        let cross = s_u.cross(s_v);
        let normal = cross
            .try_normalized()
            .map_err(|_| UvOffsetError::DegenerateMetric {
                e: metric.e,
                f: metric.f,
                g: metric.g,
            })?;
        let tangent_u = s_u
            .try_normalized()
            .map_err(|_| UvOffsetError::DegenerateMetric {
                e: metric.e,
                f: metric.f,
                g: metric.g,
            })?;
        let tangent_v = normal.cross(tangent_u).try_normalized().map_err(|_| {
            UvOffsetError::DegenerateMetric {
                e: metric.e,
                f: metric.f,
                g: metric.g,
            }
        })?;
        Ok(Self {
            tangent_u,
            tangent_v,
            normal,
        })
    }

    /// Build a tangent frame from a unit normal vector using a canonical
    /// orthogonal reference axis.
    pub fn from_normal(normal: Vector) -> std::result::Result<Self, UvOffsetError> {
        let n = normal
            .try_normalized()
            .map_err(|e| UvOffsetError::Kernel(e.to_string()))?;
        let seed = if n.z.abs() < 0.9 {
            Vector::Z
        } else {
            Vector::X
        };
        let tangent_u = seed
            .cross(n)
            .try_normalized()
            .map_err(|e| UvOffsetError::Kernel(e.to_string()))?;
        let tangent_v = n.cross(tangent_u).normalized();
        Ok(Self {
            tangent_u,
            tangent_v,
            normal: n,
        })
    }

    /// Unit tangent direction at bearing `angle_rad` measured anticlockwise
    /// from `tangent_u` toward `tangent_v`.
    #[inline]
    pub fn heading(&self, angle_rad: f64) -> Vector {
        let (sin_a, cos_a) = angle_rad.sin_cos();
        self.tangent_u * cos_a + self.tangent_v * sin_a
    }

    /// Orthogonally project a 3D vector onto this tangent plane.
    #[inline]
    pub fn project_to_tangent(&self, v: Vector) -> Vector {
        v - self.normal * v.dot(self.normal)
    }

    /// Verify right-handed orthonormality within `tol`.
    pub fn is_orthonormal(&self, tol: f64) -> bool {
        (self.tangent_u.length() - 1.0).abs() <= tol
            && (self.tangent_v.length() - 1.0).abs() <= tol
            && (self.normal.length() - 1.0).abs() <= tol
            && self.tangent_u.dot(self.tangent_v).abs() <= tol
            && self.tangent_u.dot(self.normal).abs() <= tol
            && self.tangent_v.dot(self.normal).abs() <= tol
            && (self.tangent_u.cross(self.tangent_v) - self.normal).length() <= tol
    }
}

/// Second-order differential jet of a parametric surface `S(u, v)` at one point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceJet {
    /// 3D surface position `S(u, v)`.
    pub point: Vector,
    /// First partial derivative `∂S/∂u`.
    pub s_u: Vector,
    /// First partial derivative `∂S/∂v`.
    pub s_v: Vector,
    /// Second partial derivative `∂²S/∂u²`.
    pub s_uu: Vector,
    /// Mixed second partial derivative `∂²S/∂u∂v`.
    pub s_uv: Vector,
    /// Second partial derivative `∂²S/∂v²`.
    pub s_vv: Vector,
}

impl SurfaceJet {
    /// First fundamental form `(E, F, G)`.
    #[inline]
    pub fn metric(&self) -> FirstFundamentalForm {
        first_fundamental_form(self.s_u, self.s_v)
    }

    /// Orthonormal surface tangent frame `{e_u, e_v, N}`.
    #[inline]
    pub fn tangent_frame(&self) -> std::result::Result<TangentFrame, UvOffsetError> {
        TangentFrame::from_partials(self.s_u, self.s_v)
    }

    /// Second fundamental form `(L, M, N)` with respect to the unit normal.
    pub fn second_fundamental_form(
        &self,
    ) -> std::result::Result<SecondFundamentalForm, UvOffsetError> {
        let frame = self.tangent_frame()?;
        Ok(SecondFundamentalForm::from_partials(
            self.s_uu,
            self.s_uv,
            self.s_vv,
            frame.normal,
        ))
    }

    /// Principal curvatures `(k1, k2)` at this surface point.
    pub fn principal_curvatures(&self) -> std::result::Result<PrincipalCurvatures, UvOffsetError> {
        let metric = self.metric();
        let ii = self.second_fundamental_form()?;
        ii.principal_curvatures(&metric)
    }

    /// Christoffel symbols of the second kind `Γ^k_{ij}` at this point.
    pub fn christoffel_symbols(&self) -> std::result::Result<ChristoffelSymbols, UvOffsetError> {
        ChristoffelSymbols::from_jet(self)
    }

    /// Geodesic parameter acceleration `(u'', v'')` for parameter velocity `(du, dv)`.
    ///
    /// Matches upstream `uv_write._geodesic_end`:
    /// `W = S_uu du² + 2 S_uv du dv + S_vv dv²`, `(u'', v'') = -components(S_u, S_v, W)`.
    pub fn geodesic_acceleration(
        &self,
        du: f64,
        dv: f64,
    ) -> std::result::Result<(f64, f64), UvOffsetError> {
        let metric = self.metric();
        let w = self.s_uu * (du * du) + self.s_uv * (2.0 * du * dv) + self.s_vv * (dv * dv);
        let (au, av) = metric.tangent_components(self.s_u, self.s_v, w)?;
        Ok((-au, -av))
    }
}

/// Christoffel symbols of the second kind `Γ^k_{ij}` (symmetric in `i, j`)
/// governing the geodesic ODE:
///
/// `u'' = -(Γ^u_uu u'² + 2 Γ^u_uv u' v' + Γ^u_vv v'²)`
/// `v'' = -(Γ^v_uu u'² + 2 Γ^v_uv u' v' + Γ^v_vv v'²)`
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChristoffelSymbols {
    pub gamma_u_uu: f64,
    pub gamma_u_uv: f64,
    pub gamma_u_vv: f64,
    pub gamma_v_uu: f64,
    pub gamma_v_uv: f64,
    pub gamma_v_vv: f64,
}

impl ChristoffelSymbols {
    /// Compute all six independent Christoffel symbols from a [`SurfaceJet`].
    pub fn from_jet(jet: &SurfaceJet) -> std::result::Result<Self, UvOffsetError> {
        let metric = jet.metric();
        let (gamma_u_uu, gamma_v_uu) = metric.tangent_components(jet.s_u, jet.s_v, jet.s_uu)?;
        let (gamma_u_uv, gamma_v_uv) = metric.tangent_components(jet.s_u, jet.s_v, jet.s_uv)?;
        let (gamma_u_vv, gamma_v_vv) = metric.tangent_components(jet.s_u, jet.s_v, jet.s_vv)?;
        Ok(Self {
            gamma_u_uu,
            gamma_u_uv,
            gamma_u_vv,
            gamma_v_uu,
            gamma_v_uv,
            gamma_v_vv,
        })
    }

    /// Evaluate the geodesic acceleration `(u'', v'')` for velocity `(du, dv)`.
    #[inline]
    pub fn geodesic_acceleration(&self, du: f64, dv: f64) -> (f64, f64) {
        let u_dd = -(self.gamma_u_uu * du * du
            + 2.0 * self.gamma_u_uv * du * dv
            + self.gamma_u_vv * dv * dv);
        let v_dd = -(self.gamma_v_uu * du * du
            + 2.0 * self.gamma_v_uv * du * dv
            + self.gamma_v_vv * dv * dv);
        (u_dd, v_dd)
    }
}

// ---------------------------------------------------------------------------
// `Sample` (surface point + intrinsic differential invariants + boundary info)
// ---------------------------------------------------------------------------

/// Differential-geometry sample on a carrier surface, carrying both intrinsic
/// surface invariants (`point`, `uv`, `metric`, `principal_curvatures`, `frame`)
/// and optional boundary-offset state used by Wave 2B adaptive sampling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    /// 3D point `S(u, v)` on the carrier surface.
    pub point: Vector,
    /// Surface parameters `(u, v)`.
    pub uv: (f64, f64),
    /// First fundamental form `(E, F, G)` at `(u, v)`.
    pub metric: FirstFundamentalForm,
    /// Principal curvatures `(k1, k2)` (`k1 >= k2`) at `(u, v)`.
    pub principal_curvatures: PrincipalCurvatures,
    /// Orthonormal tangent frame `{tangent_u, tangent_v, normal}` at `(u, v)`.
    pub frame: TangentFrame,
    /// Optional boundary edge curve parameter (mirrors upstream `_Sample.parameter`).
    pub curve_param: Option<f64>,
    /// Optional unit tangent along the boundary edge in work-plane coordinates
    /// (mirrors upstream `_Sample.tangent`).
    pub edge_tangent: Option<Vector>,
    /// Optional geodesic-offset point in work-plane coordinates
    /// (mirrors upstream `_Sample.offset`).
    pub offset_work: Option<Vector>,
}

impl Sample {
    /// Construct a [`Sample`] from a full second-order [`SurfaceJet`] at `(u, v)`.
    pub fn from_jet(uv: (f64, f64), jet: &SurfaceJet) -> std::result::Result<Self, UvOffsetError> {
        let metric = jet.metric();
        let frame = jet.tangent_frame()?;
        let ii = SecondFundamentalForm::from_partials(jet.s_uu, jet.s_uv, jet.s_vv, frame.normal);
        let principal_curvatures = ii.principal_curvatures(&metric)?;
        Ok(Self {
            point: jet.point,
            uv,
            metric,
            principal_curvatures,
            frame,
            curve_param: None,
            edge_tangent: None,
            offset_work: None,
        })
    }

    /// Construct a [`Sample`] from first-order partials and known principal curvatures.
    pub fn from_first_order(
        uv: (f64, f64),
        point: Vector,
        s_u: Vector,
        s_v: Vector,
        principal_curvatures: PrincipalCurvatures,
    ) -> std::result::Result<Self, UvOffsetError> {
        let metric = first_fundamental_form(s_u, s_v);
        let frame = TangentFrame::from_partials(s_u, s_v)?;
        Ok(Self {
            point,
            uv,
            metric,
            principal_curvatures,
            frame,
            curve_param: None,
            edge_tangent: None,
            offset_work: None,
        })
    }

    /// Attach boundary-edge sampling metadata (populated by Wave 2B `sampling.rs`).
    #[inline]
    pub fn with_boundary_info(
        mut self,
        curve_param: f64,
        edge_tangent: Vector,
        offset_work: Vector,
    ) -> Self {
        self.curve_param = Some(curve_param);
        self.edge_tangent = Some(edge_tangent);
        self.offset_work = Some(offset_work);
        self
    }

    /// Map this sample's `(u, v)` onto the metric-stretched flat work plane
    /// `(u * stretch_u, v * stretch_v, 0)`.
    #[inline]
    pub fn work_point(&self, stretch: (f64, f64)) -> Vector {
        Vector::from_vec2(self.uv.0 * stretch.0, self.uv.1 * stretch.1)
    }

    /// Intrinsic arc-length scale `ds/dt` along UV direction `(du, dv)`.
    #[inline]
    pub fn geodesic_scale(&self, du: f64, dv: f64) -> std::result::Result<f64, UvOffsetError> {
        geodesic_step_scale(&self.metric, du, dv)
    }

    /// Returns `true` if the surface metric at this sample is near-singular or
    /// its minimum radius of curvature falls below `tolerance`.
    #[inline]
    pub fn is_near_singularity(&self, tolerance: f64) -> bool {
        if self.metric.is_degenerate() {
            return true;
        }
        let area_el = self.metric.area_element();
        if area_el <= tolerance.max(TOLERANCE) * 1e-6 {
            return true;
        }
        matches!(
            self.principal_curvatures.min_radius_of_curvature(),
            Some(r) if r <= tolerance
        )
    }
}

/// Contiguous run of boundary samples classified as either regular (parallel
/// offset segments do not cross) or singular/self-crossing (fan triangulation).
///
/// Mirrors upstream `uv_offset._runs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleRun {
    /// `true` when adjacent sample offsets advance along the edge without crossing.
    pub regular: bool,
    /// Inclusive start sample index.
    pub start: usize,
    /// Inclusive end sample index.
    pub end: usize,
}

/// Partition an ordered sequence of boundary [`Sample`]s into contiguous
/// regular vs. self-crossing [`SampleRun`]s (port of upstream `uv_offset._runs`).
pub fn classify_sample_runs(samples: &[Sample], stretch: (f64, f64)) -> Vec<SampleRun> {
    let mut runs: Vec<SampleRun> = Vec::new();
    for (i, pair) in samples.windows(2).enumerate() {
        let here = &pair[0];
        let there = &pair[1];
        let regular = match (
            here.offset_work,
            there.offset_work,
            here.edge_tangent,
            there.edge_tangent,
        ) {
            (Some(off_a), Some(off_b), Some(tan_a), Some(tan_b)) => {
                let on_a = here.work_point(stretch);
                let on_b = there.work_point(stretch);
                (off_b - off_a).dot(tan_a + tan_b) > 1e-9
                    && !segments_cross_2d(on_a, off_a, on_b, off_b)
            }
            _ => true,
        };
        if let Some(last) = runs.last_mut() {
            if last.regular == regular {
                last.end = i + 1;
                continue;
            }
        }
        runs.push(SampleRun {
            regular,
            start: i,
            end: i + 1,
        });
    }
    runs
}

// ---------------------------------------------------------------------------
// `UvBounds`, `PeriodSpec`, `ChartKind`, `Chart`
// ---------------------------------------------------------------------------

/// Parametric domain bounds `[u_min, u_max] × [v_min, v_max]` of a face or surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UvBounds {
    pub u_min: f64,
    pub u_max: f64,
    pub v_min: f64,
    pub v_max: f64,
}

impl UvBounds {
    /// Construct parametric bounds, normalizing inverted ranges.
    #[inline]
    pub fn new(u_min: f64, u_max: f64, v_min: f64, v_max: f64) -> Self {
        let (u0, u1) = if u_min <= u_max {
            (u_min, u_max)
        } else {
            (u_max, u_min)
        };
        let (v0, v1) = if v_min <= v_max {
            (v_min, v_max)
        } else {
            (v_max, v_min)
        };
        Self {
            u_min: u0,
            u_max: u1,
            v_min: v0,
            v_max: v1,
        }
    }

    /// Midpoint `(u_mid, v_mid)` of the parametric rectangle.
    #[inline]
    pub fn center(&self) -> (f64, f64) {
        (
            0.5 * (self.u_min + self.u_max),
            0.5 * (self.v_min + self.v_max),
        )
    }

    /// Parametric span in `u`.
    #[inline]
    pub fn u_span(&self) -> f64 {
        self.u_max - self.u_min
    }

    /// Parametric span in `v`.
    #[inline]
    pub fn v_span(&self) -> f64 {
        self.v_max - self.v_min
    }

    /// Returns `true` if `u` bounds are finite and within OCCT's bounded threshold.
    #[inline]
    pub fn is_u_bounded(&self) -> bool {
        self.u_min.is_finite()
            && self.u_max.is_finite()
            && self.u_min.abs() < UNBOUNDED_PARAM_LIMIT
            && self.u_max.abs() < UNBOUNDED_PARAM_LIMIT
    }

    /// Returns `true` if `v` bounds are finite and within OCCT's bounded threshold.
    #[inline]
    pub fn is_v_bounded(&self) -> bool {
        self.v_min.is_finite()
            && self.v_max.is_finite()
            && self.v_min.abs() < UNBOUNDED_PARAM_LIMIT
            && self.v_max.abs() < UNBOUNDED_PARAM_LIMIT
    }

    /// Returns `true` if `(u, v)` lies within the bounds expanded by `tol`.
    #[inline]
    pub fn contains(&self, u: f64, v: f64, tol: f64) -> bool {
        u >= self.u_min - tol
            && u <= self.u_max + tol
            && v >= self.v_min - tol
            && v <= self.v_max + tol
    }
}

/// Which parameter axis of a surface is periodic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PeriodAxis {
    /// Periodic along the `u` parameter (e.g., cylinder, cone, sphere, torus).
    U,
    /// Periodic along the `v` parameter (e.g., torus minor circle, periodic B-spline).
    V,
}

/// Specification of one periodic direction on a surface chart.
///
/// Mirrors upstream `uv_write.Period = tuple[Vector, float, float]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeriodSpec {
    /// Parameter axis that closes on itself.
    pub axis: PeriodAxis,
    /// Start of the surface's canonical fundamental period.
    pub start: f64,
    /// Positive period length in parameter units (e.g., `2π`).
    pub period: f64,
}

impl PeriodSpec {
    /// Construct a new [`PeriodSpec`].
    #[inline]
    pub const fn new(axis: PeriodAxis, start: f64, period: f64) -> Self {
        Self {
            axis,
            start,
            period,
        }
    }

    /// Unit vector on the UV plane corresponding to this periodic axis.
    #[inline]
    pub const fn axis_vector(&self) -> Vector {
        match self.axis {
            PeriodAxis::U => Vector::X,
            PeriodAxis::V => Vector::Y,
        }
    }

    /// Wrap parameter `value` into `[self.start, self.start + self.period)`.
    #[inline]
    pub fn wrap(&self, value: f64) -> f64 {
        wrap_periodic_u(value, self.start, self.period)
    }

    /// Number of neighbouring periodic copies needed on each side of the seam
    /// to cover an offset of magnitude `|offset|` given work-plane stretch `stretch`.
    #[inline]
    pub fn turns_needed(&self, offset: f64, stretch: f64) -> usize {
        let flat_period = (self.period * stretch).abs();
        if !flat_period.is_finite() || flat_period <= TOLERANCE {
            return 1;
        }
        1 + (offset.abs() / flat_period).ceil() as usize
    }

    /// Returns `true` if `span` covers a complete period within `AT_START`.
    #[inline]
    pub fn spans_full_period(&self, span: f64) -> bool {
        span >= self.period - AT_START
    }
}

/// Classification and analytic parameters of a surface [`Chart`].
#[derive(Clone, Debug, PartialEq)]
pub enum ChartKind {
    /// Infinite plane `S(u, v) = O + u X + v Y`.
    Plane { frame: Plane },
    /// Right circular cylinder `S(u, v) = O + R(cos u X + sin u Y) + v Z`.
    Cylinder { frame: Plane, radius: f64 },
    /// Right circular cone `S(u, v) = O + (R + v sin α)(cos u X + sin u Y) + v cos α Z`.
    Cone {
        frame: Plane,
        /// Reference circle radius `R` at `v = 0`.
        ref_radius: f64,
        /// Signed half-angle `α` in radians (`(-π/2, π/2) \ {0}`).
        semi_angle: f64,
        /// Parameter `v_apex = -R / sin α` where the cone shrinks to its apex.
        v_apex: f64,
        /// `+1.0` when the cone widens with increasing `v`, `-1.0` when narrowing.
        sign: f64,
    },
    /// Sphere `S(u, v) = O + R cos v (cos u X + sin u Y) + R sin v Z`,
    /// with poles at `v = ±π/2`.
    Sphere { frame: Plane, radius: f64 },
    /// Torus `S(u, v) = O + (R + r cos v)(cos u X + sin u Y) + r sin v Z`.
    Torus {
        frame: Plane,
        major_radius: f64,
        minor_radius: f64,
    },
    /// Freeform B-spline, Bezier, revolution, extrusion, or offset surface
    /// evaluated through OCCT.
    FreeformBSpline {
        u_degree: i32,
        v_degree: i32,
        u_periodic: bool,
        v_periodic: bool,
        geom_type: GeomType,
    },
}

/// Parametric/analytic surface chart bridging `(u, v)` parameter space and the
/// metric-stretched flat work plane.
///
/// Generalizes upstream `uv_offset._Chart` to cover all analytic surface
/// families (`Plane`, `Cylinder`, `Cone`, `Sphere`, `Torus`) and freeform
/// B-spline patches, carrying bounds, periodic seam metadata, work-plane stretch
/// `(‖S_u‖, ‖S_v‖)`, and face orientation.
#[derive(Clone, Debug, PartialEq)]
pub struct Chart {
    /// Analytic or freeform surface class and parameters.
    pub kind: ChartKind,
    /// Face parametric domain bounds `[u_min, u_max] × [v_min, v_max]`.
    pub bounds: UvBounds,
    /// Optional periodicity along `u`.
    pub u_period: Option<PeriodSpec>,
    /// Optional periodicity along `v`.
    pub v_period: Option<PeriodSpec>,
    /// Work-plane coordinate scale `(‖S_u‖, ‖S_v‖)` evaluated at `reference_uv`.
    pub stretch: (f64, f64),
    /// Reference `(u, v)` point (typically the face UV midpoint) where `stretch`
    /// was measured.
    pub reference_uv: (f64, f64),
    /// Topological orientation of the source [`Face`].
    pub orientation: ShapeOrientation,
}

impl Chart {
    /// Construct a planar chart.
    pub fn plane(frame: Plane, bounds: UvBounds) -> Self {
        let reference_uv = bounds.center();
        Self {
            kind: ChartKind::Plane { frame },
            bounds,
            u_period: None,
            v_period: None,
            stretch: (1.0, 1.0),
            reference_uv,
            orientation: ShapeOrientation::Forward,
        }
    }

    /// Construct a cylindrical chart of radius `radius > 0`.
    pub fn cylinder(
        frame: Plane,
        radius: f64,
        bounds: UvBounds,
    ) -> std::result::Result<Self, UvOffsetError> {
        if !radius.is_finite() || radius <= TOLERANCE {
            return Err(UvOffsetError::InvalidOffset {
                offset: radius,
                reason: "cylinder radius must be finite and positive".into(),
            });
        }
        let reference_uv = bounds.center();
        Ok(Self {
            kind: ChartKind::Cylinder { frame, radius },
            bounds,
            u_period: Some(PeriodSpec::new(PeriodAxis::U, 0.0, TAU)),
            v_period: None,
            stretch: (radius, 1.0),
            reference_uv,
            orientation: ShapeOrientation::Forward,
        })
    }

    /// Construct a conical chart with reference radius `ref_radius >= 0` and
    /// signed half-angle `semi_angle` (`0 < |semi_angle| < π/2`).
    pub fn cone(
        frame: Plane,
        ref_radius: f64,
        semi_angle: f64,
        bounds: UvBounds,
    ) -> std::result::Result<Self, UvOffsetError> {
        if !ref_radius.is_finite() || ref_radius < 0.0 {
            return Err(UvOffsetError::Kernel(
                "cone ref_radius must be finite and non-negative".into(),
            ));
        }
        let s = semi_angle.sin();
        if !semi_angle.is_finite() || s.abs() <= 1e-12 || semi_angle.abs() >= FRAC_PI_2 - 1e-12 {
            return Err(UvOffsetError::Kernel(
                "cone semi_angle must lie strictly inside (-π/2, π/2) \\ {0}".into(),
            ));
        }
        let sign = if s > 0.0 { 1.0 } else { -1.0 };
        let v_apex = -ref_radius / s;
        let reference_uv = bounds.center();
        let rho_ref = (ref_radius + reference_uv.1 * s).abs().max(TOLERANCE);
        Ok(Self {
            kind: ChartKind::Cone {
                frame,
                ref_radius,
                semi_angle,
                v_apex,
                sign,
            },
            bounds,
            u_period: Some(PeriodSpec::new(PeriodAxis::U, 0.0, TAU)),
            v_period: None,
            stretch: (rho_ref, 1.0),
            reference_uv,
            orientation: ShapeOrientation::Forward,
        })
    }

    /// Construct a spherical chart of radius `radius > 0`.
    pub fn sphere(
        frame: Plane,
        radius: f64,
        bounds: UvBounds,
    ) -> std::result::Result<Self, UvOffsetError> {
        if !radius.is_finite() || radius <= TOLERANCE {
            return Err(UvOffsetError::Kernel(
                "sphere radius must be finite and positive".into(),
            ));
        }
        let reference_uv = bounds.center();
        let stretch_u = (radius * reference_uv.1.cos().abs()).max(TOLERANCE);
        Ok(Self {
            kind: ChartKind::Sphere { frame, radius },
            bounds,
            u_period: Some(PeriodSpec::new(PeriodAxis::U, 0.0, TAU)),
            v_period: None,
            stretch: (stretch_u, radius),
            reference_uv,
            orientation: ShapeOrientation::Forward,
        })
    }

    /// Construct a toroidal chart with `major_radius > minor_radius > 0`.
    pub fn torus(
        frame: Plane,
        major_radius: f64,
        minor_radius: f64,
        bounds: UvBounds,
    ) -> std::result::Result<Self, UvOffsetError> {
        if !major_radius.is_finite()
            || !minor_radius.is_finite()
            || minor_radius <= TOLERANCE
            || major_radius <= minor_radius + TOLERANCE
        {
            return Err(UvOffsetError::Kernel(
                "torus requires major_radius > minor_radius > 0".into(),
            ));
        }
        let reference_uv = bounds.center();
        let stretch_u = (major_radius + minor_radius * reference_uv.1.cos()).abs();
        Ok(Self {
            kind: ChartKind::Torus {
                frame,
                major_radius,
                minor_radius,
            },
            bounds,
            u_period: Some(PeriodSpec::new(PeriodAxis::U, 0.0, TAU)),
            v_period: Some(PeriodSpec::new(PeriodAxis::V, 0.0, TAU)),
            stretch: (stretch_u, minor_radius),
            reference_uv,
            orientation: ShapeOrientation::Forward,
        })
    }

    /// Construct a freeform B-spline (or general non-analytic) chart.
    pub fn freeform_bspline(
        u_degree: i32,
        v_degree: i32,
        u_periodic: bool,
        v_periodic: bool,
        bounds: UvBounds,
        stretch: (f64, f64),
        reference_uv: (f64, f64),
    ) -> Self {
        let u_period =
            u_periodic.then(|| PeriodSpec::new(PeriodAxis::U, bounds.u_min, bounds.u_span()));
        let v_period =
            v_periodic.then(|| PeriodSpec::new(PeriodAxis::V, bounds.v_min, bounds.v_span()));
        Self {
            kind: ChartKind::FreeformBSpline {
                u_degree,
                v_degree,
                u_periodic,
                v_periodic,
                geom_type: GeomType::BSpline,
            },
            bounds,
            u_period,
            v_period,
            stretch: (stretch.0.max(TOLERANCE), stretch.1.max(TOLERANCE)),
            reference_uv,
            orientation: ShapeOrientation::Forward,
        }
    }

    /// Introspect an OCCT [`Face`] and build its differential-geometry [`Chart`].
    pub fn from_face(face: &Face) -> Result<Self> {
        let raw = face.try_as_occt()?;
        let surf_int = geom::face_surface_type(raw).map_err(B123dError::occt)?;
        let geom_type = GeomType::from_occt_surface_int(surf_int).unwrap_or(GeomType::Other);
        let surface = geom::face_geom_surface(raw).map_err(B123dError::occt)?;
        let surf_bounds = geom::geom_surface_bounds(&surface).map_err(B123dError::occt)?;
        let bounds = extract_face_uv_bounds(raw, surf_bounds)?;
        let reference_uv = bounds.center();
        let orientation = face.shape_orientation();

        let evaluator = OcctSurfaceEvaluator::new(&surface, Some(bounds));
        let jet = evaluator.evaluate_jet(reference_uv.0, reference_uv.1)?;
        let metric = jet.metric();
        let stretch = metric.stretch();
        let frame = jet
            .tangent_frame()
            .ok()
            .and_then(|tf| Plane::new(jet.point, Some(tf.tangent_u), tf.normal).ok())
            .unwrap_or(Plane::XY);

        let mut chart = match geom_type {
            GeomType::Plane => Self::plane(frame, bounds),
            GeomType::Cylinder => {
                let radius = stretch.0;
                let mut c = Self::cylinder(frame, radius, bounds)?;
                c.u_period = Some(PeriodSpec::new(PeriodAxis::U, surf_bounds[0], TAU));
                c
            }
            GeomType::Cone => {
                let (u0, v0) = reference_uv;
                let h = choose_fd_step(v0, bounds.v_min, bounds.v_max);
                let jet_lo = evaluator.evaluate_jet(u0, v0 - h)?;
                let jet_hi = evaluator.evaluate_jet(u0, v0 + h)?;
                let r_mid = jet.s_u.length();
                let dr_dv = (jet_hi.s_u.length() - jet_lo.s_u.length()) / (2.0 * h);
                let sin_a = dr_dv.clamp(-1.0 + 1e-12, 1.0 - 1e-12);
                let semi_angle = sin_a.asin();
                let ref_radius = (r_mid - v0 * sin_a).max(0.0);
                let mut c = Self::cone(frame, ref_radius, semi_angle, bounds)?;
                c.u_period = Some(PeriodSpec::new(PeriodAxis::U, surf_bounds[0], TAU));
                c
            }
            GeomType::Sphere => {
                let radius = stretch.1;
                let mut c = Self::sphere(frame, radius, bounds)?;
                c.u_period = Some(PeriodSpec::new(PeriodAxis::U, surf_bounds[0], TAU));
                c
            }
            GeomType::Torus => {
                let minor_radius = stretch.1;
                let major_radius = (stretch.0 - minor_radius * reference_uv.1.cos()).abs();
                let mut c = Self::torus(frame, major_radius, minor_radius, bounds)?;
                c.u_period = Some(PeriodSpec::new(PeriodAxis::U, surf_bounds[0], TAU));
                c.v_period = Some(PeriodSpec::new(PeriodAxis::V, surf_bounds[2], TAU));
                c
            }
            GeomType::BSpline => {
                let info =
                    shape_clean_gordon::bspline_surface_info(&surface).map_err(B123dError::occt)?;
                Self::freeform_bspline(
                    info.u_degree,
                    info.v_degree,
                    info.u_periodic,
                    info.v_periodic,
                    bounds,
                    stretch,
                    reference_uv,
                )
            }
            other => Self {
                kind: ChartKind::FreeformBSpline {
                    u_degree: 0,
                    v_degree: 0,
                    u_periodic: false,
                    v_periodic: false,
                    geom_type: other,
                },
                bounds,
                u_period: None,
                v_period: None,
                stretch: (stretch.0.max(TOLERANCE), stretch.1.max(TOLERANCE)),
                reference_uv,
                orientation,
            },
        };
        chart.orientation = orientation;
        chart.reference_uv = reference_uv;
        Ok(chart)
    }

    /// Surface [`GeomType`] corresponding to this chart.
    #[inline]
    pub const fn geom_type(&self) -> GeomType {
        match self.kind {
            ChartKind::Plane { .. } => GeomType::Plane,
            ChartKind::Cylinder { .. } => GeomType::Cylinder,
            ChartKind::Cone { .. } => GeomType::Cone,
            ChartKind::Sphere { .. } => GeomType::Sphere,
            ChartKind::Torus { .. } => GeomType::Torus,
            ChartKind::FreeformBSpline { geom_type, .. } => geom_type,
        }
    }

    /// Returns `true` if this surface unrolls onto a plane without metric
    /// distortion (`Plane`, `Cylinder`, `Cone`).
    #[inline]
    pub const fn is_developable(&self) -> bool {
        matches!(
            self.kind,
            ChartKind::Plane { .. } | ChartKind::Cylinder { .. } | ChartKind::Cone { .. }
        )
    }

    /// Active periodic directions on this chart (0, 1, or 2 entries).
    pub fn periods(&self) -> Vec<PeriodSpec> {
        let mut out = Vec::with_capacity(2);
        if let Some(p) = self.u_period {
            out.push(p);
        }
        if let Some(p) = self.v_period {
            out.push(p);
        }
        out
    }

    /// Returns `true` if the face's `u` domain spans a complete period.
    #[inline]
    pub fn wraps_full_u_turn(&self) -> bool {
        self.u_period
            .is_some_and(|p| p.spans_full_period(self.bounds.u_span()))
    }

    /// Returns `true` if the face's `v` domain spans a complete period.
    #[inline]
    pub fn wraps_full_v_turn(&self) -> bool {
        self.v_period
            .is_some_and(|p| p.spans_full_period(self.bounds.v_span()))
    }

    /// Map `(u, v)` onto the metric-stretched work plane `(u * s_u, v * s_v, 0)`.
    ///
    /// Exact Rust port of upstream `_Chart.work`.
    #[inline]
    pub fn work_point(&self, u: f64, v: f64) -> Vector {
        Vector::from_vec2(u * self.stretch.0, v * self.stretch.1)
    }

    /// Inverse of [`Self::work_point`]: convert work-plane `(x, y)` back to `(u, v)`.
    #[inline]
    pub fn uv_from_work(&self, x: f64, y: f64) -> (f64, f64) {
        (x / self.stretch.0, y / self.stretch.1)
    }

    /// Diagonal 4×4 affine matrix mapping UV plane `(u, v, 0)` to work-plane
    /// lengths `(u * stretch_u, v * stretch_v, 0)`.
    #[inline]
    pub fn to_work_matrix(&self) -> Matrix {
        Matrix::from_rows_3x4([
            [self.stretch.0, 0.0, 0.0, 0.0],
            [0.0, self.stretch.1, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ])
    }

    /// Diagonal 4×4 affine matrix mapping work-plane lengths `(x, y, 0)` back
    /// to `(u, v, 0)`.
    pub fn to_uv_matrix(&self) -> std::result::Result<Matrix, UvOffsetError> {
        if self.stretch.0 <= TOLERANCE * 1e-6 || self.stretch.1 <= TOLERANCE * 1e-6 {
            return Err(UvOffsetError::DegenerateMetric {
                e: self.stretch.0 * self.stretch.0,
                f: 0.0,
                g: self.stretch.1 * self.stretch.1,
            });
        }
        Ok(Matrix::from_rows_3x4([
            [1.0 / self.stretch.0, 0.0, 0.0, 0.0],
            [0.0, 1.0 / self.stretch.1, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]))
    }

    /// Wrap `(u, v)` into the fundamental period of any periodic parameter axes.
    #[inline]
    pub fn wrap_uv(&self, u: f64, v: f64) -> (f64, f64) {
        let wu = match self.u_period {
            Some(p) => p.wrap(u),
            None => u,
        };
        let wv = match self.v_period {
            Some(p) => p.wrap(v),
            None => v,
        };
        (wu, wv)
    }

    /// Closed-form second-order surface evaluation for analytic charts.
    ///
    /// Returns `None` for [`ChartKind::FreeformBSpline`], which must be
    /// evaluated through [`OcctSurfaceEvaluator`].
    pub fn evaluate_analytic(&self, u: f64, v: f64) -> Option<SurfaceJet> {
        match &self.kind {
            ChartKind::Plane { frame } => Some(SurfaceJet {
                point: frame.origin + frame.x_dir * u + frame.y_dir * v,
                s_u: frame.x_dir,
                s_v: frame.y_dir,
                s_uu: Vector::ZERO,
                s_uv: Vector::ZERO,
                s_vv: Vector::ZERO,
            }),
            ChartKind::Cylinder { frame, radius } => {
                let (su, cu) = u.sin_cos();
                let radial = frame.x_dir * cu + frame.y_dir * su;
                let tang_u = -frame.x_dir * su + frame.y_dir * cu;
                Some(SurfaceJet {
                    point: frame.origin + radial * *radius + frame.z_dir * v,
                    s_u: tang_u * *radius,
                    s_v: frame.z_dir,
                    s_uu: -radial * *radius,
                    s_uv: Vector::ZERO,
                    s_vv: Vector::ZERO,
                })
            }
            ChartKind::Cone {
                frame,
                ref_radius,
                semi_angle,
                ..
            } => {
                let (su, cu) = u.sin_cos();
                let (sa, ca) = semi_angle.sin_cos();
                let rho = *ref_radius + v * sa;
                let radial = frame.x_dir * cu + frame.y_dir * su;
                let tang_u = -frame.x_dir * su + frame.y_dir * cu;
                Some(SurfaceJet {
                    point: frame.origin + radial * rho + frame.z_dir * (v * ca),
                    s_u: tang_u * rho,
                    s_v: radial * sa + frame.z_dir * ca,
                    s_uu: -radial * rho,
                    s_uv: tang_u * sa,
                    s_vv: Vector::ZERO,
                })
            }
            ChartKind::Sphere { frame, radius } => {
                let (su, cu) = u.sin_cos();
                let (sv, cv) = v.sin_cos();
                let radial_xy = frame.x_dir * cu + frame.y_dir * su;
                let tang_u = -frame.x_dir * su + frame.y_dir * cu;
                let unit_pos = radial_xy * cv + frame.z_dir * sv;
                Some(SurfaceJet {
                    point: frame.origin + unit_pos * *radius,
                    s_u: tang_u * (*radius * cv),
                    s_v: (-radial_xy * sv + frame.z_dir * cv) * *radius,
                    s_uu: -radial_xy * (*radius * cv),
                    s_uv: -tang_u * (*radius * sv),
                    s_vv: -unit_pos * *radius,
                })
            }
            ChartKind::Torus {
                frame,
                major_radius,
                minor_radius,
            } => {
                let (su, cu) = u.sin_cos();
                let (sv, cv) = v.sin_cos();
                let rho = *major_radius + *minor_radius * cv;
                let radial_xy = frame.x_dir * cu + frame.y_dir * su;
                let tang_u = -frame.x_dir * su + frame.y_dir * cu;
                Some(SurfaceJet {
                    point: frame.origin + radial_xy * rho + frame.z_dir * (*minor_radius * sv),
                    s_u: tang_u * rho,
                    s_v: (-radial_xy * sv + frame.z_dir * cv) * *minor_radius,
                    s_uu: -radial_xy * rho,
                    s_uv: -tang_u * (*minor_radius * sv),
                    s_vv: (-radial_xy * cv - frame.z_dir * sv) * *minor_radius,
                })
            }
            ChartKind::FreeformBSpline { .. } => None,
        }
    }

    /// Evaluate a full [`Sample`] analytically on this chart.
    pub fn sample_analytic(&self, u: f64, v: f64) -> std::result::Result<Sample, UvOffsetError> {
        let jet = self
            .evaluate_analytic(u, v)
            .ok_or_else(|| UvOffsetError::UnsupportedSurface(self.geom_type()))?;
        Sample::from_jet((u, v), &jet)
    }

    /// Intrinsic surface distance from `(u, v)` to the nearest cone apex or
    /// spherical pole, or `None` if this surface class has no point singularity.
    pub fn distance_to_nearest_singularity(&self, _u: f64, v: f64) -> Option<f64> {
        match &self.kind {
            ChartKind::Cone { v_apex, .. } => Some((v - *v_apex).abs()),
            ChartKind::Sphere { radius, .. } => Some((*radius) * (FRAC_PI_2 - v.abs()).max(0.0)),
            _ => None,
        }
    }

    /// Returns `true` if `(u, v)` lies within `tolerance` of an apex or pole.
    #[inline]
    pub fn is_near_singularity(&self, u: f64, v: f64, tolerance: f64) -> bool {
        is_near_apex(self, u, v, tolerance)
    }
}

/// Abstract surface evaluator consumed by Wave 2B geodesic ODE integrators and
/// adaptive samplers, unified across analytic [`Chart`]s and OCCT surfaces.
pub trait SurfaceEvaluator {
    /// Evaluate position and first/second partial derivatives at `(u, v)`.
    fn evaluate_jet(&self, u: f64, v: f64) -> std::result::Result<SurfaceJet, UvOffsetError>;
}

impl SurfaceEvaluator for Chart {
    fn evaluate_jet(&self, u: f64, v: f64) -> std::result::Result<SurfaceJet, UvOffsetError> {
        self.evaluate_analytic(u, v)
            .ok_or_else(|| UvOffsetError::UnsupportedSurface(self.geom_type()))
    }
}

/// OCCT-backed [`SurfaceEvaluator`] using central finite differences around
/// `geom_surface_value` for D1/D2 derivatives.
pub struct OcctSurfaceEvaluator<'a> {
    surface: &'a OcctGeomSurface,
    bounds: Option<UvBounds>,
}

impl<'a> OcctSurfaceEvaluator<'a> {
    /// Wrap a borrowed [`OcctGeomSurface`] with optional parameter domain bounds.
    #[inline]
    pub const fn new(surface: &'a OcctGeomSurface, bounds: Option<UvBounds>) -> Self {
        Self { surface, bounds }
    }

    fn eval_point(&self, u: f64, v: f64) -> std::result::Result<Vector, UvOffsetError> {
        let p = geom::geom_surface_value(self.surface, u, v)
            .map_err(|e| UvOffsetError::Kernel(e.to_string()))?;
        Ok(Vector::new(p[0], p[1], p[2]))
    }
}

impl SurfaceEvaluator for OcctSurfaceEvaluator<'_> {
    fn evaluate_jet(&self, u: f64, v: f64) -> std::result::Result<SurfaceJet, UvOffsetError> {
        let (hu, hv) = match self.bounds {
            Some(b) => (
                choose_fd_step(u, b.u_min, b.u_max),
                choose_fd_step(v, b.v_min, b.v_max),
            ),
            None => (FINITE_DIFF_STEP, FINITE_DIFF_STEP),
        };
        let p00 = self.eval_point(u, v)?;
        let p_pu = self.eval_point(u + hu, v)?;
        let p_mu = self.eval_point(u - hu, v)?;
        let p_pv = self.eval_point(u, v + hv)?;
        let p_mv = self.eval_point(u, v - hv)?;
        let p_pp = self.eval_point(u + hu, v + hv)?;
        let p_pm = self.eval_point(u + hu, v - hv)?;
        let p_mp = self.eval_point(u - hu, v + hv)?;
        let p_mm = self.eval_point(u - hu, v - hv)?;

        let s_u = (p_pu - p_mu) / (2.0 * hu);
        let s_v = (p_pv - p_mv) / (2.0 * hv);
        let s_uu = (p_pu - p00 * 2.0 + p_mu) / (hu * hu);
        let s_vv = (p_pv - p00 * 2.0 + p_mv) / (hv * hv);
        let s_uv = (p_pp - p_pm - p_mp + p_mm) / (4.0 * hu * hv);

        Ok(SurfaceJet {
            point: p00,
            s_u,
            s_v,
            s_uu,
            s_uv,
            s_vv,
        })
    }
}

// ---------------------------------------------------------------------------
// `Sector` (angular/parametric domain patch with seam handling & apex guards)
// ---------------------------------------------------------------------------

/// Angular/parametric domain patch on the flat unrolling plane (especially the
/// circular sector about an unrolled cone's apex) with seam wrapping and apex
/// clearance guards.
///
/// Mirrors and extends upstream `uv_offset._Sector`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sector {
    /// Flat-plane apex position `(x, y, 0)`.
    pub apex: Vector,
    /// Unit direction in XY from `apex` toward the middle of the face.
    pub centre: Vector,
    /// Total sector angle (radians) of one full turn of the cone (`2π |sin α|`),
    /// or `2π` for non-conical angular domains.
    pub turn: f64,
    /// Parametric `u` range `[u_min, u_max]` of the patch.
    pub u_range: (f64, f64),
    /// Parametric `v` range `[v_min, v_max]` of the patch.
    pub v_range: (f64, f64),
    /// Apex `v` parameter when this sector represents a cone.
    pub v_apex: Option<f64>,
    /// `+1.0` when distance from the apex increases with `v`, `-1.0` otherwise.
    pub v_sign: f64,
    /// Seam periodicity along `u` (typically `Some(2π)`).
    pub u_period: Option<f64>,
    /// Whether the patch wraps all the way around a periodic seam.
    pub wraps_full_turn: bool,
}

impl Sector {
    /// Construct a conical unrolling [`Sector`].
    #[allow(clippy::too_many_arguments)]
    pub fn new_cone(
        apex: Vector,
        centre: Vector,
        semi_angle: f64,
        u_range: (f64, f64),
        v_range: (f64, f64),
        v_apex: f64,
        v_sign: f64,
    ) -> std::result::Result<Self, UvOffsetError> {
        let centre_xy = Vector::from_vec2(centre.x, centre.y)
            .try_normalized()
            .map_err(|e| UvOffsetError::Kernel(e.to_string()))?;
        let scale = semi_angle.sin().abs();
        if !scale.is_finite() || scale <= 1e-12 {
            return Err(UvOffsetError::Kernel(
                "cone sector requires non-zero |sin(semi_angle)|".into(),
            ));
        }
        let turn = TAU * scale;
        let u_span = (u_range.1 - u_range.0).abs();
        let furthest = ((v_range.0 - v_apex) * v_sign)
            .max((v_range.1 - v_apex) * v_sign)
            .max(0.0);
        let wraps_full_turn = (u_span - TAU).abs() * scale * furthest <= AT_START;
        Ok(Self {
            apex: Vector::from_vec2(apex.x, apex.y),
            centre: centre_xy,
            turn,
            u_range,
            v_range,
            v_apex: Some(v_apex),
            v_sign: if v_sign >= 0.0 { 1.0 } else { -1.0 },
            u_period: Some(TAU),
            wraps_full_turn,
        })
    }

    /// Construct a [`Sector`] from a [`Chart`] (conical or general periodic patch).
    pub fn from_chart(
        chart: &Chart,
        apex: Vector,
        centre: Vector,
    ) -> std::result::Result<Self, UvOffsetError> {
        match chart.kind {
            ChartKind::Cone {
                semi_angle,
                v_apex,
                sign,
                ..
            } => Self::new_cone(
                apex,
                centre,
                semi_angle,
                (chart.bounds.u_min, chart.bounds.u_max),
                (chart.bounds.v_min, chart.bounds.v_max),
                v_apex,
                sign,
            ),
            _ => {
                let centre_xy = Vector::from_vec2(centre.x, centre.y)
                    .try_normalized()
                    .unwrap_or(Vector::X);
                Ok(Self {
                    apex: Vector::from_vec2(apex.x, apex.y),
                    centre: centre_xy,
                    turn: chart.u_period.map_or(TAU, |p| p.period),
                    u_range: (chart.bounds.u_min, chart.bounds.u_max),
                    v_range: (chart.bounds.v_min, chart.bounds.v_max),
                    v_apex: None,
                    v_sign: 1.0,
                    u_period: chart.u_period.map(|p| p.period),
                    wraps_full_turn: chart.wraps_full_u_turn(),
                })
            }
        }
    }

    /// Signed anticlockwise angle (radians in `(-π, π]`) of a flat point about
    /// `self.apex`, measured from `self.centre`.
    ///
    /// Exact Rust port of upstream `_Sector.angle`.
    #[inline]
    pub fn angle(&self, point: Vector) -> f64 {
        let offset = Vector::from_vec2(point.x - self.apex.x, point.y - self.apex.y);
        self.centre.cross(offset).z.atan2(self.centre.dot(offset))
    }

    /// Vertices `[apex, rim_0, ..., rim_n]` of a flat wedge polygon spanning
    /// angles `[low, high]` about `self.apex` and reaching at least `radius`
    /// everywhere (with chord compensation `radius / cos(step / 2)`).
    ///
    /// Exact Rust port of upstream `_Sector.wedge`.
    pub fn wedge_polygon(
        &self,
        low: f64,
        high: f64,
        radius: f64,
    ) -> std::result::Result<Vec<Vector>, UvOffsetError> {
        if !low.is_finite() || !high.is_finite() || high <= low {
            return Err(UvOffsetError::Kernel(format!(
                "invalid sector wedge angular range [{low}, {high}]"
            )));
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Err(UvOffsetError::Kernel(format!(
                "sector wedge radius must be finite and positive, got {radius}"
            )));
        }
        let steps = (((high - low) / (PI / 6.0)).ceil() as usize).max(1);
        let step = (high - low) / (steps as f64);
        let side = Vector::from_vec2(-self.centre.y, self.centre.x);
        let reach = radius / (0.5 * step).cos();
        let mut pts = Vec::with_capacity(steps + 2);
        pts.push(self.apex);
        for i in 0..=steps {
            let theta = low + (i as f64) * step;
            let (s, c) = theta.sin_cos();
            pts.push(self.apex + (self.centre * c + side * s) * reach);
        }
        Ok(pts)
    }

    /// Rotate a flat point by `turns * self.turn` radians anticlockwise about `self.apex`.
    ///
    /// Point-level counterpart of upstream `_Sector.turned`.
    #[inline]
    pub fn rotate_point(&self, point: Vector, turns: i32) -> Vector {
        let theta = f64::from(turns) * self.turn;
        let (s, c) = theta.sin_cos();
        let dx = point.x - self.apex.x;
        let dy = point.y - self.apex.y;
        Vector::new(
            self.apex.x + c * dx - s * dy,
            self.apex.y + s * dx + c * dy,
            point.z,
        )
    }

    /// Signed distance along the generatrix from the cone apex to the nearer
    /// `v` boundary of the sector (`None` for non-conical patches).
    #[inline]
    pub fn nearest_apex_distance(&self) -> Option<f64> {
        let v_apex = self.v_apex?;
        let d0 = (self.v_range.0 - v_apex) * self.v_sign;
        let d1 = (self.v_range.1 - v_apex) * self.v_sign;
        Some(d0.min(d1))
    }

    /// Signed distance along the generatrix from the cone apex to the farther
    /// `v` boundary of the sector (`None` for non-conical patches).
    #[inline]
    pub fn furthest_apex_distance(&self) -> Option<f64> {
        let v_apex = self.v_apex?;
        let d0 = (self.v_range.0 - v_apex) * self.v_sign;
        let d1 = (self.v_range.1 - v_apex) * self.v_sign;
        Some(d0.max(d1))
    }

    /// Guard against faces that reach the cone apex or positive offsets that
    /// push the boundary into the apex.
    pub fn guard_apex(
        &self,
        offset: f64,
        tolerance: f64,
    ) -> std::result::Result<(), UvOffsetError> {
        let Some(nearest) = self.nearest_apex_distance() else {
            return Ok(());
        };
        if nearest <= tolerance {
            return Err(UvOffsetError::ReachesApex {
                distance_to_apex: nearest,
                offset,
                tolerance,
            });
        }
        if offset > 0.0 && offset >= nearest - tolerance {
            return Err(UvOffsetError::ReachesApex {
                distance_to_apex: nearest,
                offset,
                tolerance,
            });
        }
        Ok(())
    }

    /// Compute the angular half-width `beside` (radians) of neighbouring cone
    /// turns required beside a full-turn sector for an offset of `offset`.
    ///
    /// Exact Rust port of upstream `uv_offset._offset_round_cone`'s room check:
    /// returns `Err(`[`NoRoom`]`)` if `1.5 * |offset| / nearest >= 1` or if the
    /// required angle exceeds `(2π - SHORT_OF_A_CIRCLE - turn) / 2`.
    pub fn neighbour_half_angle(&self, offset: f64) -> std::result::Result<f64, NoRoom> {
        let Some(nearest) = self.nearest_apex_distance() else {
            return Ok(NEIGHBOUR_ARC);
        };
        if nearest <= TOLERANCE {
            return Err(NoRoom::near_apex(offset, nearest));
        }
        let ratio = 1.5 * offset.abs() / nearest;
        if ratio >= 1.0 {
            return Err(NoRoom::near_apex(offset, nearest));
        }
        let spare = 0.5 * (TAU - SHORT_OF_A_CIRCLE - self.turn);
        if spare <= 0.0 {
            return Err(NoRoom::cone_angular_limit(ratio.asin(), spare.max(0.0)));
        }
        let beside = ratio.asin().max(NEIGHBOUR_ARC.min(spare));
        if beside > spare {
            return Err(NoRoom::cone_angular_limit(beside, spare));
        }
        Ok(beside)
    }

    /// Number of periodic copies needed on each side of the seam for an offset
    /// of magnitude `|offset|`.
    pub fn seam_turns_needed(&self, offset: f64) -> usize {
        if let Ok(beside) = self.neighbour_half_angle(offset) {
            if self.turn > TOLERANCE {
                return (beside / self.turn).ceil().max(1.0) as usize;
            }
        }
        1
    }

    /// Returns `true` if `u_range` crosses a seam multiple of `u_period`
    /// (touching a seam within `MEETING_TOL` is not considered crossing).
    pub fn crosses_seam(&self) -> bool {
        let Some(period) = self.u_period else {
            return false;
        };
        if period <= 0.0 {
            return false;
        }
        let low = self.u_range.0.min(self.u_range.1);
        let high = self.u_range.0.max(self.u_range.1);
        let k_start = (low / period).ceil() as i64;
        let k_end = (high / period).floor() as i64;
        (k_start..=k_end).any(|k| {
            let seam = (k as f64) * period;
            low + MEETING_TOL < seam && seam < high - MEETING_TOL
        })
    }

    /// Wrap a `u` parameter into `[0, period)` using this sector's `u_period`.
    #[inline]
    pub fn wrap_u(&self, u: f64) -> f64 {
        match self.u_period {
            Some(period) => wrap_periodic_u(u, 0.0, period),
            None => u,
        }
    }
}

// ---------------------------------------------------------------------------
// Core intrinsic metric & geometry helpers
// ---------------------------------------------------------------------------

/// Compute the surface first fundamental form `(E, F, G)` from partial
/// derivatives `S_u` and `S_v`.
#[inline]
pub fn first_fundamental_form(s_u: Vector, s_v: Vector) -> FirstFundamentalForm {
    FirstFundamentalForm::from_partials(s_u, s_v)
}

/// Compute the intrinsic arc-length scale factor `ds / dt = sqrt(E du² + 2 F du dv + G dv²)`
/// for parametric tangent `(du, dv)` under `metric`.
///
/// Rejects singular/degenerate metrics and non-finite tangent inputs.
pub fn geodesic_step_scale(
    metric: &FirstFundamentalForm,
    du: f64,
    dv: f64,
) -> std::result::Result<f64, UvOffsetError> {
    if metric.is_degenerate() {
        return Err(UvOffsetError::DegenerateMetric {
            e: metric.e,
            f: metric.f,
            g: metric.g,
        });
    }
    if !du.is_finite() || !dv.is_finite() {
        return Err(UvOffsetError::InvalidOffset {
            offset: f64::NAN,
            reason: "parametric direction (du, dv) must be finite".into(),
        });
    }
    Ok(metric.norm(du, dv))
}

/// Scale a parametric direction `dir_uv = (du, dv)` so that its intrinsic
/// surface displacement has arc length `arc_length`.
pub fn uv_step_for_arc_length(
    metric: &FirstFundamentalForm,
    dir_uv: (f64, f64),
    arc_length: f64,
) -> std::result::Result<(f64, f64), UvOffsetError> {
    if !arc_length.is_finite() {
        return Err(UvOffsetError::InvalidOffset {
            offset: arc_length,
            reason: "arc_length must be finite".into(),
        });
    }
    let scale = geodesic_step_scale(metric, dir_uv.0, dir_uv.1)?;
    if scale <= TOLERANCE * 1e-6 {
        return Err(UvOffsetError::DegenerateMetric {
            e: metric.e,
            f: metric.f,
            g: metric.g,
        });
    }
    let factor = arc_length / scale;
    Ok((dir_uv.0 * factor, dir_uv.1 * factor))
}

/// Wrap periodic parameter `u` into the half-open fundamental period
/// `[u_start, u_start + period)`.
///
/// If `period` is non-positive or non-finite, `u` is returned unchanged.
#[inline]
pub fn wrap_periodic_u(u: f64, u_start: f64, period: f64) -> f64 {
    if !u.is_finite() || !u_start.is_finite() || !period.is_finite() || period <= 0.0 {
        return u;
    }
    let wrapped = (u - u_start).rem_euclid(period) + u_start;
    // Guard floating-point edge case where `(u_start - eps) -> u_start + period`.
    if wrapped >= u_start + period {
        u_start
    } else {
        wrapped
    }
}

/// Returns `true` if `(u, v)` on `chart` lies within `tolerance` of a cone apex,
/// spherical pole, or degenerate surface metric point.
pub fn is_near_apex(chart: &Chart, u: f64, v: f64, tolerance: f64) -> bool {
    let tol = tolerance.max(TOLERANCE);
    match &chart.kind {
        ChartKind::Cone { v_apex, .. } => (v - *v_apex).abs() <= tol,
        ChartKind::Sphere { radius, .. } => {
            let pole_dist = (*radius) * (FRAC_PI_2 - v.abs()).max(0.0);
            pole_dist <= tol
        }
        ChartKind::Plane { .. } | ChartKind::Cylinder { .. } | ChartKind::Torus { .. } => chart
            .evaluate_analytic(u, v)
            .is_none_or(|jet| jet.metric().is_degenerate()),
        ChartKind::FreeformBSpline { .. } => false,
    }
}

/// Validate `offset` and `tolerance` against a [`Chart`]'s differential-geometry
/// domain, singularity, and periodicity invariants before executing an offset.
pub fn validate_offset_distance(
    chart: &Chart,
    offset: f64,
    tolerance: f64,
) -> std::result::Result<(), UvOffsetError> {
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(UvOffsetError::InvalidTolerance(tolerance));
    }
    if !offset.is_finite() {
        return Err(UvOffsetError::InvalidOffset {
            offset,
            reason: "offset distance must be finite".into(),
        });
    }
    if offset == 0.0 {
        return Ok(());
    }

    match &chart.kind {
        ChartKind::Cone {
            semi_angle,
            v_apex,
            sign,
            ..
        } => {
            let sector = Sector::new_cone(
                Vector::ZERO,
                Vector::X,
                *semi_angle,
                (chart.bounds.u_min, chart.bounds.u_max),
                (chart.bounds.v_min, chart.bounds.v_max),
                *v_apex,
                *sign,
            )?;
            sector.guard_apex(offset, tolerance)?;
            if offset < 0.0 && chart.bounds.is_v_bounded() {
                let slant_span = chart.bounds.v_span();
                if slant_span > 0.0 && -offset >= 0.5 * slant_span {
                    return Err(UvOffsetError::EmptyResult { offset });
                }
            }
            if sector.wraps_full_turn {
                sector.neighbour_half_angle(offset)?;
            }
        }
        ChartKind::Sphere { radius, .. } => {
            let max_abs_v = chart.bounds.v_min.abs().max(chart.bounds.v_max.abs());
            let pole_dist = (*radius) * (FRAC_PI_2 - max_abs_v).max(0.0);
            if pole_dist <= tolerance || (offset > 0.0 && offset >= pole_dist - tolerance) {
                let v_near = if chart.bounds.v_max.abs() >= chart.bounds.v_min.abs() {
                    chart.bounds.v_max
                } else {
                    chart.bounds.v_min
                };
                let det = chart
                    .evaluate_analytic(chart.reference_uv.0, v_near)
                    .map_or(0.0, |j| j.metric().determinant());
                return Err(UvOffsetError::ReachesPole {
                    u: chart.reference_uv.0,
                    v: v_near,
                    metric_det: det,
                });
            }
            if offset < 0.0 && chart.bounds.is_v_bounded() {
                let meridian_span = (*radius) * chart.bounds.v_span();
                if meridian_span > 0.0 && -offset >= 0.5 * meridian_span {
                    return Err(UvOffsetError::EmptyResult { offset });
                }
            }
        }
        ChartKind::Cylinder { radius, .. } => {
            if offset < 0.0 {
                if chart.bounds.is_v_bounded() {
                    let h = chart.bounds.v_span();
                    if h > 0.0 && -offset >= 0.5 * h {
                        return Err(UvOffsetError::EmptyResult { offset });
                    }
                }
                if !chart.wraps_full_u_turn() && chart.bounds.is_u_bounded() {
                    let arc = (*radius) * chart.bounds.u_span();
                    if arc > 0.0 && -offset >= 0.5 * arc {
                        return Err(UvOffsetError::EmptyResult { offset });
                    }
                }
            }
        }
        ChartKind::Torus {
            major_radius,
            minor_radius,
            ..
        } => {
            if offset < 0.0 {
                if !chart.wraps_full_v_turn() && chart.bounds.is_v_bounded() {
                    let v_arc = (*minor_radius) * chart.bounds.v_span();
                    if v_arc > 0.0 && -offset >= 0.5 * v_arc {
                        return Err(UvOffsetError::EmptyResult { offset });
                    }
                }
                if !chart.wraps_full_u_turn() && chart.bounds.is_u_bounded() {
                    let max_r = *major_radius + *minor_radius;
                    let u_arc = max_r * chart.bounds.u_span();
                    if u_arc > 0.0 && -offset >= 0.5 * u_arc {
                        return Err(UvOffsetError::EmptyResult { offset });
                    }
                }
            }
        }
        ChartKind::Plane { .. } => {
            if offset < 0.0 {
                if chart.bounds.is_u_bounded() {
                    let u_len = chart.bounds.u_span() * chart.stretch.0;
                    if u_len > 0.0 && -offset >= 0.5 * u_len {
                        return Err(UvOffsetError::EmptyResult { offset });
                    }
                }
                if chart.bounds.is_v_bounded() {
                    let v_len = chart.bounds.v_span() * chart.stretch.1;
                    if v_len > 0.0 && -offset >= 0.5 * v_len {
                        return Err(UvOffsetError::EmptyResult { offset });
                    }
                }
            }
        }
        ChartKind::FreeformBSpline { .. } => {
            // General freeform faces are validated further during geodesic sampling.
        }
    }

    Ok(())
}

/// Returns `true` if the open 2D segment `(a0, a1)` strictly crosses `(b0, b1)`
/// in the XY plane (port of upstream `uv_offset._crossing`).
#[inline]
pub fn segments_cross_2d(a0: Vector, a1: Vector, b0: Vector, b1: Vector) -> bool {
    let side = |start: Vector, end: Vector, pt: Vector| -> f64 {
        (end.x - start.x) * (pt.y - start.y) - (end.y - start.y) * (pt.x - start.x)
    };
    side(a0, a1, b0) * side(a0, a1, b1) < 0.0 && side(b0, b1, a0) * side(b0, b1, a1) < 0.0
}

/// Centre and radius of the circle in the XY plane passing through three points,
/// or `None` when the three points are collinear (port of upstream `_circle`).
pub fn circle_through_three_points_2d(p0: Vector, p1: Vector, p2: Vector) -> Option<(Vector, f64)> {
    let one = Vector::from_vec2(p1.x - p0.x, p1.y - p0.y);
    let other = Vector::from_vec2(p2.x - p0.x, p2.y - p0.y);
    let twice_area = one.x * other.y - one.y * other.x;
    let max_len = one.length().max(other.length());
    if twice_area.abs() <= 1e-12 * max_len * max_len {
        return None;
    }
    let one_sq = one.x * one.x + one.y * one.y;
    let other_sq = other.x * other.x + other.y * other.y;
    let cx = p0.x + (other.y * one_sq - one.y * other_sq) / (2.0 * twice_area);
    let cy = p0.y + (one.x * other_sq - other.x * one_sq) / (2.0 * twice_area);
    let centre = Vector::from_vec2(cx, cy);
    Some((centre, (centre - Vector::from_vec2(p0.x, p0.y)).length()))
}

/// Necessary lower bound guaranteeing a face offset leaves non-zero area
/// (port of upstream `uv_offset._something_is_left`).
///
/// Growing always leaves material; shrinking leaves material whenever
/// `area > -offset * boundary_length`.
#[inline]
pub fn something_is_left(area: f64, boundary_length: f64, offset: f64) -> bool {
    if offset > 0.0 {
        return true;
    }
    area > -offset * boundary_length
}

// ---------------------------------------------------------------------------
// High-level UV offset API & analytic fast paths
// ---------------------------------------------------------------------------

/// Configuration options for surface-intrinsic UV offsetting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UvOffsetOptions {
    /// Corner transition style (`Kind::Arc` is required on non-developable surfaces).
    pub kind: Kind,
    /// Largest 3D approximation error allowed where curves must be interpolated.
    pub tolerance: f64,
}

impl Default for UvOffsetOptions {
    #[inline]
    fn default() -> Self {
        Self {
            kind: Kind::Arc,
            tolerance: DEFAULT_TOLERANCE,
        }
    }
}

impl UvOffsetOptions {
    /// Set the corner join [`Kind`].
    #[inline]
    pub const fn with_kind(mut self, kind: Kind) -> Self {
        self.kind = kind;
        self
    }

    /// Set the 3D interpolation tolerance.
    #[inline]
    pub const fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }
}

/// Offset a [`Face`] within its own carrier surface by signed geodesic distance
/// `offset` (positive grows, negative shrinks) with [`Kind::Arc`] corners.
///
/// Returns a single resulting [`Face`]. When an inward offset splits a concave
/// face into multiple disconnected faces, use [`uv_offset_face_with_options`] to
/// receive the full [`ShapeList<Face>`].
pub fn uv_offset_face(face: &Face, offset: f64, tolerance: f64) -> Result<Face> {
    let options = UvOffsetOptions::default().with_tolerance(tolerance);
    let faces = uv_offset_face_with_options(face, offset, options)?;
    match faces.len() {
        0 => Err(UvOffsetError::EmptyResult { offset }.into()),
        1 => Ok(faces.into_vec().remove(0)),
        n => Err(B123dError::topology_mismatch(
            "single Face",
            format!("{n} faces (use uv_offset_face_with_options for split offset results)"),
        )),
    }
}

/// Offset a [`Face`] within its own carrier surface with explicit
/// [`UvOffsetOptions`], returning all resulting faces as a [`ShapeList<Face>`].
///
/// Mirrors upstream `uv_offset.offset_face_2d`.
pub fn uv_offset_face_with_options(
    face: &Face,
    offset: f64,
    options: UvOffsetOptions,
) -> Result<ShapeList<Face>> {
    let _raw = face.try_as_occt()?;
    if !options.tolerance.is_finite() || options.tolerance <= 0.0 {
        return Err(UvOffsetError::InvalidTolerance(options.tolerance).into());
    }
    if !offset.is_finite() {
        return Err(UvOffsetError::InvalidOffset {
            offset,
            reason: "offset distance must be finite".into(),
        }
        .into());
    }
    // Fast path 0: zero offset returns an isolated copy of the input face.
    if offset.abs() <= TOLERANCE * 1e-3 {
        let copy = Face::try_from(face.deep_copy()?)?;
        return Ok(ShapeList::from(vec![copy]));
    }

    let chart = Chart::from_face(face)?;
    if !chart.is_developable() && options.kind != Kind::Arc {
        return Err(UvOffsetError::UnsupportedCornerKind {
            surface: chart.geom_type(),
            kind: options.kind,
        }
        .into());
    }

    // Validate singularity/domain invariants; allow NoRoom -> geodesic fallback
    // on cones when Kind::Arc is requested (matching upstream `_by_surface`).
    if let Err(err) = validate_offset_distance(&chart, offset, options.tolerance) {
        if !err.allows_geodesic_fallback(options.kind) {
            return Err(err.into());
        }
    }

    match &chart.kind {
        // Fast path 1: planar face via OCCT `BRepOffsetAPI_MakeOffset`.
        ChartKind::Plane { .. } => offset_planar_fast_path(face, offset, options),

        // Fast path 2: pure full-turn iso-parametric bands (no corners) or
        // inward/sharp iso-parametric cylindrical rectangles.
        ChartKind::Cylinder { radius, .. } => {
            if let Some(res) =
                try_offset_cylinder_iso_fast_path(face, &chart, *radius, offset, options)?
            {
                return Ok(ShapeList::from(vec![res]));
            }
            Err(B123dError::NotImplemented(
                "uv_offset::sampling (Wave 2B) required for general trimmed cylindrical faces",
            ))
        }
        ChartKind::Cone { .. } => {
            if let Some(res) =
                try_offset_full_turn_v_band_fast_path(face, &chart, offset, 1.0, options.tolerance)?
            {
                return Ok(ShapeList::from(vec![res]));
            }
            Err(B123dError::NotImplemented(
                "uv_offset::sampling (Wave 2B) required for general trimmed conical faces",
            ))
        }
        ChartKind::Sphere { radius, .. } => {
            if let Some(res) = try_offset_full_turn_v_band_fast_path(
                face,
                &chart,
                offset,
                *radius,
                options.tolerance,
            )? {
                return Ok(ShapeList::from(vec![res]));
            }
            Err(B123dError::NotImplemented(
                "uv_offset::sampling (Wave 2B) required for general trimmed spherical faces",
            ))
        }
        ChartKind::Torus { minor_radius, .. } => {
            if let Some(res) = try_offset_full_turn_v_band_fast_path(
                face,
                &chart,
                offset,
                *minor_radius,
                options.tolerance,
            )? {
                return Ok(ShapeList::from(vec![res]));
            }
            Err(B123dError::NotImplemented(
                "uv_offset::sampling (Wave 2B) required for general trimmed toroidal faces",
            ))
        }
        ChartKind::FreeformBSpline { .. } => Err(B123dError::NotImplemented(
            "uv_offset::sampling (Wave 2B) required for freeform B-spline UV offset",
        )),
    }
}

// ---------------------------------------------------------------------------
// Internal OCCT helpers & analytic fast paths
// ---------------------------------------------------------------------------

/// Choose a finite-difference step safely inside `[lo, hi]` when bounded.
fn choose_fd_step(val: f64, lo: f64, hi: f64) -> f64 {
    let mut h = FINITE_DIFF_STEP;
    if lo.is_finite()
        && hi.is_finite()
        && lo.abs() < UNBOUNDED_PARAM_LIMIT
        && hi.abs() < UNBOUNDED_PARAM_LIMIT
    {
        let margin = (val - lo).min(hi - val);
        if margin > 0.0 {
            h = h.min(0.25 * margin);
        }
    }
    h.max(1e-9)
}

/// Extract actual UV bounds of a [`Face`] from its edge pcurves, falling back
/// to sampled interior edge projections (for closed single-edge planar loops
/// such as disks) and carrier surface bounds when no bounded edges exist.
fn extract_face_uv_bounds(
    raw_face: &b123d_occt_sys::common::OcctShape,
    surf_bounds: [f64; 4],
) -> Result<UvBounds> {
    let edges_compound = topo_ds::shape_explore(
        raw_face,
        ShapeType::Edge.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;

    let nb_edges = topo_ds::compound_nb_children(&edges_compound);
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;

    for idx in 0..nb_edges {
        let edge = topo_ds::compound_get_child(&edges_compound, idx).map_err(B123dError::occt)?;
        let bound = fillet_offset::ffi::shape_analysis_edge_bound_uv(&edge, raw_face);
        if bound.valid {
            u_min = u_min.min(bound.first_u).min(bound.last_u);
            u_max = u_max.max(bound.first_u).max(bound.last_u);
            v_min = v_min.min(bound.first_v).min(bound.last_v);
            v_max = v_max.max(bound.first_v).max(bound.last_v);
        }
    }

    // Closed edges (e.g. a planar circular disk) share start and end UVs;
    // sample interior 3D points and project onto the carrier surface to recover
    // the full UV extent.
    let collapsed = !u_min.is_finite()
        || !v_min.is_finite()
        || (u_max - u_min) <= AT_START
        || (v_max - v_min) <= AT_START;
    if collapsed && nb_edges > 0 {
        if let Ok(surf) = geom::face_geom_surface(raw_face) {
            for idx in 0..nb_edges {
                let Ok(edge) = topo_ds::compound_get_child(&edges_compound, idx) else {
                    continue;
                };
                let (Ok(curve), Ok([t0, t1])) =
                    (geom::edge_geom_curve(&edge), geom::edge_curve_bounds(&edge))
                else {
                    continue;
                };
                for k in 1..8 {
                    let t = t0 + (t1 - t0) * (f64::from(k) / 8.0);
                    if let Ok(pt) = geom::geom_curve_value(&curve, t) {
                        if let Ok(proj) = geom::geom_project_point_on_surface(&surf, pt) {
                            if proj.found {
                                u_min = u_min.min(proj.u);
                                u_max = u_max.max(proj.u);
                                v_min = v_min.min(proj.v);
                                v_max = v_max.max(proj.v);
                            }
                        }
                    }
                }
            }
        }
    }

    if u_min.is_finite() && u_max.is_finite() && v_min.is_finite() && v_max.is_finite() {
        Ok(UvBounds::new(u_min, u_max, v_min, v_max))
    } else {
        Ok(UvBounds::new(
            surf_bounds[0],
            surf_bounds[1],
            surf_bounds[2],
            surf_bounds[3],
        ))
    }
}

/// Convert [`Kind`] to `b123d_occt_sys::fillet_offset::join_type` ordinal.
#[inline]
const fn kind_to_occt_join(kind: Kind) -> u8 {
    match kind {
        Kind::Arc => join_type::ARC,
        Kind::Tangent => join_type::TANGENT,
        Kind::Intersection => join_type::INTERSECTION,
    }
}

/// Planar analytic fast path powered by OCCT `BRepOffsetAPI_MakeOffset`.
fn offset_planar_fast_path(
    face: &Face,
    offset: f64,
    options: UvOffsetOptions,
) -> Result<ShapeList<Face>> {
    let raw = face.try_as_occt()?;
    let input_normal = face_reference_normal(raw)?;
    let extra = Shape::empty_compound();

    let algo_raw = match fillet_offset::ffi::make_offset_2d_face(
        raw,
        extra.as_occt(),
        offset,
        0.0,
        kind_to_occt_join(options.kind),
        false,
        false,
    ) {
        Ok(res) => res,
        Err(err) => {
            if offset < 0.0 {
                return Err(UvOffsetError::EmptyResult { offset }.into());
            }
            return Err(UvOffsetError::OffsetNotBuilt(err.to_string()).into());
        }
    };

    let algo = AlgoResult::from_raw(algo_raw);
    if algo.shape.is_null() || b123d_occt_sys::common::shape_is_null(&algo.shape) {
        return Err(UvOffsetError::EmptyResult { offset }.into());
    }

    let wires_compound = topo_ds::shape_explore(
        &algo.shape,
        ShapeType::Wire.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;

    let nb_wires = topo_ds::compound_nb_children(&wires_compound);
    let mut loop_faces: Vec<(f64, Face)> = Vec::with_capacity(nb_wires);

    for idx in 0..nb_wires {
        let wire = topo_ds::compound_get_child(&wires_compound, idx).map_err(B123dError::occt)?;
        let candidate_raw = match brep_builder::make_face_from_wire(&wire, true) {
            Ok(f) => f,
            Err(_) => continue,
        };
        let aligned = align_face_normal(candidate_raw, input_normal)?;
        let area = topo_ds::shape_surface_props(&aligned)
            .map_err(B123dError::occt)?
            .mass
            .abs();
        if area > NO_AREA {
            loop_faces.push((area, Face::from_raw_checked(aligned)?));
        }
    }

    if loop_faces.is_empty() {
        return Err(UvOffsetError::EmptyResult { offset }.into());
    }

    // Fast case: single closed wire produces one planar face directly.
    if loop_faces.len() == 1 {
        let (_, mut single) = loop_faces.remove(0);
        single.with_meta_from(face);
        return Ok(ShapeList::from(vec![single]));
    }

    // Multiple wires: sort descending by area and resolve nesting parity
    // (mirroring upstream `uv_offset._enclosed`).
    loop_faces.sort_by(|a, b| b.0.total_cmp(&a.0));
    let bool_opts = BoolOpOptions::default();
    let count = loop_faces.len();
    let mut parents: Vec<Vec<usize>> = vec![Vec::new(); count];

    for inner in 1..count {
        let inner_area = loop_faces[inner].0;
        for outer in 0..inner {
            if let Ok(common_raw) = brep_algo::ffi::brep_common(
                loop_faces[outer].1.as_occt(),
                loop_faces[inner].1.as_occt(),
                &bool_opts,
            ) {
                let common = AlgoResult::from_raw(common_raw);
                if !common.shape.is_null() && !b123d_occt_sys::common::shape_is_null(&common.shape)
                {
                    if let Ok(props) = topo_ds::shape_surface_props(&common.shape) {
                        if props.mass.abs() >= 0.5 * inner_area {
                            parents[inner].push(outer);
                        }
                    }
                }
            }
        }
    }

    let mut result_faces: Vec<Face> = Vec::new();
    for idx in 0..count {
        if parents[idx].len() % 2 == 1 {
            continue; // Hole boundary
        }
        let mut current = loop_faces[idx].1.clone();
        for inner in (idx + 1)..count {
            if parents[inner].last() == Some(&idx) {
                let cut_raw = brep_algo::ffi::brep_cut(
                    current.as_occt(),
                    loop_faces[inner].1.as_occt(),
                    &bool_opts,
                )
                .map_err(|e| UvOffsetError::OffsetNotBuilt(e.to_string()))?;
                let cut = AlgoResult::from_raw(cut_raw);
                let cut_faces = topo_ds::shape_explore(
                    &cut.shape,
                    ShapeType::Face.to_occt_int(),
                    ShapeType::Shape.to_occt_int(),
                )
                .map_err(B123dError::occt)?;
                if topo_ds::compound_nb_children(&cut_faces) >= 1 {
                    let f0 =
                        topo_ds::compound_get_child(&cut_faces, 0).map_err(B123dError::occt)?;
                    current = Face::from_raw_checked(align_face_normal(f0, input_normal)?)?;
                }
            }
        }
        current.with_meta_from(face);
        result_faces.push(current);
    }

    if result_faces.is_empty() {
        return Err(UvOffsetError::EmptyResult { offset }.into());
    }
    Ok(ShapeList::from(result_faces))
}

/// Analytic fast path for pure iso-parametric cylindrical faces:
/// - Full-turn cylindrical bands (`u_span ≈ 2π`): exact for any `offset` and `Kind`.
/// - Partial iso-rectangular patches: exact for inward offsets (`offset < 0`)
///   or sharp corners (`Kind::Intersection`), with seam clamping if growth wraps
///   all the way around.
fn try_offset_cylinder_iso_fast_path(
    face: &Face,
    chart: &Chart,
    radius: f64,
    offset: f64,
    options: UvOffsetOptions,
) -> Result<Option<Face>> {
    if let Some(band) =
        try_offset_full_turn_v_band_fast_path(face, chart, offset, 1.0, options.tolerance)?
    {
        return Ok(Some(band));
    }

    // Partial iso-rectangular cylinder patch (no corner rounding needed when
    // shrinking or when sharp intersection corners are requested).
    if offset > 0.0 && options.kind != Kind::Intersection {
        return Ok(None);
    }
    let raw = face.try_as_occt()?;
    if !is_pure_iso_rectangle_cylinder(raw, chart, radius)? {
        return Ok(None);
    }

    let du = offset / radius;
    let dv = offset;
    let new_v_min = chart.bounds.v_min - dv;
    let new_v_max = chart.bounds.v_max + dv;
    if new_v_max - new_v_min <= options.tolerance {
        return Err(UvOffsetError::EmptyResult { offset }.into());
    }

    let mut new_u_min = chart.bounds.u_min - du;
    let mut new_u_max = chart.bounds.u_max + du;
    if new_u_max - new_u_min <= options.tolerance / radius {
        return Err(UvOffsetError::EmptyResult { offset }.into());
    }
    if new_u_max - new_u_min >= TAU - AT_START {
        let u0 = chart.u_period.map_or(0.0, |p| p.start);
        new_u_min = u0;
        new_u_max = u0 + TAU;
    }

    let surf = geom::face_geom_surface(raw).map_err(B123dError::occt)?;
    let built = brep_builder::make_face_from_surface(
        &surf,
        new_u_min,
        new_u_max,
        new_v_min,
        new_v_max,
        options.tolerance.min(TOLERANCE),
    )
    .map_err(|e| UvOffsetError::OffsetNotBuilt(e.to_string()))?;
    let oriented = apply_face_orientation(built, chart.orientation);
    let mut out = Face::from_raw_checked(oriented)?;
    out.with_meta_from(face);
    Ok(Some(out))
}

/// Analytic fast path for full-turn iso-parametric bands (`u_span ≈ 2π`,
/// bounded solely by two `v = const` parallels and seam edges) on cylinders,
/// cones, spheres, and tori, where `v_speed = ‖S_v‖` is constant (`1.0` for
/// cylinder/cone, `R` for sphere, `r` for torus).
fn try_offset_full_turn_v_band_fast_path(
    face: &Face,
    chart: &Chart,
    offset: f64,
    v_speed: f64,
    tolerance: f64,
) -> Result<Option<Face>> {
    if !chart.wraps_full_u_turn() {
        return Ok(None);
    }
    let raw = face.try_as_occt()?;
    if !is_pure_full_turn_v_band(raw, chart)? {
        return Ok(None);
    }

    let dv = offset / v_speed;
    let new_v_min = chart.bounds.v_min - dv;
    let new_v_max = chart.bounds.v_max + dv;
    if (new_v_max - new_v_min) * v_speed <= tolerance {
        return Err(UvOffsetError::EmptyResult { offset }.into());
    }

    // Re-check apex / pole clearance at the new v limits.
    if is_near_apex(chart, chart.reference_uv.0, new_v_min, tolerance)
        || is_near_apex(chart, chart.reference_uv.0, new_v_max, tolerance)
    {
        return match chart.kind {
            ChartKind::Cone { v_apex, .. } => Err(UvOffsetError::ReachesApex {
                distance_to_apex: (new_v_min - v_apex).abs().min((new_v_max - v_apex).abs()),
                offset,
                tolerance,
            }
            .into()),
            ChartKind::Sphere { .. } => Err(UvOffsetError::ReachesPole {
                u: chart.reference_uv.0,
                v: if new_v_max.abs() >= new_v_min.abs() {
                    new_v_max
                } else {
                    new_v_min
                },
                metric_det: 0.0,
            }
            .into()),
            _ => Ok(None),
        };
    }

    // On a torus, stop if v wraps into itself across the minor circle.
    if let Some(v_per) = chart.v_period {
        if new_v_max - new_v_min >= v_per.period - AT_START {
            return Ok(None);
        }
    }

    let surf = geom::face_geom_surface(raw).map_err(B123dError::occt)?;
    let u_start = chart.u_period.map_or(chart.bounds.u_min, |p| p.start);
    let u_end = u_start + chart.u_period.map_or(chart.bounds.u_span(), |p| p.period);
    let built = brep_builder::make_face_from_surface(
        &surf,
        u_start,
        u_end,
        new_v_min,
        new_v_max,
        tolerance.min(TOLERANCE),
    )
    .map_err(|e| UvOffsetError::OffsetNotBuilt(e.to_string()))?;
    let oriented = apply_face_orientation(built, chart.orientation);
    let mut out = Face::from_raw_checked(oriented)?;
    out.with_meta_from(face);
    Ok(Some(out))
}

/// Verify that `raw_face` is a single-wire full-turn band bounded exclusively
/// by seam edges and constant-`v` parallel circles at `v_min` and `v_max`.
fn is_pure_full_turn_v_band(
    raw_face: &b123d_occt_sys::common::OcctShape,
    chart: &Chart,
) -> Result<bool> {
    let wires = topo_ds::shape_explore(
        raw_face,
        ShapeType::Wire.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;
    if topo_ds::compound_nb_children(&wires) != 1 {
        return Ok(false);
    }

    let edges = topo_ds::shape_explore(
        raw_face,
        ShapeType::Edge.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;
    let nb_edges = topo_ds::compound_nb_children(&edges);
    if nb_edges == 0 {
        return Ok(false);
    }

    let mut non_seam_count = 0usize;
    for idx in 0..nb_edges {
        let edge = topo_ds::compound_get_child(&edges, idx).map_err(B123dError::occt)?;
        if fillet_offset::ffi::shape_analysis_edge_is_seam(&edge, raw_face) {
            continue;
        }
        let bound = fillet_offset::ffi::shape_analysis_edge_bound_uv(&edge, raw_face);
        if !bound.valid {
            return Ok(false);
        }
        let const_v = (bound.first_v - bound.last_v).abs() <= AT_START;
        let at_v_bound = (bound.first_v - chart.bounds.v_min).abs() <= AT_START
            || (bound.first_v - chart.bounds.v_max).abs() <= AT_START;
        if !const_v || !at_v_bound {
            return Ok(false);
        }
        // Verify edge curve is a true circle/iso-parallel rather than a wavy trim.
        let curve_int = geom::edge_curve_type(&edge).map_err(B123dError::occt)?;
        if GeomType::from_occt_curve_int(curve_int) != Some(GeomType::Circle) {
            return Ok(false);
        }
        non_seam_count += 1;
    }

    Ok(non_seam_count >= 2)
}

/// Verify that `raw_face` is a single-wire partial cylindrical rectangle bounded
/// exclusively by 2 straight generatrices (`u = const`) and 2 circular arcs
/// (`v = const`).
fn is_pure_iso_rectangle_cylinder(
    raw_face: &b123d_occt_sys::common::OcctShape,
    chart: &Chart,
    radius: f64,
) -> Result<bool> {
    let wires = topo_ds::shape_explore(
        raw_face,
        ShapeType::Wire.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;
    if topo_ds::compound_nb_children(&wires) != 1 {
        return Ok(false);
    }

    let edges = topo_ds::shape_explore(
        raw_face,
        ShapeType::Edge.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;
    let nb_edges = topo_ds::compound_nb_children(&edges);
    if nb_edges != 4 {
        return Ok(false);
    }

    let expected_v_len = chart.bounds.v_span();
    let expected_u_len = radius * chart.bounds.u_span();

    for idx in 0..nb_edges {
        let edge = topo_ds::compound_get_child(&edges, idx).map_err(B123dError::occt)?;
        let bound = fillet_offset::ffi::shape_analysis_edge_bound_uv(&edge, raw_face);
        if !bound.valid {
            return Ok(false);
        }
        let len = geom::edge_length(&edge).map_err(B123dError::occt)?;
        let const_u = (bound.first_u - bound.last_u).abs() <= AT_START;
        let const_v = (bound.first_v - bound.last_v).abs() <= AT_START;
        if const_u {
            if (len - expected_v_len).abs() > 1e-3 * expected_v_len.max(1.0) {
                return Ok(false);
            }
        } else if const_v {
            if (len - expected_u_len).abs() > 1e-3 * expected_u_len.max(1.0) {
                return Ok(false);
            }
        } else {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Evaluate the oriented unit normal of an OCCT face at its UV midpoint.
fn face_reference_normal(raw_face: &b123d_occt_sys::common::OcctShape) -> Result<Vector> {
    let surf = geom::face_geom_surface(raw_face).map_err(B123dError::occt)?;
    let surf_bounds = geom::geom_surface_bounds(&surf).map_err(B123dError::occt)?;
    let uv_bounds = extract_face_uv_bounds(raw_face, surf_bounds)?;
    let (u, v) = uv_bounds.center();
    let n = geom::geom_surface_normal(&surf, u, v).map_err(B123dError::occt)?;
    let mut vec = Vector::new(n[0], n[1], n[2]);
    let orient = ShapeOrientation::from_occt_int(topo_ds::shape_orientation(raw_face))
        .unwrap_or(ShapeOrientation::Forward);
    if orient == ShapeOrientation::Reversed {
        vec = -vec;
    }
    Ok(vec)
}

/// Flip `raw_face` orientation if its normal opposes `target_normal`.
fn align_face_normal(
    raw_face: b123d_occt_sys::cxx::UniquePtr<b123d_occt_sys::common::OcctShape>,
    target_normal: Vector,
) -> Result<b123d_occt_sys::cxx::UniquePtr<b123d_occt_sys::common::OcctShape>> {
    let normal = face_reference_normal(&raw_face)?;
    if normal.dot(target_normal) < 0.0 {
        Ok(topo_ds::shape_reversed(&raw_face))
    } else {
        Ok(raw_face)
    }
}

/// Match a newly constructed `TopoDS_Face` orientation to `desired`.
fn apply_face_orientation(
    raw_face: b123d_occt_sys::cxx::UniquePtr<b123d_occt_sys::common::OcctShape>,
    desired: ShapeOrientation,
) -> b123d_occt_sys::cxx::UniquePtr<b123d_occt_sys::common::OcctShape> {
    let current = ShapeOrientation::from_occt_int(topo_ds::shape_orientation(&raw_face))
        .unwrap_or(ShapeOrientation::Forward);
    if current != desired {
        topo_ds::shape_reversed(&raw_face)
    } else {
        raw_face
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f64, b: f64, tol: f64) {
        assert!(
            (a - b).abs() <= tol,
            "expected {a} to be within {tol} of {b} (diff = {})",
            (a - b).abs()
        );
    }

    #[test]
    fn error_conversions_map_to_offset_failure() {
        let nr = NoRoom::cone_angular_limit(0.8, 0.4);
        let b123d_err: B123dError = nr.clone().into();
        assert!(matches!(b123d_err, B123dError::OffsetFailure(_)));

        let uv_err: UvOffsetError = nr.into();
        assert!(uv_err.allows_geodesic_fallback(Kind::Arc));
        assert!(!uv_err.allows_geodesic_fallback(Kind::Intersection));
        assert!(!uv_err.allows_geodesic_fallback(Kind::Tangent));

        let b123d_err2: B123dError = uv_err.into();
        assert!(matches!(b123d_err2, B123dError::OffsetFailure(_)));

        let empty_err = UvOffsetError::EmptyResult { offset: -5.0 };
        assert!(!empty_err.allows_geodesic_fallback(Kind::Arc));
        assert!(matches!(
            B123dError::from(empty_err),
            B123dError::OffsetFailure(_)
        ));
    }

    #[test]
    fn first_fundamental_form_and_geodesic_step_scale() {
        let s_u = Vector::new(3.0, 0.0, 0.0);
        let s_v = Vector::new(1.0, 2.0, 0.0);
        let g = first_fundamental_form(s_u, s_v);
        assert_close(g.e, 9.0, 1e-12);
        assert_close(g.f, 3.0, 1e-12);
        assert_close(g.g, 5.0, 1e-12);
        assert_close(g.determinant(), 36.0, 1e-12);
        assert_close(g.area_element(), 6.0, 1e-12);
        assert!(!g.is_degenerate());

        // Direction (1, 1) corresponds to 3D vector s_u + s_v = (4, 2, 0), length sqrt(20).
        let scale = geodesic_step_scale(&g, 1.0, 1.0).expect("valid metric");
        assert_close(scale, 20.0_f64.sqrt(), 1e-12);

        // Scaling to arc length 10 should give norm 10.
        let (du, dv) = uv_step_for_arc_length(&g, (1.0, 1.0), 10.0).expect("valid step");
        assert_close(g.norm(du, dv), 10.0, 1e-12);

        // Tangent projection components satisfy a*s_u + b*s_v = proj(w).
        let w = Vector::new(5.0, 4.0, 7.0);
        let (a, b) = g.tangent_components(s_u, s_v, w).expect("non-singular");
        let reconstructed = s_u * a + s_v * b;
        assert_close(reconstructed.x, 5.0, 1e-12);
        assert_close(reconstructed.y, 4.0, 1e-12);
        assert_close(reconstructed.z, 0.0, 1e-12);

        // Degenerate metric (parallel partials) is rejected.
        let deg = first_fundamental_form(Vector::X, Vector::X * 2.0);
        assert!(deg.is_degenerate());
        assert!(matches!(
            geodesic_step_scale(&deg, 1.0, 0.0),
            Err(UvOffsetError::DegenerateMetric { .. })
        ));
    }

    #[test]
    fn analytic_charts_curvatures_and_geodesic_acceleration() {
        // 1. Plane: flat, K = 0, H = 0, orthonormal frame.
        let plane = Chart::plane(Plane::XY, UvBounds::new(0.0, 10.0, 0.0, 10.0));
        let s_plane = plane.sample_analytic(3.0, 4.0).expect("plane sample");
        assert_close(s_plane.point.x, 3.0, 1e-12);
        assert_close(s_plane.point.y, 4.0, 1e-12);
        assert_close(s_plane.principal_curvatures.gaussian(), 0.0, 1e-12);
        assert!(s_plane.frame.is_orthonormal(1e-12));

        // 2. Cylinder R = 4: K = 0, k1 = 0, k2 = -1/4.
        let cyl = Chart::cylinder(Plane::XY, 4.0, UvBounds::new(0.0, TAU, 0.0, 10.0))
            .expect("cylinder chart");
        let s_cyl = cyl.sample_analytic(0.5, 2.0).expect("cylinder sample");
        assert_close(s_cyl.metric.e, 16.0, 1e-12);
        assert_close(s_cyl.metric.f, 0.0, 1e-12);
        assert_close(s_cyl.metric.g, 1.0, 1e-12);
        assert_close(s_cyl.principal_curvatures.k1, 0.0, 1e-12);
        assert_close(s_cyl.principal_curvatures.k2, -0.25, 1e-12);
        assert!(s_cyl.principal_curvatures.is_developable(1e-12));

        // 3. Sphere R = 5: umbilic k1 = k2 = -1/5, K = 1/25.
        let sph = Chart::sphere(Plane::XY, 5.0, UvBounds::new(0.0, TAU, -1.0, 1.0))
            .expect("sphere chart");
        let s_sph = sph.sample_analytic(0.3, 0.4).expect("sphere sample");
        assert_close(s_sph.principal_curvatures.k1, -0.2, 1e-12);
        assert_close(s_sph.principal_curvatures.k2, -0.2, 1e-12);
        assert_close(s_sph.principal_curvatures.gaussian(), 0.04, 1e-12);

        // Geodesic along equator (v = 0, u' = 1/R, v' = 0) has zero parameter acceleration.
        let jet_eq = sph.evaluate_analytic(0.0, 0.0).unwrap();
        let (udd_eq, vdd_eq) = jet_eq.geodesic_acceleration(0.2, 0.0).unwrap();
        assert_close(udd_eq, 0.0, 1e-12);
        assert_close(vdd_eq, 0.0, 1e-12);

        // Geodesic moving due east at latitude v = pi/4 curves south: v'' = -tan(v) / R^2.
        let v_lat = PI / 4.0;
        let jet_lat = sph.evaluate_analytic(0.0, v_lat).unwrap();
        let u_dot = 1.0 / (5.0 * v_lat.cos());
        let (udd_lat, vdd_lat) = jet_lat.geodesic_acceleration(u_dot, 0.0).unwrap();
        assert_close(udd_lat, 0.0, 1e-12);
        assert_close(vdd_lat, -v_lat.tan() / 25.0, 1e-12);
        let christoffel = jet_lat.christoffel_symbols().unwrap();
        let (c_udd, c_vdd) = christoffel.geodesic_acceleration(u_dot, 0.0);
        assert_close(c_udd, udd_lat, 1e-12);
        assert_close(c_vdd, vdd_lat, 1e-12);

        // 4. Torus R = 10, r = 2: K > 0 outside (v=0), K = 0 top (v=pi/2), K < 0 inside (v=pi).
        let torus = Chart::torus(Plane::XY, 10.0, 2.0, UvBounds::new(0.0, TAU, 0.0, TAU))
            .expect("torus chart");
        assert!(
            torus
                .sample_analytic(0.0, 0.0)
                .unwrap()
                .principal_curvatures
                .gaussian()
                > 0.0
        );
        assert_close(
            torus
                .sample_analytic(0.0, FRAC_PI_2)
                .unwrap()
                .principal_curvatures
                .gaussian(),
            0.0,
            1e-12,
        );
        assert!(
            torus
                .sample_analytic(0.0, PI)
                .unwrap()
                .principal_curvatures
                .gaussian()
                < 0.0
        );
    }

    #[test]
    fn periodic_wrapping_and_apex_pole_guards() {
        assert_close(wrap_periodic_u(0.25, 0.0, TAU), 0.25, 1e-12);
        assert_close(wrap_periodic_u(-0.25, 0.0, TAU), TAU - 0.25, 1e-12);
        assert_close(wrap_periodic_u(TAU + 1.0, 0.0, TAU), 1.0, 1e-12);
        assert_close(wrap_periodic_u(5.0, -PI, TAU), 5.0 - TAU, 1e-12);
        assert_close(wrap_periodic_u(42.0, 0.0, 0.0), 42.0, 1e-12);

        // Cone with R = 5, semi_angle = 30 deg -> sin(a) = 0.5 -> v_apex = -10.
        let cone = Chart::cone(Plane::XY, 5.0, PI / 6.0, UvBounds::new(0.0, TAU, 0.0, 6.0))
            .expect("cone chart");
        assert!(is_near_apex(&cone, 0.0, -10.0, 1e-4));
        assert!(!is_near_apex(&cone, 0.0, 0.0, 1e-4));
        assert!(validate_offset_distance(&cone, 1.0, 1e-4).is_ok());
        // Growing by 10.0 reaches v_apex = -10.
        assert!(matches!(
            validate_offset_distance(&cone, 10.0, 1e-4),
            Err(UvOffsetError::ReachesApex { .. })
        ));
        // Growing by 7.0 triggers NoRoom (1.5 * 7 / 10 = 1.05 >= 1.0) on full-turn cone.
        assert!(matches!(
            validate_offset_distance(&cone, 7.0, 1e-4),
            Err(UvOffsetError::NoRoom(_))
        ));

        // Sphere pole guard.
        let sphere = Chart::sphere(Plane::XY, 10.0, UvBounds::new(0.0, TAU, -0.5, 0.5))
            .expect("sphere chart");
        assert!(is_near_apex(&sphere, 0.0, FRAC_PI_2, 1e-4));
        assert!(!is_near_apex(&sphere, 0.0, 0.0, 1e-4));
        assert!(validate_offset_distance(&sphere, 2.0, 1e-4).is_ok());
        // Distance to pole is 10 * (pi/2 - 0.5) ~ 10.708.
        assert!(matches!(
            validate_offset_distance(&sphere, 11.0, 1e-4),
            Err(UvOffsetError::ReachesPole { .. })
        ));
    }

    #[test]
    fn sector_geometry_and_room_checks() {
        let sector = Sector::new_cone(
            Vector::from_vec2(0.0, 0.0),
            Vector::X,
            PI / 6.0, // sin = 0.5 -> turn = pi
            (0.0, TAU),
            (0.0, 5.0),
            -10.0,
            1.0,
        )
        .expect("sector");

        assert_close(sector.turn, PI, 1e-12);
        assert!(sector.wraps_full_turn);
        assert_close(sector.angle(Vector::from_vec2(0.0, 5.0)), FRAC_PI_2, 1e-12);
        assert_close(
            sector.angle(Vector::from_vec2(0.0, -5.0)),
            -FRAC_PI_2,
            1e-12,
        );

        let rotated = sector.rotate_point(Vector::from_vec2(3.0, 0.0), 1);
        assert_close(rotated.x, -3.0, 1e-12);
        assert_close(rotated.y, 0.0, 1e-12);

        let wedge = sector.wedge_polygon(-0.5, 0.5, 10.0).expect("wedge");
        assert_eq!(wedge[0], Vector::ZERO);
        assert!(wedge.len() >= 3);
        // Every rim vertex exceeds the requested radius due to chord compensation.
        for pt in &wedge[1..] {
            assert!(pt.length() >= 10.0 - 1e-9);
        }

        // Nearly flat cone (semi_angle ~ 89 deg) has almost no spare angular room.
        let flat_cone = Sector::new_cone(
            Vector::ZERO,
            Vector::X,
            89.0_f64.to_radians(),
            (0.0, TAU),
            (0.0, 5.0),
            -10.0,
            1.0,
        )
        .expect("flat cone");
        assert!(flat_cone.neighbour_half_angle(1.0).is_err());
    }

    #[test]
    fn planar_2d_helpers_and_sample_runs() {
        assert!(segments_cross_2d(
            Vector::from_vec2(0.0, 0.0),
            Vector::from_vec2(2.0, 2.0),
            Vector::from_vec2(0.0, 2.0),
            Vector::from_vec2(2.0, 0.0),
        ));
        assert!(!segments_cross_2d(
            Vector::from_vec2(0.0, 0.0),
            Vector::from_vec2(1.0, 0.0),
            Vector::from_vec2(0.0, 1.0),
            Vector::from_vec2(1.0, 1.0),
        ));

        let (c, r) = circle_through_three_points_2d(
            Vector::from_vec2(1.0, 0.0),
            Vector::from_vec2(0.0, 1.0),
            Vector::from_vec2(-1.0, 0.0),
        )
        .expect("unit circle");
        assert_close(c.x, 0.0, 1e-12);
        assert_close(c.y, 0.0, 1e-12);
        assert_close(r, 1.0, 1e-12);
        assert!(circle_through_three_points_2d(
            Vector::from_vec2(0.0, 0.0),
            Vector::from_vec2(1.0, 1.0),
            Vector::from_vec2(2.0, 2.0),
        )
        .is_none());

        assert!(something_is_left(100.0, 40.0, -2.0));
        assert!(!something_is_left(100.0, 40.0, -3.0));
        assert!(something_is_left(1.0, 100.0, 0.5));

        // Sample run classification: first pair regular, second pair crosses.
        let plane = Chart::plane(Plane::XY, UvBounds::new(0.0, 10.0, 0.0, 10.0));
        let s0 = plane.sample_analytic(0.0, 0.0).unwrap().with_boundary_info(
            0.0,
            Vector::X,
            Vector::from_vec2(0.0, 1.0),
        );
        let s1 = plane.sample_analytic(2.0, 0.0).unwrap().with_boundary_info(
            0.5,
            Vector::X,
            Vector::from_vec2(2.0, 1.0),
        );
        let s2 = plane.sample_analytic(4.0, 0.0).unwrap().with_boundary_info(
            1.0,
            Vector::X,
            Vector::from_vec2(1.0, 1.0),
        );
        let runs = classify_sample_runs(&[s0, s1, s2], (1.0, 1.0));
        assert_eq!(runs.len(), 2);
        assert!(runs[0].regular);
        assert_eq!((runs[0].start, runs[0].end), (0, 1));
        assert!(!runs[1].regular);
        assert_eq!((runs[1].start, runs[1].end), (1, 2));
    }

    #[test]
    fn occt_planar_and_cylindrical_fast_paths() {
        // 1. Planar 10x10 square on XY.
        let poly = brep_builder::make_polygon(
            &[
                0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 10.0, 10.0, 0.0, 0.0, 10.0, 0.0,
            ],
            true,
        )
        .expect("square wire");
        let square =
            Face::from_raw_checked(brep_builder::make_face_from_wire(&poly, true).unwrap())
                .expect("square face");

        // Zero offset returns identical area.
        let same = uv_offset_face(&square, 0.0, DEFAULT_TOLERANCE).expect("zero offset");
        let area_same = topo_ds::shape_surface_props(same.as_occt())
            .unwrap()
            .mass
            .abs();
        assert_close(area_same, 100.0, 1e-4);

        // Shrink by 2 -> 6x6 square = area 36.
        let shrunk = uv_offset_face(&square, -2.0, DEFAULT_TOLERANCE).expect("shrunk face");
        let area_shrunk = topo_ds::shape_surface_props(shrunk.as_occt())
            .unwrap()
            .mass
            .abs();
        assert_close(area_shrunk, 36.0, 1e-3);

        // Grow by 1 with Arc corners -> 100 + 4*10*1 + pi*1^2 = 140 + pi.
        let grown = uv_offset_face(&square, 1.0, DEFAULT_TOLERANCE).expect("grown face");
        let area_grown = topo_ds::shape_surface_props(grown.as_occt())
            .unwrap()
            .mass
            .abs();
        assert_close(area_grown, 140.0 + PI, 1e-2);

        // Over-shrinking past half-width returns OffsetFailure.
        assert!(matches!(
            uv_offset_face(&square, -6.0, DEFAULT_TOLERANCE),
            Err(B123dError::OffsetFailure(_))
        ));

        // 2. Full-turn cylindrical lateral face (R = 5, H = 10 -> area = 100*pi).
        let cyl_solid = brep_builder::make_cylinder(5.0, 10.0, TAU).expect("cylinder solid");
        let cyl_faces = topo_ds::shape_explore(
            &cyl_solid,
            ShapeType::Face.to_occt_int(),
            ShapeType::Shape.to_occt_int(),
        )
        .unwrap();
        let mut lateral: Option<Face> = None;
        for i in 0..topo_ds::compound_nb_children(&cyl_faces) {
            let f = topo_ds::compound_get_child(&cyl_faces, i).unwrap();
            if GeomType::from_occt_surface_int(geom::face_surface_type(&f).unwrap())
                == Some(GeomType::Cylinder)
            {
                lateral = Some(Face::from_raw_checked(f).unwrap());
                break;
            }
        }
        let lateral = lateral.expect("cylindrical lateral face");
        let cyl_grown = uv_offset_face(&lateral, 2.0, DEFAULT_TOLERANCE).expect("cylinder grow");
        let area_cyl = topo_ds::shape_surface_props(cyl_grown.as_occt())
            .unwrap()
            .mass
            .abs();
        // Height grows from 10 to 14 -> area = 2*pi*5*14 = 140*pi.
        assert_close(area_cyl, 140.0 * PI, 1e-2);
    }
}
