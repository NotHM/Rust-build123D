//! Write flat planar geometry into a surface's `(u, v)` parameter space.
//!
//! This module implements the core differential-geometry and geodesic
//! exponential-map engine mirroring upstream `build123d/topology/uv_write.py`,
//! replacing Python's `scipy.integrate.solve_ivp(..., method="RK45")` with
//! Rust's [`ode_solvers::Dopri5`] Dormand-Prince 5(4) adaptive Runge-Kutta
//! integrator.
//!
//! ## Architecture
//!
//! - [`UvFrame`]: Flat coordinate frame laid onto a surface at an origin UV
//!   point with an orthonormal tangent basis `(tangent_x, tangent_y, normal)`,
//!   a [`SurfaceAdaptor`] handle (OCCT `Geom_Surface` or analytic
//!   [`ParametricSurface`]), and [`ChartOrientation`]. Exposes
//!   [`UvFrame::eval_point`], [`UvFrame::eval_metric`],
//!   [`UvFrame::christoffel_symbols`], and [`UvFrame::integrate_geodesic`].
//! - Analytic fast paths:
//!   - Planes & cylinders: exact affine [`Matrix`] development
//!     ([`affine_map_from_frame`], [`plane_uv_map`], [`cylinder_uv_map`]).
//!   - Cones: exact polar `(r, theta)` sector unrolling ([`ConeSector`]).
//!   - Spheres: closed-form azimuthal equidistant projection
//!     ([`SphereAzimuthalMap`]).
//!   - General surfaces: Riemannian exponential map integrated along geodesics
//!     via [`ode_solvers::Dopri5`].
//! - [`uv_write_mode_info`]: High-level classification of the mapping strategy
//!   selected for each [`GeomType`].
//! - [`Run`], [`VertexPool`], [`Period`], and UV-plane span/chaining helpers:
//!   clean building blocks consumed by the sibling `projection` submodule.

pub mod projection;

use std::cell::RefCell;
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::fmt;
use std::sync::Arc;

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{GeomType, ShapeOrientation};
use b123d_core::geometry::{Location, Matrix, Vector};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::common::OcctGeomSurface;
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::gp::Trsf4x4;
use b123d_occt_sys::{brep_builder, geom, topo_ds};
use ode_solvers::dop_shared::OutputType;
use ode_solvers::{Dopri5, System, Vector4};

use crate::types::{Edge, Face, Vertex};

// ---------------------------------------------------------------------------
// Module tolerances & constants (upstream: uv_write.py)
// ---------------------------------------------------------------------------

/// Parameter-space tolerance for deciding whether a mapped edge lies on a
/// constant-parameter line (upstream `_ON_LINE`).
pub const ON_LINE_TOL: f64 = 1e-7;

/// Distance tolerance below which two edge endpoints share a single vertex
/// (upstream `_SAME_POINT`).
pub const SAME_POINT_TOL: f64 = 1e-6;

/// Minimum strip width before a near-seam sliver is snapped onto the seam
/// rather than split off as its own face (upstream `_TOO_THIN`).
pub const TOO_THIN_TOL: f64 = 2.0 * SAME_POINT_TOL;

/// Default 3D interpolation / geodesic approximation tolerance (`1e-4`).
pub const DEFAULT_TOLERANCE: f64 = 1e-4;

/// Default relative error tolerance for [`Dopri5`] geodesic integration
/// (matches upstream `solve_ivp(..., rtol=1e-9)`).
pub const DEFAULT_GEODESIC_RTOL: f64 = 1e-9;

/// Relative metric-determinant threshold below which `(S_u, S_v)` is treated
/// as singular / at a pole (`det <= 1e-16 * max(E, G)^2`, matching upstream).
const POLE_DET_FACTOR: f64 = 1e-16;

/// Step size for 4th-order finite-difference first derivatives on OCCT surfaces.
const FD_H1: f64 = 1e-4;

/// Step size for 4th-order finite-difference second derivatives on OCCT surfaces.
const FD_H2: f64 = 2e-3;

// ---------------------------------------------------------------------------
// High-level UV-write mode classification
// ---------------------------------------------------------------------------

/// Mapping strategy used to transform flat `(x, y)` coordinates on `Plane.XY`
/// into a surface's `(u, v)` parameter space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UvWriteMode {
    /// Exact rigid affine map on a planar face.
    PlanarAffine,
    /// Exact developable affine map on a cylindrical face (`u` scales by `1 / R`).
    CylindricalAffine,
    /// Exact analytic polar `(r, theta)` sector unrolling on a conical face.
    ConicalSector,
    /// Closed-form azimuthal equidistant projection on a spherical face.
    SphericalAzimuthal,
    /// General Riemannian exponential map integrated along geodesics via
    /// Dormand-Prince RK45 (`ode_solvers::Dopri5`).
    GeodesicExponential,
}

/// Descriptive summary of the UV-writing mode selected for a surface type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvWriteModeInfo {
    /// Surface geometry classification.
    pub geom_type: GeomType,
    /// Selected mapping strategy.
    pub mode: UvWriteMode,
    /// `true` when the mapping is an affine [`Matrix`] (lines stay lines,
    /// conics stay conics, B-splines map via pole transform).
    pub is_affine: bool,
    /// `true` when the surface has zero Gaussian curvature and unrolls
    /// isometrically without distortion.
    pub is_developable: bool,
    /// `true` when an analytic closed-form fast path is used instead of
    /// numerical ODE integration.
    pub is_analytic: bool,
    /// Concise human-readable summary of the active strategy.
    pub description: &'static str,
}

/// Return the UV-writing mode and geometric properties for a surface [`GeomType`].
pub const fn uv_write_mode_info(geom_type: GeomType) -> UvWriteModeInfo {
    match geom_type {
        GeomType::Plane => UvWriteModeInfo {
            geom_type,
            mode: UvWriteMode::PlanarAffine,
            is_affine: true,
            is_developable: true,
            is_analytic: true,
            description: "exact rigid affine map onto planar surface",
        },
        GeomType::Cylinder => UvWriteModeInfo {
            geom_type,
            mode: UvWriteMode::CylindricalAffine,
            is_affine: true,
            is_developable: true,
            is_analytic: true,
            description: "exact isometric affine unrolling onto cylindrical surface",
        },
        GeomType::Cone => UvWriteModeInfo {
            geom_type,
            mode: UvWriteMode::ConicalSector,
            is_affine: false,
            is_developable: true,
            is_analytic: true,
            description: "exact analytic polar-sector unrolling onto conical surface",
        },
        GeomType::Sphere => UvWriteModeInfo {
            geom_type,
            mode: UvWriteMode::SphericalAzimuthal,
            is_affine: false,
            is_developable: false,
            is_analytic: true,
            description: "closed-form azimuthal equidistant projection onto spherical surface",
        },
        _ => UvWriteModeInfo {
            geom_type,
            mode: UvWriteMode::GeodesicExponential,
            is_affine: false,
            is_developable: false,
            is_analytic: false,
            description: "geodesic exponential map integrated via Dormand-Prince RK45",
        },
    }
}

/// Query the UV-writing mode for an OCCT topological [`Face`].
pub fn uv_write_mode_info_for_face(face: &Face) -> Result<UvWriteModeInfo> {
    let raw_type = geom::face_surface_type(face.try_as_occt()?).map_err(B123dError::occt)?;
    let geom_type = GeomType::from_occt_surface_int(raw_type).unwrap_or(GeomType::Other);
    Ok(uv_write_mode_info(geom_type))
}

// ---------------------------------------------------------------------------
// Supporting types for `projection.rs`: Period, Run, VertexPool
// ---------------------------------------------------------------------------

/// A periodic parameter direction of a surface on the UV plane.
///
/// Mirrors upstream `Period = tuple[Vector, float, float]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Period {
    /// Unit vector on the UV plane (`Vector::X` for U-periodic, `Vector::Y` for V-periodic).
    pub axis: Vector,
    /// Start of the surface's canonical parameter interval along `axis`.
    pub start: f64,
    /// Period length along `axis` (e.g. `2π`).
    pub period: f64,
}

impl Period {
    /// Construct a U-periodic descriptor starting at `start` with period `period`.
    #[inline]
    pub const fn u(start: f64, period: f64) -> Self {
        Self {
            axis: Vector::X,
            start,
            period,
        }
    }

    /// Construct a V-periodic descriptor starting at `start` with period `period`.
    #[inline]
    pub const fn v(start: f64, period: f64) -> Self {
        Self {
            axis: Vector::Y,
            start,
            period,
        }
    }

    /// Returns `true` if this period runs along the `u` parameter axis.
    #[inline]
    pub fn is_u(&self) -> bool {
        self.axis.x.abs() > 0.5
    }

    /// Returns `true` if this period runs along the `v` parameter axis.
    #[inline]
    pub fn is_v(&self) -> bool {
        self.axis.y.abs() > 0.5
    }

    /// Unit vector along the complementary parameter axis on the UV plane.
    #[inline]
    pub fn across_axis(&self) -> Vector {
        Vector::new(self.axis.y, self.axis.x, 0.0)
    }

    /// Return integer period multiples strictly crossed by the interval
    /// `[low, high]` (expressed relative to `self.start`).
    ///
    /// Touching a seam line within `1e-9` does not count as crossing it,
    /// matching upstream `_periods_crossed`.
    pub fn periods_crossed(&self, low: f64, high: f64) -> Vec<i64> {
        periods_crossed(low, high, self.period)
    }
}

/// An edge of a mapped UV-plane outline together with its traversal direction
/// and UV-plane endpoints.
///
/// Mirrors upstream `uv_write._Run`. Consumed by `projection` when assembling
/// closed seam-aware wires.
#[derive(Clone, Debug)]
pub struct Run {
    /// Mapped UV-plane edge.
    pub edge: Edge,
    /// Whether the outline runs against `edge`'s intrinsic curve direction.
    pub backwards: bool,
    /// Start point of this run on the UV plane.
    pub start: Vector,
    /// End point of this run on the UV plane.
    pub end: Vector,
}

impl Run {
    /// Construct a new directed [`Run`].
    #[inline]
    pub fn new(edge: Edge, backwards: bool, start: Vector, end: Vector) -> Self {
        Self {
            edge,
            backwards,
            start,
            end,
        }
    }

    /// Return the reverse traversal of this run (used when orienting hole loops).
    #[inline]
    pub fn reversed(&self) -> Self {
        Self {
            edge: self.edge.clone(),
            backwards: !self.backwards,
            start: self.end,
            end: self.start,
        }
    }

    /// Return `(min, max)` parameter span of this run projected onto `axis`.
    #[inline]
    pub fn span_along(&self, axis: Vector) -> (f64, f64) {
        let a = self.start.dot(axis);
        let b = self.end.dot(axis);
        if a <= b {
            (a, b)
        } else {
            (b, a)
        }
    }

    /// Returns `true` if `end` lies further along `axis` than `start`.
    #[inline]
    pub fn is_rising_along(&self, axis: Vector) -> bool {
        self.end.dot(axis) > self.start.dot(axis)
    }
}

/// Shared vertex pool for a wire being written onto a surface.
///
/// Mirrors upstream `uv_write._VertexPool`: ensures edges meeting at the same
/// 3D point (within [`SAME_POINT_TOL`]) share a single `TopoDS_Vertex` — which
/// is required when a seam edge appears both forward and reversed in one wire.
#[derive(Clone, Debug)]
pub struct VertexPool {
    entries: Vec<VertexPoolEntry>,
    same_point_tol: f64,
}

#[derive(Clone, Debug)]
struct VertexPoolEntry {
    vertex: Vertex,
    point: Vector,
    required_tolerance: f64,
}

impl Default for VertexPool {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl VertexPool {
    /// Construct an empty [`VertexPool`] using [`SAME_POINT_TOL`].
    #[inline]
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            same_point_tol: SAME_POINT_TOL,
        }
    }

    /// Construct an empty [`VertexPool`] with a custom vertex-merging tolerance.
    pub fn with_tolerance(same_point_tol: f64) -> Result<Self> {
        if !same_point_tol.is_finite() || same_point_tol <= 0.0 {
            return Err(B123dError::invalid_argument(
                "VertexPool tolerance must be positive and finite",
            ));
        }
        Ok(Self {
            entries: Vec::new(),
            same_point_tol,
        })
    }

    /// Return the pooled [`Vertex`] at `point`, creating a new OCCT vertex if
    /// no existing vertex lies within the pool's merge tolerance.
    pub fn at(&mut self, point: Vector) -> Result<Vertex> {
        if !point.x.is_finite() || !point.y.is_finite() || !point.z.is_finite() {
            return Err(B123dError::invalid_argument(
                "VertexPool point coordinates must be finite",
            ));
        }
        for entry in &mut self.entries {
            let dist = (entry.point - point).length();
            if dist < self.same_point_tol {
                let needed = dist + TOLERANCE;
                if needed > entry.required_tolerance {
                    entry.required_tolerance = needed;
                }
                return Ok(entry.vertex.clone());
            }
        }
        let raw = brep_builder::make_vertex(point.x, point.y, point.z).map_err(B123dError::occt)?;
        let vertex = Vertex::from_raw_checked(raw)?;
        self.entries.push(VertexPoolEntry {
            vertex: vertex.clone(),
            point,
            required_tolerance: TOLERANCE,
        });
        Ok(vertex)
    }

    /// Convenience wrapper around [`Self::at`] taking `(x, y, z)` coordinates.
    #[inline]
    pub fn at_coords(&mut self, x: f64, y: f64, z: f64) -> Result<Vertex> {
        self.at(Vector::new(x, y, z))
    }

    /// Record that `vertex` must cover `point` (widening its required tolerance
    /// to at least `distance + TOLERANCE`, mirroring upstream `_VertexPool.cover`).
    ///
    /// Returns the updated tolerance bound for `vertex`.
    pub fn cover(&mut self, vertex: &Vertex, point: Vector) -> Result<f64> {
        let p_arr = topo_ds::vertex_point(vertex.try_as_occt()?).map_err(B123dError::occt)?;
        let v_pos = Vector::new(p_arr[0], p_arr[1], p_arr[2]);
        let dist = (v_pos - point).length();
        let needed = if dist > 0.0 {
            dist + TOLERANCE
        } else {
            TOLERANCE
        };
        if let Some(entry) = self.entries.iter_mut().find(|e| e.vertex.is_same(vertex)) {
            if needed > entry.required_tolerance {
                entry.required_tolerance = needed;
            }
            Ok(entry.required_tolerance)
        } else {
            Ok(needed)
        }
    }

    /// Number of unique vertices currently pooled.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no vertices have been added yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterate over all pooled `(Vertex, position, required_tolerance)` records.
    pub fn iter(&self) -> impl Iterator<Item = (&Vertex, Vector, f64)> {
        self.entries
            .iter()
            .map(|e| (&e.vertex, e.point, e.required_tolerance))
    }
}

// ---------------------------------------------------------------------------
// UV-plane span and loop-chaining utilities (shared with `projection.rs`)
// ---------------------------------------------------------------------------

/// Integer multiples of `period` strictly between `low` and `high`.
///
/// Mirrors upstream `uv_write._periods_crossed`.
pub fn periods_crossed(low: f64, high: f64, period: f64) -> Vec<i64> {
    if !low.is_finite() || !high.is_finite() || !period.is_finite() || period <= 0.0 || low >= high
    {
        return Vec::new();
    }
    let k_min = (low / period).ceil() as i64;
    let k_max = (high / period).floor() as i64;
    let mut out = Vec::new();
    for k in k_min..=k_max {
        let val = (k as f64) * period;
        if low + 1e-9 < val && val < high - 1e-9 {
            out.push(k);
        }
    }
    out
}

/// Merge touching or overlapping 1D parameter spans within [`ON_LINE_TOL`].
///
/// Mirrors upstream `uv_write._merged`.
pub fn merged_spans(spans: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut sorted: Vec<(f64, f64)> = spans
        .iter()
        .map(|&(a, b)| if a <= b { (a, b) } else { (b, a) })
        .collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (low, high) in sorted {
        if let Some(last) = merged.last_mut() {
            if low - last.1 <= ON_LINE_TOL {
                if high > last.1 {
                    last.1 = high;
                }
                continue;
            }
        }
        merged.push((low, high));
    }
    merged
}

/// Returns `true` if two span collections cover the same parameter intervals
/// within [`SAME_POINT_TOL`].
///
/// Mirrors upstream `uv_write._same_spans`.
pub fn same_spans(one: &[(f64, f64)], other: &[(f64, f64)]) -> bool {
    let a = merged_spans(one);
    let b = merged_spans(other);
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(&(a0, a1), &(b0, b1))| {
            (a0 - b0).abs() <= SAME_POINT_TOL && (a1 - b1).abs() <= SAME_POINT_TOL
        })
}

/// Chain directed [`Run`]s end-to-start into closed UV-plane loops.
///
/// Mirrors upstream `uv_write._chained`. Fails if any run has no matching
/// successor within [`SAME_POINT_TOL`].
pub fn chain_runs(runs: Vec<Run>) -> Result<Vec<Vec<Run>>> {
    let mut remaining = runs;
    let mut loops = Vec::new();
    while !remaining.is_empty() {
        let mut current = vec![remaining.remove(0)];
        while (current.last().unwrap().end - current[0].start).length() > SAME_POINT_TOL {
            let tail_end = current.last().unwrap().end;
            let next_idx = remaining
                .iter()
                .position(|r| (r.start - tail_end).length() <= SAME_POINT_TOL)
                .ok_or_else(|| {
                    B123dError::invalid_geometry(
                        "mapped outline runs do not close into continuous loops along the seam",
                    )
                })?;
            current.push(remaining.remove(next_idx));
        }
        loops.push(current);
    }
    Ok(loops)
}

// ---------------------------------------------------------------------------
// Differential geometry structs
// ---------------------------------------------------------------------------

/// Orientation of a flat `(x, y)` chart relative to the surface's natural
/// `(S_u × S_v)` normal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ChartOrientation {
    /// Chart normal `tangent_x × tangent_y` aligns with `S_u × S_v`.
    #[default]
    Forward,
    /// Chart normal `tangent_x × tangent_y` opposes `S_u × S_v`.
    Reversed,
}

impl ChartOrientation {
    /// Orientation sign (`+1.0` for [`Self::Forward`], `-1.0` for [`Self::Reversed`]).
    #[inline]
    pub const fn sign(self) -> f64 {
        match self {
            Self::Forward => 1.0,
            Self::Reversed => -1.0,
        }
    }

    /// Map a topological [`ShapeOrientation`] onto a [`ChartOrientation`].
    #[inline]
    pub const fn from_shape_orientation(ori: ShapeOrientation) -> Self {
        match ori {
            ShapeOrientation::Reversed => Self::Reversed,
            ShapeOrientation::Forward | ShapeOrientation::Internal | ShapeOrientation::External => {
                Self::Forward
            }
        }
    }
}

/// Surface position and partial derivatives through second order at `(u, v)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceDerivatives {
    /// Position `S(u, v)`.
    pub point: Vector,
    /// First partial derivative `S_u = ∂S/∂u`.
    pub du: Vector,
    /// First partial derivative `S_v = ∂S/∂v`.
    pub dv: Vector,
    /// Second partial derivative `S_uu = ∂²S/∂u²`.
    pub duu: Vector,
    /// Mixed second partial derivative `S_uv = ∂²S/∂u∂v`.
    pub duv: Vector,
    /// Second partial derivative `S_vv = ∂²S/∂v²`.
    pub dvv: Vector,
}

impl SurfaceDerivatives {
    /// First fundamental form (Riemannian metric tensor) induced by `(du, dv)`.
    #[inline]
    pub fn metric(&self) -> SurfaceMetric {
        SurfaceMetric {
            e: self.du.dot(self.du),
            f: self.du.dot(self.dv),
            g: self.dv.dot(self.dv),
        }
    }

    /// Natural unit surface normal `(S_u × S_v).normalized()`.
    pub fn natural_normal(&self) -> Result<Vector> {
        self.du.cross(self.dv).try_normalized().map_err(|_| {
            B123dError::invalid_geometry(
                "surface normal is undefined (tangent derivatives are parallel or degenerate)",
            )
        })
    }

    /// Compute Christoffel symbols of the second kind `Γ^k_{ij}` from these
    /// derivatives.
    pub fn christoffel_symbols(&self) -> Result<ChristoffelSymbols> {
        let (u_uu, v_uu) = tangent_components(self.du, self.dv, self.duu)?;
        let (u_uv, v_uv) = tangent_components(self.du, self.dv, self.duv)?;
        let (u_vv, v_vv) = tangent_components(self.du, self.dv, self.dvv)?;
        Ok(ChristoffelSymbols {
            u_uu,
            u_uv,
            u_vv,
            v_uu,
            v_uv,
            v_vv,
        })
    }
}

/// First fundamental form (Riemannian metric tensor `g_ij`) at a surface point.
///
/// Infinitesimal surface arc length satisfies:
/// `ds² = E du² + 2 F du dv + G dv²`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceMetric {
    /// `E = S_u · S_u`.
    pub e: f64,
    /// `F = S_u · S_v`.
    pub f: f64,
    /// `G = S_v · S_v`.
    pub g: f64,
}

impl SurfaceMetric {
    /// Determinant `det(g) = E * G - F²`.
    #[inline]
    pub fn determinant(&self) -> f64 {
        self.e * self.g - self.f * self.f
    }

    /// Returns `true` if the metric is degenerate (e.g. at a surface pole).
    #[inline]
    pub fn is_degenerate(&self) -> bool {
        let max_diag = self.e.max(self.g);
        let det = self.determinant();
        !det.is_finite()
            || !max_diag.is_finite()
            || max_diag <= 0.0
            || det <= POLE_DET_FACTOR * max_diag * max_diag
    }

    /// Metric squared length `g(v, v) = E du² + 2 F du dv + G dv²`.
    #[inline]
    pub fn speed_squared(&self, du: f64, dv: f64) -> f64 {
        self.e * du * du + 2.0 * self.f * du * dv + self.g * dv * dv
    }

    /// Metric length `sqrt(E du² + 2 F du dv + G dv²)`.
    #[inline]
    pub fn speed(&self, du: f64, dv: f64) -> f64 {
        self.speed_squared(du, dv).max(0.0).sqrt()
    }

    /// Inverse metric tensor `g^{ij}` as `[[g^{uu}, g^{uv}], [g^{vu}, g^{vv}]]`.
    pub fn inverse(&self) -> Result<[[f64; 2]; 2]> {
        if self.is_degenerate() {
            return Err(B123dError::invalid_geometry(
                "surface metric is singular (point lies at a pole or degenerate patch)",
            ));
        }
        let inv_det = 1.0 / self.determinant();
        Ok([
            [self.g * inv_det, -self.f * inv_det],
            [-self.f * inv_det, self.e * inv_det],
        ])
    }

    /// Scale parameter tangent direction `dir_uv = (du, dv)` so that it has
    /// unit physical speed (`‖S_u du + S_v dv‖ == 1.0`) under this metric.
    pub fn normalize_uv_dir(&self, dir_uv: (f64, f64)) -> Result<(f64, f64)> {
        let (du, dv) = dir_uv;
        if !du.is_finite() || !dv.is_finite() {
            return Err(B123dError::invalid_argument(
                "UV tangent direction must be finite",
            ));
        }
        if self.is_degenerate() {
            return Err(B123dError::invalid_geometry(
                "cannot normalize UV direction at a singular surface point",
            ));
        }
        let spd = self.speed(du, dv);
        if !spd.is_finite() || spd <= 1e-15 {
            return Err(B123dError::invalid_argument(
                "UV tangent direction must be non-zero",
            ));
        }
        Ok((du / spd, dv / spd))
    }
}

/// Christoffel symbols of the second kind `Γ^k_{ij}` at a surface point `(u, v)`.
///
/// The geodesic equation in parameter coordinates is:
/// ```text
/// u'' = -(Γ^u_{uu} (u')² + 2 Γ^u_{uv} u' v' + Γ^u_{vv} (v')²)
/// v'' = -(Γ^v_{uu} (u')² + 2 Γ^v_{uv} u' v' + Γ^v_{vv} (v')²)
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChristoffelSymbols {
    /// `Γ^u_{uu}`.
    pub u_uu: f64,
    /// `Γ^u_{uv} = Γ^u_{vu}`.
    pub u_uv: f64,
    /// `Γ^u_{vv}`.
    pub u_vv: f64,
    /// `Γ^v_{uu}`.
    pub v_uu: f64,
    /// `Γ^v_{uv} = Γ^v_{vu}`.
    pub v_uv: f64,
    /// `Γ^v_{vv}`.
    pub v_vv: f64,
}

impl ChristoffelSymbols {
    /// Evaluate geodesic parameter acceleration `(u'', v'')` for velocity `(du, dv)`.
    #[inline]
    pub fn geodesic_acceleration(&self, du: f64, dv: f64) -> (f64, f64) {
        let du2 = du * du;
        let dudv2 = 2.0 * du * dv;
        let dv2 = dv * dv;
        let ddu = -(self.u_uu * du2 + self.u_uv * dudv2 + self.u_vv * dv2);
        let ddv = -(self.v_uu * du2 + self.v_uv * dudv2 + self.v_vv * dv2);
        (ddu, ddv)
    }
}

/// Solve for `(a, b)` such that `a * s_u + b * s_v` is the orthogonal
/// projection of `vec` onto the tangent plane spanned by `(s_u, s_v)`.
///
/// Mirrors upstream `uv_write._components`. Fails when `(s_u, s_v)` is
/// degenerate (parallel or vanishing, as at a pole).
pub fn tangent_components(s_u: Vector, s_v: Vector, vec: Vector) -> Result<(f64, f64)> {
    let e = s_u.dot(s_u);
    let f = s_u.dot(s_v);
    let g = s_v.dot(s_v);
    let det = e * g - f * f;
    let max_diag = e.max(g);
    if !det.is_finite() || !max_diag.is_finite() || det <= POLE_DET_FACTOR * max_diag * max_diag {
        return Err(B123dError::invalid_geometry(
            "the frame's origin or a geodesic from it is at a pole",
        ));
    }
    let p = vec.dot(s_u);
    let q = vec.dot(s_v);
    Ok(((g * p - f * q) / det, (e * q - f * p) / det))
}

// ---------------------------------------------------------------------------
// Analytic fast paths: affine (plane/cylinder), ConeSector, SphereAzimuthalMap
// ---------------------------------------------------------------------------

/// Build the exact affine `(x, y, 0) -> (u, v, 0)` [`Matrix`] for a plane or
/// cylinder given the origin parameters `(u0, v0)`, surface derivatives
/// `(s_u, s_v)`, and orthonormal tangent basis `(x_dir, y_dir)`.
///
/// Mirrors upstream `uv_write._affine_map`.
pub fn affine_map_from_frame(
    u0: f64,
    v0: f64,
    s_u: Vector,
    s_v: Vector,
    x_dir: Vector,
    y_dir: Vector,
) -> Result<Matrix> {
    let (ux, vx) = tangent_components(s_u, s_v, x_dir)?;
    let (uy, vy) = tangent_components(s_u, s_v, y_dir)?;
    Ok(Matrix::from_rows_3x4([
        [ux, uy, 0.0, u0],
        [vx, vy, 0.0, v0],
        [0.0, 0.0, 1.0, 0.0],
    ]))
}

/// Analytic fast-path affine UV map for a planar surface.
pub fn plane_uv_map(
    u0: f64,
    v0: f64,
    s_u: Vector,
    s_v: Vector,
    x_dir: Vector,
    y_dir: Vector,
) -> Result<Matrix> {
    affine_map_from_frame(u0, v0, s_u, s_v, x_dir, y_dir)
}

/// Analytic fast-path affine UV map for a cylindrical surface of `radius`.
///
/// Validates `radius > 0` and delegates to the constant-metric affine
/// unrolling where `u` advances at `1 / radius` per unit circumferential arc.
pub fn cylinder_uv_map(
    radius: f64,
    u0: f64,
    v0: f64,
    s_u: Vector,
    s_v: Vector,
    x_dir: Vector,
    y_dir: Vector,
) -> Result<Matrix> {
    if !radius.is_finite() || radius <= 0.0 {
        return Err(B123dError::invalid_argument(
            "cylinder radius must be positive and finite",
        ));
    }
    affine_map_from_frame(u0, v0, s_u, s_v, x_dir, y_dir)
}

/// Analytic unrolling of a conical surface into a flat polar `(r, theta)`
/// sector centered at the cone's apex.
///
/// Mirrors upstream `uv_write._ConeSector`.
///
/// In OCCT's `Geom_ConicalSurface`, `u` is the azimuth angle around the cone
/// axis and `v` is the signed distance along a generatrix from the reference
/// circle of radius `R` at half-angle `α`:
/// - local radius at `v` is `R + v sin(α)`
/// - apex sits at `v_apex = -R / sin(α)`
/// - polar radius from apex is `r = (v - v_apex) * sign(sin(α))`
/// - polar sector angle is `θ = u * |sin(α)|`
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConeSector {
    /// Sector angle per radian of `u` (`|sin(semi_angle)|`).
    pub scale: f64,
    /// `+1.0` when the cone widens with increasing `v`, `-1.0` when it narrows.
    pub sign: f64,
    /// Generatrix parameter `v` at the cone apex (`-ref_radius / sin(semi_angle)`).
    pub v_apex: f64,
    /// Sector polar angle `θ₀ = u₀ * scale` of the frame's origin.
    pub phi0: f64,
    /// Frame origin in the unrolled sector plane (apex at `(0, 0, 0)`).
    pub base: Vector,
    /// Flat `+X` unit vector expressed in the sector plane.
    pub sector_x: Vector,
    /// Flat `+Y` unit vector expressed in the sector plane.
    pub sector_y: Vector,
}

impl ConeSector {
    /// Construct a [`ConeSector`] from cone parameters (`ref_radius`, `semi_angle`
    /// in radians), origin parameters `(u0, v0)`, unit surface parameter
    /// directions `(e_u, e_v)`, and orthonormal frame tangent axes `(x_dir, y_dir)`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ref_radius: f64,
        semi_angle: f64,
        u0: f64,
        v0: f64,
        e_u: Vector,
        e_v: Vector,
        x_dir: Vector,
        y_dir: Vector,
    ) -> Result<Self> {
        if !ref_radius.is_finite() || ref_radius < 0.0 {
            return Err(B123dError::invalid_argument(
                "cone reference radius must be non-negative and finite",
            ));
        }
        if !semi_angle.is_finite() {
            return Err(B123dError::invalid_argument(
                "cone semi-angle must be finite",
            ));
        }
        let s = semi_angle.sin();
        if s.abs() <= 1e-12 {
            return Err(B123dError::invalid_geometry(
                "cone semi-angle is too close to zero (use cylindrical affine map instead)",
            ));
        }
        let sign = if s > 0.0 { 1.0 } else { -1.0 };
        let scale = s.abs();
        let v_apex = -ref_radius / s;
        let rho0 = (v0 - v_apex) * sign;
        if rho0 <= 1e-12 {
            return Err(B123dError::invalid_geometry(
                "cone frame origin cannot sit on or past the apex",
            ));
        }

        let phi0 = u0 * scale;
        let (sin_p, cos_p) = phi0.sin_cos();
        let around = Vector::new(-sin_p, cos_p, 0.0);
        let radial = Vector::new(cos_p, sin_p, 0.0) * sign;
        let eu = e_u.try_normalized()?;
        let ev = e_v.try_normalized()?;

        let base = Vector::new(cos_p * rho0, sin_p * rho0, 0.0);
        let sector_x = around * x_dir.dot(eu) + radial * x_dir.dot(ev);
        let sector_y = around * y_dir.dot(eu) + radial * y_dir.dot(ev);

        Ok(Self {
            scale,
            sign,
            v_apex,
            phi0,
            base,
            sector_x,
            sector_y,
        })
    }

    /// Map flat `(x, y)` coordinates into the cone's polar `(r, theta)` chart
    /// centered at the apex, with `theta` unwrapped continuously around `phi0`.
    #[inline]
    pub fn to_polar(&self, x: f64, y: f64) -> (f64, f64) {
        let q = self.base + self.sector_x * x + self.sector_y * y;
        let mut theta = q.y.atan2(q.x);
        theta += TAU * ((self.phi0 - theta) / TAU).round();
        (q.length(), theta)
    }

    /// Map polar `(r, theta)` chart coordinates back into flat `(x, y)`.
    #[inline]
    pub fn from_polar(&self, r: f64, theta: f64) -> (f64, f64) {
        let (sin_t, cos_t) = theta.sin_cos();
        let q = Vector::new(cos_t * r, sin_t * r, 0.0) - self.base;
        (q.dot(self.sector_x), q.dot(self.sector_y))
    }

    /// Convert surface `(u, v)` directly to polar `(r, theta)` coordinates.
    #[inline]
    pub fn uv_to_polar(&self, u: f64, v: f64) -> (f64, f64) {
        ((v - self.v_apex) * self.sign, u * self.scale)
    }

    /// Convert polar `(r, theta)` coordinates directly to cone `(u, v)`.
    #[inline]
    pub fn polar_to_uv(&self, r: f64, theta: f64) -> (f64, f64) {
        (theta / self.scale, self.v_apex + self.sign * r)
    }

    /// Forward isometric map: flat `(x, y)` -> cone surface `(u, v)`.
    ///
    /// Mirrors upstream `uv_write._cone_map`.
    #[inline]
    pub fn to_uv(&self, x: f64, y: f64) -> (f64, f64) {
        let (r, theta) = self.to_polar(x, y);
        self.polar_to_uv(r, theta)
    }

    /// Inverse isometric map: cone surface `(u, v)` -> flat `(x, y)`.
    ///
    /// Mirrors upstream `uv_write._cone_inverse_map`.
    #[inline]
    pub fn to_flat(&self, u: f64, v: f64) -> (f64, f64) {
        let (r, theta) = self.uv_to_polar(u, v);
        self.from_polar(r, theta)
    }

    /// Position of the cone apex in flat `(x, y)` coordinates.
    #[inline]
    pub fn apex_in_flat(&self) -> (f64, f64) {
        self.from_polar(0.0, self.phi0)
    }
}

/// Closed-form azimuthal equidistant projection onto a spherical surface.
///
/// Mirrors upstream `uv_write._sphere_map`: a flat point at distance `d` and
/// bearing `b` lands distance `d` along the great circle leaving `origin` at
/// bearing `b`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphereAzimuthalMap {
    /// Sphere radius `R > 0`.
    pub radius: f64,
    /// Unit outward radial direction at the frame origin `(origin - center) / R`.
    pub n0: Vector,
    /// Longitude `u0` of the frame origin (for continuous unwrapping).
    pub u0: f64,
    /// Orthonormal flat `+X` tangent direction on the sphere at the origin.
    pub tangent_x: Vector,
    /// Orthonormal flat `+Y` tangent direction on the sphere at the origin.
    pub tangent_y: Vector,
    /// Sphere local X axis (`u = 0, v = 0`).
    pub sphere_x: Vector,
    /// Sphere local Y axis (`u = π/2, v = 0`).
    pub sphere_y: Vector,
    /// Sphere local Z axis (`v = π/2`, north pole).
    pub sphere_z: Vector,
}

impl SphereAzimuthalMap {
    /// Map flat `(x, y)` to spherical parameters `(u, v)` via the exact
    /// exponential map (great-circle ray from the frame origin).
    pub fn to_uv(&self, x: f64, y: f64) -> (f64, f64) {
        let d = x.hypot(y);
        let point = if d < 1e-15 {
            self.n0
        } else {
            let heading = (self.tangent_x * x + self.tangent_y * y) / d;
            let theta = d / self.radius;
            self.n0 * theta.cos() + heading * theta.sin()
        };
        let mut u = point.dot(self.sphere_y).atan2(point.dot(self.sphere_x));
        u += TAU * ((self.u0 - u) / TAU).round();
        let v = point.dot(self.sphere_z).clamp(-1.0, 1.0).asin();
        (u, v)
    }
}

// ---------------------------------------------------------------------------
// SurfaceAdaptor & ParametricSurface trait
// ---------------------------------------------------------------------------

/// Trait for pure-Rust parametric surfaces `S(u, v) -> R³` usable directly with
/// [`UvFrame`].
pub trait ParametricSurface: fmt::Debug + Send + Sync {
    /// Evaluate 3D surface point `S(u, v)`.
    fn eval_point(&self, u: f64, v: f64) -> Result<Vector>;

    /// Evaluate position and first/second partial derivatives at `(u, v)`.
    ///
    /// Defaults to high-order finite differences over [`Self::eval_point`],
    /// treating periodic parameter axes as unbounded for central stencils.
    fn eval_derivatives(&self, u: f64, v: f64) -> Result<SurfaceDerivatives> {
        let mut fd_bounds = self.bounds();
        for p in self.periods() {
            if p.is_u() {
                fd_bounds[0] = f64::NEG_INFINITY;
                fd_bounds[1] = f64::INFINITY;
            }
            if p.is_v() {
                fd_bounds[2] = f64::NEG_INFINITY;
                fd_bounds[3] = f64::INFINITY;
            }
        }
        eval_derivatives_fd(|uu, vv| self.eval_point(uu, vv), fd_bounds, u, v)
    }

    /// Parameter bounds `[u_min, u_max, v_min, v_max]`.
    fn bounds(&self) -> [f64; 4];

    /// Periodic parameter directions, if any.
    fn periods(&self) -> Vec<Period> {
        Vec::new()
    }

    /// Surface geometry classification (defaults to [`GeomType::Other`], which
    /// selects [`UvWriteMode::GeodesicExponential`]).
    fn geom_type(&self) -> GeomType {
        GeomType::Other
    }
}

/// Surface adaptor handle owned by [`UvFrame`].
///
/// Wraps either a live OCCT `Geom_Surface` extracted from a [`Face`] or a
/// pure-Rust [`ParametricSurface`] implementation.
pub enum SurfaceAdaptor {
    /// OpenCASCADE `Geom_Surface` handle.
    Occt {
        surface: UniquePtr<OcctGeomSurface>,
        geom_type: GeomType,
        bounds: [f64; 4],
        periods: Vec<Period>,
    },
    /// Pure-Rust parametric surface (useful for custom charts and analytic testing).
    Parametric(Arc<dyn ParametricSurface>),
}

impl fmt::Debug for SurfaceAdaptor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Occt {
                geom_type,
                bounds,
                periods,
                ..
            } => f
                .debug_struct("SurfaceAdaptor::Occt")
                .field("geom_type", geom_type)
                .field("bounds", bounds)
                .field("periods", periods)
                .finish(),
            Self::Parametric(p) => f
                .debug_tuple("SurfaceAdaptor::Parametric")
                .field(p)
                .finish(),
        }
    }
}

impl SurfaceAdaptor {
    /// Build a [`SurfaceAdaptor`] from an OCCT topological [`Face`].
    pub fn from_face(face: &Face) -> Result<Self> {
        let raw_face = face.try_as_occt()?;
        let surface = geom::face_geom_surface(raw_face).map_err(B123dError::occt)?;
        let raw_type = geom::face_surface_type(raw_face).map_err(B123dError::occt)?;
        let geom_type = GeomType::from_occt_surface_int(raw_type).unwrap_or(GeomType::Other);
        let bounds = geom::geom_surface_bounds(&surface).map_err(B123dError::occt)?;
        let periods = infer_occt_periods(&surface, geom_type, bounds);
        Ok(Self::Occt {
            surface,
            geom_type,
            bounds,
            periods,
        })
    }

    /// Build a [`SurfaceAdaptor`] from a pure-Rust [`ParametricSurface`].
    #[inline]
    pub fn from_parametric(surface: Arc<dyn ParametricSurface>) -> Self {
        Self::Parametric(surface)
    }

    /// Underlying OCCT `OcctGeomSurface` handle, if this adaptor wraps one.
    #[inline]
    pub fn as_occt(&self) -> Option<&OcctGeomSurface> {
        match self {
            Self::Occt { surface, .. } => surface.as_ref(),
            Self::Parametric(_) => None,
        }
    }

    /// Surface geometry classification.
    #[inline]
    pub fn geom_type(&self) -> GeomType {
        match self {
            Self::Occt { geom_type, .. } => *geom_type,
            Self::Parametric(p) => p.geom_type(),
        }
    }

    /// Parameter bounds `[u_min, u_max, v_min, v_max]`.
    #[inline]
    pub fn bounds(&self) -> [f64; 4] {
        match self {
            Self::Occt { bounds, .. } => *bounds,
            Self::Parametric(p) => p.bounds(),
        }
    }

    /// Periodic parameter directions of the surface.
    pub fn periods(&self) -> Vec<Period> {
        match self {
            Self::Occt { periods, .. } => periods.clone(),
            Self::Parametric(p) => p.periods(),
        }
    }

    /// Evaluate 3D surface position `S(u, v)`.
    pub fn eval_point(&self, u: f64, v: f64) -> Result<Vector> {
        if !u.is_finite() || !v.is_finite() {
            return Err(B123dError::invalid_argument(
                "surface parameters (u, v) must be finite",
            ));
        }
        match self {
            Self::Occt { surface, .. } => {
                let p = geom::geom_surface_value(surface, u, v).map_err(B123dError::occt)?;
                Ok(Vector::new(p[0], p[1], p[2]))
            }
            Self::Parametric(p) => p.eval_point(u, v),
        }
    }

    /// Evaluate 3D position and partial derivatives through second order at `(u, v)`.
    pub fn eval_derivatives(&self, u: f64, v: f64) -> Result<SurfaceDerivatives> {
        if !u.is_finite() || !v.is_finite() {
            return Err(B123dError::invalid_argument(
                "surface parameters (u, v) must be finite",
            ));
        }
        match self {
            Self::Occt {
                surface,
                bounds,
                periods,
                ..
            } => {
                let mut fd_bounds = *bounds;
                for p in periods {
                    if p.is_u() {
                        fd_bounds[0] = f64::NEG_INFINITY;
                        fd_bounds[1] = f64::INFINITY;
                    }
                    if p.is_v() {
                        fd_bounds[2] = f64::NEG_INFINITY;
                        fd_bounds[3] = f64::INFINITY;
                    }
                }
                eval_derivatives_fd(
                    |uu, vv| {
                        let p =
                            geom::geom_surface_value(surface, uu, vv).map_err(B123dError::occt)?;
                        Ok(Vector::new(p[0], p[1], p[2]))
                    },
                    fd_bounds,
                    u,
                    v,
                )
            }
            Self::Parametric(p) => p.eval_derivatives(u, v),
        }
    }

    /// Evaluate the natural unit surface normal at `(u, v)`.
    pub fn eval_natural_normal(&self, u: f64, v: f64) -> Result<Vector> {
        match self {
            Self::Occt { surface, .. } => {
                let n = geom::geom_surface_normal(surface, u, v).map_err(B123dError::occt)?;
                Vector::new(n[0], n[1], n[2]).try_normalized()
            }
            Self::Parametric(p) => p.eval_derivatives(u, v)?.natural_normal(),
        }
    }

    /// Project a 3D point onto this surface to obtain `(u, v)` parameters
    /// (available directly on OCCT surfaces).
    pub fn project_point(&self, point: Vector) -> Result<(f64, f64)> {
        match self {
            Self::Occt { surface, .. } => {
                let res = geom::geom_project_point_on_surface(surface, [point.x, point.y, point.z])
                    .map_err(B123dError::occt)?;
                if !res.found {
                    return Err(B123dError::invalid_geometry(
                        "failed to project origin point onto surface",
                    ));
                }
                Ok((res.u, res.v))
            }
            Self::Parametric(_) => Err(B123dError::NotImplemented(
                "SurfaceAdaptor::project_point for arbitrary ParametricSurface",
            )),
        }
    }
}

/// Infer periodic directions for an OCCT `Geom_Surface` from its `GeomType`
/// and parameter bounds.
fn infer_occt_periods(
    surface: &OcctGeomSurface,
    geom_type: GeomType,
    bounds: [f64; 4],
) -> Vec<Period> {
    let [u1, u2, v1, v2] = bounds;
    let mut periods = Vec::new();
    match geom_type {
        GeomType::Cylinder | GeomType::Cone | GeomType::Sphere => {
            let span_u = u2 - u1;
            if span_u.is_finite() && (span_u - TAU).abs() <= 1e-6 {
                periods.push(Period::u(u1, TAU));
            }
        }
        GeomType::Torus => {
            if (u2 - u1).is_finite() && ((u2 - u1) - TAU).abs() <= 1e-6 {
                periods.push(Period::u(u1, TAU));
            }
            if (v2 - v1).is_finite() && ((v2 - v1) - TAU).abs() <= 1e-6 {
                periods.push(Period::v(v1, TAU));
            }
        }
        GeomType::Plane => {}
        _ => {
            // Check numeric closure + C1 tangent continuity at mid-parameter for
            // general periodic B-spline / revolution surfaces.
            let u_span = u2 - u1;
            let v_span = v2 - v1;
            if u_span.is_finite() && u_span > 1e-6 && v_span.is_finite() && v_span > 1e-6 {
                let v_mid = 0.5 * (v1 + v2);
                if let (Ok(p0), Ok(p1)) = (
                    geom::geom_surface_value(surface, u1, v_mid),
                    geom::geom_surface_value(surface, u2, v_mid),
                ) {
                    let d = Vector::new(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]).length();
                    if d <= TOLERANCE {
                        periods.push(Period::u(u1, u_span));
                    }
                }
                let u_mid = 0.5 * (u1 + u2);
                if let (Ok(p0), Ok(p1)) = (
                    geom::geom_surface_value(surface, u_mid, v1),
                    geom::geom_surface_value(surface, u_mid, v2),
                ) {
                    let d = Vector::new(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]).length();
                    if d <= TOLERANCE {
                        periods.push(Period::v(v1, v_span));
                    }
                }
            }
        }
    }
    periods
}

/// High-order finite-difference evaluator for `S_u, S_v, S_uu, S_vv, S_uv`
/// respecting finite parameter bounds `[u_min, u_max, v_min, v_max]`.
fn eval_derivatives_fd<F>(eval: F, bounds: [f64; 4], u: f64, v: f64) -> Result<SurfaceDerivatives>
where
    F: Fn(f64, f64) -> Result<Vector>,
{
    let [u_min, u_max, v_min, v_max] = bounds;
    let point = eval(u, v)?;

    let du = fd_first_1d(|t| eval(t, v), u, u_min, u_max, FD_H1)?;
    let dv = fd_first_1d(|t| eval(u, t), v, v_min, v_max, FD_H1)?;
    let duu = fd_second_1d(|t| eval(t, v), point, u, u_min, u_max, FD_H2)?;
    let dvv = fd_second_1d(|t| eval(u, t), point, v, v_min, v_max, FD_H2)?;
    let duv = fd_mixed_2d(&eval, u, v, bounds, FD_H2)?;

    Ok(SurfaceDerivatives {
        point,
        du,
        dv,
        duu,
        duv,
        dvv,
    })
}

fn fd_first_1d<F>(f: F, t: f64, lo: f64, hi: f64, h: f64) -> Result<Vector>
where
    F: Fn(f64) -> Result<Vector>,
{
    if t - 2.0 * h >= lo && t + 2.0 * h <= hi {
        // 4th-order central difference: error O(h^4) ~ 1e-16, roundoff ~ 1e-12.
        let pm2 = f(t - 2.0 * h)?;
        let pm1 = f(t - h)?;
        let pp1 = f(t + h)?;
        let pp2 = f(t + 2.0 * h)?;
        Ok((pm2 - pp2 + (pp1 - pm1) * 8.0) / (12.0 * h))
    } else if t - h >= lo && t + h <= hi {
        let pm1 = f(t - h)?;
        let pp1 = f(t + h)?;
        Ok((pp1 - pm1) / (2.0 * h))
    } else if t + 2.0 * h <= hi {
        let p0 = f(t)?;
        let p1 = f(t + h)?;
        let p2 = f(t + 2.0 * h)?;
        Ok((p0 * -3.0 + p1 * 4.0 - p2) / (2.0 * h))
    } else if t - 2.0 * h >= lo {
        let p0 = f(t)?;
        let m1 = f(t - h)?;
        let m2 = f(t - 2.0 * h)?;
        Ok((p0 * 3.0 - m1 * 4.0 + m2) / (2.0 * h))
    } else {
        // Ultra-narrow domain fallback: shrink step to fit inside [lo, hi].
        let span = (hi - lo).abs();
        let hs = (span * 0.25).min(h);
        if hs <= 1e-15 {
            return Err(B123dError::invalid_geometry(
                "surface parameter domain is too narrow for derivative evaluation",
            ));
        }
        let a = (t - hs).max(lo);
        let b = (t + hs).min(hi);
        Ok((f(b)? - f(a)?) / (b - a))
    }
}

fn fd_second_1d<F>(f: F, p0: Vector, t: f64, lo: f64, hi: f64, h: f64) -> Result<Vector>
where
    F: Fn(f64) -> Result<Vector>,
{
    if t - 2.0 * h >= lo && t + 2.0 * h <= hi {
        // 4th-order central 5-point stencil: error O(h^4).
        let pm2 = f(t - 2.0 * h)?;
        let pm1 = f(t - h)?;
        let pp1 = f(t + h)?;
        let pp2 = f(t + 2.0 * h)?;
        Ok((-(pm2 + pp2) + (pm1 + pp1) * 16.0 - p0 * 30.0) / (12.0 * h * h))
    } else if t - h >= lo && t + h <= hi {
        let pm1 = f(t - h)?;
        let pp1 = f(t + h)?;
        Ok((pp1 - p0 * 2.0 + pm1) / (h * h))
    } else if t + 3.0 * h <= hi {
        // 2nd-order 4-point forward difference: error O(h^2).
        let p1 = f(t + h)?;
        let p2 = f(t + 2.0 * h)?;
        let p3 = f(t + 3.0 * h)?;
        Ok((p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) / (h * h))
    } else if t - 3.0 * h >= lo {
        // 2nd-order 4-point backward difference: error O(h^2).
        let m1 = f(t - h)?;
        let m2 = f(t - 2.0 * h)?;
        let m3 = f(t - 3.0 * h)?;
        Ok((p0 * 2.0 - m1 * 5.0 + m2 * 4.0 - m3) / (h * h))
    } else if t + 2.0 * h <= hi {
        let p1 = f(t + h)?;
        let p2 = f(t + 2.0 * h)?;
        Ok((p0 - p1 * 2.0 + p2) / (h * h))
    } else if t - 2.0 * h >= lo {
        let m1 = f(t - h)?;
        let m2 = f(t - 2.0 * h)?;
        Ok((p0 - m1 * 2.0 + m2) / (h * h))
    } else {
        Ok(Vector::ZERO)
    }
}

fn fd_mixed_2d<F>(eval: &F, u: f64, v: f64, bounds: [f64; 4], h: f64) -> Result<Vector>
where
    F: Fn(f64, f64) -> Result<Vector>,
{
    let [u_min, u_max, v_min, v_max] = bounds;
    let can_central = |step: f64| {
        u - step >= u_min && u + step <= u_max && v - step >= v_min && v + step <= v_max
    };
    if can_central(h) {
        let central = |step: f64| -> Result<Vector> {
            let pp = eval(u + step, v + step)?;
            let pm = eval(u + step, v - step)?;
            let mp = eval(u - step, v + step)?;
            let mm = eval(u - step, v - step)?;
            Ok((pp - pm - mp + mm) / (4.0 * step * step))
        };
        // Richardson extrapolation on h and h/2 eliminates the O(h^2) term.
        let d_h = central(h)?;
        let d_half = central(0.5 * h)?;
        Ok((d_half * 4.0 - d_h) / 3.0)
    } else {
        let du = if u + h <= u_max { h } else { -h };
        let dv = if v + h <= v_max { h } else { -h };
        let p00 = eval(u, v)?;
        let p10 = eval(u + du, v)?;
        let p01 = eval(u, v + dv)?;
        let p11 = eval(u + du, v + dv)?;
        Ok((p11 - p10 - p01 + p00) / (du * dv))
    }
}

// ---------------------------------------------------------------------------
// UvMapping & UvFrame
// ---------------------------------------------------------------------------

/// Concrete flat-to-UV mapping backend held by [`UvFrame`].
#[derive(Clone, Debug)]
pub enum UvMapping {
    /// Exact affine matrix map (planes and cylinders).
    Affine(Matrix),
    /// Exact polar-sector unrolling (cones).
    Cone(ConeSector),
    /// Closed-form azimuthal equidistant projection (spheres).
    Sphere(SphereAzimuthalMap),
    /// General geodesic exponential map integrated via [`ode_solvers::Dopri5`].
    Geodesic,
}

/// A flat coordinate system laid onto a 3D surface at an origin UV point.
///
/// The flat origin `(0, 0)` lands at `origin_uv` (`origin_3d` in 3D), flat `+X`
/// runs along `tangent_x`, and flat `+Y` runs along `tangent_y = normal × tangent_x`.
///
/// Provides direct Riemannian differential-geometry queries
/// ([`Self::eval_point`], [`Self::eval_metric`], [`Self::christoffel_symbols`]),
/// Dormand-Prince RK45 geodesic integration ([`Self::integrate_geodesic`]), and
/// automatic analytic fast paths for planes, cylinders, cones, and spheres.
#[derive(Debug)]
pub struct UvFrame {
    /// Source topological face, when built via [`UvFrame::at`].
    pub face: Option<Face>,
    /// Face placement transform (`TopLoc_Location`).
    pub placement: Location,
    /// Frame origin in surface `(u, v)` coordinates.
    pub origin_uv: (f64, f64),
    /// Frame origin in 3D coordinates `S(u0, v0)`.
    pub origin_3d: Vector,
    /// Unit surface tangent corresponding to flat `+X`.
    pub tangent_x: Vector,
    /// Unit surface tangent corresponding to flat `+Y`.
    pub tangent_y: Vector,
    /// Unit surface normal `tangent_x × tangent_y` at `origin_uv`.
    pub normal: Vector,
    /// Surface adaptor handle (OCCT `Geom_Surface` or pure-Rust [`ParametricSurface`]).
    pub surface: SurfaceAdaptor,
    /// Chart orientation relative to the natural `S_u × S_v` surface normal.
    pub orientation: ChartOrientation,
    /// Active flat-to-UV mapping backend.
    pub mapping: UvMapping,
    /// Maximum 3D tolerance for curve interpolation and ODE integration.
    pub tolerance: f64,
}

impl UvFrame {
    /// Construct a [`UvFrame`] on `face` whose flat origin sits at `location`.
    ///
    /// Mirrors upstream `UVFrame.at(face, location, tolerance)`:
    /// - `location.position` is projected onto `face`'s surface to locate `origin_uv`.
    /// - `location.x_axis().direction` is projected onto the surface tangent plane
    ///   to form `tangent_x`, and `tangent_y = normal × tangent_x`.
    /// - Selects the exact analytic fast path for `Plane`, `Cylinder`, `Cone`,
    ///   and `Sphere`, and [`UvMapping::Geodesic`] for all other surfaces.
    pub fn at(face: &Face, location: Location, tolerance: f64) -> Result<Self> {
        validate_tolerance(tolerance)?;
        let surface = SurfaceAdaptor::from_face(face)?;
        let origin_uv = surface.project_point(location.position)?;
        let orientation = ChartOrientation::from_shape_orientation(face.shape_orientation());
        let placement = face_placement(face);
        let x_hint = location.x_axis().direction;

        let mut frame =
            Self::from_surface_internal(surface, origin_uv, x_hint, orientation, tolerance)?;
        frame.face = Some(face.clone());
        frame.placement = placement;
        Ok(frame)
    }

    /// Construct a [`UvFrame`] directly on any [`SurfaceAdaptor`] at `origin_uv`
    /// with flat `+X` aligned to `x_dir_hint` projected onto the tangent plane.
    pub fn from_surface(
        surface: SurfaceAdaptor,
        origin_uv: (f64, f64),
        x_dir_hint: Vector,
        orientation: ChartOrientation,
        tolerance: f64,
    ) -> Result<Self> {
        validate_tolerance(tolerance)?;
        Self::from_surface_internal(surface, origin_uv, x_dir_hint, orientation, tolerance)
    }

    /// Construct a [`UvFrame`] on a pure-Rust [`ParametricSurface`] with
    /// [`ChartOrientation::Forward`].
    pub fn from_parametric(
        surface: Arc<dyn ParametricSurface>,
        origin_uv: (f64, f64),
        x_dir_hint: Vector,
        tolerance: f64,
    ) -> Result<Self> {
        Self::from_surface(
            SurfaceAdaptor::from_parametric(surface),
            origin_uv,
            x_dir_hint,
            ChartOrientation::Forward,
            tolerance,
        )
    }

    /// Override the active [`UvMapping`] (e.g. to force [`UvMapping::Geodesic`]
    /// or supply a custom affine [`Matrix`] or [`ConeSector`]).
    #[inline]
    pub fn with_mapping(mut self, mapping: UvMapping) -> Self {
        self.mapping = mapping;
        self
    }

    fn from_surface_internal(
        surface: SurfaceAdaptor,
        origin_uv: (f64, f64),
        x_dir_hint: Vector,
        orientation: ChartOrientation,
        tolerance: f64,
    ) -> Result<Self> {
        let derivs = surface.eval_derivatives(origin_uv.0, origin_uv.1)?;
        let natural_normal = derivs.natural_normal()?;
        let normal = natural_normal * orientation.sign();

        // Project `x_dir_hint` onto the tangent plane; fall back to `S_u` if
        // the hint is nearly parallel to the normal.
        let projected = x_dir_hint - normal * x_dir_hint.dot(normal);
        let tangent_x = if projected.length() > TOLERANCE {
            projected.try_normalized()?
        } else {
            derivs.du.try_normalized()?
        };
        let tangent_y = normal.cross(tangent_x).try_normalized()?;

        let mapping = select_mapping(&surface, origin_uv, &derivs, tangent_x, tangent_y)?;

        Ok(Self {
            face: None,
            placement: Location::identity(),
            origin_uv,
            origin_3d: derivs.point,
            tangent_x,
            tangent_y,
            normal,
            surface,
            orientation,
            mapping,
            tolerance,
        })
    }

    // ---- Surface evaluation & differential geometry ----

    /// High-level UV-writing mode metadata for this frame's surface.
    #[inline]
    pub fn mode_info(&self) -> UvWriteModeInfo {
        uv_write_mode_info(self.surface.geom_type())
    }

    /// Surface parameter bounds `[u_min, u_max, v_min, v_max]`.
    #[inline]
    pub fn bounds(&self) -> [f64; 4] {
        self.surface.bounds()
    }

    /// Periodic parameter directions of the underlying surface.
    #[inline]
    pub fn periods(&self) -> Vec<Period> {
        self.surface.periods()
    }

    /// Evaluate the 3D surface point `S(u, v)`.
    #[inline]
    pub fn eval_point(&self, u: f64, v: f64) -> Result<Vector> {
        self.surface.eval_point(u, v)
    }

    /// Evaluate 3D position and partial derivatives through second order at `(u, v)`.
    #[inline]
    pub fn eval_derivatives(&self, u: f64, v: f64) -> Result<SurfaceDerivatives> {
        self.surface.eval_derivatives(u, v)
    }

    /// Evaluate the chart-oriented unit surface normal at `(u, v)`.
    pub fn eval_normal(&self, u: f64, v: f64) -> Result<Vector> {
        let natural = self.surface.eval_natural_normal(u, v)?;
        Ok(natural * self.orientation.sign())
    }

    /// Evaluate the Riemannian metric tensor (first fundamental form) `(E, F, G)`
    /// at `(u, v)`.
    pub fn eval_metric(&self, u: f64, v: f64) -> Result<SurfaceMetric> {
        let d = self.surface.eval_derivatives(u, v)?;
        Ok(d.metric())
    }

    /// Evaluate the Christoffel symbols of the second kind `Γ^k_{ij}` at `(u, v)`.
    pub fn christoffel_symbols(&self, u: f64, v: f64) -> Result<ChristoffelSymbols> {
        let d = self.surface.eval_derivatives(u, v)?;
        d.christoffel_symbols()
    }

    /// Convert a 3D tangent vector at `(u, v)` into its `(du, dv)` parameter
    /// components in the basis `(S_u, S_v)`.
    pub fn tangent_to_uv_dir_at(&self, u: f64, v: f64, tangent: Vector) -> Result<(f64, f64)> {
        let d = self.surface.eval_derivatives(u, v)?;
        tangent_components(d.du, d.dv, tangent)
    }

    /// Convert a 3D tangent vector at `self.origin_uv` into `(du, dv)` parameter
    /// components.
    pub fn tangent_to_uv_dir(&self, tangent: Vector) -> Result<(f64, f64)> {
        self.tangent_to_uv_dir_at(self.origin_uv.0, self.origin_uv.1, tangent)
    }

    // ---- Geodesic integration via ode_solvers::Dopri5 ----

    /// Integrate a surface geodesic starting at `start_uv` in parameter
    /// direction `dir_uv` for arc length `distance` using Dormand-Prince RK45
    /// ([`ode_solvers::Dopri5`]).
    ///
    /// `dir_uv` is normalized with respect to the surface's Riemannian metric at
    /// `start_uv` so that the independent variable `s ∈ [0, distance]` equals
    /// physical arc length along the surface.
    ///
    /// Returns the sequence of `(u, v)` samples produced by the adaptive solver,
    /// starting at `start_uv` (`s = 0`) and ending at exact `s = distance`.
    pub fn integrate_geodesic(
        &self,
        start_uv: (f64, f64),
        dir_uv: (f64, f64),
        distance: f64,
    ) -> Result<Vec<(f64, f64)>> {
        if !start_uv.0.is_finite() || !start_uv.1.is_finite() {
            return Err(B123dError::invalid_argument(
                "geodesic start_uv must be finite",
            ));
        }
        if !distance.is_finite() || distance < 0.0 {
            return Err(B123dError::invalid_argument(
                "geodesic distance must be finite and non-negative",
            ));
        }

        let metric0 = self.eval_metric(start_uv.0, start_uv.1)?;
        let (vu0, vv0) = metric0.normalize_uv_dir(dir_uv)?;

        if distance <= 1e-15 {
            return Ok(vec![start_uv]);
        }

        // Convert 3D tolerance into parameter-space absolute tolerance,
        // mirroring upstream `parameter_tolerance = tolerance / 10 / max(|S_u|, |S_v|)`.
        let scale = metric0.e.sqrt().max(metric0.g.sqrt()).max(1e-12);
        let atol = (self.tolerance / 10.0 / scale).clamp(1e-12, 1e-9);
        let h_max = (distance / 8.0).max(1e-12);

        let err_cell: RefCell<Option<B123dError>> = RefCell::new(None);
        let system = GeodesicSystem {
            frame: self,
            error: &err_cell,
        };
        let y0 = Vector4::new(start_uv.0, start_uv.1, vu0, vv0);

        let mut stepper = Dopri5::from_param(
            system,
            0.0,
            distance,
            distance,
            y0,
            DEFAULT_GEODESIC_RTOL,
            atol,
            0.9,
            0.04,
            0.2,
            10.0,
            h_max,
            0.0,
            100_000,
            1_000,
            OutputType::Sparse,
        );

        let integration_res = stepper.integrate();
        if let Some(err) = err_cell.borrow_mut().take() {
            return Err(err);
        }
        integration_res.map_err(|e| {
            B123dError::invalid_geometry(format!(
                "geodesic integration failed (possible pole or singularity): {e}"
            ))
        })?;

        let points: Vec<(f64, f64)> = stepper.y_out().iter().map(|s| (s[0], s[1])).collect();
        if points.is_empty() {
            return Err(B123dError::invalid_geometry(
                "geodesic integrator produced no output points",
            ));
        }
        Ok(points)
    }

    /// Integrate a geodesic and return only its endpoint `(u, v)` at arc length
    /// `distance`.
    pub fn integrate_geodesic_end(
        &self,
        start_uv: (f64, f64),
        dir_uv: (f64, f64),
        distance: f64,
    ) -> Result<(f64, f64)> {
        let pts = self.integrate_geodesic(start_uv, dir_uv, distance)?;
        pts.last()
            .copied()
            .ok_or_else(|| B123dError::invalid_geometry("geodesic integrator produced no endpoint"))
    }

    // ---- Flat (x, y) -> (u, v) mapping ----

    /// Map a flat point `(x, y)` on `Plane.XY` into surface `(u, v)` parameters
    /// using the active [`UvMapping`] (analytic fast path or geodesic
    /// exponential map).
    pub fn to_uv(&self, x: f64, y: f64) -> Result<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() {
            return Err(B123dError::invalid_argument(
                "flat coordinates (x, y) must be finite",
            ));
        }
        match &self.mapping {
            UvMapping::Affine(mat) => {
                let p = mat.transform_point(Vector::new(x, y, 0.0));
                Ok((p.x, p.y))
            }
            UvMapping::Cone(sector) => Ok(sector.to_uv(x, y)),
            UvMapping::Sphere(sphere_map) => Ok(sphere_map.to_uv(x, y)),
            UvMapping::Geodesic => {
                let distance = x.hypot(y);
                if distance < 1e-15 {
                    return Ok(self.origin_uv);
                }
                let heading = (self.tangent_x * x + self.tangent_y * y) / distance;
                let dir_uv = self.tangent_to_uv_dir(heading)?;
                self.integrate_geodesic_end(self.origin_uv, dir_uv, distance)
            }
        }
    }

    /// Map flat `(x, y)` to a UV-plane [`Vector`] `(u, v, 0.0)`.
    #[inline]
    pub fn to_uv_vector(&self, x: f64, y: f64) -> Result<Vector> {
        let (u, v) = self.to_uv(x, y)?;
        Ok(Vector::new(u, v, 0.0))
    }

    /// Map flat `(x, y)` all the way to a 3D point on the target surface.
    #[inline]
    pub fn to_surface_point(&self, x: f64, y: f64) -> Result<Vector> {
        let (u, v) = self.to_uv(x, y)?;
        self.eval_point(u, v)
    }
}

/// First-order ODE system `(u, v, u', v')` for [`ode_solvers::Dopri5`].
struct GeodesicSystem<'a> {
    frame: &'a UvFrame,
    error: &'a RefCell<Option<B123dError>>,
}

impl System<f64, Vector4<f64>> for GeodesicSystem<'_> {
    fn system(&self, _s: f64, y: &Vector4<f64>, dy: &mut Vector4<f64>) {
        if self.error.borrow().is_some() {
            *dy = Vector4::zeros();
            return;
        }
        let (u, v, du, dv) = (y[0], y[1], y[2], y[3]);
        if !u.is_finite() || !v.is_finite() || !du.is_finite() || !dv.is_finite() {
            *self.error.borrow_mut() = Some(B123dError::invalid_geometry(
                "geodesic state became non-finite",
            ));
            *dy = Vector4::zeros();
            return;
        }
        match self.frame.christoffel_symbols(u, v) {
            Ok(gamma) => {
                let (ddu, ddv) = gamma.geodesic_acceleration(du, dv);
                if !ddu.is_finite() || !ddv.is_finite() {
                    *self.error.borrow_mut() = Some(B123dError::invalid_geometry(
                        "geodesic acceleration became non-finite",
                    ));
                    *dy = Vector4::zeros();
                    return;
                }
                dy[0] = du;
                dy[1] = dv;
                dy[2] = ddu;
                dy[3] = ddv;
            }
            Err(err) => {
                *self.error.borrow_mut() = Some(err);
                *dy = Vector4::zeros();
            }
        }
    }

    fn solout(&mut self, _s: f64, _y: &Vector4<f64>, _dy: &Vector4<f64>) -> bool {
        self.error.borrow().is_some()
    }
}

// ---------------------------------------------------------------------------
// Internal mapping-selection & analytic geometry recovery helpers
// ---------------------------------------------------------------------------

fn validate_tolerance(tolerance: f64) -> Result<()> {
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(B123dError::invalid_argument(
            "UVFrame tolerance must be positive and finite",
        ));
    }
    Ok(())
}

fn face_placement(face: &Face) -> Location {
    face.try_as_occt()
        .ok()
        .and_then(|s| topo_ds::shape_get_location(s).ok())
        .and_then(|m| Location::from_trsf4x4(Trsf4x4 { m }).ok())
        .unwrap_or_else(Location::identity)
}

fn select_mapping(
    surface: &SurfaceAdaptor,
    origin_uv: (f64, f64),
    derivs: &SurfaceDerivatives,
    tangent_x: Vector,
    tangent_y: Vector,
) -> Result<UvMapping> {
    let mode = uv_write_mode_info(surface.geom_type()).mode;
    match mode {
        UvWriteMode::PlanarAffine => {
            let mat = plane_uv_map(
                origin_uv.0,
                origin_uv.1,
                derivs.du,
                derivs.dv,
                tangent_x,
                tangent_y,
            )?;
            Ok(UvMapping::Affine(mat))
        }
        UvWriteMode::CylindricalAffine => {
            let radius = derivs.du.length();
            let mat = cylinder_uv_map(
                radius,
                origin_uv.0,
                origin_uv.1,
                derivs.du,
                derivs.dv,
                tangent_x,
                tangent_y,
            )?;
            Ok(UvMapping::Affine(mat))
        }
        UvWriteMode::ConicalSector => {
            if let Ok(sector) =
                recover_cone_sector(surface, origin_uv, derivs, tangent_x, tangent_y)
            {
                Ok(UvMapping::Cone(sector))
            } else {
                Ok(UvMapping::Geodesic)
            }
        }
        UvWriteMode::SphericalAzimuthal => {
            if let Ok(sphere_map) =
                recover_sphere_map(surface, origin_uv, derivs.point, tangent_x, tangent_y)
            {
                Ok(UvMapping::Sphere(sphere_map))
            } else {
                Ok(UvMapping::Geodesic)
            }
        }
        UvWriteMode::GeodesicExponential => Ok(UvMapping::Geodesic),
    }
}

/// Recover exact [`ConeSector`] parameters from any OCCT-parameterized conical
/// surface `S(u, v) = C + (R + v sin α)(cos u X + sin u Y) + (v cos α) Z`.
fn recover_cone_sector(
    surface: &SurfaceAdaptor,
    origin_uv: (f64, f64),
    derivs: &SurfaceDerivatives,
    tangent_x: Vector,
    tangent_y: Vector,
) -> Result<ConeSector> {
    let (u0, v0) = origin_uv;
    let radial_vec_at = |v: f64| -> Result<Vector> {
        let p0 = surface.eval_point(0.0, v)?;
        let p_pi = surface.eval_point(PI, v)?;
        Ok((p0 - p_pi) * 0.5)
    };
    let q0 = radial_vec_at(v0)?;
    let r0 = q0.length();
    if !r0.is_finite() || r0 <= 1e-12 {
        return Err(B123dError::invalid_geometry(
            "cone origin sits too close to the apex",
        ));
    }
    let e_radial = q0 / r0;
    let delta_v = 1.0;
    let q1 = radial_vec_at(v0 + delta_v)?;
    let sin_alpha = ((q1 - q0).dot(e_radial) / delta_v).clamp(-1.0, 1.0);
    let semi_angle = sin_alpha.asin();
    let ref_radius = (r0 - v0 * sin_alpha).max(0.0);

    ConeSector::new(
        ref_radius, semi_angle, u0, v0, derivs.du, derivs.dv, tangent_x, tangent_y,
    )
}

/// Recover exact [`SphereAzimuthalMap`] parameters from any OCCT-parameterized
/// spherical surface `S(u, v) = C + R(cos v cos u X + cos v sin u Y + sin v Z)`.
fn recover_sphere_map(
    surface: &SurfaceAdaptor,
    origin_uv: (f64, f64),
    origin_3d: Vector,
    tangent_x: Vector,
    tangent_y: Vector,
) -> Result<SphereAzimuthalMap> {
    let p_x_pos = surface.eval_point(0.0, 0.0)?;
    let p_x_neg = surface.eval_point(PI, 0.0)?;
    let p_y_pos = surface.eval_point(FRAC_PI_2, 0.0)?;
    let p_z_pos = surface.eval_point(0.0, FRAC_PI_2)?;

    let center = (p_x_pos + p_x_neg) * 0.5;
    let radius = (p_x_pos - center).length();
    if !radius.is_finite() || radius <= 1e-12 {
        return Err(B123dError::invalid_geometry(
            "degenerate spherical surface radius",
        ));
    }
    let sphere_x = (p_x_pos - center).try_normalized()?;
    let sphere_y = (p_y_pos - center).try_normalized()?;
    let sphere_z = (p_z_pos - center).try_normalized()?;
    let n0 = (origin_3d - center).try_normalized()?;

    Ok(SphereAzimuthalMap {
        radius,
        n0,
        u0: origin_uv.0,
        tangent_x,
        tangent_y,
        sphere_x,
        sphere_y,
        sphere_z,
    })
}

// ---------------------------------------------------------------------------
// Built-in analytic ParametricSurface primitives
// ---------------------------------------------------------------------------

/// Analytic sphere matching OCCT's `Geom_SphericalSurface` parameterization:
/// `S(u, v) = center + radius * (cos v cos u, cos v sin u, sin v)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnalyticSphere {
    /// Center of the sphere.
    pub center: Vector,
    /// Radius `R > 0`.
    pub radius: f64,
}

impl AnalyticSphere {
    /// Unit sphere centered at the origin (`R = 1.0`).
    #[inline]
    pub const fn unit() -> Self {
        Self {
            center: Vector::ZERO,
            radius: 1.0,
        }
    }

    /// Construct a sphere with `center` and `radius`.
    pub fn new(center: Vector, radius: f64) -> Result<Self> {
        if !radius.is_finite() || radius <= 0.0 {
            return Err(B123dError::invalid_argument(
                "sphere radius must be positive and finite",
            ));
        }
        Ok(Self { center, radius })
    }
}

impl ParametricSurface for AnalyticSphere {
    fn eval_point(&self, u: f64, v: f64) -> Result<Vector> {
        let (su, cu) = u.sin_cos();
        let (sv, cv) = v.sin_cos();
        Ok(self.center + Vector::new(cv * cu, cv * su, sv) * self.radius)
    }

    fn eval_derivatives(&self, u: f64, v: f64) -> Result<SurfaceDerivatives> {
        let (su, cu) = u.sin_cos();
        let (sv, cv) = v.sin_cos();
        let r = self.radius;
        Ok(SurfaceDerivatives {
            point: self.center + Vector::new(cv * cu, cv * su, sv) * r,
            du: Vector::new(-cv * su, cv * cu, 0.0) * r,
            dv: Vector::new(-sv * cu, -sv * su, cv) * r,
            duu: Vector::new(-cv * cu, -cv * su, 0.0) * r,
            duv: Vector::new(sv * su, -sv * cu, 0.0) * r,
            dvv: Vector::new(-cv * cu, -cv * su, -sv) * r,
        })
    }

    fn bounds(&self) -> [f64; 4] {
        [0.0, TAU, -FRAC_PI_2, FRAC_PI_2]
    }

    fn periods(&self) -> Vec<Period> {
        vec![Period::u(0.0, TAU)]
    }

    fn geom_type(&self) -> GeomType {
        GeomType::Sphere
    }
}

/// Analytic cylinder matching OCCT's `Geom_CylindricalSurface` parameterization:
/// `S(u, v) = (radius * cos u, radius * sin u, v)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnalyticCylinder {
    /// Cylinder radius `R > 0`.
    pub radius: f64,
}

impl AnalyticCylinder {
    /// Construct a cylinder of `radius` around the Z axis.
    pub fn new(radius: f64) -> Result<Self> {
        if !radius.is_finite() || radius <= 0.0 {
            return Err(B123dError::invalid_argument(
                "cylinder radius must be positive and finite",
            ));
        }
        Ok(Self { radius })
    }
}

impl ParametricSurface for AnalyticCylinder {
    fn eval_point(&self, u: f64, v: f64) -> Result<Vector> {
        let (su, cu) = u.sin_cos();
        Ok(Vector::new(self.radius * cu, self.radius * su, v))
    }

    fn eval_derivatives(&self, u: f64, v: f64) -> Result<SurfaceDerivatives> {
        let (su, cu) = u.sin_cos();
        let r = self.radius;
        Ok(SurfaceDerivatives {
            point: Vector::new(r * cu, r * su, v),
            du: Vector::new(-r * su, r * cu, 0.0),
            dv: Vector::Z,
            duu: Vector::new(-r * cu, -r * su, 0.0),
            duv: Vector::ZERO,
            dvv: Vector::ZERO,
        })
    }

    fn bounds(&self) -> [f64; 4] {
        [0.0, TAU, -1e100, 1e100]
    }

    fn periods(&self) -> Vec<Period> {
        vec![Period::u(0.0, TAU)]
    }

    fn geom_type(&self) -> GeomType {
        GeomType::Cylinder
    }
}

/// Analytic cone matching OCCT's `Geom_ConicalSurface` parameterization:
/// `S(u, v) = ((ref_radius + v sin α) cos u, (ref_radius + v sin α) sin u, v cos α)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnalyticCone {
    /// Radius at `v = 0`.
    pub ref_radius: f64,
    /// Signed half-angle `α` in radians (`|α| ∈ (0, π/2)`).
    pub semi_angle: f64,
}

impl AnalyticCone {
    /// Construct a cone around the Z axis.
    pub fn new(ref_radius: f64, semi_angle: f64) -> Result<Self> {
        if !ref_radius.is_finite() || ref_radius < 0.0 {
            return Err(B123dError::invalid_argument(
                "cone ref_radius must be non-negative and finite",
            ));
        }
        if !semi_angle.is_finite() || semi_angle.abs() <= 1e-12 || semi_angle.abs() >= FRAC_PI_2 {
            return Err(B123dError::invalid_argument(
                "cone semi_angle magnitude must lie strictly in (0, pi/2)",
            ));
        }
        Ok(Self {
            ref_radius,
            semi_angle,
        })
    }
}

impl ParametricSurface for AnalyticCone {
    fn eval_point(&self, u: f64, v: f64) -> Result<Vector> {
        let (su, cu) = u.sin_cos();
        let (sa, ca) = self.semi_angle.sin_cos();
        let r = self.ref_radius + v * sa;
        Ok(Vector::new(r * cu, r * su, v * ca))
    }

    fn eval_derivatives(&self, u: f64, v: f64) -> Result<SurfaceDerivatives> {
        let (su, cu) = u.sin_cos();
        let (sa, ca) = self.semi_angle.sin_cos();
        let r = self.ref_radius + v * sa;
        Ok(SurfaceDerivatives {
            point: Vector::new(r * cu, r * su, v * ca),
            du: Vector::new(-r * su, r * cu, 0.0),
            dv: Vector::new(sa * cu, sa * su, ca),
            duu: Vector::new(-r * cu, -r * su, 0.0),
            duv: Vector::new(-sa * su, sa * cu, 0.0),
            dvv: Vector::ZERO,
        })
    }

    fn bounds(&self) -> [f64; 4] {
        [0.0, TAU, -1e100, 1e100]
    }

    fn periods(&self) -> Vec<Period> {
        vec![Period::u(0.0, TAU)]
    }

    fn geom_type(&self) -> GeomType {
        GeomType::Cone
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::enums::ShapeType;

    /// Compute discrete 3D polyline arc length along a sequence of UV samples.
    fn surface_polyline_length(frame: &UvFrame, uvs: &[(f64, f64)]) -> f64 {
        uvs.windows(2)
            .map(|w| {
                let p0 = frame.eval_point(w[0].0, w[0].1).unwrap();
                let p1 = frame.eval_point(w[1].0, w[1].1).unwrap();
                (p1 - p0).length()
            })
            .sum()
    }

    /// Extract the first face of matching `GeomType` from a solid shape.
    fn extract_face_of_type(solid: &b123d_occt_sys::OcctShape, kind: GeomType) -> Face {
        let faces_comp = topo_ds::shape_explore(
            solid,
            ShapeType::Face.to_occt_int(),
            ShapeType::Shape.to_occt_int(),
        )
        .unwrap();
        let n = topo_ds::compound_nb_children(&faces_comp);
        for i in 0..n {
            let child = topo_ds::compound_get_child(&faces_comp, i).unwrap();
            let raw_t = geom::face_surface_type(&child).unwrap();
            if GeomType::from_occt_surface_int(raw_t) == Some(kind) {
                return Face::from_raw_checked(child).unwrap();
            }
        }
        panic!("no face of type {kind:?} found in solid");
    }

    #[test]
    fn unit_sphere_geodesic_oblique_great_circle_analytic() {
        let sphere = Arc::new(AnalyticSphere::unit());
        let frame = UvFrame::from_parametric(sphere, (0.0, 0.0), Vector::Y, 1e-6)
            .unwrap()
            .with_mapping(UvMapping::Geodesic);

        // Metric and Christoffel symbols at latitude v = 30°
        let v_check = 30.0_f64.to_radians();
        let metric = frame.eval_metric(0.4, v_check).unwrap();
        assert!((metric.e - v_check.cos().powi(2)).abs() < 1e-12);
        assert!(metric.f.abs() < 1e-12);
        assert!((metric.g - 1.0).abs() < 1e-12);

        let gamma = frame.christoffel_symbols(0.4, v_check).unwrap();
        assert!(gamma.u_uu.abs() < 1e-12);
        assert!((gamma.u_uv - (-v_check.tan())).abs() < 1e-12);
        assert!(gamma.u_vv.abs() < 1e-12);
        assert!((gamma.v_uu - (v_check.sin() * v_check.cos())).abs() < 1e-12);
        assert!(gamma.v_uv.abs() < 1e-12);
        assert!(gamma.v_vv.abs() < 1e-12);

        // Oblique great circle leaving equator (u=0, v=0) at azimuth α = 45°
        // for arc length s = 1.2 rad (exercises both Γ^u_{uv} and Γ^v_{uu}).
        let alpha = 45.0_f64.to_radians();
        let distance = 1.2_f64;
        let start_uv = (0.0, 0.0);
        let dir_uv = (alpha.cos(), alpha.sin());

        let path = frame
            .integrate_geodesic(start_uv, dir_uv, distance)
            .unwrap();
        assert!(
            path.len() >= 9,
            "expected adaptive samples, got {}",
            path.len()
        );
        assert_eq!(path[0], start_uv);

        let (u_end, v_end) = *path.last().unwrap();
        let p_end = frame.eval_point(u_end, v_end).unwrap();

        // Exact great-circle endpoint on unit sphere:
        // p(s) = (cos s, sin s cos α, sin s sin α)
        let p_exact = Vector::new(
            distance.cos(),
            distance.sin() * alpha.cos(),
            distance.sin() * alpha.sin(),
        );
        let u_exact = p_exact.y.atan2(p_exact.x);
        let v_exact = p_exact.z.asin();

        assert!(
            (u_end - u_exact).abs() < 1e-8,
            "u error too large: got {u_end}, expected {u_exact}"
        );
        assert!(
            (v_end - v_exact).abs() < 1e-8,
            "v error too large: got {v_end}, expected {v_exact}"
        );
        assert!(
            (p_end - p_exact).length() < 1e-8,
            "3D endpoint error too large: {}",
            (p_end - p_exact).length()
        );

        // Exact great-circle arc length between start and end equals `distance`
        let p_start = frame.eval_point(start_uv.0, start_uv.1).unwrap();
        let central_angle = p_start.dot(p_end).clamp(-1.0, 1.0).acos();
        assert!(
            (central_angle - distance).abs() < 1e-8,
            "great-circle arc length mismatch: got {central_angle}, expected {distance}"
        );

        // Piecewise chord length closely approximates `distance` from below
        let chord_len = surface_polyline_length(&frame, &path);
        assert!(chord_len <= distance + 1e-8);
        assert!(
            (distance - chord_len) < 1e-2,
            "polyline chord length {chord_len} diverged from {distance}"
        );

        // Verify exponential map via `UvFrame::to_uv` agrees with closed-form sphere map
        let flat_x = distance * alpha.cos();
        let flat_y = distance * alpha.sin();
        let (u_exp, v_exp) = frame.to_uv(flat_x, flat_y).unwrap();
        assert!((u_exp - u_exact).abs() < 1e-8);
        assert!((v_exp - v_exact).abs() < 1e-8);
    }

    #[test]
    fn unit_sphere_geodesic_on_occt_face() {
        let sphere_solid = brep_builder::make_sphere(1.0, TAU).unwrap();
        let sphere_face = extract_face_of_type(&sphere_solid, GeomType::Sphere);
        assert_eq!(
            uv_write_mode_info_for_face(&sphere_face).unwrap().mode,
            UvWriteMode::SphericalAzimuthal
        );

        let loc = Location::from_position(Vector::new(1.0, 0.0, 0.0));
        let frame = UvFrame::at(&sphere_face, loc, 1e-5).unwrap();

        // Compare Dopri5 geodesic on OCCT Geom_SphericalSurface (using FD derivatives)
        // against the exact great circle for a 90° oblique arc (s = π/2).
        let alpha = 35.0_f64.to_radians();
        let distance = FRAC_PI_2;
        let path = frame
            .integrate_geodesic((0.0, 0.0), (alpha.cos(), alpha.sin()), distance)
            .unwrap();
        let (u_end, v_end) = *path.last().unwrap();
        let p_end = frame.eval_point(u_end, v_end).unwrap();

        // At s = π/2 from (1, 0, 0) along (0, cos α, sin α), exact point is (0, cos α, sin α)
        let p_exact = Vector::new(0.0, alpha.cos(), alpha.sin());
        assert!(
            (p_end - p_exact).length() < 1e-6,
            "OCCT sphere geodesic endpoint error: {}",
            (p_end - p_exact).length()
        );
        // Compare against analytic SphereAzimuthalMap fast path
        let (u_fast, v_fast) = frame
            .to_uv(distance * alpha.cos(), distance * alpha.sin())
            .unwrap();
        let p_fast = frame.eval_point(u_fast, v_fast).unwrap();
        assert!((p_fast - p_exact).length() < 1e-9);
    }

    #[test]
    fn cylinder_helix_geodesic_and_affine_fast_path() {
        let radius = 3.0_f64;
        let cyl_solid = brep_builder::make_cylinder(radius, 20.0, TAU).unwrap();
        let cyl_face = extract_face_of_type(&cyl_solid, GeomType::Cylinder);
        assert_eq!(
            uv_write_mode_info_for_face(&cyl_face).unwrap().mode,
            UvWriteMode::CylindricalAffine
        );

        // Place frame at (R, 0, 2) with flat X circumferential (+Y) and flat Y axial (+Z)
        let loc = Location::from_position_and_orientation(
            Vector::new(radius, 0.0, 2.0),
            Vector::new(0.0, 0.0, 90.0),
            b123d_core::enums::Intrinsic::XYZ,
        );
        let frame = UvFrame::at(&cyl_face, loc, 1e-6).unwrap();

        // Verify all Christoffel symbols vanish on a cylinder
        let gamma = frame.christoffel_symbols(0.5, 4.0).unwrap();
        assert!(gamma.u_uu.abs() < 1e-8);
        assert!(gamma.u_uv.abs() < 1e-8);
        assert!(gamma.u_vv.abs() < 1e-8);
        assert!(gamma.v_uu.abs() < 1e-8);
        assert!(gamma.v_uv.abs() < 1e-8);
        assert!(gamma.v_vv.abs() < 1e-8);

        // Integrate a helix at pitch angle β = 30° over arc length L = 10.0.
        // Unnormalized UV direction (cos β / R, sin β) -> exact helix:
        // u(s) = u0 + (cos β / R) * s, v(s) = v0 + (sin β) * s.
        let beta = 30.0_f64.to_radians();
        let distance = 10.0_f64;
        let start_uv = (0.0, 2.0);
        // Pass an intentionally unnormalized UV direction (2x scaled) to verify
        // metric normalization inside `integrate_geodesic`.
        let dir_uv = (2.0 * beta.cos() / radius, 2.0 * beta.sin());

        let path = frame
            .integrate_geodesic(start_uv, dir_uv, distance)
            .unwrap();
        assert!(path.len() >= 9);
        let (u_end, v_end) = *path.last().unwrap();

        let u_exact = start_uv.0 + (beta.cos() / radius) * distance;
        let v_exact = start_uv.1 + beta.sin() * distance;

        assert!(
            (u_end - u_exact).abs() < 1e-8,
            "helix u mismatch: got {u_end}, expected {u_exact}"
        );
        assert!(
            (v_end - v_exact).abs() < 1e-8,
            "helix v mismatch: got {v_end}, expected {v_exact}"
        );

        // Verify cylinder affine fast path (`to_uv`) agrees with geodesic helix!
        let (u_aff, v_aff) = frame
            .to_uv(distance * beta.cos(), distance * beta.sin())
            .unwrap();
        assert!((u_aff - u_exact).abs() < 1e-8);
        assert!((v_aff - v_exact).abs() < 1e-8);

        // Every sample along the geodesic lies on the cylinder of radius `radius`
        for &(u, v) in &path {
            let p = frame.eval_point(u, v).unwrap();
            assert!((p.x.hypot(p.y) - radius).abs() < 1e-9);
        }
    }

    #[test]
    fn cone_sector_analytic_unrolling_is_isometric() {
        let ref_radius = 4.0_f64;
        let semi_angle = 30.0_f64.to_radians();
        let cone = Arc::new(AnalyticCone::new(ref_radius, semi_angle).unwrap());
        let frame = UvFrame::from_parametric(cone, (0.0, 2.0), Vector::Y, 1e-6).unwrap();
        assert_eq!(frame.mode_info().mode, UvWriteMode::ConicalSector);

        let sector = match frame.mapping {
            UvMapping::Cone(s) => s,
            other => panic!("expected UvMapping::Cone, got {other:?}"),
        };

        // Round-trip flat -> uv -> flat and polar -> uv -> polar
        let (x, y) = (2.5, 1.75);
        let (u, v) = sector.to_uv(x, y);
        let (x_rt, y_rt) = sector.to_flat(u, v);
        assert!((x_rt - x).abs() < 1e-12);
        assert!((y_rt - y).abs() < 1e-12);

        let (r, theta) = sector.to_polar(x, y);
        let (x_p, y_p) = sector.from_polar(r, theta);
        assert!((x_p - x).abs() < 1e-12);
        assert!((y_p - y).abs() < 1e-12);

        // Cone is developable: analytic sector map must match Dopri5 geodesic!
        let distance = x.hypot(y);
        let heading = (frame.tangent_x * x + frame.tangent_y * y) / distance;
        let dir_uv = frame.tangent_to_uv_dir(heading).unwrap();
        let (u_geo, v_geo) = frame
            .integrate_geodesic_end(frame.origin_uv, dir_uv, distance)
            .unwrap();
        assert!(
            (u - u_geo).abs() < 1e-7 && (v - v_geo).abs() < 1e-7,
            "cone sector ({u}, {v}) vs geodesic ({u_geo}, {v_geo})"
        );
    }

    #[test]
    fn mode_info_and_vertex_pool_and_span_helpers() {
        let plane_info = uv_write_mode_info(GeomType::Plane);
        assert!(plane_info.is_affine && plane_info.is_developable && plane_info.is_analytic);
        assert_eq!(plane_info.mode, UvWriteMode::PlanarAffine);

        let bspline_info = uv_write_mode_info(GeomType::BSpline);
        assert!(
            !bspline_info.is_affine && !bspline_info.is_developable && !bspline_info.is_analytic
        );
        assert_eq!(bspline_info.mode, UvWriteMode::GeodesicExponential);

        // VertexPool merges nearby points and keeps distant ones separate
        let mut pool = VertexPool::new();
        let v1 = pool.at(Vector::new(1.0, 2.0, 3.0)).unwrap();
        let v2 = pool.at(Vector::new(1.0 + 1e-7, 2.0, 3.0)).unwrap();
        let v3 = pool.at(Vector::new(5.0, 0.0, 0.0)).unwrap();
        assert_eq!(pool.len(), 2);
        assert!(v1.is_same(&v2));
        assert!(!v1.is_same(&v3));

        // Span merging & seam-crossing helpers
        assert_eq!(periods_crossed(-0.5, 7.0, TAU), vec![0, 1]);
        assert!(same_spans(&[(0.0, 1.0), (1.0, 2.0)], &[(0.0, 2.0)]));
        assert!(!same_spans(&[(0.0, 1.0)], &[(0.0, 1.5)]));
    }

    #[test]
    fn plane_and_cone_occt_fast_paths() {
        // Planar OCCT face (top face of box)
        let box_solid = brep_builder::make_box(10.0, 10.0, 5.0).unwrap();
        let plane_face = extract_face_of_type(&box_solid, GeomType::Plane);
        assert_eq!(
            uv_write_mode_info_for_face(&plane_face).unwrap().mode,
            UvWriteMode::PlanarAffine
        );
        let plane_frame = UvFrame::at(
            &plane_face,
            Location::from_position(Vector::new(2.0, 3.0, 0.0)),
            1e-6,
        )
        .unwrap();
        let p_surf = plane_frame.to_surface_point(1.5, -0.5).unwrap();
        let expected =
            plane_frame.origin_3d + plane_frame.tangent_x * 1.5 - plane_frame.tangent_y * 0.5;
        assert!((p_surf - expected).length() < 1e-9);

        // Conical OCCT face (frustum narrowing from R=4 to R=1.5 over height 5)
        let cone_solid = brep_builder::make_cone(4.0, 1.5, 5.0, TAU).unwrap();
        let cone_face = extract_face_of_type(&cone_solid, GeomType::Cone);
        assert_eq!(
            uv_write_mode_info_for_face(&cone_face).unwrap().mode,
            UvWriteMode::ConicalSector
        );
        let cone_surf = SurfaceAdaptor::from_face(&cone_face).unwrap();
        let p_mid = cone_surf.eval_point(0.0, 2.0).unwrap();
        let cone_frame = UvFrame::at(
            &cone_face,
            Location::from_position_and_orientation(
                p_mid,
                Vector::new(0.0, 0.0, 90.0),
                b123d_core::enums::Intrinsic::XYZ,
            ),
            1e-6,
        )
        .unwrap();
        assert!(matches!(cone_frame.mapping, UvMapping::Cone(_)));

        let (x, y) = (1.2, 0.8);
        let (u_fast, v_fast) = cone_frame.to_uv(x, y).unwrap();
        let dist = x.hypot(y);
        let heading = (cone_frame.tangent_x * x + cone_frame.tangent_y * y) / dist;
        let dir_uv = cone_frame.tangent_to_uv_dir(heading).unwrap();
        let (u_geo, v_geo) = cone_frame
            .integrate_geodesic_end(cone_frame.origin_uv, dir_uv, dist)
            .unwrap();
        assert!(
            (u_fast - u_geo).abs() < 1e-6 && (v_fast - v_geo).abs() < 1e-6,
            "OCCT cone sector ({u_fast}, {v_fast}) vs geodesic ({u_geo}, {v_geo})"
        );
    }

    #[test]
    fn geodesic_edge_cases_and_run_chaining() {
        let sphere = Arc::new(AnalyticSphere::unit());
        let frame = UvFrame::from_parametric(sphere, (0.0, 0.0), Vector::Y, 1e-6).unwrap();

        // Zero distance returns the starting point without invoking the solver
        let zero_path = frame
            .integrate_geodesic((0.2, 0.1), (1.0, 0.0), 0.0)
            .unwrap();
        assert_eq!(zero_path, vec![(0.2, 0.1)]);

        // Invalid inputs are cleanly rejected
        assert!(frame
            .integrate_geodesic((0.0, 0.0), (0.0, 0.0), 1.0)
            .is_err());
        assert!(frame
            .integrate_geodesic((0.0, 0.0), (1.0, 0.0), -0.5)
            .is_err());
        // Pole at v = +π/2 has degenerate metric
        assert!(frame.christoffel_symbols(0.0, FRAC_PI_2).is_err());

        // Chaining 4 unordered runs into one closed UV-plane loop
        let p0 = Vector::new(0.0, 0.0, 0.0);
        let p1 = Vector::new(1.0, 0.0, 0.0);
        let p2 = Vector::new(1.0, 1.0, 0.0);
        let p3 = Vector::new(0.0, 1.0, 0.0);
        let mk_edge = |a: Vector, b: Vector| {
            Edge::from_raw_checked(
                brep_builder::make_edge_two_pts(&[a.x, a.y, a.z], &[b.x, b.y, b.z]).unwrap(),
            )
            .unwrap()
        };
        let runs = vec![
            Run::new(mk_edge(p0, p1), false, p0, p1),
            Run::new(mk_edge(p2, p3), false, p2, p3),
            Run::new(mk_edge(p3, p0), false, p3, p0),
            Run::new(mk_edge(p1, p2), false, p1, p2),
        ];
        let loops = chain_runs(runs).unwrap();
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].len(), 4);
    }
}
