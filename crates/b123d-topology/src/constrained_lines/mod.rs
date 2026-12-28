//! 2D geometric constraint architecture, planar frame projection, OCCT
//! `Geom2dGcc` wrapper contracts, and solution conversion/selection helpers.
//!
//! This module defines the shared architectural foundation for 2D constrained
//! line and arc/circle construction in `b123d-topology`, porting upstream
//! `build123d/topology/constrained_lines.py` and generalizing it from
//! `Plane::XY` to arbitrary right-handed [`Plane`] working frames.
//!
//! ## Submodules
//!
//! - `solver` *(Wave 2B)*: High-level constrained line and constrained arc
//!   solvers built on top of the contracts and helpers in this module.

pub mod solver;

use std::f64::consts::TAU;
use std::fmt;

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::GeomType;
use b123d_core::geometry::{Axis, Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::common::{self, OcctGeom2dCurve, OcctGeomSurface, OcctShape};
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::{brep_builder, fillet_offset, geom, hlr_extrema, topo_ds};

use crate::types::{Edge, ShapeList, Vertex};

pub use b123d_core::enums::{Sagitta, Tangency};
pub use b123d_occt_sys::hlr_extrema::ffi::{GccCirc2dSolution, GccLine2dSolution};
pub use b123d_occt_sys::hlr_extrema::gcc_position;

/// Angular threshold below which a full-turn circular span is treated as a
/// closed `2π` circle (matching `b123d-occt-sys`'s `make_edge_circle`).
const FULL_CIRCLE_EPS: f64 = 1.0e-12;

/// Default half-length used when converting an infinite [`Axis`] into an
/// auxiliary 3D line edge for OCCT `Geom2d_Curve` projection.
pub const DEFAULT_AXIS_PROJECTION_HALF_LENGTH: f64 = 1.0;

// ---------------------------------------------------------------------------
// Qualifier conversion helpers (`Tangency` <-> OCCT `GccEnt_Position`)
// ---------------------------------------------------------------------------

/// Convert a [`Tangency`] qualifier into the OCCT `GccEnt_Position` byte used
/// by `b123d_occt_sys::hlr_extrema::ffi::gcc_*`.
#[inline]
pub const fn tangency_to_gcc_position(tangency: Tangency) -> u8 {
    match tangency {
        Tangency::Unqualified => gcc_position::UNQUALIFIED,
        Tangency::Enclosing => gcc_position::ENCLOSING,
        Tangency::Enclosed => gcc_position::ENCLOSED,
        Tangency::Outside => gcc_position::OUTSIDE,
    }
}

/// Convert an OCCT `GccEnt_Position` byte (`0..=3`) back into [`Tangency`].
///
/// Returns `None` for [`gcc_position::NO_QUALIFIER`] (`4`) or any unrecognized
/// value.
#[inline]
pub const fn tangency_from_gcc_position(position: u8) -> Option<Tangency> {
    match position {
        gcc_position::UNQUALIFIED => Some(Tangency::Unqualified),
        gcc_position::ENCLOSING => Some(Tangency::Enclosing),
        gcc_position::ENCLOSED => Some(Tangency::Enclosed),
        gcc_position::OUTSIDE => Some(Tangency::Outside),
        _ => None,
    }
}

/// Return `true` if a raw OCCT `GccEnt_Position` byte satisfies the requested
/// [`Tangency`] constraint.
///
/// [`Tangency::Unqualified`] acts as a wildcard and accepts any OCCT qualifier
/// (including [`gcc_position::NO_QUALIFIER`] for point targets).
#[inline]
pub const fn tangency_matches(expected: Tangency, actual_gcc_position: u8) -> bool {
    match expected {
        Tangency::Unqualified => true,
        _ => tangency_to_gcc_position(expected) == actual_gcc_position,
    }
}

// ---------------------------------------------------------------------------
// Canonical 2D constraint targets & problem specifications
// ---------------------------------------------------------------------------

/// An individual geometric target in a 2D constraint problem.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum ConstraintTarget {
    /// Fixed 3D point (projected into the working plane).
    Point(Vector),
    /// 1D topological curve (`Edge`) lying in or projected onto the working plane.
    Curve(Edge),
    /// Directed infinite reference line (`Axis`) lying in the working plane.
    Axis(Axis),
}

impl ConstraintTarget {
    /// Construct a [`ConstraintTarget::Point`] from any [`VectorLike`] value.
    #[inline]
    pub fn point(pt: impl VectorLike) -> Self {
        Self::Point(pt.to_vector())
    }

    /// Construct a [`ConstraintTarget::Point`] from a topological [`Vertex`].
    pub fn from_vertex(vertex: &Vertex) -> Result<Self> {
        let coords = topo_ds::vertex_point(vertex.try_as_occt()?).map_err(B123dError::occt)?;
        Ok(Self::Point(Vector::new(coords[0], coords[1], coords[2])))
    }

    /// Construct a [`ConstraintTarget::Curve`] from an [`Edge`].
    #[inline]
    pub fn curve(edge: Edge) -> Self {
        Self::Curve(edge)
    }

    /// Construct a [`ConstraintTarget::Axis`] from an [`Axis`].
    #[inline]
    pub fn axis(axis: Axis) -> Self {
        Self::Axis(axis)
    }

    /// Returns `true` if this target is a [`ConstraintTarget::Point`].
    #[inline]
    pub const fn is_point(&self) -> bool {
        matches!(self, Self::Point(_))
    }

    /// Returns `true` if this target is a [`ConstraintTarget::Curve`].
    #[inline]
    pub const fn is_curve(&self) -> bool {
        matches!(self, Self::Curve(_))
    }

    /// Returns `true` if this target is a [`ConstraintTarget::Axis`].
    #[inline]
    pub const fn is_axis(&self) -> bool {
        matches!(self, Self::Axis(_))
    }

    /// Returns `true` if this target represents a 1D curve or axis rather than a point.
    #[inline]
    pub const fn is_curve_like(&self) -> bool {
        matches!(self, Self::Curve(_) | Self::Axis(_))
    }
}

impl From<Vector> for ConstraintTarget {
    #[inline]
    fn from(value: Vector) -> Self {
        Self::Point(value)
    }
}

impl From<Edge> for ConstraintTarget {
    #[inline]
    fn from(value: Edge) -> Self {
        Self::Curve(value)
    }
}

impl From<Axis> for ConstraintTarget {
    #[inline]
    fn from(value: Axis) -> Self {
        Self::Axis(value)
    }
}

/// A [`ConstraintTarget`] paired with a [`Tangency`] qualifier.
///
/// Mirrors upstream `tuple[Edge | Axis, Tangency] | Edge | Axis | Vector`.
#[derive(Clone, Debug)]
pub struct QualifiedTarget {
    /// Target point, curve, or reference axis.
    pub target: ConstraintTarget,
    /// Relative position / tangency qualifier (ignored for point targets).
    pub tangency: Tangency,
}

impl QualifiedTarget {
    /// Construct a [`QualifiedTarget`] with an explicit [`Tangency`] qualifier.
    #[inline]
    pub fn new(target: impl Into<ConstraintTarget>, tangency: Tangency) -> Self {
        Self {
            target: target.into(),
            tangency,
        }
    }

    /// Construct an [`Tangency::Unqualified`] target.
    #[inline]
    pub fn unqualified(target: impl Into<ConstraintTarget>) -> Self {
        Self {
            target: target.into(),
            tangency: Tangency::Unqualified,
        }
    }

    /// Construct an unqualified point-incidence target.
    #[inline]
    pub fn point(pt: impl VectorLike) -> Self {
        Self::unqualified(ConstraintTarget::point(pt))
    }

    /// Construct a qualified curve tangency target.
    #[inline]
    pub fn curve(edge: Edge, tangency: Tangency) -> Self {
        Self {
            target: ConstraintTarget::Curve(edge),
            tangency,
        }
    }

    /// Construct a qualified axis tangency target.
    #[inline]
    pub fn axis(axis: Axis, tangency: Tangency) -> Self {
        Self {
            target: ConstraintTarget::Axis(axis),
            tangency,
        }
    }

    /// OCCT `GccEnt_Position` byte corresponding to `self.tangency`.
    #[inline]
    pub const fn gcc_position(&self) -> u8 {
        tangency_to_gcc_position(self.tangency)
    }
}

impl From<ConstraintTarget> for QualifiedTarget {
    #[inline]
    fn from(target: ConstraintTarget) -> Self {
        Self::unqualified(target)
    }
}

impl From<Vector> for QualifiedTarget {
    #[inline]
    fn from(value: Vector) -> Self {
        Self::unqualified(ConstraintTarget::Point(value))
    }
}

impl From<Edge> for QualifiedTarget {
    #[inline]
    fn from(value: Edge) -> Self {
        Self::unqualified(ConstraintTarget::Curve(value))
    }
}

impl From<Axis> for QualifiedTarget {
    #[inline]
    fn from(value: Axis) -> Self {
        Self::unqualified(ConstraintTarget::Axis(value))
    }
}

impl From<(Edge, Tangency)> for QualifiedTarget {
    #[inline]
    fn from((edge, tangency): (Edge, Tangency)) -> Self {
        Self::curve(edge, tangency)
    }
}

impl From<(Axis, Tangency)> for QualifiedTarget {
    #[inline]
    fn from((axis, tangency): (Axis, Tangency)) -> Self {
        Self::axis(axis, tangency)
    }
}

/// High-level discriminator for all 2D constrained line and arc problem families.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConstraintKind {
    /// Line tangent to two curves, or tangent to one curve and passing through a point.
    LineTwoTangents,
    /// Line tangent to one curve at a fixed angle or direction relative to a reference axis.
    LineTangentOriented,
    /// Circular arc of fixed radius tangent to two targets (`Geom2dGcc_Circ2d2TanRad`).
    ArcTwoTangentsRadius,
    /// Circular arc tangent to two targets with center on a locus curve (`Geom2dGcc_Circ2d2TanOn`).
    ArcTwoTangentsCenterOn,
    /// Circular arc tangent to three targets (`Geom2dGcc_Circ2d3Tan`).
    ArcThreeTangents,
    /// Full circle with fixed center tangent to one target (`Geom2dGcc_Circ2dTanCen`).
    CircleTangentCenter,
    /// Full circle of fixed radius tangent to one target with center on a locus curve
    /// (`Geom2dGcc_Circ2dTanOnRad`).
    CircleTangentCenterOnRadius,
}

/// Canonical specification of a 2D constrained-line problem.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum LineConstraint {
    /// Line tangent to two targets (curve + curve, or curve + point).
    ///
    /// Corresponds to upstream `_make_2tan_lines` (`Geom2dGcc_Lin2d2Tan`).
    TwoTangents {
        first: QualifiedTarget,
        second: QualifiedTarget,
    },
    /// Line tangent to a curve and forming `angle_rad` (radians, CCW in plane)
    /// with `reference`.
    ///
    /// Corresponds to upstream `_make_tan_oriented_lines` (`Geom2dGcc_Lin2dTanObl`).
    TangentAngle {
        tangent: QualifiedTarget,
        reference: Axis,
        /// Signed angle offset in radians measured CCW from `reference` in the working plane.
        angle_rad: f64,
    },
    /// Line tangent to a curve with an explicit 3D direction projected into the
    /// working plane and trimmed against `reference`.
    TangentDirection {
        tangent: QualifiedTarget,
        reference: Axis,
        /// Target direction vector (projected into the working plane).
        direction: Vector,
    },
}

impl LineConstraint {
    /// Return the [`ConstraintKind`] corresponding to this line constraint.
    #[inline]
    pub const fn kind(&self) -> ConstraintKind {
        match self {
            Self::TwoTangents { .. } => ConstraintKind::LineTwoTangents,
            Self::TangentAngle { .. } | Self::TangentDirection { .. } => {
                ConstraintKind::LineTangentOriented
            }
        }
    }
}

/// Canonical specification of a 2D constrained-arc or constrained-circle problem.
#[derive(Clone, Debug)]
pub enum ArcConstraint {
    /// Arc(s) of fixed `radius` tangent to two targets (`Geom2dGcc_Circ2d2TanRad`).
    TwoTangentsRadius {
        first: QualifiedTarget,
        second: QualifiedTarget,
        radius: f64,
        sagitta: Sagitta,
        /// Indices `(start_idx, end_idx)` into `[first, second]` selecting arc endpoints.
        arc_ends: (usize, usize),
    },
    /// Arc(s) tangent to two targets with center lying on `center_on`
    /// (`Geom2dGcc_Circ2d2TanOn`).
    TwoTangentsCenterOn {
        first: QualifiedTarget,
        second: QualifiedTarget,
        center_on: ConstraintTarget,
        sagitta: Sagitta,
        /// Indices `(start_idx, end_idx)` into `[first, second]` selecting arc endpoints.
        arc_ends: (usize, usize),
    },
    /// Arc(s) tangent to three targets (`Geom2dGcc_Circ2d3Tan`).
    ThreeTangents {
        first: QualifiedTarget,
        second: QualifiedTarget,
        third: QualifiedTarget,
        sagitta: Sagitta,
        /// Indices `(start_idx, end_idx)` into `[first, second, third]` selecting arc endpoints.
        arc_ends: (usize, usize),
    },
    /// Full circle(s) with fixed `center` tangent to `tangent`
    /// (`Geom2dGcc_Circ2dTanCen`).
    TangentCenter {
        tangent: QualifiedTarget,
        center: Vector,
    },
    /// Full circle(s) of fixed `radius` tangent to `tangent` with center on
    /// `center_on` (`Geom2dGcc_Circ2dTanOnRad`).
    TangentCenterOnRadius {
        tangent: QualifiedTarget,
        center_on: ConstraintTarget,
        radius: f64,
    },
}

impl ArcConstraint {
    /// Return the [`ConstraintKind`] corresponding to this arc/circle constraint.
    #[inline]
    pub const fn kind(&self) -> ConstraintKind {
        match self {
            Self::TwoTangentsRadius { .. } => ConstraintKind::ArcTwoTangentsRadius,
            Self::TwoTangentsCenterOn { .. } => ConstraintKind::ArcTwoTangentsCenterOn,
            Self::ThreeTangents { .. } => ConstraintKind::ArcThreeTangents,
            Self::TangentCenter { .. } => ConstraintKind::CircleTangentCenter,
            Self::TangentCenterOnRadius { .. } => ConstraintKind::CircleTangentCenterOnRadius,
        }
    }
}

/// Solver execution parameters: working plane and geometric/angular tolerances.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolverOptions {
    /// Working coordinate plane (defaults to [`Plane::XY`]).
    pub plane: Plane,
    /// Linear geometric tolerance (defaults to [`TOLERANCE`]).
    pub tolerance: f64,
    /// Angular tolerance in radians for `Geom2dGcc_Lin2d*` (defaults to [`TOLERANCE`]).
    pub angular_tolerance: f64,
}

impl Default for SolverOptions {
    #[inline]
    fn default() -> Self {
        Self {
            plane: Plane::XY,
            tolerance: TOLERANCE,
            angular_tolerance: TOLERANCE,
        }
    }
}

impl SolverOptions {
    /// Construct [`SolverOptions`] on `plane` with default [`TOLERANCE`].
    #[inline]
    pub const fn on_plane(plane: Plane) -> Self {
        Self {
            plane,
            tolerance: TOLERANCE,
            angular_tolerance: TOLERANCE,
        }
    }

    /// Return a copy with an updated working plane.
    #[inline]
    pub const fn with_plane(mut self, plane: Plane) -> Self {
        self.plane = plane;
        self
    }

    /// Return a copy with an updated linear tolerance.
    #[inline]
    pub const fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Return a copy with an updated angular tolerance (radians).
    #[inline]
    pub const fn with_angular_tolerance(mut self, angular_tolerance: f64) -> Self {
        self.angular_tolerance = angular_tolerance;
        self
    }

    /// Validate that linear and angular tolerances are finite and strictly positive.
    pub fn validate(&self) -> Result<()> {
        validate_positive_finite(self.tolerance, "tolerance")?;
        validate_positive_finite(self.angular_tolerance, "angular_tolerance")?;
        Ok(())
    }

    /// Construct a validated [`PlanarFrame`] from these options.
    pub fn planar_frame(&self) -> Result<PlanarFrame> {
        self.validate()?;
        PlanarFrame::new(self.plane, self.tolerance)
    }
}

// ---------------------------------------------------------------------------
// Solution structs & unified `ConstrainedSolution`
// ---------------------------------------------------------------------------

/// A single tangency or point-incidence contact point on a constrained solution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TangencyContact {
    /// Contact coordinates `(u, v)` in the working plane's 2D frame.
    pub point_2d: [f64; 2],
    /// Contact point lifted into global 3D coordinates.
    pub point_3d: Vector,
    /// Parameter of the contact on the solution curve.
    pub param_on_solution: f64,
    /// Parameter of the contact on the constraint argument curve (`0.0` for points).
    pub param_on_target: f64,
    /// Decoded [`Tangency`] qualifier (`None` for [`gcc_position::NO_QUALIFIER`]).
    pub qualifier: Option<Tangency>,
    /// Raw OCCT `GccEnt_Position` byte (`0..=4`).
    pub raw_qualifier: u8,
}

impl TangencyContact {
    /// Construct a [`TangencyContact`] from 2D plane coordinates and OCCT metadata.
    #[inline]
    pub fn from_2d(
        plane: &Plane,
        point_2d: [f64; 2],
        param_on_solution: f64,
        param_on_target: f64,
        raw_qualifier: u8,
    ) -> Self {
        Self {
            point_2d,
            point_3d: plane.from_local_coords((point_2d[0], point_2d[1], 0.0)),
            param_on_solution,
            param_on_target,
            qualifier: tangency_from_gcc_position(raw_qualifier),
            raw_qualifier,
        }
    }

    /// Return `true` if this contact satisfies `expected`.
    #[inline]
    pub const fn matches_tangency(&self, expected: Tangency) -> bool {
        tangency_matches(expected, self.raw_qualifier)
    }
}

/// Lifted 3D solution of a 2D constrained-line problem.
#[derive(Clone, Debug)]
pub struct ConstrainedLineSolution {
    /// Finite 3D line segment [`Edge`] connecting `contact1` and `contact2`.
    pub edge: Edge,
    /// Working plane in which the 2D solver ran.
    pub plane: Plane,
    /// 2D infinite line origin `(u, v)` in `plane`.
    pub origin_2d: [f64; 2],
    /// 2D unit direction `(du, dv)` in `plane`.
    pub dir_2d: [f64; 2],
    /// First tangency/incidence contact.
    pub contact1: TangencyContact,
    /// Second tangency/incidence/intersection contact.
    pub contact2: TangencyContact,
}

impl ConstrainedLineSolution {
    /// Euclidean segment length between `contact1` and `contact2`.
    #[inline]
    pub fn length(&self) -> f64 {
        (self.contact2.point_3d - self.contact1.point_3d).length()
    }

    /// Midpoint of the finite line segment in global 3D coordinates.
    #[inline]
    pub fn midpoint_3d(&self) -> Vector {
        (self.contact1.point_3d + self.contact2.point_3d) * 0.5
    }

    /// Minimum Euclidean distance in 3D from `point` to this line segment.
    pub fn distance_to_point(&self, point: Vector) -> f64 {
        point_to_segment_distance_3d(point, self.contact1.point_3d, self.contact2.point_3d)
    }

    /// Raw OCCT `GccEnt_Position` qualifiers `[qual1, qual2]`.
    #[inline]
    pub const fn qualifiers(&self) -> [u8; 2] {
        [self.contact1.raw_qualifier, self.contact2.raw_qualifier]
    }

    /// Return `true` if every qualifier in `expected` (in positional order)
    /// matches the corresponding contact on this line solution.
    pub fn matches_tangencies(&self, expected: &[Tangency]) -> bool {
        let quals = self.qualifiers();
        expected
            .iter()
            .enumerate()
            .all(|(idx, &req)| quals.get(idx).is_some_and(|&q| tangency_matches(req, q)))
    }
}

/// Lifted 3D solution of a 2D constrained-arc or constrained-circle problem.
#[derive(Clone, Debug)]
pub struct ConstrainedCircleSolution {
    /// Resulting 3D circular arc or full circle [`Edge`] in `plane`.
    pub edge: Edge,
    /// Working plane in which the 2D solver ran.
    pub plane: Plane,
    /// Circle center `(u, v)` in `plane`'s 2D frame.
    pub center_2d: [f64; 2],
    /// Circle center in global 3D coordinates.
    pub center_3d: Vector,
    /// Circle local X-axis direction `(dx, dy)` in `plane`'s 2D frame.
    pub x_dir_2d: [f64; 2],
    /// Circle radius.
    pub radius: f64,
    /// Parameter span `(u_start, u_end)` in radians along the circle (`u_end < u_start`
    /// denotes a reversed / clockwise arc).
    pub arc_params: (f64, f64),
    /// `true` when `edge` represents a full closed `2π` circle.
    pub is_full_circle: bool,
    /// First tangency/incidence contact.
    pub contact1: TangencyContact,
    /// Second tangency/incidence contact, if present.
    pub contact2: Option<TangencyContact>,
    /// Third tangency/incidence contact (3-tangent circles), if present.
    pub contact3: Option<TangencyContact>,
}

impl ConstrainedCircleSolution {
    /// Positive angular span of the arc in radians (`2π` for a full circle).
    #[inline]
    pub fn arc_span_rad(&self) -> f64 {
        if self.is_full_circle {
            TAU
        } else {
            (self.arc_params.1 - self.arc_params.0).abs()
        }
    }

    /// Arc length `radius * arc_span_rad()`.
    #[inline]
    pub fn arc_length(&self) -> f64 {
        self.radius * self.arc_span_rad()
    }

    /// Evaluate a point on this circle at angular parameter `theta` (radians
    /// relative to `x_dir_2d` in `plane`).
    pub fn point_at_angle(&self, theta: f64) -> Vector {
        let [ux, uy] = normalize_2d(self.x_dir_2d).unwrap_or([1.0, 0.0]);
        let (sin_t, cos_t) = theta.sin_cos();
        let dx = ux * cos_t - uy * sin_t;
        let dy = uy * cos_t + ux * sin_t;
        let u = self.center_2d[0] + self.radius * dx;
        let v = self.center_2d[1] + self.radius * dy;
        self.plane.from_local_coords((u, v, 0.0))
    }

    /// Midpoint of the arc (or `point_at_angle(0.0)` for a full circle) in 3D.
    #[inline]
    pub fn midpoint_3d(&self) -> Vector {
        if self.is_full_circle {
            self.point_at_angle(0.0)
        } else {
            self.point_at_angle(0.5 * (self.arc_params.0 + self.arc_params.1))
        }
    }

    /// Exact minimum Euclidean distance in 3D from `point` to this circular arc
    /// (or full circle).
    pub fn distance_to_point(&self, point: Vector) -> f64 {
        let local = self.plane.to_local_coords(point);
        let du = local.x - self.center_2d[0];
        let dv = local.y - self.center_2d[1];
        let [ux, uy] = normalize_2d(self.x_dir_2d).unwrap_or([1.0, 0.0]);
        // Express (du, dv) in the circle's local 2D frame (ux, uy) / (-uy, ux).
        let cx = du * ux + dv * uy;
        let cy = -du * uy + dv * ux;
        let r_pt = cx.hypot(cy);

        let d_in_plane = if self.is_full_circle {
            (r_pt - self.radius).abs()
        } else {
            let (u_start, u_end) = self.arc_params;
            let (a_lo, span) = if u_end >= u_start {
                (u_start, u_end - u_start)
            } else {
                (u_end, u_start - u_end)
            };
            let theta = cy.atan2(cx);
            let rel = forward_delta(a_lo, theta, 0.0, TAU, 0.0);
            if r_pt > TOLERANCE && rel <= span + TOLERANCE {
                (r_pt - self.radius).abs()
            } else {
                let p_start = self.point_at_angle(u_start);
                let p_end = self.point_at_angle(u_end);
                // In-plane distance to nearest arc endpoint.
                let lp1 = self.plane.to_local_coords(p_start);
                let lp2 = self.plane.to_local_coords(p_end);
                let d1 = (local.x - lp1.x).hypot(local.y - lp1.y);
                let d2 = (local.x - lp2.x).hypot(local.y - lp2.y);
                d1.min(d2)
            }
        };

        d_in_plane.hypot(local.z)
    }

    /// Raw OCCT `GccEnt_Position` qualifiers present on this circle solution.
    pub fn qualifiers(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(3);
        out.push(self.contact1.raw_qualifier);
        if let Some(c2) = &self.contact2 {
            out.push(c2.raw_qualifier);
        }
        if let Some(c3) = &self.contact3 {
            out.push(c3.raw_qualifier);
        }
        out
    }

    /// Return `true` if every qualifier in `expected` (in positional order)
    /// matches the corresponding contact on this circle solution.
    pub fn matches_tangencies(&self, expected: &[Tangency]) -> bool {
        let quals = self.qualifiers();
        expected
            .iter()
            .enumerate()
            .all(|(idx, &req)| quals.get(idx).is_some_and(|&q| tangency_matches(req, q)))
    }
}

/// Unified sum over 2D constrained line and circle/arc solutions.
#[derive(Clone, Debug)]
pub enum ConstrainedSolution {
    /// A constrained line segment solution.
    Line(ConstrainedLineSolution),
    /// A constrained circular arc or full circle solution.
    Circle(ConstrainedCircleSolution),
}

impl ConstrainedSolution {
    /// Borrow the constructed 3D [`Edge`].
    #[inline]
    pub fn edge(&self) -> &Edge {
        match self {
            Self::Line(sol) => &sol.edge,
            Self::Circle(sol) => &sol.edge,
        }
    }

    /// Consume this solution and return its 3D [`Edge`].
    #[inline]
    pub fn into_edge(self) -> Edge {
        match self {
            Self::Line(sol) => sol.edge,
            Self::Circle(sol) => sol.edge,
        }
    }

    /// Return the working [`Plane`] in which this solution was computed.
    #[inline]
    pub const fn plane(&self) -> Plane {
        match self {
            Self::Line(sol) => sol.plane,
            Self::Circle(sol) => sol.plane,
        }
    }

    /// Midpoint of the solution edge in global 3D coordinates.
    #[inline]
    pub fn midpoint_3d(&self) -> Vector {
        match self {
            Self::Line(sol) => sol.midpoint_3d(),
            Self::Circle(sol) => sol.midpoint_3d(),
        }
    }

    /// Minimum Euclidean distance in 3D from `point` to this solution geometry.
    #[inline]
    pub fn distance_to_point(&self, point: Vector) -> f64 {
        match self {
            Self::Line(sol) => sol.distance_to_point(point),
            Self::Circle(sol) => sol.distance_to_point(point),
        }
    }

    /// Raw OCCT `GccEnt_Position` qualifiers associated with this solution.
    pub fn qualifiers(&self) -> Vec<u8> {
        match self {
            Self::Line(sol) => sol.qualifiers().to_vec(),
            Self::Circle(sol) => sol.qualifiers(),
        }
    }

    /// Return `true` if all positional qualifiers in `expected` match this solution.
    #[inline]
    pub fn matches_tangencies(&self, expected: &[Tangency]) -> bool {
        match self {
            Self::Line(sol) => sol.matches_tangencies(expected),
            Self::Circle(sol) => sol.matches_tangencies(expected),
        }
    }

    /// Downcast reference to [`ConstrainedLineSolution`], if this is a line.
    #[inline]
    pub fn as_line(&self) -> Option<&ConstrainedLineSolution> {
        match self {
            Self::Line(sol) => Some(sol),
            Self::Circle(_) => None,
        }
    }

    /// Downcast reference to [`ConstrainedCircleSolution`], if this is a circle/arc.
    #[inline]
    pub fn as_circle(&self) -> Option<&ConstrainedCircleSolution> {
        match self {
            Self::Line(_) => None,
            Self::Circle(sol) => Some(sol),
        }
    }
}

impl From<ConstrainedLineSolution> for ConstrainedSolution {
    #[inline]
    fn from(sol: ConstrainedLineSolution) -> Self {
        Self::Line(sol)
    }
}

impl From<ConstrainedCircleSolution> for ConstrainedSolution {
    #[inline]
    fn from(sol: ConstrainedCircleSolution) -> Self {
        Self::Circle(sol)
    }
}

/// Collect the [`Edge`]s from any iterator of [`ConstrainedSolution`]s into a
/// [`ShapeList<Edge>`].
pub fn solutions_to_edge_list(
    solutions: impl IntoIterator<Item = ConstrainedSolution>,
) -> ShapeList<Edge> {
    solutions
        .into_iter()
        .map(ConstrainedSolution::into_edge)
        .collect()
}

// ---------------------------------------------------------------------------
// High-level solver contract (implemented by Wave 2B `solver` submodule)
// ---------------------------------------------------------------------------

/// Trait contract for 2D constrained line and arc/circle solvers.
///
/// Implemented in Wave 2B (`constrained_lines::solver`) using the OCCT
/// `Geom2dGcc` wrappers and projection helpers exported by this module.
pub trait ConstrainedSolver {
    /// Solve a 2D line constraint in `options.plane`.
    fn solve_line(
        &self,
        constraint: &LineConstraint,
        options: SolverOptions,
    ) -> Result<Vec<ConstrainedLineSolution>>;

    /// Solve a 2D arc or circle constraint in `options.plane`.
    fn solve_arc(
        &self,
        constraint: &ArcConstraint,
        options: SolverOptions,
    ) -> Result<Vec<ConstrainedCircleSolution>>;
}

// ---------------------------------------------------------------------------
// Periodic parameter normalization utilities (upstream `_norm_on_period` / `_forward_delta`)
// ---------------------------------------------------------------------------

/// Map parameter `u` into the half-open periodic interval `[first, first + period)`.
///
/// Mirrors upstream `constrained_lines._norm_on_period`.
pub fn norm_on_period(u: f64, first: f64, period: f64, tol: f64) -> f64 {
    if (u - first).abs() < tol {
        return first;
    }
    (u - first).rem_euclid(period) + first
}

/// Forward (non-negative) angular/parametric delta from `u1` to `u2` on a
/// periodic domain of period `period` anchored at `first`.
///
/// Mirrors upstream `constrained_lines._forward_delta`.
pub fn forward_delta(u1: f64, u2: f64, first: f64, period: f64, tol: f64) -> f64 {
    let u1n = norm_on_period(u1, first, period, tol);
    let u2n = norm_on_period(u2, first, period, tol);
    let mut delta = u2n - u1n;
    if delta < 0.0 {
        delta += period;
    }
    delta
}

/// Test whether parameter `u` lies within the trimmed interval `[first, last]`
/// (normalizing into `[first, first + period)` when `period` is `Some`) within
/// tolerance `tol`.
///
/// Mirrors upstream `constrained_lines._param_in_trim`.
pub fn param_in_trim(u: f64, first: f64, last: f64, period: Option<f64>, tol: f64) -> bool {
    if !u.is_finite() {
        return false;
    }
    let u_norm = match period {
        Some(p) if p.is_finite() && p > 0.0 => norm_on_period(u, first, p, tol),
        _ => u,
    };
    u_norm >= first - tol && u_norm <= last + tol
}

// ---------------------------------------------------------------------------
// Planar frame projection (`Plane` <-> 2D OCCT `Geom2d_Curve` coordinate space)
// ---------------------------------------------------------------------------

/// Planar 2D <-> 3D coordinate projection frame bridging build123d [`Plane`]
/// with OCCT's `Geom2d_Curve` / `Geom2dGcc` `(u, v)` coordinate space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarFrame {
    /// Right-handed 3D working plane.
    pub plane: Plane,
    /// Linear coplanarity and degeneracy tolerance.
    pub tolerance: f64,
}

impl Default for PlanarFrame {
    #[inline]
    fn default() -> Self {
        Self::xy()
    }
}

impl PlanarFrame {
    /// Construct a validated [`PlanarFrame`] with explicit linear tolerance.
    pub fn new(plane: Plane, tolerance: f64) -> Result<Self> {
        validate_positive_finite(tolerance, "tolerance")?;
        Ok(Self { plane, tolerance })
    }

    /// Standard global XY working frame with [`TOLERANCE`].
    #[inline]
    pub const fn xy() -> Self {
        Self {
            plane: Plane::XY,
            tolerance: TOLERANCE,
        }
    }

    /// Orthogonally project a global 3D point into 2D `(u, v)` coordinates in `self.plane`.
    #[inline]
    pub fn project_point(&self, point: impl VectorLike) -> [f64; 2] {
        let local = self.plane.to_local_coords(point);
        [local.x, local.y]
    }

    /// Project a global 3D point into `self.plane`, failing with
    /// [`B123dError::InvalidGeometry`] if the point deviates from the plane by
    /// more than `self.tolerance`.
    pub fn project_point_checked(&self, point: impl VectorLike) -> Result<[f64; 2]> {
        let pt = point.to_vector();
        if !pt.x.is_finite() || !pt.y.is_finite() || !pt.z.is_finite() {
            return Err(B123dError::invalid_geometry(
                "3D point coordinates must be finite",
            ));
        }
        let local = self.plane.to_local_coords(pt);
        if local.z.abs() > self.tolerance {
            return Err(B123dError::invalid_geometry(format!(
                "point ({}, {}, {}) is not coplanar with working plane (|dz| = {})",
                pt.x,
                pt.y,
                pt.z,
                local.z.abs()
            )));
        }
        Ok([local.x, local.y])
    }

    /// Lift 2D `(u, v)` plane coordinates back to a global 3D [`Vector`].
    #[inline]
    pub fn lift_point(&self, uv: [f64; 2]) -> Vector {
        self.plane.from_local_coords((uv[0], uv[1], 0.0))
    }

    /// Project a 3D direction vector onto `self.plane` and normalize to a 2D
    /// unit direction `[du, dv]`.
    ///
    /// Fails with [`B123dError::InvalidGeometry`] if `direction` is zero or
    /// perpendicular to `self.plane`.
    pub fn project_direction(&self, direction: impl VectorLike) -> Result<[f64; 2]> {
        let d = direction.to_vector();
        if !d.x.is_finite() || !d.y.is_finite() || !d.z.is_finite() {
            return Err(B123dError::invalid_geometry(
                "3D direction components must be finite",
            ));
        }
        let du = d.dot(self.plane.x_dir);
        let dv = d.dot(self.plane.y_dir);
        normalize_2d([du, dv]).ok_or_else(|| {
            B123dError::invalid_geometry("direction is zero or perpendicular to the working plane")
        })
    }

    /// Lift a 2D direction `(du, dv)` in `self.plane` to a unit 3D [`Vector`].
    pub fn lift_direction(&self, dir_2d: [f64; 2]) -> Result<Vector> {
        let [ux, uy] = normalize_2d(dir_2d).ok_or_else(|| {
            B123dError::invalid_geometry("2D direction must be finite and non-zero")
        })?;
        (self.plane.x_dir * ux + self.plane.y_dir * uy).try_normalized()
    }

    /// Project a 3D [`Axis`] into 2D `(origin_2d, unit_dir_2d)` on `self.plane`.
    ///
    /// Fails if the axis direction is perpendicular to `self.plane` (matching
    /// upstream `_make_tan_oriented_lines`).
    pub fn project_axis(&self, axis: Axis) -> Result<([f64; 2], [f64; 2])> {
        let origin_2d = self.project_point(axis.position);
        let dir_2d = self.project_direction(axis.direction)?;
        Ok((origin_2d, dir_2d))
    }

    /// Build an OCCT `Geom_Plane` surface matching `self.plane`'s exact
    /// `(origin, z_dir, x_dir)` coordinate frame.
    pub fn make_occt_plane_surface(&self) -> Result<UniquePtr<OcctGeomSurface>> {
        geom::geom_make_plane(
            self.plane.origin.to_array(),
            self.plane.z_dir.to_array(),
            self.plane.x_dir.to_array(),
        )
        .map_err(B123dError::occt)
    }

    /// Build an auxiliary planar `TopoDS_Face` backed by `self.plane` for
    /// projecting 3D edges into `Geom2d_Curve` via `BRep_Tool::CurveOnPlane`.
    pub fn make_occt_plane_face(&self) -> Result<UniquePtr<OcctShape>> {
        let surf = self.make_occt_plane_surface()?;
        brep_builder::make_face_from_surface(&surf, -1.0, 1.0, -1.0, 1.0, self.tolerance)
            .map_err(B123dError::occt)
    }
}

/// Owned OCCT 2D curve (`Geom2d_Curve`) projected into a working [`Plane`],
/// carrying its trimmed parameter bounds and periodicity metadata.
pub struct ProjectedCurve2d {
    pub(crate) curve: UniquePtr<OcctGeom2dCurve>,
    /// Working plane whose `(u, v)` coordinates parameterize `curve`.
    pub plane: Plane,
    /// Lower parameter bound of the trimmed edge.
    pub first: f64,
    /// Upper parameter bound of the trimmed edge.
    pub last: f64,
    /// Curve kind reported by `BRepAdaptor_Curve::GetType()`.
    pub curve_type: GeomType,
    /// Whether the underlying curve is periodic (e.g. circles, ellipses, periodic B-splines).
    pub is_periodic: bool,
    /// Whether the underlying curve is closed.
    pub is_closed: bool,
    /// Curve period when `is_periodic` is `true` (`Some(2π)` for circles/ellipses).
    pub period: Option<f64>,
    /// `true` when constructed from an infinite [`Axis`] (so any finite parameter
    /// is considered in-trim).
    pub is_unbounded: bool,
}

impl ProjectedCurve2d {
    /// Borrow the underlying OCCT `Geom2d_Curve` handle for `Geom2dGcc` FFI calls.
    pub fn as_occt(&self) -> Result<&OcctGeom2dCurve> {
        if self.curve.is_null() || common::geom2d_curve_is_null(&self.curve) {
            return Err(B123dError::invalid_geometry("null projected Geom2d_Curve"));
        }
        self.curve
            .as_ref()
            .ok_or_else(|| B123dError::invalid_geometry("null projected Geom2d_Curve"))
    }

    /// Midpoint parameter `(first + last) / 2`, used as the default initial
    /// guess for multi-tangent `Geom2dGcc_Circ2d3Tan` solvers.
    #[inline]
    pub fn mid_param(&self) -> f64 {
        0.5 * (self.first + self.last)
    }

    /// Return `true` if parameter `u` lies within this curve's valid trimmed
    /// span (always `u.is_finite()` for unbounded [`Axis`] projections).
    #[inline]
    pub fn param_in_trim(&self, u: f64, tol: f64) -> bool {
        if self.is_unbounded {
            return u.is_finite();
        }
        param_in_trim(u, self.first, self.last, self.period, tol)
    }
}

impl fmt::Debug for ProjectedCurve2d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let is_null = self.curve.is_null() || common::geom2d_curve_is_null(&self.curve);
        f.debug_struct("ProjectedCurve2d")
            .field("is_null", &is_null)
            .field("plane", &self.plane)
            .field("first", &self.first)
            .field("last", &self.last)
            .field("curve_type", &self.curve_type)
            .field("is_periodic", &self.is_periodic)
            .field("is_closed", &self.is_closed)
            .field("period", &self.period)
            .field("is_unbounded", &self.is_unbounded)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Core helper conversion functions (`edge <-> 2D curve/line/circle in plane`)
// ---------------------------------------------------------------------------

/// Project a 3D topological [`Edge`] into the 2D `(u, v)` coordinate space of
/// `plane`, returning an owned [`ProjectedCurve2d`] backed by an OCCT
/// `Geom2d_Curve` handle ready for `Geom2dGcc` constraint solvers.
pub fn edge_to_2d_curve_in_plane(edge: &Edge, plane: &Plane) -> Result<ProjectedCurve2d> {
    let occt_edge = edge.try_as_occt()?;
    let frame = PlanarFrame::new(*plane, TOLERANCE)?;
    let plane_face = frame.make_occt_plane_face()?;

    // Use `orient = false` so the returned 2D parameter range matches the
    // intrinsic curve orientation expected by `Geom2dGcc_*` parameter reports.
    let curve2d = fillet_offset::ffi::shape_analysis_edge_pcurve(occt_edge, &plane_face, false)
        .map_err(B123dError::occt)?;
    if curve2d.is_null() || common::geom2d_curve_is_null(&curve2d) {
        return Err(B123dError::invalid_geometry(
            "failed to project Edge onto working plane as Geom2d_Curve",
        ));
    }

    let pcurve_range =
        fillet_offset::ffi::shape_analysis_edge_pcurve_range(occt_edge, &plane_face, false);
    let (first, last) = if pcurve_range.valid {
        (pcurve_range.first, pcurve_range.last)
    } else {
        let [u0, u1] = geom::edge_curve_bounds(occt_edge).map_err(B123dError::occt)?;
        (u0, u1)
    };
    let (first, last) = if first <= last {
        (first, last)
    } else {
        (last, first)
    };

    let curve_type = geom::edge_curve_type(occt_edge)
        .ok()
        .and_then(GeomType::from_occt_curve_int)
        .unwrap_or(GeomType::Other);

    let (is_periodic, is_closed, period) = match geom::edge_geom_curve(occt_edge) {
        Ok(c3d) => {
            let periodic = geom::geom_curve_is_periodic(&c3d).unwrap_or(false);
            let closed = geom::geom_curve_is_closed(&c3d).unwrap_or(false);
            let per = if periodic {
                match curve_type {
                    GeomType::Circle | GeomType::Ellipse => Some(TAU),
                    _ => {
                        let c_first = geom::geom_curve_first_param(&c3d).ok();
                        let c_last = geom::geom_curve_last_param(&c3d).ok();
                        match (c_first, c_last) {
                            (Some(a), Some(b)) if (b - a).is_finite() && (b - a) > TOLERANCE => {
                                Some(b - a)
                            }
                            _ => None,
                        }
                    }
                }
            } else {
                None
            };
            (periodic, closed, per)
        }
        Err(_) => (
            matches!(curve_type, GeomType::Circle | GeomType::Ellipse),
            false,
            matches!(curve_type, GeomType::Circle | GeomType::Ellipse).then_some(TAU),
        ),
    };

    Ok(ProjectedCurve2d {
        curve: curve2d,
        plane: *plane,
        first,
        last,
        curve_type,
        is_periodic,
        is_closed,
        period,
        is_unbounded: false,
    })
}

/// Project an infinite 3D [`Axis`] into `plane` as an unbounded 2D line
/// [`ProjectedCurve2d`] suitable for `Geom2dGcc` solvers.
pub fn axis_to_2d_curve_in_plane(axis: &Axis, plane: &Plane) -> Result<ProjectedCurve2d> {
    let frame = PlanarFrame::new(*plane, TOLERANCE)?;
    let (origin_2d, dir_2d) = frame.project_axis(*axis)?;
    let helper_edge = line_2d_to_edge_in_plane(
        origin_2d,
        dir_2d,
        -DEFAULT_AXIS_PROJECTION_HALF_LENGTH,
        DEFAULT_AXIS_PROJECTION_HALF_LENGTH,
        plane,
    )?;
    let mut projected = edge_to_2d_curve_in_plane(&helper_edge, plane)?;
    projected.is_unbounded = true;
    Ok(projected)
}

/// Lift a finite 2D line segment between `p1` and `p2` in `plane` to a 3D [`Edge`].
pub fn segment_2d_to_edge_in_plane(p1: [f64; 2], p2: [f64; 2], plane: &Plane) -> Result<Edge> {
    validate_point_2d(p1, "p1")?;
    validate_point_2d(p2, "p2")?;
    let sep = (p2[0] - p1[0]).hypot(p2[1] - p1[1]);
    if !sep.is_finite() || sep <= TOLERANCE {
        return Err(B123dError::invalid_geometry(
            "cannot build line Edge from coincident 2D points",
        ));
    }
    let p1_3d = plane.from_local_coords((p1[0], p1[1], 0.0));
    let p2_3d = plane.from_local_coords((p2[0], p2[1], 0.0));
    let raw = brep_builder::make_edge_two_pts(&p1_3d.to_array(), &p2_3d.to_array())
        .map_err(B123dError::occt)?;
    Edge::from_raw_checked(raw)
}

/// Lift a 2D parametric line `(origin_2d, dir_2d)` trimmed to `[u1, u2]` in
/// `plane` into a finite 3D [`Edge`].
///
/// The line is parameterized by unit arc length `P(u) = origin_2d + u * normalize(dir_2d)`,
/// matching OCCT's `gp_Lin2d` convention.
pub fn line_2d_to_edge_in_plane(
    origin_2d: [f64; 2],
    dir_2d: [f64; 2],
    u1: f64,
    u2: f64,
    plane: &Plane,
) -> Result<Edge> {
    validate_point_2d(origin_2d, "origin_2d")?;
    if !u1.is_finite() || !u2.is_finite() {
        return Err(B123dError::invalid_argument(
            "line trim parameters must be finite",
        ));
    }
    let [ux, uy] = normalize_2d(dir_2d).ok_or_else(|| {
        B123dError::invalid_geometry("2D line direction must be finite and non-zero")
    })?;
    let p1 = [origin_2d[0] + u1 * ux, origin_2d[1] + u1 * uy];
    let p2 = [origin_2d[0] + u2 * ux, origin_2d[1] + u2 * uy];
    segment_2d_to_edge_in_plane(p1, p2, plane)
}

/// Lift a raw [`GccLine2dSolution`] into a [`ConstrainedLineSolution`] on `plane`,
/// trimmed between its two tangency contact points (`tan1_point` and `tan2_point`).
pub fn gcc_line_solution_to_constrained(
    sol: &GccLine2dSolution,
    plane: &Plane,
) -> Result<ConstrainedLineSolution> {
    let dir_2d = normalize_2d(sol.dir).ok_or_else(|| {
        B123dError::invalid_geometry("GccLine2dSolution has degenerate direction")
    })?;
    let edge = segment_2d_to_edge_in_plane(sol.tan1_point, sol.tan2_point, plane)?;
    let contact1 = TangencyContact::from_2d(
        plane,
        sol.tan1_point,
        sol.tan1_par_sol,
        sol.tan1_par_arg,
        sol.qual1,
    );
    let contact2 = TangencyContact::from_2d(
        plane,
        sol.tan2_point,
        sol.tan2_par_sol,
        sol.tan2_par_arg,
        sol.qual2,
    );
    Ok(ConstrainedLineSolution {
        edge,
        plane: *plane,
        origin_2d: sol.origin,
        dir_2d,
        contact1,
        contact2,
    })
}

/// Lift a 2D circle or circular arc in `plane` into a 3D [`Edge`].
///
/// - `center_2d`: circle center `(u, v)` in `plane`.
/// - `x_dir_2d`: 2D direction of parameter `θ = 0` in `plane` (normalized internally).
/// - `radius`: strictly positive circle radius.
/// - `angle_range`: `None` builds a full closed `2π` circle; `Some((u1, u2))`
///   builds a trimmed arc running from `u1` to `u2` (CCW when `u2 > u1`, and
///   orientation-reversed / CW when `u2 < u1`).
pub fn circle_2d_to_edge_in_plane(
    center_2d: [f64; 2],
    x_dir_2d: [f64; 2],
    radius: f64,
    angle_range: Option<(f64, f64)>,
    plane: &Plane,
) -> Result<Edge> {
    validate_point_2d(center_2d, "center_2d")?;
    validate_positive_finite(radius, "radius")?;
    if radius <= TOLERANCE {
        return Err(B123dError::invalid_geometry(
            "circle radius must be greater than TOLERANCE",
        ));
    }

    let frame = PlanarFrame::new(*plane, TOLERANCE)?;
    let center_3d = frame.lift_point(center_2d);
    let x_dir_3d = frame.lift_direction(x_dir_2d)?;
    let z_dir_3d = plane.z_dir;

    match angle_range {
        None => {
            let raw = brep_builder::make_edge_circle(
                &center_3d.to_array(),
                &z_dir_3d.to_array(),
                &x_dir_3d.to_array(),
                radius,
                0.0,
                TAU,
            )
            .map_err(B123dError::occt)?;
            Edge::from_raw_checked(raw)
        }
        Some((u1, u2)) => {
            if !u1.is_finite() || !u2.is_finite() {
                return Err(B123dError::invalid_argument(
                    "circle arc angle bounds must be finite",
                ));
            }
            let span = u2 - u1;
            let abs_span = span.abs();
            if abs_span * radius <= TOLERANCE {
                return Err(B123dError::invalid_geometry(
                    "degenerate zero-length circular arc",
                ));
            }
            if abs_span >= TAU - FULL_CIRCLE_EPS {
                let raw = brep_builder::make_edge_circle(
                    &center_3d.to_array(),
                    &z_dir_3d.to_array(),
                    &x_dir_3d.to_array(),
                    radius,
                    0.0,
                    TAU,
                )
                .map_err(B123dError::occt)?;
                let raw = if span < 0.0 {
                    topo_ds::shape_reversed(&raw)
                } else {
                    raw
                };
                return Edge::from_raw_checked(raw);
            }

            if span > 0.0 {
                let a1 = u1.rem_euclid(TAU);
                let a2 = a1 + abs_span;
                let raw = brep_builder::make_edge_circle(
                    &center_3d.to_array(),
                    &z_dir_3d.to_array(),
                    &x_dir_3d.to_array(),
                    radius,
                    a1,
                    a2,
                )
                .map_err(B123dError::occt)?;
                Edge::from_raw_checked(raw)
            } else {
                let a1 = u2.rem_euclid(TAU);
                let a2 = a1 + abs_span;
                let raw = brep_builder::make_edge_circle(
                    &center_3d.to_array(),
                    &z_dir_3d.to_array(),
                    &x_dir_3d.to_array(),
                    radius,
                    a1,
                    a2,
                )
                .map_err(B123dError::occt)?;
                let rev = topo_ds::shape_reversed(&raw);
                Edge::from_raw_checked(rev)
            }
        }
    }
}

/// Build the minor, major, or both circular arc [`Edge`]s between parameters
/// `u1` and `u2` on a 2D circle in `plane`, selected according to `sagitta`.
///
/// Both returned arcs start at `u1` and end at `u2` (matching upstream
/// `_two_arc_edges_from_params` and `Sagitta` selection). Returns an empty
/// `Vec` if `u1` and `u2` coincide within [`TOLERANCE`] in arc length.
///
/// Each tuple is `(edge, arc_u_start, arc_u_end)` where `arc_u_end < arc_u_start`
/// indicates the orientation-reversed complementary arc.
pub fn circle_2d_sagitta_arcs_in_plane(
    center_2d: [f64; 2],
    x_dir_2d: [f64; 2],
    radius: f64,
    u1: f64,
    u2: f64,
    sagitta: Sagitta,
    plane: &Plane,
) -> Result<Vec<(Edge, f64, f64)>> {
    validate_positive_finite(radius, "radius")?;
    if !u1.is_finite() || !u2.is_finite() {
        return Err(B123dError::invalid_argument(
            "circle arc parameters must be finite",
        ));
    }

    let d_fwd = forward_delta(u1, u2, 0.0, TAU, TOLERANCE);
    let d_comp = TAU - d_fwd;
    if d_fwd.min(d_comp) * radius <= TOLERANCE {
        return Ok(Vec::new());
    }

    let u1n = norm_on_period(u1, 0.0, TAU, TOLERANCE);
    let u2n = norm_on_period(u2, 0.0, TAU, TOLERANCE);

    let fwd_range = (u1n, u1n + d_fwd);
    // Reversed arc starts at u1 (= u2n + d_comp mod 2π) and runs CW to u2n.
    let comp_range = (u2n + d_comp, u2n);

    let mut out = Vec::with_capacity(2);
    match sagitta {
        Sagitta::Both => {
            let e_fwd =
                circle_2d_to_edge_in_plane(center_2d, x_dir_2d, radius, Some(fwd_range), plane)?;
            let e_comp =
                circle_2d_to_edge_in_plane(center_2d, x_dir_2d, radius, Some(comp_range), plane)?;
            out.push((e_fwd, fwd_range.0, fwd_range.1));
            out.push((e_comp, comp_range.0, comp_range.1));
        }
        Sagitta::Short => {
            let (a, b) = if d_fwd <= d_comp {
                fwd_range
            } else {
                comp_range
            };
            let e = circle_2d_to_edge_in_plane(center_2d, x_dir_2d, radius, Some((a, b)), plane)?;
            out.push((e, a, b));
        }
        Sagitta::Long => {
            let (a, b) = if d_fwd >= d_comp {
                fwd_range
            } else {
                comp_range
            };
            let e = circle_2d_to_edge_in_plane(center_2d, x_dir_2d, radius, Some((a, b)), plane)?;
            out.push((e, a, b));
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Core OCCT `Geom2dGcc` wrapper contracts
// ---------------------------------------------------------------------------

/// Solve 2D lines tangent to two projected curves via `Geom2dGcc_Lin2d2Tan`.
pub fn gcc_lin2d_2tan_curves(
    c1: &ProjectedCurve2d,
    qual1: Tangency,
    c2: &ProjectedCurve2d,
    qual2: Tangency,
    tol_ang: f64,
) -> Result<Vec<GccLine2dSolution>> {
    validate_positive_finite(tol_ang, "tol_ang")?;
    hlr_extrema::ffi::gcc_lin2d_2tan_curves(
        c1.as_occt()?,
        tangency_to_gcc_position(qual1),
        c2.as_occt()?,
        tangency_to_gcc_position(qual2),
        tol_ang,
    )
    .map_err(B123dError::occt)
}

/// Solve 2D lines tangent to one projected curve and passing through a 2D point
/// via `Geom2dGcc_Lin2d2Tan`.
pub fn gcc_lin2d_2tan_curve_point(
    c1: &ProjectedCurve2d,
    qual1: Tangency,
    pt: [f64; 2],
    tol_ang: f64,
) -> Result<Vec<GccLine2dSolution>> {
    validate_point_2d(pt, "pt")?;
    validate_positive_finite(tol_ang, "tol_ang")?;
    hlr_extrema::ffi::gcc_lin2d_2tan_curve_point(
        c1.as_occt()?,
        tangency_to_gcc_position(qual1),
        &pt,
        tol_ang,
    )
    .map_err(B123dError::occt)
}

/// Solve 2D circles of fixed `radius` tangent to two projected curves via
/// `Geom2dGcc_Circ2d2TanRad`.
pub fn gcc_circ2d_2tan_rad_curves(
    c1: &ProjectedCurve2d,
    qual1: Tangency,
    c2: &ProjectedCurve2d,
    qual2: Tangency,
    radius: f64,
    tol: f64,
) -> Result<Vec<GccCirc2dSolution>> {
    validate_positive_finite(radius, "radius")?;
    validate_positive_finite(tol, "tol")?;
    hlr_extrema::ffi::gcc_circ2d_2tan_rad_curves(
        c1.as_occt()?,
        tangency_to_gcc_position(qual1),
        c2.as_occt()?,
        tangency_to_gcc_position(qual2),
        radius,
        tol,
    )
    .map_err(B123dError::occt)
}

/// Solve 2D circles of fixed `radius` tangent to one projected curve and
/// passing through a 2D point via `Geom2dGcc_Circ2d2TanRad`.
pub fn gcc_circ2d_2tan_rad_curve_point(
    c1: &ProjectedCurve2d,
    qual1: Tangency,
    pt: [f64; 2],
    radius: f64,
    tol: f64,
) -> Result<Vec<GccCirc2dSolution>> {
    validate_point_2d(pt, "pt")?;
    validate_positive_finite(radius, "radius")?;
    validate_positive_finite(tol, "tol")?;
    hlr_extrema::ffi::gcc_circ2d_2tan_rad_curve_point(
        c1.as_occt()?,
        tangency_to_gcc_position(qual1),
        &pt,
        radius,
        tol,
    )
    .map_err(B123dError::occt)
}

/// Solve 2D circles of fixed `radius` passing through two 2D points via
/// `Geom2dGcc_Circ2d2TanRad`.
pub fn gcc_circ2d_2tan_rad_points(
    p1: [f64; 2],
    p2: [f64; 2],
    radius: f64,
    tol: f64,
) -> Result<Vec<GccCirc2dSolution>> {
    validate_point_2d(p1, "p1")?;
    validate_point_2d(p2, "p2")?;
    validate_positive_finite(radius, "radius")?;
    validate_positive_finite(tol, "tol")?;
    hlr_extrema::ffi::gcc_circ2d_2tan_rad_points(&p1, &p2, radius, tol).map_err(B123dError::occt)
}

/// Solve 2D circles tangent to three projected curves via `Geom2dGcc_Circ2d3Tan`.
///
/// Any `None` initial guess defaults to the corresponding curve's [`ProjectedCurve2d::mid_param`].
#[allow(clippy::too_many_arguments)]
pub fn gcc_circ2d_3tan_curves(
    c1: &ProjectedCurve2d,
    qual1: Tangency,
    c2: &ProjectedCurve2d,
    qual2: Tangency,
    c3: &ProjectedCurve2d,
    qual3: Tangency,
    tol: f64,
    param1: Option<f64>,
    param2: Option<f64>,
    param3: Option<f64>,
) -> Result<Vec<GccCirc2dSolution>> {
    validate_positive_finite(tol, "tol")?;
    let p1 = param1.unwrap_or_else(|| c1.mid_param());
    let p2 = param2.unwrap_or_else(|| c2.mid_param());
    let p3 = param3.unwrap_or_else(|| c3.mid_param());
    hlr_extrema::ffi::gcc_circ2d_3tan_curves(
        c1.as_occt()?,
        tangency_to_gcc_position(qual1),
        c2.as_occt()?,
        tangency_to_gcc_position(qual2),
        c3.as_occt()?,
        tangency_to_gcc_position(qual3),
        tol,
        p1,
        p2,
        p3,
    )
    .map_err(B123dError::occt)
}

/// Solve 2D circles tangent to two projected curves and passing through one
/// 2D point via `Geom2dGcc_Circ2d3Tan`.
#[allow(clippy::too_many_arguments)]
pub fn gcc_circ2d_3tan_2curves_point(
    c1: &ProjectedCurve2d,
    qual1: Tangency,
    c2: &ProjectedCurve2d,
    qual2: Tangency,
    pt: [f64; 2],
    tol: f64,
    param1: Option<f64>,
    param2: Option<f64>,
) -> Result<Vec<GccCirc2dSolution>> {
    validate_point_2d(pt, "pt")?;
    validate_positive_finite(tol, "tol")?;
    let p1 = param1.unwrap_or_else(|| c1.mid_param());
    let p2 = param2.unwrap_or_else(|| c2.mid_param());
    hlr_extrema::ffi::gcc_circ2d_3tan_2curves_point(
        c1.as_occt()?,
        tangency_to_gcc_position(qual1),
        c2.as_occt()?,
        tangency_to_gcc_position(qual2),
        &pt,
        tol,
        p1,
        p2,
    )
    .map_err(B123dError::occt)
}

/// Solve 2D circles tangent to one projected curve and passing through two 2D
/// points via `Geom2dGcc_Circ2d3Tan`.
pub fn gcc_circ2d_3tan_1curve_2points(
    c1: &ProjectedCurve2d,
    qual1: Tangency,
    pt1: [f64; 2],
    pt2: [f64; 2],
    tol: f64,
    param1: Option<f64>,
) -> Result<Vec<GccCirc2dSolution>> {
    validate_point_2d(pt1, "pt1")?;
    validate_point_2d(pt2, "pt2")?;
    validate_positive_finite(tol, "tol")?;
    let p1 = param1.unwrap_or_else(|| c1.mid_param());
    hlr_extrema::ffi::gcc_circ2d_3tan_1curve_2points(
        c1.as_occt()?,
        tangency_to_gcc_position(qual1),
        &pt1,
        &pt2,
        tol,
        p1,
    )
    .map_err(B123dError::occt)
}

/// Solve the unique 2D circumcircle passing through three non-collinear 2D
/// points via `Geom2dGcc_Circ2d3Tan`.
pub fn gcc_circ2d_3tan_3points(
    pt1: [f64; 2],
    pt2: [f64; 2],
    pt3: [f64; 2],
    tol: f64,
) -> Result<Vec<GccCirc2dSolution>> {
    validate_point_2d(pt1, "pt1")?;
    validate_point_2d(pt2, "pt2")?;
    validate_point_2d(pt3, "pt3")?;
    validate_positive_finite(tol, "tol")?;
    hlr_extrema::ffi::gcc_circ2d_3tan_3points(&pt1, &pt2, &pt3, tol).map_err(B123dError::occt)
}

// ---------------------------------------------------------------------------
// Solution filtering & proximity selection helpers
// ---------------------------------------------------------------------------

/// Filter lifted [`ConstrainedSolution`]s to those whose positional contact
/// qualifiers match `expected`.
///
/// [`Tangency::Unqualified`] entries in `expected` act as wildcards matching
/// any qualifier at that contact slot.
pub fn filter_by_tangency(
    solutions: &[ConstrainedSolution],
    expected: &[Tangency],
) -> Vec<ConstrainedSolution> {
    if expected.is_empty() {
        return solutions.to_vec();
    }
    solutions
        .iter()
        .filter(|sol| sol.matches_tangencies(expected))
        .cloned()
        .collect()
}

/// Filter raw [`GccLine2dSolution`]s by requested `(qual1, qual2)` qualifiers.
pub fn filter_gcc_lines_by_tangency(
    solutions: &[GccLine2dSolution],
    qual1: Tangency,
    qual2: Tangency,
) -> Vec<GccLine2dSolution> {
    solutions
        .iter()
        .copied()
        .filter(|sol| tangency_matches(qual1, sol.qual1) && tangency_matches(qual2, sol.qual2))
        .collect()
}

/// Filter raw [`GccCirc2dSolution`]s by requested `(qual1, qual2, qual3)` qualifiers.
pub fn filter_gcc_circles_by_tangency(
    solutions: &[GccCirc2dSolution],
    qual1: Tangency,
    qual2: Tangency,
    qual3: Option<Tangency>,
) -> Vec<GccCirc2dSolution> {
    solutions
        .iter()
        .copied()
        .filter(|sol| {
            tangency_matches(qual1, sol.qual1)
                && tangency_matches(qual2, sol.qual2)
                && qual3.is_none_or(|q3| tangency_matches(q3, sol.qual3))
        })
        .collect()
}

/// Pick the [`ConstrainedSolution`] with minimum 3D Euclidean distance to
/// `reference`.
///
/// Returns `None` if `solutions` is empty or all distances are non-finite.
/// Exact ties preserve the earlier solution in `solutions`.
pub fn pick_closest_solution<'a>(
    solutions: &'a [ConstrainedSolution],
    reference: impl VectorLike,
) -> Option<&'a ConstrainedSolution> {
    let ref_pt = reference.to_vector();
    let mut best: Option<(&'a ConstrainedSolution, f64)> = None;
    for sol in solutions {
        let dist = sol.distance_to_point(ref_pt);
        if !dist.is_finite() {
            continue;
        }
        match best {
            None => best = Some((sol, dist)),
            Some((_, best_dist)) if dist < best_dist => best = Some((sol, dist)),
            _ => {}
        }
    }
    best.map(|(sol, _)| sol)
}

/// Sort `solutions` in-place by ascending 3D Euclidean distance to `reference`.
pub fn sort_solutions_by_distance(
    solutions: &mut [ConstrainedSolution],
    reference: impl VectorLike,
) {
    let ref_pt = reference.to_vector();
    solutions.sort_by(|a, b| {
        let da = a.distance_to_point(ref_pt);
        let db = b.distance_to_point(ref_pt);
        da.total_cmp(&db)
    });
}

// ---------------------------------------------------------------------------
// Private math & validation helpers
// ---------------------------------------------------------------------------

#[inline]
fn validate_positive_finite(value: f64, name: &str) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "{name} must be finite and > 0 (got {value})"
        )));
    }
    Ok(())
}

#[inline]
fn validate_point_2d(pt: [f64; 2], name: &str) -> Result<()> {
    if !pt[0].is_finite() || !pt[1].is_finite() {
        return Err(B123dError::invalid_argument(format!(
            "{name} coordinates must be finite"
        )));
    }
    Ok(())
}

#[inline]
fn normalize_2d(v: [f64; 2]) -> Option<[f64; 2]> {
    if !v[0].is_finite() || !v[1].is_finite() {
        return None;
    }
    let len = v[0].hypot(v[1]);
    if !len.is_finite() || len <= TOLERANCE {
        return None;
    }
    Some([v[0] / len, v[1] / len])
}

/// Exact minimum Euclidean distance from 3D point `p` to closed line segment `[a, b]`.
fn point_to_segment_distance_3d(p: Vector, a: Vector, b: Vector) -> f64 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= TOLERANCE * TOLERANCE {
        return (p - a).length();
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let closest = a + ab * t;
    (p - closest).length()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI};

    use super::*;
    use b123d_core::enums::ShapeType;

    const EPS: f64 = 1e-6;

    #[test]
    fn tangency_qualifier_roundtrip_and_matching() {
        let pairs = [
            (Tangency::Unqualified, gcc_position::UNQUALIFIED),
            (Tangency::Enclosing, gcc_position::ENCLOSING),
            (Tangency::Enclosed, gcc_position::ENCLOSED),
            (Tangency::Outside, gcc_position::OUTSIDE),
        ];
        for (tan, pos) in pairs {
            assert_eq!(tangency_to_gcc_position(tan), pos);
            assert_eq!(tangency_from_gcc_position(pos), Some(tan));
            assert!(tangency_matches(tan, pos));
            assert!(tangency_matches(Tangency::Unqualified, pos));
        }
        assert_eq!(tangency_from_gcc_position(gcc_position::NO_QUALIFIER), None);
        assert!(tangency_matches(
            Tangency::Unqualified,
            gcc_position::NO_QUALIFIER
        ));
        assert!(!tangency_matches(Tangency::Outside, gcc_position::ENCLOSED));
    }

    #[test]
    fn planar_frame_projection_and_lifting_on_tilted_plane() {
        let plane = Plane::new((10.0, -5.0, 3.0), Some((0.0, 1.0, 0.0)), (1.0, 0.0, 0.0))
            .expect("valid YZ-like shifted plane");
        let frame = PlanarFrame::new(plane, TOLERANCE).expect("frame");

        let uv = [4.0, -2.5];
        let p3d = frame.lift_point(uv);
        let back = frame.project_point_checked(p3d).expect("coplanar");
        assert!((back[0] - uv[0]).abs() < EPS);
        assert!((back[1] - uv[1]).abs() < EPS);

        // Off-plane point fails checked projection.
        let off = p3d + plane.z_dir * 0.5;
        assert!(frame.project_point_checked(off).is_err());

        // Direction perpendicular to plane fails projection.
        assert!(frame.project_direction(plane.z_dir).is_err());

        let d3d = frame.lift_direction([3.0, 4.0]).expect("lift dir");
        let d2d = frame.project_direction(d3d).expect("project dir");
        assert!((d2d[0] - 0.6).abs() < EPS);
        assert!((d2d[1] - 0.8).abs() < EPS);

        let ax = Axis::new(p3d, d3d).expect("axis");
        let (ax_o, ax_d) = frame.project_axis(ax).expect("project axis");
        assert!((ax_o[0] - uv[0]).abs() < EPS);
        assert!((ax_o[1] - uv[1]).abs() < EPS);
        assert!((ax_d[0] - 0.6).abs() < EPS);
        assert!((ax_d[1] - 0.8).abs() < EPS);
    }

    #[test]
    fn periodic_parameter_helpers() {
        assert!((norm_on_period(TAU + 0.5, 0.0, TAU, TOLERANCE) - 0.5).abs() < EPS);
        assert!((norm_on_period(-0.5, 0.0, TAU, TOLERANCE) - (TAU - 0.5)).abs() < EPS);
        assert!((forward_delta(0.25, 1.0, 0.0, TAU, TOLERANCE) - 0.75).abs() < EPS);
        assert!((forward_delta(TAU - 0.25, 0.25, 0.0, TAU, TOLERANCE) - 0.5).abs() < EPS);

        assert!(param_in_trim(0.5, 0.0, 1.0, None, TOLERANCE));
        assert!(!param_in_trim(1.5, 0.0, 1.0, None, TOLERANCE));
        assert!(param_in_trim(TAU + 0.5, 0.0, PI, Some(TAU), TOLERANCE));
        assert!(!param_in_trim(TAU + 4.0, 0.0, PI, Some(TAU), TOLERANCE));
    }

    #[test]
    fn line_and_circle_2d_conversions_in_shifted_plane() {
        let plane = Plane::XY.offset(5.0);

        let line_edge = line_2d_to_edge_in_plane([1.0, 2.0], [1.0, 0.0], 0.0, 10.0, &plane)
            .expect("line_2d_to_edge_in_plane");
        assert_eq!(line_edge.shape_type(), ShapeType::Edge);
        let len = geom::edge_length(line_edge.as_occt()).expect("edge_length");
        assert!((len - 10.0).abs() < EPS);

        // Coincident endpoints must fail.
        assert!(line_2d_to_edge_in_plane([0.0, 0.0], [1.0, 0.0], 2.0, 2.0, &plane).is_err());

        // Full circle of radius 3 on z = 5 plane.
        let full_circle = circle_2d_to_edge_in_plane([2.0, 3.0], [1.0, 0.0], 3.0, None, &plane)
            .expect("full circle");
        let circ_len = geom::edge_length(full_circle.as_occt()).expect("circ_len");
        assert!((circ_len - TAU * 3.0).abs() < EPS);

        // Quarter arc + sagitta short/long/both selection.
        let short_arcs = circle_2d_sagitta_arcs_in_plane(
            [0.0, 0.0],
            [1.0, 0.0],
            4.0,
            0.0,
            FRAC_PI_2,
            Sagitta::Short,
            &plane,
        )
        .expect("short arc");
        assert_eq!(short_arcs.len(), 1);
        let short_len = geom::edge_length(short_arcs[0].0.as_occt()).expect("short len");
        assert!((short_len - 4.0 * FRAC_PI_2).abs() < EPS);

        let long_arcs = circle_2d_sagitta_arcs_in_plane(
            [0.0, 0.0],
            [1.0, 0.0],
            4.0,
            0.0,
            FRAC_PI_2,
            Sagitta::Long,
            &plane,
        )
        .expect("long arc");
        assert_eq!(long_arcs.len(), 1);
        let long_len = geom::edge_length(long_arcs[0].0.as_occt()).expect("long len");
        assert!((long_len - 4.0 * (TAU - FRAC_PI_2)).abs() < EPS);

        let both_arcs = circle_2d_sagitta_arcs_in_plane(
            [0.0, 0.0],
            [1.0, 0.0],
            4.0,
            0.0,
            FRAC_PI_2,
            Sagitta::Both,
            &plane,
        )
        .expect("both arcs");
        assert_eq!(both_arcs.len(), 2);
    }

    #[test]
    fn edge_to_2d_curve_and_gcc_solvers_filter_and_pick() {
        let plane = Plane::XY.offset(3.0);

        // Two circles of radius 2 centered at (0, 0, 3) and (10, 0, 3).
        let e1 = circle_2d_to_edge_in_plane([0.0, 0.0], [1.0, 0.0], 2.0, None, &plane)
            .expect("circle 1");
        let e2 = circle_2d_to_edge_in_plane([10.0, 0.0], [1.0, 0.0], 2.0, None, &plane)
            .expect("circle 2");

        let c1 = edge_to_2d_curve_in_plane(&e1, &plane).expect("project circle 1");
        let c2 = edge_to_2d_curve_in_plane(&e2, &plane).expect("project circle 2");
        assert_eq!(c1.curve_type, GeomType::Circle);
        assert!(c1.is_periodic);
        assert!((c1.period.unwrap() - TAU).abs() < EPS);

        // 1. Common tangent lines (expect 4: 2 external, 2 internal).
        let raw_lines = gcc_lin2d_2tan_curves(
            &c1,
            Tangency::Unqualified,
            &c2,
            Tangency::Unqualified,
            TOLERANCE,
        )
        .expect("gcc_lin2d_2tan_curves");
        assert_eq!(raw_lines.len(), 4);

        let lifted: Vec<ConstrainedSolution> = raw_lines
            .iter()
            .map(|s| gcc_line_solution_to_constrained(s, &plane).map(ConstrainedSolution::Line))
            .collect::<Result<Vec<_>>>()
            .expect("lift line solutions");

        // Top external tangent line passes through (0, 2, 3) -> (10, 2, 3).
        let top = pick_closest_solution(&lifted, Vector::new(5.0, 5.0, 3.0))
            .expect("closest top tangent");
        assert!((top.midpoint_3d().y - 2.0).abs() < 1e-4);
        assert!((top.midpoint_3d().z - 3.0).abs() < 1e-4);

        // Filter by qualifier (enclosing / outside subset).
        let first_qual = tangency_from_gcc_position(raw_lines[0].qual1).unwrap();
        let filtered = filter_by_tangency(&lifted, &[first_qual]);
        assert!(!filtered.is_empty());
        assert!(filtered
            .iter()
            .all(|s| tangency_matches(first_qual, s.qualifiers()[0])));

        // 2. Tangent circles of radius 5 between the two r=2 circles.
        let raw_circs = gcc_circ2d_2tan_rad_curves(
            &c1,
            Tangency::Outside,
            &c2,
            Tangency::Outside,
            5.0,
            TOLERANCE,
        )
        .expect("gcc_circ2d_2tan_rad_curves");
        assert_eq!(raw_circs.len(), 2);
        for sol in &raw_circs {
            assert!((sol.radius - 5.0).abs() < EPS);
            assert!((sol.center[0] - 5.0).abs() < 1e-4);
            assert!((sol.center[1].abs() - (49.0_f64 - 25.0).sqrt()).abs() < 1e-4);
        }

        // 3. Circumcircle through 3 points via gcc_circ2d_3tan_3points.
        let circum = gcc_circ2d_3tan_3points([1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], TOLERANCE)
            .expect("circumcircle");
        assert_eq!(circum.len(), 1);
        assert!((circum[0].radius - 1.0).abs() < EPS);
        assert!(circum[0].center[0].abs() < EPS);
        assert!(circum[0].center[1].abs() < EPS);
    }

    #[test]
    fn axis_projection_and_target_constructors() {
        let v_raw = brep_builder::make_vertex(1.0, 2.0, 3.0).expect("vertex");
        let v = Vertex::from_raw_checked(v_raw).expect("Vertex");
        let target = ConstraintTarget::from_vertex(&v).expect("from_vertex");
        assert!(target.is_point());
        assert!(!target.is_curve_like());

        let ax = Axis::new((0.0, 0.0, 0.0), (1.0, 1.0, 0.0)).expect("axis");
        let proj = axis_to_2d_curve_in_plane(&ax, &Plane::XY).expect("axis_to_2d_curve_in_plane");
        assert!(proj.is_unbounded);
        assert!(proj.param_in_trim(1_000_000.0, TOLERANCE));
        assert_eq!(proj.curve_type, GeomType::Line);
    }
}
