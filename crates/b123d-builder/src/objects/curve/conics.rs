//! Conic section curve objects for [`BuildLine`]:
//! - [`EllipticalCenterArc`]
//! - [`EllipticalStartArc`]
//! - [`ParabolicCenterArc`]
//! - [`HyperbolicCenterArc`]
//!
//! Parabolic and hyperbolic arcs are constructed as **exact** quadratic Bézier
//! curves (non-rational for parabolas, rational with middle weight `cosh(Δu/2)`
//! for hyperbolas) via [`Edge::make_bezier`], matching OCCT's `gp_Parab` and
//! `gp_Hypr` parameterizations.

use b123d_core::enums::Mode;
use b123d_core::geometry::{Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_topology::Edge;

use crate::common::{BuildLine, BuilderObject, BuilderTag, LINE_APPLIES_TO};
use crate::objects::curve::{shortest_trimmed_candidate, trim_open_conic_to_limit, NumericOrLimit};

/// Maximum half-angle parameter span (in radians) per single rational quadratic
/// Bézier span for hyperbolic arcs before subdividing to preserve precision.
const MAX_HYPERBOLA_HALF_U: f64 = 4.0;

// ---------------------------------------------------------------------------
// Internal exact conic helpers
// ---------------------------------------------------------------------------

fn rotated_xy_plane(origin: Vector, rotation_deg: f64) -> Result<Plane> {
    if !rotation_deg.is_finite() {
        return Err(B123dError::invalid_argument(
            "rotation angle must be finite",
        ));
    }
    let rad = rotation_deg.to_radians();
    Plane::new(
        origin,
        Some(Vector::new(rad.cos(), rad.sin(), 0.0)),
        Vector::Z,
    )
}

fn build_ellipse_arc_signed(
    plane: Plane,
    x_radius: f64,
    y_radius: f64,
    start_angle_deg: f64,
    arc_size_deg: f64,
) -> Result<Edge> {
    if !arc_size_deg.is_finite() || arc_size_deg.abs() <= 1e-12 {
        return Err(B123dError::invalid_argument(format!(
            "elliptical arc_size must be finite and non-zero, got {arc_size_deg}"
        )));
    }
    if arc_size_deg.abs() >= 360.0 - 1e-9 {
        let edge = Edge::make_ellipse(x_radius, y_radius, plane, start_angle_deg, start_angle_deg)?;
        return if arc_size_deg < 0.0 {
            edge.reversed_edge(false)
        } else {
            Ok(edge)
        };
    }
    if arc_size_deg > 0.0 {
        Edge::make_ellipse(
            x_radius,
            y_radius,
            plane,
            start_angle_deg,
            start_angle_deg + arc_size_deg,
        )
    } else {
        let ccw = Edge::make_ellipse(
            x_radius,
            y_radius,
            plane,
            start_angle_deg + arc_size_deg,
            start_angle_deg,
        )?;
        ccw.reversed_edge(false)
    }
}

/// Exact parabolic arc in OCCT `gp_Parab` parameterization:
/// `P(u) = origin + (u² / (4f)) * x_dir + u * y_dir`, where `u = radians(angle_deg)`.
fn make_parabola_edge(
    plane: Plane,
    focal_length: f64,
    start_angle_deg: f64,
    end_angle_deg: f64,
) -> Result<Edge> {
    if !focal_length.is_finite() || focal_length <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "ParabolicCenterArc focal_length must be finite and positive, got {focal_length}"
        )));
    }
    let u0 = start_angle_deg.to_radians();
    let u1 = end_angle_deg.to_radians();
    if !u0.is_finite() || !u1.is_finite() || (u1 - u0).abs() <= 1e-12 {
        return Err(B123dError::invalid_argument(
            "ParabolicCenterArc requires distinct finite start and end angles",
        ));
    }

    let inv_4f = 0.25 / focal_length;
    let p0 = plane.from_local_coords((u0 * u0 * inv_4f, u0, 0.0));
    let p1 = plane.from_local_coords((u0 * u1 * inv_4f, 0.5 * (u0 + u1), 0.0));
    let p2 = plane.from_local_coords((u1 * u1 * inv_4f, u1, 0.0));
    Edge::make_bezier(&[p0, p1, p2], None)
}

/// Exact hyperbolic arc in OCCT `gp_Hypr` parameterization:
/// `P(u) = origin + a * cosh(u) * x_dir + b * sinh(u) * y_dir`, where
/// `u = radians(angle_deg)`. If `y_radius > x_radius`, the local frame rotates
/// by +90° and angles shift by −90° (matching `Edge::make_ellipse`).
fn make_hyperbola_edge(
    plane: Plane,
    x_radius: f64,
    y_radius: f64,
    start_angle_deg: f64,
    end_angle_deg: f64,
) -> Result<Edge> {
    if !x_radius.is_finite() || x_radius <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "HyperbolicCenterArc x_radius must be finite and positive, got {x_radius}"
        )));
    }
    if !y_radius.is_finite() || y_radius <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "HyperbolicCenterArc y_radius must be finite and positive, got {y_radius}"
        )));
    }

    let (eff_plane, a, b, correction_deg) = if y_radius > x_radius {
        let p = Plane::new(plane.origin, Some(plane.y_dir), plane.z_dir)?;
        (p, y_radius, x_radius, 90.0)
    } else {
        (plane, x_radius, y_radius, 0.0)
    };

    let u0 = (start_angle_deg - correction_deg).to_radians();
    let u1 = (end_angle_deg - correction_deg).to_radians();
    let span = u1 - u0;
    if !u0.is_finite() || !u1.is_finite() || span.abs() <= 1e-12 {
        return Err(B123dError::invalid_argument(
            "HyperbolicCenterArc requires distinct finite start and end angles",
        ));
    }

    let make_span = |ua: f64, ub: f64| -> Result<Edge> {
        let um = 0.5 * (ua + ub);
        let du = 0.5 * (ub - ua);
        let w1 = du.cosh();
        let p0 = eff_plane.from_local_coords((a * ua.cosh(), b * ua.sinh(), 0.0));
        let p1 = eff_plane.from_local_coords((a * um.cosh() / w1, b * um.sinh() / w1, 0.0));
        let p2 = eff_plane.from_local_coords((a * ub.cosh(), b * ub.sinh(), 0.0));
        Edge::make_bezier(&[p0, p1, p2], Some(&[1.0, w1, 1.0]))
    };

    let n_segs = ((span.abs() / (2.0 * MAX_HYPERBOLA_HALF_U)).ceil() as usize).max(1);
    if n_segs == 1 {
        return make_span(u0, u1);
    }

    // Subdivide very wide hyperbolic arcs into a single smooth sampled B-spline.
    let mut samples = Vec::with_capacity(n_segs * 16 + 1);
    let total = n_segs * 16;
    for i in 0..=total {
        let t = (i as f64) / (total as f64);
        let u = u0 + t * span;
        samples.push(eff_plane.from_local_coords((a * u.cosh(), b * u.sinh(), 0.0)));
    }
    Edge::make_spline(&samples, 1e-6, false)
}

// ---------------------------------------------------------------------------
// EllipticalCenterArc
// ---------------------------------------------------------------------------

/// Line object: elliptical arc defined by a center point, X/Y semi-axes,
/// start angle, angular span (or intersection limit), and optional rotation.
///
/// Mirrors upstream `build123d.objects_curve.EllipticalCenterArc`.
#[derive(Clone, Debug)]
pub struct EllipticalCenterArc {
    /// Center point of the ellipse.
    pub center: Vector,
    /// Semi-axis along the local X axis.
    pub x_radius: f64,
    /// Semi-axis along the local Y axis.
    pub y_radius: f64,
    /// Start angle in degrees measured CCW from local `+X`.
    pub start_angle: f64,
    /// Signed angular span in degrees or geometric [`super::CurveLimit`].
    pub arc_size: NumericOrLimit,
    /// Counter-clockwise rotation of the ellipse frame in degrees about `+Z`.
    pub rotation: f64,
    /// Combination mode when added to [`BuildLine`].
    pub mode: Mode,
}

impl EllipticalCenterArc {
    /// Create an [`EllipticalCenterArc`] defaulting to `start_angle = 0.0`,
    /// `arc_size = 90.0`, and `rotation = 0.0`.
    pub fn new(center: impl VectorLike, x_radius: f64, y_radius: f64) -> Self {
        Self {
            center: center.to_vector(),
            x_radius,
            y_radius,
            start_angle: 0.0,
            arc_size: NumericOrLimit::Value(90.0),
            rotation: 0.0,
            mode: Mode::Add,
        }
    }

    /// Set the start angle in degrees.
    #[inline]
    pub fn with_start_angle(mut self, start_angle: f64) -> Self {
        self.start_angle = start_angle;
        self
    }

    /// Set the signed angular span in degrees or geometric [`super::CurveLimit`].
    #[inline]
    pub fn with_arc_size(mut self, arc_size: impl Into<NumericOrLimit>) -> Self {
        self.arc_size = arc_size.into();
        self
    }

    /// Set the rotation angle in degrees about `+Z`.
    #[inline]
    pub fn with_rotation(mut self, rotation: f64) -> Self {
        self.rotation = rotation;
        self
    }

    /// Override the combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the elliptical arc as an [`Edge`].
    pub fn build(&self) -> Result<Edge> {
        if !self.x_radius.is_finite() || self.x_radius <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "EllipticalCenterArc x_radius must be finite and positive, got {}",
                self.x_radius
            )));
        }
        if !self.y_radius.is_finite() || self.y_radius <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "EllipticalCenterArc y_radius must be finite and positive, got {}",
                self.y_radius
            )));
        }
        if !self.start_angle.is_finite() {
            return Err(B123dError::invalid_argument(
                "EllipticalCenterArc start_angle must be finite",
            ));
        }

        let plane = rotated_xy_plane(self.center, self.rotation)?;
        match &self.arc_size {
            NumericOrLimit::Value(span) => build_ellipse_arc_signed(
                plane,
                self.x_radius,
                self.y_radius,
                self.start_angle,
                *span,
            ),
            NumericOrLimit::Limit(limit) => {
                let full_ccw = Edge::make_ellipse(
                    self.x_radius,
                    self.y_radius,
                    plane,
                    self.start_angle,
                    self.start_angle + 360.0,
                )?;
                let full_cw = full_ccw.reversed_edge(true)?;
                shortest_trimmed_candidate(&[full_ccw, full_cw], limit)
            }
        }
    }
}

impl BuilderObject<BuildLine> for EllipticalCenterArc {
    type Built = Edge;
    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "EllipticalCenterArc"
    }

    fn build_local(&self) -> Result<Edge> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// EllipticalStartArc
// ---------------------------------------------------------------------------

/// Line object: elliptical arc defined by a start point, start tangent,
/// X/Y radii, angular span (or limit), and either `start_angle` or
/// `major_axis_dir`.
///
/// Mirrors upstream `build123d.objects_curve.EllipticalStartArc`.
#[derive(Clone, Debug)]
pub struct EllipticalStartArc {
    /// Start point of the elliptical arc.
    pub start_point: Vector,
    /// Tangent direction at `start_point`.
    pub start_tangent: Vector,
    /// Semi-axis along the ellipse's local X axis.
    pub x_radius: f64,
    /// Semi-axis along the ellipse's local Y axis.
    pub y_radius: f64,
    /// Signed angular span in degrees or geometric [`super::CurveLimit`].
    pub arc_size: NumericOrLimit,
    /// Parametric start angle in degrees (mutually optional with `major_axis_dir`).
    pub start_angle: Option<f64>,
    /// Direction of the ellipse's X axis.
    pub major_axis_dir: Option<Vector>,
    /// Combination mode when added to [`BuildLine`].
    pub mode: Mode,
}

impl EllipticalStartArc {
    /// Create an [`EllipticalStartArc`] with an explicit `start_angle` (degrees).
    pub fn with_start_angle(
        start_point: impl VectorLike,
        start_tangent: impl VectorLike,
        x_radius: f64,
        y_radius: f64,
        arc_size: impl Into<NumericOrLimit>,
        start_angle: f64,
    ) -> Self {
        Self {
            start_point: start_point.to_vector(),
            start_tangent: start_tangent.to_vector(),
            x_radius,
            y_radius,
            arc_size: arc_size.into(),
            start_angle: Some(start_angle),
            major_axis_dir: None,
            mode: Mode::Add,
        }
    }

    /// Create an [`EllipticalStartArc`] with an explicit `major_axis_dir`.
    pub fn with_major_axis_dir(
        start_point: impl VectorLike,
        start_tangent: impl VectorLike,
        x_radius: f64,
        y_radius: f64,
        arc_size: impl Into<NumericOrLimit>,
        major_axis_dir: impl VectorLike,
    ) -> Self {
        Self {
            start_point: start_point.to_vector(),
            start_tangent: start_tangent.to_vector(),
            x_radius,
            y_radius,
            arc_size: arc_size.into(),
            start_angle: None,
            major_axis_dir: Some(major_axis_dir.to_vector()),
            mode: Mode::Add,
        }
    }

    /// Override the combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the elliptical arc as an [`Edge`].
    pub fn build(&self) -> Result<Edge> {
        if !self.x_radius.is_finite() || self.x_radius <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "EllipticalStartArc x_radius must be finite and positive, got {}",
                self.x_radius
            )));
        }
        if !self.y_radius.is_finite() || self.y_radius <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "EllipticalStartArc y_radius must be finite and positive, got {}",
                self.y_radius
            )));
        }

        let proj_to_plane = |v: Vector, n: Vector| -> Vector {
            let nu = n.normalized();
            v - nu * v.dot(nu)
        };

        let pln_normal = Vector::Z;
        let start_tan = self.start_tangent.try_normalized().map_err(|_| {
            B123dError::invalid_argument("EllipticalStartArc start_tangent must be non-zero")
        })?;

        let (pln_origin, pln_x_dir, start_angle_deg) = if let Some(sa_deg) = self.start_angle {
            if !sa_deg.is_finite() {
                return Err(B123dError::invalid_argument(
                    "EllipticalStartArc start_angle must be finite",
                ));
            }
            let sa_rad = sa_deg.to_radians();
            let pln_tan = proj_to_plane(start_tan, pln_normal).try_normalized()?;
            let a_r = -self.x_radius * sa_rad.sin();
            let b_r = self.y_radius * sa_rad.cos();
            let x_dir =
                (pln_tan * a_r - pln_normal.cross(pln_tan) * b_r) * (1.0 / (a_r * a_r + b_r * b_r));
            let pln_x = x_dir.try_normalized()?;
            let pln_y = pln_normal.cross(pln_x);
            let origin = self.start_point
                - pln_x * (self.x_radius * sa_rad.cos())
                - pln_y * (self.y_radius * sa_rad.sin());
            (origin, pln_x, sa_deg)
        } else if let Some(major_dir) = self.major_axis_dir {
            let pln_x = proj_to_plane(major_dir, pln_normal)
                .try_normalized()
                .map_err(|_| {
                    B123dError::invalid_argument(
                        "EllipticalStartArc major_axis_dir must not be parallel to Z",
                    )
                })?;
            let pln_y = pln_normal.cross(pln_x);
            let pln_tan = proj_to_plane(start_tan, pln_normal);
            let tx = pln_tan.dot(pln_x);
            let ty = pln_tan.dot(pln_y);
            let sa_rad = (-(tx / self.x_radius)).atan2(ty / self.y_radius);
            let origin = self.start_point
                - pln_x * (self.x_radius * sa_rad.cos())
                - pln_y * (self.y_radius * sa_rad.sin());
            (origin, pln_x, sa_rad.to_degrees())
        } else {
            return Err(B123dError::invalid_argument(
                "EllipticalStartArc requires either start_angle or major_axis_dir",
            ));
        };

        let plane = Plane::new(pln_origin, Some(pln_x_dir), pln_normal)?;
        match &self.arc_size {
            NumericOrLimit::Value(span) => build_ellipse_arc_signed(
                plane,
                self.x_radius,
                self.y_radius,
                start_angle_deg,
                *span,
            ),
            NumericOrLimit::Limit(limit) => {
                let full_ccw = Edge::make_ellipse(
                    self.x_radius,
                    self.y_radius,
                    plane,
                    start_angle_deg,
                    start_angle_deg + 360.0,
                )?;
                let full_cw = full_ccw.reversed_edge(true)?;
                shortest_trimmed_candidate(&[full_ccw, full_cw], limit)
            }
        }
    }
}

impl BuilderObject<BuildLine> for EllipticalStartArc {
    type Built = Edge;
    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "EllipticalStartArc"
    }

    fn build_local(&self) -> Result<Edge> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// ParabolicCenterArc
// ---------------------------------------------------------------------------

/// Line object: parabolic arc defined by a vertex point, focal length, start
/// parameter angle, angular span (or intersection limit), and optional rotation.
///
/// Mirrors upstream `build123d.objects_curve.ParabolicCenterArc`.
#[derive(Clone, Debug)]
pub struct ParabolicCenterArc {
    /// Vertex of the parabola.
    pub vertex: Vector,
    /// Distance from vertex to focus along the local `+X` axis.
    pub focal_length: f64,
    /// Start angle parameter in degrees (`u = radians(start_angle)`).
    pub start_angle: f64,
    /// Signed angular span in degrees or geometric [`super::CurveLimit`].
    pub arc_size: NumericOrLimit,
    /// Counter-clockwise rotation of the parabola frame in degrees about `+Z`.
    pub rotation: f64,
    /// Combination mode when added to [`BuildLine`].
    pub mode: Mode,
}

impl ParabolicCenterArc {
    /// Create a [`ParabolicCenterArc`] defaulting to `start_angle = 0.0`,
    /// `arc_size = 90.0`, and `rotation = 0.0`.
    pub fn new(vertex: impl VectorLike, focal_length: f64) -> Self {
        Self {
            vertex: vertex.to_vector(),
            focal_length,
            start_angle: 0.0,
            arc_size: NumericOrLimit::Value(90.0),
            rotation: 0.0,
            mode: Mode::Add,
        }
    }

    /// Set the start angle parameter in degrees.
    #[inline]
    pub fn with_start_angle(mut self, start_angle: f64) -> Self {
        self.start_angle = start_angle;
        self
    }

    /// Set the signed angular span in degrees or geometric [`super::CurveLimit`].
    #[inline]
    pub fn with_arc_size(mut self, arc_size: impl Into<NumericOrLimit>) -> Self {
        self.arc_size = arc_size.into();
        self
    }

    /// Set the rotation angle in degrees about `+Z`.
    #[inline]
    pub fn with_rotation(mut self, rotation: f64) -> Self {
        self.rotation = rotation;
        self
    }

    /// Override the combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the parabolic arc as an exact quadratic Bézier [`Edge`].
    pub fn build(&self) -> Result<Edge> {
        let plane = rotated_xy_plane(self.vertex, self.rotation)?;
        match &self.arc_size {
            NumericOrLimit::Value(span) => make_parabola_edge(
                plane,
                self.focal_length,
                self.start_angle,
                self.start_angle + *span,
            ),
            NumericOrLimit::Limit(limit) => trim_open_conic_to_limit(
                |from_a, to_a| make_parabola_edge(plane, self.focal_length, from_a, to_a),
                |reach| (-reach.to_degrees(), reach.to_degrees()),
                self.vertex,
                self.focal_length,
                self.start_angle,
                limit,
            ),
        }
    }
}

impl BuilderObject<BuildLine> for ParabolicCenterArc {
    type Built = Edge;
    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "ParabolicCenterArc"
    }

    fn build_local(&self) -> Result<Edge> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// HyperbolicCenterArc
// ---------------------------------------------------------------------------

/// Line object: hyperbolic arc defined by a center point, X/Y radii, start
/// angle parameter, angular span (or intersection limit), and optional rotation.
///
/// Mirrors upstream `build123d.objects_curve.HyperbolicCenterArc`.
#[derive(Clone, Debug)]
pub struct HyperbolicCenterArc {
    /// Center of the hyperbola.
    pub center: Vector,
    /// Semi-axis along local `+X`.
    pub x_radius: f64,
    /// Semi-axis along local `+Y`.
    pub y_radius: f64,
    /// Start angle parameter in degrees (`u = radians(start_angle)`).
    pub start_angle: f64,
    /// Signed angular span in degrees or geometric [`super::CurveLimit`].
    pub arc_size: NumericOrLimit,
    /// Counter-clockwise rotation of the hyperbola frame in degrees about `+Z`.
    pub rotation: f64,
    /// Combination mode when added to [`BuildLine`].
    pub mode: Mode,
}

impl HyperbolicCenterArc {
    /// Create a [`HyperbolicCenterArc`] defaulting to `start_angle = 0.0`,
    /// `arc_size = 90.0`, and `rotation = 0.0`.
    pub fn new(center: impl VectorLike, x_radius: f64, y_radius: f64) -> Self {
        Self {
            center: center.to_vector(),
            x_radius,
            y_radius,
            start_angle: 0.0,
            arc_size: NumericOrLimit::Value(90.0),
            rotation: 0.0,
            mode: Mode::Add,
        }
    }

    /// Set the start angle parameter in degrees.
    #[inline]
    pub fn with_start_angle(mut self, start_angle: f64) -> Self {
        self.start_angle = start_angle;
        self
    }

    /// Set the signed angular span in degrees or geometric [`super::CurveLimit`].
    #[inline]
    pub fn with_arc_size(mut self, arc_size: impl Into<NumericOrLimit>) -> Self {
        self.arc_size = arc_size.into();
        self
    }

    /// Set the rotation angle in degrees about `+Z`.
    #[inline]
    pub fn with_rotation(mut self, rotation: f64) -> Self {
        self.rotation = rotation;
        self
    }

    /// Override the combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the hyperbolic arc as an [`Edge`].
    pub fn build(&self) -> Result<Edge> {
        let plane = rotated_xy_plane(self.center, self.rotation)?;
        match &self.arc_size {
            NumericOrLimit::Value(span) => make_hyperbola_edge(
                plane,
                self.x_radius,
                self.y_radius,
                self.start_angle,
                self.start_angle + *span,
            ),
            NumericOrLimit::Limit(limit) => {
                let minor_radius = self.x_radius.min(self.y_radius);
                let axis_angle = if self.y_radius > self.x_radius {
                    90.0
                } else {
                    0.0
                };
                trim_open_conic_to_limit(
                    |from_a, to_a| {
                        make_hyperbola_edge(plane, self.x_radius, self.y_radius, from_a, to_a)
                    },
                    |reach| {
                        let half = (reach / minor_radius).asinh().to_degrees();
                        (axis_angle - half, axis_angle + half)
                    },
                    self.center,
                    self.x_radius + self.y_radius,
                    self.start_angle,
                    limit,
                )
            }
        }
    }
}

impl BuilderObject<BuildLine> for HyperbolicCenterArc {
    type Built = Edge;
    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "HyperbolicCenterArc"
    }

    fn build_local(&self) -> Result<Edge> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use b123d_core::enums::{PositionMode, Select};
    use b123d_topology::one_d::Mixin1D;

    use super::*;
    use crate::common::Builder;

    fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "{label}: expected {expected}, got {actual} (diff = {diff:.3e} > tol = {tol:.3e})"
        );
    }

    fn assert_vec_close(actual: Vector, expected: Vector, tol: f64, label: &str) {
        let dist = (actual - expected).length();
        assert!(
            dist <= tol,
            "{label}: expected {expected:?}, got {actual:?} (dist = {dist:.3e} > tol = {tol:.3e})"
        );
    }

    #[test]
    fn elliptical_center_and_start_arcs() {
        let e = EllipticalCenterArc::new((1.0, 2.0), 10.0, 6.0)
            .with_start_angle(0.0)
            .with_arc_size(90.0)
            .build()
            .unwrap();
        assert_vec_close(
            e.start_point().unwrap(),
            Vector::new(11.0, 2.0, 0.0),
            1e-7,
            "ellipse start",
        );
        assert_vec_close(
            e.end_point().unwrap(),
            Vector::new(1.0, 8.0, 0.0),
            1e-7,
            "ellipse end",
        );
        assert_vec_close(
            e.arc_center().unwrap(),
            Vector::new(1.0, 2.0, 0.0),
            1e-6,
            "center",
        );

        let e_cw = EllipticalCenterArc::new((0.0, 0.0), 10.0, 5.0)
            .with_start_angle(90.0)
            .with_arc_size(-90.0)
            .build()
            .unwrap();
        assert_vec_close(
            e_cw.start_point().unwrap(),
            Vector::new(0.0, 5.0, 0.0),
            1e-7,
            "ellipse cw start",
        );
        assert_vec_close(
            e_cw.end_point().unwrap(),
            Vector::new(10.0, 0.0, 0.0),
            1e-7,
            "ellipse cw end",
        );

        let full = EllipticalCenterArc::new((0.0, 0.0), 5.0, 5.0)
            .with_arc_size(360.0)
            .build()
            .unwrap();
        assert!(full.is_closed().unwrap());
        assert_close(
            full.length().unwrap(),
            10.0 * PI,
            1e-4,
            "full circular ellipse",
        );

        let es = EllipticalStartArc::with_start_angle((5.0, 0.0), (0.0, 1.0), 5.0, 3.0, 90.0, 0.0)
            .build()
            .unwrap();
        assert_vec_close(
            es.start_point().unwrap(),
            Vector::new(5.0, 0.0, 0.0),
            1e-6,
            "start arc start",
        );
        assert_vec_close(
            es.end_point().unwrap(),
            Vector::new(0.0, 3.0, 0.0),
            1e-6,
            "start arc end",
        );

        let es_dir = EllipticalStartArc::with_major_axis_dir(
            (5.0, 0.0),
            (0.0, 1.0),
            5.0,
            3.0,
            90.0,
            (1.0, 0.0),
        )
        .build()
        .unwrap();
        assert_vec_close(
            es_dir.end_point().unwrap(),
            Vector::new(0.0, 3.0, 0.0),
            1e-6,
            "start arc major_dir end",
        );
    }

    #[test]
    fn parabolic_and_hyperbolic_arcs_are_exact() {
        let f = 2.0_f64;
        let p = ParabolicCenterArc::new((0.0, 0.0), f)
            .with_start_angle(-60.0)
            .with_arc_size(120.0)
            .build()
            .unwrap();
        let u_end = 60.0_f64.to_radians();
        let expected_end = Vector::new(u_end * u_end / (4.0 * f), u_end, 0.0);
        assert_vec_close(p.end_point().unwrap(), expected_end, 1e-7, "parabola end");
        assert_vec_close(
            p.position_at(0.5, PositionMode::Parameter).unwrap(),
            Vector::ZERO,
            1e-6,
            "parabola vertex midpoint",
        );

        let a = 4.0_f64;
        let b = 3.0_f64;
        let h = HyperbolicCenterArc::new((0.0, 0.0), a, b)
            .with_start_angle(-45.0)
            .with_arc_size(90.0)
            .build()
            .unwrap();
        let uh = 45.0_f64.to_radians();
        let h_end = h.end_point().unwrap();
        assert_vec_close(
            h_end,
            Vector::new(a * uh.cosh(), b * uh.sinh(), 0.0),
            1e-7,
            "hyperbola end",
        );
        // Check implicit hyperbola equation x²/a² - y²/b² = 1 at interior point.
        let h_q = h.position_at(0.75, PositionMode::Parameter).unwrap();
        let implicit = (h_q.x / a).powi(2) - (h_q.y / b).powi(2);
        assert_close(implicit, 1.0, 1e-6, "hyperbola implicit equation");

        let mut bl = BuildLine::new();
        bl.add_object(&EllipticalCenterArc::new((0.0, 0.0), 6.0, 4.0))
            .unwrap();
        bl.add_object(&ParabolicCenterArc::new((0.0, 0.0), 1.0))
            .unwrap();
        assert_eq!(bl.edges(Select::All).unwrap().len(), 2);
    }
}
