//! 1D curve builder objects for [`crate::BuildLine`].
//!
//! Each curve object struct provides:
//! - Direct Algebra-mode construction via `build(&self) -> Result<Edge | Wire>`.
//! - Scoped Builder-mode integration via [`crate::BuilderObject`].
//!
//! Submodules:
//! - [`arcs`]: Lines, polylines, filleted polylines, and circular arcs.
//! - [`conics`]: Elliptical, parabolic, and hyperbolic arcs.
//! - [`splines`]: Bézier, B-spline, interpolated spline, and helical curves.

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{PositionMode, ShapeType};
use b123d_core::geometry::{Axis, Location, Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_topology::one_d::Mixin1D;
use b123d_topology::shape_core::{extract_subshapes, ShapeInput};
use b123d_topology::{Curve, Edge, Face, Shape, Vertex, Wire};

pub mod airfoil;
pub mod arcs;
pub mod blend;
pub mod conics;
pub mod constrained;
pub mod splines;

pub use airfoil::{Airfoil, Naca5Params};
pub use arcs::{
    CenterArc, DoubleTangentArc, FilletPolyline, FilletRadii, JernArc, LineObj, PolarLine,
    Polyline, RadiusArc, SagittaArc, TangentArc, ThreePointArc,
};
pub use blend::{optimize_blend_scales_nelder_mead, BlendCurve, BlendOptimizeOptions};
pub use conics::{
    EllipticalCenterArc, EllipticalStartArc, HyperbolicCenterArc, ParabolicCenterArc,
};
pub use constrained::{ConstrainedArcs, ConstrainedLines, EdgeSelector};
pub use splines::{BSpline, Bezier, Helix, Spline};

// ---------------------------------------------------------------------------
// Shared limit specification for arcs and polar lines
// ---------------------------------------------------------------------------

/// Limit target used to trim an arc or [`PolarLine`] at its first intersection.
///
/// Mirrors upstream `Shape | Axis | Location | Plane | VectorLike` limit
/// arguments on `PolarLine`, `CenterArc`, `JernArc`, `EllipticalCenterArc`,
/// `EllipticalStartArc`, `ParabolicCenterArc`, and `HyperbolicCenterArc`.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum CurveLimit {
    /// Trim to the first intersection with a topological shape.
    Shape(Shape),
    /// Trim to the first intersection with an infinite axis.
    Axis(Axis),
    /// Trim to the first intersection with a location point.
    Location(Location),
    /// Trim to the first intersection with an infinite plane.
    Plane(Plane),
    /// Trim to the first intersection with a 3D point.
    Point(Vector),
}

impl CurveLimit {
    /// Construct a point limit from any [`VectorLike`].
    #[inline]
    pub fn point(pt: impl VectorLike) -> Self {
        Self::Point(pt.to_vector())
    }
}

impl From<Shape> for CurveLimit {
    #[inline]
    fn from(value: Shape) -> Self {
        Self::Shape(value)
    }
}

impl From<Edge> for CurveLimit {
    #[inline]
    fn from(value: Edge) -> Self {
        Self::Shape(Shape::from(value))
    }
}

impl From<Wire> for CurveLimit {
    #[inline]
    fn from(value: Wire) -> Self {
        Self::Shape(Shape::from(value))
    }
}

impl From<Curve> for CurveLimit {
    #[inline]
    fn from(value: Curve) -> Self {
        Self::Shape(Shape::from(value))
    }
}

impl From<Face> for CurveLimit {
    #[inline]
    fn from(value: Face) -> Self {
        Self::Shape(Shape::from(value))
    }
}

impl From<Vertex> for CurveLimit {
    #[inline]
    fn from(value: Vertex) -> Self {
        Self::Shape(Shape::from(value))
    }
}

impl From<Axis> for CurveLimit {
    #[inline]
    fn from(value: Axis) -> Self {
        Self::Axis(value)
    }
}

impl From<Location> for CurveLimit {
    #[inline]
    fn from(value: Location) -> Self {
        Self::Location(value)
    }
}

impl From<Plane> for CurveLimit {
    #[inline]
    fn from(value: Plane) -> Self {
        Self::Plane(value)
    }
}

impl From<Vector> for CurveLimit {
    #[inline]
    fn from(value: Vector) -> Self {
        Self::Point(value)
    }
}

/// Numeric value or geometric [`CurveLimit`] (used for `arc_size` and
/// `PolarLine` `length`).
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum NumericOrLimit {
    /// Explicit numeric length or signed angular span (degrees).
    Value(f64),
    /// Trim to the first intersection with a geometric limit.
    Limit(CurveLimit),
}

impl From<f64> for NumericOrLimit {
    #[inline]
    fn from(value: f64) -> Self {
        Self::Value(value)
    }
}

impl From<CurveLimit> for NumericOrLimit {
    #[inline]
    fn from(value: CurveLimit) -> Self {
        Self::Limit(value)
    }
}

impl From<Shape> for NumericOrLimit {
    #[inline]
    fn from(value: Shape) -> Self {
        Self::Limit(CurveLimit::Shape(value))
    }
}

impl From<Edge> for NumericOrLimit {
    #[inline]
    fn from(value: Edge) -> Self {
        Self::Limit(CurveLimit::from(value))
    }
}

impl From<Wire> for NumericOrLimit {
    #[inline]
    fn from(value: Wire) -> Self {
        Self::Limit(CurveLimit::from(value))
    }
}

impl From<Curve> for NumericOrLimit {
    #[inline]
    fn from(value: Curve) -> Self {
        Self::Limit(CurveLimit::from(value))
    }
}

impl From<Face> for NumericOrLimit {
    #[inline]
    fn from(value: Face) -> Self {
        Self::Limit(CurveLimit::from(value))
    }
}

impl From<Axis> for NumericOrLimit {
    #[inline]
    fn from(value: Axis) -> Self {
        Self::Limit(CurveLimit::Axis(value))
    }
}

impl From<Location> for NumericOrLimit {
    #[inline]
    fn from(value: Location) -> Self {
        Self::Limit(CurveLimit::Location(value))
    }
}

impl From<Plane> for NumericOrLimit {
    #[inline]
    fn from(value: Plane) -> Self {
        Self::Limit(CurveLimit::Plane(value))
    }
}

impl From<Vector> for NumericOrLimit {
    #[inline]
    fn from(value: Vector) -> Self {
        Self::Limit(CurveLimit::Point(value))
    }
}

// ---------------------------------------------------------------------------
// Shared internal trimming helpers
// ---------------------------------------------------------------------------

/// Minimum parameter fraction retained when trimming a curve to a limit.
const MIN_TRIM_FRAC: f64 = 1e-9;

/// Trim `edge` from its start (`t = 0.0`) to the first intersection with
/// `limit`, returning `Ok(None)` if `limit` does not meet the interior/end of
/// `edge`.
pub(crate) fn trim_edge_to_limit(edge: &Edge, limit: &CurveLimit) -> Result<Option<Edge>> {
    let mut hit_points: Vec<Vector> = Vec::new();
    match limit {
        CurveLimit::Shape(shape) => {
            if let Ok(inter) = edge.as_shape().intersect(shape) {
                for v in extract_subshapes(&inter, ShapeType::Vertex)? {
                    if let Ok(vert) = Vertex::try_from(v) {
                        hit_points.push(vert.to_vector());
                    }
                }
            }
            if hit_points.is_empty() {
                if let Ok((dist, p_on_edge, _)) =
                    edge.as_shape().distance_to_with_closest_points(shape)
                {
                    if dist <= TOLERANCE * 10.0 {
                        hit_points.push(p_on_edge);
                    }
                }
            }
        }
        CurveLimit::Axis(axis) => {
            if let Ok(inter) = edge.as_shape().intersect_with_axis(axis) {
                for v in extract_subshapes(&inter, ShapeType::Vertex)? {
                    if let Ok(vert) = Vertex::try_from(v) {
                        hit_points.push(vert.to_vector());
                    }
                }
            }
            if hit_points.is_empty() {
                // Fallback: build a long finite segment along the axis.
                let bb = edge.bounding_box(None, true)?;
                let span = (bb.diagonal() + (axis.position - bb.center()).length()) * 4.0 + 10.0;
                if let Ok(seg) = Edge::make_line(
                    axis.position - axis.direction * span,
                    axis.position + axis.direction * span,
                ) {
                    if let Ok((dist, p_on_edge, _)) =
                        edge.as_shape().distance_to_with_closest_points(&seg)
                    {
                        if dist <= TOLERANCE * 10.0 {
                            hit_points.push(p_on_edge);
                        }
                    }
                }
            }
        }
        CurveLimit::Plane(plane) => {
            if let Ok(pts) = edge.intersect_plane(plane) {
                hit_points.extend(pts);
            }
        }
        CurveLimit::Location(loc) => {
            let p = loc.position;
            if let Ok((dist, p_on_edge, _)) =
                edge.as_shape().distance_to_point_with_closest_points(p)
            {
                if dist <= TOLERANCE * 10.0 {
                    hit_points.push(p_on_edge);
                }
            }
        }
        CurveLimit::Point(p) => {
            if let Ok((dist, p_on_edge, _)) =
                edge.as_shape().distance_to_point_with_closest_points(*p)
            {
                if dist <= TOLERANCE * 10.0 {
                    hit_points.push(p_on_edge);
                }
            }
        }
    }

    if hit_points.is_empty() {
        return Ok(None);
    }

    let (u0, u1) = edge.param_bounds()?;
    let span = u1 - u0;
    if span.abs() <= MIN_TRIM_FRAC {
        return Ok(None);
    }
    let is_forward = edge.is_forward()?;

    let mut best_frac: Option<f64> = None;
    for pt in hit_points {
        let Ok(u) = edge.closest_param_to_point(pt) else {
            continue;
        };
        let raw_frac = if is_forward {
            (u - u0) / span
        } else {
            (u1 - u) / span
        };
        if !raw_frac.is_finite() || raw_frac <= MIN_TRIM_FRAC || raw_frac > 1.0 + 1e-6 {
            continue;
        }
        let frac = raw_frac.min(1.0);
        if let Ok(ep) = edge.position_at(frac, PositionMode::Parameter) {
            if (ep - pt).length() > TOLERANCE * 100.0 {
                continue;
            }
        }
        if best_frac.is_none_or(|b| frac < b) {
            best_frac = Some(frac);
        }
    }

    match best_frac {
        Some(f) if (1.0 - f) <= MIN_TRIM_FRAC => Ok(Some(edge.clone())),
        Some(f) => Ok(Some(edge.trim(0.0, f)?)),
        None => Ok(None),
    }
}

/// Select the shortest non-`None` trimmed edge from a list of candidate edges.
pub(crate) fn shortest_trimmed_candidate(candidates: &[Edge], limit: &CurveLimit) -> Result<Edge> {
    let mut best: Option<(f64, Edge)> = None;
    for candidate in candidates {
        if let Some(trimmed) = trim_edge_to_limit(candidate, limit)? {
            let len = trimmed.length()?;
            if len > TOLERANCE * 0.1 && best.as_ref().is_none_or(|(bl, _)| len < *bl) {
                best = Some((len, trimmed));
            }
        }
    }
    best.map(|(_, e)| e).ok_or_else(|| {
        B123dError::invalid_geometry(format!("curve does not intersect limit {limit:?}"))
    })
}

/// Trim an open conic (parabola or hyperbola) from `start_angle` to its first
/// intersection with `limit`, following both directions along the curve.
///
/// Mirrors upstream `objects_curve._open_conic_to_limit`.
pub(crate) fn trim_open_conic_to_limit<M, R>(
    make_arc: M,
    angle_range: R,
    origin: Vector,
    size: f64,
    start_angle: f64,
    limit: &CurveLimit,
) -> Result<Edge>
where
    M: Fn(f64, f64) -> Result<Edge>,
    R: Fn(f64) -> (f64, f64),
{
    trim_open_conic_to_limit_inner(&make_arc, &angle_range, origin, size, start_angle, limit)
}

fn trim_open_conic_to_limit_inner(
    make_arc: &dyn Fn(f64, f64) -> Result<Edge>,
    angle_range: &dyn Fn(f64) -> (f64, f64),
    origin: Vector,
    size: f64,
    start_angle: f64,
    limit: &CurveLimit,
) -> Result<Edge> {
    match limit {
        CurveLimit::Axis(axis) => {
            let anchor = axis.position;
            let base_extent = 10.0 * ((anchor - origin).length() + size);
            for extent in [base_extent, 100.0 * base_extent] {
                let stand_in = Edge::make_line(
                    anchor - axis.direction * extent,
                    anchor + axis.direction * extent,
                )?;
                let stand_limit = CurveLimit::Shape(Shape::from(stand_in));
                if let Ok(edge) = trim_open_conic_to_limit_inner(
                    make_arc,
                    angle_range,
                    origin,
                    size,
                    start_angle,
                    &stand_limit,
                ) {
                    return Ok(edge);
                }
            }
            Err(B123dError::invalid_geometry(format!(
                "open conic does not intersect axis limit {axis:?}"
            )))
        }
        CurveLimit::Plane(plane) => {
            let anchor = plane.origin;
            let base_extent = 10.0 * ((anchor - origin).length() + size);
            for extent in [base_extent, 100.0 * base_extent] {
                let stand_in = Face::make_rect(2.0 * extent, 2.0 * extent, plane)?;
                let stand_limit = CurveLimit::Shape(Shape::from(stand_in));
                if let Ok(edge) = trim_open_conic_to_limit_inner(
                    make_arc,
                    angle_range,
                    origin,
                    size,
                    start_angle,
                    &stand_limit,
                ) {
                    return Ok(edge);
                }
            }
            Err(B123dError::invalid_geometry(format!(
                "open conic does not intersect plane limit {plane:?}"
            )))
        }
        other => {
            let reach = match other {
                CurveLimit::Shape(shape) => {
                    let bb = shape.bounding_box()?;
                    let xs = [bb.xmin, bb.xmax];
                    let ys = [bb.ymin, bb.ymax];
                    let zs = [bb.zmin, bb.zmax];
                    let mut max_d = 0.0_f64;
                    for &x in &xs {
                        for &y in &ys {
                            for &z in &zs {
                                let d = (Vector::new(x, y, z) - origin).length();
                                max_d = max_d.max(d);
                            }
                        }
                    }
                    max_d + size
                }
                CurveLimit::Location(loc) => (loc.position - origin).length() + size,
                CurveLimit::Point(pt) => (*pt - origin).length() + size,
                CurveLimit::Axis(_) | CurveLimit::Plane(_) => unreachable!(),
            };

            let (low_angle, high_angle) = angle_range(reach);
            let mut candidates = Vec::with_capacity(2);
            if high_angle > start_angle {
                candidates.push(make_arc(start_angle, high_angle)?);
            }
            if low_angle < start_angle {
                candidates.push(make_arc(start_angle, low_angle)?.reversed_edge(true)?);
            }
            shortest_trimmed_candidate(&candidates, other)
        }
    }
}

/// Normalize a polyline vertex list and resolve whether the polyline is closed.
///
/// If the last point coincides with the first within [`TOLERANCE`], the
/// duplicate closing point is popped and `close` is forced to `true`.
pub(crate) fn normalize_polyline_points(
    mut points: Vec<Vector>,
    mut close: bool,
) -> Result<(Vec<Vector>, bool)> {
    if points.len() < 2 {
        return Err(B123dError::invalid_argument(
            "polyline requires at least two points",
        ));
    }
    if (points[0] - points[points.len() - 1]).length() < TOLERANCE {
        close = true;
        points.pop();
    }
    if points.len() < 2 {
        return Err(B123dError::invalid_argument(
            "polyline requires at least two distinct points",
        ));
    }
    if close && points.len() < 3 {
        return Err(B123dError::invalid_argument(
            "closed polyline requires at least three distinct points",
        ));
    }
    Ok((points, close))
}
