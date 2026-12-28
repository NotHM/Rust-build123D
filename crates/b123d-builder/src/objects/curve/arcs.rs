//! Straight lines, polylines, filleted polylines, and circular arc objects
//! for [`BuildLine`].
//!
//! Ports from upstream `build123d/objects_curve.py`:
//! - [`LineObj`] (`Line`)
//! - [`PolarLine`]
//! - [`Polyline`]
//! - [`FilletPolyline`]
//! - [`CenterArc`]
//! - [`RadiusArc`]
//! - [`ThreePointArc`]
//! - [`TangentArc`]
//! - [`SagittaArc`]
//! - [`JernArc`]
//! - [`DoubleTangentArc`]

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{AngularDirection, Keep, LengthMode, Mode, PositionMode};
use b123d_core::geometry::{Axis, GeomIntersection, Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_topology::one_d::curve_math::{brent_min, brent_root};
use b123d_topology::one_d::Mixin1D;
use b123d_topology::shape_core::ShapeInput;
use b123d_topology::{Edge, Shape, Vertex, Wire};

use crate::common::{BuildLine, BuilderObject, BuilderTag, LINE_APPLIES_TO};
use crate::objects::curve::{
    normalize_polyline_points, shortest_trimmed_candidate, trim_edge_to_limit, CurveLimit,
    NumericOrLimit,
};

// ---------------------------------------------------------------------------
// LineObj (upstream `Line`)
// ---------------------------------------------------------------------------

/// Line object: straight line segment defined by two endpoints.
///
/// Mirrors upstream `build123d.objects_curve.Line`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineObj {
    /// Start point of the line segment.
    pub start: Vector,
    /// End point of the line segment.
    pub end: Vector,
    /// Combination mode when added to [`BuildLine`].
    pub mode: Mode,
}

impl LineObj {
    /// Create a straight line segment from `start` to `end` with [`Mode::Add`].
    pub fn new(start: impl VectorLike, end: impl VectorLike) -> Self {
        Self {
            start: start.to_vector(),
            end: end.to_vector(),
            mode: Mode::Add,
        }
    }

    /// Override the combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the line segment as an [`Edge`].
    pub fn build(&self) -> Result<Edge> {
        Edge::make_line(self.start, self.end)
    }
}

impl BuilderObject<BuildLine> for LineObj {
    type Built = Edge;
    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "LineObj"
    }

    fn build_local(&self) -> Result<Edge> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// PolarLine
// ---------------------------------------------------------------------------

/// Line object: straight line defined by a start point, length (or limit), and
/// either an angle in degrees from `+X` or an explicit direction vector.
///
/// Mirrors upstream `build123d.objects_curve.PolarLine`.
#[derive(Clone, Debug)]
pub struct PolarLine {
    /// Start point of the line.
    pub start: Vector,
    /// Diagonal/horizontal/vertical length or geometric intersection limit.
    pub length: NumericOrLimit,
    /// Angle in degrees CCW from `+X` (used when `direction` is `None`).
    pub angle: Option<f64>,
    /// Explicit direction vector (takes precedence over `angle`).
    pub direction: Option<Vector>,
    /// Interpretation of numeric `length` (`Diagonal`, `Horizontal`, `Vertical`).
    pub length_mode: LengthMode,
    /// Combination mode when added to [`BuildLine`].
    pub mode: Mode,
}

impl PolarLine {
    /// Create a [`PolarLine`] defined by `start`, numeric `length`, and
    /// `angle` in degrees CCW from `+X`.
    pub fn new(start: impl VectorLike, length: f64, angle: f64) -> Self {
        Self {
            start: start.to_vector(),
            length: NumericOrLimit::Value(length),
            angle: Some(angle),
            direction: None,
            length_mode: LengthMode::Diagonal,
            mode: Mode::Add,
        }
    }

    /// Create a [`PolarLine`] defined by `start`, numeric or limit `length`,
    /// and `angle` in degrees CCW from `+X`.
    pub fn with_angle(
        start: impl VectorLike,
        length: impl Into<NumericOrLimit>,
        angle: f64,
    ) -> Self {
        Self {
            start: start.to_vector(),
            length: length.into(),
            angle: Some(angle),
            direction: None,
            length_mode: LengthMode::Diagonal,
            mode: Mode::Add,
        }
    }

    /// Create a [`PolarLine`] defined by `start`, numeric or limit `length`,
    /// and an explicit `direction` vector.
    pub fn with_direction(
        start: impl VectorLike,
        length: impl Into<NumericOrLimit>,
        direction: impl VectorLike,
    ) -> Self {
        Self {
            start: start.to_vector(),
            length: length.into(),
            angle: None,
            direction: Some(direction.to_vector()),
            length_mode: LengthMode::Diagonal,
            mode: Mode::Add,
        }
    }

    /// Set the [`LengthMode`].
    #[inline]
    pub fn with_length_mode(mut self, length_mode: LengthMode) -> Self {
        self.length_mode = length_mode;
        self
    }

    /// Override the combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the polar line as an [`Edge`].
    pub fn build(&self) -> Result<Edge> {
        let (dir, angle_deg) = if let Some(raw_dir) = self.direction {
            let unit = raw_dir.try_normalized().map_err(|_| {
                B123dError::invalid_argument("PolarLine direction must be non-zero")
            })?;
            let ang = Vector::X.get_angle(unit);
            (unit, ang)
        } else if let Some(ang) = self.angle {
            if !ang.is_finite() {
                return Err(B123dError::invalid_argument(
                    "PolarLine angle must be finite",
                ));
            }
            let unit = Vector::X.rotate(Axis::Z, ang).normalized();
            (unit, ang)
        } else {
            return Err(B123dError::invalid_argument(
                "PolarLine requires either angle or direction",
            ));
        };

        match &self.length {
            NumericOrLimit::Value(len) => {
                if !len.is_finite() || len.abs() <= 1e-12 {
                    return Err(B123dError::invalid_argument(format!(
                        "PolarLine length must be finite and non-zero, got {len}"
                    )));
                }
                let eff_len = match self.length_mode {
                    LengthMode::Diagonal => *len,
                    LengthMode::Horizontal => {
                        let c = angle_deg.to_radians().cos();
                        if c.abs() <= 1e-12 {
                            return Err(B123dError::invalid_geometry(
                                "PolarLine Horizontal length is undefined for vertical angle",
                            ));
                        }
                        (*len / c).abs()
                    }
                    LengthMode::Vertical => {
                        let s = angle_deg.to_radians().sin();
                        if s.abs() <= 1e-12 {
                            return Err(B123dError::invalid_geometry(
                                "PolarLine Vertical length is undefined for horizontal angle",
                            ));
                        }
                        (*len / s).abs()
                    }
                };
                Edge::make_line(self.start, self.start + dir * eff_len)
            }
            NumericOrLimit::Limit(limit) => match limit {
                CurveLimit::Shape(shape) => {
                    let bb = shape.bounding_box()?.add_point(self.start);
                    let max_len = bb.diagonal().max(1.0) * 1.1 + 1.0;
                    let long_edge = Edge::make_line(self.start, self.start + dir * max_len)?;
                    trim_edge_to_limit(&long_edge, limit)?.ok_or_else(|| {
                        B123dError::invalid_geometry(format!(
                            "PolarLine does not intersect length limit {limit:?}"
                        ))
                    })
                }
                CurveLimit::Axis(axis) => {
                    let polar_axis = Axis::new(self.start, dir)?;
                    match polar_axis.intersect_axis(*axis) {
                        Some(GeomIntersection::Point(pt))
                            if (pt - self.start).dot(dir) > TOLERANCE =>
                        {
                            Edge::make_line(self.start, pt)
                        }
                        _ => Err(B123dError::invalid_geometry(format!(
                            "PolarLine does not intersect axis limit {axis:?}"
                        ))),
                    }
                }
                CurveLimit::Plane(plane) => {
                    let polar_axis = Axis::new(self.start, dir)?;
                    match polar_axis.intersect_plane(*plane) {
                        Some(GeomIntersection::Point(pt))
                            if (pt - self.start).dot(dir) > TOLERANCE =>
                        {
                            Edge::make_line(self.start, pt)
                        }
                        _ => Err(B123dError::invalid_geometry(format!(
                            "PolarLine does not intersect plane limit {plane:?}"
                        ))),
                    }
                }
                CurveLimit::Location(loc) => {
                    let delta = loc.position - self.start;
                    let proj = delta.dot(dir);
                    if proj > TOLERANCE && (delta - dir * proj).length() <= TOLERANCE * 10.0 {
                        Edge::make_line(self.start, loc.position)
                    } else {
                        Err(B123dError::invalid_geometry(format!(
                            "PolarLine does not intersect location limit {loc:?}"
                        )))
                    }
                }
                CurveLimit::Point(pt) => {
                    let delta = *pt - self.start;
                    let proj = delta.dot(dir);
                    if proj > TOLERANCE && (delta - dir * proj).length() <= TOLERANCE * 10.0 {
                        Edge::make_line(self.start, *pt)
                    } else {
                        Err(B123dError::invalid_geometry(format!(
                            "PolarLine does not intersect point limit {pt:?}"
                        )))
                    }
                }
            },
        }
    }
}

impl BuilderObject<BuildLine> for PolarLine {
    type Built = Edge;
    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "PolarLine"
    }

    fn build_local(&self) -> Result<Edge> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// Polyline
// ---------------------------------------------------------------------------

/// Line object: connected sequence of straight line segments.
///
/// Mirrors upstream `build123d.objects_curve.Polyline`.
#[derive(Clone, Debug, PartialEq)]
pub struct Polyline {
    /// Ordered vertices defining the polyline.
    pub points: Vec<Vector>,
    /// Whether to close the polyline by connecting the last point to the first.
    pub close: bool,
    /// Combination mode when added to [`BuildLine`].
    pub mode: Mode,
}

impl Polyline {
    /// Create a [`Polyline`] from an iterator of points.
    pub fn new<I, P>(points: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: VectorLike,
    {
        Self {
            points: points.into_iter().map(|p| p.to_vector()).collect(),
            close: false,
            mode: Mode::Add,
        }
    }

    /// Set whether to close the polyline back to its starting point.
    #[inline]
    pub fn with_close(mut self, close: bool) -> Self {
        self.close = close;
        self
    }

    /// Override the combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the polyline as a [`Wire`].
    pub fn build(&self) -> Result<Wire> {
        let (pts, close) = normalize_polyline_points(self.points.clone(), self.close)?;
        let mut edges = Vec::with_capacity(pts.len());
        for pair in pts.windows(2) {
            edges.push(Edge::make_line(pair[0], pair[1])?);
        }
        if close {
            edges.push(Edge::make_line(pts[pts.len() - 1], pts[0])?);
        }
        Wire::make_wire(&edges)
    }
}

impl BuilderObject<BuildLine> for Polyline {
    type Built = Wire;
    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Polyline"
    }

    fn build_local(&self) -> Result<Wire> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// FilletPolyline
// ---------------------------------------------------------------------------

/// Fillet radius specification for [`FilletPolyline`].
#[derive(Clone, Debug, PartialEq)]
pub enum FilletRadii {
    /// Apply the same non-negative radius to every corner (`0.0` = sharp corner).
    Uniform(f64),
    /// Apply an explicit radius to each corner (`points.len()` when closed,
    /// `points.len() - 2` when open).
    PerCorner(Vec<f64>),
}

impl From<f64> for FilletRadii {
    #[inline]
    fn from(value: f64) -> Self {
        Self::Uniform(value)
    }
}

impl From<Vec<f64>> for FilletRadii {
    #[inline]
    fn from(value: Vec<f64>) -> Self {
        Self::PerCorner(value)
    }
}

/// Line object: sequence of straight line segments with filleted corners.
///
/// Mirrors upstream `build123d.objects_curve.FilletPolyline`.
#[derive(Clone, Debug, PartialEq)]
pub struct FilletPolyline {
    /// Ordered vertices defining the underlying polyline.
    pub points: Vec<Vector>,
    /// Corner fillet radius (uniform or per-corner; `0.0` keeps a sharp corner).
    pub radius: FilletRadii,
    /// Whether to close the polyline and fillet its closing vertices.
    pub close: bool,
    /// Combination mode when added to [`BuildLine`].
    pub mode: Mode,
}

impl FilletPolyline {
    /// Create a [`FilletPolyline`] with uniform or per-corner `radius`.
    pub fn new<I, P>(points: I, radius: impl Into<FilletRadii>) -> Self
    where
        I: IntoIterator<Item = P>,
        P: VectorLike,
    {
        Self {
            points: points.into_iter().map(|p| p.to_vector()).collect(),
            radius: radius.into(),
            close: false,
            mode: Mode::Add,
        }
    }

    /// Set whether to close the polyline.
    #[inline]
    pub fn with_close(mut self, close: bool) -> Self {
        self.close = close;
        self
    }

    /// Override the combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the filleted polyline as a [`Wire`].
    pub fn build(&self) -> Result<Wire> {
        let (pts, close) = normalize_polyline_points(self.points.clone(), self.close)?;
        let corner_count = if close { pts.len() } else { pts.len() - 2 };

        let radii: Vec<f64> = match &self.radius {
            FilletRadii::Uniform(r) => {
                if !r.is_finite() || *r < 0.0 {
                    return Err(B123dError::invalid_argument(format!(
                        "FilletPolyline radius must be finite and non-negative, got {r}"
                    )));
                }
                vec![*r; corner_count]
            }
            FilletRadii::PerCorner(list) => {
                if list.len() != corner_count {
                    return Err(B123dError::invalid_argument(format!(
                        "FilletPolyline radius list length ({}) must match corner count ({corner_count})",
                        list.len()
                    )));
                }
                for &r in list {
                    if !r.is_finite() || r < 0.0 {
                        return Err(B123dError::invalid_argument(format!(
                            "FilletPolyline radius must be finite and non-negative, got {r}"
                        )));
                    }
                }
                list.clone()
            }
        };

        let mut edges = Vec::with_capacity(pts.len());
        for pair in pts.windows(2) {
            edges.push(Edge::make_line(pair[0], pair[1])?);
        }
        if close {
            edges.push(Edge::make_line(pts[pts.len() - 1], pts[0])?);
        }
        let mut wire = Wire::make_wire(&edges)?;

        let corner_positions: &[Vector] = if close { &pts } else { &pts[1..pts.len() - 1] };
        for (&pos, &r) in corner_positions.iter().zip(radii.iter()) {
            if r <= 0.0 {
                continue;
            }
            let vertex = find_vertex_near(&wire, pos)?;
            wire = wire.fillet_2d(r, &[vertex])?;
        }
        Ok(wire)
    }
}

fn find_vertex_near(wire: &Wire, target: Vector) -> Result<Vertex> {
    let verts = wire.vertices()?;
    let mut best: Option<(f64, Vertex)> = None;
    for v in verts {
        let d = (v.to_vector() - target).length();
        if best.as_ref().is_none_or(|(bd, _)| d < *bd) {
            best = Some((d, v));
        }
    }
    match best {
        Some((d, v)) if d <= TOLERANCE * 100.0 => Ok(v),
        _ => Err(B123dError::invalid_geometry(format!(
            "FilletPolyline could not locate corner vertex near {target:?}"
        ))),
    }
}

impl BuilderObject<BuildLine> for FilletPolyline {
    type Built = Wire;
    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "FilletPolyline"
    }

    fn build_local(&self) -> Result<Wire> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// CenterArc
// ---------------------------------------------------------------------------

/// Line object: circular arc defined by a center point, radius, start angle,
/// and angular span (or intersection limit).
///
/// Mirrors upstream `build123d.objects_curve.CenterArc`.
#[derive(Clone, Debug)]
pub struct CenterArc {
    /// Arc center point.
    pub center: Vector,
    /// Positive arc radius.
    pub radius: f64,
    /// Start angle in degrees measured CCW from `+X`.
    pub start_angle: f64,
    /// Signed angular span in degrees (positive = CCW, negative = CW) or
    /// geometric [`CurveLimit`].
    pub arc_size: NumericOrLimit,
    /// Combination mode when added to [`BuildLine`].
    pub mode: Mode,
}

impl CenterArc {
    /// Create a [`CenterArc`] with an explicit signed angular span in degrees.
    pub fn new(center: impl VectorLike, radius: f64, start_angle: f64, arc_size: f64) -> Self {
        Self {
            center: center.to_vector(),
            radius,
            start_angle,
            arc_size: NumericOrLimit::Value(arc_size),
            mode: Mode::Add,
        }
    }

    /// Create a [`CenterArc`] trimmed to a geometric limit.
    pub fn with_limit(
        center: impl VectorLike,
        radius: f64,
        start_angle: f64,
        limit: impl Into<CurveLimit>,
    ) -> Self {
        Self {
            center: center.to_vector(),
            radius,
            start_angle,
            arc_size: NumericOrLimit::Limit(limit.into()),
            mode: Mode::Add,
        }
    }

    /// Override the combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the circular arc as an [`Edge`].
    pub fn build(&self) -> Result<Edge> {
        if !self.radius.is_finite() || self.radius <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "CenterArc radius must be finite and positive, got {}",
                self.radius
            )));
        }
        if !self.start_angle.is_finite() {
            return Err(B123dError::invalid_argument(
                "CenterArc start_angle must be finite",
            ));
        }

        match &self.arc_size {
            NumericOrLimit::Value(span) => {
                if !span.is_finite() || span.abs() <= 1e-12 {
                    return Err(B123dError::invalid_argument(format!(
                        "CenterArc arc_size must be finite and non-zero, got {span}"
                    )));
                }
                let plane = Plane::new(self.center, Some(Vector::X), Vector::Z)?;
                if span.abs() >= 360.0 - 1e-9 {
                    let edge =
                        Edge::make_circle(self.radius, plane, self.start_angle, self.start_angle)?;
                    return if *span < 0.0 {
                        edge.reversed_edge(false)
                    } else {
                        Ok(edge)
                    };
                }
                if *span > 0.0 {
                    Edge::make_circle(
                        self.radius,
                        plane,
                        self.start_angle,
                        self.start_angle + *span,
                    )
                } else {
                    let ccw = Edge::make_circle(
                        self.radius,
                        plane,
                        self.start_angle + *span,
                        self.start_angle,
                    )?;
                    ccw.reversed_edge(false)
                }
            }
            NumericOrLimit::Limit(limit) => {
                let x_dir = Vector::X.rotate(Axis::Z, self.start_angle).normalized();
                let plane = Plane::new(self.center, Some(x_dir), Vector::Z)?;
                let arc_ccw = Edge::make_circle(self.radius, plane, 0.0, 360.0)?;
                let arc_cw = arc_ccw.reversed_edge(true)?;
                shortest_trimmed_candidate(&[arc_ccw, arc_cw], limit)
            }
        }
    }
}

impl BuilderObject<BuildLine> for CenterArc {
    type Built = Edge;
    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "CenterArc"
    }

    fn build_local(&self) -> Result<Edge> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// ThreePointArc
// ---------------------------------------------------------------------------

/// Line object: circular arc passing through three points `(p1, p2, p3)`.
///
/// Mirrors upstream `build123d.objects_curve.ThreePointArc`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThreePointArc {
    /// Start point of the arc.
    pub p1: Vector,
    /// Interior point on the arc.
    pub p2: Vector,
    /// End point of the arc.
    pub p3: Vector,
    /// Combination mode when added to [`BuildLine`].
    pub mode: Mode,
}

impl ThreePointArc {
    /// Create a [`ThreePointArc`] passing through `p1`, `p2`, and `p3`.
    pub fn new(p1: impl VectorLike, p2: impl VectorLike, p3: impl VectorLike) -> Self {
        Self {
            p1: p1.to_vector(),
            p2: p2.to_vector(),
            p3: p3.to_vector(),
            mode: Mode::Add,
        }
    }

    /// Override the combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the arc as an [`Edge`].
    pub fn build(&self) -> Result<Edge> {
        Edge::make_three_point_arc(self.p1, self.p2, self.p3)
    }
}

impl BuilderObject<BuildLine> for ThreePointArc {
    type Built = Edge;
    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "ThreePointArc"
    }

    fn build_local(&self) -> Result<Edge> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// SagittaArc
// ---------------------------------------------------------------------------

/// Line object: circular arc defined by two endpoints and the sagitta (height
/// of the arc from the chord midpoint).
///
/// Mirrors upstream `build123d.objects_curve.SagittaArc`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SagittaArc {
    /// Start point of the arc.
    pub start: Vector,
    /// End point of the arc.
    pub end: Vector,
    /// Signed sagitta height from the chord midpoint (`> 0` bulges left/+90°).
    pub sagitta: f64,
    /// Combination mode when added to [`BuildLine`].
    pub mode: Mode,
}

impl SagittaArc {
    /// Create a [`SagittaArc`] from `start`, `end`, and `sagitta`.
    pub fn new(start: impl VectorLike, end: impl VectorLike, sagitta: f64) -> Self {
        Self {
            start: start.to_vector(),
            end: end.to_vector(),
            sagitta,
            mode: Mode::Add,
        }
    }

    /// Override the combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the arc as an [`Edge`].
    pub fn build(&self) -> Result<Edge> {
        if !self.sagitta.is_finite() || self.sagitta.abs() <= 1e-12 {
            return Err(B123dError::invalid_argument(format!(
                "SagittaArc sagitta must be finite and non-zero, got {}",
                self.sagitta
            )));
        }
        let chord = self.end - self.start;
        let chord_dir = chord.try_normalized().map_err(|_| {
            B123dError::invalid_geometry("SagittaArc start and end points must be distinct")
        })?;
        let mid = (self.start + self.end) * 0.5;
        let rot_angle = if self.sagitta > 0.0 { 90.0 } else { -90.0 };
        let sag_vec = chord_dir.rotate(Axis::Z, rot_angle) * self.sagitta.abs();
        let sag_point = mid + sag_vec;
        Edge::make_three_point_arc(self.start, sag_point, self.end)
    }
}

impl BuilderObject<BuildLine> for SagittaArc {
    type Built = Edge;
    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "SagittaArc"
    }

    fn build_local(&self) -> Result<Edge> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// RadiusArc
// ---------------------------------------------------------------------------

/// Line object: circular arc defined by two endpoints and a signed radius.
///
/// Mirrors upstream `build123d.objects_curve.RadiusArc`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadiusArc {
    /// Start point of the arc.
    pub start: Vector,
    /// End point of the arc.
    pub end: Vector,
    /// Signed arc radius (magnitude must be `>= half_chord`).
    pub radius: f64,
    /// When `true`, select the shorter arc; otherwise select the major arc.
    pub short_sagitta: bool,
    /// Combination mode when added to [`BuildLine`].
    pub mode: Mode,
}

impl RadiusArc {
    /// Create a [`RadiusArc`] from `start`, `end`, and `radius` (defaulting to
    /// `short_sagitta = true`).
    pub fn new(start: impl VectorLike, end: impl VectorLike, radius: f64) -> Self {
        Self {
            start: start.to_vector(),
            end: end.to_vector(),
            radius,
            short_sagitta: true,
            mode: Mode::Add,
        }
    }

    /// Select whether to return the short (`true`) or long (`false`) arc.
    #[inline]
    pub fn with_short_sagitta(mut self, short_sagitta: bool) -> Self {
        self.short_sagitta = short_sagitta;
        self
    }

    /// Override the combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the arc as an [`Edge`].
    pub fn build(&self) -> Result<Edge> {
        if !self.radius.is_finite() || self.radius.abs() <= 1e-12 {
            return Err(B123dError::invalid_argument(format!(
                "RadiusArc radius must be finite and non-zero, got {}",
                self.radius
            )));
        }
        let half_chord = (self.end - self.start).length() * 0.5;
        let disc = self.radius * self.radius - half_chord * half_chord;
        if disc < -1e-12 {
            return Err(B123dError::invalid_argument(
                "Arc radius is not large enough to reach the end point.",
            ));
        }
        let root = disc.max(0.0).sqrt();
        let sagitta = if self.short_sagitta {
            self.radius.abs() - root
        } else {
            -self.radius.abs() - root
        };
        let signed_sag = if self.radius > 0.0 { sagitta } else { -sagitta };
        SagittaArc::new(self.start, self.end, signed_sag).build()
    }
}

impl BuilderObject<BuildLine> for RadiusArc {
    type Built = Edge;
    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "RadiusArc"
    }

    fn build_local(&self) -> Result<Edge> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// TangentArc
// ---------------------------------------------------------------------------

/// Line object: circular arc defined by two endpoints and a tangent vector at
/// either the first or last point.
///
/// Mirrors upstream `build123d.objects_curve.TangentArc`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TangentArc {
    /// First endpoint.
    pub p1: Vector,
    /// Second endpoint.
    pub p2: Vector,
    /// Tangent direction vector constraining the arc.
    pub tangent: Vector,
    /// If `true`, apply `tangent` at `p1`; otherwise apply at `p2`.
    pub tangent_from_first: bool,
    /// Combination mode when added to [`BuildLine`].
    pub mode: Mode,
}

impl TangentArc {
    /// Create a [`TangentArc`] with `tangent` applied at `p1`.
    pub fn new(p1: impl VectorLike, p2: impl VectorLike, tangent: impl VectorLike) -> Self {
        Self {
            p1: p1.to_vector(),
            p2: p2.to_vector(),
            tangent: tangent.to_vector(),
            tangent_from_first: true,
            mode: Mode::Add,
        }
    }

    /// Choose whether `tangent` applies to `p1` (`true`) or `p2` (`false`).
    #[inline]
    pub fn with_tangent_from_first(mut self, tangent_from_first: bool) -> Self {
        self.tangent_from_first = tangent_from_first;
        self
    }

    /// Override the combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the tangent arc as an [`Edge`].
    pub fn build(&self) -> Result<Edge> {
        let tan = self.tangent.try_normalized().map_err(|_| {
            B123dError::invalid_argument("TangentArc tangent vector must be non-zero")
        })?;
        let (start, end) = if self.tangent_from_first {
            (self.p1, self.p2)
        } else {
            (self.p2, self.p1)
        };
        Edge::make_tangent_arc(start, tan, end)
    }
}

impl BuilderObject<BuildLine> for TangentArc {
    type Built = Edge;
    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "TangentArc"
    }

    fn build_local(&self) -> Result<Edge> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// JernArc
// ---------------------------------------------------------------------------

/// Line object: circular arc defined by a start point, initial tangent,
/// radius, and signed angular span (or intersection limit).
///
/// Mirrors upstream `build123d.objects_curve.JernArc`.
#[derive(Clone, Debug)]
pub struct JernArc {
    /// Start point of the arc.
    pub start: Vector,
    /// Tangent direction at `start`.
    pub tangent: Vector,
    /// Arc radius.
    pub radius: f64,
    /// Signed angular size in degrees or geometric [`CurveLimit`].
    pub arc_size: NumericOrLimit,
    /// Optional travel direction when `arc_size` is a [`CurveLimit`].
    pub angular_direction: Option<AngularDirection>,
    /// Combination mode when added to [`BuildLine`].
    pub mode: Mode,
}

impl JernArc {
    /// Create a [`JernArc`] with an explicit signed angular size in degrees.
    pub fn new(
        start: impl VectorLike,
        tangent: impl VectorLike,
        radius: f64,
        arc_size: f64,
    ) -> Self {
        Self {
            start: start.to_vector(),
            tangent: tangent.to_vector(),
            radius,
            arc_size: NumericOrLimit::Value(arc_size),
            angular_direction: None,
            mode: Mode::Add,
        }
    }

    /// Create a [`JernArc`] trimmed to a geometric limit.
    pub fn with_limit(
        start: impl VectorLike,
        tangent: impl VectorLike,
        radius: f64,
        limit: impl Into<CurveLimit>,
    ) -> Self {
        Self {
            start: start.to_vector(),
            tangent: tangent.to_vector(),
            radius,
            arc_size: NumericOrLimit::Limit(limit.into()),
            angular_direction: None,
            mode: Mode::Add,
        }
    }

    /// Restrict travel direction when trimming to a geometric limit.
    #[inline]
    pub fn with_angular_direction(mut self, dir: AngularDirection) -> Self {
        self.angular_direction = Some(dir);
        self
    }

    /// Override the combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the arc as an [`Edge`].
    pub fn build(&self) -> Result<Edge> {
        if !self.radius.is_finite() || self.radius.abs() <= 1e-12 {
            return Err(B123dError::invalid_argument(format!(
                "JernArc radius must be finite and non-zero, got {}",
                self.radius
            )));
        }
        let start_tangent = self
            .tangent
            .try_normalized()
            .map_err(|_| B123dError::invalid_argument("JernArc tangent vector must be non-zero"))?;
        let r_abs = self.radius.abs();

        let mut arc_normal = Vector::Z;
        if start_tangent.dot(arc_normal).abs() > TOLERANCE {
            arc_normal = start_tangent.cross(arc_normal);
            if arc_normal.length() <= TOLERANCE {
                arc_normal = start_tangent.cross(Vector::X);
            }
            arc_normal = arc_normal.normalized();
        }
        let rot_axis = Axis::new(self.start, arc_normal)?;

        match &self.arc_size {
            NumericOrLimit::Value(span) => {
                if self.angular_direction.is_some() {
                    return Err(B123dError::invalid_argument(
                        "JernArc angular_direction can only be used with an arc limit",
                    ));
                }
                if !span.is_finite() || span.abs() <= 1e-12 {
                    return Err(B123dError::invalid_argument(format!(
                        "JernArc arc_size must be finite and non-zero, got {span}"
                    )));
                }
                let dir_sign = 1.0_f64.copysign(*span);
                let center = self.start + start_tangent.rotate(rot_axis, dir_sign * 90.0) * r_abs;
                if span.abs() >= 360.0 - 1e-9 {
                    let plane = Plane::new(center, Some(self.start - center), arc_normal)?;
                    let mut circle = Edge::make_circle(r_abs, plane, 0.0, 360.0)?;
                    if circle
                        .tangent_at(0.0, PositionMode::Parameter)?
                        .dot(start_tangent)
                        < 0.0
                    {
                        circle = circle.reversed_edge(true)?;
                    }
                    Ok(circle)
                } else {
                    let end = center + (self.start - center).rotate(rot_axis, *span);
                    Edge::make_tangent_arc(self.start, start_tangent, end)
                }
            }
            NumericOrLimit::Limit(limit) => {
                let make_oriented_circle = |side_deg: f64| -> Result<Edge> {
                    let center = self.start + start_tangent.rotate(rot_axis, side_deg) * r_abs;
                    let plane = Plane::new(center, Some(self.start - center), arc_normal)?;
                    let mut circle = Edge::make_circle(r_abs, plane, 0.0, 360.0)?;
                    if circle
                        .tangent_at(0.0, PositionMode::Parameter)?
                        .dot(start_tangent)
                        < 0.0
                    {
                        circle = circle.reversed_edge(true)?;
                    }
                    Ok(circle)
                };

                let candidates = match self.angular_direction {
                    None => vec![make_oriented_circle(90.0)?, make_oriented_circle(-90.0)?],
                    Some(AngularDirection::CounterClockwise) => vec![make_oriented_circle(90.0)?],
                    Some(AngularDirection::Clockwise) => vec![make_oriented_circle(-90.0)?],
                };
                shortest_trimmed_candidate(&candidates, limit)
            }
        }
    }
}

impl BuilderObject<BuildLine> for JernArc {
    type Built = Edge;
    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "JernArc"
    }

    fn build_local(&self) -> Result<Edge> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// DoubleTangentArc
// ---------------------------------------------------------------------------

/// Line object: circular arc starting at `start` with initial `tangent` and
/// ending tangent to `other` (`Edge`, `Wire`, or `Curve`).
///
/// Mirrors upstream `build123d.objects_curve.DoubleTangentArc`, replacing
/// `scipy.optimize.minimize` with pure-Rust bracketed [`brent_root`] /
/// [`brent_min`] search.
#[derive(Clone, Debug)]
pub struct DoubleTangentArc {
    /// Start point of the arc.
    pub start: Vector,
    /// Tangent direction at `start`.
    pub tangent: Vector,
    /// Target 1D shape (`Edge`, `Wire`, or `Curve`) to be tangent to.
    pub other: Shape,
    /// Solution selection when multiple arcs exist (`Keep::Top` or `Keep::Bottom`).
    pub keep: Keep,
    /// Combination mode when added to [`BuildLine`].
    pub mode: Mode,
}

impl DoubleTangentArc {
    /// Create a [`DoubleTangentArc`] defaulting to `Keep::Top`.
    pub fn new(start: impl VectorLike, tangent: impl VectorLike, other: impl Into<Shape>) -> Self {
        Self {
            start: start.to_vector(),
            tangent: tangent.to_vector(),
            other: other.into(),
            keep: Keep::Top,
            mode: Mode::Add,
        }
    }

    /// Select which solution to keep (`Keep::Top` or `Keep::Bottom`).
    #[inline]
    pub fn with_keep(mut self, keep: Keep) -> Self {
        self.keep = keep;
        self
    }

    /// Override the combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Solve for and construct the double-tangent arc as an [`Edge`].
    pub fn build(&self) -> Result<Edge> {
        if !matches!(self.keep, Keep::Top | Keep::Bottom) {
            return Err(B123dError::invalid_argument(format!(
                "DoubleTangentArc only supports Keep::Top or Keep::Bottom, got {:?}",
                self.keep
            )));
        }
        let arc_tangent = self.tangent.try_normalized().map_err(|_| {
            B123dError::invalid_argument("DoubleTangentArc tangent must be non-zero")
        })?;
        let other_edges = self.other.edges();
        if other_edges.is_empty() {
            return Err(B123dError::invalid_argument(
                "DoubleTangentArc target shape has no edges",
            ));
        }

        let tan_line = Edge::make_line(self.start, self.start + arc_tangent)?;
        let edge_refs: Vec<&Shape> = other_edges.iter().map(|e| e.as_shape()).collect();
        let coplane = tan_line
            .common_plane(&edge_refs, TOLERANCE)?
            .ok_or_else(|| {
                B123dError::invalid_geometry("DoubleTangentArc only works on a single plane")
            })?;

        let z_dir = -coplane.z_dir;
        let rot_axis = Axis::new(Vector::ZERO, z_dir)?;
        let max_size = self
            .other
            .bounding_box()?
            .add_point(self.start)
            .diagonal()
            .max(1.0)
            * 10.0;

        let mut valid_centers: Vec<Vector> = Vec::new();
        for angle_deg in [90.0_f64, -90.0_f64] {
            let perp = arc_tangent.rotate(rot_axis, angle_deg).normalized();
            let signed_gap = |r: f64| -> f64 {
                let c = self.start + perp * r;
                self.other
                    .distance_to_point(c)
                    .map(|d| d - r)
                    .unwrap_or(f64::NAN)
            };

            let mut candidate_radii: Vec<f64> = Vec::new();
            let steps = 128usize;
            let mut prev_r = 0.0_f64;
            let mut prev_g = signed_gap(prev_r);
            let mut prev_abs = prev_g.abs();
            for i in 1..=steps {
                // Blend quadratic density so small and large radii are both covered.
                let t = (i as f64) / (steps as f64);
                let r = max_size * t * t;
                let g = signed_gap(r);
                if g.is_finite() && prev_g.is_finite() {
                    if prev_g * g <= 0.0 {
                        if let Ok(res) = brent_root(signed_gap, prev_r, r, TOLERANCE * 0.1, 80) {
                            candidate_radii.push(res.root);
                        }
                    } else if i >= 2 && prev_abs <= g.abs() {
                        let a = max_size * (((i - 2) as f64) / (steps as f64)).powi(2);
                        if let Ok(res) =
                            brent_min(|x| signed_gap(x).abs(), a, r, TOLERANCE * 0.1, 80)
                        {
                            if res.f_val <= TOLERANCE * 10.0 {
                                candidate_radii.push(res.x);
                            }
                        }
                    }
                }
                prev_r = r;
                prev_g = g;
                prev_abs = g.abs();
            }

            // Always try global bounded minimization as a fallback.
            if candidate_radii.is_empty() {
                if let Ok(res) =
                    brent_min(|x| signed_gap(x).abs(), 0.0, max_size, TOLERANCE * 0.1, 100)
                {
                    if res.f_val <= TOLERANCE * 10.0 {
                        candidate_radii.push(res.x);
                    }
                }
            }

            for r in candidate_radii {
                if !r.is_finite() || r <= TOLERANCE {
                    continue;
                }
                let center = self.start + perp * r;
                if valid_centers
                    .iter()
                    .any(|prev| (*prev - center).length() <= TOLERANCE * 10.0)
                {
                    continue;
                }
                let (dist, p_other, _) =
                    self.other.distance_to_point_with_closest_points(center)?;
                if (dist - r).abs() > TOLERANCE * 10.0 {
                    continue;
                }
                let touched = other_edges
                    .sort_by_distance(p_other, false)
                    .first()
                    .cloned()
                    .ok_or_else(|| {
                        B123dError::invalid_geometry("DoubleTangentArc could not find touched edge")
                    })?;
                let other_tan = tangent_at_point(&touched, p_other)?;
                let circle_tan = z_dir.cross(p_other - center);
                if other_tan.is_parallel(circle_tan, 0.5) {
                    valid_centers.push(center);
                }
            }
        }

        if valid_centers.is_empty() {
            return Err(B123dError::invalid_geometry("No double tangent arcs found"));
        }

        let chosen_center = match self.keep {
            Keep::Top => valid_centers[0],
            Keep::Bottom => valid_centers[valid_centers.len() - 1],
            _ => unreachable!(),
        };
        let (_, p_end, _) = self
            .other
            .distance_to_point_with_closest_points(chosen_center)?;
        Edge::make_tangent_arc(self.start, arc_tangent, p_end)
    }
}

fn tangent_at_point(edge: &Edge, pt: Vector) -> Result<Vector> {
    let (u0, u1) = edge.param_bounds()?;
    let span = u1 - u0;
    let u = edge.closest_param_to_point(pt)?;
    let frac = if span.abs() <= 1e-12 {
        0.0
    } else if edge.is_forward()? {
        ((u - u0) / span).clamp(0.0, 1.0)
    } else {
        ((u1 - u) / span).clamp(0.0, 1.0)
    };
    edge.tangent_at(frac, PositionMode::Parameter)
}

impl BuilderObject<BuildLine> for DoubleTangentArc {
    type Built = Edge;
    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "DoubleTangentArc"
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

    use b123d_core::enums::Select;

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
    fn line_and_polar_line_modes() {
        let line = LineObj::new((0.0, 0.0, 0.0), (3.0, 4.0, 0.0))
            .build()
            .unwrap();
        assert_close(line.length().unwrap(), 5.0, 1e-8, "line len");

        let p_diag = PolarLine::new((0.0, 0.0, 0.0), 10.0, 60.0).build().unwrap();
        assert_close(p_diag.length().unwrap(), 10.0, 1e-8, "polar diag");

        let p_horiz = PolarLine::new((0.0, 0.0, 0.0), 5.0, 60.0)
            .with_length_mode(LengthMode::Horizontal)
            .build()
            .unwrap();
        assert_close(p_horiz.end_point().unwrap().x, 5.0, 1e-7, "polar horiz x");
        assert_close(p_horiz.length().unwrap(), 10.0, 1e-7, "polar horiz len");

        let p_vert = PolarLine::new((0.0, 0.0, 0.0), 5.0, 30.0)
            .with_length_mode(LengthMode::Vertical)
            .build()
            .unwrap();
        assert_close(p_vert.end_point().unwrap().y, 5.0, 1e-7, "polar vert y");
        assert_close(p_vert.length().unwrap(), 10.0, 1e-7, "polar vert len");

        let p_lim = PolarLine::with_angle((2.0, 0.0, 0.0), Axis::Y, 135.0)
            .build()
            .unwrap();
        assert_vec_close(
            p_lim.end_point().unwrap(),
            Vector::new(0.0, 2.0, 0.0),
            1e-6,
            "polar limit axis",
        );
    }

    #[test]
    fn polyline_and_fillet_polyline() {
        let poly = Polyline::new([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)])
            .with_close(true)
            .build()
            .unwrap();
        assert!(poly.is_closed().unwrap());
        assert_close(
            poly.length().unwrap(),
            40.0,
            1e-6,
            "closed square perimeter",
        );

        let filleted =
            FilletPolyline::new([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)], 2.0)
                .with_close(true)
                .build()
                .unwrap();
        assert!(filleted.is_closed().unwrap());
        let expected_len = 4.0 * (10.0 - 4.0) + 2.0 * PI * 2.0;
        assert_close(
            filleted.length().unwrap(),
            expected_len,
            1e-4,
            "filleted square perimeter",
        );

        let mixed = FilletPolyline::new(
            [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (20.0, 10.0)],
            vec![0.0, 2.0],
        )
        .build()
        .unwrap();
        assert!(!mixed.is_closed().unwrap());
        let expected_mixed = 10.0 + (10.0 - 2.0) + (10.0 - 2.0) + PI * 1.0;
        assert_close(
            mixed.length().unwrap(),
            expected_mixed,
            1e-4,
            "mixed radius open polyline",
        );
    }

    #[test]
    fn circular_arcs_and_builder_integration() {
        let c_arc = CenterArc::new((0.0, 0.0), 5.0, 0.0, 90.0).build().unwrap();
        assert_close(c_arc.arc_radius().unwrap(), 5.0, 1e-7, "center arc radius");
        assert_close(c_arc.length().unwrap(), 2.5 * PI, 1e-6, "center arc len");

        let c_cw = CenterArc::new((0.0, 0.0), 5.0, 90.0, -90.0)
            .build()
            .unwrap();
        assert_vec_close(
            c_cw.start_point().unwrap(),
            Vector::new(0.0, 5.0, 0.0),
            1e-7,
            "cw arc start",
        );
        assert_vec_close(
            c_cw.end_point().unwrap(),
            Vector::new(5.0, 0.0, 0.0),
            1e-7,
            "cw arc end",
        );

        let r_arc = RadiusArc::new((0.0, 0.0), (10.0, 0.0), 5.0)
            .build()
            .unwrap();
        assert_close(r_arc.arc_radius().unwrap(), 5.0, 1e-6, "radius arc r");
        assert_close(r_arc.length().unwrap(), 5.0 * PI, 1e-5, "radius arc semi");

        let t3 = ThreePointArc::new((5.0, 0.0), (0.0, 5.0), (-5.0, 0.0))
            .build()
            .unwrap();
        assert_close(t3.arc_radius().unwrap(), 5.0, 1e-6, "3pt arc r");

        let sag = SagittaArc::new((0.0, 0.0), (10.0, 0.0), 5.0)
            .build()
            .unwrap();
        assert_close(sag.arc_radius().unwrap(), 5.0, 1e-6, "sagitta arc r");

        let tan = TangentArc::new((0.0, 0.0), (4.0, 4.0), (0.0, 1.0))
            .build()
            .unwrap();
        assert_close(tan.arc_radius().unwrap(), 4.0, 1e-6, "tangent arc r");

        let jern = JernArc::new((0.0, 0.0), (1.0, 0.0), 4.0, 90.0)
            .build()
            .unwrap();
        assert_close(jern.length().unwrap(), 2.0 * PI, 1e-6, "jern arc len");
        assert_vec_close(
            jern.end_point().unwrap(),
            Vector::new(4.0, 4.0, 0.0),
            1e-6,
            "jern arc end",
        );

        let mut bl = BuildLine::new();
        bl.add_object(&LineObj::new((0.0, 0.0), (4.0, 0.0)))
            .unwrap();
        bl.add_object(&JernArc::new((4.0, 0.0), (1.0, 0.0), 4.0, 90.0))
            .unwrap();
        assert_eq!(bl.edges(Select::All).unwrap().len(), 2);
    }

    #[test]
    fn double_tangent_arc_to_line() {
        let target = Edge::make_line((10.0, 0.0, 0.0), (10.0, 20.0, 0.0)).unwrap();
        let dta = DoubleTangentArc::new((0.0, 0.0), (0.0, 1.0), target)
            .build()
            .unwrap();
        assert_close(dta.arc_radius().unwrap(), 5.0, 1e-3, "dta radius");
        assert_vec_close(
            dta.end_point().unwrap(),
            Vector::new(10.0, 0.0, 0.0),
            1e-3,
            "dta end",
        );
    }
}
