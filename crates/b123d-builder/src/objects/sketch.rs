//! 2D parametric sketch objects for `b123d-builder`.
//!
//! Ports upstream `build123d/objects_sketch.py` (`Circle`, `Ellipse`, `Polygon`,
//! `Rectangle`, `RectangleRounded`, `RegularPolygon`, `SlotCurve`, `SlotArc`,
//! `SlotCenterPoint`, `SlotCenterToCenter`, `SlotOverall`, `Superellipse`,
//! `Text`, `Trapezoid`, and `Triangle`) together with a pure-Rust
//! law-of-sines/cosines triangle solver replacing Python's `trianglesolver`.
//!
//! Each object:
//! - Supports 2D [`Align`] alignment (`(Align, Align)`) and Z-axis `rotation`
//!   (in degrees), matching upstream `BaseSketchObject`.
//! - Exposes a direct Algebra-mode `build(&self) -> Result<Face>` (or
//!   `Result<Sketch>` for [`TextObj`]).
//! - Implements [`BuilderObject<B>`] for any [`Builder`] with
//!   `APPLIES_TO = SKETCH_APPLIES_TO` (accepted by both [`crate::BuildSketch`] and
//!   [`crate::BuildSheet`], where `BuildSheet` enforces `Mode::Subtract`-only).

use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::path::PathBuf;

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{Align, FontStyle, Kind, Mode, TextAlign};
use b123d_core::geometry::bbox::to_align_offset;
use b123d_core::geometry::{Axis, Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_text::{resolve_font as resolve_text_font, ResolvedFont, TextOptions};
use b123d_topology::one_d::Mixin1D;
use b123d_topology::shape_core::ShapeInput;
use b123d_topology::two_d::Mixin2D;
use b123d_topology::zero_d::topo_explore_common_vertex;
use b123d_topology::{Compound, Edge, Face, Shape, Sketch, Vertex, Wire};

use crate::common::builder::{Builder, BuilderObject};
use crate::common::types::{BuilderTag, SKETCH_APPLIES_TO};

/// Default spline approximation tolerance used by [`SuperellipseObj`].
const SUPERELLIPSE_SPLINE_TOL: f64 = 1e-6;

/// Apply 2D alignment (when provided) followed by Z-axis rotation in degrees,
/// mirroring upstream `BaseSketchObject.__init__`.
fn align_and_rotate_face(face: Face, align: Option<(Align, Align)>, rotation: f64) -> Result<Face> {
    let mut shape = face.into_shape();
    if let Some(a) = align {
        if a != (Align::None, Align::None) {
            let bb = shape.bounding_box()?;
            let offset = bb.to_align_offset((a.0, a.1, Align::None));
            if offset.length() > 0.0 {
                shape = shape.translated(offset)?;
            }
        }
    }
    if rotation.abs() > 0.0 {
        shape = shape.rotated(Axis::Z, rotation)?;
    }
    Face::try_from(shape)
}

/// Apply optional alignment offset to a [`Face`] when alignment is requested.
fn apply_align_to_face(face: Face, align: (Align, Align)) -> Result<Face> {
    align_and_rotate_face(face, Some(align), 0.0)
}

/// Ensure a planar face on XY has upward (`+Z`) normal.
fn ensure_upward_normal(face: Face) -> Result<Face> {
    if let Ok(n) = face.normal_at(0.5, 0.5) {
        if n.z < 0.0 {
            return face.reversed();
        }
    }
    Ok(face)
}

/// Build an exact analytic stadium / slot face centered at the origin along the
/// X axis with `center_separation` between semicircular end-arc centers and
/// overall `height` (end-arc diameter).
fn make_analytic_slot_face(center_separation: f64, height: f64) -> Result<Face> {
    if !center_separation.is_finite() || center_separation < 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "Requires center_separation >= 0. Got: {center_separation}"
        )));
    }
    if !height.is_finite() || height <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "Slot height must be finite and positive. Got: {height}"
        )));
    }

    let r = 0.5 * height;
    if center_separation <= TOLERANCE {
        return Face::make_circle(r, &Plane::xy());
    }

    let hx = 0.5 * center_separation;
    let right_plane = Plane::new(Vector::new(hx, 0.0, 0.0), Some(Vector::X), Vector::Z)?;
    let left_plane = Plane::new(Vector::new(-hx, 0.0, 0.0), Some(Vector::X), Vector::Z)?;

    let right_arc = Edge::make_circle(r, right_plane, -90.0, 90.0)?;
    let top_line = Edge::make_line((hx, r, 0.0), (-hx, r, 0.0))?;
    let left_arc = Edge::make_circle(r, left_plane, 90.0, 270.0)?;
    let bottom_line = Edge::make_line((-hx, -r, 0.0), (hx, -r, 0.0))?;

    let wire = Wire::make_wire(&[right_arc, top_line, left_arc, bottom_line])?;
    let face = Face::make_from_wire(&wire, true)?;
    ensure_upward_normal(face)
}

// ---------------------------------------------------------------------------
// CircleObj
// ---------------------------------------------------------------------------

/// Sketch object creating a circular disk or angular sector face.
///
/// Mirrors upstream `build123d.Circle`.
#[derive(Clone, Debug)]
pub struct CircleObj {
    /// Circle radius (must be finite and positive).
    pub radius: f64,
    /// Angular size of the sector in degrees (`360.0` for a full circle).
    pub arc_size: f64,
    /// Rotation angle in degrees about `+Z`.
    pub rotation: f64,
    /// 2D bounding-box alignment `(x, y)`.
    pub align: (Align, Align),
    /// Default combination mode.
    pub mode: Mode,
}

impl CircleObj {
    /// Create a full circle centered at the origin with `radius`.
    pub fn new(radius: f64) -> Self {
        Self {
            radius,
            arc_size: 360.0,
            rotation: 0.0,
            align: (Align::Center, Align::Center),
            mode: Mode::Add,
        }
    }

    /// Set the angular size of the circular sector in degrees.
    #[inline]
    pub fn with_arc_size(mut self, arc_size: f64) -> Self {
        self.arc_size = arc_size;
        self
    }

    /// Set Z-axis rotation angle in degrees.
    #[inline]
    pub fn with_rotation(mut self, rotation: f64) -> Self {
        self.rotation = rotation;
        self
    }

    /// Set 2D bounding-box alignment.
    #[inline]
    pub fn with_align(mut self, align: (Align, Align)) -> Self {
        self.align = align;
        self
    }

    /// Set default combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the circle/sector [`Face`] in local coordinates (Algebra mode).
    pub fn build(&self) -> Result<Face> {
        if !self.radius.is_finite() || self.radius <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "Circle radius must be finite and positive, got {}",
                self.radius
            )));
        }
        if !self.arc_size.is_finite() || self.arc_size.abs() <= TOLERANCE {
            return Err(B123dError::invalid_argument(format!(
                "Circle arc_size must be finite and non-zero, got {}",
                self.arc_size
            )));
        }

        let face = if (self.arc_size.abs() - 360.0).abs() <= 1e-9 {
            Face::make_circle(self.radius, &Plane::xy())?
        } else {
            let (start_deg, end_deg) = if self.arc_size > 0.0 {
                (0.0, self.arc_size.min(360.0))
            } else {
                (self.arc_size.max(-360.0), 0.0)
            };
            let start_rad = start_deg.to_radians();
            let end_rad = end_deg.to_radians();
            let p_start = Vector::new(
                self.radius * start_rad.cos(),
                self.radius * start_rad.sin(),
                0.0,
            );
            let p_end = Vector::new(
                self.radius * end_rad.cos(),
                self.radius * end_rad.sin(),
                0.0,
            );
            let origin = Vector::ZERO;
            let e1 = Edge::make_line(origin, p_start)?;
            let arc = Edge::make_circle(self.radius, Plane::xy(), start_deg, end_deg)?;
            let e2 = Edge::make_line(p_end, origin)?;
            let wire = Wire::make_wire(&[e1, arc, e2])?;
            ensure_upward_normal(Face::make_from_wire(&wire, true)?)?
        };

        align_and_rotate_face(face, Some(self.align), self.rotation)
    }
}

impl<B: Builder> BuilderObject<B> for CircleObj {
    type Built = Face;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Circle"
    }

    fn build_local(&self) -> Result<Face> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// EllipseObj
// ---------------------------------------------------------------------------

/// Sketch object creating an elliptical face defined by X and Y semi-axes.
///
/// Mirrors upstream `build123d.Ellipse`.
#[derive(Clone, Debug)]
pub struct EllipseObj {
    /// Semi-axis length along local X.
    pub x_radius: f64,
    /// Semi-axis length along local Y.
    pub y_radius: f64,
    /// Rotation angle in degrees about `+Z`.
    pub rotation: f64,
    /// 2D bounding-box alignment `(x, y)`.
    pub align: (Align, Align),
    /// Default combination mode.
    pub mode: Mode,
}

impl EllipseObj {
    /// Create an ellipse centered at the origin with radii `(x_radius, y_radius)`.
    pub fn new(x_radius: f64, y_radius: f64) -> Self {
        Self {
            x_radius,
            y_radius,
            rotation: 0.0,
            align: (Align::Center, Align::Center),
            mode: Mode::Add,
        }
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: f64) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_align(mut self, align: (Align, Align)) -> Self {
        self.align = align;
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the ellipse [`Face`] in local coordinates (Algebra mode).
    pub fn build(&self) -> Result<Face> {
        let face = Face::make_ellipse(self.x_radius, self.y_radius, &Plane::xy())?;
        align_and_rotate_face(face, Some(self.align), self.rotation)
    }
}

impl<B: Builder> BuilderObject<B> for EllipseObj {
    type Built = Face;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Ellipse"
    }

    fn build_local(&self) -> Result<Face> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// PolygonObj
// ---------------------------------------------------------------------------

/// Sketch object creating a polygonal face from an ordered sequence of points.
///
/// Mirrors upstream `build123d.Polygon`.
#[derive(Clone, Debug)]
pub struct PolygonObj {
    /// Ordered polygon vertices.
    pub pts: Vec<Vector>,
    /// Rotation angle in degrees about `+Z`.
    pub rotation: f64,
    /// 2D bounding-box alignment `(x, y)` (defaults to `(Align::None, Align::None)`).
    pub align: (Align, Align),
    /// Default combination mode.
    pub mode: Mode,
}

impl PolygonObj {
    /// Create a polygon from any sequence of [`VectorLike`] points.
    pub fn new<I, P>(pts: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: VectorLike,
    {
        Self {
            pts: pts.into_iter().map(|p| p.to_vector()).collect(),
            rotation: 0.0,
            align: (Align::None, Align::None),
            mode: Mode::Add,
        }
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: f64) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_align(mut self, align: (Align, Align)) -> Self {
        self.align = align;
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the polygon [`Face`] in local coordinates (Algebra mode).
    pub fn build(&self) -> Result<Face> {
        let wire = Wire::make_polygon(&self.pts, true)?;
        let face = Face::make_from_wire(&wire, true)?;
        align_and_rotate_face(face, Some(self.align), self.rotation)
    }
}

impl<B: Builder> BuilderObject<B> for PolygonObj {
    type Built = Face;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Polygon"
    }

    fn build_local(&self) -> Result<Face> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// RectangleObj
// ---------------------------------------------------------------------------

/// Sketch object creating a rectangle defined by `width` (X) and `height` (Y).
///
/// Mirrors upstream `build123d.Rectangle`.
#[derive(Clone, Debug)]
pub struct RectangleObj {
    /// Size along the X axis.
    pub width: f64,
    /// Size along the Y axis.
    pub height: f64,
    /// Rotation angle in degrees about `+Z`.
    pub rotation: f64,
    /// 2D bounding-box alignment `(x, y)`.
    pub align: (Align, Align),
    /// Default combination mode.
    pub mode: Mode,
}

impl RectangleObj {
    /// Create a rectangle centered at the origin with `width × height`.
    pub fn new(width: f64, height: f64) -> Self {
        Self {
            width,
            height,
            rotation: 0.0,
            align: (Align::Center, Align::Center),
            mode: Mode::Add,
        }
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: f64) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_align(mut self, align: (Align, Align)) -> Self {
        self.align = align;
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the rectangle [`Face`] in local coordinates (Algebra mode).
    pub fn build(&self) -> Result<Face> {
        let face = Face::make_rect(self.width, self.height, &Plane::xy())?;
        align_and_rotate_face(face, Some(self.align), self.rotation)
    }
}

impl<B: Builder> BuilderObject<B> for RectangleObj {
    type Built = Face;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Rectangle"
    }

    fn build_local(&self) -> Result<Face> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// RectangleRoundedObj
// ---------------------------------------------------------------------------

/// Sketch object creating a rectangle with filleted corners.
///
/// Mirrors upstream `build123d.RectangleRounded`.
#[derive(Clone, Debug)]
pub struct RectangleRoundedObj {
    /// Rectangle width (X).
    pub width: f64,
    /// Rectangle height (Y).
    pub height: f64,
    /// Corner fillet radius (must satisfy `width > 2*radius` and `height > 2*radius`).
    pub radius: f64,
    /// Rotation angle in degrees about `+Z`.
    pub rotation: f64,
    /// 2D bounding-box alignment `(x, y)`.
    pub align: (Align, Align),
    /// Default combination mode.
    pub mode: Mode,
}

impl RectangleRoundedObj {
    /// Create a rounded rectangle with `width`, `height`, and corner `radius`.
    pub fn new(width: f64, height: f64, radius: f64) -> Self {
        Self {
            width,
            height,
            radius,
            rotation: 0.0,
            align: (Align::Center, Align::Center),
            mode: Mode::Add,
        }
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: f64) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_align(mut self, align: (Align, Align)) -> Self {
        self.align = align;
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the rounded-rectangle [`Face`] in local coordinates (Algebra mode).
    pub fn build(&self) -> Result<Face> {
        if !self.width.is_finite() || !self.height.is_finite() || !self.radius.is_finite() {
            return Err(B123dError::invalid_argument(
                "RectangleRounded dimensions must be finite",
            ));
        }
        if self.radius < 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "RectangleRounded radius must be non-negative, got {}",
                self.radius
            )));
        }
        if self.width <= 2.0 * self.radius || self.height <= 2.0 * self.radius {
            return Err(B123dError::invalid_argument(
                "width and height must be > 2*radius",
            ));
        }
        let wire = Wire::make_rect_rounded(self.width, self.height, self.radius, Plane::xy())?;
        let face = ensure_upward_normal(Face::make_from_wire(&wire, true)?)?;
        align_and_rotate_face(face, Some(self.align), self.rotation)
    }
}

impl<B: Builder> BuilderObject<B> for RectangleRoundedObj {
    type Built = Face;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "RectangleRounded"
    }

    fn build_local(&self) -> Result<Face> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// RegularPolygonObj
// ---------------------------------------------------------------------------

/// Sketch object creating a regular polygon defined by construction radius and
/// side count.
///
/// Mirrors upstream `build123d.RegularPolygon`.
#[derive(Clone, Debug)]
pub struct RegularPolygonObj {
    /// Construction radius (circumradius if `major_radius` is `true`, else apothem).
    pub radius: f64,
    /// Number of sides (must be `>= 3`).
    pub side_count: usize,
    /// If `true`, `radius` is the circumscribed (major) radius; otherwise the
    /// inscribed (minor) radius / apothem.
    pub major_radius: bool,
    /// Rotation angle in degrees about `+Z`.
    pub rotation: f64,
    /// 2D bounding-box alignment `(x, y)`.
    pub align: (Align, Align),
    /// Default combination mode.
    pub mode: Mode,
}

impl RegularPolygonObj {
    /// Create a regular polygon with circumscribed `radius` and `side_count`.
    pub fn new(radius: f64, side_count: usize) -> Self {
        Self {
            radius,
            side_count,
            major_radius: true,
            rotation: 0.0,
            align: (Align::Center, Align::Center),
            mode: Mode::Add,
        }
    }

    #[inline]
    pub fn with_major_radius(mut self, major_radius: bool) -> Self {
        self.major_radius = major_radius;
        self
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: f64) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_align(mut self, align: (Align, Align)) -> Self {
        self.align = align;
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Major (circumscribed) radius.
    pub fn circumradius(&self) -> f64 {
        if self.major_radius {
            self.radius
        } else {
            self.radius / (PI / self.side_count as f64).cos()
        }
    }

    /// Minor (inscribed) radius / apothem.
    pub fn apothem(&self) -> f64 {
        self.circumradius() * (PI / self.side_count as f64).cos()
    }

    /// Construct the regular polygon [`Face`] in local coordinates (Algebra mode).
    pub fn build(&self) -> Result<Face> {
        if self.side_count < 3 {
            return Err(B123dError::invalid_argument(format!(
                "RegularPolygon must have at least three sides, not {}",
                self.side_count
            )));
        }
        if !self.radius.is_finite() || self.radius <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "RegularPolygon radius must be finite and positive, got {}",
                self.radius
            )));
        }

        let rad = self.circumradius();
        let rot_rad = self.rotation.to_radians();
        let mut pts = Vec::with_capacity(self.side_count + 1);
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;

        for i in 0..self.side_count {
            let theta = (i as f64) * TAU / (self.side_count as f64) + rot_rad;
            let p = Vector::new(rad * theta.cos(), rad * theta.sin(), 0.0);
            min_x = min_x.min(p.x);
            max_x = max_x.max(p.x);
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
            pts.push(p);
        }

        let offset = to_align_offset(
            (min_x, min_y, 0.0),
            (max_x, max_y, 0.0),
            (self.align.0, self.align.1, Align::None),
            Some(Vector::ZERO),
        );
        for p in &mut pts {
            *p += offset;
        }
        pts.push(pts[0]);

        let wire = Wire::make_polygon(&pts, true)?;
        ensure_upward_normal(Face::make_from_wire(&wire, true)?)
    }
}

impl<B: Builder> BuilderObject<B> for RegularPolygonObj {
    type Built = Face;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "RegularPolygon"
    }

    fn build_local(&self) -> Result<Face> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// SlotCurveObj & SlotArcObj (deprecated)
// ---------------------------------------------------------------------------

/// Sketch object creating a slot defined by its centerline curve and width/height.
///
/// Mirrors upstream `build123d.SlotCurve`.
#[derive(Clone, Debug)]
pub struct SlotCurveObj {
    /// Centerline [`Wire`] (may be a single arc, line, spline, or polyline).
    pub curve: Wire,
    /// Diameter of the slot end arcs.
    pub height: f64,
    /// Rotation angle in degrees about `+Z`.
    pub rotation: f64,
    /// Default combination mode.
    pub mode: Mode,
}

impl SlotCurveObj {
    /// Create a slot along `curve` with end-arc diameter `height`.
    pub fn new(curve: Wire, height: f64) -> Self {
        Self {
            curve,
            height,
            rotation: 0.0,
            mode: Mode::Add,
        }
    }

    /// Create a slot along a single [`Edge`] with end-arc diameter `height`.
    pub fn from_edge(edge: &Edge, height: f64) -> Result<Self> {
        let wire = Wire::make_wire(std::slice::from_ref(edge))?;
        Ok(Self::new(wire, height))
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: f64) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the slot [`Face`] in local coordinates (Algebra mode).
    pub fn build(&self) -> Result<Face> {
        if !self.height.is_finite() || self.height <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "SlotCurve height must be finite and positive, got {}",
                self.height
            )));
        }

        let edges = self.curve.edges()?;
        let face = if edges.len() == 1 && edges[0].geom_type()? == b123d_core::enums::GeomType::Line
        {
            let p0 = edges[0].position_at(0.0, b123d_core::enums::PositionMode::Parameter)?;
            let p1 = edges[0].position_at(1.0, b123d_core::enums::PositionMode::Parameter)?;
            let mid = (p0 + p1) * 0.5;
            let delta = p1 - p0;
            let base = make_analytic_slot_face(delta.length(), self.height)?;
            let ang = delta.y.atan2(delta.x).to_degrees();
            let mut s = base.into_shape();
            if ang.abs() > 0.0 {
                s = s.rotated(Axis::Z, ang)?;
            }
            if mid.length() > 0.0 {
                s = s.translated(mid)?;
            }
            Face::try_from(s)?
        } else {
            let offset_wire = self.curve.offset_2d(self.height * 0.5, Kind::Arc, true)?;
            ensure_upward_normal(Face::make_from_wire(&offset_wire, true)?)?
        };
        align_and_rotate_face(face, None, self.rotation)
    }
}

impl<B: Builder> BuilderObject<B> for SlotCurveObj {
    type Built = Face;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "SlotCurve"
    }

    fn build_local(&self) -> Result<Face> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

/// Deprecated alias wrapper for [`SlotCurveObj`], mirroring upstream `SlotArc`.
#[deprecated(note = "SlotArcObj is deprecated; use SlotCurveObj instead.")]
#[derive(Clone, Debug)]
pub struct SlotArcObj {
    /// Centerline [`Wire`].
    pub arc: Wire,
    /// Diameter of the slot end arcs.
    pub height: f64,
    /// Rotation angle in degrees about `+Z`.
    pub rotation: f64,
    /// Default combination mode.
    pub mode: Mode,
}

#[allow(deprecated)]
impl SlotArcObj {
    /// Create a deprecated `SlotArcObj` from a centerline [`Wire`].
    pub fn new(arc: Wire, height: f64) -> Self {
        Self {
            arc,
            height,
            rotation: 0.0,
            mode: Mode::Add,
        }
    }

    /// Create a deprecated `SlotArcObj` from a single [`Edge`].
    pub fn from_edge(edge: &Edge, height: f64) -> Result<Self> {
        let wire = Wire::make_wire(std::slice::from_ref(edge))?;
        Ok(Self::new(wire, height))
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: f64) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Delegate to [`SlotCurveObj::build`].
    pub fn build(&self) -> Result<Face> {
        SlotCurveObj {
            curve: self.arc.clone(),
            height: self.height,
            rotation: self.rotation,
            mode: self.mode,
        }
        .build()
    }
}

#[allow(deprecated)]
impl<B: Builder> BuilderObject<B> for SlotArcObj {
    type Built = Face;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "SlotArc"
    }

    fn build_local(&self) -> Result<Face> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// SlotCenterPointObj
// ---------------------------------------------------------------------------

/// Sketch object creating a slot defined by its center and one end-arc center.
///
/// Mirrors upstream `build123d.SlotCenterPoint`.
#[derive(Clone, Debug)]
pub struct SlotCenterPointObj {
    /// Center of the slot.
    pub center: Vector,
    /// Center of one semicircular end arc.
    pub point: Vector,
    /// Diameter of the end arcs.
    pub height: f64,
    /// Additional rotation angle in degrees about `+Z`.
    pub rotation: f64,
    /// Default combination mode.
    pub mode: Mode,
}

impl SlotCenterPointObj {
    /// Create a symmetric slot centered at `center` reaching `point`.
    pub fn new(center: impl VectorLike, point: impl VectorLike, height: f64) -> Self {
        Self {
            center: center.to_vector(),
            point: point.to_vector(),
            height,
            rotation: 0.0,
            mode: Mode::Add,
        }
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: f64) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the slot [`Face`] in local coordinates (Algebra mode).
    pub fn build(&self) -> Result<Face> {
        let half_line = self.point - self.center;
        let half_len = half_line.length();
        if !half_len.is_finite() || half_len <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "Distance between center and point must be greater than 0. Got: {half_len}"
            )));
        }

        let base_face = make_analytic_slot_face(2.0 * half_len, self.height)?;
        let angle_deg = half_line.y.atan2(half_line.x).to_degrees();
        let mut shape = base_face.into_shape();
        if angle_deg.abs() > 0.0 {
            shape = shape.rotated(Axis::Z, angle_deg)?;
        }
        if self.center.length() > 0.0 {
            shape = shape.translated(self.center)?;
        }
        if self.rotation.abs() > 0.0 {
            shape = shape.rotated(Axis::Z, self.rotation)?;
        }
        Face::try_from(shape)
    }
}

impl<B: Builder> BuilderObject<B> for SlotCenterPointObj {
    type Built = Face;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "SlotCenterPoint"
    }

    fn build_local(&self) -> Result<Face> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// SlotCenterToCenterObj
// ---------------------------------------------------------------------------

/// Sketch object creating a slot defined by the distance between end-arc centers.
///
/// Mirrors upstream `build123d.SlotCenterToCenter`.
#[derive(Clone, Debug)]
pub struct SlotCenterToCenterObj {
    /// Distance between the two semicircular arc centers (`>= 0.0`).
    pub center_separation: f64,
    /// Diameter of the end arcs.
    pub height: f64,
    /// Rotation angle in degrees about `+Z`.
    pub rotation: f64,
    /// Default combination mode.
    pub mode: Mode,
}

impl SlotCenterToCenterObj {
    /// Create a horizontal slot with `center_separation` and `height`.
    pub fn new(center_separation: f64, height: f64) -> Self {
        Self {
            center_separation,
            height,
            rotation: 0.0,
            mode: Mode::Add,
        }
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: f64) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the slot [`Face`] in local coordinates (Algebra mode).
    pub fn build(&self) -> Result<Face> {
        let face = make_analytic_slot_face(self.center_separation, self.height)?;
        align_and_rotate_face(face, None, self.rotation)
    }
}

impl<B: Builder> BuilderObject<B> for SlotCenterToCenterObj {
    type Built = Face;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "SlotCenterToCenter"
    }

    fn build_local(&self) -> Result<Face> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// SlotOverallObj
// ---------------------------------------------------------------------------

/// Sketch object creating a slot defined by overall width and height.
///
/// Mirrors upstream `build123d.SlotOverall`.
#[derive(Clone, Debug)]
pub struct SlotOverallObj {
    /// Overall slot width (`>= height`).
    pub width: f64,
    /// Overall slot height (diameter of end arcs).
    pub height: f64,
    /// Rotation angle in degrees about `+Z`.
    pub rotation: f64,
    /// 2D bounding-box alignment `(x, y)`.
    pub align: (Align, Align),
    /// Default combination mode.
    pub mode: Mode,
}

impl SlotOverallObj {
    /// Create a horizontal slot with overall `width` and `height`.
    pub fn new(width: f64, height: f64) -> Self {
        Self {
            width,
            height,
            rotation: 0.0,
            align: (Align::Center, Align::Center),
            mode: Mode::Add,
        }
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: f64) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_align(mut self, align: (Align, Align)) -> Self {
        self.align = align;
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the slot [`Face`] in local coordinates (Algebra mode).
    pub fn build(&self) -> Result<Face> {
        if !self.width.is_finite() || !self.height.is_finite() || self.height <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "SlotOverall requires finite width and positive height. Got: width={}, height={}",
                self.width, self.height
            )));
        }
        if self.width < self.height {
            return Err(B123dError::invalid_argument(format!(
                "Slot requires that width >= height. Got: width={}, height={}",
                self.width, self.height
            )));
        }

        let face = make_analytic_slot_face(self.width - self.height, self.height)?;
        align_and_rotate_face(face, Some(self.align), self.rotation)
    }
}

impl<B: Builder> BuilderObject<B> for SlotOverallObj {
    type Built = Face;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "SlotOverall"
    }

    fn build_local(&self) -> Result<Face> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// SuperellipseObj
// ---------------------------------------------------------------------------

/// Sketch object creating a superellipse ("squircle") defined by `width`,
/// `height`, and exponent `order`.
///
/// Mirrors upstream `build123d.Superellipse`.
#[derive(Clone, Debug)]
pub struct SuperellipseObj {
    /// Total width along X.
    pub width: f64,
    /// Total height along Y.
    pub height: f64,
    /// Superellipse order (`> 0.0`; `1.0` = rhombus, `2.0` = ellipse, `4.0` = squircle).
    pub order: f64,
    /// Number of samples per quadrant (ignored when `order == 1.0` or `2.0`).
    pub point_count: usize,
    /// Rotation angle in degrees about `+Z`.
    pub rotation: f64,
    /// 2D bounding-box alignment `(x, y)`.
    pub align: (Align, Align),
    /// Default combination mode.
    pub mode: Mode,
}

impl SuperellipseObj {
    /// Create a superellipse with default `order = 4.0` and `point_count = 16`.
    pub fn new(width: f64, height: f64) -> Self {
        Self {
            width,
            height,
            order: 4.0,
            point_count: 16,
            rotation: 0.0,
            align: (Align::Center, Align::Center),
            mode: Mode::Add,
        }
    }

    #[inline]
    pub fn with_order(mut self, order: f64) -> Self {
        self.order = order;
        self
    }

    #[inline]
    pub fn with_point_count(mut self, point_count: usize) -> Self {
        self.point_count = point_count;
        self
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: f64) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_align(mut self, align: (Align, Align)) -> Self {
        self.align = align;
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the superellipse [`Face`] in local coordinates (Algebra mode).
    pub fn build(&self) -> Result<Face> {
        if !self.order.is_finite() || self.order <= 0.0 {
            return Err(B123dError::invalid_argument(
                "Order must be greater than zero.",
            ));
        }
        if !self.width.is_finite()
            || self.width <= 0.0
            || !self.height.is_finite()
            || self.height <= 0.0
        {
            return Err(B123dError::invalid_argument(
                "Superellipse width and height must be finite and positive",
            ));
        }

        let hw = 0.5 * self.width;
        let hh = 0.5 * self.height;

        let top_right = if (self.order - 1.0).abs() <= 1e-12 {
            Edge::make_line((hw, 0.0, 0.0), (0.0, hh, 0.0))?
        } else if (self.order - 2.0).abs() <= 1e-12 {
            Edge::make_ellipse(hw, hh, Plane::xy(), 0.0, 90.0)?
        } else {
            let n = self.point_count.max(4);
            let exp = 2.0 / self.order;
            let mut pts = Vec::with_capacity(n);
            pts.push(Vector::new(hw, 0.0, 0.0));
            for i in 1..(n - 1) {
                let t = (i as f64) * FRAC_PI_2 / (n as f64);
                let ct = t.cos();
                let st = t.sin();
                let x = ct.abs().powf(exp) * hw * ct.signum();
                let y = st.abs().powf(exp) * hh * st.signum();
                pts.push(Vector::new(x, y, 0.0));
            }
            pts.push(Vector::new(0.0, hh, 0.0));
            Edge::make_spline(&pts, SUPERELLIPSE_SPLINE_TOL, false)?
        };

        let top_left =
            Edge::try_from(top_right.as_shape().mirrored(Some(Plane::yz()))?)?.reversed()?;
        let bottom_left =
            Edge::try_from(top_left.as_shape().mirrored(Some(Plane::xz()))?)?.reversed()?;
        let bottom_right =
            Edge::try_from(top_right.as_shape().mirrored(Some(Plane::xz()))?)?.reversed()?;

        let wire = Wire::make_wire(&[top_right, top_left, bottom_left, bottom_right])?;
        let face = ensure_upward_normal(Face::make_from_wire(&wire, true)?)?;
        align_and_rotate_face(face, Some(self.align), self.rotation)
    }
}

impl<B: Builder> BuilderObject<B> for SuperellipseObj {
    type Built = Face;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Superellipse"
    }

    fn build_local(&self) -> Result<Face> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// TextObj (powered by `b123d-text` via `Compound::make_text`)
// ---------------------------------------------------------------------------

/// Sketch object rendering 2D typography via `b123d-text`.
///
/// Mirrors upstream `build123d.Text`.
#[derive(Clone, Debug)]
pub struct TextObj {
    /// Text string to render.
    pub txt: String,
    /// Font EM height in model units.
    pub font_size: f64,
    /// Requested font family/face name or alias (default `"Arial"`).
    pub font: String,
    /// Optional explicit font file path (`.ttf`, `.otf`, `.ttc`).
    pub font_path: Option<PathBuf>,
    /// Font style (`Regular`, `Bold`, `Italic`, `BoldItalic`).
    pub font_style: FontStyle,
    /// `(horizontal, vertical)` alignment within the text bounding box.
    pub text_align: (TextAlign, TextAlign),
    /// Optional `(x, y)` bounding-box alignment.
    pub align: Option<(Align, Align)>,
    /// Optional path (`Edge` or `Wire`) for text to follow.
    pub path: Option<Shape>,
    /// Relative position along `path` in `[0.0, 1.0]`.
    pub position_on_path: f64,
    /// Stroke outline width for single-stroke fonts (`None` defaults to `0.04 * font_size`).
    pub single_line_width: Option<f64>,
    /// Rotation angle in degrees about `+Z`.
    pub rotation: f64,
    /// Default combination mode.
    pub mode: Mode,
}

impl TextObj {
    /// Create a text sketch object with upstream defaults.
    pub fn new(txt: impl Into<String>, font_size: f64) -> Self {
        Self {
            txt: txt.into(),
            font_size,
            font: "Arial".to_owned(),
            font_path: None,
            font_style: FontStyle::Regular,
            text_align: (TextAlign::Center, TextAlign::Center),
            align: None,
            path: None,
            position_on_path: 0.0,
            single_line_width: None,
            rotation: 0.0,
            mode: Mode::Add,
        }
    }

    #[inline]
    pub fn with_font(mut self, font: impl Into<String>) -> Self {
        self.font = font.into();
        self
    }

    #[inline]
    pub fn with_font_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.font_path = Some(path.into());
        self
    }

    #[inline]
    pub fn with_font_style(mut self, style: FontStyle) -> Self {
        self.font_style = style;
        self
    }

    #[inline]
    pub fn with_text_align(mut self, horizontal: TextAlign, vertical: TextAlign) -> Self {
        self.text_align = (horizontal, vertical);
        self
    }

    #[inline]
    pub fn with_align(mut self, align: (Align, Align)) -> Self {
        self.align = Some(align);
        self
    }

    #[inline]
    pub fn with_path(mut self, path: impl ShapeInput, position_on_path: f64) -> Self {
        self.path = Some(path.as_shape().clone());
        self.position_on_path = position_on_path;
        self
    }

    #[inline]
    pub fn with_single_line_width(mut self, width: f64) -> Self {
        self.single_line_width = Some(width);
        self
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: f64) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Resolve the font using `b123d-text` (matching upstream `Compound.resolve_font`).
    pub fn resolve_font(&self) -> Result<ResolvedFont> {
        resolve_text_font(&self.font, self.font_path.as_deref(), self.font_style)
    }

    /// Build the [`TextOptions`] passed into `b123d-text` / `Compound::make_text`.
    pub fn to_text_options(&self) -> Result<TextOptions> {
        if !self.font_size.is_finite() || self.font_size <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "font_size ({}) must be greater than 0",
                self.font_size
            )));
        }
        let slw = match self.single_line_width {
            None => 0.04 * self.font_size,
            Some(w) if !w.is_finite() || w <= 0.0 => {
                return Err(B123dError::invalid_argument(format!(
                    "single_line_width ({w}) must be greater than 0"
                )));
            }
            Some(w) => w,
        };
        let mut opts = TextOptions::new(self.font_size)
            .with_font(&self.font)
            .with_font_style(self.font_style)
            .with_text_align(self.text_align.0, self.text_align.1)
            .with_single_line_width(slw)
            .with_position_on_path(self.position_on_path);
        if let Some(ref p) = self.font_path {
            opts = opts.with_font_path(p);
        }
        if let Some((ax, ay)) = self.align {
            opts = opts.with_align(Some(ax), Some(ay));
        }
        Ok(opts)
    }

    /// Render the text into a [`Sketch`] in local coordinates (Algebra mode).
    pub fn build(&self) -> Result<Sketch> {
        let opts = self.to_text_options()?;
        let comp = match self.path {
            Some(ref path) => Compound::make_text_on_path(&self.txt, &opts, path)?,
            None => Compound::make_text(&self.txt, &opts)?,
        };
        let mut shape = comp.into_shape();
        if self.rotation.abs() > 0.0 {
            shape = shape.rotated(Axis::Z, self.rotation)?;
        }
        let faces = shape.faces();
        Sketch::from_shapes(faces.into_vec())
    }
}

impl<B: Builder> BuilderObject<B> for TextObj {
    type Built = Sketch;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Text"
    }

    fn build_local(&self) -> Result<Sketch> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// TrapezoidObj
// ---------------------------------------------------------------------------

/// Sketch object creating a trapezoid defined by major width, height, and
/// bottom interior angle(s).
///
/// Mirrors upstream `build123d.Trapezoid`.
#[derive(Clone, Debug)]
pub struct TrapezoidObj {
    /// Trapezoid major width.
    pub width: f64,
    /// Trapezoid height.
    pub height: f64,
    /// Bottom-left interior angle in degrees.
    pub left_side_angle: f64,
    /// Bottom-right interior angle in degrees (`None` mirrors `left_side_angle`).
    pub right_side_angle: Option<f64>,
    /// Rotation angle in degrees about `+Z`.
    pub rotation: f64,
    /// 2D bounding-box alignment `(x, y)`.
    pub align: (Align, Align),
    /// Default combination mode.
    pub mode: Mode,
}

impl TrapezoidObj {
    /// Create a symmetric trapezoid with `width`, `height`, and `left_side_angle` (degrees).
    pub fn new(width: f64, height: f64, left_side_angle: f64) -> Self {
        Self {
            width,
            height,
            left_side_angle,
            right_side_angle: None,
            rotation: 0.0,
            align: (Align::Center, Align::Center),
            mode: Mode::Add,
        }
    }

    #[inline]
    pub fn with_right_side_angle(mut self, right_side_angle: f64) -> Self {
        self.right_side_angle = Some(right_side_angle);
        self
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: f64) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_align(mut self, align: (Align, Align)) -> Self {
        self.align = align;
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the trapezoid [`Face`] in local coordinates (Algebra mode).
    pub fn build(&self) -> Result<Face> {
        let right_angle = self.right_side_angle.unwrap_or(self.left_side_angle);
        let reduction_left = if (self.left_side_angle - 90.0).abs() <= 1e-12 {
            0.0
        } else {
            self.height / self.left_side_angle.to_radians().tan()
        };
        let reduction_right = if (right_angle - 90.0).abs() <= 1e-12 {
            0.0
        } else {
            self.height / right_angle.to_radians().tan()
        };

        let mut top_left = 0.5 * self.width;
        let mut top_right = 0.5 * self.width;
        let mut bot_left = 0.5 * self.width;
        let mut bot_right = 0.5 * self.width;

        if reduction_left > 0.0 {
            top_left -= reduction_left;
        } else {
            bot_left += reduction_left;
        }

        if reduction_right > 0.0 {
            top_right -= reduction_right;
        } else {
            bot_right += reduction_right;
        }

        if bot_left + bot_right < 0.0 {
            return Err(B123dError::invalid_argument(
                "Trapezoid bottom invalid - change angles",
            ));
        }
        if top_left + top_right < 0.0 {
            return Err(B123dError::invalid_argument(
                "Trapezoid top invalid - change angles",
            ));
        }

        let hh = 0.5 * self.height;
        let pts = [
            Vector::new(-bot_left, -hh, 0.0),
            Vector::new(bot_right, -hh, 0.0),
            Vector::new(top_right, hh, 0.0),
            Vector::new(-top_left, hh, 0.0),
            Vector::new(-bot_left, -hh, 0.0),
        ];
        let wire = Wire::make_polygon(&pts, true)?;
        let face = ensure_upward_normal(Face::make_from_wire(&wire, true)?)?;
        align_and_rotate_face(face, Some(self.align), self.rotation)
    }
}

impl<B: Builder> BuilderObject<B> for TrapezoidObj {
    type Built = Face;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Trapezoid"
    }

    fn build_local(&self) -> Result<Face> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust triangle solver (replacing `trianglesolver`) + TriangleObj
// ---------------------------------------------------------------------------

/// Complete solved triangle with sides `(a, b, c)` and opposite interior angles
/// `(angle_a_deg, angle_b_deg, angle_c_deg)` in degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolvedTriangle {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub angle_a_deg: f64,
    pub angle_b_deg: f64,
    pub angle_c_deg: f64,
}

/// Named sub-shapes of a constructed [`TriangleObj`].
#[derive(Clone, Debug)]
pub struct TriangleParts {
    pub solved: SolvedTriangle,
    pub edge_a: Edge,
    pub edge_b: Edge,
    pub edge_c: Edge,
    pub vertex_a: Vertex,
    pub vertex_b: Vertex,
    pub vertex_c: Vertex,
}

/// Pure-Rust law-of-sines / law-of-cosines solver replacing Python's
/// `trianglesolver.solve`.
///
/// Exactly 3 of the 6 parameters `(a, b, c, angle_a_deg, angle_b_deg, angle_c_deg)`
/// must be `Some`, and at least one must be a side length.
pub fn solve_triangle(
    a: Option<f64>,
    b: Option<f64>,
    c: Option<f64>,
    angle_a_deg: Option<f64>,
    angle_b_deg: Option<f64>,
    angle_c_deg: Option<f64>,
) -> Result<SolvedTriangle> {
    let side_count = usize::from(a.is_some()) + usize::from(b.is_some()) + usize::from(c.is_some());
    let angle_count = usize::from(angle_a_deg.is_some())
        + usize::from(angle_b_deg.is_some())
        + usize::from(angle_c_deg.is_some());

    if side_count == 0 || side_count + angle_count != 3 {
        return Err(B123dError::invalid_argument(
            "One length and two other values must be provided",
        ));
    }

    for s in [a, b, c].into_iter().flatten() {
        if !s.is_finite() || s <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "triangle side lengths must be finite and positive, got {s}"
            )));
        }
    }
    for ang in [angle_a_deg, angle_b_deg, angle_c_deg]
        .into_iter()
        .flatten()
    {
        if !ang.is_finite() || ang <= 0.0 || ang >= 180.0 {
            return Err(B123dError::invalid_argument(format!(
                "triangle angles must be strictly between 0 and 180 degrees, got {ang}"
            )));
        }
    }

    // Work in radians internally.
    let mut sides = [a, b, c];
    let mut angles = [
        angle_a_deg.map(f64::to_radians),
        angle_b_deg.map(f64::to_radians),
        angle_c_deg.map(f64::to_radians),
    ];

    match side_count {
        3 => {
            // SSS: law of cosines.
            let sa = sides[0].unwrap();
            let sb = sides[1].unwrap();
            let sc = sides[2].unwrap();
            if sa + sb <= sc || sb + sc <= sa || sc + sa <= sb {
                return Err(B123dError::invalid_argument(format!(
                    "triangle inequality violated for sides ({sa}, {sb}, {sc})"
                )));
            }
            let aa = ((sb * sb + sc * sc - sa * sa) / (2.0 * sb * sc))
                .clamp(-1.0, 1.0)
                .acos();
            let ab = ((sa * sa + sc * sc - sb * sb) / (2.0 * sa * sc))
                .clamp(-1.0, 1.0)
                .acos();
            let ac = PI - aa - ab;
            angles = [Some(aa), Some(ab), Some(ac)];
        }
        2 => {
            let missing_side = sides.iter().position(Option::is_none).unwrap();
            if let Some(inc_angle) = angles[missing_side] {
                // SAS: opposite angle of missing side is known.
                let i1 = (missing_side + 1) % 3;
                let i2 = (missing_side + 2) % 3;
                let s1 = sides[i1].unwrap();
                let s2 = sides[i2].unwrap();
                let s_opp_sq = s1 * s1 + s2 * s2 - 2.0 * s1 * s2 * inc_angle.cos();
                if s_opp_sq <= 0.0 {
                    return Err(B123dError::invalid_argument("degenerate SAS triangle"));
                }
                let s_opp = s_opp_sq.sqrt();
                sides[missing_side] = Some(s_opp);
                let a1 = ((s2 * s2 + s_opp * s_opp - s1 * s1) / (2.0 * s2 * s_opp))
                    .clamp(-1.0, 1.0)
                    .acos();
                let a2 = PI - inc_angle - a1;
                angles[i1] = Some(a1);
                angles[i2] = Some(a2);
            } else {
                // SSA: law of sines.
                let known_angle_idx = angles.iter().position(Option::is_some).unwrap();
                let other_side_idx = (0..3)
                    .find(|&i| i != known_angle_idx && sides[i].is_some())
                    .unwrap();
                let s_known = sides[known_angle_idx].unwrap();
                let ang_known = angles[known_angle_idx].unwrap();
                let s_other = sides[other_side_idx].unwrap();
                let sin_other = s_other * ang_known.sin() / s_known;
                if sin_other > 1.0 + 1e-12 || sin_other <= 0.0 {
                    return Err(B123dError::invalid_argument(
                        "no valid triangle satisfies the given SSA parameters",
                    ));
                }
                // Match `trianglesolver`: prefer acute solution (or obtuse only if valid).
                let ang_other = sin_other.clamp(-1.0, 1.0).asin();
                let ang_missing = PI - ang_known - ang_other;
                if ang_missing <= 0.0 {
                    return Err(B123dError::invalid_argument(
                        "no valid triangle satisfies the given SSA parameters",
                    ));
                }
                angles[other_side_idx] = Some(ang_other);
                angles[missing_side] = Some(ang_missing);
                let s_missing = s_known * ang_missing.sin() / ang_known.sin();
                if s_missing <= 0.0 || !s_missing.is_finite() {
                    return Err(B123dError::invalid_argument("degenerate SSA triangle"));
                }
                sides[missing_side] = Some(s_missing);
            }
        }
        1 => {
            // ASA / AAS: 1 side + 2 angles.
            let missing_angle = angles.iter().position(Option::is_none).unwrap();
            let sum_known: f64 = angles.iter().flatten().sum();
            if sum_known >= PI - 1e-12 {
                return Err(B123dError::invalid_argument(
                    "sum of known triangle angles must be < 180 degrees",
                ));
            }
            angles[missing_angle] = Some(PI - sum_known);
            let known_side_idx = sides.iter().position(Option::is_some).unwrap();
            let ratio = sides[known_side_idx].unwrap() / angles[known_side_idx].unwrap().sin();
            for i in 0..3 {
                if sides[i].is_none() {
                    sides[i] = Some(ratio * angles[i].unwrap().sin());
                }
            }
        }
        _ => unreachable!(),
    }

    Ok(SolvedTriangle {
        a: sides[0].unwrap(),
        b: sides[1].unwrap(),
        c: sides[2].unwrap(),
        angle_a_deg: angles[0].unwrap().to_degrees(),
        angle_b_deg: angles[1].unwrap().to_degrees(),
        angle_c_deg: angles[2].unwrap().to_degrees(),
    })
}

/// Sketch object creating a triangle from one side length and any two other
/// side lengths or interior angles (in degrees).
///
/// Side `a` is opposite angle `A`, `b` opposite `B`, and `c` opposite `C`.
/// Side `a` sits along the bottom edge, followed by `b` on the right going
/// counter-clockwise.
///
/// Mirrors upstream `build123d.Triangle`.
#[derive(Clone, Debug, Default)]
pub struct TriangleObj {
    pub a: Option<f64>,
    pub b: Option<f64>,
    pub c: Option<f64>,
    pub angle_a: Option<f64>,
    pub angle_b: Option<f64>,
    pub angle_c: Option<f64>,
    pub align: (Align, Align),
    pub rotation: f64,
    pub mode: Mode,
}

impl TriangleObj {
    /// Start building a triangle specification (default align is `(Align::None, Align::None)`).
    pub fn new() -> Self {
        Self {
            align: (Align::None, Align::None),
            mode: Mode::Add,
            ..Self::default()
        }
    }

    /// Convenience constructor for an SSS triangle.
    pub fn sss(a: f64, b: f64, c: f64) -> Self {
        Self::new().with_a(a).with_b(b).with_c(c)
    }

    #[inline]
    pub fn with_a(mut self, a: f64) -> Self {
        self.a = Some(a);
        self
    }

    #[inline]
    pub fn with_b(mut self, b: f64) -> Self {
        self.b = Some(b);
        self
    }

    #[inline]
    pub fn with_c(mut self, c: f64) -> Self {
        self.c = Some(c);
        self
    }

    #[inline]
    pub fn with_angle_a(mut self, angle_a_deg: f64) -> Self {
        self.angle_a = Some(angle_a_deg);
        self
    }

    #[inline]
    pub fn with_angle_b(mut self, angle_b_deg: f64) -> Self {
        self.angle_b = Some(angle_b_deg);
        self
    }

    #[inline]
    pub fn with_angle_c(mut self, angle_c_deg: f64) -> Self {
        self.angle_c = Some(angle_c_deg);
        self
    }

    #[inline]
    pub fn with_align(mut self, align: (Align, Align)) -> Self {
        self.align = align;
        self
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: f64) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Solve the triangle parameters without building B-Rep geometry.
    pub fn solve(&self) -> Result<SolvedTriangle> {
        solve_triangle(
            self.a,
            self.b,
            self.c,
            self.angle_a,
            self.angle_b,
            self.angle_c,
        )
    }

    /// Construct the triangle [`Face`] and return its named edges/vertices.
    pub fn build_detailed(&self) -> Result<(Face, TriangleParts)> {
        let solved = self.solve()?;
        let v0 = Vector::ZERO;
        let v1 = Vector::new(solved.a, 0.0, 0.0);
        let v2 = Vector::new(solved.c, 0.0, 0.0).rotate(Axis::Z, solved.angle_b_deg);

        let centroid = (v0 + v1 + v2) / 3.0;
        let pts = [v0 - centroid, v1 - centroid, v2 - centroid];
        let wire = Wire::make_polygon(&pts, true)?;
        let raw_face = ensure_upward_normal(Face::make_from_wire(&wire, true)?)?;
        let face = align_and_rotate_face(raw_face, Some(self.align), self.rotation)?;

        let edges = face.edges()?;
        let edge_a = edges
            .iter()
            .find(|e| (e.as_shape().length() - solved.a).abs() < TOLERANCE * 10.0)
            .cloned()
            .ok_or_else(|| B123dError::invalid_geometry("failed to identify triangle edge_a"))?;
        let edge_b = edges
            .iter()
            .find(|e| {
                !e.as_shape().is_same(edge_a.as_shape())
                    && (e.as_shape().length() - solved.b).abs() < TOLERANCE * 10.0
            })
            .cloned()
            .ok_or_else(|| B123dError::invalid_geometry("failed to identify triangle edge_b"))?;
        let edge_c = edges
            .iter()
            .find(|e| {
                !e.as_shape().is_same(edge_a.as_shape()) && !e.as_shape().is_same(edge_b.as_shape())
            })
            .cloned()
            .ok_or_else(|| B123dError::invalid_geometry("failed to identify triangle edge_c"))?;

        let vertex_a = topo_explore_common_vertex(&edge_b, &edge_c)?
            .ok_or_else(|| B123dError::invalid_geometry("failed to identify triangle vertex_a"))?;
        let vertex_b = topo_explore_common_vertex(&edge_a, &edge_c)?
            .ok_or_else(|| B123dError::invalid_geometry("failed to identify triangle vertex_b"))?;
        let vertex_c = topo_explore_common_vertex(&edge_a, &edge_b)?
            .ok_or_else(|| B123dError::invalid_geometry("failed to identify triangle vertex_c"))?;

        Ok((
            face,
            TriangleParts {
                solved,
                edge_a,
                edge_b,
                edge_c,
                vertex_a,
                vertex_b,
                vertex_c,
            },
        ))
    }

    /// Construct the triangle [`Face`] in local coordinates (Algebra mode).
    pub fn build(&self) -> Result<Face> {
        Ok(self.build_detailed()?.0)
    }
}

impl<B: Builder> BuilderObject<B> for TriangleObj {
    type Built = Face;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Triangle"
    }

    fn build_local(&self) -> Result<Face> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

/// Apply alignment helper exposed for sibling modules.
#[allow(dead_code)]
pub(crate) fn align_face(face: Face, align: (Align, Align)) -> Result<Face> {
    apply_align_to_face(face, align)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::types::BuildSketch;
    use b123d_core::enums::GeomType;

    const EPS: f64 = 1e-4;

    #[test]
    fn circle_and_sector_and_rotation() {
        let mut sk = BuildSketch::new();
        let c = sk.add_object(&CircleObj::new(20.0)).unwrap();
        assert!((c.area().unwrap() - PI * 400.0).abs() < EPS);
        assert!((c.normal_at(0.5, 0.5).unwrap().z - 1.0).abs() < 1e-6);

        let semi = CircleObj::new(10.0)
            .with_arc_size(180.0)
            .with_rotation(90.0)
            .build()
            .unwrap();
        assert!((semi.area().unwrap() - 0.5 * PI * 100.0).abs() < EPS);
        let bb = semi.as_shape().bounding_box().unwrap();
        assert!((bb.xmin + 5.0).abs() < 1e-3);
        assert!((bb.xmax - 5.0).abs() < 1e-3);
        assert!((bb.ymin + 10.0).abs() < 1e-3);
        assert!((bb.ymax - 10.0).abs() < 1e-3);
    }

    #[test]
    fn ellipse_polygon_rectangle_and_rounded_rectangle() {
        let e = EllipseObj::new(20.0, 10.0).build().unwrap();
        assert!((e.area().unwrap() - PI * 200.0).abs() < EPS);

        let p = PolygonObj::new([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
            .build()
            .unwrap();
        assert!((p.area().unwrap() - 0.5).abs() < EPS);

        let r = RectangleObj::new(20.0, 10.0)
            .with_align((Align::Min, Align::Max))
            .build()
            .unwrap();
        let bb = r.as_shape().bounding_box().unwrap();
        assert!((bb.xmin - 0.0).abs() < 1e-6);
        assert!((bb.ymax - 0.0).abs() < 1e-6);
        assert!((r.area().unwrap() - 200.0).abs() < EPS);

        let rr = RectangleRoundedObj::new(20.0, 10.0, 1.0).build().unwrap();
        assert!((rr.area().unwrap() - (200.0 - 4.0 + PI)).abs() < EPS);
        assert!(RectangleRoundedObj::new(20.0, 10.0, 5.0).build().is_err());
        assert!(RectangleRoundedObj::new(10.0, 20.0, 5.0).build().is_err());
    }

    #[test]
    fn regular_polygon_major_minor_and_min_sides() {
        let hex = RegularPolygonObj::new(2.0, 6).build().unwrap();
        let expected_area = (3.0 * 3.0_f64.sqrt() / 2.0) * 4.0;
        assert!((hex.area().unwrap() - expected_area).abs() < EPS);
        assert!((RegularPolygonObj::new(2.0, 6).apothem() - 3.0_f64.sqrt()).abs() < 1e-6);

        let tri = RegularPolygonObj::new(0.5, 3)
            .with_major_radius(false)
            .build()
            .unwrap();
        assert!((tri.area().unwrap() - (3.0 * 3.0_f64.sqrt() / 4.0)).abs() < EPS);
        assert!(RegularPolygonObj::new(1.0, 2).build().is_err());
    }

    #[test]
    fn slot_variants_and_degenerates() {
        let scc = SlotCenterToCenterObj::new(4.0, 2.0).build().unwrap();
        assert!((scc.area().unwrap() - (PI + 8.0)).abs() < EPS);

        let scc_deg = SlotCenterToCenterObj::new(0.0, 2.0).build().unwrap();
        assert_eq!(scc_deg.edges().unwrap().len(), 1);
        assert_eq!(
            scc_deg.edges().unwrap()[0].geom_type().unwrap(),
            GeomType::Circle
        );

        let so = SlotOverallObj::new(6.0, 2.0).build().unwrap();
        assert!((so.area().unwrap() - (PI + 8.0)).abs() < EPS);
        let so_deg = SlotOverallObj::new(2.0, 2.0).build().unwrap();
        assert_eq!(so_deg.edges().unwrap().len(), 1);

        let scp = SlotCenterPointObj::new((0.0, 0.0), (2.0, 0.0), 2.0)
            .build()
            .unwrap();
        assert!((scp.area().unwrap() - (PI + 8.0)).abs() < EPS);

        let arc = Edge::make_three_point_arc(
            (0.0, 0.0, 0.0),
            (2.5, 4.0 - (4.0_f64 * 4.0 - 2.5 * 2.5).sqrt(), 0.0),
            (5.0, 0.0, 0.0),
        )
        .unwrap();
        let sc = SlotCurveObj::from_edge(&arc, 1.0)
            .unwrap()
            .with_rotation(45.0)
            .build()
            .unwrap();
        assert!((sc.area().unwrap() - 6.18645).abs() < 1e-3);

        #[allow(deprecated)]
        let sa = SlotArcObj::from_edge(&arc, 1.0).unwrap().build().unwrap();
        assert!((sa.area().unwrap() - 6.18645).abs() < 1e-3);
    }

    #[test]
    fn superellipse_orders() {
        let rhombus = SuperellipseObj::new(20.0, 10.0)
            .with_order(1.0)
            .build()
            .unwrap();
        assert!((rhombus.area().unwrap() - 100.0).abs() < EPS);

        let ellipse = SuperellipseObj::new(20.0, 10.0)
            .with_order(2.0)
            .build()
            .unwrap();
        assert!((ellipse.area().unwrap() - PI * 50.0).abs() < EPS);

        let squircle = SuperellipseObj::new(20.0, 10.0)
            .with_order(4.0)
            .with_point_count(64)
            .build()
            .unwrap();
        assert!(squircle.area().unwrap() > PI * 50.0 && squircle.area().unwrap() < 200.0);

        assert!(SuperellipseObj::new(20.0, 10.0)
            .with_order(0.0)
            .build()
            .is_err());
    }

    #[test]
    fn trapezoid_and_validation() {
        let trap = TrapezoidObj::new(6.0, 2.0, 63.434_948_823).build().unwrap();
        assert!((trap.area().unwrap() - 10.0).abs() < EPS);

        let asym = TrapezoidObj::new(12.0, 8.0, 135.0)
            .with_right_side_angle(90.0)
            .build()
            .unwrap();
        assert!((asym.area().unwrap() - 64.0).abs() < EPS);

        assert!(TrapezoidObj::new(6.0, 2.0, 30.0).build().is_err());
        assert!(TrapezoidObj::new(6.0, 2.0, 150.0).build().is_err());
    }

    #[test]
    fn triangle_solver_and_object() {
        let (face, parts) = TriangleObj::sss(3.0, 4.0, 5.0)
            .with_align((Align::Min, Align::Min))
            .build_detailed()
            .unwrap();
        assert!((face.area().unwrap() - 6.0).abs() < EPS);
        assert!((parts.solved.angle_a_deg - 3.0_f64.atan2(4.0).to_degrees()).abs() < EPS);
        assert!((parts.solved.angle_b_deg - 4.0_f64.atan2(3.0).to_degrees()).abs() < EPS);
        assert!((parts.solved.angle_c_deg - 90.0).abs() < EPS);
        assert!((parts.edge_a.as_shape().length() - 3.0).abs() < EPS);
        assert!((parts.edge_b.as_shape().length() - 4.0).abs() < EPS);
        assert!((parts.edge_c.as_shape().length() - 5.0).abs() < EPS);
        assert!(parts
            .vertex_a
            .to_vector()
            .approx_eq(Vector::new(3.0, 4.0, 0.0), EPS));
        assert!(parts
            .vertex_b
            .to_vector()
            .approx_eq(Vector::new(0.0, 0.0, 0.0), EPS));
        assert!(parts
            .vertex_c
            .to_vector()
            .approx_eq(Vector::new(3.0, 0.0, 0.0), EPS));

        // SSA case: c=5, C=90, a=3 -> 3-4-5 right triangle
        let ssa = TriangleObj::new()
            .with_c(5.0)
            .with_angle_c(90.0)
            .with_a(3.0)
            .build()
            .unwrap();
        assert!((ssa.area().unwrap() - 6.0).abs() < EPS);

        // SAS case: a=3, b=4, C=90 -> area 6
        let sas = solve_triangle(Some(3.0), Some(4.0), None, None, None, Some(90.0)).unwrap();
        assert!((sas.c - 5.0).abs() < EPS);

        // ASA case: a=10, B=60, C=60 -> equilateral
        let asa = solve_triangle(Some(10.0), None, None, None, Some(60.0), Some(60.0)).unwrap();
        assert!((asa.b - 10.0).abs() < EPS);
        assert!((asa.c - 10.0).abs() < EPS);

        assert!(TriangleObj::new()
            .with_angle_a(90.0)
            .with_angle_b(45.0)
            .with_angle_c(45.0)
            .build()
            .is_err());
        assert!(TriangleObj::sss(10.0, 4.0, 4.0).build().is_err());
    }

    #[test]
    fn text_obj_singleline_and_validation() {
        let digits = TextObj::new("123", 10.0)
            .with_font("singleline")
            .with_single_line_width(0.4)
            .build()
            .unwrap();
        assert_eq!(digits.faces().len(), 3);

        assert!(TextObj::new("test", 10.0)
            .with_font("singleline")
            .with_single_line_width(0.0)
            .build()
            .is_err());
        assert!(TextObj::new("test", 2.0)
            .with_text_align(TextAlign::Bottom, TextAlign::Bottom)
            .build()
            .is_err());
    }
}
