//! Technical drafting objects: [`ArrowHead`], [`Arrow`], [`Drafting`],
//! [`Draft`], [`DimensionLine`], [`ExtensionLine`], and [`TechnicalDrawing`].
//!
//! Ports upstream `build123d/drafting.py` onto `b123d-core`, `b123d-topology`,
//! and `b123d-text` (`TextOptions` via `Compound::make_text_faces`).

use std::f64::consts::PI;
use std::time::{SystemTime, UNIX_EPOCH};

use b123d_core::constants::{IN, MM, TOLERANCE};
use b123d_core::enums::{
    Align, FontStyle, GeomType, HeadType, Kind, Mode, NumberDisplay, PageSize, PositionMode,
    TextAlign, Unit,
};
use b123d_core::geometry::{BoundBox, Location, Plane, Vector};
use b123d_core::{B123dError, Result};
use b123d_text::TextOptions;
use b123d_topology::one_d::Mixin1D;
use b123d_topology::shape_core::ShapeInput;
use b123d_topology::{Compound, Edge, Face, Shape, Sketch, Vertex, Wire};

use crate::common::builder::BuilderObject;
use crate::common::types::{BuildSketch, BuilderTag, SKETCH_APPLIES_TO};

/// Angular tolerance (degrees) for verifying a vector `offset` is perpendicular
/// to a dimension line in [`ExtensionLine`].
const OFFSET_ANGULAR_TOL_DEGREES: f64 = 1.0;

// ---------------------------------------------------------------------------
// Input enums: PathInput, PathGeometry, ToleranceSpec, OffsetSpec
// ---------------------------------------------------------------------------

/// General path input accepted by [`DimensionLine`] and [`ExtensionLine`].
#[derive(Clone, Debug)]
pub enum PathInput {
    Edge(Edge),
    Wire(Wire),
    Points(Vec<Vector>),
}

impl From<Edge> for PathInput {
    fn from(edge: Edge) -> Self {
        Self::Edge(edge)
    }
}

impl From<&Edge> for PathInput {
    fn from(edge: &Edge) -> Self {
        Self::Edge(edge.clone())
    }
}

impl From<Wire> for PathInput {
    fn from(wire: Wire) -> Self {
        Self::Wire(wire)
    }
}

impl From<&Wire> for PathInput {
    fn from(wire: &Wire) -> Self {
        Self::Wire(wire.clone())
    }
}

impl From<Vec<Vector>> for PathInput {
    fn from(points: Vec<Vector>) -> Self {
        Self::Points(points)
    }
}

impl From<Vec<Vertex>> for PathInput {
    fn from(vertices: Vec<Vertex>) -> Self {
        Self::Points(vertices.into_iter().map(|v| v.to_vector()).collect())
    }
}

impl From<Vec<(f64, f64)>> for PathInput {
    fn from(points: Vec<(f64, f64)>) -> Self {
        Self::Points(
            points
                .into_iter()
                .map(|(x, y)| Vector::new(x, y, 0.0))
                .collect(),
        )
    }
}

impl From<Vec<(f64, f64, f64)>> for PathInput {
    fn from(points: Vec<(f64, f64, f64)>) -> Self {
        Self::Points(
            points
                .into_iter()
                .map(|(x, y, z)| Vector::new(x, y, z))
                .collect(),
        )
    }
}

impl From<[(f64, f64); 2]> for PathInput {
    fn from([a, b]: [(f64, f64); 2]) -> Self {
        Self::Points(vec![Vector::new(a.0, a.1, 0.0), Vector::new(b.0, b.1, 0.0)])
    }
}

impl From<[(f64, f64, f64); 2]> for PathInput {
    fn from([a, b]: [(f64, f64, f64); 2]) -> Self {
        Self::Points(vec![Vector::new(a.0, a.1, a.2), Vector::new(b.0, b.1, b.2)])
    }
}

impl From<[Vector; 2]> for PathInput {
    fn from([a, b]: [Vector; 2]) -> Self {
        Self::Points(vec![a, b])
    }
}

/// Normalized 1D path representation (`Edge` or `Wire`) used internally by
/// [`Drafting`], [`DimensionLine`], and [`ExtensionLine`].
#[derive(Clone, Debug)]
pub enum PathGeometry {
    Edge(Edge),
    Wire(Wire),
}

impl PathGeometry {
    pub fn length(&self) -> Result<f64> {
        match self {
            Self::Edge(e) => Mixin1D::length(e),
            Self::Wire(w) => Mixin1D::length(w),
        }
    }

    pub fn position_at(&self, t: f64) -> Result<Vector> {
        match self {
            Self::Edge(e) => Mixin1D::position_at(e, t, PositionMode::Parameter),
            Self::Wire(w) => Mixin1D::position_at(w, t, PositionMode::Parameter),
        }
    }

    /// Evaluate position with linear tangent extrapolation for `t < 0` or `t > 1`.
    pub fn position_at_extrapolated(&self, t: f64) -> Result<Vector> {
        if (0.0..=1.0).contains(&t) {
            return self.position_at(t);
        }
        let len = self.length()?;
        if t < 0.0 {
            let p0 = self.position_at(0.0)?;
            let tan0 = self.tangent_at(0.0)?;
            Ok(p0 + tan0 * (t * len))
        } else {
            let p1 = self.position_at(1.0)?;
            let tan1 = self.tangent_at(1.0)?;
            Ok(p1 + tan1 * ((t - 1.0) * len))
        }
    }

    pub fn tangent_at(&self, t: f64) -> Result<Vector> {
        let clamped = t.clamp(0.0, 1.0);
        match self {
            Self::Edge(e) => Mixin1D::tangent_at(e, clamped, PositionMode::Parameter),
            Self::Wire(w) => Mixin1D::tangent_at(w, clamped, PositionMode::Parameter),
        }
    }

    pub fn tangent_angle_at(&self, t: f64) -> Result<f64> {
        let clamped = t.clamp(0.0, 1.0);
        match self {
            Self::Edge(e) => {
                Mixin1D::tangent_angle_at(e, clamped, PositionMode::Parameter, Plane::xy())
            }
            Self::Wire(w) => {
                Mixin1D::tangent_angle_at(w, clamped, PositionMode::Parameter, Plane::xy())
            }
        }
    }

    pub fn trim(&self, start: f64, end: f64) -> Result<PathGeometry> {
        match self {
            Self::Edge(e) => Ok(Self::Edge(e.trim(start, end)?)),
            Self::Wire(w) => Ok(Self::Wire(w.trim(start, end)?)),
        }
    }

    pub fn edges(&self) -> Result<Vec<Edge>> {
        match self {
            Self::Edge(e) => Ok(vec![e.clone()]),
            Self::Wire(w) => Ok(w.edges()?.into_vec()),
        }
    }

    pub fn offset_2d(&self, distance: f64) -> Result<PathGeometry> {
        match self {
            Self::Edge(e) => Ok(Self::Edge(e.offset_2d(
                distance,
                Some(Plane::xy()),
                Kind::Arc,
            )?)),
            Self::Wire(w) => Ok(Self::Wire(w.offset_2d(distance, Kind::Arc, false)?)),
        }
    }
}

/// Optional tolerance suffix displayed next to a dimension value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ToleranceSpec {
    /// Symmetric `±value`.
    Symmetric(f64),
    /// Asymmetric `+upper -lower`.
    Asymmetric(f64, f64),
}

impl From<f64> for ToleranceSpec {
    fn from(value: f64) -> Self {
        Self::Symmetric(value)
    }
}

impl From<(f64, f64)> for ToleranceSpec {
    fn from((upper, lower): (f64, f64)) -> Self {
        Self::Asymmetric(upper, lower)
    }
}

/// Offset specification for [`ExtensionLine`]: signed scalar distance or
/// explicit in-plane XY displacement vector.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OffsetSpec {
    Scalar(f64),
    Vector(Vector),
}

impl From<f64> for OffsetSpec {
    fn from(value: f64) -> Self {
        Self::Scalar(value)
    }
}

impl From<(f64, f64)> for OffsetSpec {
    fn from((x, y): (f64, f64)) -> Self {
        Self::Vector(Vector::new(x, y, 0.0))
    }
}

impl From<(f64, f64, f64)> for OffsetSpec {
    fn from((x, y, z): (f64, f64, f64)) -> Self {
        Self::Vector(Vector::new(x, y, z))
    }
}

impl From<Vector> for OffsetSpec {
    fn from(v: Vector) -> Self {
        Self::Vector(v)
    }
}

// ---------------------------------------------------------------------------
// Internal geometry helpers (ribbon/trace replacing generic sweep/trace ops)
// ---------------------------------------------------------------------------

/// Build a 2D ribbon [`Face`] of thickness `width` centered along `edge` in XY.
fn ribbon_edge(edge: &Edge, width: f64) -> Result<Face> {
    let half = width * 0.5;
    if !half.is_finite() || half <= 0.0 {
        return Err(B123dError::invalid_argument(
            "line_width must be positive and finite",
        ));
    }

    match edge.geom_type()? {
        GeomType::Line => {
            let p0 = edge.start_point()?;
            let p1 = edge.end_point()?;
            let dir = (p1 - p0).try_normalized()?;
            let perp = Vector::new(-dir.y, dir.x, 0.0).try_normalized()?;
            let offset = perp * half;
            Face::make_polygon(&[p0 + offset, p1 + offset, p1 - offset, p0 - offset], None)
        }
        GeomType::Circle => {
            let r = Mixin1D::radius(edge)?;
            let center = edge.arc_center()?;
            if r <= half {
                return Err(B123dError::invalid_argument(
                    "line_width must be less than twice the circle radius",
                ));
            }
            if edge.is_closed()? {
                let outer = Wire::make_circle(r + half, Plane::from_normal(center, Vector::Z)?)?;
                let inner = Wire::make_circle(r - half, Plane::from_normal(center, Vector::Z)?)?;
                Face::make_from_wires(&outer, &[inner])
            } else {
                let e_outer = edge.offset_2d(half, Some(Plane::xy()), Kind::Arc)?;
                let e_inner = edge.offset_2d(-half, Some(Plane::xy()), Kind::Arc)?;
                let cap_end = Edge::make_line(e_outer.end_point()?, e_inner.end_point()?)?;
                let cap_start = Edge::make_line(e_inner.start_point()?, e_outer.start_point()?)?;
                let wire =
                    Wire::make_wire(&[e_outer, cap_end, e_inner.reversed_edge(false)?, cap_start])?;
                Face::make_from_wire(&wire, true)
            }
        }
        _ => {
            let samples = Mixin1D::sample_points(edge, 24)?;
            let mut left = Vec::with_capacity(samples.len());
            let mut right = Vec::with_capacity(samples.len());
            for i in 0..samples.len() {
                let t = (i as f64) / ((samples.len() - 1) as f64);
                let tan = Mixin1D::tangent_at(edge, t, PositionMode::Parameter)?;
                let perp = Vector::new(-tan.y, tan.x, 0.0)
                    .try_normalized()
                    .unwrap_or(Vector::Y);
                left.push(samples[i] + perp * half);
                right.push(samples[i] - perp * half);
            }
            right.reverse();
            left.extend(right);
            Face::make_polygon(&left, None)
        }
    }
}

/// Build a ribbon [`Shape`] along `path` (`Edge` or `Wire`) of width `width`.
fn ribbon_path(path: &PathGeometry, width: f64) -> Result<Shape> {
    let edges = path.edges()?;
    if edges.is_empty() {
        return Err(B123dError::invalid_geometry("path contains no edges"));
    }
    let mut faces = Vec::with_capacity(edges.len());
    for e in &edges {
        faces.push(ribbon_edge(e, width)?.into_shape());
    }
    if faces.len() == 1 {
        Ok(faces.remove(0))
    } else {
        let rest = &faces[1..];
        faces[0].fuse_many(rest)
    }
}

/// Trace a slice of edges with constant `line_width`, returning individual ribbon faces.
fn trace_edges_to_faces(edges: &[Edge], line_width: f64) -> Result<Vec<Face>> {
    let mut faces = Vec::with_capacity(edges.len());
    for e in edges {
        faces.push(ribbon_edge(e, line_width)?);
    }
    Ok(faces)
}

/// Build text faces with `Drafting` typography settings.
fn render_label_sketch(
    text: &str,
    font_size: f64,
    font: &str,
    font_style: FontStyle,
    align_x: Align,
    align_y: Align,
) -> Result<Sketch> {
    let opts = TextOptions::new(font_size)
        .with_font(font)
        .with_font_style(font_style)
        .with_text_align(TextAlign::Center, TextAlign::Center)
        .with_align(Some(align_x), Some(align_y));
    let faces = Compound::make_text_faces(text, &opts)?;
    Sketch::from_shapes(faces.into_vec())
}

/// Compute greatest common divisor (Euclidean algorithm).
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Convert `SystemTime::now()` to an ISO-8601 date string (`YYYY-MM-DD`) without
/// requiring external date/time crates (Howard Hinnant's civil-from-days).
fn today_iso_date() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let z = secs.div_euclid(86_400) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}")
}

// ---------------------------------------------------------------------------
// ArrowHead
// ---------------------------------------------------------------------------

/// Sketch object representing a 2D arrow head pointing along `+X` with its tip
/// at the origin (before applying `rotation`).
#[derive(Clone, Debug)]
pub struct ArrowHead {
    /// Tip-to-tail length.
    pub size: f64,
    /// Arrow head style (`Curved`, `Straight`, or `Filleted`).
    pub head_type: HeadType,
    /// Rotation angle in degrees about `+Z`.
    pub rotation: f64,
    /// Combination mode when added to a [`BuildSketch`].
    pub mode: Mode,
    /// Constructed 2D [`Sketch`].
    pub sketch: Sketch,
}

impl ArrowHead {
    /// Build a new [`ArrowHead`] matching upstream `drafting.ArrowHead`.
    pub fn new(size: f64, head_type: HeadType, rotation: f64, mode: Mode) -> Result<Self> {
        if !size.is_finite() || size <= 0.0 {
            return Err(B123dError::invalid_argument(
                "ArrowHead size must be positive and finite",
            ));
        }

        let face = match head_type {
            HeadType::Straight => Face::make_polygon(
                &[
                    Vector::new(-size, size / 3.0, 0.0),
                    Vector::new(-size, -size / 3.0, 0.0),
                    Vector::ZERO,
                ],
                None,
            )?,
            HeadType::Curved | HeadType::Filleted => {
                let top_arc = Edge::make_tangent_arc(
                    Vector::ZERO,
                    Vector::new(-size, size / 6.0, 0.0),
                    Vector::new(-size, size / 3.0, 0.0),
                )?;
                let top_tail = Edge::make_line(
                    top_arc.end_point()?,
                    Vector::new(-7.0 * size / 8.0, 0.0, 0.0),
                )?;
                let bot_arc = Edge::try_from(top_arc.as_shape().mirrored(Some(Plane::xz()))?)?;
                let bot_tail = Edge::try_from(top_tail.as_shape().mirrored(Some(Plane::xz()))?)?;

                let mut wire = Wire::make_wire(&[top_arc, top_tail, bot_tail, bot_arc])?;
                if head_type == HeadType::Filleted {
                    let verts: Vec<Vertex> = wire
                        .vertices()?
                        .into_vec()
                        .into_iter()
                        .filter(|v| {
                            let x = v.to_vector().x;
                            x >= -2.0 * size && x <= -size / 5.0
                        })
                        .collect();
                    if !verts.is_empty() {
                        wire = wire.fillet_2d(size / 20.0, &verts)?;
                    }
                }
                Face::make_from_wire(&wire, true)?
            }
        };

        let mut shape = face.into_shape();
        if rotation.abs() > TOLERANCE {
            shape = shape.rotated(b123d_core::geometry::Axis::Z, rotation)?;
        }
        let sketch = Sketch::from_shapes([shape])?;
        Ok(Self {
            size,
            head_type,
            rotation,
            mode,
            sketch,
        })
    }

    /// Bounding box of the arrow head.
    #[inline]
    pub fn bounding_box(&self) -> BoundBox {
        self.sketch.bounding_box()
    }

    /// Return the underlying [`Sketch`].
    #[inline]
    pub fn as_sketch(&self) -> &Sketch {
        &self.sketch
    }

    /// Consume into the underlying [`Sketch`].
    #[inline]
    pub fn into_sketch(self) -> Sketch {
        self.sketch
    }
}

impl BuilderObject<BuildSketch> for ArrowHead {
    type Built = Sketch;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn build_local(&self) -> Result<Self::Built> {
        Ok(self.sketch.clone())
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// Arrow
// ---------------------------------------------------------------------------

/// Sketch object representing an arrow with a swept shaft and an [`ArrowHead`]
/// at either the start or end of the path.
#[derive(Clone, Debug)]
pub struct Arrow {
    pub arrow_size: f64,
    pub shaft_width: f64,
    pub head_at_start: bool,
    pub head_type: HeadType,
    pub mode: Mode,
    pub sketch: Sketch,
}

impl Arrow {
    /// Build an [`Arrow`] along an [`Edge`].
    pub fn from_edge(
        arrow_size: f64,
        shaft_path: &Edge,
        shaft_width: f64,
        head_at_start: bool,
        head_type: HeadType,
        mode: Mode,
    ) -> Result<Self> {
        Self::from_path(
            arrow_size,
            &PathGeometry::Edge(shaft_path.clone()),
            shaft_width,
            head_at_start,
            head_type,
            mode,
        )
    }

    /// Build an [`Arrow`] along a [`Wire`].
    pub fn from_wire(
        arrow_size: f64,
        shaft_path: &Wire,
        shaft_width: f64,
        head_at_start: bool,
        head_type: HeadType,
        mode: Mode,
    ) -> Result<Self> {
        Self::from_path(
            arrow_size,
            &PathGeometry::Wire(shaft_path.clone()),
            shaft_width,
            head_at_start,
            head_type,
            mode,
        )
    }

    /// Build an [`Arrow`] along a normalized [`PathGeometry`].
    pub fn from_path(
        arrow_size: f64,
        shaft_path: &PathGeometry,
        shaft_width: f64,
        head_at_start: bool,
        head_type: HeadType,
        mode: Mode,
    ) -> Result<Self> {
        let path_len = shaft_path.length()?;
        if !path_len.is_finite() || path_len <= TOLERANCE {
            return Err(B123dError::invalid_geometry(
                "Arrow shaft path has zero length",
            ));
        }

        let angle = if head_at_start {
            shaft_path.tangent_angle_at(0.0)? + 180.0
        } else {
            shaft_path.tangent_angle_at(1.0)?
        };
        let tip_pos = shaft_path.position_at(if head_at_start { 0.0 } else { 1.0 })?;
        let head = ArrowHead::new(arrow_size, head_type, angle, Mode::Private)?;
        let head_shape = head
            .sketch
            .as_shape()
            .moved(Location::from_position(tip_pos))?;

        let trim_amount = (arrow_size / 2.0) / path_len;
        if trim_amount >= 1.0 {
            return Err(B123dError::invalid_argument(format!(
                "Arrow shaft length ({path_len}) is too short for arrow_size ({arrow_size})"
            )));
        }
        let trimmed = if head_at_start {
            shaft_path.trim(trim_amount, 1.0)?
        } else {
            shaft_path.trim(0.0, 1.0 - trim_amount)?
        };
        let shaft_shape = ribbon_path(&trimmed, shaft_width)?;
        let fused = head_shape.fuse(&shaft_shape)?;
        let sketch = Sketch::from_shapes([fused])?;

        Ok(Self {
            arrow_size,
            shaft_width,
            head_at_start,
            head_type,
            mode,
            sketch,
        })
    }

    #[inline]
    pub fn bounding_box(&self) -> BoundBox {
        self.sketch.bounding_box()
    }

    #[inline]
    pub fn as_sketch(&self) -> &Sketch {
        &self.sketch
    }

    #[inline]
    pub fn into_sketch(self) -> Sketch {
        self.sketch
    }
}

impl BuilderObject<BuildSketch> for Arrow {
    type Built = Sketch;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn build_local(&self) -> Result<Self::Built> {
        Ok(self.sketch.clone())
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// Drafting configuration & number formatting
// ---------------------------------------------------------------------------

/// Configuration controlling typography, arrow heads, line widths, units, and
/// numeric formatting for technical drawings (mirrors upstream `drafting.Drafting`).
#[derive(Clone, Debug, PartialEq)]
pub struct Drafting {
    pub font_size: f64,
    pub font: String,
    pub font_style: FontStyle,
    pub head_type: HeadType,
    pub arrow_length: f64,
    pub line_width: f64,
    pub pad_around_text: f64,
    pub unit: Unit,
    pub number_display: NumberDisplay,
    pub display_units: bool,
    /// Number of decimal digits (may be negative, e.g. `-1` rounds `314.1` -> `"310"`).
    pub decimal_precision: i32,
    /// Maximum fraction denominator (must be a positive power of 2).
    pub fractional_precision: u32,
    pub extension_gap: f64,
}

impl Default for Drafting {
    fn default() -> Self {
        Self {
            font_size: 5.0,
            font: "Arial".to_owned(),
            font_style: FontStyle::Regular,
            head_type: HeadType::Curved,
            arrow_length: 3.0,
            line_width: 0.5,
            pad_around_text: 2.0,
            unit: Unit::Mm,
            number_display: NumberDisplay::Decimal,
            display_units: true,
            decimal_precision: 2,
            fractional_precision: 64,
            extension_gap: 2.0,
        }
    }
}

impl Drafting {
    /// Create a [`Drafting`] configuration with upstream defaults.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Validate that `fractional_precision` is a positive power of 2.
    pub fn validate(&self) -> Result<()> {
        if self.fractional_precision == 0 || !self.fractional_precision.is_power_of_two() {
            return Err(B123dError::invalid_argument(format!(
                "fractional_precision values must be a power of 2 not {}",
                self.fractional_precision
            )));
        }
        Ok(())
    }

    /// Set `fractional_precision`, validating it is a power of 2.
    pub fn with_fractional_precision(mut self, precision: u32) -> Result<Self> {
        self.fractional_precision = precision;
        self.validate()?;
        Ok(self)
    }

    #[inline]
    pub fn with_font_size(mut self, font_size: f64) -> Self {
        self.font_size = font_size;
        self
    }

    #[inline]
    pub fn with_font(mut self, font: impl Into<String>) -> Self {
        self.font = font.into();
        self
    }

    #[inline]
    pub fn with_font_style(mut self, style: FontStyle) -> Self {
        self.font_style = style;
        self
    }

    #[inline]
    pub fn with_head_type(mut self, head_type: HeadType) -> Self {
        self.head_type = head_type;
        self
    }

    #[inline]
    pub fn with_arrow_length(mut self, len: f64) -> Self {
        self.arrow_length = len;
        self
    }

    #[inline]
    pub fn with_line_width(mut self, width: f64) -> Self {
        self.line_width = width;
        self
    }

    #[inline]
    pub fn with_unit(mut self, unit: Unit) -> Self {
        self.unit = unit;
        self
    }

    #[inline]
    pub fn with_number_display(mut self, display: NumberDisplay) -> Self {
        self.number_display = display;
        self
    }

    #[inline]
    pub fn with_decimal_precision(mut self, precision: i32) -> Self {
        self.decimal_precision = precision;
        self
    }

    #[inline]
    pub fn with_display_units(mut self, display: bool) -> Self {
        self.display_units = display;
        self
    }

    #[inline]
    pub fn with_extension_gap(mut self, gap: f64) -> Self {
        self.extension_gap = gap;
        self
    }

    /// Returns `true` when metric length units are configured.
    #[inline]
    pub fn is_metric(&self) -> bool {
        matches!(self.unit, Unit::Mm | Unit::Cm | Unit::M | Unit::Mc)
    }

    /// Format a scalar matching Python's `round(number, decimal_precision)`
    /// (banker's rounding via `f64::round_ties_even`), supporting negative,
    /// zero, and positive precisions.
    pub fn round_to_str(&self, number: f64) -> String {
        if self.decimal_precision > 0 {
            let factor = 10_f64.powi(self.decimal_precision);
            let rounded = (number * factor).round_ties_even() / factor;
            let cleaned = if rounded == 0.0 { 0.0 } else { rounded };
            format!("{cleaned:.*}", self.decimal_precision as usize)
        } else {
            let factor = 10_f64.powi(-self.decimal_precision);
            let rounded = (number / factor).round_ties_even() * factor;
            let val = if rounded == 0.0 { 0 } else { rounded as i64 };
            val.to_string()
        }
    }

    /// Format a raw measurement value with units, tolerances, and decimal/fractional
    /// display matching upstream `Drafting._number_with_units`.
    pub fn number_with_units(
        &self,
        number: f64,
        tolerance: Option<ToleranceSpec>,
        display_units: Option<bool>,
    ) -> String {
        let qualified_display_units = display_units.unwrap_or(if tolerance.is_none() {
            self.display_units
        } else {
            false
        });
        let unit_str = if qualified_display_units {
            if self.is_metric() {
                "mm"
            } else {
                "\""
            }
        } else {
            ""
        };
        let tolerance_str = match tolerance {
            None => String::new(),
            Some(ToleranceSpec::Symmetric(tol)) => {
                format!(" ±{}", self.number_with_units(tol, None, None))
            }
            Some(ToleranceSpec::Asymmetric(upper, lower)) => format!(
                " +{} -{}",
                self.number_with_units(upper, None, Some(false)),
                self.number_with_units(lower, None, None)
            ),
        };

        if self.is_metric() || self.number_display == NumberDisplay::Decimal {
            let scale = if self.is_metric() { MM } else { IN };
            let measurement = self.round_to_str(number / scale);
            format!("{measurement}{unit_str}{tolerance_str}")
        } else {
            let inches = number / IN;
            let mut whole = inches.floor() as i64;
            let fp = self.fractional_precision as u64;
            let mut num = ((inches - whole as f64) * fp as f64).round_ties_even() as u64;
            if num == fp {
                whole += 1;
                num = 0;
            }
            let g = gcd_u64(num, fp);
            let s_num = num / g;
            let s_den = fp / g;
            if s_num == 0 {
                format!("{whole}{unit_str}{tolerance_str}")
            } else if whole == 0 {
                format!("{s_num}/{s_den}{unit_str}{tolerance_str}")
            } else {
                format!("{whole} {s_num}/{s_den}{unit_str}{tolerance_str}")
            }
        }
    }

    /// Normalize a [`PathInput`] into a [`PathGeometry`] (`Edge` or `Wire`).
    pub fn process_path(path: PathInput) -> Result<PathGeometry> {
        match path {
            PathInput::Edge(e) => Ok(PathGeometry::Edge(e)),
            PathInput::Wire(w) => Ok(PathGeometry::Wire(w)),
            PathInput::Points(pts) => {
                if pts.len() < 2 {
                    return Err(B123dError::invalid_argument(
                        "path requires at least 2 points",
                    ));
                }
                if pts.len() == 2 {
                    Ok(PathGeometry::Edge(Edge::make_line(pts[0], pts[1])?))
                } else {
                    Ok(PathGeometry::Wire(Wire::make_polygon(&pts, false)?))
                }
            }
        }
    }

    /// Resolve the label string for a dimension path.
    pub fn label_to_str(
        &self,
        label: Option<&str>,
        path: &PathGeometry,
        label_angle: bool,
        tolerance: Option<ToleranceSpec>,
    ) -> Result<String> {
        if let Some(custom) = label {
            return Ok(custom.to_owned());
        }
        let line_length = path.length()?;
        if label_angle {
            let edges = path.edges()?;
            let arc = edges
                .into_iter()
                .find(|e| e.geom_type().ok() == Some(GeomType::Circle))
                .ok_or_else(|| {
                    B123dError::invalid_argument(
                        "label_angle requested but the path is not part of a circle",
                    )
                })?;
            let radius = Mixin1D::radius(&arc)?;
            let arc_deg = 360.0 * line_length / (2.0 * PI * radius);
            Ok(format!("{}°", self.round_to_str(arc_deg)))
        } else {
            Ok(self.number_with_units(line_length, tolerance, None))
        }
    }

    /// Compute the XY placement [`Location`] for a sketch object along `path`.
    pub fn sketch_location(path: &PathGeometry, u_value: f64, flip: bool) -> Result<Location> {
        let angle = path.tangent_angle_at(u_value)? + if flip { 180.0 } else { 0.0 };
        let pos = path.position_at_extrapolated(u_value)?;
        Location::from_position_direction_angle(pos, Vector::Z, angle)
    }
}

/// Deprecated alias for [`Drafting`] (mirrors upstream `drafting.Draft`).
#[deprecated(note = "Draft is deprecated; use Drafting instead.")]
pub type Draft = Drafting;

// ---------------------------------------------------------------------------
// DimensionLine
// ---------------------------------------------------------------------------

/// Sketch object representing a dimension line with arrows and a label laid out
/// using upstream's three-case placement rules (inside, outside arrows, or
/// outside arrows + outside label).
#[derive(Clone, Debug)]
pub struct DimensionLine {
    /// Measured length of the dimension path.
    pub dimension: f64,
    /// Resolved label text string.
    pub label_str: String,
    /// Combination mode when added to a [`BuildSketch`].
    pub mode: Mode,
    /// Resulting 2D [`Sketch`].
    pub sketch: Sketch,
}

impl DimensionLine {
    /// Construct a [`DimensionLine`] along `path`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        path: impl Into<PathInput>,
        draft: &Drafting,
        avoid_sketch: Option<&Sketch>,
        label: Option<&str>,
        arrows: (bool, bool),
        tolerance: Option<ToleranceSpec>,
        label_angle: bool,
        mode: Mode,
    ) -> Result<Self> {
        draft.validate()?;
        let path_input = path.into();
        if let PathInput::Points(ref pts) = path_input {
            if pts.len() > 2 {
                return Err(B123dError::invalid_argument(
                    "Only two points are allowed for dimension lines",
                ));
            }
        }
        let arrow_count = usize::from(arrows.0) + usize::from(arrows.1);
        if arrow_count == 0 {
            return Err(B123dError::invalid_argument(
                "No output - no arrows selected",
            ));
        }

        let path_obj = Drafting::process_path(path_input)?;
        let path_length = path_obj.length()?;
        let label_str = draft.label_to_str(label, &path_obj, label_angle, tolerance)?;

        let label_sketch = render_label_sketch(
            &label_str,
            draft.font_size,
            &draft.font,
            draft.font_style,
            Align::Center,
            Align::Center,
        )?;
        let label_length = label_sketch.bounding_box().size().x;

        let mut shaft_length = (path_length - label_length) / 2.0 - draft.pad_around_text;
        let arrows_inside = label_length + (arrow_count as f64) * draft.arrow_length < path_length
            && shaft_length > draft.arrow_length / 2.0;

        let shaft_pair = if arrows_inside {
            [
                path_obj.trim(0.0, shaft_length / path_length)?,
                path_obj.trim(1.0 - shaft_length / path_length, 1.0)?,
            ]
        } else {
            shaft_length = 2.0 * draft.arrow_length;
            let p0 = path_obj.position_at(0.0)?;
            let t0 = path_obj.tangent_at(0.0)?;
            let p1 = path_obj.position_at(1.0)?;
            let t1 = path_obj.tangent_at(1.0)?;
            [
                PathGeometry::Edge(Edge::make_line(p0, p0 - t0 * shaft_length)?),
                PathGeometry::Edge(Edge::make_line(p1 + t1 * shaft_length, p1)?),
            ]
        };

        let mut shapes: Vec<Shape> = Vec::new();
        for (i, shaft) in shaft_pair.iter().enumerate() {
            let include = if i == 0 { arrows.0 } else { arrows.1 };
            if !include {
                continue;
            }
            let shaft_pt = shaft.position_at(i as f64)?;
            let path_pt = path_obj.position_at(i as f64)?;
            let flip_head = !shaft_pt.approx_eq(path_pt, TOLERANCE) == (i == 1);
            let arrow = Arrow::from_path(
                draft.arrow_length,
                shaft,
                draft.line_width,
                flip_head,
                draft.head_type,
                Mode::Private,
            )?;
            shapes.push(arrow.sketch.into_shape());
        }

        // Candidate label positions (middle, beyond end, beyond start).
        let overage = shaft_length + draft.pad_around_text + label_length / 2.0;
        let mut label_u_values = vec![1.0 + overage / path_length, -overage / path_length];
        if !arrows.1 {
            label_u_values.reverse();
        }
        if arrows_inside || label_length <= path_length {
            label_u_values.insert(0, 0.5);
        }

        let mut best_label: Option<(f64, Shape)> = None;
        for u_val in label_u_values {
            let tan = path_obj.tangent_at(u_val)?;
            let flip_label = tan.x < 0.0 && tan.y.abs() <= TOLERANCE
                || tan.get_angle(Vector::X) > 90.0 && tan.y < 0.0;
            let loc = Drafting::sketch_location(&path_obj, u_val, flip_label)?;
            let placed = label_sketch.as_shape().located(loc)?;

            let overlap_area = match avoid_sketch {
                Some(sk) if !sk.is_empty() => placed
                    .intersect(sk.as_shape())
                    .map(|s| s.area())
                    .unwrap_or(0.0),
                _ => 0.0,
            };

            let replace = match best_label {
                None => true,
                Some((best_area, _)) => overlap_area + TOLERANCE < best_area,
            };
            if replace {
                best_label = Some((overlap_area, placed));
            }
            if overlap_area <= TOLERANCE {
                break;
            }
        }

        if let Some((_, placed_label)) = best_label {
            shapes.push(placed_label);
        }

        let sketch = Sketch::from_shapes(shapes)?;
        Ok(Self {
            dimension: path_length,
            label_str,
            mode,
            sketch,
        })
    }

    #[inline]
    pub fn bounding_box(&self) -> BoundBox {
        self.sketch.bounding_box()
    }

    #[inline]
    pub fn as_sketch(&self) -> &Sketch {
        &self.sketch
    }

    #[inline]
    pub fn into_sketch(self) -> Sketch {
        self.sketch
    }
}

impl BuilderObject<BuildSketch> for DimensionLine {
    type Built = Sketch;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn build_local(&self) -> Result<Self::Built> {
        Ok(self.sketch.clone())
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// ExtensionLine
// ---------------------------------------------------------------------------

/// Sketch object representing a dimension line with two extension lines offset
/// outward from a part edge or curve.
#[derive(Clone, Debug)]
pub struct ExtensionLine {
    /// Measured length of the (possibly projected) dimension path.
    pub dimension: f64,
    /// Resolved label text string.
    pub label_str: String,
    /// Combination mode when added to a [`BuildSketch`].
    pub mode: Mode,
    /// Resulting 2D [`Sketch`].
    pub sketch: Sketch,
}

impl ExtensionLine {
    /// Construct an [`ExtensionLine`] offsetting `border` by `offset` (scalar
    /// signed distance or explicit XY displacement vector).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        border: impl Into<PathInput>,
        offset: impl Into<OffsetSpec>,
        draft: &Drafting,
        avoid_sketch: Option<&Sketch>,
        label: Option<&str>,
        arrows: (bool, bool),
        tolerance: Option<ToleranceSpec>,
        label_angle: bool,
        measurement_direction: Option<Vector>,
        mode: Mode,
    ) -> Result<Self> {
        Self::build_inner(
            border.into(),
            offset.into(),
            draft,
            avoid_sketch,
            label,
            arrows,
            tolerance,
            label_angle,
            measurement_direction,
            mode,
        )
    }

    /// Construct an [`ExtensionLine`] offsetting `border` by scalar `offset`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_scalar(
        border: impl Into<PathInput>,
        offset: f64,
        draft: &Drafting,
        avoid_sketch: Option<&Sketch>,
        label: Option<&str>,
        arrows: (bool, bool),
        tolerance: Option<ToleranceSpec>,
        label_angle: bool,
        measurement_direction: Option<Vector>,
        mode: Mode,
    ) -> Result<Self> {
        Self::build_inner(
            border.into(),
            OffsetSpec::Scalar(offset),
            draft,
            avoid_sketch,
            label,
            arrows,
            tolerance,
            label_angle,
            measurement_direction,
            mode,
        )
    }

    /// Construct an [`ExtensionLine`] offsetting `border` by XY vector `offset`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_vector(
        border: impl Into<PathInput>,
        offset: Vector,
        draft: &Drafting,
        avoid_sketch: Option<&Sketch>,
        label: Option<&str>,
        arrows: (bool, bool),
        tolerance: Option<ToleranceSpec>,
        label_angle: bool,
        measurement_direction: Option<Vector>,
        mode: Mode,
    ) -> Result<Self> {
        Self::build_inner(
            border.into(),
            OffsetSpec::Vector(offset),
            draft,
            avoid_sketch,
            label,
            arrows,
            tolerance,
            label_angle,
            measurement_direction,
            mode,
        )
    }

    /// Construct an [`ExtensionLine`] from any [`OffsetSpec`].
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        border: impl Into<PathInput>,
        offset: impl Into<OffsetSpec>,
        draft: &Drafting,
        avoid_sketch: Option<&Sketch>,
        label: Option<&str>,
        arrows: (bool, bool),
        tolerance: Option<ToleranceSpec>,
        label_angle: bool,
        measurement_direction: Option<Vector>,
        mode: Mode,
    ) -> Result<Self> {
        Self::build_inner(
            border.into(),
            offset.into(),
            draft,
            avoid_sketch,
            label,
            arrows,
            tolerance,
            label_angle,
            measurement_direction,
            mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_inner(
        border: PathInput,
        offset: OffsetSpec,
        draft: &Drafting,
        avoid_sketch: Option<&Sketch>,
        label: Option<&str>,
        arrows: (bool, bool),
        tolerance: Option<ToleranceSpec>,
        label_angle: bool,
        measurement_direction: Option<Vector>,
        mode: Mode,
    ) -> Result<Self> {
        draft.validate()?;
        let (scalar_opt, vector_opt) = match offset {
            OffsetSpec::Scalar(s) => {
                if s == 0.0 {
                    return Err(B123dError::invalid_argument(
                        "A dimension line should be used if offset is 0",
                    ));
                }
                (Some(s), None)
            }
            OffsetSpec::Vector(v) => {
                if v.length() < TOLERANCE {
                    return Err(B123dError::invalid_argument(
                        "offset vector must be non-zero",
                    ));
                }
                if v.z.abs() > TOLERANCE {
                    return Err(B123dError::invalid_argument(
                        "offset vector must lie in the drawing (XY) plane",
                    ));
                }
                (None, Some(Vector::new(v.x, v.y, 0.0)))
            }
        };

        let object_to_measure = Drafting::process_path(border)?;
        let p0 = object_to_measure.position_at(0.0)?;
        let p1 = object_to_measure.position_at(1.0)?;
        if p0.approx_eq(p1, TOLERANCE) {
            return Err(B123dError::invalid_argument(
                "Start and end points of border must be different.",
            ));
        }

        let meas_dir = match measurement_direction {
            Some(md) => {
                if md.length() < TOLERANCE {
                    return Err(B123dError::invalid_argument(
                        "measurement_direction must be non-zero",
                    ));
                }
                if md.z.abs() > TOLERANCE {
                    return Err(B123dError::invalid_argument(
                        "measurement_direction must lie in the drawing (XY) plane",
                    ));
                }
                Some(Vector::new(md.x, md.y, 0.0))
            }
            None => vector_opt.map(|ov| ov.cross(Vector::Z)),
        };

        let object_to_dimension = match meas_dir {
            Some(md) => {
                let span = p1 - p0;
                let extent = span.project_to_line(md);
                if extent.length() < TOLERANCE {
                    return Err(B123dError::invalid_argument(
                        "border has no extent along the measurement direction; the dimension would be degenerate",
                    ));
                }
                PathGeometry::Edge(Edge::make_line(p0, p0 + extent)?)
            }
            None => object_to_measure.clone(),
        };

        // Match upstream `Edge.offset_2d` sign convention:
        // positive offset shifts toward `Z × dir` (left of edge); wait —
        // upstream `side_lut = {1: Side.RIGHT, -1: Side.LEFT}` gives `offset = -10`
        // shifting upward (+Y) on a horizontal +X edge!
        let signed_offset = match (scalar_opt, vector_opt) {
            (Some(s), None) => s,
            (None, Some(ov)) => {
                let d0 = object_to_dimension.position_at(0.0)?;
                let d1 = object_to_dimension.position_at(1.0)?;
                let path_dir = (d1 - d0).try_normalized()?;
                let dot_tol = OFFSET_ANGULAR_TOL_DEGREES.to_radians().sin();
                if ov.normalized().dot(path_dir).abs() > dot_tol {
                    return Err(B123dError::invalid_argument(
                        "offset vector must be perpendicular to the dimension line",
                    ));
                }
                let right_normal = path_dir.cross(Vector::Z);
                let side_dot = ov.dot(right_normal);
                ov.length().copysign(side_dot)
            }
            _ => unreachable!(),
        };

        // `Edge::offset_2d` offsets along `Z × dir` (left normal) for positive distance,
        // so negate `signed_offset` to match upstream `side_lut = {1: RIGHT, -1: LEFT}`.
        let dimension_path = object_to_dimension.offset_2d(-signed_offset)?;
        let dimension_label_str = match label {
            Some(custom) => custom.to_owned(),
            None => draft.label_to_str(None, &object_to_dimension, label_angle, tolerance)?,
        };

        // Build the two extension lines, flipping endpoint pairing if reversed.
        let mut ext_lines = [
            Edge::make_line(
                object_to_measure.position_at(0.0)?,
                dimension_path.position_at(0.0)?,
            )?,
            Edge::make_line(
                object_to_measure.position_at(1.0)?,
                dimension_path.position_at(1.0)?,
            )?,
        ];
        if (Mixin1D::length(&ext_lines[0])? - signed_offset.abs()).abs() > 1e-4
            && meas_dir.is_none()
        {
            ext_lines = [
                Edge::make_line(
                    object_to_measure.position_at(0.0)?,
                    dimension_path.position_at(1.0)?,
                )?,
                Edge::make_line(
                    object_to_measure.position_at(1.0)?,
                    dimension_path.position_at(0.0)?,
                )?,
            ];
        }

        let mut shapes: Vec<Shape> = Vec::new();
        for ext_edge in &ext_lines {
            let tan0 = Mixin1D::tangent_at(ext_edge, 0.0, PositionMode::Parameter)?;
            let shifted = Edge::try_from(
                ext_edge
                    .as_shape()
                    .moved(Location::from_position(tan0 * draft.extension_gap))?,
            )?;
            let face = ribbon_edge(&shifted, draft.line_width)?;
            shapes.push(face.into_shape());
        }

        let dim_input = match dimension_path {
            PathGeometry::Edge(e) => PathInput::Edge(e),
            PathGeometry::Wire(w) => PathInput::Wire(w),
        };
        let d_line = DimensionLine::new(
            dim_input,
            draft,
            avoid_sketch,
            Some(&dimension_label_str),
            arrows,
            tolerance,
            label_angle,
            Mode::Private,
        )?;
        shapes.extend(
            d_line
                .sketch
                .faces()
                .into_vec()
                .into_iter()
                .map(Face::into_shape),
        );

        let sketch = Sketch::from_shapes(shapes)?;
        Ok(Self {
            dimension: d_line.dimension,
            label_str: d_line.label_str,
            mode,
            sketch,
        })
    }

    #[inline]
    pub fn bounding_box(&self) -> BoundBox {
        self.sketch.bounding_box()
    }

    #[inline]
    pub fn as_sketch(&self) -> &Sketch {
        &self.sketch
    }

    #[inline]
    pub fn into_sketch(self) -> Sketch {
        self.sketch
    }
}

impl BuilderObject<BuildSketch> for ExtensionLine {
    type Built = Sketch;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn build_local(&self) -> Result<Self::Built> {
        Ok(self.sketch.clone())
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// TechnicalDrawing
// ---------------------------------------------------------------------------

/// Technical drawing border with external frame, grid ticks, alphanumeric grid
/// labels, and title block sized from [`b123d_core::enums::PageSize`].
#[derive(Clone, Debug)]
pub struct TechnicalDrawing {
    pub designed_by: String,
    pub design_date: String,
    pub page_size: PageSize,
    pub title: String,
    pub sub_title: String,
    pub drawing_number: String,
    pub sheet_number: Option<u32>,
    pub drawing_scale: f64,
    pub nominal_text_size: f64,
    pub line_width: f64,
    pub mode: Mode,
    pub sketch: Sketch,
}

impl TechnicalDrawing {
    /// Page margin around the outer border (`5 mm`).
    pub const MARGIN: f64 = 5.0 * MM;

    /// Look up landscape `(width_mm, height_mm)` for `page_size`.
    #[inline]
    pub const fn page_dimensions(page_size: PageSize) -> (f64, f64) {
        page_size.dimensions_mm()
    }

    /// Build a [`TechnicalDrawing`] with default metadata and today's ISO date.
    pub fn new(page_size: PageSize) -> Result<Self> {
        Self::build(
            "build123d",
            None,
            page_size,
            "Title",
            "Sub Title",
            "B3D-1",
            None,
            1.0,
            10.0,
            0.5,
            Mode::Add,
        )
    }

    /// Build a customized [`TechnicalDrawing`] matching upstream `drafting.TechnicalDrawing`.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        designed_by: impl Into<String>,
        design_date: Option<&str>,
        page_size: PageSize,
        title: impl Into<String>,
        sub_title: impl Into<String>,
        drawing_number: impl Into<String>,
        sheet_number: Option<u32>,
        drawing_scale: f64,
        nominal_text_size: f64,
        line_width: f64,
        mode: Mode,
    ) -> Result<Self> {
        let designed_by = designed_by.into();
        let design_date = design_date
            .map(str::to_owned)
            .unwrap_or_else(today_iso_date);
        let title = title.into();
        let sub_title = sub_title.into();
        let drawing_number = drawing_number.into();

        let (page_w, _page_h) = Self::page_dimensions(page_size);
        let frame_width = page_w - 2.0 * Self::MARGIN - 2.0 * nominal_text_size;
        let frame_height = 2.0 * frame_width / 3.0;

        let frame_wire = Wire::make_polygon(
            &[
                Vector::new(-frame_width / 2.0, frame_height / 2.0, 0.0),
                Vector::new(frame_width / 2.0, frame_height / 2.0, 0.0),
                Vector::new(frame_width / 2.0, -frame_height / 2.0, 0.0),
                Vector::new(-frame_width / 2.0, -frame_height / 2.0, 0.0),
            ],
            true,
        )?;
        let mut faces: Vec<Face> =
            trace_edges_to_faces(&frame_wire.edges()?.into_vec(), line_width)?;

        // Perimeter tick marks (skipping corners 0, 6, 10, 16).
        let mut tick_edges = Vec::with_capacity(16);
        for i in 0..20 {
            if matches!(i, 0 | 6 | 10 | 16) {
                continue;
            }
            let u = (i as f64) / 20.0;
            let pos = Mixin1D::position_at(&frame_wire, u, PositionMode::Parameter)?;
            let ang =
                Mixin1D::tangent_angle_at(&frame_wire, u, PositionMode::Parameter, Plane::xy())?
                    + 90.0;
            let dir = Vector::from_polar(nominal_text_size, ang);
            tick_edges.push(Edge::make_line(pos, pos + dir)?);
        }
        faces.extend(trace_edges_to_faces(&tick_edges, line_width)?);

        // Numeric grid labels (1..=4) along left and right edges.
        let y_centers = [-3.0 / 8.0, -1.0 / 8.0, 1.0 / 8.0, 3.0 / 8.0];
        let mut label_shapes: Vec<Shape> = Vec::new();
        for (idx, &yc) in y_centers.iter().enumerate() {
            let txt = (idx + 1).to_string();
            let glyph = render_label_sketch(
                &txt,
                nominal_text_size,
                "Arial",
                FontStyle::Regular,
                Align::Center,
                Align::Center,
            )?;
            for x_idx in [-0.5, 0.5] {
                let p = Vector::new(
                    x_idx * (frame_width + 1.5 * nominal_text_size),
                    yc * frame_height,
                    0.0,
                );
                label_shapes.push(glyph.as_shape().moved(Location::from_position(p))?);
            }
        }

        // Letter grid labels (F..=A) along top and bottom edges.
        let x_centers = [
            -5.0 / 12.0,
            -3.0 / 12.0,
            -1.0 / 12.0,
            1.0 / 12.0,
            3.0 / 12.0,
            5.0 / 12.0,
        ];
        for (lbl, &xc) in ["F", "E", "D", "C", "B", "A"].iter().zip(x_centers.iter()) {
            let glyph = render_label_sketch(
                lbl,
                nominal_text_size,
                "Arial",
                FontStyle::Regular,
                Align::Center,
                Align::Center,
            )?;
            for y_idx in [-0.5, 0.5] {
                let p = Vector::new(
                    xc * frame_width,
                    y_idx * (frame_height + 1.5 * nominal_text_size),
                    0.0,
                );
                label_shapes.push(glyph.as_shape().moved(Location::from_position(p))?);
            }
        }

        // Title block lines (lower-right quadrant).
        let bf_pnt1 = Vector::new(0.0, -frame_height / 2.0, 0.0);
        let bf_pnt2 = Vector::new(frame_width / 2.0, -frame_height / 4.0, 0.0);
        let tb_h = bf_pnt2.y - bf_pnt1.y;
        let tb_w = bf_pnt2.x - bf_pnt1.x;
        let tb_edges = vec![
            Edge::make_line(bf_pnt1, Vector::new(bf_pnt1.x, bf_pnt2.y, 0.0))?,
            Edge::make_line(Vector::new(bf_pnt1.x, bf_pnt2.y, 0.0), bf_pnt2)?,
            Edge::make_line(
                Vector::new(bf_pnt1.x, bf_pnt1.y + tb_h / 3.0, 0.0),
                Vector::new(bf_pnt2.x, bf_pnt1.y + tb_h / 3.0, 0.0),
            )?,
            Edge::make_line(
                Vector::new(bf_pnt1.x, bf_pnt1.y + 2.0 * tb_h / 3.0, 0.0),
                Vector::new(bf_pnt2.x, bf_pnt1.y + 2.0 * tb_h / 3.0, 0.0),
            )?,
            Edge::make_line(
                Vector::new(bf_pnt1.x + tb_w / 3.0, bf_pnt2.y, 0.0),
                Vector::new(bf_pnt1.x + tb_w / 3.0, bf_pnt1.y, 0.0),
            )?,
            Edge::make_line(
                Vector::new(bf_pnt1.x + 2.0 * tb_w / 3.0, bf_pnt1.y, 0.0),
                Vector::new(bf_pnt1.x + 2.0 * tb_w / 3.0, bf_pnt1.y + tb_h / 3.0, 0.0),
            )?,
        ];
        faces.extend(trace_edges_to_faces(&tb_edges, line_width)?);

        // Title block text entries.
        let t_x1 = bf_pnt1.x + nominal_text_size / 5.0;
        let t_x2 = t_x1 + frame_width / 6.0;
        let t_x3 = t_x1 + 2.0 * frame_width / 6.0;
        let y_at = |frac: f64| bf_pnt1.y + frac * tb_h;

        let mut text_items: Vec<(&str, f64, f64, f64)> = vec![
            (
                "DESIGNED BY:",
                nominal_text_size / 3.0,
                t_x1,
                y_at(11.0 / 12.0),
            ),
            (
                &designed_by,
                nominal_text_size / 2.0,
                t_x1,
                y_at(9.0 / 12.0),
            ),
            ("DATE:", nominal_text_size / 3.0, t_x1, y_at(7.0 / 12.0)),
            (
                &design_date,
                nominal_text_size / 2.0,
                t_x1,
                y_at(5.0 / 12.0),
            ),
            ("SCALE:", nominal_text_size / 3.0, t_x1, y_at(3.0 / 12.0)),
            (&title, nominal_text_size, t_x2, y_at(10.0 / 12.0)),
            (&sub_title, nominal_text_size, t_x2, y_at(6.0 / 12.0)),
            (
                "DRAWING NUMBER:",
                nominal_text_size / 3.0,
                t_x2,
                y_at(3.0 / 12.0),
            ),
            (
                &drawing_number,
                nominal_text_size / 2.0,
                t_x2,
                y_at(1.0 / 12.0),
            ),
            ("SHEET:", nominal_text_size / 3.0, t_x3, y_at(3.0 / 12.0)),
        ];
        let scale_text = format!("1:{drawing_scale}");
        text_items.push((&scale_text, nominal_text_size / 2.0, t_x1, y_at(1.0 / 12.0)));
        let sheet_text = sheet_number.map(|n| n.to_string());
        if let Some(ref st) = sheet_text {
            text_items.push((st.as_str(), nominal_text_size / 2.0, t_x3, y_at(1.0 / 12.0)));
        }

        for (txt, size, x, y) in text_items {
            if txt.is_empty() {
                continue;
            }
            let glyph = render_label_sketch(
                txt,
                size,
                "Arial",
                FontStyle::Regular,
                Align::Min,
                Align::Center,
            )?;
            label_shapes.push(
                glyph
                    .as_shape()
                    .moved(Location::from_position(Vector::new(x, y, 0.0)))?,
            );
        }

        let mut all_shapes: Vec<Shape> = faces.into_iter().map(Face::into_shape).collect();
        all_shapes.extend(label_shapes);
        let sketch = Sketch::from_shapes(all_shapes)?;

        Ok(Self {
            designed_by,
            design_date,
            page_size,
            title,
            sub_title,
            drawing_number,
            sheet_number,
            drawing_scale,
            nominal_text_size,
            line_width,
            mode,
            sketch,
        })
    }

    #[inline]
    pub fn bounding_box(&self) -> BoundBox {
        self.sketch.bounding_box()
    }

    #[inline]
    pub fn as_sketch(&self) -> &Sketch {
        &self.sketch
    }

    #[inline]
    pub fn into_sketch(self) -> Sketch {
        self.sketch
    }
}

impl BuilderObject<BuildSketch> for TechnicalDrawing {
    type Built = Sketch;
    const APPLIES_TO: &'static [BuilderTag] = SKETCH_APPLIES_TO;

    fn build_local(&self) -> Result<Self::Built> {
        Ok(self.sketch.clone())
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// Unit tests (mirrors upstream `test_drafting.py`)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn metric() -> Drafting {
        Drafting::new()
            .with_font_size(3.0)
            .with_arrow_length(3.0)
            .with_line_width(0.25)
            .with_unit(Unit::Mm)
            .with_number_display(NumberDisplay::Decimal)
            .with_decimal_precision(2)
            .with_extension_gap(2.0)
    }

    #[test]
    #[allow(clippy::approx_constant)]
    fn drafting_validation_and_number_formatting() {
        assert!(Drafting::new().with_fractional_precision(37).is_err());

        let m = Drafting::new();
        assert_eq!(m.number_with_units(3.141, None, None), "3.14mm");
        assert_eq!(m.number_with_units(3.149, None, None), "3.15mm");
        assert_eq!(m.number_with_units(0.0, None, None), "0.00mm");
        assert_eq!(
            m.number_with_units(3.14, Some(ToleranceSpec::Symmetric(0.01)), None),
            "3.14 ±0.01mm"
        );
        assert_eq!(
            m.number_with_units(3.14, Some(ToleranceSpec::Asymmetric(0.01, 0.0)), None),
            "3.14 +0.01 -0.00mm"
        );

        let whole = Drafting::new().with_decimal_precision(-1);
        assert_eq!(whole.number_with_units(314.1, None, None), "310mm");

        let imp_dec = Drafting::new().with_unit(Unit::In);
        assert_eq!(
            imp_dec.number_with_units((5.0 / 8.0) * IN, None, None),
            "0.62\""
        );

        let mut imp_frac = Drafting::new()
            .with_unit(Unit::In)
            .with_number_display(NumberDisplay::Fraction)
            .with_fractional_precision(64)
            .unwrap();
        assert_eq!(
            imp_frac.number_with_units((5.0 / 8.0) * IN, None, None),
            "5/8\""
        );
        assert_eq!(imp_frac.number_with_units(PI * IN, None, None), "3 9/64\"");
        imp_frac.fractional_precision = 16;
        assert_eq!(imp_frac.number_with_units(PI * IN, None, None), "3 1/8\"");

        // Whole fraction carry-over
        imp_frac.fractional_precision = 64;
        assert_eq!(imp_frac.number_with_units(18.0 * IN, None, None), "18\"");
        assert_eq!(imp_frac.number_with_units(17.999 * IN, None, None), "18\"");
        assert_eq!(imp_frac.number_with_units(0.999 * IN, None, None), "1\"");
        assert_eq!(imp_frac.number_with_units(0.001 * IN, None, None), "0\"");
        assert_eq!(imp_frac.number_with_units(0.0, None, None), "0\"");
    }

    #[test]
    fn label_to_str_angle() {
        let d = Drafting::new().with_decimal_precision(0);
        let line = PathGeometry::Edge(Edge::make_line((0.0, 0.0, 0.0), (100.0, 0.0, 0.0)).unwrap());
        assert!(d.label_to_str(None, &line, true, None).is_err());

        let arc = PathGeometry::Edge(Edge::make_circle(100.0, Plane::xy(), 0.0, 30.0).unwrap());
        assert_eq!(d.label_to_str(None, &arc, true, None).unwrap(), "30°");
    }

    #[test]
    fn arrowhead_and_arrow_types() {
        let curved = ArrowHead::new(10.0, HeadType::Curved, 0.0, Mode::Add).unwrap();
        let circle_edges = curved
            .sketch
            .edges()
            .into_vec()
            .into_iter()
            .filter(|e| e.geom_type().ok() == Some(GeomType::Circle))
            .count();
        assert_eq!(circle_edges, 2);
        assert!((curved.bounding_box().size().x - 10.0).abs() < 1e-4);

        let straight = ArrowHead::new(10.0, HeadType::Straight, 0.0, Mode::Add).unwrap();
        let straight_circles = straight
            .sketch
            .edges()
            .into_vec()
            .into_iter()
            .filter(|e| e.geom_type().ok() == Some(GeomType::Circle))
            .count();
        assert_eq!(straight_circles, 0);
        assert!((straight.bounding_box().size().x - 10.0).abs() < 1e-4);

        let filleted = ArrowHead::new(10.0, HeadType::Filleted, 0.0, Mode::Add).unwrap();
        assert!(filleted.bounding_box().size().x < 10.0);

        let shaft = Edge::make_line((0.0, 0.0), (50.0, 0.0)).unwrap();
        let arrow = Arrow::from_edge(3.0, &shaft, 0.5, true, HeadType::Curved, Mode::Add).unwrap();
        assert!(!arrow.sketch.faces().is_empty());
    }

    #[test]
    fn dimension_line_layouts_and_errors() {
        let m = metric();

        // Standard inside layout
        let d_line = DimensionLine::new(
            [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0)],
            &m,
            None,
            None,
            (true, true),
            None,
            false,
            Mode::Add,
        )
        .unwrap();
        assert!((d_line.dimension - 100.0).abs() < 1e-5);
        assert_eq!(d_line.label_str, "100.00mm");
        assert!((d_line.bounding_box().max().x - 100.0).abs() < 1e-4);

        // Three points rejected
        assert!(DimensionLine::new(
            vec![(0.0, 0.0, 0.0), (50.0, 0.0, 0.0), (50.0, 50.0, 0.0)],
            &m,
            None,
            None,
            (true, true),
            None,
            false,
            Mode::Add,
        )
        .is_err());

        // No arrows rejected
        assert!(DimensionLine::new(
            [(0.0, 0.0), (5.0, 0.0)],
            &m,
            None,
            None,
            (false, false),
            None,
            false,
            Mode::Add,
        )
        .is_err());

        // Tolerance label
        let d_tol = DimensionLine::new(
            [(0.0, 0.0), (30.0, 0.0)],
            &m,
            None,
            None,
            (true, true),
            Some(ToleranceSpec::Asymmetric(0.1, 0.2)),
            false,
            Mode::Add,
        )
        .unwrap();
        assert_eq!(d_tol.label_str, "30.00 +0.10 -0.20mm");

        // Outside arrows
        let d_out = DimensionLine::new(
            [(0.0, 0.0), (15.0, 0.0)],
            &m,
            None,
            None,
            (true, true),
            None,
            false,
            Mode::Add,
        )
        .unwrap();
        assert!((d_out.bounding_box().size().x - (15.0 + 4.0 * m.arrow_length)).abs() < 1e-3);

        // Outside label
        let d_tiny = DimensionLine::new(
            [(0.0, 0.0), (5.0, 0.0)],
            &m,
            None,
            None,
            (true, true),
            None,
            false,
            Mode::Add,
        )
        .unwrap();
        assert!(d_tiny.bounding_box().size().x > 5.0 + 4.0 * m.arrow_length);

        // Obstacle avoidance pushes label past end
        let obstacle = Face::make_rect(
            40.0,
            10.0,
            &Plane::from_normal((50.0, 0.0, 0.0), Vector::Z).unwrap(),
        )
        .unwrap();
        let obs_sk = Sketch::from_face(obstacle);
        let d_avoid = DimensionLine::new(
            [(0.0, 0.0), (100.0, 0.0)],
            &m,
            Some(&obs_sk),
            None,
            (true, true),
            None,
            false,
            Mode::Add,
        )
        .unwrap();
        assert!(d_avoid.bounding_box().max().x > 100.0 + m.arrow_length);
    }

    #[test]
    fn extension_line_offsets_projections_and_errors() {
        let m = metric();
        let edge = Edge::make_line((0.0, 0.0), (40.0, 0.0)).unwrap();

        let ext = ExtensionLine::from_scalar(
            &edge,
            -10.0,
            &m,
            None,
            Some("99"),
            (true, true),
            None,
            false,
            None,
            Mode::Add,
        )
        .unwrap();
        assert_eq!(ext.label_str, "99");
        assert!((ext.dimension - 40.0).abs() < 1e-5);

        let by_vec = ExtensionLine::from_vector(
            &edge,
            Vector::new(0.0, 10.0, 0.0),
            &m,
            None,
            None,
            (true, true),
            None,
            false,
            None,
            Mode::Add,
        )
        .unwrap();
        let by_scalar = ExtensionLine::from_scalar(
            &edge,
            -10.0,
            &m,
            None,
            None,
            (true, true),
            None,
            false,
            None,
            Mode::Add,
        )
        .unwrap();
        assert!((by_vec.bounding_box().min().y - by_scalar.bounding_box().min().y).abs() < 1e-3);
        assert!((by_vec.bounding_box().max().y - by_scalar.bounding_box().max().y).abs() < 1e-3);

        // Diagonal projection
        let diag = Edge::make_line((100.0, 100.0), (200.0, 200.0)).unwrap();
        let proj = ExtensionLine::from_scalar(
            &diag,
            10.0,
            &m,
            None,
            None,
            (true, true),
            None,
            false,
            Some(Vector::new(1.0, 1.0, 0.0)),
            Mode::Add,
        )
        .unwrap();
        assert!((proj.dimension - 141.421_356).abs() < 1e-2);

        // Error cases
        assert!(ExtensionLine::from_scalar(
            &edge,
            0.0,
            &m,
            None,
            None,
            (true, true),
            None,
            false,
            None,
            Mode::Add
        )
        .is_err());
        assert!(ExtensionLine::from_vector(
            &edge,
            Vector::ZERO,
            &m,
            None,
            None,
            (true, true),
            None,
            false,
            None,
            Mode::Add
        )
        .is_err());
        assert!(ExtensionLine::from_vector(
            &edge,
            Vector::new(0.0, 10.0, 0.1),
            &m,
            None,
            None,
            (true, true),
            None,
            false,
            None,
            Mode::Add
        )
        .is_err());
        assert!(ExtensionLine::from_vector(
            &diag,
            Vector::new(5.0, 0.0, 0.0),
            &m,
            None,
            None,
            (true, true),
            None,
            false,
            Some(Vector::X),
            Mode::Add
        )
        .is_err());

        let full_circle = Edge::make_circle(50.0, Plane::xy(), 0.0, 360.0).unwrap();
        assert!(ExtensionLine::from_scalar(
            &full_circle,
            10.0,
            &m,
            None,
            None,
            (true, true),
            None,
            false,
            Some(Vector::Y),
            Mode::Add
        )
        .is_err());
    }

    #[test]
    fn technical_drawing_page_sizes_and_geometry() {
        assert_eq!(
            TechnicalDrawing::page_dimensions(PageSize::A4),
            (297.0, 210.0)
        );
        assert_eq!(
            TechnicalDrawing::page_dimensions(PageSize::A3),
            (420.0, 297.0)
        );

        let td = TechnicalDrawing::build(
            "build123d",
            Some("2023-09-17"),
            PageSize::A4,
            "Title",
            "Sub Title",
            "B3D-1",
            Some(1),
            1.0,
            10.0,
            0.5,
            Mode::Add,
        )
        .unwrap();
        let bb = td.bounding_box();
        assert!(bb.size().x > 280.0);
        assert!(bb.size().y > 195.0);
        assert!(td.sketch.faces().len() > 100);
    }
}
