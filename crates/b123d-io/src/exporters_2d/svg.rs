//! W3C SVG 2D exporter built on the `svg` crate.
//!
//! Mirrors upstream `build123d.exporters.ExportSVG`: supports layers with
//! fill/stroke color policies (`Inherit`, `None`, `Fixed`), line weights,
//! ANSI/ISO dash arrays, `viewBox` with margin and `fit_to_stroke`,
//! `scale(1,-1)` CAD-to-SVG Y-flip, and exact emission of lines, circles,
//! elliptical arcs, and Bézier/B-spline paths.

use std::f64::consts::{PI, TAU};
use std::io::Write;
use std::path::Path;

use b123d_core::enums::{GeomType, ShapeOrientation, ShapeType, Unit};
use b123d_core::geometry::{BoundBox, Color, Vector};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::{geom, shape_clean_gordon};
use b123d_topology::{Edge, Shape, Wire};
use svg::node::element::path::Data as PathData;
use svg::node::element::{
    Circle as SvgCircle, Group as SvgGroup, Line as SvgLine, Path as SvgPath,
};
use svg::Document as SvgDocument;

use crate::options::{LineType, ShapeExporter, SvgColorPolicy, SvgOptions};

/// Smallest curve length emitted for circle/ellipse SVG arc segments.
const MIN_ARC_LENGTH: f64 = 1e-6;

/// Threshold beyond which a point's Z coordinate is considered non-planar.
const NON_PLANAR_Z_TOL: f64 = 1e-6;

/// Tolerance used to detect closed full-turn circles/ellipses.
const FULL_TURN_TOL: f64 = 1e-9;

/// SVG primitive element collected inside a layer.
#[derive(Debug, Clone)]
enum SvgPrimitive {
    Line {
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        stroke: Option<Color>,
    },
    Circle {
        cx: f64,
        cy: f64,
        r: f64,
        fill: Option<Color>,
        stroke: Option<Color>,
    },
    Path {
        d: PathData,
        fill: Option<Color>,
        stroke: Option<Color>,
    },
}

/// Internal SVG layer state.
#[derive(Debug, Clone)]
struct SvgLayer {
    name: String,
    fill_policy: SvgColorPolicy,
    line_policy: SvgColorPolicy,
    line_weight: f64,
    line_type: LineType,
    elements: Vec<SvgPrimitive>,
}

/// Simplified path segment used when concatenating wires and faces.
#[derive(Debug, Clone)]
enum Seg {
    Line {
        p0: (f64, f64),
        p1: (f64, f64),
    },
    Arc {
        p0: (f64, f64),
        rx: f64,
        ry: f64,
        rotation_deg: f64,
        large_arc: bool,
        sweep: bool,
        p1: (f64, f64),
    },
    QuadBez {
        p0: (f64, f64),
        p1: (f64, f64),
        p2: (f64, f64),
    },
    CubicBez {
        p0: (f64, f64),
        p1: (f64, f64),
        p2: (f64, f64),
        p3: (f64, f64),
    },
}

impl Seg {
    fn start(&self) -> (f64, f64) {
        match *self {
            Seg::Line { p0, .. }
            | Seg::Arc { p0, .. }
            | Seg::QuadBez { p0, .. }
            | Seg::CubicBez { p0, .. } => p0,
        }
    }
}

/// 2D SVG exporter mirroring upstream `build123d.exporters.ExportSVG`.
pub struct ExportSVG {
    options: SvgOptions,
    layers: Vec<SvgLayer>,
    bounds: Option<BoundBox>,
    non_planar_point_count: usize,
}

impl ExportSVG {
    /// Create a new SVG exporter configured by `options`.
    pub fn new(options: SvgOptions) -> Result<Self> {
        options.validate()?;
        let default_layer = SvgLayer {
            name: String::new(),
            fill_policy: options.fill_color,
            line_policy: options.line_color,
            line_weight: options.line_weight,
            line_type: options.line_type,
            elements: Vec::new(),
        };
        Ok(Self {
            options,
            layers: vec![default_layer],
            bounds: None,
            non_planar_point_count: 0,
        })
    }

    /// Create an SVG exporter with default `Unit::Mm` settings.
    pub fn default_mm() -> Result<Self> {
        Self::new(SvgOptions::default())
    }

    /// Returns the number of points with `|z| > 1e-6` encountered on the last
    /// exported shape.
    #[inline]
    pub const fn non_planar_point_count(&self) -> usize {
        self.non_planar_point_count
    }

    /// Add a named SVG layer with explicit styling options.
    pub fn add_layer(
        &mut self,
        name: impl Into<String>,
        fill_color: SvgColorPolicy,
        line_color: SvgColorPolicy,
        line_weight_mm: f64,
        line_type: LineType,
    ) -> Result<&mut Self> {
        let name = name.into();
        if self.layers.iter().any(|l| l.name == name) {
            return Err(B123dError::invalid_argument(format!(
                "duplicate SVG layer name '{name}'"
            )));
        }
        if !line_weight_mm.is_finite() || line_weight_mm < 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "SVG line_weight must be finite and non-negative, got {line_weight_mm}"
            )));
        }
        self.layers.push(SvgLayer {
            name,
            fill_policy: fill_color,
            line_policy: line_color,
            line_weight: line_weight_mm,
            line_type,
            elements: Vec::new(),
        });
        Ok(self)
    }

    /// Add a [`Shape`] to `layer` (`""` targets the default layer).
    pub fn add_shape(
        &mut self,
        shape: &Shape,
        layer: &str,
        reverse_wires: bool,
    ) -> Result<&mut Self> {
        if shape.is_null() {
            return Err(B123dError::NullShape);
        }
        if shape.is_empty() {
            return Err(B123dError::invalid_argument(
                "cannot export empty shape to SVG",
            ));
        }

        let layer_idx = self
            .layers
            .iter()
            .position(|l| l.name == layer)
            .ok_or_else(|| B123dError::invalid_argument(format!("undefined SVG layer: {layer}")))?;

        let bb = shape.bounding_box()?;
        self.bounds = Some(match &self.bounds {
            Some(prev) => prev.add_bbox(&bb),
            None => bb,
        });

        let shape_color = shape.color;
        let fill_override = !matches!(self.layers[layer_idx].fill_policy, SvgColorPolicy::Inherit);
        let line_override = !matches!(self.layers[layer_idx].line_policy, SvgColorPolicy::Inherit);
        let mut elements = Vec::new();
        let mut non_planar = 0usize;

        // 1. Faces (preserve single-wire circles as <circle>, holes as compound <path>).
        for face in shape.faces() {
            let outer = face.outer_wire()?;
            let inner = face.inner_wires()?;
            let mut prim = if inner.is_empty() {
                self.wire_primitive(&outer, reverse_wires, &mut non_planar)?
            } else {
                let mut segs = self.wire_segments(&outer, reverse_wires, &mut non_planar)?;
                for hole in inner {
                    segs.extend(self.wire_segments(&hole, reverse_wires, &mut non_planar)?);
                }
                SvgPrimitive::Path {
                    d: segments_to_path_data(&segs),
                    fill: None,
                    stroke: None,
                }
            };
            if let Some(c) = shape_color {
                if !fill_override {
                    match &mut prim {
                        SvgPrimitive::Circle { fill, .. } | SvgPrimitive::Path { fill, .. } => {
                            *fill = Some(c);
                        }
                        SvgPrimitive::Line { .. } => {}
                    }
                }
            }
            elements.push(prim);
        }

        // 2. Loose wires not belonging to any face.
        let loose_wires = b123d_occt_sys::topo_ds::shape_explore(
            shape.as_occt(),
            ShapeType::Wire.to_occt_int(),
            ShapeType::Face.to_occt_int(),
        )
        .map_err(B123dError::occt)?;
        let nb_wires = b123d_occt_sys::topo_ds::compound_nb_children(&loose_wires);
        for i in 0..nb_wires {
            let raw = b123d_occt_sys::topo_ds::compound_get_child(&loose_wires, i)
                .map_err(B123dError::occt)?;
            if raw.is_null() {
                continue;
            }
            let wire = Wire::from_raw(raw);
            let mut prim = self.wire_primitive(&wire, reverse_wires, &mut non_planar)?;
            if let Some(c) = shape_color {
                if !line_override {
                    set_primitive_stroke(&mut prim, c);
                }
            }
            elements.push(prim);
        }

        // 3. Loose edges not belonging to any wire.
        let loose_edges = b123d_occt_sys::topo_ds::shape_explore(
            shape.as_occt(),
            ShapeType::Edge.to_occt_int(),
            ShapeType::Wire.to_occt_int(),
        )
        .map_err(B123dError::occt)?;
        let nb_edges = b123d_occt_sys::topo_ds::compound_nb_children(&loose_edges);
        for i in 0..nb_edges {
            let raw = b123d_occt_sys::topo_ds::compound_get_child(&loose_edges, i)
                .map_err(B123dError::occt)?;
            if raw.is_null() {
                continue;
            }
            let edge = Edge::from_raw(raw);
            let mut prim = self.edge_primitive(&edge, &mut non_planar)?;
            if let Some(c) = shape_color {
                if !line_override {
                    set_primitive_stroke(&mut prim, c);
                }
            }
            elements.push(prim);
        }

        self.non_planar_point_count = non_planar;
        self.layers[layer_idx].elements.extend(elements);
        Ok(self)
    }

    /// Add multiple [`Shape`]s to `layer`.
    pub fn add_shapes<'a>(
        &mut self,
        shapes: impl IntoIterator<Item = &'a Shape>,
        layer: &str,
        reverse_wires: bool,
    ) -> Result<&mut Self> {
        for shape in shapes {
            self.add_shape(shape, layer, reverse_wires)?;
        }
        Ok(self)
    }

    /// Build the [`SvgDocument`] node tree via the `svg` crate.
    pub fn to_document(&self) -> Result<SvgDocument> {
        let bb = self
            .bounds
            .as_ref()
            .ok_or_else(|| B123dError::invalid_argument("no shapes to export to SVG"))?;

        let mut doc_margin = self.options.margin;
        if self.options.fit_to_stroke {
            let max_lw = self
                .layers
                .iter()
                .map(|l| l.line_weight)
                .fold(0.0f64, f64::max);
            doc_margin += max_lw * 0.5;
        }
        let view_margin = doc_margin / self.options.scale;
        let precision = self.options.precision;
        let view_left = round_prec(bb.xmin - view_margin, precision);
        let view_top = round_prec(-bb.ymax - view_margin, precision);
        let view_width = round_prec((bb.xmax - bb.xmin) + 2.0 * view_margin, precision);
        let view_height = round_prec((bb.ymax - bb.ymin) + 2.0 * view_margin, precision);
        let doc_width = round_prec(view_width * self.options.scale, precision);
        let doc_height = round_prec(view_height * self.options.scale, precision);
        let unit_str = self.options.unit_suffix()?;

        let mut container = SvgGroup::new()
            .set("transform", "scale(1,-1)")
            .set("stroke-linecap", "round");

        for layer in &self.layers {
            if layer.elements.is_empty() {
                continue;
            }
            let group = self.build_layer_group(layer);
            container = container.add(group);
        }

        let doc = SvgDocument::new()
            .set("width", format!("{doc_width}{unit_str}"))
            .set("height", format!("{doc_height}{unit_str}"))
            .set(
                "viewBox",
                format!("{view_left} {view_top} {view_width} {view_height}"),
            )
            .set("version", "1.1")
            .add(container);

        Ok(doc)
    }

    /// Serialize the SVG document (with XML declaration) to a UTF-8 string.
    pub fn to_svg_string(&self) -> Result<String> {
        let doc = self.to_document()?;
        Ok(format!(
            "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n{doc}\n"
        ))
    }

    /// Write the SVG document (with XML declaration) to `writer`.
    pub fn write<W: Write>(&self, mut writer: W) -> Result<()> {
        let xml = self.to_svg_string()?;
        writer.write_all(xml.as_bytes())?;
        Ok(())
    }

    /// Save the SVG document to a file on disk.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let file = std::fs::File::create(path.as_ref())?;
        self.write(file)
    }

    fn build_layer_group(&self, layer: &SvgLayer) -> SvgGroup {
        let mut group = SvgGroup::new();
        if !layer.name.is_empty() {
            group = group.set("id", layer.name.as_str());
        }

        let fill_color = match layer.fill_policy {
            SvgColorPolicy::Inherit | SvgColorPolicy::None => None,
            SvgColorPolicy::Fixed(c) => Some(c),
        };
        let (fill_str, fill_op) = color_to_svg_attribs(fill_color);
        group = group.set("fill", fill_str);
        if let Some(op) = fill_op {
            group = group.set("fill-opacity", op);
        }

        let line_color = match layer.line_policy {
            SvgColorPolicy::Inherit => Some(Color::from_rgb(0.0, 0.0, 0.0)),
            SvgColorPolicy::None => None,
            SvgColorPolicy::Fixed(c) => Some(c),
        };
        let (stroke_str, stroke_op) = color_to_svg_attribs(line_color);
        group = group.set("stroke", stroke_str);
        if let Some(op) = stroke_op {
            group = group.set("stroke-opacity", op);
        }

        let lw_scale = unit_mm_to_unit(self.options.unit) / self.options.scale;
        let stroke_width = layer.line_weight * lw_scale;
        group = group.set("stroke-width", stroke_width);

        if layer.line_type != LineType::Continuous {
            let dash = self.stroke_dasharray(layer);
            if !dash.is_empty() {
                group = group.set("stroke-dasharray", dash.join(" "));
            }
        }

        for prim in &layer.elements {
            match prim {
                SvgPrimitive::Line {
                    x1,
                    y1,
                    x2,
                    y2,
                    stroke,
                } => {
                    let mut el = SvgLine::new()
                        .set("x1", *x1)
                        .set("y1", *y1)
                        .set("x2", *x2)
                        .set("y2", *y2);
                    if let Some(c) = stroke {
                        let (rgb, op) = color_to_svg_attribs(Some(*c));
                        el = el.set("stroke", rgb);
                        if let Some(o) = op {
                            el = el.set("stroke-opacity", o);
                        }
                    }
                    group = group.add(el);
                }
                SvgPrimitive::Circle {
                    cx,
                    cy,
                    r,
                    fill,
                    stroke,
                } => {
                    let mut el = SvgCircle::new().set("cx", *cx).set("cy", *cy).set("r", *r);
                    if let Some(c) = fill {
                        let (rgb, op) = color_to_svg_attribs(Some(*c));
                        el = el.set("fill", rgb);
                        if let Some(o) = op {
                            el = el.set("fill-opacity", o);
                        }
                    }
                    if let Some(c) = stroke {
                        let (rgb, op) = color_to_svg_attribs(Some(*c));
                        el = el.set("stroke", rgb);
                        if let Some(o) = op {
                            el = el.set("stroke-opacity", o);
                        }
                    }
                    group = group.add(el);
                }
                SvgPrimitive::Path { d, fill, stroke } => {
                    let mut el = SvgPath::new().set("d", d.clone());
                    if let Some(c) = fill {
                        let (rgb, op) = color_to_svg_attribs(Some(*c));
                        el = el.set("fill", rgb);
                        if let Some(o) = op {
                            el = el.set("fill-opacity", o);
                        }
                    }
                    if let Some(c) = stroke {
                        let (rgb, op) = color_to_svg_attribs(Some(*c));
                        el = el.set("stroke", rgb);
                        if let Some(o) = op {
                            el = el.set("stroke-opacity", o);
                        }
                    }
                    group = group.add(el);
                }
            }
        }
        group
    }

    fn stroke_dasharray(&self, layer: &SvgLayer) -> Vec<String> {
        let mut pattern = layer.line_type.pattern_tenths_inch();
        if pattern.len() <= 1 {
            return Vec::new();
        }
        let d = self.options.dot_length.as_tenths_inch();
        let plen = pattern.len();
        for i in 1..plen {
            if pattern[i] == 0.0 {
                pattern[i] = d;
                if i > 1 {
                    pattern[i - 1] -= d * 0.5;
                }
                let next = if i + 1 < plen { i + 1 } else { 1 };
                pattern[next] -= d * 0.5;
            }
        }
        let lt_scale = LineType::unit_scale(self.options.unit).unwrap_or(2.54) * layer.line_weight
            / self.options.scale;
        pattern[1..]
            .iter()
            .map(|e| format!("{}", round_prec(lt_scale * e.abs(), self.options.precision)))
            .collect()
    }

    fn pt2d(&self, p: [f64; 3], non_planar: &mut usize) -> (f64, f64) {
        let x = round_prec(p[0], self.options.precision);
        let y = round_prec(p[1], self.options.precision);
        let z = round_prec(p[2], self.options.precision);
        if z.abs() > NON_PLANAR_Z_TOL {
            *non_planar += 1;
        }
        (x, y)
    }

    fn wire_primitive(
        &self,
        wire: &Wire,
        reverse: bool,
        non_planar: &mut usize,
    ) -> Result<SvgPrimitive> {
        let mut edges: Vec<Edge> = wire.ordered_edges()?.into_vec();
        if edges.is_empty() {
            edges = wire.edges()?.into_vec();
        }
        if reverse {
            edges.reverse();
        }
        if edges.len() == 1 {
            return self.edge_primitive(&edges[0], non_planar);
        }
        let mut segs = Vec::new();
        for edge in &edges {
            let edge_rev = edge.shape_orientation() == ShapeOrientation::Reversed;
            segs.extend(self.edge_segments(edge, reverse ^ edge_rev, non_planar)?);
        }
        Ok(SvgPrimitive::Path {
            d: segments_to_path_data(&segs),
            fill: None,
            stroke: None,
        })
    }

    fn wire_segments(
        &self,
        wire: &Wire,
        reverse: bool,
        non_planar: &mut usize,
    ) -> Result<Vec<Seg>> {
        let mut edges: Vec<Edge> = wire.ordered_edges()?.into_vec();
        if edges.is_empty() {
            edges = wire.edges()?.into_vec();
        }
        if reverse {
            edges.reverse();
        }
        let mut segs = Vec::new();
        for edge in &edges {
            let edge_rev = edge.shape_orientation() == ShapeOrientation::Reversed;
            segs.extend(self.edge_segments(edge, reverse ^ edge_rev, non_planar)?);
        }
        Ok(segs)
    }

    fn edge_primitive(&self, edge: &Edge, non_planar: &mut usize) -> Result<SvgPrimitive> {
        match edge.geom_type()? {
            GeomType::Line => {
                let p0 = self.pt2d(edge.start_point()?.to_array(), non_planar);
                let p1 = self.pt2d(edge.end_point()?.to_array(), non_planar);
                Ok(SvgPrimitive::Line {
                    x1: p0.0,
                    y1: p0.1,
                    x2: p1.0,
                    y2: p1.1,
                    stroke: None,
                })
            }
            GeomType::Circle if edge.is_closed().unwrap_or(false) => {
                let center = edge.arc_center()?;
                let radius = edge.arc_radius()?;
                let (cx, cy) = self.pt2d(center.to_array(), non_planar);
                Ok(SvgPrimitive::Circle {
                    cx,
                    cy,
                    r: round_prec(radius, self.options.precision),
                    fill: None,
                    stroke: None,
                })
            }
            _ => {
                let segs = self.edge_segments(edge, false, non_planar)?;
                Ok(SvgPrimitive::Path {
                    d: segments_to_path_data(&segs),
                    fill: None,
                    stroke: None,
                })
            }
        }
    }

    fn edge_segments(
        &self,
        edge: &Edge,
        reverse: bool,
        non_planar: &mut usize,
    ) -> Result<Vec<Seg>> {
        match edge.geom_type()? {
            GeomType::Line => self.line_segments(edge, reverse, non_planar),
            GeomType::Circle => self.circle_segments(edge, reverse, non_planar),
            GeomType::Ellipse => self.ellipse_segments(edge, reverse, non_planar),
            GeomType::BSpline => self.bspline_segments(edge, reverse, non_planar),
            _ => self.bspline_segments(edge, reverse, non_planar),
        }
    }

    fn line_segments(
        &self,
        edge: &Edge,
        reverse: bool,
        non_planar: &mut usize,
    ) -> Result<Vec<Seg>> {
        let curve = edge.as_curve_handle()?;
        let [fp, lp] = geom::edge_curve_bounds(edge.try_as_occt()?).map_err(B123dError::occt)?;
        let (u0, u1) = if reverse { (lp, fp) } else { (fp, lp) };
        let p0 = self.pt2d(
            geom::geom_curve_value(&curve, u0).map_err(B123dError::occt)?,
            non_planar,
        );
        let p1 = self.pt2d(
            geom::geom_curve_value(&curve, u1).map_err(B123dError::occt)?,
            non_planar,
        );
        Ok(vec![Seg::Line { p0, p1 }])
    }

    fn circle_segments(
        &self,
        edge: &Edge,
        reverse: bool,
        non_planar: &mut usize,
    ) -> Result<Vec<Seg>> {
        let len = geom::edge_length(edge.try_as_occt()?).unwrap_or(0.0);
        if len < MIN_ARC_LENGTH {
            return Ok(Vec::new());
        }
        let curve = edge.as_curve_handle()?;
        let [fp, lp] = geom::edge_curve_bounds(edge.try_as_occt()?).map_err(B123dError::occt)?;
        let du = lp - fp;
        let large_arc = du.abs() > PI;
        let d2 = geom::geom_curve_d2(&curve, fp).map_err(B123dError::occt)?;
        let r_vec = -Vector::from(d2.d2);
        let v_vec = Vector::from(d2.d1);
        let radius = round_prec(r_vec.length(), self.options.precision);
        let normal = r_vec.cross(v_vec).try_normalized().unwrap_or(Vector::Z);
        let sweep = (normal.z > 0.0) ^ reverse;
        let (u0, u1) = if reverse { (lp, fp) } else { (fp, lp) };
        let start = self.pt2d(
            geom::geom_curve_value(&curve, u0).map_err(B123dError::occt)?,
            non_planar,
        );
        let end = self.pt2d(
            geom::geom_curve_value(&curve, u1).map_err(B123dError::occt)?,
            non_planar,
        );
        let is_closed = geom::geom_curve_is_closed(&curve).unwrap_or(false)
            && (du >= TAU - FULL_TURN_TOL || edge.is_closed().unwrap_or(false));
        if is_closed {
            let mid = self.pt2d(
                geom::geom_curve_value(&curve, 0.5 * (u0 + u1)).map_err(B123dError::occt)?,
                non_planar,
            );
            Ok(vec![
                Seg::Arc {
                    p0: start,
                    rx: radius,
                    ry: radius,
                    rotation_deg: 0.0,
                    large_arc: false,
                    sweep,
                    p1: mid,
                },
                Seg::Arc {
                    p0: mid,
                    rx: radius,
                    ry: radius,
                    rotation_deg: 0.0,
                    large_arc: false,
                    sweep,
                    p1: end,
                },
            ])
        } else {
            Ok(vec![Seg::Arc {
                p0: start,
                rx: radius,
                ry: radius,
                rotation_deg: 0.0,
                large_arc,
                sweep,
                p1: end,
            }])
        }
    }

    fn ellipse_segments(
        &self,
        edge: &Edge,
        reverse: bool,
        non_planar: &mut usize,
    ) -> Result<Vec<Seg>> {
        let len = geom::edge_length(edge.try_as_occt()?).unwrap_or(0.0);
        if len < MIN_ARC_LENGTH {
            return Ok(Vec::new());
        }
        let curve = edge.as_curve_handle()?;
        let [fp, lp] = geom::edge_curve_bounds(edge.try_as_occt()?).map_err(B123dError::occt)?;
        let du = lp - fp;
        let large_arc = du.abs() > PI;

        let d2 = geom::geom_curve_d2(&curve, fp).map_err(B123dError::occt)?;
        let v_vec = Vector::from(d2.d1);
        let r_vec = -Vector::from(d2.d2);
        let (sin_u, cos_u) = fp.sin_cos();
        let ax_vec = r_vec * cos_u - v_vec * sin_u;
        let by_vec = r_vec * sin_u + v_vec * cos_u;
        let rx = round_prec(ax_vec.length(), self.options.precision);
        let ry = round_prec(by_vec.length(), self.options.precision);
        let rotation_deg = round_prec(
            ax_vec.y.atan2(ax_vec.x).to_degrees(),
            self.options.precision,
        );
        let normal = ax_vec.cross(by_vec).try_normalized().unwrap_or(Vector::Z);
        let sweep = (normal.z > 0.0) ^ reverse;

        let (u0, u1) = if reverse { (lp, fp) } else { (fp, lp) };
        let start = self.pt2d(
            geom::geom_curve_value(&curve, u0).map_err(B123dError::occt)?,
            non_planar,
        );
        let end = self.pt2d(
            geom::geom_curve_value(&curve, u1).map_err(B123dError::occt)?,
            non_planar,
        );
        let is_closed = geom::geom_curve_is_closed(&curve).unwrap_or(false)
            && (du >= TAU - FULL_TURN_TOL || edge.is_closed().unwrap_or(false));
        if is_closed {
            let mid = self.pt2d(
                geom::geom_curve_value(&curve, 0.5 * (u0 + u1)).map_err(B123dError::occt)?,
                non_planar,
            );
            Ok(vec![
                Seg::Arc {
                    p0: start,
                    rx,
                    ry,
                    rotation_deg,
                    large_arc: false,
                    sweep,
                    p1: mid,
                },
                Seg::Arc {
                    p0: mid,
                    rx,
                    ry,
                    rotation_deg,
                    large_arc: false,
                    sweep,
                    p1: end,
                },
            ])
        } else {
            Ok(vec![Seg::Arc {
                p0: start,
                rx,
                ry,
                rotation_deg,
                large_arc,
                sweep,
                p1: end,
            }])
        }
    }

    fn bspline_segments(
        &self,
        edge: &Edge,
        reverse: bool,
        non_planar: &mut usize,
    ) -> Result<Vec<Seg>> {
        let bs_edge = edge.to_bspline()?;
        let curve = bs_edge.as_curve_handle()?;
        let [u1, u2] = geom::edge_curve_bounds(bs_edge.try_as_occt()?).map_err(B123dError::occt)?;

        if let Ok(bs_curve) = shape_clean_gordon::curve_to_bspline(&curve) {
            if let Ok(info) = shape_clean_gordon::bspline_curve_info(&bs_curve) {
                let is_full_range = {
                    let cf = geom::geom_curve_first_param(&bs_curve).unwrap_or(u1);
                    let cl = geom::geom_curve_last_param(&bs_curve).unwrap_or(u2);
                    (u1 - cf).abs() < 1e-7 && (u2 - cl).abs() < 1e-7
                };
                if !info.rational
                    && !info.periodic
                    && (1..=3).contains(&info.degree)
                    && is_full_range
                {
                    if let Some(segs) = self.bspline_to_bezier_segments(&info, reverse, non_planar)
                    {
                        return Ok(segs);
                    }
                }
            }
        }

        // General fallback (rational, periodic, trimmed, or degree > 3):
        // sample smooth cubic Hermite Bézier spans from exact D1 derivatives.
        let n_spans = 16usize;
        let du = (u2 - u1) / (n_spans as f64);
        let mut segs = Vec::with_capacity(n_spans);
        for i in 0..n_spans {
            let (ta, tb) = if reverse {
                (u2 - (i as f64) * du, u2 - ((i + 1) as f64) * du)
            } else {
                (u1 + (i as f64) * du, u1 + ((i + 1) as f64) * du)
            };
            let da = geom::geom_curve_d1(&curve, ta).map_err(B123dError::occt)?;
            let db = geom::geom_curve_d1(&curve, tb).map_err(B123dError::occt)?;
            let dt = (tb - ta) / 3.0;
            let p0 = self.pt2d(da.point, non_planar);
            let p1 = self.pt2d(
                [
                    da.point[0] + da.d1[0] * dt,
                    da.point[1] + da.d1[1] * dt,
                    da.point[2] + da.d1[2] * dt,
                ],
                non_planar,
            );
            let p2 = self.pt2d(
                [
                    db.point[0] - db.d1[0] * dt,
                    db.point[1] - db.d1[1] * dt,
                    db.point[2] - db.d1[2] * dt,
                ],
                non_planar,
            );
            let p3 = self.pt2d(db.point, non_planar);
            segs.push(Seg::CubicBez { p0, p1, p2, p3 });
        }
        Ok(segs)
    }

    /// Exact Boehm knot refinement decomposing a non-rational degree `1..=3`
    /// clamped B-spline into Bézier segments.
    fn bspline_to_bezier_segments(
        &self,
        info: &shape_clean_gordon::BSplineCurveData,
        reverse: bool,
        non_planar: &mut usize,
    ) -> Option<Vec<Seg>> {
        let p = info.degree as usize;
        if info.knots.len() < 2 {
            return None;
        }
        let mut knots = Vec::new();
        for (&k, &m) in info.knots.iter().zip(info.mults.iter()) {
            for _ in 0..m.max(0) {
                knots.push(k);
            }
        }
        let mut poles: Vec<[f64; 3]> = info.poles.as_chunks::<3>().0.to_vec();
        if knots.len() != poles.len() + p + 1 {
            return None;
        }

        // Refine every interior knot to multiplicity `p`.
        let distinct_interior: Vec<f64> = info.knots[1..info.knots.len() - 1].to_vec();
        for &u in &distinct_interior {
            let mult = knots.iter().filter(|&&k| (k - u).abs() <= 1e-12).count();
            if mult >= p {
                continue;
            }
            for _ in 0..(p - mult) {
                // Find knot span index `k` with knots[k] <= u < knots[k+1].
                let k = (p..poles.len())
                    .find(|&idx| knots[idx] <= u + 1e-12 && u < knots[idx + 1] - 1e-12)
                    .or_else(|| (p..poles.len()).rev().find(|&idx| knots[idx] <= u + 1e-12))?;
                let mut new_poles = Vec::with_capacity(poles.len() + 1);
                for i in 0..poles.len() + 1 {
                    if i <= k - p {
                        new_poles.push(poles[i]);
                    } else if i <= k {
                        let denom = knots[i + p] - knots[i];
                        let alpha = if denom.abs() > 1e-15 {
                            (u - knots[i]) / denom
                        } else {
                            0.0
                        };
                        let a = poles[i - 1];
                        let b = poles[i];
                        new_poles.push([
                            (1.0 - alpha) * a[0] + alpha * b[0],
                            (1.0 - alpha) * a[1] + alpha * b[1],
                            (1.0 - alpha) * a[2] + alpha * b[2],
                        ]);
                    } else {
                        new_poles.push(poles[i - 1]);
                    }
                }
                poles = new_poles;
                knots.insert(k + 1, u);
            }
        }

        // Slice refined poles into consecutive degree-`p` Bézier spans.
        let mut segs = Vec::new();
        let mut start = 0usize;
        while start + p < poles.len() {
            let span = &poles[start..=start + p];
            let seg = match p {
                1 => Seg::Line {
                    p0: self.pt2d(span[0], non_planar),
                    p1: self.pt2d(span[1], non_planar),
                },
                2 => Seg::QuadBez {
                    p0: self.pt2d(span[0], non_planar),
                    p1: self.pt2d(span[1], non_planar),
                    p2: self.pt2d(span[2], non_planar),
                },
                3 => Seg::CubicBez {
                    p0: self.pt2d(span[0], non_planar),
                    p1: self.pt2d(span[1], non_planar),
                    p2: self.pt2d(span[2], non_planar),
                    p3: self.pt2d(span[3], non_planar),
                },
                _ => return None,
            };
            segs.push(seg);
            start += p;
        }

        if reverse {
            segs.reverse();
            for s in &mut segs {
                *s = match *s {
                    Seg::Line { p0, p1 } => Seg::Line { p0: p1, p1: p0 },
                    Seg::QuadBez { p0, p1, p2 } => Seg::QuadBez { p0: p2, p1, p2: p0 },
                    Seg::CubicBez { p0, p1, p2, p3 } => Seg::CubicBez {
                        p0: p3,
                        p1: p2,
                        p2: p1,
                        p3: p0,
                    },
                    ref other => other.clone(),
                };
            }
        }
        Some(segs)
    }
}

impl ShapeExporter for ExportSVG {
    type Options = SvgOptions;

    fn export_to_writer<W: Write>(
        &self,
        shape: &Shape,
        writer: W,
        options: &Self::Options,
    ) -> Result<()> {
        let mut exporter = ExportSVG::new(*options)?;
        exporter.add_shape(shape, "", false)?;
        exporter.write(writer)
    }
}

fn segments_to_path_data(segs: &[Seg]) -> PathData {
    let mut data = PathData::new();
    let mut cur: Option<(f64, f64)> = None;
    for seg in segs {
        let s = seg.start();
        let needs_move = match cur {
            None => true,
            Some((cx, cy)) => (s.0 - cx).hypot(s.1 - cy) > 1e-6,
        };
        if needs_move {
            data = data.move_to((s.0, s.1));
        }
        match *seg {
            Seg::Line { p1, .. } => {
                data = data.line_to((p1.0, p1.1));
                cur = Some(p1);
            }
            Seg::Arc {
                rx,
                ry,
                rotation_deg,
                large_arc,
                sweep,
                p1,
                ..
            } => {
                data = data.elliptical_arc_to((
                    rx,
                    ry,
                    rotation_deg,
                    if large_arc { 1.0 } else { 0.0 },
                    if sweep { 1.0 } else { 0.0 },
                    p1.0,
                    p1.1,
                ));
                cur = Some(p1);
            }
            Seg::QuadBez { p1, p2, .. } => {
                data = data.quadratic_curve_to((p1.0, p1.1, p2.0, p2.1));
                cur = Some(p2);
            }
            Seg::CubicBez { p1, p2, p3, .. } => {
                data = data.cubic_curve_to((p1.0, p1.1, p2.0, p2.1, p3.0, p3.1));
                cur = Some(p3);
            }
        }
    }
    data
}

fn set_primitive_stroke(prim: &mut SvgPrimitive, color: Color) {
    match prim {
        SvgPrimitive::Line { stroke, .. }
        | SvgPrimitive::Circle { stroke, .. }
        | SvgPrimitive::Path { stroke, .. } => *stroke = Some(color),
    }
}

fn color_to_svg_attribs(color: Option<Color>) -> (String, Option<String>) {
    match color {
        None => ("none".to_string(), None),
        Some(c) => {
            let [r, g, b, _] = [
                (c.r.clamp(0.0, 1.0) * 255.0) as u8,
                (c.g.clamp(0.0, 1.0) * 255.0) as u8,
                (c.b.clamp(0.0, 1.0) * 255.0) as u8,
                255,
            ];
            let rgb = format!("rgb({r},{g},{b})");
            let op = if c.a < 1.0 - 1e-6 {
                Some(format!("{}", round_prec(c.a, 3)))
            } else {
                None
            };
            (rgb, op)
        }
    }
}

fn unit_mm_to_unit(unit: Unit) -> f64 {
    match unit {
        Unit::Mm => 1.0,
        Unit::Cm => 0.1,
        Unit::In => 1.0 / 25.4,
        _ => 1.0,
    }
}

fn round_prec(value: f64, precision: usize) -> f64 {
    let factor = 10f64.powi(precision as i32);
    let r = (value * factor).round() / factor;
    if r == 0.0 {
        0.0
    } else {
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exporters_2d::drawing::Drawing;
    use b123d_core::geometry::Plane;
    use b123d_topology::{Face, Solid};

    #[test]
    fn export_svg_valid_xml_with_layers_and_margin() {
        let mut exporter = ExportSVG::new(SvgOptions {
            unit: Unit::Mm,
            margin: 2.0,
            ..Default::default()
        })
        .unwrap();
        exporter
            .add_layer(
                "dashed",
                SvgColorPolicy::None,
                SvgColorPolicy::Fixed(Color::from_rgb(1.0, 0.0, 0.0)),
                0.25,
                LineType::Dashed,
            )
            .unwrap();

        let rect = Face::make_rect(20.0, 10.0, &Plane::XY).unwrap();
        let circle = Edge::make_circle(4.0, Plane::XY, 0.0, 360.0).unwrap();
        exporter.add_shape(rect.as_ref(), "", false).unwrap();
        exporter
            .add_shape(circle.as_ref(), "dashed", false)
            .unwrap();

        let xml = exporter.to_svg_string().unwrap();
        assert!(xml.starts_with("<?xml version=\"1.0\" encoding=\"utf-8\"?>"));
        assert!(xml.contains("viewBox="));
        assert!(xml.contains("id=\"dashed\""));
        assert!(xml.contains("stroke-dasharray="));
        assert!(xml.contains("<circle"));

        // Verify well-formed XML via `roxmltree`.
        let parsed = roxmltree::Document::parse(&xml).unwrap();
        assert_eq!(parsed.root_element().tag_name().name(), "svg");
    }

    #[test]
    fn export_svg_shape_color_inheritance_and_override() {
        let mut face = Face::make_rect(4.0, 4.0, &Plane::XY).unwrap();
        face.as_mut().color = Some(Color::from_rgba(1.0, 0.0, 0.0, 0.5));
        let mut exporter = ExportSVG::default_mm().unwrap();
        exporter.add_shape(face.as_ref(), "", false).unwrap();
        let xml = exporter.to_svg_string().unwrap();
        assert!(xml.contains("fill=\"rgb(255,0,0)\""));
        assert!(xml.contains("fill-opacity=\"0.5\""));

        let mut override_exp = ExportSVG::new(SvgOptions {
            fill_color: SvgColorPolicy::Fixed(Color::from_rgb(1.0, 1.0, 0.0)),
            line_color: SvgColorPolicy::None,
            ..Default::default()
        })
        .unwrap();
        override_exp.add_shape(face.as_ref(), "", false).unwrap();
        let xml2 = override_exp.to_svg_string().unwrap();
        assert!(xml2.contains("fill=\"rgb(255,255,0)\""));
        assert!(xml2.contains("stroke=\"none\""));
    }

    #[test]
    fn export_drawing_box_to_svg_and_dxf() {
        let box_solid = Solid::make_box(10.0, 20.0, 30.0).unwrap();
        let dwg = Drawing::new(box_solid.as_ref()).unwrap();
        assert!(!dwg.visible_lines.is_empty());

        let mut svg_exp = ExportSVG::default_mm().unwrap();
        svg_exp
            .add_layer(
                "hidden",
                SvgColorPolicy::None,
                SvgColorPolicy::Inherit,
                0.09,
                LineType::Hidden,
            )
            .unwrap();
        svg_exp
            .add_shape(dwg.visible_lines.as_ref(), "", false)
            .unwrap();
        if !dwg.hidden_lines.is_empty() {
            svg_exp
                .add_shape(dwg.hidden_lines.as_ref(), "hidden", false)
                .unwrap();
        }
        let xml = svg_exp.to_svg_string().unwrap();
        let parsed = roxmltree::Document::parse(&xml).unwrap();
        assert_eq!(parsed.root_element().tag_name().name(), "svg");
    }

    #[test]
    fn export_svg_rejects_duplicate_and_undefined_layers() {
        let mut exporter = ExportSVG::default_mm().unwrap();
        assert!(exporter
            .add_layer(
                "",
                SvgColorPolicy::Inherit,
                SvgColorPolicy::Inherit,
                0.09,
                LineType::Continuous
            )
            .is_err());
        let line = Edge::make_line((0.0, 0.0), (1.0, 0.0)).unwrap();
        assert!(exporter.add_shape(line.as_ref(), "missing", false).is_err());
        assert!(exporter.to_svg_string().is_err());
    }
}
