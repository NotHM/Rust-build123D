//! AutoCAD DXF 2D exporter built on the `dxf` crate.
//!
//! Mirrors upstream `build123d.exporters.ExportDXF`: supports DXF versions
//! `R12` through `R2018` (including `R2004` and `R2013`), layers with ANSI/ISO
//! line types, line weights, legacy ACI colors and 24-bit RGB true color
//! (injected as DXF group code `420` + transparency `440` for `>= R2004`),
//! and exact export of `LINE`, `CIRCLE`, `ARC`, `ELLIPSE`, and `SPLINE`
//! entities.

use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;
use std::io::Write;
use std::path::Path;

use b123d_core::enums::{GeomType, Unit};
use b123d_core::geometry::{Color, Vector};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::{geom, shape_clean_gordon};
use b123d_topology::{Edge, Shape};
use dxf::entities::{
    Arc as DxfArc, Circle as DxfCircle, Ellipse as DxfEllipse, Entity, EntityType, Line as DxfLine,
    Spline as DxfSpline,
};
use dxf::enums::{DrawingUnits, Units};
use dxf::tables::{Layer as DxfLayer, LineType as DxfLineType};
use dxf::{Color as DxfColor, Drawing as DxfDrawing, Point as DxfPoint, Vector as DxfVector};

use crate::options::{ColorIndex, DxfExportOptions, DxfVersion, LineType, ShapeExporter};

/// Threshold beyond which a point's Z coordinate is considered non-planar.
const NON_PLANAR_Z_TOL: f64 = 1e-6;

/// Tolerance used to identify full closed circular or elliptical curves.
const FULL_TURN_TOL: f64 = 1e-9;

/// Extra layer attributes that `dxf` 0.6.2 does not serialize directly.
#[derive(Debug, Clone, Default)]
struct ExtraLayerAttribs {
    line_weight_hundredths_mm: Option<i16>,
    true_color_rgb: Option<i32>,
    transparency_raw: Option<i32>,
}

/// 2D DXF exporter mirroring upstream `build123d.exporters.ExportDXF`.
pub struct ExportDXF {
    version: DxfVersion,
    linetype_scale: f64,
    document: DxfDrawing,
    defined_linetypes: HashSet<String>,
    extra_layer_attribs: HashMap<String, ExtraLayerAttribs>,
    non_planar_point_count: usize,
    extents: Option<([f64; 2], [f64; 2])>,
    ascii: bool,
}

impl ExportDXF {
    /// Create a new DXF exporter configured by `options`.
    pub fn new(options: DxfExportOptions) -> Result<Self> {
        let dxf_unit = unit_to_dxf_units(options.unit)?;
        let is_metric = matches!(options.unit, Unit::Mm | Unit::Cm | Unit::M);
        let linetype_scale = if is_metric {
            LineType::unit_scale(Unit::Mm).unwrap_or(2.54)
        } else {
            LineType::unit_scale(Unit::In).unwrap_or(0.1)
        };

        let mut document = DxfDrawing::new();
        document.header.version = options.version.to_dxf_crate_version();
        document.header.default_drawing_units = dxf_unit;
        document.header.drawing_units = if is_metric {
            DrawingUnits::Metric
        } else {
            DrawingUnits::English
        };

        // Ensure layer "0" exists.
        if !document.layers().any(|l| l.name == "0") {
            let mut layer0 = DxfLayer {
                name: "0".to_string(),
                ..Default::default()
            };
            layer0.normalize();
            document.add_layer(layer0);
        }

        let defined_linetypes = document
            .line_types()
            .map(|lt| lt.name.to_ascii_uppercase())
            .collect();

        let mut exporter = Self {
            version: options.version,
            linetype_scale,
            document,
            defined_linetypes,
            extra_layer_attribs: HashMap::new(),
            non_planar_point_count: 0,
            extents: None,
            ascii: options.ascii,
        };

        if let Some(lt) = options.line_type {
            let lt_name = exporter.ensure_linetype(lt);
            if let Some(layer0) = exporter.document.layers_mut().find(|l| l.name == "0") {
                layer0.line_type_name = lt_name;
            }
        }
        if let Some(lw) = options.line_weight {
            exporter.set_layer_line_weight("0", lw);
        }
        if let Some(color) = options.color {
            exporter.set_layer_color("0", color);
        }

        Ok(exporter)
    }

    /// Create a default `DXF2013` / `Unit::Mm` ASCII exporter.
    pub fn default_mm() -> Result<Self> {
        Self::new(DxfExportOptions::default())
    }

    /// Returns the target [`DxfVersion`].
    #[inline]
    pub const fn version(&self) -> DxfVersion {
        self.version
    }

    /// Returns the number of points with `|z| > 1e-6` encountered while adding shapes.
    #[inline]
    pub const fn non_planar_point_count(&self) -> usize {
        self.non_planar_point_count
    }

    /// Add a layer with optional color, line weight (mm), and line type.
    pub fn add_layer(
        &mut self,
        name: impl Into<String>,
        color: Option<Color>,
        line_weight_mm: Option<f64>,
        line_type: Option<LineType>,
    ) -> Result<&mut Self> {
        let name = name.into();
        if self.document.layers().any(|l| l.name == name) {
            return Err(B123dError::invalid_argument(format!(
                "duplicate DXF layer name '{name}'"
            )));
        }

        let lt_name = match line_type {
            Some(lt) => self.ensure_linetype(lt),
            None => "CONTINUOUS".to_string(),
        };

        let mut layer = DxfLayer {
            name: name.clone(),
            line_type_name: lt_name,
            color: DxfColor::from_index(7),
            ..Default::default()
        };
        layer.normalize();
        self.document.add_layer(layer);

        if let Some(lw) = line_weight_mm {
            self.set_layer_line_weight(&name, lw);
        }
        if let Some(c) = color {
            self.set_layer_color(&name, c);
        }

        Ok(self)
    }

    /// Add a layer using a legacy AutoCAD [`ColorIndex`].
    pub fn add_layer_indexed(
        &mut self,
        name: impl Into<String>,
        color_index: ColorIndex,
        line_weight_mm: Option<f64>,
        line_type: Option<LineType>,
    ) -> Result<&mut Self> {
        let name = name.into();
        self.add_layer(name.clone(), None, line_weight_mm, line_type)?;
        if let Some(layer) = self.document.layers_mut().find(|l| l.name == name) {
            layer.color = DxfColor::from_index(color_index as u8);
        }
        Ok(self)
    }

    /// Add a single [`Shape`] to `layer` (`""` or `"0"` targets the default layer).
    pub fn add_shape(&mut self, shape: &Shape, layer: &str) -> Result<&mut Self> {
        if shape.is_null() {
            return Err(B123dError::NullShape);
        }
        if shape.is_empty() {
            return Err(B123dError::invalid_argument(
                "cannot export empty shape to DXF",
            ));
        }

        let target_layer = if layer.is_empty() { "0" } else { layer };
        for edge in shape.edges() {
            self.convert_edge(&edge, target_layer)?;
        }
        Ok(self)
    }

    /// Add multiple [`Shape`]s to `layer`.
    pub fn add_shapes<'a>(
        &mut self,
        shapes: impl IntoIterator<Item = &'a Shape>,
        layer: &str,
    ) -> Result<&mut Self> {
        for shape in shapes {
            self.add_shape(shape, layer)?;
        }
        Ok(self)
    }

    /// Serialize the DXF drawing to an arbitrary [`Write`] sink.
    ///
    /// Uses ASCII DXF when `self.ascii` is `true`, otherwise binary DXF.
    pub fn write<W: Write>(&mut self, mut writer: W) -> Result<()> {
        self.write_with_format(&mut writer, self.ascii)
    }

    /// Serialize the DXF drawing to `writer`, explicitly choosing ASCII or binary format.
    pub fn write_with_format<W: Write>(&mut self, mut writer: W, ascii: bool) -> Result<()> {
        self.update_extents();
        if ascii {
            let mut raw = Vec::new();
            self.document
                .save(&mut raw)
                .map_err(|e| B123dError::occt(format!("dxf write error: {e}")))?;
            let text = String::from_utf8_lossy(&raw);
            let patched = patch_ascii_layer_table(&text, &self.extra_layer_attribs, self.version);
            writer.write_all(patched.as_bytes())?;
            Ok(())
        } else {
            self.document
                .save_binary(&mut writer)
                .map_err(|e| B123dError::occt(format!("dxf binary write error: {e}")))
        }
    }

    /// Serialize the DXF drawing to a UTF-8 ASCII string.
    pub fn to_dxf_string(&mut self) -> Result<String> {
        let mut buf = Vec::new();
        self.write_with_format(&mut buf, true)?;
        String::from_utf8(buf).map_err(|e| B123dError::Conversion(e.to_string()))
    }

    /// Save the DXF drawing to a file on disk.
    pub fn save(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let file = std::fs::File::create(path.as_ref())?;
        self.write(file)
    }

    /// Save the DXF drawing to a file with explicit ASCII/binary mode.
    pub fn save_with_format(&mut self, path: impl AsRef<Path>, ascii: bool) -> Result<()> {
        let file = std::fs::File::create(path.as_ref())?;
        self.write_with_format(file, ascii)
    }

    /// Return the underlying `dxf::Drawing` reference for inspection.
    #[inline]
    pub fn document(&self) -> &DxfDrawing {
        &self.document
    }

    fn set_layer_line_weight(&mut self, name: &str, line_weight_mm: f64) {
        let lw = (line_weight_mm * 100.0).round() as i16;
        self.extra_layer_attribs
            .entry(name.to_string())
            .or_default()
            .line_weight_hundredths_mm = Some(lw);
    }

    fn set_layer_color(&mut self, name: &str, color: Color) {
        let [r, g, b, _] = color.to_rgba_u8();
        let aci = nearest_aci([r, g, b]);
        if let Some(layer) = self.document.layers_mut().find(|l| l.name == name) {
            layer.color = DxfColor::from_index(aci);
        }
        let extra = self
            .extra_layer_attribs
            .entry(name.to_string())
            .or_default();
        if self.version.supports_true_color() {
            extra.true_color_rgb = Some(((r as i32) << 16) | ((g as i32) << 8) | (b as i32));
            if color.a < 1.0 - 1e-6 {
                let trans_byte = ((1.0 - color.a.clamp(0.0, 1.0)) * 255.0).round() as i32;
                extra.transparency_raw = Some(0x0200_0000 | (trans_byte & 0xFF));
            }
        }
    }

    fn ensure_linetype(&mut self, line_type: LineType) -> String {
        let name = line_type.dxf_name().to_string();
        let key = name.to_ascii_uppercase();
        if !self.defined_linetypes.contains(&key) {
            let scaled: Vec<f64> = line_type
                .pattern_tenths_inch()
                .into_iter()
                .map(|v| v * self.linetype_scale)
                .collect();
            let (total, dashes) = if let Some((first, rest)) = scaled.split_first() {
                (*first, rest.to_vec())
            } else {
                (0.0, Vec::new())
            };
            let lt = DxfLineType {
                name: name.clone(),
                description: line_type.description().to_string(),
                alignment_code: 65, // 'A'
                element_count: dashes.len() as i32,
                total_pattern_length: total,
                dash_dot_space_lengths: dashes,
                ..Default::default()
            };
            self.document.add_line_type(lt);
            self.defined_linetypes.insert(key);
        }
        name
    }

    fn record_point(&mut self, p: [f64; 3]) -> DxfPoint {
        if p[2].abs() > NON_PLANAR_Z_TOL {
            self.non_planar_point_count += 1;
        }
        self.record_extents(p[0], p[1]);
        DxfPoint::new(p[0], p[1], 0.0)
    }

    fn record_extents(&mut self, x: f64, y: f64) {
        if !x.is_finite() || !y.is_finite() {
            return;
        }
        self.extents = Some(match self.extents {
            None => ([x, y], [x, y]),
            Some(([xmin, ymin], [xmax, ymax])) => {
                ([xmin.min(x), ymin.min(y)], [xmax.max(x), ymax.max(y)])
            }
        });
    }

    fn update_extents(&mut self) {
        if let Some(([xmin, ymin], [xmax, ymax])) = self.extents {
            self.document.header.minimum_drawing_extents = DxfPoint::new(xmin, ymin, 0.0);
            self.document.header.maximum_drawing_extents = DxfPoint::new(xmax, ymax, 0.0);
        }
    }

    fn push_entity(&mut self, specific: EntityType, layer: &str) {
        let mut entity = Entity::new(specific);
        entity.common.layer = layer.to_string();
        entity.common.line_type_name = "BYLAYER".to_string();
        entity.common.color = DxfColor::by_layer();
        entity.normalize();
        self.document.add_entity(entity);
    }

    fn convert_edge(&mut self, edge: &Edge, layer: &str) -> Result<()> {
        let gtype = edge.geom_type()?;
        match gtype {
            GeomType::Line => self.convert_line(edge, layer),
            GeomType::Circle => self.convert_circle(edge, layer),
            GeomType::Ellipse => self.convert_ellipse(edge, layer),
            GeomType::BSpline => self.convert_bspline(edge, layer),
            _ => self.convert_bspline(edge, layer),
        }
    }

    fn convert_line(&mut self, edge: &Edge, layer: &str) -> Result<()> {
        let p1 = self.record_point(edge.start_point()?.to_array());
        let p2 = self.record_point(edge.end_point()?.to_array());
        self.push_entity(EntityType::Line(DxfLine::new(p1, p2)), layer);
        Ok(())
    }

    fn convert_circle(&mut self, edge: &Edge, layer: &str) -> Result<()> {
        let curve = edge.as_curve_handle()?;
        let [u1, u2] = geom::edge_curve_bounds(edge.try_as_occt()?).map_err(B123dError::occt)?;
        let span = u2 - u1;
        let is_closed = geom::geom_curve_is_closed(&curve).unwrap_or(false)
            && (span >= TAU - FULL_TURN_TOL || edge.is_closed().unwrap_or(false));

        let d2 = geom::geom_curve_d2(&curve, u1).map_err(B123dError::occt)?;
        let p = Vector::from(d2.point);
        let v = Vector::from(d2.d1);
        let dd = Vector::from(d2.d2);
        let center_vec = p + dd;
        let r_vec = -dd;
        let radius = r_vec.length();
        let normal = r_vec.cross(v).try_normalized().unwrap_or(Vector::Z);

        let center = self.record_point(center_vec.to_array());
        self.record_extents(center.x - radius, center.y - radius);
        self.record_extents(center.x + radius, center.y + radius);

        if is_closed {
            let circle = DxfCircle {
                center,
                radius,
                normal: DxfVector::z_axis(),
                ..Default::default()
            };
            self.push_entity(EntityType::Circle(circle), layer);
        } else {
            let a_start = r_vec.y.atan2(r_vec.x).to_degrees();
            let span_deg = span.to_degrees();
            let (start_angle, end_angle) = if normal.z >= 0.0 {
                (
                    a_start.rem_euclid(360.0),
                    (a_start + span_deg).rem_euclid(360.0),
                )
            } else {
                // Convert CW arc into DXF's CCW convention by swapping endpoints.
                (
                    (a_start - span_deg).rem_euclid(360.0),
                    a_start.rem_euclid(360.0),
                )
            };
            let arc = DxfArc {
                center,
                radius,
                normal: DxfVector::z_axis(),
                start_angle,
                end_angle,
                ..Default::default()
            };
            self.push_entity(EntityType::Arc(arc), layer);
        }
        Ok(())
    }

    fn convert_ellipse(&mut self, edge: &Edge, layer: &str) -> Result<()> {
        let curve = edge.as_curve_handle()?;
        let [u1, u2] = geom::edge_curve_bounds(edge.try_as_occt()?).map_err(B123dError::occt)?;

        // Recover exact ellipse frame from P(u), P'(u), P''(u):
        //   P(u) = C + a cos(u) X + b sin(u) Y
        //   a X = r cos(u) - v sin(u),  b Y = r sin(u) + v cos(u)
        let d2 = geom::geom_curve_d2(&curve, u1).map_err(B123dError::occt)?;
        let p = Vector::from(d2.point);
        let v = Vector::from(d2.d1);
        let dd = Vector::from(d2.d2);
        let center_vec = p + dd;
        let r_vec = -dd;

        let (sin_u, cos_u) = u1.sin_cos();
        let ax_vec = r_vec * cos_u - v * sin_u;
        let by_vec = r_vec * sin_u + v * cos_u;
        let a_len = ax_vec.length();
        let b_len = by_vec.length();

        let (major_vec, minor_len, u_shift) = if a_len >= b_len {
            (ax_vec, b_len, 0.0)
        } else {
            (by_vec, a_len, -std::f64::consts::FRAC_PI_2)
        };
        let major_len = major_vec.length();
        if major_len <= 1e-12 {
            return self.convert_bspline(edge, layer);
        }
        let ratio = (minor_len / major_len).clamp(1e-9, 1.0);
        let normal = ax_vec.cross(by_vec).try_normalized().unwrap_or(Vector::Z);

        let is_closed = geom::geom_curve_is_closed(&curve).unwrap_or(false)
            && ((u2 - u1) >= TAU - FULL_TURN_TOL || edge.is_closed().unwrap_or(false));

        let (start_parameter, end_parameter) = if is_closed {
            (0.0, TAU)
        } else if normal.z >= 0.0 {
            (u1 + u_shift, u2 + u_shift)
        } else {
            (-(u2 + u_shift), -(u1 + u_shift))
        };

        let center = self.record_point(center_vec.to_array());
        if major_vec.z.abs() > NON_PLANAR_Z_TOL {
            self.non_planar_point_count += 1;
        }
        self.record_extents(center.x - major_len, center.y - major_len);
        self.record_extents(center.x + major_len, center.y + major_len);

        let ellipse = DxfEllipse {
            center,
            major_axis: DxfVector::new(major_vec.x, major_vec.y, 0.0),
            normal: DxfVector::z_axis(),
            minor_axis_ratio: ratio,
            start_parameter,
            end_parameter,
        };
        self.push_entity(EntityType::Ellipse(ellipse), layer);
        Ok(())
    }

    fn convert_bspline(&mut self, edge: &Edge, layer: &str) -> Result<()> {
        let bspline_edge = edge.to_bspline()?;
        let curve = bspline_edge.as_curve_handle()?;
        let bs_curve = shape_clean_gordon::curve_to_bspline(&curve).map_err(B123dError::occt)?;
        let info = shape_clean_gordon::bspline_curve_info(&bs_curve).map_err(B123dError::occt)?;

        let mut control_points = Vec::with_capacity(info.poles.len() / 3);
        let (chunks, _) = info.poles.as_chunks::<3>();
        for pole in chunks {
            control_points.push(self.record_point(*pole));
        }

        // Expand distinct (knot, mult) pairs into flat DXF knot sequence.
        let total_knots: usize = info.mults.iter().map(|&m| m.max(0) as usize).sum();
        let mut knot_values = Vec::with_capacity(total_knots);
        for (&k, &m) in info.knots.iter().zip(info.mults.iter()) {
            for _ in 0..m.max(0) {
                knot_values.push(k);
            }
        }

        let mut weight_values = if info.rational {
            info.weights.clone()
        } else {
            Vec::new()
        };

        // For periodic B-splines, DXF expects wrapped control points matching
        // knot_values.len() == control_points.len() + degree + 1.
        let degree = info.degree.max(1) as usize;
        if info.periodic && control_points.len() + degree + 1 > knot_values.len() {
            let expected_knots = control_points.len() + degree + 1;
            let needed = expected_knots.saturating_sub(knot_values.len());
            if needed > 0 && knot_values.len() >= 2 {
                let period = knot_values[knot_values.len() - 1] - knot_values[0];
                let mut ext = Vec::with_capacity(expected_knots);
                let tail_start = knot_values.len().saturating_sub(degree + 1);
                for i in 0..degree.min(knot_values.len() - tail_start) {
                    ext.push(knot_values[tail_start + i] - period);
                }
                ext.extend_from_slice(&knot_values);
                for &kv in knot_values
                    .iter()
                    .take(needed.min(knot_values.len() - 1) + 1)
                    .skip(1)
                {
                    if ext.len() >= expected_knots {
                        break;
                    }
                    ext.push(kv + period);
                }
                knot_values = ext;
            }
        }
        if info.periodic && control_points.len() + degree + 1 < knot_values.len() {
            let pad = knot_values.len() - (control_points.len() + degree + 1);
            let wrap_count = pad.min(control_points.len());
            for i in 0..wrap_count {
                control_points.push(control_points[i].clone());
                if info.rational && i < weight_values.len() {
                    weight_values.push(weight_values[i]);
                }
            }
        }

        let mut flags = 8; // planar
        if info.periodic {
            flags |= 1 | 2; // closed + periodic
        }
        if info.rational {
            flags |= 4;
        }

        let spline = DxfSpline {
            normal: DxfVector::z_axis(),
            flags,
            degree_of_curve: info.degree,
            knot_values,
            weight_values,
            control_points,
            ..Default::default()
        };
        self.push_entity(EntityType::Spline(spline), layer);
        Ok(())
    }
}

impl ShapeExporter for ExportDXF {
    type Options = DxfExportOptions;

    fn export_to_writer<W: Write>(
        &self,
        shape: &Shape,
        writer: W,
        options: &Self::Options,
    ) -> Result<()> {
        let mut exporter = ExportDXF::new(*options)?;
        exporter.add_shape(shape, "0")?;
        exporter.write_with_format(writer, options.ascii)
    }
}

fn unit_to_dxf_units(unit: Unit) -> Result<Units> {
    match unit {
        Unit::Mc => Ok(Units::Microns),
        Unit::Mm => Ok(Units::Millimeters),
        Unit::Cm => Ok(Units::Centimeters),
        Unit::M => Ok(Units::Meters),
        Unit::In => Ok(Units::Inches),
        Unit::Ft => Ok(Units::Feet),
        Unit::G | Unit::Kg | Unit::Lb => Err(B123dError::invalid_argument(format!(
            "unit `{unit}` is not supported for DXF export"
        ))),
    }
}

/// Inject `370` (lineweight), `420` (24-bit RGB true color for `>= R2004`), and
/// `440` (transparency) group codes into ASCII DXF `LAYER` records.
fn patch_ascii_layer_table(
    dxf_text: &str,
    extras: &HashMap<String, ExtraLayerAttribs>,
    version: DxfVersion,
) -> String {
    if extras.is_empty() {
        return dxf_text.to_string();
    }

    let line_ending = if dxf_text.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let lines: Vec<&str> = dxf_text.lines().collect();
    let mut out = String::with_capacity(dxf_text.len() + extras.len() * 64);

    let mut i = 0;
    let mut in_tables = false;
    let mut in_layer_table = false;
    let mut in_layer_entry = false;
    let mut current_layer_name: Option<String> = None;
    let mut entry_lines: Vec<(&str, &str)> = Vec::new();

    let flush_layer_entry =
        |out: &mut String, entry: &mut Vec<(&str, &str)>, name: Option<&str>| {
            let extra = name.and_then(|n| extras.get(n));
            let mut wrote_370 = false;
            let mut wrote_420 = false;
            let mut wrote_440 = false;

            for &(code_line, val_line) in entry.iter() {
                let code = code_line.trim();
                if code == "370" {
                    if let Some(lw) = extra.and_then(|e| e.line_weight_hundredths_mm) {
                        out.push_str(code_line);
                        out.push_str(line_ending);
                        out.push_str(&format!("{lw:>6}"));
                        out.push_str(line_ending);
                        wrote_370 = true;
                        continue;
                    }
                } else if code == "420" {
                    if let Some(rgb) = extra
                        .filter(|_| version.supports_true_color())
                        .and_then(|e| e.true_color_rgb)
                    {
                        out.push_str(code_line);
                        out.push_str(line_ending);
                        out.push_str(&format!("{rgb:>9}"));
                        out.push_str(line_ending);
                        wrote_420 = true;
                        continue;
                    }
                } else if code == "440" {
                    if let Some(tr) = extra
                        .filter(|_| version.supports_true_color())
                        .and_then(|e| e.transparency_raw)
                    {
                        out.push_str(code_line);
                        out.push_str(line_ending);
                        out.push_str(&format!("{tr:>9}"));
                        out.push_str(line_ending);
                        wrote_440 = true;
                        continue;
                    }
                }
                out.push_str(code_line);
                out.push_str(line_ending);
                out.push_str(val_line);
                out.push_str(line_ending);
            }

            if let Some(e) = extra {
                if !wrote_370 {
                    if let Some(lw) = e.line_weight_hundredths_mm {
                        out.push_str("370");
                        out.push_str(line_ending);
                        out.push_str(&format!("{lw:>6}"));
                        out.push_str(line_ending);
                    }
                }
                if version.supports_true_color() && !wrote_420 {
                    if let Some(rgb) = e.true_color_rgb {
                        out.push_str("420");
                        out.push_str(line_ending);
                        out.push_str(&format!("{rgb:>9}"));
                        out.push_str(line_ending);
                    }
                }
                if version.supports_true_color() && !wrote_440 {
                    if let Some(tr) = e.transparency_raw {
                        out.push_str("440");
                        out.push_str(line_ending);
                        out.push_str(&format!("{tr:>9}"));
                        out.push_str(line_ending);
                    }
                }
            }
            entry.clear();
        };

    while i + 1 < lines.len() {
        let code_line = lines[i];
        let val_line = lines[i + 1];
        let code = code_line.trim();
        let val = val_line.trim();

        if code == "0" && val == "SECTION" {
            if in_layer_entry {
                flush_layer_entry(&mut out, &mut entry_lines, current_layer_name.as_deref());
                in_layer_entry = false;
                current_layer_name = None;
            }
            in_tables = false;
            in_layer_table = false;
        } else if code == "2" && val == "TABLES" && !in_layer_entry {
            in_tables = true;
        } else if in_tables && code == "0" && val == "TABLE" {
            in_layer_table = false;
        } else if in_tables && code == "2" && val == "LAYER" && !in_layer_entry {
            in_layer_table = true;
        } else if in_layer_table && code == "0" {
            if in_layer_entry {
                flush_layer_entry(&mut out, &mut entry_lines, current_layer_name.as_deref());
                current_layer_name = None;
            }
            if val == "LAYER" {
                in_layer_entry = true;
                entry_lines.push((code_line, val_line));
                i += 2;
                continue;
            }
            in_layer_entry = false;
            if val == "ENDTAB" {
                in_layer_table = false;
            }
        } else if in_layer_entry {
            if code == "2" && current_layer_name.is_none() {
                current_layer_name = Some(val.to_string());
            }
            entry_lines.push((code_line, val_line));
            i += 2;
            continue;
        }

        out.push_str(code_line);
        out.push_str(line_ending);
        out.push_str(val_line);
        out.push_str(line_ending);
        i += 2;
    }

    if in_layer_entry {
        flush_layer_entry(&mut out, &mut entry_lines, current_layer_name.as_deref());
    }
    if i < lines.len() {
        out.push_str(lines[i]);
        out.push_str(line_ending);
    }

    out
}

/// Find the AutoCAD Color Index (`1..=255`) whose standard sRGB palette entry
/// is closest (Euclidean RGB squared distance) to `rgb`.
pub(crate) fn nearest_aci(rgb: [u8; 3]) -> u8 {
    let mut best_idx = 7u8;
    let mut best_dist = i64::MAX;
    for idx in 1u8..=255u8 {
        let p = aci_to_rgb(idx);
        let dr = rgb[0] as i64 - p[0] as i64;
        let dg = rgb[1] as i64 - p[1] as i64;
        let db = rgb[2] as i64 - p[2] as i64;
        let dist = dr * dr + dg * dg + db * db;
        if dist < best_dist {
            best_dist = dist;
            best_idx = idx;
        }
    }
    best_idx
}

/// Default AutoCAD 2020 modelspace ACI palette matching `ezdxf.colors.DXF_DEFAULT_COLORS`.
const DXF_DEFAULT_COLORS: [u32; 256] = [
    0x000000, // dummy value for index [0]
    0xFF0000, 0xFFFF00, 0x00FF00, 0x00FFFF, 0x0000FF, 0xFF00FF, 0xFFFFFF, 0x808080, 0xC0C0C0,
    0xFF0000, 0xFF7F7F, 0xA50000, 0xA55252, 0x7F0000, 0x7F3F3F, 0x4C0000, 0x4C2626, 0x260000,
    0x261313, 0xFF3F00, 0xFF9F7F, 0xA52900, 0xA56752, 0x7F1F00, 0x7F4F3F, 0x4C1300, 0x4C2F26,
    0x260900, 0x261713, 0xFF7F00, 0xFFBF7F, 0xA55200, 0xA57C52, 0x7F3F00, 0x7F5F3F, 0x4C2600,
    0x4C3926, 0x261300, 0x261C13, 0xFFBF00, 0xFFDF7F, 0xA57C00, 0xA59152, 0x7F5F00, 0x7F6F3F,
    0x4C3900, 0x4C4226, 0x261C00, 0x262113, 0xFFFF00, 0xFFFF7F, 0xA5A500, 0xA5A552, 0x7F7F00,
    0x7F7F3F, 0x4C4C00, 0x4C4C26, 0x262600, 0x262613, 0xBFFF00, 0xDFFF7F, 0x7CA500, 0x91A552,
    0x5F7F00, 0x6F7F3F, 0x394C00, 0x424C26, 0x1C2600, 0x212613, 0x7FFF00, 0xBFFF7F, 0x52A500,
    0x7CA552, 0x3F7F00, 0x5F7F3F, 0x264C00, 0x394C26, 0x132600, 0x1C2613, 0x3FFF00, 0x9FFF7F,
    0x29A500, 0x67A552, 0x1F7F00, 0x4F7F3F, 0x134C00, 0x2F4C26, 0x092600, 0x172613, 0x00FF00,
    0x7FFF7F, 0x00A500, 0x52A552, 0x007F00, 0x3F7F3F, 0x004C00, 0x264C26, 0x002600, 0x132613,
    0x00FF3F, 0x7FFF9F, 0x00A529, 0x52A567, 0x007F1F, 0x3F7F4F, 0x004C13, 0x264C2F, 0x002609,
    0x135817, 0x00FF7F, 0x7FFFBF, 0x00A552, 0x52A57C, 0x007F3F, 0x3F7F5F, 0x004C26, 0x264C39,
    0x002613, 0x13581C, 0x00FFBF, 0x7FFFDF, 0x00A57C, 0x52A591, 0x007F5F, 0x3F7F6F, 0x004C39,
    0x264C42, 0x00261C, 0x135858, 0x00FFFF, 0x7FFFFF, 0x00A5A5, 0x52A5A5, 0x007F7F, 0x3F7F7F,
    0x004C4C, 0x264C4C, 0x002626, 0x135858, 0x00BFFF, 0x7FDFFF, 0x007CA5, 0x5291A5, 0x005F7F,
    0x3F6F7F, 0x00394C, 0x26427E, 0x001C26, 0x135858, 0x007FFF, 0x7FBFFF, 0x0052A5, 0x527CA5,
    0x003F7F, 0x3F5F7F, 0x00264C, 0x26397E, 0x001326, 0x131C58, 0x003FFF, 0x7F9FFF, 0x0029A5,
    0x5267A5, 0x001F7F, 0x3F4F7F, 0x00134C, 0x262F7E, 0x000926, 0x131758, 0x0000FF, 0x7F7FFF,
    0x0000A5, 0x5252A5, 0x00007F, 0x3F3F7F, 0x00004C, 0x26267E, 0x000026, 0x131358, 0x3F00FF,
    0x9F7FFF, 0x2900A5, 0x6752A5, 0x1F007F, 0x4F3F7F, 0x13004C, 0x2F267E, 0x090026, 0x171358,
    0x7F00FF, 0xBF7FFF, 0x5200A5, 0x7C52A5, 0x3F007F, 0x5F3F7F, 0x26004C, 0x39267E, 0x130026,
    0x1C1358, 0xBF00FF, 0xDF7FFF, 0x7C00A5, 0x9152A5, 0x5F007F, 0x6F3F7F, 0x39004C, 0x42264C,
    0x1C0026, 0x581358, 0xFF00FF, 0xFF7FFF, 0xA500A5, 0xA552A5, 0x7F007F, 0x7F3F7F, 0x4C004C,
    0x4C264C, 0x260026, 0x581358, 0xFF00BF, 0xFF7FDF, 0xA5007C, 0xA55291, 0x7F005F, 0x7F3F6F,
    0x4C0039, 0x4C2642, 0x26001C, 0x581358, 0xFF007F, 0xFF7FBF, 0xA50052, 0xA5527C, 0x7F003F,
    0x7F3F5F, 0x4C0026, 0x4C2639, 0x260013, 0x58131C, 0xFF003F, 0xFF7F9F, 0xA50029, 0xA55267,
    0x7F001F, 0x7F3F4F, 0x4C0013, 0x4C262F, 0x260009, 0x581317, 0x000000, 0x656565, 0x666666,
    0x999999, 0xCCCCCC, 0xFFFFFF,
];

/// Standard AutoCAD Color Index (`1..=255`) to sRGB lookup matching `ezdxf.colors.aci2rgb`.
pub(crate) fn aci_to_rgb(index: u8) -> [u8; 3] {
    let hex = DXF_DEFAULT_COLORS[index as usize];
    [
        ((hex >> 16) & 0xFF) as u8,
        ((hex >> 8) & 0xFF) as u8,
        (hex & 0xFF) as u8,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::geometry::Plane;
    use b123d_topology::{Face, Wire};

    #[test]
    fn aci_matching_matches_upstream() {
        assert_eq!(nearest_aci([255, 0, 0]), 1);
        assert_eq!(nearest_aci([0, 0, 255]), 5);
        assert_eq!(nearest_aci([0, 0, 0]), 250);
    }

    #[test]
    fn export_dxf_layers_linetypes_and_true_color() {
        let mut exporter = ExportDXF::new(DxfExportOptions {
            version: DxfVersion::R2013,
            unit: Unit::Mm,
            color: Some(Color::from_rgb(1.0, 0.0, 0.0)),
            line_weight: Some(0.25),
            line_type: Some(LineType::Continuous),
            ..Default::default()
        })
        .unwrap();
        exporter
            .add_layer(
                "hidden",
                Some(Color::from_rgba(0.0, 0.0, 1.0, 0.5)),
                Some(0.13),
                Some(LineType::Dashed),
            )
            .unwrap();

        let rect = Face::make_rect(20.0, 10.0, &Plane::XY).unwrap();
        exporter.add_shape(rect.as_ref(), "0").unwrap();
        let line = Edge::make_line((0.0, 0.0), (20.0, 10.0)).unwrap();
        exporter.add_shape(line.as_ref(), "hidden").unwrap();

        let has_code = |text: &str, target: &str| -> bool {
            let lines: Vec<&str> = text.lines().collect();
            lines
                .as_chunks::<2>()
                .0
                .iter()
                .any(|pair| pair[0].trim() == target)
        };

        let dxf_str = exporter.to_dxf_string().unwrap();
        assert!(dxf_str.contains("AC1027"));
        assert!(dxf_str.contains("DASHED"));
        assert!(has_code(&dxf_str, "420"));
        assert!(has_code(&dxf_str, "440"));
        assert!(has_code(&dxf_str, "370"));

        // Ensure the generated DXF parses back cleanly with `dxf::Drawing::load`.
        let mut cursor = std::io::Cursor::new(dxf_str.as_bytes());
        let reloaded = DxfDrawing::load(&mut cursor).unwrap();
        assert!(reloaded.entities().count() >= 5);
        assert!(reloaded.line_types().any(|lt| lt.name == "DASHED"));
    }

    #[test]
    fn export_dxf_r2004_and_r2000_versions() {
        let edge = Edge::make_circle(5.0, Plane::XY, 0.0, 360.0).unwrap();

        let mut e2004 = ExportDXF::new(DxfExportOptions {
            version: DxfVersion::R2004,
            color: Some(Color::from_rgb(0.0, 1.0, 0.0)),
            ..Default::default()
        })
        .unwrap();
        e2004.add_shape(edge.as_ref(), "0").unwrap();
        let s2004 = e2004.to_dxf_string().unwrap();
        assert!(s2004.contains("AC1018"));
        assert!(s2004.contains("420"));

        let mut e2000 = ExportDXF::new(DxfExportOptions {
            version: DxfVersion::R2000,
            color: Some(Color::from_rgb(1.0, 0.0, 0.0)),
            ..Default::default()
        })
        .unwrap();
        e2000.add_shape(edge.as_ref(), "0").unwrap();
        let s2000 = e2000.to_dxf_string().unwrap();
        assert!(s2000.contains("AC1015"));
        let has_420_in_layers = {
            let lines: Vec<&str> = s2000.lines().collect();
            let mut in_layer = false;
            let mut found = false;
            for pair in lines.as_chunks::<2>().0 {
                let (c, v) = (pair[0].trim(), pair[1].trim());
                if c == "0" {
                    in_layer = v == "LAYER";
                } else if in_layer && c == "420" {
                    found = true;
                }
            }
            found
        };
        assert!(!has_420_in_layers);
    }

    #[test]
    fn export_dxf_binary_header() {
        let wire = Wire::make_rect(10.0, 5.0, Plane::XY).unwrap();
        let mut exporter = ExportDXF::default_mm().unwrap();
        exporter.add_shape(wire.as_ref(), "0").unwrap();
        let mut buf = Vec::new();
        exporter.write_with_format(&mut buf, false).unwrap();
        assert!(buf.starts_with(b"AutoCAD Binary DXF"));
    }
}
