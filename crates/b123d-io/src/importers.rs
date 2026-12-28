//! Multi-format CAD importers for `b123d-io`.
//!
//! Ports upstream `build123d/importers.py` covering:
//! - STEP (`STEPCAFControl_Reader` via XCAF document traversal preserving
//!   assembly hierarchy, names, colors, layers, and placements)
//! - ASCII & binary BREP (`BRepTools` / `BinTools`)
//! - IGES (`IGESControl_Reader`)
//! - STL (`StlAPI_Reader`) with unit rescaling
//! - SVG via pure-Rust `roxmltree` + `kurbo` (replacing `ocpsvg` and
//!   `svgpathtools`), handling `<path>` commands, `<rect>`, `<circle>`,
//!   `<ellipse>`, `<polygon>`, `<polyline>`, `<line>`, `<g>` nesting, affine
//!   transforms, inline/inherited styles and colors, visibility, labels,
//!   Y-flipping, and viewBox alignment.

use std::collections::HashMap;
use std::path::Path;
use std::str::FromStr;

use b123d_core::enums::{AngularDirection, ShapeType, Unit};
use b123d_core::geometry::bbox::to_align_offset;
use b123d_core::geometry::{Color, Location, Plane, Vector};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::common::OcctXcafDoc;
use b123d_occt_sys::gp::ffi::Trsf4x4;
use b123d_occt_sys::xcaf_io::ffi as xcaf_ffi;
use b123d_topology::types::{Edge, Face, Shape, ShapeList, Wire};
use kurbo::{Affine, BezPath, PathEl, Point, Shape as KurboShape};
use nalgebra::{Matrix3, Rotation3, UnitQuaternion};
use roxmltree::{Document as XmlDocument, Node as XmlNode};

use crate::options::{ImportedDocument, ImportedNode, StepImportOptions, SvgImportOptions};

const INKSCAPE_NS: &str = "http://www.inkscape.org/namespaces/inkscape";
const SVG_POINT_EPS: f64 = 1e-9;
const SVG_CLOSURE_TOL: f64 = 1e-6;
const BEZIER_APPROX_TOL: f64 = 1e-3;
const KAPPA_CIRCLE: f64 = 0.552_284_749_830_793_6; // 4 * (sqrt(2) - 1) / 3

// ---------------------------------------------------------------------------
// STEP import (XCAF hierarchy / names / colors / layers)
// ---------------------------------------------------------------------------

/// Clean an XCAF label name matching upstream `importers.py`:
/// drop Unicode control characters and replace `'/'` (path separator) with `'_'`.
fn clean_step_label(raw: &str) -> String {
    raw.chars()
        .filter(|ch| !ch.is_control())
        .map(|ch| if ch == '/' { '_' } else { ch })
        .collect()
}

/// Convert an OCCT row-major 3x4 transform into a rigid [`Location`].
fn location_from_3x4(m: &[f64; 12]) -> Result<Location> {
    if m.iter().any(|v| !v.is_finite()) {
        return Err(B123dError::invalid_geometry(
            "XCAF location_3x4 contains non-finite values",
        ));
    }
    let trsf = Trsf4x4 {
        m: [
            m[0], m[1], m[2], m[3], //
            m[4], m[5], m[6], m[7], //
            m[8], m[9], m[10], m[11], //
            0.0, 0.0, 0.0, 1.0,
        ],
    };
    if let Ok(loc) = Location::from_trsf4x4(trsf) {
        return Ok(loc);
    }

    // Fallback: polar-orthogonalize tiny numerical drift from third-party STEP writers.
    let mat = Matrix3::new(m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]);
    let svd = mat.svd(true, true);
    let (Some(u), Some(v_t)) = (svd.u, svd.v_t) else {
        return Err(B123dError::conversion(
            "failed to orthogonalize XCAF rotation matrix",
        ));
    };
    let mut r = u * v_t;
    if r.determinant() < 0.0 {
        let mut u_fix = u;
        u_fix.set_column(2, &(-u.column(2)));
        r = u_fix * v_t;
    }
    let rot3 = Rotation3::from_matrix_unchecked(r);
    let quat =
        UnitQuaternion::new_normalize(UnitQuaternion::from_rotation_matrix(&rot3).into_inner());
    Ok(Location {
        position: Vector {
            x: m[3],
            y: m[7],
            z: m[11],
        },
        rotation: quat,
    })
}

/// Infer the closest length [`Unit`] from an XCAF document's scale-in-meters value.
fn unit_from_meters(meters: f64) -> Unit {
    const LENGTH_UNITS: [Unit; 6] = [Unit::Mc, Unit::Mm, Unit::Cm, Unit::M, Unit::In, Unit::Ft];
    if !meters.is_finite() || meters <= 0.0 {
        return Unit::Mm;
    }
    for unit in LENGTH_UNITS {
        if let Some(scale) = unit.to_meters_scale() {
            if (meters - scale).abs() <= scale * 1e-6 {
                return unit;
            }
        }
    }
    Unit::Mm
}

/// Reconstruct an [`ImportedDocument`] tree from an `OcctXcafDoc` via
/// `xcaf_doc_traverse`.
///
/// Uses a preorder ancestor stack keyed by entry string so DAG assemblies that
/// instantiate the same prototype label multiple times remain structurally exact.
fn xcaf_doc_to_document(doc: &OcctXcafDoc) -> Result<ImportedDocument> {
    let unit = unit_from_meters(xcaf_ffi::xcaf_doc_get_length_unit_meters(doc));
    let flat_nodes = xcaf_ffi::xcaf_doc_traverse(doc).map_err(B123dError::occt)?;

    struct BuilderNode {
        entry: String,
        imported: ImportedNode,
    }

    let mut nodes: Vec<BuilderNode> = Vec::with_capacity(flat_nodes.len());
    let mut children_by_idx: Vec<Vec<usize>> = vec![Vec::new(); flat_nodes.len()];
    let mut root_indices: Vec<usize> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();

    for info in flat_nodes {
        let label = clean_step_label(&info.name);
        let color = if info.has_color {
            Some(Color::from_linear_rgba(info.color_rgba))
        } else {
            None
        };
        let layer = (!info.layer.is_empty()).then_some(info.layer);
        let location = location_from_3x4(&info.location_3x4)?;

        let shape = if info.is_assembly {
            Shape::empty_compound()
        } else if info.is_reference {
            let raw = xcaf_ffi::xcaf_doc_get_shape(doc, &info.referred_entry)
                .map_err(B123dError::occt)?;
            Shape::from_raw_checked(raw)?
        } else {
            let raw = xcaf_ffi::xcaf_doc_get_shape(doc, &info.entry).map_err(B123dError::occt)?;
            let mut s = Shape::from_raw_checked(raw)?;
            // `location` is applied later by `ImportedNode::into_shape`, so strip
            // any self-location already attached to the non-reference shape to
            // prevent double-transformation.
            if location != Location::default() {
                s.locate(Location::identity())?;
            }
            s
        };

        let idx = nodes.len();
        nodes.push(BuilderNode {
            entry: info.entry,
            imported: ImportedNode {
                label,
                shape,
                location,
                color,
                layer,
                children: Vec::new(),
            },
        });

        if info.parent_entry.is_empty() {
            stack.clear();
            root_indices.push(idx);
        } else {
            while let Some(&top) = stack.last() {
                if nodes[top].entry == info.parent_entry {
                    break;
                }
                stack.pop();
            }
            if let Some(&parent_idx) = stack.last() {
                children_by_idx[parent_idx].push(idx);
            } else {
                root_indices.push(idx);
            }
        }
        stack.push(idx);
    }

    let mut slots: Vec<Option<ImportedNode>> =
        nodes.into_iter().map(|n| Some(n.imported)).collect();
    fn take_tree(
        idx: usize,
        slots: &mut [Option<ImportedNode>],
        children_by_idx: &[Vec<usize>],
    ) -> ImportedNode {
        let mut node = slots[idx].take().expect("node index taken once");
        node.children = children_by_idx[idx]
            .iter()
            .map(|&child_idx| take_tree(child_idx, slots, children_by_idx))
            .collect();
        node
    }

    let roots = root_indices
        .into_iter()
        .map(|idx| take_tree(idx, &mut slots, &children_by_idx))
        .collect();

    Ok(ImportedDocument {
        unit,
        roots,
        metadata: HashMap::new(),
    })
}

/// Convert an [`ImportedDocument`] into a single [`Shape`], applying upstream
/// `import_step` single-free-shape and single-located-shape unwrapping rules.
fn document_to_step_shape(doc: ImportedDocument) -> Result<Shape> {
    let mut roots: Vec<Shape> = Vec::with_capacity(doc.roots.len());
    for root in doc.roots {
        roots.push(root.into_shape()?);
    }

    let mut result = if roots.len() == 1 {
        roots.pop().unwrap()
    } else if roots.is_empty() {
        Shape::empty_compound()
    } else {
        let comp = b123d_topology::types::Compound::from_shapes(roots)?;
        comp.into_shape()
    };

    // A shape exported with a non-identity location is stored by OCCT as an
    // assembly wrapping a single instance carrying the same label (or the
    // generated `=>[...]` instance name). Unwrap it to match upstream #1014.
    if result.shape_type() == ShapeType::Compound && result.children.len() == 1 {
        let unwrap = {
            let placed = &result.children[0];
            placed.children.is_empty()
                && (placed.label == result.label || result.label.starts_with("=>["))
                && result.location() == Location::default()
        };
        if unwrap {
            let root_color = result.color;
            let mut placed = result.children.pop().unwrap();
            if placed.color.is_none() {
                placed.color = root_color;
            }
            result = placed;
        }
    }

    Ok(result)
}

/// Import a STEP file into a structured [`ImportedDocument`] preserving XCAF
/// hierarchy, names, colors, layers, and length unit.
pub fn import_step_document(
    path: impl AsRef<Path>,
    options: &StepImportOptions,
) -> Result<ImportedDocument> {
    let path_ref = path.as_ref();
    if !path_ref.exists() {
        return Err(B123dError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("STEP file not found: {}", path_ref.display()),
        )));
    }
    let path_str = path_ref
        .to_str()
        .ok_or_else(|| B123dError::invalid_argument("STEP path must be valid UTF-8"))?;
    let doc = xcaf_ffi::step_read_file(path_str, &options.to_ffi()).map_err(B123dError::occt)?;
    xcaf_doc_to_document(&doc)
}

/// Import STEP data from an in-memory byte slice into a structured [`ImportedDocument`].
pub fn import_step_document_bytes(
    data: &[u8],
    options: &StepImportOptions,
) -> Result<ImportedDocument> {
    if data.is_empty() {
        return Err(B123dError::invalid_argument(
            "STEP byte buffer must not be empty",
        ));
    }
    let doc = xcaf_ffi::step_read_bytes(data, "memory.step", &options.to_ffi())
        .map_err(B123dError::occt)?;
    xcaf_doc_to_document(&doc)
}

/// Import a STEP file using default [`StepImportOptions`], unwrapping single
/// free/located shapes to match upstream `importers.import_step`.
pub fn import_step(path: impl AsRef<Path>) -> Result<Shape> {
    import_step_with_options(path, &StepImportOptions::default())
}

/// Import a STEP file with explicit [`StepImportOptions`].
pub fn import_step_with_options(
    path: impl AsRef<Path>,
    options: &StepImportOptions,
) -> Result<Shape> {
    let doc = import_step_document(path, options)?;
    document_to_step_shape(doc)
}

/// Import a STEP document from an in-memory byte slice using default options.
pub fn import_step_bytes(data: &[u8]) -> Result<Shape> {
    import_step_bytes_with_options(data, &StepImportOptions::default())
}

/// Import a STEP document from an in-memory byte slice with explicit options.
pub fn import_step_bytes_with_options(data: &[u8], options: &StepImportOptions) -> Result<Shape> {
    let doc = import_step_document_bytes(data, options)?;
    document_to_step_shape(doc)
}

// ---------------------------------------------------------------------------
// BREP import (ASCII & binary)
// ---------------------------------------------------------------------------

/// Import a shape from an ASCII (`binary = false`) or binary (`binary = true`)
/// OpenCASCADE BREP file.
pub fn import_brep(path: impl AsRef<Path>, binary: bool) -> Result<Shape> {
    let path_ref = path.as_ref();
    if !path_ref.exists() {
        return Err(B123dError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("BREP file not found: {}", path_ref.display()),
        )));
    }
    let path_str = path_ref
        .to_str()
        .ok_or_else(|| B123dError::invalid_argument("BREP path must be valid UTF-8"))?;
    let raw = if binary {
        xcaf_ffi::bin_read_file(path_str)
    } else {
        xcaf_ffi::brep_read_file(path_str)
    }
    .map_err(B123dError::occt)?;
    Shape::from_raw_checked(raw)
}

/// Import a shape from an in-memory ASCII (`binary = false`) or binary
/// (`binary = true`) OpenCASCADE BREP byte slice.
pub fn import_brep_bytes(data: &[u8], binary: bool) -> Result<Shape> {
    if data.is_empty() {
        return Err(B123dError::invalid_argument(
            "BREP byte buffer must not be empty",
        ));
    }
    let raw = if binary {
        xcaf_ffi::bin_read_bytes(data)
    } else {
        xcaf_ffi::brep_read_bytes(data)
    }
    .map_err(B123dError::occt)?;
    Shape::from_raw_checked(raw)
}

// ---------------------------------------------------------------------------
// IGES import
// ---------------------------------------------------------------------------

/// Import a shape from an IGES file (reading all entities).
pub fn import_iges(path: impl AsRef<Path>) -> Result<Shape> {
    import_iges_with_visibility(path, false)
}

/// Import a shape from an IGES file with explicit visibility filtering.
pub fn import_iges_with_visibility(
    path: impl AsRef<Path>,
    read_only_visible: bool,
) -> Result<Shape> {
    let path_ref = path.as_ref();
    if !path_ref.exists() {
        return Err(B123dError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("IGES file not found: {}", path_ref.display()),
        )));
    }
    let path_str = path_ref
        .to_str()
        .ok_or_else(|| B123dError::invalid_argument("IGES path must be valid UTF-8"))?;
    let raw = xcaf_ffi::iges_read_file(path_str, read_only_visible).map_err(B123dError::occt)?;
    Shape::from_raw_checked(raw)
}

// ---------------------------------------------------------------------------
// STL import (with unit rescaling)
// ---------------------------------------------------------------------------

fn validate_stl_unit(model_unit: Unit) -> Result<f64> {
    model_unit.to_mm_scale().ok_or_else(|| {
        B123dError::invalid_argument(format!(
            "invalid STL model_unit `{model_unit}`; expected a length unit (mc, mm, cm, m, in, ft)"
        ))
    })
}

/// Import an STL mesh file as a triangulated [`Shape`] (`Face`/`Shell`),
/// rescaling coordinates from `model_unit` into millimeters.
pub fn import_stl(path: impl AsRef<Path>, model_unit: Unit) -> Result<Shape> {
    let scale_factor = validate_stl_unit(model_unit)?;
    let path_ref = path.as_ref();
    if !path_ref.exists() {
        return Err(B123dError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("STL file not found: {}", path_ref.display()),
        )));
    }
    let path_str = path_ref
        .to_str()
        .ok_or_else(|| B123dError::invalid_argument("STL path must be valid UTF-8"))?;
    let raw = xcaf_ffi::stl_read_file(path_str).map_err(B123dError::occt)?;
    let shape = Shape::from_raw_checked(raw)?;
    if (scale_factor - 1.0).abs() > f64::EPSILON {
        shape.scaled(scale_factor, Some(Vector::default()))
    } else {
        Ok(shape)
    }
}

/// Import an STL mesh from an in-memory byte slice, rescaling from `model_unit`
/// into millimeters.
pub fn import_stl_bytes(data: &[u8], model_unit: Unit) -> Result<Shape> {
    let scale_factor = validate_stl_unit(model_unit)?;
    if data.is_empty() {
        return Err(B123dError::invalid_argument(
            "STL byte buffer must not be empty",
        ));
    }
    let raw = xcaf_ffi::stl_read_bytes(data).map_err(B123dError::occt)?;
    let shape = Shape::from_raw_checked(raw)?;
    if (scale_factor - 1.0).abs() > f64::EPSILON {
        shape.scaled(scale_factor, Some(Vector::default()))
    } else {
        Ok(shape)
    }
}

// ---------------------------------------------------------------------------
// SVG import (`roxmltree` + `kurbo`, replacing `ocpsvg` / `svgpathtools`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct SvgViewBox {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

#[derive(Debug, Clone)]
struct SvgStyle {
    fill: Option<Color>,
    fill_explicit_none: bool,
    stroke: Option<Color>,
    fill_opacity: f64,
    stroke_opacity: f64,
    opacity: f64,
    visible: bool,
}

impl Default for SvgStyle {
    fn default() -> Self {
        Self {
            // SVG default fill is black, default stroke is none.
            fill: Some(Color::from_rgb(0.0, 0.0, 0.0)),
            fill_explicit_none: false,
            stroke: None,
            fill_opacity: 1.0,
            stroke_opacity: 1.0,
            opacity: 1.0,
            visible: true,
        }
    }
}

impl SvgStyle {
    fn resolved_color(&self) -> Color {
        if !self.fill_explicit_none {
            if let Some(mut c) = self.fill {
                c.a = (c.a * self.fill_opacity * self.opacity).clamp(0.0, 1.0);
                return c;
            }
        }
        if let Some(mut c) = self.stroke {
            c.a = (c.a * self.stroke_opacity * self.opacity).clamp(0.0, 1.0);
            return c;
        }
        Color::from_rgb(0.0, 0.0, 0.0)
    }

    fn is_filled(&self) -> bool {
        !self.fill_explicit_none && self.fill.is_some()
    }
}

fn parse_inline_style(style_attr: &str) -> HashMap<&str, &str> {
    let mut map = HashMap::new();
    for decl in style_attr.split(';') {
        if let Some((key, val)) = decl.split_once(':') {
            let k = key.trim();
            let v = val.trim();
            if !k.is_empty() && !v.is_empty() {
                map.insert(k, v);
            }
        }
    }
    map
}

fn parse_svg_paint(value: &str) -> (bool, Option<Color>) {
    let trimmed = value.trim();
    if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("transparent") {
        return (true, None);
    }
    if trimmed.eq_ignore_ascii_case("currentColor") {
        return (false, Some(Color::from_rgb(0.0, 0.0, 0.0)));
    }
    if trimmed.starts_with("url(") {
        return (false, Some(Color::from_rgb(0.0, 0.0, 0.0)));
    }
    match Color::from_str(trimmed) {
        Ok(c) => (false, Some(c)),
        Err(_) => (false, None),
    }
}

fn parse_opacity(value: &str) -> Option<f64> {
    value
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0))
}

fn resolve_style(parent: &SvgStyle, node: XmlNode<'_, '_>) -> (SvgStyle, bool) {
    let inline = node
        .attribute("style")
        .map(parse_inline_style)
        .unwrap_or_default();

    let get_prop =
        |name: &str| -> Option<&str> { inline.get(name).copied().or_else(|| node.attribute(name)) };

    let mut style = parent.clone();
    let display_none = get_prop("display").is_some_and(|v| v.trim().eq_ignore_ascii_case("none"));

    if let Some(vis) = get_prop("visibility") {
        let vis_l = vis.trim().to_ascii_lowercase();
        style.visible = !matches!(vis_l.as_str(), "hidden" | "collapse");
    }

    if let Some(op) = get_prop("opacity").and_then(parse_opacity) {
        style.opacity *= op;
    }
    if let Some(fop) = get_prop("fill-opacity").and_then(parse_opacity) {
        style.fill_opacity = fop;
    }
    if let Some(sop) = get_prop("stroke-opacity").and_then(parse_opacity) {
        style.stroke_opacity = sop;
    }

    if let Some(fill) = get_prop("fill") {
        let (is_none, col) = parse_svg_paint(fill);
        if is_none {
            style.fill = None;
            style.fill_explicit_none = true;
        } else if let Some(c) = col {
            style.fill = Some(c);
            style.fill_explicit_none = false;
        }
    }

    if let Some(stroke) = get_prop("stroke") {
        let (is_none, col) = parse_svg_paint(stroke);
        if is_none {
            style.stroke = None;
        } else if let Some(c) = col {
            style.stroke = Some(c);
        }
    }

    (style, display_none)
}

fn parse_svg_number(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let numeric_end = trimmed
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '+' | '-' | 'e' | 'E')))
        .unwrap_or(trimmed.len());
    trimmed[..numeric_end]
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
}

fn parse_number_list(raw: &str) -> Vec<f64> {
    let mut out = Vec::new();
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        if bytes[i] == b'+' || bytes[i] == b'-' {
            i += 1;
        }
        let mut seen_dot = false;
        while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii_digit() {
                i += 1;
            } else if b == b'.' && !seen_dot {
                seen_dot = true;
                i += 1;
            } else {
                break;
            }
        }
        if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
            let exp_start = i;
            i += 1;
            if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                i += 1;
            }
            let digits_start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i == digits_start {
                i = exp_start;
            }
        }
        if i == start {
            break;
        }
        if let Ok(v) = raw[start..i].parse::<f64>() {
            if v.is_finite() {
                out.push(v);
            }
        }
    }
    out
}

fn parse_svg_transform(raw: &str) -> Affine {
    let mut acc = Affine::IDENTITY;
    let mut rest = raw.trim();
    while let Some(open) = rest.find('(') {
        let name = rest[..open].trim().trim_start_matches(',');
        let name = name.trim();
        let after_open = &rest[open + 1..];
        let Some(close) = after_open.find(')') else {
            break;
        };
        let args = parse_number_list(&after_open[..close]);
        let local = match name {
            "matrix" if args.len() == 6 => {
                Affine::new([args[0], args[1], args[2], args[3], args[4], args[5]])
            }
            "translate" if !args.is_empty() => {
                let tx = args[0];
                let ty = args.get(1).copied().unwrap_or(0.0);
                Affine::translate((tx, ty))
            }
            "scale" if !args.is_empty() => {
                let sx = args[0];
                let sy = args.get(1).copied().unwrap_or(sx);
                Affine::scale_non_uniform(sx, sy)
            }
            "rotate" if !args.is_empty() => {
                let rad = args[0].to_radians();
                if args.len() >= 3 {
                    let (cx, cy) = (args[1], args[2]);
                    Affine::translate((cx, cy))
                        * Affine::rotate(rad)
                        * Affine::translate((-cx, -cy))
                } else {
                    Affine::rotate(rad)
                }
            }
            "skewX" if !args.is_empty() => {
                let t = args[0].to_radians().tan();
                Affine::new([1.0, 0.0, t, 1.0, 0.0, 0.0])
            }
            "skewY" if !args.is_empty() => {
                let t = args[0].to_radians().tan();
                Affine::new([1.0, t, 0.0, 1.0, 0.0, 0.0])
            }
            _ => Affine::IDENTITY,
        };
        acc *= local;
        rest = after_open[close + 1..].trim();
    }
    acc
}

fn parse_viewbox(svg_root: XmlNode<'_, '_>) -> SvgViewBox {
    if let Some(vb) = svg_root.attribute("viewBox") {
        let nums = parse_number_list(vb);
        if nums.len() == 4 {
            return SvgViewBox {
                x: nums[0],
                y: nums[1],
                w: nums[2],
                h: nums[3],
            };
        }
    }
    let w = svg_root
        .attribute("width")
        .and_then(parse_svg_number)
        .unwrap_or(0.0);
    let h = svg_root
        .attribute("height")
        .and_then(parse_svg_number)
        .unwrap_or(0.0);
    SvgViewBox {
        x: 0.0,
        y: 0.0,
        w,
        h,
    }
}

fn resolve_label(node: XmlNode<'_, '_>, label_by: &str) -> String {
    if let Some(rest) = label_by.strip_prefix('{') {
        if let Some((ns, local)) = rest.split_once('}') {
            return node.attribute((ns, local)).unwrap_or("").to_string();
        }
    }
    if let Some((prefix, local)) = label_by.split_once(':') {
        let ns = if prefix == "inkscape" {
            Some(INKSCAPE_NS)
        } else {
            node.lookup_namespace_uri(Some(prefix))
        };
        if let Some(ns_uri) = ns {
            if let Some(v) = node.attribute((ns_uri, local)) {
                return v.to_string();
            }
        }
    }
    node.attribute(label_by).unwrap_or("").to_string()
}

fn pt_dist(a: Point, b: Point) -> f64 {
    ((b.x - a.x).powi(2) + (b.y - a.y).powi(2)).sqrt()
}

fn p_to_arr(p: Point) -> [f64; 3] {
    [p.x, p.y, 0.0]
}

struct SubpathEdges {
    edges: Vec<Edge>,
    closed: bool,
    start: Point,
    current: Point,
}

fn bezpath_to_subpaths(path: &BezPath) -> Result<Vec<SubpathEdges>> {
    let mut subpaths: Vec<SubpathEdges> = Vec::new();
    let mut active: Option<SubpathEdges> = None;

    for el in path.elements() {
        match *el {
            PathEl::MoveTo(p) => {
                if let Some(sp) = active.take() {
                    if !sp.edges.is_empty() {
                        subpaths.push(sp);
                    }
                }
                active = Some(SubpathEdges {
                    edges: Vec::new(),
                    closed: false,
                    start: p,
                    current: p,
                });
            }
            PathEl::LineTo(p) => {
                if let Some(sp) = active.as_mut() {
                    if pt_dist(sp.current, p) > SVG_POINT_EPS {
                        sp.edges
                            .push(Edge::make_line(p_to_arr(sp.current), p_to_arr(p))?);
                        sp.current = p;
                    }
                }
            }
            PathEl::QuadTo(c, p) => {
                if let Some(sp) = active.as_mut() {
                    let spread = pt_dist(sp.current, c)
                        .max(pt_dist(c, p))
                        .max(pt_dist(sp.current, p));
                    if spread > SVG_POINT_EPS {
                        sp.edges.push(Edge::make_bezier(
                            &[p_to_arr(sp.current), p_to_arr(c), p_to_arr(p)],
                            None,
                        )?);
                        sp.current = p;
                    }
                }
            }
            PathEl::CurveTo(c1, c2, p) => {
                if let Some(sp) = active.as_mut() {
                    let spread = pt_dist(sp.current, c1)
                        .max(pt_dist(c1, c2))
                        .max(pt_dist(c2, p))
                        .max(pt_dist(sp.current, p));
                    if spread > SVG_POINT_EPS {
                        sp.edges.push(Edge::make_bezier(
                            &[
                                p_to_arr(sp.current),
                                p_to_arr(c1),
                                p_to_arr(c2),
                                p_to_arr(p),
                            ],
                            None,
                        )?);
                        sp.current = p;
                    }
                }
            }
            PathEl::ClosePath => {
                if let Some(mut sp) = active.take() {
                    if pt_dist(sp.current, sp.start) > SVG_POINT_EPS {
                        sp.edges
                            .push(Edge::make_line(p_to_arr(sp.current), p_to_arr(sp.start))?);
                        sp.current = sp.start;
                    }
                    sp.closed = true;
                    if !sp.edges.is_empty() {
                        subpaths.push(sp);
                    }
                }
            }
        }
    }
    if let Some(sp) = active {
        if !sp.edges.is_empty() {
            subpaths.push(sp);
        }
    }
    Ok(subpaths)
}

fn wire_from_subpath(mut sp: SubpathEdges, force_close: bool) -> Result<(Wire, bool)> {
    let is_closed = sp.closed || pt_dist(sp.current, sp.start) <= SVG_CLOSURE_TOL;
    if !is_closed && force_close && pt_dist(sp.current, sp.start) > SVG_POINT_EPS {
        sp.edges
            .push(Edge::make_line(p_to_arr(sp.current), p_to_arr(sp.start))?);
        let wire = Wire::make_wire(&sp.edges)?;
        return Ok((wire, true));
    }
    let wire = Wire::make_wire(&sp.edges)?;
    Ok((wire, is_closed))
}

struct SvgCtx<'a> {
    opts: &'a SvgImportOptions,
    offset: Vector,
}

fn rounded_rect_path(x: f64, y: f64, w: f64, h: f64, rx: f64, ry: f64) -> BezPath {
    let mut path = BezPath::new();
    let rx = rx.clamp(0.0, w * 0.5);
    let ry = ry.clamp(0.0, h * 0.5);
    if rx <= SVG_POINT_EPS || ry <= SVG_POINT_EPS {
        path.move_to((x, y));
        path.line_to((x + w, y));
        path.line_to((x + w, y + h));
        path.line_to((x, y + h));
        path.close_path();
        return path;
    }
    let kx = rx * KAPPA_CIRCLE;
    let ky = ry * KAPPA_CIRCLE;
    let x1 = x + w;
    let y1 = y + h;

    path.move_to((x + rx, y));
    path.line_to((x1 - rx, y));
    path.curve_to((x1 - rx + kx, y), (x1, y + ry - ky), (x1, y + ry));
    path.line_to((x1, y1 - ry));
    path.curve_to((x1, y1 - ry + ky), (x1 - rx + kx, y1), (x1 - rx, y1));
    path.line_to((x + rx, y1));
    path.curve_to((x + rx - kx, y1), (x, y1 - ry + ky), (x, y1 - ry));
    path.line_to((x, y + ry));
    path.curve_to((x, y + ry - ky), (x + rx - kx, y), (x + rx, y));
    path.close_path();
    path
}

fn attach_meta(mut shape: Shape, color: Color, label: &str, offset: Vector) -> Result<Shape> {
    if offset.x.abs() > 0.0 || offset.y.abs() > 0.0 || offset.z.abs() > 0.0 {
        shape = shape.translated(offset)?;
    }
    shape.color = Some(color);
    shape.label = label.to_string();
    Ok(shape)
}

fn emit_wire_or_face(
    wire: Wire,
    closed: bool,
    style: &SvgStyle,
    label: &str,
    ctx: &SvgCtx<'_>,
    out: &mut Vec<Shape>,
) -> Result<()> {
    let color = style.resolved_color();
    if closed && style.is_filled() {
        if let Ok(face) =
            Face::make_from_wire(&wire, true).or_else(|_| Face::make_from_wire(&wire, false))
        {
            out.push(attach_meta(face.into_shape(), color, label, ctx.offset)?);
            return Ok(());
        }
    }
    out.push(attach_meta(wire.into_shape(), color, label, ctx.offset)?);
    Ok(())
}

fn emit_bezpath_shapes(
    mut path: BezPath,
    transform: Affine,
    style: &SvgStyle,
    label: &str,
    ctx: &SvgCtx<'_>,
    out: &mut Vec<Shape>,
) -> Result<()> {
    path.apply_affine(transform);
    let subpaths = bezpath_to_subpaths(&path)?;
    if subpaths.is_empty() {
        return Ok(());
    }
    let color = style.resolved_color();
    let filled = style.is_filled();

    if subpaths.len() == 1 || !filled {
        for sp in subpaths {
            let (wire, closed) = wire_from_subpath(sp, filled)?;
            emit_wire_or_face(wire, closed, style, label, ctx, out)?;
        }
        return Ok(());
    }

    // Multiple subpaths with fill enabled: attempt outer + hole grouping by bbox containment.
    let mut built: Vec<(Wire, bool, [f64; 4], f64)> = Vec::with_capacity(subpaths.len());
    for sp in subpaths {
        let (wire, closed) = wire_from_subpath(sp, true)?;
        let bbox = wire.as_ref().bounding_box()?;
        let min = bbox.min();
        let max = bbox.max();
        let area = (max.x - min.x).max(0.0) * (max.y - min.y).max(0.0);
        built.push((wire, closed, [min.x, min.y, max.x, max.y], area));
    }
    built.sort_by(|a, b| b.3.total_cmp(&a.3));

    let mut used = vec![false; built.len()];
    for i in 0..built.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let (outer, outer_closed, outer_bb, _) = &built[i];
        if !*outer_closed {
            out.push(attach_meta(
                outer.as_ref().clone(),
                color,
                label,
                ctx.offset,
            )?);
            continue;
        }
        let mut holes: Vec<Wire> = Vec::new();
        for (j, item) in built.iter().enumerate().skip(i + 1) {
            if used[j] || !item.1 {
                continue;
            }
            let bb = item.2;
            let inside = bb[0] >= outer_bb[0] - SVG_CLOSURE_TOL
                && bb[1] >= outer_bb[1] - SVG_CLOSURE_TOL
                && bb[2] <= outer_bb[2] + SVG_CLOSURE_TOL
                && bb[3] <= outer_bb[3] + SVG_CLOSURE_TOL;
            if inside {
                used[j] = true;
                holes.push(item.0.clone());
            }
        }
        if holes.is_empty() {
            emit_wire_or_face(outer.clone(), true, style, label, ctx, out)?;
        } else if let Ok(face) = Face::make_from_wire(outer, true)
            .or_else(|_| Face::make_from_wire(outer, false))
            .and_then(|outer_face| outer_face.holes_added(&holes))
        {
            out.push(attach_meta(face.into_shape(), color, label, ctx.offset)?);
        } else {
            emit_wire_or_face(outer.clone(), true, style, label, ctx, out)?;
            for hole in holes {
                emit_wire_or_face(hole, true, style, label, ctx, out)?;
            }
        }
    }
    Ok(())
}

/// Convert an SVG `<circle>` or `<ellipse>` into an exact analytic OCCT wire
/// when the 2D transform is orthogonal (no shear), falling back to a cubic
/// Bézier `kurbo::Ellipse` path otherwise.
fn emit_ellipse_shape(
    center_xy: (f64, f64),
    radii: (f64, f64),
    transform: Affine,
    style: &SvgStyle,
    label: &str,
    ctx: &SvgCtx<'_>,
    out: &mut Vec<Shape>,
) -> Result<()> {
    let (cx, cy) = center_xy;
    let (rx, ry) = radii;
    if rx <= SVG_POINT_EPS || ry <= SVG_POINT_EPS {
        return Ok(());
    }
    let coeffs = transform.as_coeffs();
    let (a, b, c, d) = (coeffs[0], coeffs[1], coeffs[2], coeffs[3]);
    let center = transform * Point::new(cx, cy);
    let col0_len = (a * a + b * b).sqrt();
    let col1_len = (c * c + d * d).sqrt();
    let dot = a * c + b * d;
    let is_orthogonal = col0_len > SVG_POINT_EPS
        && col1_len > SVG_POINT_EPS
        && dot.abs() <= 1e-7 * col0_len * col1_len;

    if is_orthogonal {
        let sx = rx * col0_len;
        let sy = ry * col1_len;
        let wire = if (sx - sy).abs() <= SVG_CLOSURE_TOL {
            Wire::make_circle(sx, Plane::from_normal(p_to_arr(center), Vector::Z)?)?
        } else {
            let x_dir = Vector::new(a / col0_len, b / col0_len, 0.0);
            let plane = Plane::new(p_to_arr(center), Some(x_dir), Vector::Z)?;
            Wire::make_ellipse(
                sx,
                sy,
                plane,
                0.0,
                0.0,
                AngularDirection::CounterClockwise,
                true,
            )?
        };
        emit_wire_or_face(wire, true, style, label, ctx, out)?;
        return Ok(());
    }

    let ellipse_path = kurbo::Ellipse::new((cx, cy), (rx, ry), 0.0).to_path(BEZIER_APPROX_TOL);
    emit_bezpath_shapes(ellipse_path, transform, style, label, ctx, out)
}

fn collect_svg_node(
    node: XmlNode<'_, '_>,
    parent_transform: Affine,
    parent_style: &SvgStyle,
    ctx: &SvgCtx<'_>,
    out: &mut Vec<Shape>,
) -> Result<()> {
    if !node.is_element() {
        return Ok(());
    }
    let tag = node.tag_name().name();
    if matches!(
        tag,
        "defs"
            | "clipPath"
            | "mask"
            | "symbol"
            | "style"
            | "title"
            | "desc"
            | "metadata"
            | "namedview"
            | "pattern"
            | "linearGradient"
            | "radialGradient"
            | "filter"
    ) {
        return Ok(());
    }

    let (style, display_none) = resolve_style(parent_style, node);
    if !ctx.opts.ignore_visibility && display_none {
        return Ok(());
    }

    let transform = match node.attribute("transform") {
        Some(t) => parent_transform * parse_svg_transform(t),
        None => parent_transform,
    };

    if matches!(tag, "svg" | "g" | "a" | "switch") {
        for child in node.children() {
            collect_svg_node(child, transform, &style, ctx, out)?;
        }
        return Ok(());
    }

    if !ctx.opts.ignore_visibility && (!style.visible || style.opacity <= 0.0) {
        return Ok(());
    }

    let label = resolve_label(node, &ctx.opts.label_by);
    let attr_f64 = |name: &str| node.attribute(name).and_then(parse_svg_number);

    match tag {
        "path" => {
            if let Some(d) = node.attribute("d") {
                if !d.trim().is_empty() {
                    let bez = BezPath::from_svg(d).map_err(|e| {
                        B123dError::conversion(format!("invalid SVG path data: {e}"))
                    })?;
                    emit_bezpath_shapes(bez, transform, &style, &label, ctx, out)?;
                }
            }
        }
        "rect" => {
            let x = attr_f64("x").unwrap_or(0.0);
            let y = attr_f64("y").unwrap_or(0.0);
            let w = attr_f64("width").unwrap_or(0.0);
            let h = attr_f64("height").unwrap_or(0.0);
            if w > SVG_POINT_EPS && h > SVG_POINT_EPS {
                let raw_rx = attr_f64("rx");
                let raw_ry = attr_f64("ry");
                let (rx, ry) = match (raw_rx, raw_ry) {
                    (Some(a), Some(b)) => (a, b),
                    (Some(a), None) => (a, a),
                    (None, Some(b)) => (b, b),
                    (None, None) => (0.0, 0.0),
                };
                let path = rounded_rect_path(x, y, w, h, rx, ry);
                emit_bezpath_shapes(path, transform, &style, &label, ctx, out)?;
            }
        }
        "circle" => {
            let cx = attr_f64("cx").unwrap_or(0.0);
            let cy = attr_f64("cy").unwrap_or(0.0);
            let r = attr_f64("r").unwrap_or(0.0);
            emit_ellipse_shape((cx, cy), (r, r), transform, &style, &label, ctx, out)?;
        }
        "ellipse" => {
            let cx = attr_f64("cx").unwrap_or(0.0);
            let cy = attr_f64("cy").unwrap_or(0.0);
            let rx = attr_f64("rx").unwrap_or(0.0);
            let ry = attr_f64("ry").unwrap_or(0.0);
            emit_ellipse_shape((cx, cy), (rx, ry), transform, &style, &label, ctx, out)?;
        }
        "line" => {
            let x1 = attr_f64("x1").unwrap_or(0.0);
            let y1 = attr_f64("y1").unwrap_or(0.0);
            let x2 = attr_f64("x2").unwrap_or(0.0);
            let y2 = attr_f64("y2").unwrap_or(0.0);
            let p1 = transform * Point::new(x1, y1);
            let p2 = transform * Point::new(x2, y2);
            if pt_dist(p1, p2) > SVG_POINT_EPS {
                let edge = Edge::make_line(p_to_arr(p1), p_to_arr(p2))?;
                let wire = Wire::make_wire(&[edge])?;
                out.push(attach_meta(
                    wire.into_shape(),
                    style.resolved_color(),
                    &label,
                    ctx.offset,
                )?);
            }
        }
        "polyline" | "polygon" => {
            if let Some(pts_attr) = node.attribute("points") {
                let coords = parse_number_list(pts_attr);
                let pts: Vec<[f64; 3]> = coords
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| p_to_arr(transform * Point::new(pair[0], pair[1])))
                    .collect();
                let close = tag == "polygon";
                if pts.len() >= if close { 3 } else { 2 } {
                    let wire = Wire::make_polygon(&pts, close)?;
                    emit_wire_or_face(wire, close, &style, &label, ctx, out)?;
                }
            }
        }
        _ => {}
    }

    Ok(())
}

/// Import shapes (`Wire` or `Face`) from an SVG file on disk using default
/// [`SvgImportOptions`].
pub fn import_svg(path: impl AsRef<Path>) -> Result<ShapeList<Shape>> {
    import_svg_with_options(path, &SvgImportOptions::default())
}

/// Import shapes (`Wire` or `Face`) from an SVG file on disk with explicit
/// [`SvgImportOptions`].
pub fn import_svg_with_options(
    path: impl AsRef<Path>,
    options: &SvgImportOptions,
) -> Result<ShapeList<Shape>> {
    let text = std::fs::read_to_string(path.as_ref())?;
    import_svg_str_with_options(&text, options)
}

/// Import shapes (`Wire` or `Face`) from an in-memory SVG XML string using
/// default [`SvgImportOptions`].
pub fn import_svg_str(svg_xml: &str) -> Result<ShapeList<Shape>> {
    import_svg_str_with_options(svg_xml, &SvgImportOptions::default())
}

/// Import shapes (`Wire` or `Face`) from an in-memory SVG XML string with
/// explicit [`SvgImportOptions`].
pub fn import_svg_str_with_options(
    svg_xml: &str,
    options: &SvgImportOptions,
) -> Result<ShapeList<Shape>> {
    let doc = XmlDocument::parse(svg_xml)
        .map_err(|e| B123dError::conversion(format!("invalid SVG XML: {e}")))?;
    let root = doc.root_element();
    if root.tag_name().name() != "svg" {
        return Err(B123dError::unsupported_format(format!(
            "expected root <svg> element, found <{}>",
            root.tag_name().name()
        )));
    }

    let vb = parse_viewbox(root);
    let (vb_min, vb_max) = if options.flip_y {
        (
            Vector::new(vb.x, -(vb.y + vb.h), 0.0),
            Vector::new(vb.x + vb.w, -vb.y, 0.0),
        )
    } else {
        (
            Vector::new(vb.x, vb.y, 0.0),
            Vector::new(vb.x + vb.w, vb.y + vb.h, 0.0),
        )
    };
    let offset = match options.align {
        Some(align) => to_align_offset(vb_min, vb_max, align, None),
        None => Vector::default(),
    };

    let base_transform = if options.flip_y {
        Affine::scale_non_uniform(1.0, -1.0)
    } else {
        Affine::IDENTITY
    };
    let base_style = SvgStyle::default();
    let ctx = SvgCtx {
        opts: options,
        offset,
    };
    let mut shapes = Vec::new();
    collect_svg_node(root, base_transform, &base_style, &ctx, &mut shapes)?;
    Ok(ShapeList(shapes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::enums::Align;
    use b123d_core::geometry::Vector;
    use b123d_occt_sys::xcaf_io::xcaf_color_type;
    use b123d_topology::types::Solid;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn unique_temp_path(stem: &str, ext: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "b123d_imp_{}_{}_{}.{}",
            std::process::id(),
            stem,
            id,
            ext
        ))
    }

    const SYNTHETIC_SVG_LABELS: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<svg width="210mm" height="297mm" viewBox="0 0 210 297"
     xmlns="http://www.w3.org/2000/svg"
     xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape">
  <g id="layer1" inkscape:label="Base" inkscape:groupmode="layer">
    <path id="id_base" inkscape:label="label_base"
          d="M 45,105 H 115 V 185 H 45 Z" />
  </g>
  <g id="layer4" inkscape:label="Wire" inkscape:groupmode="layer">
    <path id="id_wire" inkscape:label="label_wire"
          style="fill:none;stroke:#000000;stroke-width:0.264583"
          d="M 55,99 H 123" />
  </g>
  <g id="layer2" inkscape:label="Hole1" inkscape:groupmode="layer">
    <circle id="id_red_hole" inkscape:label="label_red_hole"
            style="fill:#800000" cx="55" cy="126" r="11" />
  </g>
  <g id="layer3" inkscape:label="Hole2" inkscape:groupmode="layer">
    <circle id="id_blue_hole" inkscape:label="label_blue_hole"
            style="fill:#000080" cx="98" cy="160" r="18" />
  </g>
</svg>"#;

    fn synthetic_box_ascii_stl(size: f64) -> String {
        let s = size;
        let tris: &[[[f64; 3]; 3]] = &[
            [[0.0, 0.0, 0.0], [s, s, 0.0], [s, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, s, 0.0], [s, s, 0.0]],
            [[0.0, 0.0, s], [s, 0.0, s], [s, s, s]],
            [[0.0, 0.0, s], [s, s, s], [0.0, s, s]],
            [[0.0, 0.0, 0.0], [s, 0.0, 0.0], [s, 0.0, s]],
            [[0.0, 0.0, 0.0], [s, 0.0, s], [0.0, 0.0, s]],
            [[0.0, s, 0.0], [s, s, s], [s, s, 0.0]],
            [[0.0, s, 0.0], [0.0, s, s], [s, s, s]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, s], [0.0, s, s]],
            [[0.0, 0.0, 0.0], [0.0, s, s], [0.0, s, 0.0]],
            [[s, 0.0, 0.0], [s, s, s], [s, 0.0, s]],
            [[s, 0.0, 0.0], [s, s, 0.0], [s, s, s]],
        ];
        let mut out = String::from("solid synthetic_box\n");
        for t in tris {
            out.push_str("  facet normal 0 0 0\n    outer loop\n");
            for v in t {
                out.push_str(&format!("      vertex {} {} {}\n", v[0], v[1], v[2]));
            }
            out.push_str("    endloop\n  endfacet\n");
        }
        out.push_str("endsolid synthetic_box\n");
        out
    }

    #[test]
    fn clean_step_label_matches_upstream() {
        assert_eq!(clean_step_label("box.front (a)"), "box.front (a)");
        assert_eq!(clean_step_label("left/right (a)"), "left_right (a)");
        assert_eq!(clean_step_label("a\nb\tc\x07/d"), "abc_d");
    }

    #[test]
    fn step_roundtrip_assembly_hierarchy_colors_and_layers() {
        let mut doc = xcaf_ffi::xcaf_doc_create(0.001, false).unwrap();
        let root_shape = Shape::empty_compound();
        let box_s = Solid::make_box(1.0, 2.0, 3.0).unwrap();
        let sphere_s = Solid::make_sphere(1.0, 360.0).unwrap();

        let asm_entry =
            xcaf_ffi::xcaf_doc_add_shape(doc.pin_mut(), root_shape.as_occt(), true).unwrap();
        xcaf_ffi::xcaf_doc_set_name(doc.pin_mut(), &asm_entry, "assy").unwrap();

        let c1_entry =
            xcaf_ffi::xcaf_doc_add_component(doc.pin_mut(), &asm_entry, box_s.as_occt(), false)
                .unwrap();
        xcaf_ffi::xcaf_doc_set_name(doc.pin_mut(), &c1_entry, "left/box").unwrap();
        let blue = Color::from_rgb(0.0, 0.0, 1.0).to_linear_rgba();
        xcaf_ffi::xcaf_doc_set_color_rgba(doc.pin_mut(), &c1_entry, &blue, xcaf_color_type::GEN)
            .unwrap();
        xcaf_ffi::xcaf_doc_set_layer(doc.pin_mut(), &c1_entry, "Structure").unwrap();

        let c2_entry =
            xcaf_ffi::xcaf_doc_add_component(doc.pin_mut(), &asm_entry, sphere_s.as_occt(), false)
                .unwrap();
        xcaf_ffi::xcaf_doc_set_name(doc.pin_mut(), &c2_entry, "sphere").unwrap();
        let red = Color::from_rgb(1.0, 0.0, 0.0).to_linear_rgba();
        xcaf_ffi::xcaf_doc_set_color_rgba(doc.pin_mut(), &c2_entry, &red, xcaf_color_type::GEN)
            .unwrap();
        xcaf_ffi::xcaf_doc_update_assemblies(doc.pin_mut()).unwrap();

        let opts = xcaf_ffi::StepWriteOptions::default();
        let step_bytes = xcaf_ffi::step_write_bytes(&doc, &opts).unwrap();

        let imported_doc =
            import_step_document_bytes(&step_bytes, &StepImportOptions::default()).unwrap();
        assert_eq!(imported_doc.unit, Unit::Mm);
        assert_eq!(imported_doc.roots.len(), 1);
        assert_eq!(imported_doc.roots[0].label, "assy");
        assert_eq!(imported_doc.roots[0].children.len(), 2);
        let box_node = imported_doc.roots[0]
            .children
            .iter()
            .find(|c| c.label == "left_box")
            .expect("cleaned box label");
        assert_eq!(box_node.layer.as_deref(), Some("Structure"));
        assert!(box_node
            .color
            .unwrap()
            .approx_eq(&Color::from_rgb(0.0, 0.0, 1.0), 1e-3));

        let imported_shape = import_step_bytes(&step_bytes).unwrap();
        assert_eq!(imported_shape.shape_type(), ShapeType::Compound);
        assert_eq!(imported_shape.children.len(), 2);

        let path = unique_temp_path("step_rt", "step");
        std::fs::write(&path, &step_bytes).unwrap();
        let from_file = import_step(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(from_file.solids().len(), 2);
    }

    #[test]
    fn brep_ascii_and_binary_import_roundtrip() {
        let solid = Solid::make_box(2.0, 3.0, 4.0).unwrap();
        for binary in [false, true] {
            let bytes = if binary {
                xcaf_ffi::bin_write_bytes(solid.as_occt(), true, false, 4).unwrap()
            } else {
                xcaf_ffi::brep_write_bytes(solid.as_occt(), true, false, 3).unwrap()
            };
            let rt_bytes = import_brep_bytes(&bytes, binary).unwrap();
            assert!((rt_bytes.volume() - 24.0).abs() < 1e-5);

            let path = unique_temp_path(if binary { "bbrep" } else { "brep" }, "brep");
            std::fs::write(&path, &bytes).unwrap();
            let rt_file = import_brep(&path, binary).unwrap();
            let _ = std::fs::remove_file(&path);
            assert!((rt_file.volume() - 24.0).abs() < 1e-5);
        }
        assert!(import_brep("does_not_exist.brep", false).is_err());
        assert!(import_brep_bytes(b"", false).is_err());
        assert!(import_brep_bytes(b"not a brep", true).is_err());
    }

    #[test]
    fn iges_roundtrip() {
        let solid = Solid::make_box(2.0, 3.0, 5.0).unwrap();
        let path = unique_temp_path("iges_rt", "igs");
        let path_str = path.to_str().unwrap();
        xcaf_ffi::iges_write_file(solid.as_occt(), path_str, "MM", true).unwrap();
        let imported = import_iges(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(!imported.is_null());
        assert!((imported.volume() - 30.0).abs() < 1e-3);
    }

    #[test]
    fn stl_import_and_unit_rescaling() {
        let stl_text = synthetic_box_ascii_stl(40.0);
        let fixture = unique_temp_path("unit_box", "stl");
        std::fs::write(&fixture, stl_text.as_bytes()).unwrap();
        let mm_diag = (3.0_f64 * 40.0 * 40.0).sqrt();
        for unit in [Unit::Mc, Unit::Mm, Unit::Cm, Unit::M, Unit::In, Unit::Ft] {
            let shape = import_stl(&fixture, unit).unwrap();
            let bb = shape.bounding_box().unwrap();
            let size = bb.max() - bb.min();
            let diag = (size.x * size.x + size.y * size.y + size.z * size.z).sqrt();
            let expected = mm_diag * unit.to_mm_scale().unwrap();
            assert!(
                (diag - expected).abs() <= expected * 1e-5 + 1e-5,
                "unit {unit}: got {diag}, expected {expected}"
            );
        }
        assert!(import_stl(&fixture, Unit::Kg).is_err());

        let bytes = std::fs::read(&fixture).unwrap();
        let _ = std::fs::remove_file(&fixture);
        let from_bytes = import_stl_bytes(&bytes, Unit::Mm).unwrap();
        assert!(!from_bytes.is_null());
    }

    #[test]
    fn svg_import_fixture_labels() {
        let fixture = unique_temp_path("labels", "svg");
        std::fs::write(&fixture, SYNTHETIC_SVG_LABELS).unwrap();
        for label_by in ["id", "inkscape:label"] {
            let opts = SvgImportOptions {
                label_by: label_by.to_string(),
                ..Default::default()
            };
            let shapes = import_svg_with_options(&fixture, &opts).unwrap();
            let bases: Vec<_> = shapes.iter().filter(|s| s.label.contains("base")).collect();
            let holes: Vec<_> = shapes.iter().filter(|s| s.label.contains("hole")).collect();
            let wires: Vec<_> = shapes.iter().filter(|s| s.label.contains("wire")).collect();
            assert_eq!(bases.len(), 1, "label_by={label_by}");
            assert_eq!(holes.len(), 2, "label_by={label_by}");
            assert_eq!(wires.len(), 1, "label_by={label_by}");
            assert_eq!(bases[0].shape_type(), ShapeType::Face);
            assert_eq!(holes[0].shape_type(), ShapeType::Face);
            assert_eq!(wires[0].shape_type(), ShapeType::Wire);
        }
        let _ = std::fs::remove_file(&fixture);
    }

    #[test]
    fn svg_import_colors_origin_align_and_primitives() {
        let colors_svg = concat!(
            r#"<svg xmlns="http://www.w3.org/2000/svg">"#,
            r##"<rect width="5" height="10" class="blue" fill="none" stroke="#0000ff"/>"##,
            r##"<rect width="8" height="4" class="red" fill="#ff0000"/>"##,
            r#"<rect width="12" height="3"/>"#,
            r#"</svg>"#,
        );
        let shapes = import_svg_str(colors_svg).unwrap();
        assert_eq!(shapes.len(), 3);
        assert_eq!(shapes[0].shape_type(), ShapeType::Wire);
        assert_eq!(shapes[1].shape_type(), ShapeType::Face);
        assert_eq!(shapes[2].shape_type(), ShapeType::Face);
        assert!(shapes[0]
            .color
            .unwrap()
            .approx_eq(&Color::from_rgb(0.0, 0.0, 1.0), 1e-6));
        assert!(shapes[1]
            .color
            .unwrap()
            .approx_eq(&Color::from_rgb(1.0, 0.0, 0.0), 1e-6));
        assert!(shapes[2]
            .color
            .unwrap()
            .approx_eq(&Color::from_rgb(0.0, 0.0, 0.0), 1e-6));

        let origin_svg = concat!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="1 1 6 8" width="6" height="8">"#,
            r#"<circle r="1" cx="2" cy="3"/>"#,
            r#"</svg>"#,
        );
        let no_flip = import_svg_str_with_options(
            origin_svg,
            &SvgImportOptions {
                align: None,
                flip_y: false,
                ..Default::default()
            },
        )
        .unwrap();
        let bb = no_flip[0].bounding_box().unwrap();
        let center = (bb.min() + bb.max()) * 0.5;
        assert!(center.approx_eq(Vector::new(2.0, 3.0, 0.0), 1e-5));

        let flipped = import_svg_str_with_options(
            origin_svg,
            &SvgImportOptions {
                align: None,
                flip_y: true,
                ..Default::default()
            },
        )
        .unwrap();
        let bb = flipped[0].bounding_box().unwrap();
        let center = (bb.min() + bb.max()) * 0.5;
        assert!(center.approx_eq(Vector::new(2.0, -3.0, 0.0), 1e-5));

        let align_svg = concat!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="1 1 6 8" width="6" height="8">"#,
            r#"<rect x="1" y="1" width="6" height="8"/>"#,
            r#"</svg>"#,
        );
        for (align, flip_y, expect_min) in [
            (Align::Min, false, true),
            (Align::Min, true, true),
            (Align::Max, false, false),
            (Align::Max, true, false),
        ] {
            let res = import_svg_str_with_options(
                align_svg,
                &SvgImportOptions {
                    align: Some((align, align)),
                    flip_y,
                    ..Default::default()
                },
            )
            .unwrap();
            let bb = res[0].bounding_box().unwrap();
            let corner = if expect_min { bb.min() } else { bb.max() };
            assert!(
                corner.approx_eq(Vector::default(), 1e-5),
                "align={align:?} flip_y={flip_y} corner={corner:?}"
            );
        }

        let prims_svg = concat!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">"#,
            r#"<g transform="translate(10, 20)">"#,
            r#"<ellipse id="e" cx="0" cy="0" rx="5" ry="3"/>"#,
            r#"<polygon id="pg" points="0,0 10,0 5,10"/>"#,
            r#"<polyline id="pl" points="0,0 5,5 10,0" fill="none" stroke="black"/>"#,
            r#"<line id="ln" x1="0" y1="0" x2="10" y2="0" stroke="black"/>"#,
            r#"<rect id="hidden_rect" width="5" height="5" visibility="hidden"/>"#,
            r#"</g></svg>"#,
        );
        let prims = import_svg_str(prims_svg).unwrap();
        assert_eq!(prims.len(), 4);
        assert_eq!(prims[0].label, "e");
        assert_eq!(prims[1].label, "pg");
        assert_eq!(prims[2].label, "pl");
        assert_eq!(prims[3].label, "ln");
        assert_eq!(prims[0].shape_type(), ShapeType::Face);
        assert_eq!(prims[1].shape_type(), ShapeType::Face);
        assert_eq!(prims[2].shape_type(), ShapeType::Wire);
        assert_eq!(prims[3].shape_type(), ShapeType::Wire);

        let with_hidden = import_svg_str_with_options(
            prims_svg,
            &SvgImportOptions {
                ignore_visibility: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(with_hidden.len(), 5);
    }

    #[test]
    fn svg_import_path_commands_and_arcs() {
        let svg = concat!(
            r#"<svg xmlns="http://www.w3.org/2000/svg">"#,
            r#"<path id="arc" d="M 10 0 A 10 10 0 0 1 0 10" fill="none" stroke="black"/>"#,
            r#"<path id="curve" d="M 0 0 C 0 5 5 5 5 0 Q 7 -5 10 0" fill="none" stroke="black"/>"#,
            r#"<path id="donut" d="M 0 0 H 20 V 20 H 0 Z M 5 5 H 15 V 15 H 5 Z"/>"#,
            r#"</svg>"#,
        );
        let shapes = import_svg_str_with_options(
            svg,
            &SvgImportOptions {
                align: None,
                flip_y: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(shapes.len(), 3);
        let arc_len = shapes[0].length();
        let expected_arc = 5.0 * std::f64::consts::PI;
        assert!((arc_len - expected_arc).abs() < 0.05);
        assert_eq!(shapes[1].shape_type(), ShapeType::Wire);
        assert_eq!(shapes[2].shape_type(), ShapeType::Face);
        assert!((shapes[2].area() - 300.0).abs() < 1e-2);
    }
}
