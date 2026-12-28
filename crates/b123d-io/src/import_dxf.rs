//! AutoCAD DXF importer backed by the `dxf` crate with custom group-code
//! fallbacks for `HATCH` boundaries and post-R12 `LWPOLYLINE` elevations.
//!
//! Mirrors upstream `build123d.import_dxf`. Supported entities:
//! - `LINE`, `ARC`, `CIRCLE`, `ELLIPSE`, `SPLINE`, `POINT`
//! - `LWPOLYLINE` and 2D `POLYLINE` (including arc bulges via `SagittaArc`)
//! - `HATCH` boundary paths (both `PolylinePath` and `EdgePath`: line, arc,
//!   ellipse, spline; honoring `hatch_style` and OCS extrusion normals)
//! - `INSERT` block references (including base point, non-uniform scale, Z
//!   rotation, row/column arrays, and nested blocks)
//! - `SOLID`, `TRACE`, and `3DFACE` (corner reordering + OCS -> WCS)
//! - Best-effort `TEXT` / `MTEXT` rendering via OCCT `StdPrs_BRepFont` when a
//!   matching system font is available

use std::collections::HashMap;
use std::f64::consts::TAU;
use std::io::{Cursor, Read};
use std::path::Path;

use b123d_builder::objects::curve::{BSpline, CenterArc, EllipticalCenterArc, SagittaArc, Spline};
use b123d_core::constants::TOLERANCE;
use b123d_core::geometry::{Axis, Plane, Vector};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::{hlr_extrema, shape_clean_gordon};
use b123d_topology::{Edge, Face, Shape, ShapeList, Vertex, Wire};
use dxf::entities::{
    Arc as DxfArc, Circle as DxfCircle, Ellipse as DxfEllipse, Entity, EntityType, Face3D, Insert,
    Line as DxfLine, LwPolyline, MText, ModelPoint, Polyline as DxfPolyline, Spline as DxfSpline,
    Text as DxfText, Trace as DxfTrace,
};
use dxf::{Block, Drawing as DxfDrawing};

use crate::options::ShapeImporter;

/// Maximum recursive `INSERT` block nesting depth.
const MAX_BLOCK_DEPTH: usize = 32;

/// DXF importer implementing [`ShapeImporter`].
#[derive(Debug, Default, Clone, Copy)]
pub struct DxfImporter;

impl ShapeImporter for DxfImporter {
    type Options = ();
    type Output = ShapeList<Shape>;

    fn import_from_bytes(&self, data: &[u8], _options: &Self::Options) -> Result<Self::Output> {
        import_dxf_bytes(data)
    }
}

/// Import shapes from a DXF file on disk.
pub fn import_dxf(path: impl AsRef<Path>) -> Result<ShapeList<Shape>> {
    let bytes = std::fs::read(path.as_ref())?;
    import_dxf_bytes(&bytes)
}

/// Import shapes from raw DXF bytes (ASCII or binary).
pub fn import_dxf_bytes(data: &[u8]) -> Result<ShapeList<Shape>> {
    let mut cursor = Cursor::new(data);
    let doc = DxfDrawing::load(&mut cursor)
        .map_err(|e| B123dError::unsupported_format(format!("failed to read DXF: {e}")))?;

    // Extract HATCH entities and post-R12 LWPOLYLINE elevations from ASCII
    // group codes since `dxf` 0.6.2 omits them.
    let raw_extras = if data.starts_with(b"AutoCAD Binary DXF") {
        RawDxfExtras::default()
    } else {
        let latin1: String = data.iter().map(|&b| b as char).collect();
        parse_raw_dxf_extras(&latin1)
    };

    let ctx = ImportContext {
        doc: &doc,
        extras: &raw_extras,
    };

    let mut shapes = Vec::new();
    let mut lw_idx = 0usize;
    for entity in doc.entities() {
        if entity.common.is_in_paper_space {
            continue;
        }
        let lw_elev = if matches!(entity.specific, EntityType::LwPolyline(_)) {
            let e = raw_extras.modelspace_lw_elevations.get(lw_idx).copied();
            lw_idx += 1;
            e
        } else {
            None
        };
        shapes.extend(ctx.process_entity(entity, lw_elev, 0)?);
    }

    for hatch in &raw_extras.modelspace_hatches {
        shapes.extend(process_hatch(hatch)?);
    }

    Ok(ShapeList(shapes))
}

/// Import shapes from a DXF ASCII string.
pub fn import_dxf_str(text: &str) -> Result<ShapeList<Shape>> {
    import_dxf_bytes(text.as_bytes())
}

/// Import shapes from an arbitrary [`Read`] stream.
pub fn import_dxf_reader<R: Read>(mut reader: R) -> Result<ShapeList<Shape>> {
    let mut buf = Vec::new();
    reader.read_to_end(&mut buf)?;
    import_dxf_bytes(&buf)
}

// ---------------------------------------------------------------------------
// Entity conversion context
// ---------------------------------------------------------------------------

struct ImportContext<'a> {
    doc: &'a DxfDrawing,
    extras: &'a RawDxfExtras,
}

impl<'a> ImportContext<'a> {
    fn process_entity(
        &self,
        entity: &Entity,
        lw_elevation_override: Option<f64>,
        depth: usize,
    ) -> Result<Vec<Shape>> {
        let mut out = match &entity.specific {
            EntityType::Line(line) => process_line(line)
                .map(|e| vec![Shape::from(e)])
                .unwrap_or_default(),
            EntityType::Arc(arc) => vec![Shape::from(process_arc(arc)?)],
            EntityType::Circle(circle) => vec![Shape::from(process_circle(circle)?)],
            EntityType::Ellipse(ellipse) => vec![Shape::from(process_ellipse(ellipse)?)],
            EntityType::ModelPoint(pt) => vec![Shape::from(process_point(pt)?)],
            EntityType::LwPolyline(poly) => {
                let elev = lw_elevation_override.unwrap_or(entity.common.elevation);
                process_lwpolyline(poly, elev)?.into_iter().collect()
            }
            EntityType::Polyline(poly) => process_polyline(poly)?.into_iter().collect(),
            EntityType::Spline(spline) => vec![Shape::from(process_spline(spline)?)],
            EntityType::Solid(solid) => process_solid_like(
                [
                    dxf_pt(&solid.first_corner),
                    dxf_pt(&solid.second_corner),
                    dxf_pt(&solid.fourth_corner),
                    dxf_pt(&solid.third_corner),
                ],
                dxf_vec(&solid.extrusion_direction),
            )?
            .into_iter()
            .map(Shape::from)
            .collect(),
            EntityType::Trace(trace) => {
                process_trace(trace)?.into_iter().map(Shape::from).collect()
            }
            EntityType::Face3D(face) => {
                process_3dface(face)?.into_iter().map(Shape::from).collect()
            }
            EntityType::Insert(ins) => self.process_insert(ins, depth)?,
            EntityType::Text(text) => process_text(text).into_iter().collect(),
            EntityType::MText(mtext) => process_mtext(mtext).into_iter().collect(),
            _ => Vec::new(),
        };

        let layer = &entity.common.layer;
        if !layer.is_empty() && layer != "0" {
            for s in &mut out {
                if s.label.is_empty() {
                    s.label = layer.clone();
                }
            }
        }
        Ok(out)
    }

    fn process_insert(&self, ins: &Insert, depth: usize) -> Result<Vec<Shape>> {
        if depth >= MAX_BLOCK_DEPTH {
            return Err(B123dError::invalid_geometry(
                "DXF INSERT nesting exceeded maximum depth",
            ));
        }
        let Some(block): Option<&Block> = self.doc.blocks().find(|b| b.name == ins.name) else {
            return Ok(Vec::new());
        };

        let base = Vector::from(dxf_pt(&block.base_point));
        let insert_pt = Vector::from(dxf_pt(&ins.location));
        let sx = if ins.x_scale_factor.abs() > 1e-12 {
            ins.x_scale_factor
        } else {
            1.0
        };
        let sy = if ins.y_scale_factor.abs() > 1e-12 {
            ins.y_scale_factor
        } else {
            1.0
        };
        let sz = if ins.z_scale_factor.abs() > 1e-12 {
            ins.z_scale_factor
        } else {
            1.0
        };
        let rot = ins.rotation;
        let cols = ins.column_count.max(1) as usize;
        let rows = ins.row_count.max(1) as usize;
        let col_spacing = ins.column_spacing;
        let row_spacing = ins.row_spacing;

        let mut base_shapes = Vec::new();
        let mut lw_idx = 0usize;
        let block_lw_elevs = self.extras.block_lw_elevations.get(&ins.name);
        for block_entity in &block.entities {
            if block_entity.common.is_in_paper_space {
                continue;
            }
            let lw_elev = if matches!(block_entity.specific, EntityType::LwPolyline(_)) {
                let e = block_lw_elevs.and_then(|v| v.get(lw_idx).copied());
                lw_idx += 1;
                e
            } else {
                None
            };
            base_shapes.extend(self.process_entity(block_entity, lw_elev, depth + 1)?);
        }
        if let Some(hatches) = self.extras.block_hatches.get(&ins.name) {
            for h in hatches {
                base_shapes.extend(process_hatch(h)?);
            }
        }

        let mut transformed = Vec::with_capacity(base_shapes.len() * rows * cols);
        for shape in &base_shapes {
            for r in 0..rows {
                for c in 0..cols {
                    let offset = Vector::new(
                        (c as f64) * col_spacing * sx,
                        (r as f64) * row_spacing * sy,
                        0.0,
                    )
                    .rotate(Axis::Z, rot);

                    // Normalize block geometry to block base_point, then scale, rotate, translate.
                    let mut s = shape.translated(-base)?;
                    if (sx - 1.0).abs() > 1e-12
                        || (sy - 1.0).abs() > 1e-12
                        || (sz - 1.0).abs() > 1e-12
                    {
                        s = s.scaled_non_uniform((sx, sy, sz), Some(Vector::ZERO))?;
                    }
                    if rot.abs() > 1e-12 {
                        s = s.rotated(Axis::Z, rot)?;
                    }
                    s = s.translated(insert_pt + offset)?;
                    transformed.push(s);
                }
            }
        }
        Ok(transformed)
    }
}

// ---------------------------------------------------------------------------
// Primitive entity converters
// ---------------------------------------------------------------------------

fn dxf_pt(p: &dxf::Point) -> [f64; 3] {
    [p.x, p.y, p.z]
}

fn dxf_vec(v: &dxf::Vector) -> [f64; 3] {
    [v.x, v.y, v.z]
}

fn process_line(line: &DxfLine) -> Option<Edge> {
    let start = Vector::from(dxf_pt(&line.p1));
    let end = Vector::from(dxf_pt(&line.p2));
    if (end - start).length() < TOLERANCE {
        return None;
    }
    Edge::make_line(start, end).ok()
}

fn process_arc(arc: &DxfArc) -> Result<Edge> {
    let center = ocs_to_wcs(dxf_pt(&arc.center), dxf_vec(&arc.normal));
    let normal = Vector::from(dxf_vec(&arc.normal))
        .try_normalized()
        .unwrap_or(Vector::Z);
    let arc_size = (arc.end_angle - arc.start_angle).rem_euclid(360.0);
    if (normal - Vector::Z).length() <= 1e-9 {
        CenterArc::new(center, arc.radius, arc.start_angle, arc_size).build()
    } else {
        let plane = ocs_plane(center, normal);
        Edge::make_circle(
            arc.radius,
            plane,
            arc.start_angle,
            arc.start_angle + arc_size,
        )
    }
}

fn process_circle(circle: &DxfCircle) -> Result<Edge> {
    let center = ocs_to_wcs(dxf_pt(&circle.center), dxf_vec(&circle.normal));
    let normal = Vector::from(dxf_vec(&circle.normal))
        .try_normalized()
        .unwrap_or(Vector::Z);
    let plane = ocs_plane(center, normal);
    Edge::make_circle(circle.radius, plane, 0.0, 360.0)
}

fn process_ellipse(ellipse: &DxfEllipse) -> Result<Edge> {
    let center = Vector::from(dxf_pt(&ellipse.center));
    let major = Vector::from(dxf_vec(&ellipse.major_axis));
    let x_radius = (major.x * major.x + major.y * major.y).sqrt();
    let y_radius = x_radius * ellipse.minor_axis_ratio;
    let rotation = major.y.atan2(major.x).to_degrees();
    let start_angle = ellipse.start_parameter.to_degrees();
    let raw_span = ellipse.end_parameter - ellipse.start_parameter;
    let arc_size = if raw_span.abs() >= TAU - 1e-7 {
        360.0
    } else {
        raw_span.to_degrees().rem_euclid(360.0)
    };
    EllipticalCenterArc::new(center, x_radius, y_radius)
        .with_start_angle(start_angle)
        .with_arc_size(if arc_size < 1e-9 { 360.0 } else { arc_size })
        .with_rotation(rotation)
        .build()
}

fn process_point(pt: &ModelPoint) -> Result<Vertex> {
    Vertex::from_point(dxf_pt(&pt.location))
}

fn process_lwpolyline(poly: &LwPolyline, elevation: f64) -> Result<Option<Shape>> {
    if poly.vertices.len() < 2 {
        return Ok(None);
    }
    let pts: Vec<(f64, f64, f64)> = poly.vertices.iter().map(|v| (v.x, v.y, v.bulge)).collect();
    let closed = (poly.flags & 1) != 0;
    let normal = dxf_vec(&poly.extrusion_direction);
    convert_bulge_polyline(&pts, closed, elevation, normal)
}

fn process_polyline(poly: &DxfPolyline) -> Result<Option<Shape>> {
    // Reject 3D polylines (8), polygon meshes (16), and polyface meshes (64).
    if (poly.flags & (8 | 16 | 64)) != 0 {
        return Err(B123dError::unsupported_format(format!(
            "unsupported POLYLINE flags: {}",
            poly.flags
        )));
    }
    let vertices: Vec<_> = poly.vertices().collect();
    if vertices.len() < 2 {
        return Ok(None);
    }
    let pts: Vec<(f64, f64, f64)> = vertices
        .iter()
        .map(|v| (v.location.x, v.location.y, v.bulge))
        .collect();
    let z_value = vertices[0].location.z;
    let closed = (poly.flags & 1) != 0;
    let normal = dxf_vec(&poly.normal);
    convert_bulge_polyline(&pts, closed, z_value, normal)
}

fn convert_bulge_polyline(
    points: &[(f64, f64, f64)],
    closed: bool,
    z_value: f64,
    extrusion: [f64; 3],
) -> Result<Option<Shape>> {
    let n = points.len();
    if n < 2 {
        return Ok(None);
    }
    let seg_count = if closed { n } else { n - 1 };
    let mut edges = Vec::with_capacity(seg_count);
    let needs_ocs = (Vector::from(extrusion) - Vector::Z).length() > 1e-9;

    for i in 0..seg_count {
        let (x0, y0, raw_bulge) = points[i];
        let (x1, y1, _) = points[(i + 1) % n];
        let p0 = Vector::new(x0, y0, z_value);
        let p1 = Vector::new(x1, y1, z_value);
        let dist = (p1 - p0).length();
        if dist < TOLERANCE {
            continue;
        }
        let bulge = -raw_bulge;
        let edge = if bulge.abs() < TOLERANCE {
            if needs_ocs {
                Edge::make_line(
                    ocs_to_wcs(p0.to_array(), extrusion),
                    ocs_to_wcs(p1.to_array(), extrusion),
                )?
            } else {
                Edge::make_line(p0, p1)?
            }
        } else {
            let sagitta = bulge * dist * 0.5;
            if needs_ocs {
                let mid = (p0 + p1) * 0.5;
                let dir = (p1 - p0).normalized();
                let rot_angle = if sagitta > 0.0 { 90.0 } else { -90.0 };
                let sag_pt = mid + dir.rotate(Axis::Z, rot_angle) * sagitta.abs();
                Edge::make_three_point_arc(
                    ocs_to_wcs(p0.to_array(), extrusion),
                    ocs_to_wcs(sag_pt.to_array(), extrusion),
                    ocs_to_wcs(p1.to_array(), extrusion),
                )?
            } else {
                SagittaArc::new(p0, p1, sagitta).build()?
            }
        };
        edges.push(edge);
    }

    if edges.is_empty() {
        return Ok(None);
    }
    if edges.len() == 1 {
        Ok(Some(Shape::from(edges.pop().unwrap())))
    } else {
        Ok(Some(Shape::from(Wire::make_wire(&edges)?)))
    }
}

fn process_spline(spline: &DxfSpline) -> Result<Edge> {
    let control_points: Vec<Vector> = spline
        .control_points
        .iter()
        .map(|p| Vector::from(dxf_pt(p)))
        .collect();
    let fit_points: Vec<Vector> = spline
        .fit_points
        .iter()
        .map(|p| Vector::from(dxf_pt(p)))
        .collect();
    let knots = &spline.knot_values;
    let weights = &spline.weight_values;
    let degree = spline.degree_of_curve.max(1) as usize;
    let periodic = (spline.flags & 2) != 0;

    if !control_points.is_empty() && !knots.is_empty() {
        return build_bspline_from_dxf(
            &control_points,
            knots,
            degree,
            if weights.is_empty() {
                None
            } else {
                Some(weights)
            },
            periodic,
        );
    }

    if fit_points.len() >= 2 {
        let mut builder = Spline::new(fit_points);
        let st = Vector::from(dxf_pt(&spline.start_tangent));
        let et = Vector::from(dxf_pt(&spline.end_tangent));
        if st.length() > 1e-12 && et.length() > 1e-12 {
            builder = builder.with_tangents([st, et]);
        }
        return builder.build();
    }

    Err(B123dError::invalid_geometry(
        "unsupported SPLINE entity: missing control points and knots",
    ))
}

fn build_bspline_from_dxf(
    poles: &[Vector],
    knots: &[f64],
    degree: usize,
    weights: Option<&[f64]>,
    periodic: bool,
) -> Result<Edge> {
    // Group consecutive equal knots into (distinct_knots, multiplicities).
    let (distinct, mults) = group_knots(knots);
    let flat_poles: Vec<f64> = poles.iter().flat_map(|p| [p.x, p.y, p.z]).collect();
    let w_slice: &[f64] = match weights {
        Some(w) if w.len() == poles.len() && w.iter().any(|&v| (v - 1.0).abs() > 1e-12) => w,
        _ => &[],
    };

    // Prefer exact OCCT BSpline construction directly.
    if let Ok(curve) = shape_clean_gordon::make_bspline_curve(
        degree as i32,
        &flat_poles,
        w_slice,
        &distinct,
        &mults,
        periodic,
    ) {
        let u0 = b123d_occt_sys::geom::geom_curve_first_param(&curve).map_err(B123dError::occt)?;
        let u1 = b123d_occt_sys::geom::geom_curve_last_param(&curve).map_err(B123dError::occt)?;
        let raw = b123d_occt_sys::brep_builder::make_edge_from_curve(&curve, u0, u1)
            .map_err(B123dError::occt)?;
        return Edge::from_raw_checked(raw);
    }

    // Fallback: try builder BSpline (handles wrapped periodic DXF splines).
    let mut b = BSpline::new(poles.iter().copied(), knots.to_vec(), degree).with_periodic(periodic);
    if let Some(w) = weights {
        if w.len() == poles.len() {
            b = b.with_weights(w.to_vec());
        }
    }
    b.build()
}

fn group_knots(knots: &[f64]) -> (Vec<f64>, Vec<i32>) {
    let mut distinct: Vec<f64> = Vec::new();
    let mut mults: Vec<i32> = Vec::new();
    for &k in knots {
        if let Some(last) = distinct.last() {
            if (k - *last).abs() <= 1e-12 {
                if let Some(m) = mults.last_mut() {
                    *m += 1;
                }
                continue;
            }
        }
        distinct.push(k);
        mults.push(1);
    }
    (distinct, mults)
}

fn process_solid_like(corners_ocs: [[f64; 3]; 4], extrusion: [f64; 3]) -> Result<Option<Face>> {
    let mut pts: Vec<Vector> = Vec::with_capacity(4);
    for c in corners_ocs {
        let w = Vector::from(ocs_to_wcs(c, extrusion));
        if pts
            .last()
            .is_none_or(|prev| (*prev - w).length() >= TOLERANCE)
        {
            pts.push(w);
        }
    }
    if pts.len() >= 2 && (pts[0] - *pts.last().unwrap()).length() < TOLERANCE {
        pts.pop();
    }
    if pts.len() < 3 {
        return Ok(None);
    }
    Ok(Some(Face::make_polygon(&pts, None)?))
}

fn process_trace(trace: &DxfTrace) -> Result<Option<Face>> {
    process_solid_like(
        [
            dxf_pt(&trace.first_corner),
            dxf_pt(&trace.second_corner),
            dxf_pt(&trace.fourth_corner),
            dxf_pt(&trace.third_corner),
        ],
        dxf_vec(&trace.extrusion_direction),
    )
}

fn process_3dface(face: &Face3D) -> Result<Option<Face>> {
    let corners = [
        dxf_pt(&face.first_corner),
        dxf_pt(&face.second_corner),
        dxf_pt(&face.third_corner),
        dxf_pt(&face.fourth_corner),
    ];
    let mut pts: Vec<Vector> = Vec::with_capacity(4);
    for c in corners {
        let w = Vector::from(c);
        if pts
            .last()
            .is_none_or(|prev| (*prev - w).length() >= TOLERANCE)
        {
            pts.push(w);
        }
    }
    if pts.len() >= 2 && (pts[0] - *pts.last().unwrap()).length() < TOLERANCE {
        pts.pop();
    }
    if pts.len() < 3 {
        return Ok(None);
    }
    Ok(Some(Face::make_polygon(&pts, None)?))
}

fn process_text(text: &DxfText) -> Option<Shape> {
    if text.value.is_empty() || text.text_height <= 0.0 {
        return None;
    }
    let h_align = match text.horizontal_text_justification {
        dxf::enums::HorizontalTextJustification::Center
        | dxf::enums::HorizontalTextJustification::Middle => hlr_extrema::text_align::H_CENTER,
        dxf::enums::HorizontalTextJustification::Right => hlr_extrema::text_align::H_RIGHT,
        _ => hlr_extrema::text_align::H_LEFT,
    };
    let v_align = match text.vertical_text_justification {
        dxf::enums::VerticalTextJustification::Middle => hlr_extrema::text_align::V_CENTER,
        dxf::enums::VerticalTextJustification::Top => hlr_extrema::text_align::V_TOP,
        _ => hlr_extrema::text_align::V_BOTTOM,
    };
    let pos = if (text.horizontal_text_justification
        != dxf::enums::HorizontalTextJustification::Left
        || text.vertical_text_justification != dxf::enums::VerticalTextJustification::Baseline)
        && (text.second_alignment_point.x != 0.0
            || text.second_alignment_point.y != 0.0
            || text.second_alignment_point.z != 0.0)
    {
        dxf_pt(&text.second_alignment_point)
    } else {
        dxf_pt(&text.location)
    };
    let raw = hlr_extrema::ffi::font_render_text_by_name(
        "Arial",
        hlr_extrema::font_aspect::REGULAR,
        text.text_height,
        &text.value,
        h_align,
        v_align,
        false,
    )
    .ok()?;
    let mut shape = Shape::from_raw(raw);
    if text.rotation.abs() > 1e-12 {
        shape = shape.rotated(Axis::Z, text.rotation).ok()?;
    }
    shape = shape.translated(Vector::from(pos)).ok()?;
    Some(shape)
}

fn process_mtext(mtext: &MText) -> Option<Shape> {
    let raw_text = format!("{}{}", mtext.extended_text.concat(), mtext.text);
    let plain = strip_mtext_formatting(&raw_text);
    if plain.is_empty() || mtext.initial_text_height <= 0.0 {
        return None;
    }
    let (h_align, v_align) = match mtext.attachment_point {
        dxf::enums::AttachmentPoint::TopLeft => (
            hlr_extrema::text_align::H_LEFT,
            hlr_extrema::text_align::V_TOP_FIRST_LINE,
        ),
        dxf::enums::AttachmentPoint::TopCenter => (
            hlr_extrema::text_align::H_CENTER,
            hlr_extrema::text_align::V_TOP_FIRST_LINE,
        ),
        dxf::enums::AttachmentPoint::TopRight => (
            hlr_extrema::text_align::H_RIGHT,
            hlr_extrema::text_align::V_TOP_FIRST_LINE,
        ),
        dxf::enums::AttachmentPoint::MiddleLeft => (
            hlr_extrema::text_align::H_LEFT,
            hlr_extrema::text_align::V_CENTER,
        ),
        dxf::enums::AttachmentPoint::MiddleCenter => (
            hlr_extrema::text_align::H_CENTER,
            hlr_extrema::text_align::V_CENTER,
        ),
        dxf::enums::AttachmentPoint::MiddleRight => (
            hlr_extrema::text_align::H_RIGHT,
            hlr_extrema::text_align::V_CENTER,
        ),
        dxf::enums::AttachmentPoint::BottomLeft => (
            hlr_extrema::text_align::H_LEFT,
            hlr_extrema::text_align::V_BOTTOM,
        ),
        dxf::enums::AttachmentPoint::BottomCenter => (
            hlr_extrema::text_align::H_CENTER,
            hlr_extrema::text_align::V_BOTTOM,
        ),
        dxf::enums::AttachmentPoint::BottomRight => (
            hlr_extrema::text_align::H_RIGHT,
            hlr_extrema::text_align::V_BOTTOM,
        ),
    };
    let raw = hlr_extrema::ffi::font_render_text_by_name(
        "Arial",
        hlr_extrema::font_aspect::REGULAR,
        mtext.initial_text_height,
        &plain,
        h_align,
        v_align,
        false,
    )
    .ok()?;
    let mut shape = Shape::from_raw(raw);
    if mtext.rotation_angle.abs() > 1e-12 {
        shape = shape.rotated(Axis::Z, mtext.rotation_angle).ok()?;
    }
    shape = shape
        .translated(Vector::from(dxf_pt(&mtext.insertion_point)))
        .ok()?;
    Some(shape)
}

fn strip_mtext_formatting(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '{' || ch == '}' {
            i += 1;
            continue;
        }
        if ch == '\\' && i + 1 < chars.len() {
            let next = chars[i + 1];
            if next == 'P' {
                out.push('\n');
                i += 2;
                continue;
            }
            if next == '\\' || next == '{' || next == '}' {
                out.push(next);
                i += 2;
                continue;
            }
            if matches!(
                next,
                'f' | 'F' | 'C' | 'H' | 'T' | 'Q' | 'W' | 'A' | 'S' | 'p'
            ) {
                i += 2;
                while i < chars.len() && chars[i] != ';' {
                    i += 1;
                }
                if i < chars.len() {
                    i += 1;
                }
                continue;
            }
            if matches!(next, 'L' | 'l' | 'O' | 'o' | 'K' | 'k') {
                i += 2;
                continue;
            }
        }
        out.push(ch);
        i += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// OCS -> WCS Arbitrary Axis Algorithm (DXF specification)
// ---------------------------------------------------------------------------

fn ocs_plane(origin: [f64; 3], normal: Vector) -> Plane {
    let az = normal.try_normalized().unwrap_or(Vector::Z);
    let ax = if az.x.abs() < (1.0 / 64.0) && az.y.abs() < (1.0 / 64.0) {
        Vector::Y.cross(az).normalized()
    } else {
        Vector::Z.cross(az).normalized()
    };
    Plane::new(origin, Some(ax), az).unwrap_or(Plane::XY)
}

fn ocs_to_wcs(pt: [f64; 3], normal: [f64; 3]) -> [f64; 3] {
    let az = Vector::from(normal).try_normalized().unwrap_or(Vector::Z);
    if (az - Vector::Z).length() <= 1e-12 {
        return pt;
    }
    let ax = if az.x.abs() < (1.0 / 64.0) && az.y.abs() < (1.0 / 64.0) {
        Vector::Y.cross(az).normalized()
    } else {
        Vector::Z.cross(az).normalized()
    };
    let ay = az.cross(ax).normalized();
    let w = ax * pt[0] + ay * pt[1] + az * pt[2];
    w.to_array()
}

// ---------------------------------------------------------------------------
// Custom ASCII DXF group-code parser for HATCH and LWPOLYLINE elevations
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct RawDxfExtras {
    modelspace_hatches: Vec<RawHatch>,
    block_hatches: HashMap<String, Vec<RawHatch>>,
    modelspace_lw_elevations: Vec<f64>,
    block_lw_elevations: HashMap<String, Vec<f64>>,
}

#[derive(Debug, Default)]
struct RawHatch {
    layer: String,
    elevation_z: f64,
    extrusion: [f64; 3],
    hatch_style: i32,
    paths: Vec<RawHatchPath>,
}

#[derive(Debug)]
enum RawHatchPath {
    Polyline {
        flags: i32,
        is_closed: bool,
        vertices: Vec<(f64, f64, f64)>,
    },
    Edge {
        flags: i32,
        edges: Vec<RawHatchEdge>,
    },
}

impl RawHatchPath {
    fn flags(&self) -> i32 {
        match self {
            RawHatchPath::Polyline { flags, .. } | RawHatchPath::Edge { flags, .. } => *flags,
        }
    }
}

#[derive(Debug)]
enum RawHatchEdge {
    Line {
        start: [f64; 2],
        end: [f64; 2],
    },
    Arc {
        center: [f64; 2],
        radius: f64,
        start_angle: f64,
        end_angle: f64,
        ccw: bool,
    },
    Ellipse {
        center: [f64; 2],
        major_axis: [f64; 2],
        ratio: f64,
        start_angle: f64,
        end_angle: f64,
        ccw: bool,
    },
    Spline {
        degree: usize,
        periodic: bool,
        knots: Vec<f64>,
        control_points: Vec<[f64; 2]>,
        weights: Vec<f64>,
    },
}

fn parse_raw_dxf_extras(text: &str) -> RawDxfExtras {
    let lines: Vec<&str> = text.lines().collect();
    let mut pairs: Vec<(i32, &str)> = Vec::with_capacity(lines.len() / 2);
    let mut idx = 0;
    while idx + 1 < lines.len() {
        if let Ok(code) = lines[idx].trim().parse::<i32>() {
            pairs.push((code, lines[idx + 1].trim()));
        }
        idx += 2;
    }

    let mut extras = RawDxfExtras::default();
    let mut i = 0;
    let mut section = "";
    let mut current_block: Option<String> = None;

    while i < pairs.len() {
        let (code, val) = pairs[i];
        if code == 0 && val == "SECTION" {
            if i + 1 < pairs.len() && pairs[i + 1].0 == 2 {
                section = pairs[i + 1].1;
                i += 2;
                continue;
            }
        } else if code == 0 && val == "ENDSEC" {
            section = "";
            current_block = None;
            i += 1;
            continue;
        }

        if section == "BLOCKS" {
            if code == 0 && val == "BLOCK" {
                let mut j = i + 1;
                let mut name = String::new();
                while j < pairs.len() && pairs[j].0 != 0 {
                    if pairs[j].0 == 2 && name.is_empty() {
                        name = pairs[j].1.to_string();
                    }
                    j += 1;
                }
                current_block = if name.is_empty() { None } else { Some(name) };
                i = j;
                continue;
            } else if code == 0 && val == "ENDBLK" {
                current_block = None;
                i += 1;
                continue;
            }
        }

        let in_entities_or_block =
            section == "ENTITIES" || (section == "BLOCKS" && current_block.is_some());
        if in_entities_or_block && code == 0 && val == "LWPOLYLINE" {
            let mut j = i + 1;
            let mut paperspace = false;
            let mut elev = 0.0;
            while j < pairs.len() && pairs[j].0 != 0 {
                match pairs[j].0 {
                    67 => paperspace = pairs[j].1.parse::<i32>().unwrap_or(0) != 0,
                    38 => elev = pairs[j].1.parse::<f64>().unwrap_or(0.0),
                    _ => {}
                }
                j += 1;
            }
            if !paperspace {
                if let Some(ref bname) = current_block {
                    extras
                        .block_lw_elevations
                        .entry(bname.clone())
                        .or_default()
                        .push(elev);
                } else {
                    extras.modelspace_lw_elevations.push(elev);
                }
            }
            i = j;
            continue;
        }

        if in_entities_or_block && code == 0 && val == "HATCH" {
            let mut j = i + 1;
            while j < pairs.len() && pairs[j].0 != 0 {
                j += 1;
            }
            if let Some(hatch) = parse_hatch_pairs(&pairs[i + 1..j]) {
                if let Some(ref bname) = current_block {
                    extras
                        .block_hatches
                        .entry(bname.clone())
                        .or_default()
                        .push(hatch);
                } else {
                    extras.modelspace_hatches.push(hatch);
                }
            }
            i = j;
            continue;
        }

        i += 1;
    }

    extras
}

fn parse_hatch_pairs(pairs: &[(i32, &str)]) -> Option<RawHatch> {
    let mut hatch = RawHatch {
        extrusion: [0.0, 0.0, 1.0],
        ..Default::default()
    };
    let mut paperspace = false;
    let mut i = 0;

    // Header / AcDbEntity + AcDbHatch preamble until group 91 (number of paths).
    let mut num_paths = 0usize;
    while i < pairs.len() {
        let (code, val) = pairs[i];
        match code {
            8 => hatch.layer = val.to_string(),
            67 => paperspace = val.parse::<i32>().unwrap_or(0) != 0,
            30 => hatch.elevation_z = val.parse::<f64>().unwrap_or(0.0),
            210 => hatch.extrusion[0] = val.parse::<f64>().unwrap_or(0.0),
            220 => hatch.extrusion[1] = val.parse::<f64>().unwrap_or(0.0),
            230 => hatch.extrusion[2] = val.parse::<f64>().unwrap_or(1.0),
            91 => {
                num_paths = val.parse::<usize>().unwrap_or(0);
                i += 1;
                break;
            }
            _ => {}
        }
        i += 1;
    }

    if paperspace || num_paths == 0 {
        return None;
    }

    // Parse boundary paths.
    for _ in 0..num_paths {
        if i >= pairs.len() {
            break;
        }
        while i < pairs.len() && pairs[i].0 != 92 {
            i += 1;
        }
        if i >= pairs.len() {
            break;
        }
        let path_flags = pairs[i].1.parse::<i32>().unwrap_or(0);
        i += 1;

        if (path_flags & 2) != 0 {
            // PolylinePath
            let mut is_closed = false;
            let mut vert_count = 0usize;
            while i < pairs.len() {
                match pairs[i].0 {
                    72 => {
                        i += 1;
                    }
                    73 => {
                        is_closed = pairs[i].1.parse::<i32>().unwrap_or(0) != 0;
                        i += 1;
                    }
                    93 => {
                        vert_count = pairs[i].1.parse::<usize>().unwrap_or(0);
                        i += 1;
                        break;
                    }
                    _ => i += 1,
                }
            }
            let mut vertices = Vec::with_capacity(vert_count);
            for _ in 0..vert_count {
                let (mut x, mut y, mut b) = (0.0, 0.0, 0.0);
                let mut got_x = false;
                while i < pairs.len() {
                    match pairs[i].0 {
                        10 => {
                            if got_x {
                                break;
                            }
                            x = pairs[i].1.parse::<f64>().unwrap_or(0.0);
                            got_x = true;
                            i += 1;
                        }
                        20 => {
                            y = pairs[i].1.parse::<f64>().unwrap_or(0.0);
                            i += 1;
                        }
                        42 => {
                            b = pairs[i].1.parse::<f64>().unwrap_or(0.0);
                            i += 1;
                        }
                        _ => break,
                    }
                }
                vertices.push((x, y, b));
            }
            hatch.paths.push(RawHatchPath::Polyline {
                flags: path_flags,
                is_closed,
                vertices,
            });
        } else {
            // EdgePath
            let mut edge_count = 0usize;
            while i < pairs.len() {
                if pairs[i].0 == 93 {
                    edge_count = pairs[i].1.parse::<usize>().unwrap_or(0);
                    i += 1;
                    break;
                }
                if pairs[i].0 == 92 || pairs[i].0 == 97 || pairs[i].0 == 75 {
                    break;
                }
                i += 1;
            }
            let mut edges = Vec::with_capacity(edge_count);
            for _ in 0..edge_count {
                if i >= pairs.len() || pairs[i].0 != 72 {
                    break;
                }
                let etype = pairs[i].1.parse::<i32>().unwrap_or(0);
                i += 1;
                match etype {
                    1 => {
                        let (mut sx, mut sy, mut ex, mut ey) = (0.0, 0.0, 0.0, 0.0);
                        while i < pairs.len() && !matches!(pairs[i].0, 72 | 92 | 97 | 75) {
                            match pairs[i].0 {
                                10 => sx = pairs[i].1.parse().unwrap_or(0.0),
                                20 => sy = pairs[i].1.parse().unwrap_or(0.0),
                                11 => ex = pairs[i].1.parse().unwrap_or(0.0),
                                21 => ey = pairs[i].1.parse().unwrap_or(0.0),
                                _ => {}
                            }
                            i += 1;
                        }
                        edges.push(RawHatchEdge::Line {
                            start: [sx, sy],
                            end: [ex, ey],
                        });
                    }
                    2 => {
                        let (mut cx, mut cy, mut r, mut sa, mut ea) = (0.0, 0.0, 0.0, 0.0, 0.0);
                        let mut ccw = true;
                        while i < pairs.len() && !matches!(pairs[i].0, 72 | 92 | 97 | 75) {
                            match pairs[i].0 {
                                10 => cx = pairs[i].1.parse().unwrap_or(0.0),
                                20 => cy = pairs[i].1.parse().unwrap_or(0.0),
                                40 => r = pairs[i].1.parse().unwrap_or(0.0),
                                50 => sa = pairs[i].1.parse().unwrap_or(0.0),
                                51 => ea = pairs[i].1.parse().unwrap_or(0.0),
                                73 => ccw = pairs[i].1.parse::<i32>().unwrap_or(1) != 0,
                                _ => {}
                            }
                            i += 1;
                        }
                        edges.push(RawHatchEdge::Arc {
                            center: [cx, cy],
                            radius: r,
                            start_angle: sa,
                            end_angle: ea,
                            ccw,
                        });
                    }
                    3 => {
                        let (mut cx, mut cy, mut mx, mut my) = (0.0, 0.0, 1.0, 0.0);
                        let (mut ratio, mut sa, mut ea) = (1.0, 0.0, 360.0);
                        let mut ccw = true;
                        while i < pairs.len() && !matches!(pairs[i].0, 72 | 92 | 97 | 75) {
                            match pairs[i].0 {
                                10 => cx = pairs[i].1.parse().unwrap_or(0.0),
                                20 => cy = pairs[i].1.parse().unwrap_or(0.0),
                                11 => mx = pairs[i].1.parse().unwrap_or(0.0),
                                21 => my = pairs[i].1.parse().unwrap_or(0.0),
                                40 => ratio = pairs[i].1.parse().unwrap_or(1.0),
                                50 => sa = pairs[i].1.parse().unwrap_or(0.0),
                                51 => ea = pairs[i].1.parse().unwrap_or(360.0),
                                73 => ccw = pairs[i].1.parse::<i32>().unwrap_or(1) != 0,
                                _ => {}
                            }
                            i += 1;
                        }
                        edges.push(RawHatchEdge::Ellipse {
                            center: [cx, cy],
                            major_axis: [mx, my],
                            ratio,
                            start_angle: sa,
                            end_angle: ea,
                            ccw,
                        });
                    }
                    4 => {
                        let mut degree = 3usize;
                        let mut periodic = false;
                        let mut knots = Vec::new();
                        let mut control_points = Vec::new();
                        let mut weights = Vec::new();
                        let mut cur_x: Option<f64> = None;
                        while i < pairs.len() && !matches!(pairs[i].0, 72 | 92 | 97 | 75) {
                            match pairs[i].0 {
                                94 => degree = pairs[i].1.parse().unwrap_or(3),
                                74 => periodic = pairs[i].1.parse::<i32>().unwrap_or(0) != 0,
                                40 => knots.push(pairs[i].1.parse().unwrap_or(0.0)),
                                10 => cur_x = Some(pairs[i].1.parse().unwrap_or(0.0)),
                                20 => {
                                    let y = pairs[i].1.parse().unwrap_or(0.0);
                                    if let Some(x) = cur_x.take() {
                                        control_points.push([x, y]);
                                    }
                                }
                                42 => weights.push(pairs[i].1.parse().unwrap_or(1.0)),
                                _ => {}
                            }
                            i += 1;
                        }
                        edges.push(RawHatchEdge::Spline {
                            degree,
                            periodic,
                            knots,
                            control_points,
                            weights,
                        });
                    }
                    _ => {
                        while i < pairs.len() && !matches!(pairs[i].0, 72 | 92 | 97 | 75) {
                            i += 1;
                        }
                    }
                }
            }
            hatch.paths.push(RawHatchPath::Edge {
                flags: path_flags,
                edges,
            });
        }

        // Skip source boundary object count (97) and handles (330).
        while i < pairs.len() && matches!(pairs[i].0, 97 | 330) {
            i += 1;
        }
    }

    // Parse hatch_style (75) from trailing fields.
    while i < pairs.len() {
        if pairs[i].0 == 75 {
            hatch.hatch_style = pairs[i].1.parse().unwrap_or(0);
            break;
        }
        i += 1;
    }

    Some(hatch)
}

fn process_hatch(hatch: &RawHatch) -> Result<Vec<Shape>> {
    // Filter paths according to `hatch_style` (matching `ezdxf.rendering_paths`):
    //   0 = normal (all paths)
    //   1 = outer (external flag 1 or outermost flag 16)
    //   2 = ignore (external flag 1 only)
    let selected: Vec<&RawHatchPath> = match hatch.hatch_style {
        1 => hatch
            .paths
            .iter()
            .filter(|p| (p.flags() & (1 | 16)) != 0 || hatch.paths.len() == 1)
            .collect(),
        2 => hatch
            .paths
            .iter()
            .filter(|p| (p.flags() & 1) != 0 || hatch.paths.len() == 1)
            .collect(),
        _ => hatch.paths.iter().collect(),
    };

    let mut boundaries = Vec::new();
    for path in selected {
        let shape_opt = match path {
            RawHatchPath::Polyline {
                is_closed,
                vertices,
                ..
            } => convert_bulge_polyline(vertices, *is_closed, hatch.elevation_z, hatch.extrusion)?,
            RawHatchPath::Edge { edges, .. } => {
                let mut built = Vec::with_capacity(edges.len());
                for edge in edges {
                    if let Some(e) = convert_hatch_edge(edge, hatch.elevation_z, hatch.extrusion)? {
                        built.push(e);
                    }
                }
                if built.is_empty() {
                    None
                } else if built.len() == 1 {
                    Some(Shape::from(built.pop().unwrap()))
                } else {
                    Some(Shape::from(Wire::make_wire(&built)?))
                }
            }
        };
        if let Some(mut s) = shape_opt {
            if !hatch.layer.is_empty() && hatch.layer != "0" {
                s.label = hatch.layer.clone();
            }
            boundaries.push(s);
        }
    }
    Ok(boundaries)
}

fn convert_hatch_edge(
    edge: &RawHatchEdge,
    z_value: f64,
    extrusion: [f64; 3],
) -> Result<Option<Edge>> {
    match edge {
        RawHatchEdge::Line { start, end } => {
            let p0 = ocs_to_wcs([start[0], start[1], z_value], extrusion);
            let p1 = ocs_to_wcs([end[0], end[1], z_value], extrusion);
            if (Vector::from(p1) - Vector::from(p0)).length() < TOLERANCE {
                return Ok(None);
            }
            Ok(Some(Edge::make_line(p0, p1)?))
        }
        RawHatchEdge::Arc {
            center,
            radius,
            start_angle,
            end_angle,
            ccw,
        } => {
            let span = arc_angle_span_deg(*start_angle, *end_angle);
            let (sa, arc_size) = if *ccw {
                (*start_angle, span)
            } else {
                (*end_angle, -span)
            };
            let wcs_center = ocs_to_wcs([center[0], center[1], z_value], extrusion);
            let normal = Vector::from(extrusion)
                .try_normalized()
                .unwrap_or(Vector::Z);
            if (normal - Vector::Z).length() <= 1e-9 {
                Ok(Some(
                    CenterArc::new(wcs_center, *radius, sa, arc_size).build()?,
                ))
            } else {
                let plane = ocs_plane(wcs_center, normal);
                let (a1, a2) = if arc_size >= 0.0 {
                    (sa, sa + arc_size)
                } else {
                    (sa + arc_size, sa)
                };
                Ok(Some(Edge::make_circle(*radius, plane, a1, a2)?))
            }
        }
        RawHatchEdge::Ellipse {
            center,
            major_axis,
            ratio,
            start_angle,
            end_angle,
            ccw,
        } => {
            let x_radius = (major_axis[0] * major_axis[0] + major_axis[1] * major_axis[1]).sqrt();
            let rotation = major_axis[1].atan2(major_axis[0]).to_degrees();
            let start_param = angle_to_param_deg(*ratio, *start_angle);
            let end_param = angle_to_param_deg(*ratio, *end_angle);
            let raw_span = arc_angle_span_deg(*start_angle, *end_angle);
            let span = if (raw_span - 360.0).abs() <= 1e-6 {
                360.0
            } else {
                arc_angle_span_deg(start_param, end_param)
            };
            let (sa, arc_size) = if *ccw {
                (start_param, span)
            } else {
                (end_param, -span)
            };
            let wcs_center = ocs_to_wcs([center[0], center[1], z_value], extrusion);
            Ok(Some(
                EllipticalCenterArc::new(wcs_center, x_radius, x_radius * ratio)
                    .with_start_angle(sa)
                    .with_arc_size(arc_size)
                    .with_rotation(rotation)
                    .build()?,
            ))
        }
        RawHatchEdge::Spline {
            degree,
            periodic,
            knots,
            control_points,
            weights,
        } => {
            let poles: Vec<Vector> = control_points
                .iter()
                .map(|p| Vector::from(ocs_to_wcs([p[0], p[1], z_value], extrusion)))
                .collect();
            let w = if weights.is_empty() {
                None
            } else {
                Some(weights.as_slice())
            };
            Ok(Some(build_bspline_from_dxf(
                &poles, knots, *degree, w, *periodic,
            )?))
        }
    }
}

fn arc_angle_span_deg(start_deg: f64, end_deg: f64) -> f64 {
    let raw = end_deg - start_deg;
    if raw.abs() >= 360.0 - 1e-6 {
        return 360.0;
    }
    let span = raw.rem_euclid(360.0);
    if span < 1e-9 {
        360.0
    } else {
        span
    }
}

/// Convert a polar angle (degrees) on an ellipse with minor/major `ratio` into
/// its eccentric anomaly parameter (degrees), matching `ezdxf.math.angle_to_param`.
fn angle_to_param_deg(ratio: f64, angle_deg: f64) -> f64 {
    let rad = angle_deg.to_radians();
    let (s, c) = rad.sin_cos();
    let param = (s / ratio).atan2(c);
    param.to_degrees()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exporters_2d::dxf::ExportDXF;
    use crate::options::{DxfExportOptions, DxfVersion, LineType};
    use b123d_core::enums::GeomType;
    use b123d_core::geometry::Color;

    fn wrap_dxf_entities(body: &str) -> String {
        format!(
            "  0\nSECTION\n  2\nHEADER\n  9\n$ACADVER\n  1\nAC1027\n  0\nENDSEC\n\
             0\nSECTION\n  2\nENTITIES\n{body}  0\nENDSEC\n  0\nEOF\n"
        )
    }

    #[test]
    fn import_invalid_dxf_errors() {
        assert!(import_dxf_str("not a dxf").is_err());
    }

    #[test]
    fn import_roundtrip_dxf_entities() {
        let mut exp = ExportDXF::new(DxfExportOptions {
            version: DxfVersion::R2013,
            color: Some(Color::from_rgb(1.0, 0.0, 0.0)),
            ..Default::default()
        })
        .unwrap();
        exp.add_layer("curves", None, Some(0.18), Some(LineType::Dashed))
            .unwrap();

        let line = Edge::make_line((0.0, 0.0), (10.0, 0.0)).unwrap();
        let circle = Edge::make_circle(5.0, Plane::XY, 0.0, 360.0).unwrap();
        let arc = Edge::make_circle(4.0, Plane::XY, 0.0, 90.0).unwrap();
        let ellipse = Edge::make_ellipse(8.0, 4.0, Plane::XY, 0.0, 360.0).unwrap();
        let bspline = Spline::new([(0.0, 0.0), (5.0, 6.0), (10.0, 1.0)])
            .build()
            .unwrap();

        exp.add_shape(line.as_ref(), "0").unwrap();
        exp.add_shape(circle.as_ref(), "0").unwrap();
        exp.add_shape(arc.as_ref(), "curves").unwrap();
        exp.add_shape(ellipse.as_ref(), "curves").unwrap();
        exp.add_shape(bspline.as_ref(), "curves").unwrap();

        let dxf_text = exp.to_dxf_string().unwrap();
        let imported = import_dxf_str(&dxf_text).unwrap();
        assert_eq!(imported.len(), 5);

        let edges: Vec<Edge> = imported
            .iter()
            .filter_map(|s| Edge::try_from(s.clone()).ok())
            .collect();
        assert_eq!(edges.len(), 5);
        assert!(edges
            .iter()
            .any(|e| e.geom_type().ok() == Some(GeomType::Line)));
        assert!(edges.iter().any(
            |e| e.geom_type().ok() == Some(GeomType::Circle) && e.is_closed().unwrap_or(false)
        ));
        assert!(edges.iter().any(
            |e| e.geom_type().ok() == Some(GeomType::Circle) && !e.is_closed().unwrap_or(true)
        ));
        assert!(edges
            .iter()
            .any(|e| e.geom_type().ok() == Some(GeomType::Ellipse)));
        assert!(edges
            .iter()
            .any(|e| e.geom_type().ok() == Some(GeomType::BSpline)));
    }

    #[test]
    fn import_synthetic_dxf_fixtures() {
        let empty = wrap_dxf_entities("");
        assert_eq!(import_dxf_str(&empty).unwrap().len(), 0);

        let closed_lw = wrap_dxf_entities(
            "  0\nLWPOLYLINE\n  8\n0\n 90\n4\n 70\n1\n\
             10\n30\n 20\n40\n\
             10\n50\n 20\n40\n\
             10\n50\n 20\n70\n\
             10\n30\n 20\n70\n",
        );
        let shapes = import_dxf_str(&closed_lw).unwrap();
        assert_eq!(shapes.len(), 1);
        let bb = shapes[0].bounding_box().unwrap();
        assert!((bb.xmin - 30.0).abs() < 1e-4);
        assert!((bb.ymin - 40.0).abs() < 1e-4);
        assert!((bb.xmax - 50.0).abs() < 1e-4);
        assert!((bb.ymax - 70.0).abs() < 1e-4);

        let hatch = wrap_dxf_entities(
            "  0\nHATCH\n  8\n0\n 30\n0\n 91\n1\n 92\n1\n 93\n4\n\
             72\n1\n 10\n0\n 20\n0\n 11\n10\n 21\n0\n\
             72\n1\n 10\n10\n 20\n0\n 11\n10\n 21\n10\n\
             72\n1\n 10\n10\n 20\n10\n 11\n0\n 21\n10\n\
             72\n1\n 10\n0\n 20\n10\n 11\n0\n 21\n0\n\
             97\n0\n 75\n0\n",
        );
        let hatch_shapes = import_dxf_str(&hatch).unwrap();
        let wires: Vec<_> = hatch_shapes
            .iter()
            .filter(|s| s.shape_type() == b123d_core::enums::ShapeType::Wire)
            .collect();
        assert_eq!(wires.len(), 1);
    }

    #[test]
    fn bulge_polyline_sagitta_arc_direction() {
        let pos = convert_bulge_polyline(
            &[(0.0, 0.0, 1.0), (2.0, 0.0, 0.0)],
            false,
            0.0,
            [0.0, 0.0, 1.0],
        )
        .unwrap()
        .unwrap();
        let edge = Edge::try_from(pos).unwrap();
        assert_eq!(edge.geom_type().unwrap(), GeomType::Circle);
        let mid = b123d_topology::one_d::Mixin1D::position_at(
            &edge,
            0.5,
            b123d_core::enums::PositionMode::Parameter,
        )
        .unwrap();
        assert!((mid.x - 1.0).abs() < 1e-5);
        assert!((mid.y + 1.0).abs() < 1e-5);
    }

    #[test]
    fn hatch_arc_and_ellipse_edges_parse() {
        let dxf = "\
  0\nSECTION\n  2\nHEADER\n  9\n$ACADVER\n  1\nAC1027\n  0\nENDSEC\n\
  0\nSECTION\n  2\nENTITIES\n\
  0\nHATCH\n  8\n0\n 30\n0\n 91\n1\n 92\n1\n 93\n1\n\
 72\n3\n 10\n0\n 20\n0\n 11\n10\n 21\n0\n 40\n0.25\n 50\n0\n 51\n45\n 73\n1\n\
 97\n0\n 75\n0\n  0\nENDSEC\n  0\nEOF\n";
        let shapes = import_dxf_str(dxf).unwrap();
        assert_eq!(shapes.len(), 1);
        let edge = Edge::try_from(shapes[0].clone()).unwrap();
        assert_eq!(edge.geom_type().unwrap(), GeomType::Ellipse);
        let expected_xy = 10.0 / 17.0_f64.sqrt();
        let end = edge.end_point().unwrap();
        assert!((end.x - expected_xy).abs() < 1e-5);
        assert!((end.y - expected_xy).abs() < 1e-5);
    }
}
