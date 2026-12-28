//! Extended [`Compound`] operations: text & triad builders, unwrapping,
//! shape casting, boolean fusing, packing/flattening, JSON tree serialization,
//! child bounding boxes, shell extrusion, and child intersection detection.
//!
//! Ports the remaining methods from upstream `build123d/topology/composite.py`
//! on top of [`crate::composite`] helpers, `b123d-text`, and OCCT 8.0.2 FFI.

use std::fmt::Write as _;

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{Align, CenterOf, ShapeType};
use b123d_core::geometry::{Axis, BoundBox, Location, Vector};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_algo::{self, ffi::BoolOpOptions, glue_mode, AlgoResult};
use b123d_occt_sys::brep_builder;
use b123d_occt_sys::shape_clean_gordon;
use b123d_occt_sys::topo_ds;
use b123d_text::{
    render_text_compound, render_text_compound_on_path, render_text_faces, render_text_wires,
    TextOptions,
};

use crate::types::{AnyShape, Compound, Curve, Edge, Face, Shape, ShapeList, Shell, Wire};

use super::{
    direct_occt_children, make_occt_compound_from_shapes, shape_area, shape_bounding_box,
    shape_location, shape_volume, top_level_shapes_of,
};

// ---------------------------------------------------------------------------
// Internal JSON & math helpers (no serde dependency required in this crate)
// ---------------------------------------------------------------------------

/// Escape a UTF-8 string as a valid RFC 8259 JSON string literal.
fn write_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Write a finite `f64` as a JSON number, or `null` for `NaN` / infinity.
fn write_json_f64(out: &mut String, value: f64) {
    if value.is_finite() {
        let normalized = if value == 0.0 { 0.0 } else { value };
        let _ = write!(out, "{normalized}");
    } else {
        out.push_str("null");
    }
}

fn write_json_vec3(out: &mut String, v: Vector) {
    out.push('[');
    write_json_f64(out, v.x);
    out.push(',');
    write_json_f64(out, v.y);
    out.push(',');
    write_json_f64(out, v.z);
    out.push(']');
}

fn write_indent(out: &mut String, pretty: bool, depth: usize) {
    if pretty {
        out.push('\n');
        for _ in 0..depth {
            out.push_str("  ");
        }
    }
}

fn write_shape_node_json(out: &mut String, node: &Shape, pretty: bool, depth: usize) {
    let sep = if pretty { ": " } else { ":" };
    let comma = if pretty { ", " } else { "," };

    out.push('{');
    let d1 = depth + 1;

    write_indent(out, pretty, d1);
    out.push_str("\"label\"");
    out.push_str(sep);
    write_json_string(out, &node.label);
    out.push(',');

    write_indent(out, pretty, d1);
    out.push_str("\"shape_type\"");
    out.push_str(sep);
    write_json_string(out, &node.shape_type().to_string());
    out.push(',');

    let loc = shape_location(node);
    write_indent(out, pretty, d1);
    out.push_str("\"location\"");
    out.push_str(sep);
    out.push('{');
    out.push_str("\"position\"");
    out.push_str(sep);
    write_json_vec3(out, loc.position);
    out.push_str(comma);
    out.push_str("\"orientation\"");
    out.push_str(sep);
    write_json_vec3(out, loc.orientation());
    out.push('}');
    out.push(',');

    write_indent(out, pretty, d1);
    out.push_str("\"color\"");
    out.push_str(sep);
    match node.color {
        Some(c) => {
            out.push('[');
            write_json_f64(out, c.r);
            out.push(',');
            write_json_f64(out, c.g);
            out.push(',');
            write_json_f64(out, c.b);
            out.push(',');
            write_json_f64(out, c.a);
            out.push(']');
        }
        None => out.push_str("null"),
    }
    out.push(',');

    write_indent(out, pretty, d1);
    out.push_str("\"material\"");
    out.push_str(sep);
    match node.material.as_ref() {
        Some(mat) => write_json_string(out, &mat.material.name),
        None => out.push_str("null"),
    }
    out.push(',');

    write_indent(out, pretty, d1);
    out.push_str("\"for_construction\"");
    out.push_str(sep);
    out.push_str(if node.for_construction {
        "true"
    } else {
        "false"
    });
    out.push(',');

    write_indent(out, pretty, d1);
    out.push_str("\"volume\"");
    out.push_str(sep);
    write_json_f64(out, shape_volume(node));
    out.push(',');

    write_indent(out, pretty, d1);
    out.push_str("\"area\"");
    out.push_str(sep);
    write_json_f64(out, shape_area(node));
    out.push(',');

    let bb = shape_bounding_box(node, None, true).unwrap_or_else(|_| BoundBox::empty());
    write_indent(out, pretty, d1);
    out.push_str("\"bounding_box\"");
    out.push_str(sep);
    if bb.is_empty() {
        out.push_str("null");
    } else {
        out.push('{');
        out.push_str("\"min\"");
        out.push_str(sep);
        write_json_vec3(out, bb.min());
        out.push_str(comma);
        out.push_str("\"max\"");
        out.push_str(sep);
        write_json_vec3(out, bb.max());
        out.push('}');
    }
    out.push(',');

    write_indent(out, pretty, d1);
    out.push_str("\"children\"");
    out.push_str(sep);
    if node.children.is_empty() {
        out.push_str("[]");
    } else {
        out.push('[');
        for (idx, child) in node.children.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            write_indent(out, pretty, d1 + 1);
            write_shape_node_json(out, child, pretty, d1 + 1);
        }
        write_indent(out, pretty, d1);
        out.push(']');
    }

    write_indent(out, pretty, depth);
    out.push('}');
}

/// Apply `location` to `shape` by left-multiplying its `TopLoc_Location`.
fn apply_location_to_shape(shape: &Shape, location: Location) -> Result<Shape> {
    if shape.is_null() {
        return Ok(shape.clone());
    }
    let current = shape_location(shape);
    let combined = location * current;
    let trsf = combined.to_trsf4x4();
    let located = topo_ds::shape_located(shape.as_occt(), &trsf.m).map_err(B123dError::occt)?;
    let mut out = Shape::from_raw(located);
    out.with_meta_from(shape);
    Ok(out)
}

/// Recursively collect leaf/non-compound shapes from `node`'s assembly tree
/// (or direct OCCT sub-shapes when `children` is empty) with accumulated
/// global [`Location`] applied.
fn collect_flattened_shapes(
    node: &Shape,
    parent_loc: Location,
    out: &mut Vec<Shape>,
) -> Result<()> {
    if node.is_empty() {
        return Ok(());
    }
    let global_loc = parent_loc * shape_location(node);

    if !node.children.is_empty() {
        for child in &node.children {
            collect_flattened_shapes(child, global_loc, out)?;
        }
        return Ok(());
    }

    if node.shape_type() == ShapeType::Compound {
        for sub in top_level_shapes_of(node) {
            if sub.is_empty() {
                continue;
            }
            let placed = apply_location_to_shape(&sub, parent_loc)?;
            out.push(placed);
        }
    } else {
        let placed = apply_location_to_shape(node, parent_loc)?;
        out.push(placed);
    }
    Ok(())
}

/// Collect `(node, global_location)` pairs for all assembly parts (matching
/// upstream `Compound._parts()`).
fn collect_parts_with_global_loc<'a>(
    node: &'a Shape,
    parent_loc: Location,
    is_root: bool,
    out: &mut Vec<(&'a Shape, Location)>,
) {
    let global_loc = parent_loc * shape_location(node);
    let is_sub_assembly = node.shape_type() == ShapeType::Compound && !node.children.is_empty();
    if !is_root && !is_sub_assembly {
        out.push((node, global_loc));
    }
    for child in &node.children {
        collect_parts_with_global_loc(child, global_loc, false, out);
    }
}

/// Build a cubic Hermite/Bezier `Edge` between `p0` and `p1` with unit tangents
/// `t0` and `t1` (used for triad arrowhead barbs matching `composite.py`).
fn make_hermite_edge(p0: Vector, p1: Vector, t0: Vector, t1: Vector) -> Result<Edge> {
    let chord = (p1 - p0).length();
    let d0 = t0.try_normalized()?;
    let d1 = t1.try_normalized()?;
    let scale = chord / 3.0;
    let q1 = p0 + d0 * scale;
    let q2 = p1 - d1 * scale;
    let poles = [
        p0.x, p0.y, p0.z, q1.x, q1.y, q1.z, q2.x, q2.y, q2.z, p1.x, p1.y, p1.z,
    ];
    let curve = shape_clean_gordon::make_bspline_curve(3, &poles, &[], &[0.0, 1.0], &[4, 4], false)
        .map_err(B123dError::occt)?;
    let raw = brep_builder::make_edge_from_curve(&curve, 0.0, 1.0).map_err(B123dError::occt)?;
    Edge::from_raw_checked(raw)
}

/// Transform a shape via `BRepBuilderAPI_Transform` (rigid SE(3) copy).
fn transform_shape_copy(shape: &Shape, loc: Location) -> Result<Shape> {
    let trsf = loc.to_trsf4x4();
    let raw = brep_builder::transform_shape(shape.try_as_occt()?, &trsf.m, true)
        .map_err(B123dError::occt)?;
    let mut out = Shape::from_raw_checked(raw)?;
    out.with_meta_from(shape);
    Ok(out)
}

/// Return value of [`Compound::do_children_intersect`]:
/// `(intersects, intersecting_pair_indices, common_volume)`.
pub type ChildIntersectionResult = (bool, Option<(usize, usize)>, f64);

// ---------------------------------------------------------------------------
// Extended `Compound` operations
// ---------------------------------------------------------------------------

impl Compound {
    // ---- Text & Triad Builders ----

    /// Render 2D text geometry as a [`Compound`] by delegating to
    /// [`b123d_text::render_text_compound`].
    ///
    /// Outline fonts and outlined single-stroke fonts (`single_line_width > 0.0`)
    /// yield planar `+Z`-normal [`Face`]s; un-outlined single-stroke fonts
    /// yield centerline [`Wire`]s.
    pub fn make_text(text: &str, opts: &TextOptions) -> Result<Self> {
        let raw = render_text_compound(text, opts)?;
        Self::from_raw_checked(raw)
    }

    /// Render 2D text placed along a 3D `Edge` or `Wire` path at relative
    /// position `opts.position_on_path`, delegating to
    /// [`b123d_text::render_text_compound_on_path`].
    pub fn make_text_on_path(text: &str, opts: &TextOptions, text_path: &Shape) -> Result<Self> {
        let raw = render_text_compound_on_path(text, opts, Some(text_path.try_as_occt()?))?;
        Self::from_raw_checked(raw)
    }

    /// Render text directly into a [`ShapeList<Face>`], delegating to
    /// [`b123d_text::render_text_faces`].
    pub fn make_text_faces(text: &str, opts: &TextOptions) -> Result<ShapeList<Face>> {
        let raw_faces = render_text_faces(text, opts)?;
        let mut faces = ShapeList::with_capacity(raw_faces.len());
        for raw in raw_faces {
            faces.push(Face::from_raw_checked(raw)?);
        }
        Ok(faces)
    }

    /// Render text directly into a [`ShapeList<Wire>`], delegating to
    /// [`b123d_text::render_text_wires`].
    pub fn make_text_wires(text: &str, opts: &TextOptions) -> Result<ShapeList<Wire>> {
        let raw_wires = render_text_wires(text, opts)?;
        let mut wires = ShapeList::with_capacity(raw_wires.len());
        for raw in raw_wires {
            wires.push(Wire::from_raw_checked(raw)?);
        }
        Ok(wires)
    }

    /// Build a 3D coordinate system triad (X, Y, Z axes, arrowheads, and
    /// single-line axis labels) scaled by `axes_scale`.
    ///
    /// Mirrors upstream `Compound.make_triad`.
    pub fn make_triad(axes_scale: f64) -> Result<Self> {
        if !axes_scale.is_finite() || axes_scale <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "axes_scale must be finite and > 0 (got {axes_scale})"
            )));
        }

        let origin = [0.0, 0.0, 0.0];
        let x_end = [axes_scale, 0.0, 0.0];
        let y_end = [0.0, axes_scale, 0.0];
        let z_end = [0.0, 0.0, axes_scale];

        let x_axis = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&origin, &x_end).map_err(B123dError::occt)?,
        )?;
        let y_axis = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&origin, &y_end).map_err(B123dError::occt)?,
        )?;
        let z_axis = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&origin, &z_end).map_err(B123dError::occt)?,
        )?;

        // Arrowhead barbs matching upstream `composite.py`.
        let barb_top = make_hermite_edge(
            Vector::ZERO,
            Vector::new(-axes_scale / 20.0, axes_scale / 30.0, 0.0),
            Vector::new(-1.0, 0.0, 0.0),
            Vector::new(-1.0, 1.5, 0.0),
        )?;
        let barb_bot = make_hermite_edge(
            Vector::ZERO,
            Vector::new(-axes_scale / 20.0, -axes_scale / 30.0, 0.0),
            Vector::new(-1.0, 0.0, 0.0),
            Vector::new(-1.0, -1.5, 0.0),
        )?;
        let arrow_comp = make_occt_compound_from_shapes([&barb_top.0, &barb_bot.0])?;
        let arrow_wire = Wire::from_raw_checked(
            brep_builder::make_wire_from_edges(&arrow_comp).map_err(B123dError::occt)?,
        )?;

        let loc_x = Location::from_position(x_end);
        let loc_y = Location::from_position(y_end);
        let loc_z = Location::from_position(z_end);
        let rot_z_90 =
            Location::from_position_direction_angle(Vector::ZERO, Axis::Z.direction, 90.0)?;
        let rot_y_neg90 =
            Location::from_position_direction_angle(Vector::ZERO, Axis::Y.direction, -90.0)?;
        let rot_y_90 =
            Location::from_position_direction_angle(Vector::ZERO, Axis::Y.direction, 90.0)?;
        let rot_x_90 =
            Location::from_position_direction_angle(Vector::ZERO, Axis::X.direction, 90.0)?;

        let arrow_x = transform_shape_copy(&arrow_wire.0, loc_x)?;
        let arrow_y = transform_shape_copy(&arrow_wire.0, loc_y * rot_z_90)?;
        let arrow_z = transform_shape_copy(&arrow_wire.0, loc_z * rot_y_neg90)?;

        let label_size = axes_scale / 4.0;
        let opts_xy = TextOptions::new(label_size)
            .with_font("singleline")
            .with_align(Some(Align::Min), Some(Align::Center));
        let opts_z = TextOptions::new(label_size)
            .with_font("singleline")
            .with_align(Some(Align::Center), Some(Align::Min));

        let x_label_comp = Self::make_text("X", &opts_xy)?;
        let y_label_comp = Self::make_text("Y", &opts_xy)?;
        let z_label_comp = Self::make_text("Z", &opts_z)?;

        let mut parts: Vec<Shape> = vec![
            x_axis.into_shape(),
            y_axis.into_shape(),
            z_axis.into_shape(),
            arrow_x,
            arrow_y,
            arrow_z,
        ];

        for edge in x_label_comp.edges() {
            parts.push(transform_shape_copy(&edge.0, loc_x)?);
        }
        for edge in y_label_comp.edges() {
            parts.push(transform_shape_copy(&edge.0, loc_y * rot_z_90)?);
        }
        for edge in z_label_comp.edges() {
            parts.push(transform_shape_copy(&edge.0, loc_z * rot_x_90 * rot_y_90)?);
        }

        let curve = Curve::from_shapes(parts)?;
        Ok(curve.into_compound())
    }

    // ---- Extrusion, Unwrapping, Casting & Removal ----

    /// Extrude a [`Shell`] linearly along `direction` into a [`Compound`].
    ///
    /// Mirrors upstream `Compound.extrude`.
    pub fn extrude_shell(shell: &Shell, direction: Vector) -> Result<Self> {
        if direction.length() <= TOLERANCE {
            return Err(B123dError::invalid_argument(
                "extrusion direction must be non-zero",
            ));
        }
        let raw = brep_builder::make_prism(shell.try_as_occt()?, &direction.to_array(), true)
            .map_err(B123dError::occt)?;
        let mut comp = Self::from_raw_checked(raw)?;
        if comp.0.shape_type() != ShapeType::Compound {
            comp = Self::from_shapes([comp.into_shape()])?;
        }
        Ok(comp)
    }

    /// Strip unnecessary single-element `Compound` wrappers while propagating
    /// metadata (`label`, `color`, `material`, `joints`, `for_construction`).
    ///
    /// Mirrors upstream `Compound.unwrap(fully=True)` and delegates to
    /// [`Compound::unwrap_shape`].
    #[inline]
    pub fn unwrap_compound(&self, fully: bool) -> Shape {
        self.unwrap_shape(fully)
    }

    /// Downcast each direct OCCT sub-shape of this compound into its concrete
    /// [`AnyShape`] variant, preserving metadata where applicable.
    ///
    /// Mirrors upstream `Compound.cast` over direct sub-shapes.
    pub fn cast_shapes(&self) -> Vec<AnyShape> {
        if self.is_empty() {
            return Vec::new();
        }
        direct_occt_children(&self.0)
            .into_iter()
            .filter_map(|child| AnyShape::from_shape(child).ok())
            .collect()
    }

    /// Return a new [`Compound`] containing all direct sub-shapes except those
    /// matching `target` by OCCT `IsSame`.
    ///
    /// Mirrors upstream `Compound._remove`.
    pub fn remove_shape(&self, target: &Shape) -> Result<Self> {
        let kept: Vec<Shape> = direct_occt_children(&self.0)
            .into_iter()
            .filter(|child| !child.is_same(target))
            .collect();
        let raw = make_occt_compound_from_shapes(&kept)?;
        let mut out = Self::from_raw(raw);
        out.0.with_meta_from(&self.0);
        Ok(out)
    }

    // ---- Boolean Fuse ----

    /// Fuse all top-level non-compound shapes in this compound together using
    /// `BRepAlgoAPI_Fuse`.
    ///
    /// - Returns an empty compound [`Shape`] if `self` is empty.
    /// - Returns the sole shape unchanged if only one top-level shape exists.
    /// - `fuzzy_value`: fuzzy tolerance (`<= 0.0` uses OCCT default).
    /// - `glue`: when `true`, enables `BOPAlgo_GlueFull` for faster joining of
    ///   touching non-overlapping solids/faces.
    pub fn fuse_all(&self, fuzzy_value: f64, glue: bool) -> Result<Shape> {
        let elements = top_level_shapes_of(&self.0);
        match elements.len() {
            0 => Ok(Shape::empty_compound()),
            1 => {
                let mut single = elements.into_iter().next().expect("len == 1");
                single.with_meta_from(&self.0);
                Ok(single)
            }
            _ => {
                let args = make_occt_compound_from_shapes([&elements[0]])?;
                let tools = make_occt_compound_from_shapes(&elements[1..])?;
                let opts = BoolOpOptions {
                    fuzzy_value: if fuzzy_value > 0.0 { fuzzy_value } else { 0.0 },
                    parallel: true,
                    non_destructive: true,
                    glue_mode: if glue {
                        glue_mode::FULL
                    } else {
                        glue_mode::OFF
                    },
                    simplify_result: true,
                    fill_history: false,
                    check_inverted: true,
                };
                let raw = brep_algo::ffi::brep_fuse_many(&args, &tools, &opts)
                    .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
                let res = AlgoResult::from_raw(raw);
                let mut out = Shape::from_raw_checked(res.shape)
                    .map_err(|_| B123dError::boolean_failure("fuse_all produced null shape"))?;
                out.with_meta_from(&self.0);
                Ok(out)
            }
        }
    }

    // ---- Packing, Flattening & Child Bounding Boxes ----

    /// Synchronize `self`'s underlying `TopoDS_Compound` from its assembly
    /// `children`, preserving `self`'s `TopLoc_Location`.
    ///
    /// If `self.children` is empty, this is a no-op so plain OCCT compounds
    /// constructed via [`Compound::from_shapes`] are not cleared.
    pub fn pack_children(&mut self) -> Result<&mut Self> {
        if !self.0.children.is_empty() {
            self.rebuild_from_children()?;
        }
        Ok(self)
    }

    /// Flatten this compound (both assembly `children` trees and nested
    /// `TopoDS_Compound` containers) into a single-level [`Compound`] whose
    /// direct sub-shapes carry their accumulated global [`Location`]s.
    ///
    /// The returned compound preserves `self`'s metadata (`label`, `color`,
    /// `material`, `joints`, `for_construction`) and has its own location reset
    /// to identity since every element is already expressed in global space.
    pub fn flatten(&self) -> Result<Self> {
        let mut flat = Vec::new();
        collect_flattened_shapes(&self.0, Location::identity(), &mut flat)?;
        let raw = make_occt_compound_from_shapes(&flat)?;
        let mut out = Self::from_raw(raw);
        out.0.with_meta_from(&self.0);
        out.0.children = flat;
        Ok(out)
    }

    /// Compute the union axis-aligned [`BoundBox`] of this compound's direct
    /// children (or direct OCCT sub-shapes if `self.children` is empty),
    /// transformed into global space by `self`'s current [`Location`].
    pub fn bounding_box_of_children(&self) -> BoundBox {
        if self.is_empty() && self.0.children.is_empty() {
            return BoundBox::empty();
        }
        let parent_loc = self.location();
        let mut combined = BoundBox::empty();

        if !self.0.children.is_empty() {
            for child in &self.0.children {
                if let Ok(bb) = shape_bounding_box(child, None, true) {
                    if !bb.is_empty() {
                        combined = combined.add_bbox(&bb.transformed(parent_loc));
                    }
                }
            }
        } else {
            for sub in direct_occt_children(&self.0) {
                if let Ok(bb) = shape_bounding_box(&sub, None, true) {
                    if !bb.is_empty() {
                        combined = combined.add_bbox(&bb);
                    }
                }
            }
        }

        combined
    }

    // ---- Center & Child Collision Detection ----

    /// Compute the center of this compound according to `center_of`.
    ///
    /// - [`CenterOf::BoundingBox`]: center of the axis-aligned bounding box.
    /// - [`CenterOf::Mass`]: density-weighted center of mass when every
    ///   volumetric part carries a material; otherwise volume-weighted centroid.
    /// - [`CenterOf::Geometry`]: returns [`B123dError::InvalidArgument`]
    ///   (matching upstream `Compound.center`).
    pub fn center(&self, center_of: CenterOf) -> Result<Vector> {
        if self.is_empty() {
            return Err(B123dError::NullShape);
        }
        match center_of {
            CenterOf::Geometry => Err(B123dError::invalid_argument(
                "Center of GEOMETRY is not supported for Compound",
            )),
            CenterOf::BoundingBox => Ok(self.bounding_box().center()),
            CenterOf::Mass => {
                if !self.0.children.is_empty() {
                    let mut parts = Vec::new();
                    collect_parts_with_global_loc(&self.0, Location::identity(), true, &mut parts);

                    let mut vol_parts: Vec<(Vector, f64, Option<f64>)> = Vec::new();
                    for (part, gloc) in parts {
                        let props = topo_ds::shape_volume_props(part.as_occt());
                        let Ok(props) = props else {
                            continue;
                        };
                        if props.mass.abs() <= TOLERANCE {
                            continue;
                        }
                        let local_com = Vector::new(
                            props.center_of_mass[0],
                            props.center_of_mass[1],
                            props.center_of_mass[2],
                        );
                        // Transform part's COM from part's parent frame to global frame.
                        let parent_loc = gloc * shape_location(part).inverse();
                        let global_com = parent_loc * local_com;
                        let density = part.material.as_ref().map(|m| m.material.density);
                        vol_parts.push((global_com, props.mass, density));
                    }

                    if !vol_parts.is_empty() {
                        let all_have_density = vol_parts.iter().all(|(_, _, d)| d.is_some());
                        let mut weighted_sum = Vector::ZERO;
                        let mut total_weight = 0.0;
                        for (com, vol, density) in vol_parts {
                            let w = if all_have_density {
                                vol * density.expect("checked all_have_density")
                            } else {
                                vol
                            };
                            weighted_sum += com * w;
                            total_weight += w;
                        }
                        if total_weight.abs() > TOLERANCE {
                            return Ok(weighted_sum / total_weight);
                        }
                    }
                }

                // Fallback for plain OCCT compounds without children (volume-weighted).
                let props =
                    topo_ds::shape_volume_props(self.0.as_occt()).map_err(B123dError::occt)?;
                Ok(Vector::new(
                    props.center_of_mass[0],
                    props.center_of_mass[1],
                    props.center_of_mass[2],
                ))
            }
        }
    }

    /// Test whether any pair of parts in this assembly intersect with common
    /// volume greater than `tolerance`.
    ///
    /// Mirrors upstream `Compound.do_children_intersect`: uses bounding-box
    /// broadphase before running exact OCCT `BRepAlgoAPI_Common`.
    ///
    /// Returns `(intersects, intersecting_pair_indices, common_volume)` where
    /// indices refer to the pre-order list of parts from [`Compound::parts`].
    pub fn do_children_intersect(&self, tolerance: f64) -> Result<ChildIntersectionResult> {
        let mut parts: Vec<(&Shape, Location)> = Vec::new();
        if !self.0.children.is_empty() {
            collect_parts_with_global_loc(&self.0, Location::identity(), true, &mut parts);
        } else {
            // Plain OCCT compound fallback: compare direct sub-shapes.
            let subs = direct_occt_children(&self.0);
            if subs.len() < 2 {
                return Ok((false, None, 0.0));
            }
            let bboxes: Vec<BoundBox> = subs
                .iter()
                .map(|s| shape_bounding_box(s, None, true).unwrap_or_else(|_| BoundBox::empty()))
                .collect();
            let opts = BoolOpOptions {
                fill_history: false,
                ..BoolOpOptions::default()
            };
            for i in 0..subs.len() {
                for j in (i + 1)..subs.len() {
                    if !bboxes[i].intersects(&bboxes[j], tolerance) {
                        continue;
                    }
                    let raw =
                        brep_algo::ffi::brep_common(subs[i].as_occt(), subs[j].as_occt(), &opts)
                            .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
                    let res = AlgoResult::from_raw(raw);
                    if let Ok(inter) = Shape::from_raw_checked(res.shape) {
                        let vol = shape_volume(&inter);
                        if vol > tolerance {
                            return Ok((true, Some((i, j)), vol));
                        }
                    }
                }
            }
            return Ok((false, None, 0.0));
        }

        if parts.len() < 2 {
            return Ok((false, None, 0.0));
        }

        let mut placed: Vec<Shape> = Vec::with_capacity(parts.len());
        let mut bboxes: Vec<BoundBox> = Vec::with_capacity(parts.len());
        for (part, gloc) in &parts {
            let trsf = gloc.to_trsf4x4();
            let raw = topo_ds::shape_located(part.as_occt(), &trsf.m).map_err(B123dError::occt)?;
            let s = Shape::from_raw(raw);
            let bb = shape_bounding_box(&s, None, true).unwrap_or_else(|_| BoundBox::empty());
            placed.push(s);
            bboxes.push(bb);
        }

        let opts = BoolOpOptions {
            fill_history: false,
            ..BoolOpOptions::default()
        };
        for i in 0..placed.len() {
            for j in (i + 1)..placed.len() {
                if !bboxes[i].intersects(&bboxes[j], tolerance) {
                    continue;
                }
                let raw =
                    brep_algo::ffi::brep_common(placed[i].as_occt(), placed[j].as_occt(), &opts)
                        .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
                let res = AlgoResult::from_raw(raw);
                if let Ok(inter) = Shape::from_raw_checked(res.shape) {
                    let vol = shape_volume(&inter);
                    if vol > tolerance {
                        return Ok((true, Some((i, j)), vol));
                    }
                }
            }
        }
        Ok((false, None, 0.0))
    }

    // ---- Serialization Helpers ----

    /// Serialize this compound's assembly tree to a compact RFC 8259 JSON string.
    ///
    /// Each node encodes `label`, `shape_type`, `location`, `color`, `material`,
    /// `for_construction`, `volume`, `area`, `bounding_box`, and `children`.
    pub fn tree_to_json(&self) -> String {
        let mut out = String::new();
        write_shape_node_json(&mut out, &self.0, false, 0);
        out
    }

    /// Serialize this compound's assembly tree to an indented RFC 8259 JSON string.
    pub fn tree_to_json_pretty(&self) -> String {
        let mut out = String::new();
        write_shape_node_json(&mut out, &self.0, true, 0);
        out
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    use b123d_core::geometry::Color;
    use b123d_core::materials::resolve_material;

    use crate::types::Solid;

    fn make_box(dx: f64, dy: f64, dz: f64) -> Solid {
        let raw = brep_builder::make_box(dx, dy, dz).expect("make_box");
        Solid::from_raw_checked(raw).expect("Solid")
    }

    fn make_box_at(dx: f64, dy: f64, dz: f64, pos: (f64, f64, f64)) -> Solid {
        let raw = brep_builder::make_box(dx, dy, dz).expect("make_box");
        let loc = Location::from_position(pos);
        let located = topo_ds::shape_located(&raw, &loc.to_trsf4x4().m).expect("shape_located");
        Solid::from_raw_checked(located).expect("Solid")
    }

    #[test]
    fn make_text_and_singleline_via_b123d_text() {
        let opts_sl = TextOptions::new(10.0).with_font("singleline");
        let sl = Compound::make_text("test", &opts_sl).expect("singleline text");
        assert!(!sl.is_empty());
        assert_eq!(sl.faces().len(), 0);
        assert!(sl.wires().len() >= 4);

        let opts_outlined = TextOptions::new(10.0)
            .with_font("singleline")
            .with_single_line_width(0.4);
        let outlined_faces = Compound::make_text_faces("123", &opts_outlined).expect("faces");
        assert_eq!(outlined_faces.len(), 3);

        let wires = Compound::make_text_wires("AB", &opts_sl).expect("wires");
        assert!(wires.len() >= 2);
    }

    #[test]
    fn make_text_on_arc_path() {
        let arc_raw = brep_builder::make_edge_circle(
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0, 1.0],
            &[1.0, 0.0, 0.0],
            50.0,
            0.0,
            std::f64::consts::PI,
        )
        .expect("arc edge");
        let arc = Edge::from_raw_checked(arc_raw).expect("Edge");
        let opts = TextOptions::new(10.0)
            .with_font("singleline")
            .with_position_on_path(0.1);
        let curved = Compound::make_text_on_path("hi", &opts, &arc.0).expect("text on path");
        assert!(!curved.is_empty());
        assert!(curved.wires().len() >= 2);
    }

    #[test]
    fn make_triad_geometry_and_bounds() {
        let triad = Compound::make_triad(10.0).expect("make_triad");
        let bb = triad.bounding_box();
        assert!(bb.min().x > -10.0 / 8.0 && bb.min().x < 0.0);
        assert!(bb.min().y > -10.0 / 8.0 && bb.min().y < 0.0);
        assert!(bb.min().z.abs() < 1e-4);
        assert!(bb.size().z < 12.5);
        assert_eq!(triad.volume(), 0.0);
        assert!(Compound::make_triad(0.0).is_err());
        assert!(Compound::make_triad(-5.0).is_err());
    }

    #[test]
    fn unwrap_compound_and_cast_shapes() {
        let box_s = make_box(2.0, 2.0, 2.0);
        let inner = Compound::from_shapes([box_s.clone()]).expect("inner");
        let outer = Compound::from_shapes([inner]).expect("outer");

        let partial = outer.unwrap_compound(false);
        assert_eq!(partial.shape_type(), ShapeType::Compound);

        let full = outer.unwrap_compound(true);
        assert_eq!(full.shape_type(), ShapeType::Solid);

        let edge = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[0.0, 0.0, 0.0], &[3.0, 0.0, 0.0]).expect("edge"),
        )
        .expect("Edge");
        let mixed = Compound::from_shapes([box_s.into_shape(), edge.into_shape()]).expect("mixed");
        let casted = mixed.cast_shapes();
        assert_eq!(casted.len(), 2);
        assert!(matches!(casted[0], AnyShape::Solid(_)));
        assert!(matches!(casted[1], AnyShape::Edge(_)));
    }

    #[test]
    fn fuse_all_touching_and_single_and_empty() {
        assert!(Compound::new()
            .fuse_all(0.0, false)
            .expect("empty")
            .is_empty());

        let b1 = make_box(1.0, 1.0, 1.0);
        let b2 = make_box_at(1.0, 1.0, 1.0, (1.0, 0.0, 0.0));
        let single_comp = Compound::from_shapes([b1.clone()]).expect("single");
        let fused_single = single_comp.fuse_all(0.0, false).expect("single fuse");
        assert!((shape_volume(&fused_single) - 1.0).abs() < 1e-6);

        let pair = Compound::from_shapes([b1, b2]).expect("pair");
        let fused_glue = pair.fuse_all(0.0, true).expect("fuse glue");
        assert!((shape_volume(&fused_glue) - 2.0).abs() < 1e-5);
        assert!(brep_builder::shape_is_valid(fused_glue.as_occt()));

        let fused_fuzzy = pair.fuse_all(1e-6, false).expect("fuse fuzzy");
        assert!((shape_volume(&fused_fuzzy) - 2.0).abs() < 1e-5);
        assert!(brep_builder::shape_is_valid(fused_fuzzy.as_occt()));
    }

    #[test]
    fn pack_flatten_and_bounding_box_of_children() {
        let mut child_a = make_box(1.0, 1.0, 1.0);
        child_a.label = "a".into();
        let mut child_b = make_box_at(2.0, 2.0, 2.0, (4.0, 0.0, 0.0));
        child_b.label = "b".into();

        let sub = Compound::from_children([child_a, child_b])
            .expect("sub")
            .with_label("sub")
            .with_location(Location::from_position((10.0, 0.0, 0.0)))
            .expect("loc");

        let mut root = Compound::new()
            .with_label("root")
            .with_location(Location::from_position((0.0, 5.0, 0.0)))
            .expect("root loc");
        root.add_child(sub).expect("add sub");
        root.pack_children().expect("pack_children");

        let bb_children = root.bounding_box_of_children();
        assert!((bb_children.xmin - 10.0).abs() < 1e-5);
        assert!((bb_children.xmax - 16.0).abs() < 1e-5);
        assert!((bb_children.ymin - 5.0).abs() < 1e-5);
        assert!((bb_children.ymax - 7.0).abs() < 1e-5);

        let flat = root.flatten().expect("flatten");
        assert_eq!(flat.len(), 2);
        assert_eq!(flat.solids().len(), 2);
        assert!((flat.bounding_box().xmin - 10.0).abs() < 1e-5);
        assert!((flat.bounding_box().xmax - 16.0).abs() < 1e-5);
        assert!((flat.bounding_box().ymin - 5.0).abs() < 1e-5);
        assert!((flat.location().position.length()) < 1e-6);
    }

    #[test]
    fn tree_to_json_escapes_and_includes_metadata() {
        let steel = resolve_material("mild_steel").expect("mild_steel");
        let mut child = make_box(2.0, 3.0, 4.0);
        child.label = "part \"A\"\nline2".into();
        child.color = Some(Color::from_rgb(0.25, 0.5, 0.75));
        child.material = Some(steel);

        let root = Compound::from_children([child])
            .expect("root")
            .with_label("asm");
        let json = root.tree_to_json();
        assert!(json.contains("\"label\":\"asm\""));
        assert!(json.contains("\"shape_type\":\"Compound\""));
        assert!(json.contains("\"label\":\"part \\\"A\\\"\\nline2\""));
        assert!(json.contains("\"bounding_box\":{"));
        let vol_str = json
            .split("\"volume\":")
            .nth(1)
            .and_then(|rest| rest.split(',').next())
            .expect("volume field");
        let vol: f64 = vol_str.parse().expect("finite volume number");
        assert!((vol - 24.0).abs() < 1e-6);

        let pretty = root.tree_to_json_pretty();
        assert!(pretty.contains('\n'));
        assert!(pretty.contains("  \"label\": \"asm\""));
    }

    #[test]
    fn do_children_intersect_and_center() {
        let overlapping = Compound::from_children([
            make_box(1.0, 1.0, 1.0),
            make_box_at(1.0, 1.0, 1.0, (0.5, 0.0, 0.0)),
        ])
        .expect("overlapping");
        let (hit, pair, vol) = overlapping.do_children_intersect(1e-5).expect("check");
        assert!(hit);
        assert_eq!(pair, Some((0, 1)));
        assert!((vol - 0.5).abs() < 1e-5);

        let apart = Compound::from_children([
            make_box(1.0, 1.0, 1.0),
            make_box_at(1.0, 1.0, 1.0, (5.0, 0.0, 0.0)),
        ])
        .expect("apart");
        let (hit2, pair2, vol2) = apart.do_children_intersect(1e-5).expect("check2");
        assert!(!hit2);
        assert!(pair2.is_none());
        assert_eq!(vol2, 0.0);

        // Density-weighted center of mass (aluminum vs mild_steel).
        let mut light = make_box(10.0, 10.0, 10.0);
        light.material = Some(resolve_material("aluminum").expect("aluminum"));
        let mut heavy = make_box_at(10.0, 10.0, 10.0, (20.0, 0.0, 0.0));
        heavy.material = Some(resolve_material("mild_steel").expect("mild_steel"));
        let dl = light.material.as_ref().unwrap().material.density;
        let dh = heavy.material.as_ref().unwrap().material.density;
        let ratio = dh / (dl + dh);

        let asm = Compound::from_children([light, heavy]).expect("asm");
        let com = asm.center(CenterOf::Mass).expect("COM");
        // Both boxes span [0,10] and [20,30], so their centers are at x=5 and x=25.
        let expected_x = 5.0 * (1.0 - ratio) + 25.0 * ratio;
        assert!((com.x - expected_x).abs() < 1e-4);
        assert!(asm.center(CenterOf::Geometry).is_err());
    }
}
