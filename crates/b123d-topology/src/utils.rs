//! Topology utility functions and helpers for `b123d-topology`.
//!
//! Ports upstream `build123d/topology/utils.py` together with ergonomic Rust
//! helpers for downcasting, `TopExp` exploration, tolerance queries, `ShapeFix`
//! repair, orientation/identity comparisons, compound packing/unpacking, face
//! surface queries, extrusion, lofting, shell sewing, and edge differencing.

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{ShapeOrientation, ShapeType};
use b123d_core::geometry::{BoundBox, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_algo::ffi::BoolOpOptions;
use b123d_occt_sys::brep_algo::{self, AlgoResult};
use b123d_occt_sys::brep_builder;
use b123d_occt_sys::common::OcctShape;
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::fillet_offset::ffi::{self as fo_ffi, ThruSectionsOptions};
use b123d_occt_sys::geom;
use b123d_occt_sys::topo_ds;

use crate::shape_core::{
    compound_direct_children, extract_subshapes, extract_subshapes_avoiding,
    make_compound_from_shapes, pack_shapes_to_compound, unpack_compound, unwrap_compound,
    ShapeInput,
};
use crate::types::{AnyShape, Compound, Edge, Face, Shape, Shell, Solid, Vertex, Wire};

// ---------------------------------------------------------------------------
// Downcasting & shape-type helpers
// ---------------------------------------------------------------------------

/// Cast a generic [`Shape`] into its concrete [`AnyShape`] variant.
///
/// Mirrors upstream `downcast` / `Shape.cast`.
#[inline]
pub fn cast_shape(shape: Shape) -> Result<AnyShape> {
    AnyShape::from_shape(shape)
}

/// Downcast a [`Shape`] into a specific typed wrapper (`Vertex`, `Edge`,
/// `Wire`, `Face`, `Shell`, `Solid`, `Compound`, `Curve`, `Sketch`, or `Part`).
#[inline]
pub fn downcast_to<T>(shape: Shape) -> Result<T>
where
    T: TryFrom<Shape, Error = B123dError>,
{
    T::try_from(shape)
}

/// Downcast a [`Shape`] to [`Vertex`].
#[inline]
pub fn try_cast_vertex(shape: Shape) -> Result<Vertex> {
    Vertex::try_from(shape)
}

/// Downcast a [`Shape`] to [`Edge`].
#[inline]
pub fn try_cast_edge(shape: Shape) -> Result<Edge> {
    Edge::try_from(shape)
}

/// Downcast a [`Shape`] to [`Wire`].
#[inline]
pub fn try_cast_wire(shape: Shape) -> Result<Wire> {
    Wire::try_from(shape)
}

/// Downcast a [`Shape`] to [`Face`].
#[inline]
pub fn try_cast_face(shape: Shape) -> Result<Face> {
    Face::try_from(shape)
}

/// Downcast a [`Shape`] to [`Shell`].
#[inline]
pub fn try_cast_shell(shape: Shape) -> Result<Shell> {
    Shell::try_from(shape)
}

/// Downcast a [`Shape`] to [`Solid`].
#[inline]
pub fn try_cast_solid(shape: Shape) -> Result<Solid> {
    Solid::try_from(shape)
}

/// Downcast a [`Shape`] to [`Compound`].
#[inline]
pub fn try_cast_compound(shape: Shape) -> Result<Compound> {
    Compound::try_from(shape)
}

/// Return the OCCT [`ShapeType`] of `shape` (`ShapeType::Shape` if null).
#[inline]
pub fn shapetype(shape: &impl ShapeInput) -> ShapeType {
    shape.as_shape().shape_type()
}

/// Return the common [`ShapeType`] of a homogeneous `Compound`'s direct
/// children, or the shape's own [`ShapeType`] otherwise.
///
/// Mirrors upstream `unwrapped_shapetype`.
pub fn unwrapped_shapetype(shape: &impl ShapeInput) -> Result<ShapeType> {
    let s = shape.as_shape();
    if s.is_null() {
        return Ok(ShapeType::Shape);
    }
    if s.shape_type() != ShapeType::Compound {
        return Ok(s.shape_type());
    }
    let children = compound_direct_children(s)?;
    let Some(first) = children.first() else {
        return Ok(ShapeType::Compound);
    };
    let first_type = first.shape_type();
    if children.iter().all(|c| c.shape_type() == first_type) {
        Ok(first_type)
    } else {
        Ok(ShapeType::Compound)
    }
}

// ---------------------------------------------------------------------------
// TopExp exploration helpers
// ---------------------------------------------------------------------------

/// Explore all unique sub-shapes of `shape` matching `target_type`,
/// deduplicated by `IsSame` in OCCT discovery order.
#[inline]
pub fn explore(shape: &impl ShapeInput, target_type: ShapeType) -> Result<Vec<Shape>> {
    extract_subshapes(shape, target_type)
}

/// Explore all unique sub-shapes of `shape` matching `target_type` while
/// skipping sub-shapes nested inside `avoid_type`.
#[inline]
pub fn explore_avoiding(
    shape: &impl ShapeInput,
    target_type: ShapeType,
    avoid_type: ShapeType,
) -> Result<Vec<Shape>> {
    extract_subshapes_avoiding(shape, target_type, avoid_type)
}

/// Explore all unique [`Vertex`] sub-shapes of `shape`.
pub fn explore_vertices(shape: &impl ShapeInput) -> Result<Vec<Vertex>> {
    extract_subshapes(shape, ShapeType::Vertex)?
        .into_iter()
        .map(Vertex::try_from)
        .collect()
}

/// Explore all unique [`Edge`] sub-shapes of `shape`.
pub fn explore_edges(shape: &impl ShapeInput) -> Result<Vec<Edge>> {
    extract_subshapes(shape, ShapeType::Edge)?
        .into_iter()
        .map(Edge::try_from)
        .collect()
}

/// Explore all unique [`Wire`] sub-shapes of `shape`.
pub fn explore_wires(shape: &impl ShapeInput) -> Result<Vec<Wire>> {
    extract_subshapes(shape, ShapeType::Wire)?
        .into_iter()
        .map(Wire::try_from)
        .collect()
}

/// Explore all unique [`Face`] sub-shapes of `shape`.
pub fn explore_faces(shape: &impl ShapeInput) -> Result<Vec<Face>> {
    extract_subshapes(shape, ShapeType::Face)?
        .into_iter()
        .map(Face::try_from)
        .collect()
}

/// Explore all unique [`Shell`] sub-shapes of `shape`.
pub fn explore_shells(shape: &impl ShapeInput) -> Result<Vec<Shell>> {
    extract_subshapes(shape, ShapeType::Shell)?
        .into_iter()
        .map(Shell::try_from)
        .collect()
}

/// Explore all unique [`Solid`] sub-shapes of `shape`.
pub fn explore_solids(shape: &impl ShapeInput) -> Result<Vec<Solid>> {
    extract_subshapes(shape, ShapeType::Solid)?
        .into_iter()
        .map(Solid::try_from)
        .collect()
}

/// Find a shared [`Vertex`] (`IsSame`) between `edge1` and `edge2`, or `None`
/// if the two edges do not share a topological vertex.
///
/// Mirrors upstream `topo_explore_common_vertex`.
pub fn explore_common_vertex(edge1: &Edge, edge2: &Edge) -> Result<Option<Vertex>> {
    if edge1.is_null() || edge2.is_null() {
        return Ok(None);
    }
    let v1s = extract_subshapes(edge1, ShapeType::Vertex)?;
    let v2s = extract_subshapes(edge2, ShapeType::Vertex)?;
    for v1 in v1s {
        if v2s.iter().any(|v2| v1.is_same(v2)) {
            return Ok(Some(Vertex::try_from(v1)?));
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// Tolerance queries
// ---------------------------------------------------------------------------

/// Return the geometric tolerance of a `Vertex`, `Edge`, or `Face` directly
/// via `BRep_Tool::Tolerance`, or the maximum tolerance across sub-shapes for
/// higher-level shapes via `ShapeAnalysis_ShapeTolerance`.
pub fn shape_tolerance(shape: &impl ShapeInput) -> Result<f64> {
    let s = shape.as_shape();
    if s.is_null() {
        return Err(B123dError::NullShape);
    }
    match s.shape_type() {
        ShapeType::Vertex => topo_ds::vertex_tolerance(s.as_occt()).map_err(B123dError::occt),
        ShapeType::Edge => topo_ds::edge_tolerance(s.as_occt()).map_err(B123dError::occt),
        ShapeType::Face => topo_ds::face_tolerance(s.as_occt()).map_err(B123dError::occt),
        _ => max_tolerance(s, ShapeType::Shape),
    }
}

/// Return the maximum geometric tolerance across sub-shapes of `shape`
/// matching `target_type` (`ShapeType::Shape` inspects all supported types).
///
/// Uses OCCT `ShapeAnalysis_ShapeTolerance::Tolerance(shape, 1, target_type)`.
pub fn max_tolerance(shape: &impl ShapeInput, target_type: ShapeType) -> Result<f64> {
    let s = shape.as_shape();
    if s.is_null() {
        return Err(B123dError::NullShape);
    }
    fo_ffi::shape_analysis_tolerance(s.as_occt(), 1, target_type.to_occt_int())
        .map_err(B123dError::occt)
}

/// Return the average geometric tolerance across sub-shapes of `shape`
/// matching `target_type` (`ShapeType::Shape` inspects all supported types).
///
/// Uses OCCT `ShapeAnalysis_ShapeTolerance::Tolerance(shape, 0, target_type)`.
pub fn avg_tolerance(shape: &impl ShapeInput, target_type: ShapeType) -> Result<f64> {
    let s = shape.as_shape();
    if s.is_null() {
        return Err(B123dError::NullShape);
    }
    fo_ffi::shape_analysis_tolerance(s.as_occt(), 0, target_type.to_occt_int())
        .map_err(B123dError::occt)
}

/// Return the minimum geometric tolerance across sub-shapes of `shape`
/// matching `target_type` (`ShapeType::Shape` inspects all supported types).
///
/// Uses OCCT `ShapeAnalysis_ShapeTolerance::Tolerance(shape, -1, target_type)`.
pub fn min_tolerance(shape: &impl ShapeInput, target_type: ShapeType) -> Result<f64> {
    let s = shape.as_shape();
    if s.is_null() {
        return Err(B123dError::NullShape);
    }
    fo_ffi::shape_analysis_tolerance(s.as_occt(), -1, target_type.to_occt_int())
        .map_err(B123dError::occt)
}

/// Return sub-shapes of `shape` matching `target_type` whose tolerance exceeds
/// `value`, via `ShapeAnalysis_ShapeTolerance::OverTolerance`.
pub fn over_tolerance_subshapes(
    shape: &impl ShapeInput,
    value: f64,
    target_type: ShapeType,
) -> Result<Vec<Shape>> {
    let s = shape.as_shape();
    if s.is_null() {
        return Err(B123dError::NullShape);
    }
    let raw = fo_ffi::shape_analysis_over_tolerance(s.as_occt(), value, target_type.to_occt_int())
        .map_err(B123dError::occt)?;
    let compound = Shape::from_raw(raw);
    unpack_compound(&compound)
}

// ---------------------------------------------------------------------------
// ShapeFix & validation helpers
// ---------------------------------------------------------------------------

/// Validate `shape` via `BRepCheck_Analyzer`.
#[inline]
pub fn is_valid(shape: &impl ShapeInput) -> bool {
    shape.as_shape().is_valid()
}

/// Run `ShapeFix_Shape` with explicit precision and tolerance bounds
/// (pass `<= 0.0` to retain OCCT defaults).
pub fn fix_shape(
    shape: &impl ShapeInput,
    precision: f64,
    min_tol: f64,
    max_tol: f64,
) -> Result<Shape> {
    shape
        .as_shape()
        .fix_with_tolerance(precision, min_tol, max_tol)
}

/// Run `ShapeFix_Wire` on `wire`, optionally constrained to `face`.
///
/// Pass `precision <= 0.0` to keep OCCT defaults.
pub fn fix_wire(
    wire: &Wire,
    face: Option<&Face>,
    precision: f64,
    closed_wire_mode: bool,
) -> Result<Wire> {
    if wire.is_null() {
        return Err(B123dError::NullShape);
    }
    let null_face = Shape::null();
    let face_occt = match face {
        Some(f) if !f.is_null() => f.as_occt(),
        _ => null_face.as_occt(),
    };
    let raw = fo_ffi::shape_fix_wire(wire.as_occt(), face_occt, precision, closed_wire_mode)
        .map_err(B123dError::occt)?;
    let mut out = Shape::from_raw(raw);
    out.with_meta_from(wire);
    Wire::try_from(out)
}

/// Run `ShapeFix_Face` on `face`.
///
/// Pass `precision <= 0.0` to keep OCCT defaults.
pub fn fix_face(
    face: &Face,
    precision: f64,
    fix_orientation: bool,
    fix_small_area_wire: bool,
) -> Result<Face> {
    if face.is_null() {
        return Err(B123dError::NullShape);
    }
    let raw = fo_ffi::shape_fix_face(
        face.as_occt(),
        precision,
        fix_orientation,
        fix_small_area_wire,
    )
    .map_err(B123dError::occt)?;
    let mut out = Shape::from_raw(raw);
    out.with_meta_from(face);
    Face::try_from(out)
}

/// Build missing 3D curves on edges of `shape` via `BRepLib::BuildCurves3d`.
pub fn build_curves_3d(shape: &impl ShapeInput) -> Result<bool> {
    let s = shape.as_shape();
    if s.is_null() {
        return Err(B123dError::NullShape);
    }
    brep_builder::brep_lib_build_curves_3d(s.as_occt()).map_err(B123dError::occt)
}

/// Encode edge continuity regularity on `shape` via `BRepLib::EncodeRegularity`.
///
/// Pass `tol_angle <= 0.0` to use OCCT's default (`1e-10` rad).
pub fn encode_regularity(shape: &impl ShapeInput, tol_angle: f64) -> Result<()> {
    let s = shape.as_shape();
    if s.is_null() {
        return Err(B123dError::NullShape);
    }
    brep_builder::brep_lib_encode_regularity(s.as_occt(), tol_angle).map_err(B123dError::occt)
}

// ---------------------------------------------------------------------------
// Orientation & equality helpers
// ---------------------------------------------------------------------------

/// Return the [`ShapeOrientation`] of `shape`.
#[inline]
pub fn orientation(shape: &impl ShapeInput) -> ShapeOrientation {
    shape.as_shape().shape_orientation()
}

/// Return a shallow copy of `shape` with reversed [`ShapeOrientation`],
/// preserving metadata.
pub fn reversed(shape: &impl ShapeInput) -> Shape {
    let s = shape.as_shape();
    if s.is_null() {
        return Shape::null();
    }
    let mut out = Shape::from_raw(topo_ds::shape_reversed(s.as_occt()));
    out.with_meta_from(s);
    out
}

/// Topological `IsSame` comparison (same `TShape` and `Location`, ignoring
/// `Orientation`).
#[inline]
pub fn is_same(a: &impl ShapeInput, b: &impl ShapeInput) -> bool {
    a.as_shape().is_same(b.as_shape())
}

/// Topological `IsEqual` comparison (same `TShape`, `Location`, and
/// `Orientation`).
#[inline]
pub fn is_equal(a: &impl ShapeInput, b: &impl ShapeInput) -> bool {
    a.as_shape().is_equal(b.as_shape())
}

/// Topological `IsPartner` comparison (same `TShape`, ignoring `Location` and
/// `Orientation`).
#[inline]
pub fn is_partner(a: &impl ShapeInput, b: &impl ShapeInput) -> bool {
    a.as_shape().is_partner(b.as_shape())
}

/// OCCT 8.0 shape hash code (`std::hash<TopoDS_Shape>`).
#[inline]
pub fn hash_code(shape: &impl ShapeInput) -> u64 {
    shape.as_shape().hash_code()
}

/// Return shapes present in `shapes_one` that are not `IsSame` to any shape in
/// `shapes_two`, preserving order.
///
/// Mirrors upstream `delta`.
pub fn delta<I1, I2, S1, S2>(shapes_one: I1, shapes_two: I2) -> Vec<Shape>
where
    I1: IntoIterator<Item = S1>,
    I2: IntoIterator<Item = S2>,
    S1: ShapeInput,
    S2: ShapeInput,
{
    let two: Vec<Shape> = shapes_two
        .into_iter()
        .map(|s| s.as_shape().clone())
        .collect();
    shapes_one
        .into_iter()
        .map(|s| s.as_shape().clone())
        .filter(|s| !two.iter().any(|other| s.is_same(other)))
        .collect()
}

// ---------------------------------------------------------------------------
// Compound pack / unpack wrappers
// ---------------------------------------------------------------------------

/// Pack non-empty shapes into a typed [`Compound`].
pub fn pack_compound<I, S>(shapes: I) -> Result<Compound>
where
    I: IntoIterator<Item = S>,
    S: ShapeInput,
{
    let shape = make_compound_from_shapes(shapes)?;
    Compound::try_from(shape)
}

/// Pack non-empty shapes into a raw `UniquePtr<OcctShape>` `TopoDS_Compound`.
#[inline]
pub fn pack_shapes_raw<I, S>(shapes: I) -> Result<UniquePtr<OcctShape>>
where
    I: IntoIterator<Item = S>,
    S: ShapeInput,
{
    pack_shapes_to_compound(shapes)
}

/// Recursively flatten nested `TopoDS_Compound` containers into non-compound
/// shapes in insertion order.
#[inline]
pub fn unpack_shapes(shape: &impl ShapeInput) -> Result<Vec<Shape>> {
    unpack_compound(shape)
}

/// Return the immediate (non-recursive) children of `shape`.
#[inline]
pub fn direct_children(shape: &impl ShapeInput) -> Result<Vec<Shape>> {
    compound_direct_children(shape)
}

/// Recursively strip redundant single-child `TopoDS_Compound` wrappers.
#[inline]
pub fn unwrap_single(shape: Shape) -> Result<Shape> {
    unwrap_compound(shape)
}

// ---------------------------------------------------------------------------
// Geometric & mass-property utilities
// ---------------------------------------------------------------------------

/// Convert polar coordinates `(length, angle_deg)` into Cartesian `(x, y)`.
///
/// Mirrors upstream `polar`.
#[inline]
pub fn polar(length: f64, angle_deg: f64) -> (f64, f64) {
    let (sin_a, cos_a) = angle_deg.to_radians().sin_cos();
    (length * cos_a, length * sin_a)
}

/// Determine whether two floating-point values are close using explicit
/// relative and absolute tolerances (matching Python `math.isclose`).
#[inline]
pub fn isclose_b(x: f64, y: f64, rel_tol: f64, abs_tol: f64) -> bool {
    if x == y {
        return true;
    }
    if x.is_nan() || y.is_nan() || x.is_infinite() || y.is_infinite() {
        return false;
    }
    let diff = (x - y).abs();
    diff <= (rel_tol * x.abs().max(y.abs())).max(abs_tol)
}

/// Determine whether two floating-point values are close using upstream
/// `isclose_b` defaults (`rel_tol = 1e-9`, `abs_tol = 1e-14`).
#[inline]
pub fn isclose_default(x: f64, y: f64) -> bool {
    isclose_b(x, y, 1e-9, 1e-14)
}

/// Compute the axis-aligned [`BoundBox`] of `shape`.
pub fn shape_bounding_box(
    shape: &impl ShapeInput,
    optimal: bool,
    tolerance: f64,
) -> Result<BoundBox> {
    let s = shape.as_shape();
    if s.is_empty() {
        return Ok(BoundBox::empty());
    }
    let data =
        topo_ds::shape_bounding_box(s.as_occt(), optimal, tolerance).map_err(B123dError::occt)?;
    Ok(BoundBox::from_bbox_data(data))
}

/// Return the maximum bounding-box diagonal spanning `shapes`.
///
/// Mirrors upstream `find_max_dimension`.
pub fn find_max_dimension<I, S>(shapes: I) -> Result<f64>
where
    I: IntoIterator<Item = S>,
    S: ShapeInput,
{
    let composite = make_compound_from_shapes(shapes)?;
    if composite.is_empty() {
        return Ok(0.0);
    }
    let bbox = shape_bounding_box(&composite, true, TOLERANCE)?;
    Ok(bbox.diagonal())
}

/// Return the 3D coordinates of `vertex`.
pub fn vertex_coords(vertex: &Vertex) -> Result<[f64; 3]> {
    if vertex.is_null() {
        return Err(B123dError::NullShape);
    }
    topo_ds::vertex_point(vertex.as_occt()).map_err(B123dError::occt)
}

/// Return the arc length of `edge`.
pub fn edge_length(edge: &Edge) -> Result<f64> {
    if edge.is_null() {
        return Err(B123dError::NullShape);
    }
    let props = topo_ds::shape_linear_props(edge.as_occt()).map_err(B123dError::occt)?;
    Ok(props.mass)
}

/// Return the surface area of `face`.
pub fn face_area(face: &Face) -> Result<f64> {
    if face.is_null() {
        return Err(B123dError::NullShape);
    }
    let props = topo_ds::shape_surface_props(face.as_occt()).map_err(B123dError::occt)?;
    Ok(props.mass)
}

/// Return the volume of `solid`.
pub fn solid_volume(solid: &Solid) -> Result<f64> {
    if solid.is_null() {
        return Err(B123dError::NullShape);
    }
    let props = topo_ds::shape_volume_props(solid.as_occt()).map_err(B123dError::occt)?;
    Ok(props.mass)
}

/// Compute trimmed UV bounds `[u_min, u_max, v_min, v_max]` for `face` by
/// inspecting edge `BoundUV` endpoints and curve samples projected onto `surf`.
///
/// Falls back to `geom_surface_bounds` when the face has no edges and the
/// underlying surface bounds are finite.
fn face_uv_bounds(face: &Face, surf: &b123d_occt_sys::common::OcctGeomSurface) -> Result<[f64; 4]> {
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;

    let mut include_uv = |u: f64, v: f64| {
        if u.is_finite() && v.is_finite() {
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
        }
    };

    for edge in extract_subshapes(face, ShapeType::Edge)? {
        let buv = fo_ffi::shape_analysis_edge_bound_uv(edge.as_occt(), face.as_occt());
        if buv.valid {
            include_uv(buv.first_u, buv.first_v);
            include_uv(buv.last_u, buv.last_v);
        }
        if let (Ok(curve), Ok([t0, t1])) = (
            geom::edge_geom_curve(edge.as_occt()),
            geom::edge_curve_bounds(edge.as_occt()),
        ) {
            for frac in [0.0, 0.25, 0.5, 0.75, 1.0] {
                let t = t0 + frac * (t1 - t0);
                if let Ok(pt) = geom::geom_curve_value(&curve, t) {
                    if let Ok(proj) = geom::geom_project_point_on_surface(surf, pt) {
                        if proj.found {
                            include_uv(proj.u, proj.v);
                        }
                    }
                }
            }
        }
    }

    if u_min.is_finite() && u_max.is_finite() && v_min.is_finite() && v_max.is_finite() {
        return Ok([u_min, u_max, v_min, v_max]);
    }
    let bounds = geom::geom_surface_bounds(surf).map_err(B123dError::occt)?;
    if bounds.iter().all(|b| b.is_finite() && b.abs() < 1e50) {
        return Ok(bounds);
    }
    Err(B123dError::invalid_geometry(
        "could not determine finite UV bounds for face",
    ))
}

/// Evaluate a point on `face` at normalized parameters `(u_norm, v_norm)` in
/// `[0, 1] × [0, 1]`.
///
/// Mirrors upstream `_topods_face_position`.
pub fn topods_face_position(face: &Face, u_norm: f64, v_norm: f64) -> Result<Vector> {
    if face.is_null() {
        return Err(B123dError::NullShape);
    }
    let surf = geom::face_geom_surface(face.as_occt()).map_err(B123dError::occt)?;
    let [u_min, u_max, v_min, v_max] = face_uv_bounds(face, &surf)?;
    let u = u_min + u_norm * (u_max - u_min);
    let v = v_min + v_norm * (v_max - v_min);
    let p = geom::geom_surface_value(&surf, u, v).map_err(B123dError::occt)?;
    Ok(Vector::from(p))
}

/// Evaluate the unit normal of `face` at normalized parameters
/// `(u_norm, v_norm)` in `[0, 1] × [0, 1]`, accounting for face orientation.
///
/// Mirrors upstream `_topods_face_normal`.
pub fn topods_face_normal(face: &Face, u_norm: f64, v_norm: f64) -> Result<Vector> {
    if face.is_null() {
        return Err(B123dError::NullShape);
    }
    let surf = geom::face_geom_surface(face.as_occt()).map_err(B123dError::occt)?;
    let [u_min, u_max, v_min, v_max] = face_uv_bounds(face, &surf)?;
    let u = u_min + u_norm * (u_max - u_min);
    let v = v_min + v_norm * (v_max - v_min);
    let mut n = Vector::from(geom::geom_surface_normal(&surf, u, v).map_err(B123dError::occt)?);
    if face.shape_orientation() == ShapeOrientation::Reversed {
        n = -n;
    }
    n.try_normalized()
}

/// Return the area centroid (center of mass) of `face`.
///
/// Mirrors upstream `_topods_face_center`.
pub fn topods_face_center(face: &Face) -> Result<Vector> {
    if face.is_null() {
        return Err(B123dError::NullShape);
    }
    let props = topo_ds::shape_surface_props(face.as_occt()).map_err(B123dError::occt)?;
    Ok(Vector::from(props.center_of_mass))
}

// ---------------------------------------------------------------------------
// Shape construction helpers (mirrors utils.py)
// ---------------------------------------------------------------------------

/// Build a connected [`Shell`] from `faces` by sewing them within `tolerance`.
///
/// Mirrors upstream `_make_topods_shell`.
pub fn make_shell_from_faces(faces: &[Face], tolerance: f64) -> Result<Shell> {
    if faces.is_empty() {
        return Err(B123dError::invalid_argument(
            "a shell needs at least one face",
        ));
    }
    let comp = pack_shapes_to_compound(faces)?;
    let raw = brep_builder::sew_shapes(&comp, tolerance).map_err(B123dError::occt)?;
    let sewn = unwrap_compound(Shape::from_raw(raw))?;
    match sewn.shape_type() {
        ShapeType::Shell => Shell::try_from(sewn),
        ShapeType::Face => {
            // Single-face sewing can leave the face un-wrapped; verify it is valid.
            Err(B123dError::topology_mismatch(
                "Shell",
                format!("sew_shapes returned {} (single face)", sewn.shape_type()),
            ))
        }
        other => Err(B123dError::invalid_geometry(format!(
            "the faces do not sew into one connected shell (got {other})"
        ))),
    }
}

/// Linearly extrude a `Vertex`, `Edge`, `Wire`, `Face`, or `Shell` along
/// `direction`.
///
/// Mirrors upstream `_extrude_topods_shape`.
pub fn extrude_shape(shape: &impl ShapeInput, direction: impl VectorLike) -> Result<Shape> {
    let s = shape.as_shape();
    if s.is_null() {
        return Err(B123dError::NullShape);
    }
    let st = s.shape_type();
    if !matches!(
        st,
        ShapeType::Vertex | ShapeType::Edge | ShapeType::Wire | ShapeType::Face | ShapeType::Shell
    ) {
        return Err(B123dError::invalid_argument(format!(
            "extrude not supported for {st}"
        )));
    }
    let dir = direction.to_vector();
    let raw = brep_builder::make_prism(s.as_occt(), &dir.to_array(), true)
        .map_err(|e| B123dError::sweep_failure(e.to_string()))?;
    let extrusion = unwrap_compound(Shape::from_raw(raw))?;
    if extrusion.shape_type() == ShapeType::CompSolid {
        let solids = extract_subshapes(&extrusion, ShapeType::Solid)?;
        return make_compound_from_shapes(&solids);
    }
    Ok(extrusion)
}

/// Create a lofted `Solid` (`filled = true`) or `Shell` (`filled = false`)
/// from section `Wire`s and optional start/end `Vertex` shapes.
///
/// Mirrors upstream `_make_loft`.
pub fn make_loft(sections: &[Shape], filled: bool, ruled: bool) -> Result<Shape> {
    if sections.len() < 2 {
        return Err(B123dError::invalid_argument(
            "more than one section is required for a loft",
        ));
    }
    let vertex_positions: Vec<usize> = sections
        .iter()
        .enumerate()
        .filter(|(_, s)| s.shape_type() == ShapeType::Vertex)
        .map(|(i, _)| i)
        .collect();

    if vertex_positions.len() > 2 {
        return Err(B123dError::invalid_argument(
            "only two vertices are allowed in a loft",
        ));
    }
    if vertex_positions.len() == 1
        && vertex_positions[0] != 0
        && vertex_positions[0] != sections.len() - 1
    {
        return Err(B123dError::invalid_argument(
            "a loft vertex must be at the beginning or end of the section list",
        ));
    }
    if vertex_positions.len() == 2 {
        if sections.len() == 2 {
            return Err(B123dError::invalid_argument(
                "cannot loft between only two vertices; add at least one wire",
            ));
        }
        if vertex_positions[0] != 0 || vertex_positions[1] != sections.len() - 1 {
            return Err(B123dError::invalid_argument(
                "loft vertices must be at the beginning and end of the section list",
            ));
        }
    }
    for s in sections {
        let st = s.shape_type();
        if st != ShapeType::Wire && st != ShapeType::Vertex {
            return Err(B123dError::topology_mismatch(
                "Wire or Vertex",
                st.to_string(),
            ));
        }
    }

    let comp = pack_shapes_to_compound(sections)?;
    let opts = ThruSectionsOptions {
        is_solid: filled,
        ruled,
        ..Default::default()
    };
    let raw = fo_ffi::make_thru_sections(&comp, &opts)
        .map_err(|e| B123dError::sweep_failure(e.to_string()))?;
    let algo = AlgoResult::from_raw(raw);
    let shape = Shape::from_raw_checked(algo.shape)?;
    unwrap_compound(shape)
}

/// Compute the signed area of a closed planar `wire` projected onto the local
/// `(x_dir, y_dir)` plane using Green's theorem (`½ ∑ (x₀ y₁ − x₁ y₀)`).
///
/// Because each directed edge contributes its own line integral, edges do not
/// need to be pre-ordered; edge orientation (`Reversed`) is honored.
fn wire_signed_area_in_plane(wire: &Wire, x_dir: Vector, y_dir: Vector) -> Result<f64> {
    let mut twice_area = 0.0;
    for edge in extract_subshapes(wire, ShapeType::Edge)? {
        let Ok(curve) = geom::edge_geom_curve(edge.as_occt()) else {
            continue;
        };
        let Ok([t0, t1]) = geom::edge_curve_bounds(edge.as_occt()) else {
            continue;
        };
        let reversed_edge = edge.shape_orientation() == ShapeOrientation::Reversed;
        let (a, b) = if reversed_edge { (t1, t0) } else { (t0, t1) };
        let steps = 16usize;
        let mut prev = Vector::from(geom::geom_curve_value(&curve, a).map_err(B123dError::occt)?);
        let (mut px, mut py) = (prev.dot(x_dir), prev.dot(y_dir));
        for i in 1..=steps {
            let frac = (i as f64) / (steps as f64);
            let t = a + frac * (b - a);
            prev = Vector::from(geom::geom_curve_value(&curve, t).map_err(B123dError::occt)?);
            let (qx, qy) = (prev.dot(x_dir), prev.dot(y_dir));
            twice_area += px * qy - qx * py;
            px = qx;
            py = qy;
        }
    }
    Ok(0.5 * twice_area)
}

/// Build a planar [`Face`] from an outer [`Wire`] and optional inner hole
/// [`Wire`]s, orienting hole wires opposite to the outer wire and repairing
/// with `ShapeFix_Face`.
///
/// Mirrors upstream `_make_topods_face_from_wires`.
pub fn make_face_from_wires(outer_wire: &Wire, inner_wires: &[Wire]) -> Result<Face> {
    if outer_wire.is_null() {
        return Err(B123dError::NullShape);
    }
    let fixed_outer = fix_wire(outer_wire, None, 0.0, !inner_wires.is_empty())?;
    let raw = if inner_wires.is_empty() {
        brep_builder::make_face_from_wire(fixed_outer.as_occt(), true)
            .map_err(|e| B123dError::invalid_geometry(format!("cannot build face: {e}")))?
    } else {
        // Build outer face first to determine its plane basis and winding sign.
        let outer_face_raw = brep_builder::make_face_from_wire(fixed_outer.as_occt(), true)
            .map_err(|e| B123dError::invalid_geometry(format!("cannot build face: {e}")))?;
        let outer_face = Face::from_raw_checked(outer_face_raw)?;
        let n = topods_face_normal(&outer_face, 0.5, 0.5)?;
        let ref_axis = if n.x.abs() < 0.9 {
            Vector::X
        } else {
            Vector::Y
        };
        let x_dir = ref_axis.cross(n).try_normalized()?;
        let y_dir = n.cross(x_dir).try_normalized()?;
        let outer_sign = wire_signed_area_in_plane(&fixed_outer, x_dir, y_dir)?;

        let mut oriented_inners = Vec::with_capacity(inner_wires.len());
        for inner in inner_wires {
            let fixed = fix_wire(inner, None, 0.0, true)?;
            let inner_area = wire_signed_area_in_plane(&fixed, x_dir, y_dir)?;
            let oriented = if outer_sign != 0.0 && inner_area * outer_sign > 0.0 {
                Wire::try_from(reversed(&fixed))?
            } else {
                fixed
            };
            oriented_inners.push(oriented);
        }
        let holes_comp = pack_shapes_to_compound(&oriented_inners)?;
        brep_builder::make_face_with_holes(fixed_outer.as_occt(), &holes_comp)
            .map_err(|e| B123dError::invalid_geometry(format!("cannot build face: {e}")))?
    };
    let face = Face::from_raw_checked(raw)?;
    fix_face(&face, 0.0, true, false)
}

/// Given original shapes and a combined shape produced from them, return the
/// edges in `combined` that are not part of any original shape (computed via
/// `BRepAlgoAPI_Cut` on the edge collections).
///
/// Mirrors upstream `new_edges`.
pub fn new_edges<I, S>(originals: I, combined: &impl ShapeInput) -> Result<Vec<Edge>>
where
    I: IntoIterator<Item = S>,
    S: ShapeInput,
{
    let comb_shape = combined.as_shape();
    if comb_shape.is_empty() {
        return Ok(Vec::new());
    }
    let combined_edges = extract_subshapes(comb_shape, ShapeType::Edge)?;
    if combined_edges.is_empty() {
        return Ok(Vec::new());
    }
    let mut orig_edges = Vec::new();
    for obj in originals {
        orig_edges.extend(extract_subshapes(obj.as_shape(), ShapeType::Edge)?);
    }
    if orig_edges.is_empty() {
        return combined_edges
            .into_iter()
            .map(|mut e| {
                e.set_extracted_from(comb_shape);
                Edge::try_from(e)
            })
            .collect();
    }

    let combined_comp = pack_shapes_to_compound(&combined_edges)?;
    let orig_comp = pack_shapes_to_compound(&orig_edges)?;
    let opts = BoolOpOptions {
        fuzzy_value: 0.0,
        parallel: true,
        non_destructive: true,
        glue_mode: brep_algo::glue_mode::OFF,
        simplify_result: false,
        fill_history: false,
        check_inverted: false,
    };
    let raw = brep_algo::ffi::brep_cut(&combined_comp, &orig_comp, &opts)
        .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
    let algo = AlgoResult::from_raw(raw);
    if algo.shape.is_null() {
        return Ok(Vec::new());
    }
    let diff = Shape::from_raw(algo.shape);
    extract_subshapes(&diff, ShapeType::Edge)?
        .into_iter()
        .map(|mut e| {
            e.set_extracted_from(comb_shape);
            Edge::try_from(e)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::geometry::Location;

    fn make_box_solid(dx: f64, dy: f64, dz: f64) -> Solid {
        Solid::from_raw_checked(brep_builder::make_box(dx, dy, dz).unwrap()).unwrap()
    }

    fn make_rect_wire(w: f64, h: f64, z: f64) -> Wire {
        let pts = [
            0.0, 0.0, z, //
            w, 0.0, z, //
            w, h, z, //
            0.0, h, z,
        ];
        Wire::from_raw_checked(brep_builder::make_polygon(&pts, true).unwrap()).unwrap()
    }

    #[test]
    fn downcasting_and_shapetype() {
        let b = make_box_solid(10.0, 10.0, 10.0);
        assert_eq!(shapetype(&b), ShapeType::Solid);
        let s: Shape = b.clone().into();
        let any = cast_shape(s.clone()).unwrap();
        assert!(matches!(any, AnyShape::Solid(_)));
        assert!(try_cast_solid(s.clone()).is_ok());
        assert!(try_cast_face(s).is_err());

        let faces = explore_faces(&b).unwrap();
        assert_eq!(faces.len(), 6);
        let comp = pack_compound(&faces).unwrap();
        assert_eq!(shapetype(&comp), ShapeType::Compound);
        assert_eq!(unwrapped_shapetype(&comp).unwrap(), ShapeType::Face);

        let mixed = pack_compound([b.as_shape(), faces[0].as_shape()]).unwrap();
        assert_eq!(unwrapped_shapetype(&mixed).unwrap(), ShapeType::Compound);
    }

    #[test]
    fn exploration_and_common_vertex() {
        let b = make_box_solid(10.0, 10.0, 10.0);
        assert_eq!(explore_vertices(&b).unwrap().len(), 8);
        assert_eq!(explore_edges(&b).unwrap().len(), 12);
        assert_eq!(explore_wires(&b).unwrap().len(), 6);
        assert_eq!(explore_faces(&b).unwrap().len(), 6);
        assert_eq!(explore_shells(&b).unwrap().len(), 1);
        assert_eq!(explore_solids(&b).unwrap().len(), 1);

        let e1 = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[0.0, 0.0, 0.0], &[1.0, 0.0, 0.0]).unwrap(),
        )
        .unwrap();
        let e2 = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[2.0, 0.0, 0.0], &[3.0, 0.0, 0.0]).unwrap(),
        )
        .unwrap();
        assert!(explore_common_vertex(&e1, &e2).unwrap().is_none());

        let edges = explore_edges(&b).unwrap();
        let shared_count = edges[1..]
            .iter()
            .filter(|e| explore_common_vertex(&edges[0], e).unwrap().is_some())
            .count();
        assert_eq!(shared_count, 4);
    }

    #[test]
    fn tolerances_and_shape_fix() {
        let b = make_box_solid(10.0, 10.0, 10.0);
        assert!(is_valid(&b));
        let max_t = max_tolerance(&b, ShapeType::Shape).unwrap();
        let avg_t = avg_tolerance(&b, ShapeType::Shape).unwrap();
        let min_t = min_tolerance(&b, ShapeType::Shape).unwrap();
        assert!(max_t >= avg_t && avg_t >= min_t);
        assert!(shape_tolerance(&b).unwrap() >= 0.0);
        assert!(shape_tolerance(&explore_vertices(&b).unwrap()[0]).unwrap() >= 0.0);
        assert!(shape_tolerance(&explore_edges(&b).unwrap()[0]).unwrap() >= 0.0);
        assert!(shape_tolerance(&explore_faces(&b).unwrap()[0]).unwrap() >= 0.0);

        let over = over_tolerance_subshapes(&b, 1.0, ShapeType::Shape).unwrap();
        assert!(over.is_empty());

        let fixed = fix_shape(&b, 0.0, 0.0, 0.0).unwrap();
        assert!(is_valid(&fixed));
        assert!(build_curves_3d(&b).unwrap());
        encode_regularity(&b, 0.0).unwrap();
    }

    #[test]
    fn orientation_identity_and_delta() {
        let b = make_box_solid(5.0, 5.0, 5.0);
        let rev = reversed(&b);
        assert_eq!(orientation(&b), ShapeOrientation::Forward);
        assert_eq!(orientation(&rev), ShapeOrientation::Reversed);
        assert!(is_same(&b, &rev));
        assert!(is_partner(&b, &rev));
        assert!(!is_equal(&b, &rev));
        assert_eq!(hash_code(&b), hash_code(&rev));

        let loc = Location::from_position((10.0, 0.0, 0.0));
        let mat = loc.to_trsf4x4();
        let moved = Shape::from_raw(topo_ds::shape_located(b.as_occt(), &mat.m).unwrap());
        assert!(is_partner(&b, &moved));
        assert!(!is_same(&b, &moved));

        let faces = explore_faces(&b).unwrap();
        let diff = delta(&faces, &faces[..4]);
        assert_eq!(diff.len(), 2);
        assert!(is_same(&diff[0], &faces[4]));
        assert!(is_same(&diff[1], &faces[5]));
    }

    #[test]
    fn compound_pack_unpack_and_unwrap() {
        let b1 = make_box_solid(1.0, 1.0, 1.0);
        let b2 = make_box_solid(2.0, 2.0, 2.0);
        let single_comp = pack_compound([&b1]).unwrap();
        assert_eq!(direct_children(&single_comp).unwrap().len(), 1);
        let unwrapped = unwrap_single(single_comp.into_shape()).unwrap();
        assert_eq!(unwrapped.shape_type(), ShapeType::Solid);

        let inner = pack_compound([&b1, &b2]).unwrap();
        let outer = pack_compound([&inner]).unwrap();
        let flat = unpack_shapes(&outer).unwrap();
        assert_eq!(flat.len(), 2);
    }

    #[test]
    fn math_bbox_and_face_queries() {
        let (x, y) = polar(2.0, 60.0);
        assert!(isclose_default(x, 1.0));
        assert!(isclose_default(y, 3.0_f64.sqrt()));
        assert!(!isclose_b(1.0, 1.1, 1e-3, 1e-6));

        let b = make_box_solid(3.0, 4.0, 12.0);
        assert!((find_max_dimension([&b]).unwrap() - 13.0).abs() < 1e-5);
        assert!((solid_volume(&b).unwrap() - 144.0).abs() < 1e-5);

        let w = make_rect_wire(4.0, 6.0, 0.0);
        let f = make_face_from_wires(&w, &[]).unwrap();
        assert!((face_area(&f).unwrap() - 24.0).abs() < 1e-5);
        let c = topods_face_center(&f).unwrap();
        assert!(c.approx_eq(Vector::new(2.0, 3.0, 0.0), 1e-5));
        let mid = topods_face_position(&f, 0.5, 0.5).unwrap();
        assert!(mid.approx_eq(Vector::new(2.0, 3.0, 0.0), 1e-5));
        let n = topods_face_normal(&f, 0.5, 0.5).unwrap();
        assert!((n.z.abs() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn extrude_loft_and_face_with_hole() {
        let outer = make_rect_wire(10.0, 10.0, 0.0);
        let inner = make_rect_wire(4.0, 4.0, 0.0);
        let moved_inner = Wire::from_raw_checked(
            topo_ds::shape_located(
                inner.as_occt(),
                &Location::from_position((3.0, 3.0, 0.0)).to_trsf4x4().m,
            )
            .unwrap(),
        )
        .unwrap();
        let face = make_face_from_wires(&outer, &[moved_inner]).unwrap();
        assert!((face_area(&face).unwrap() - 84.0).abs() < 1e-4);

        let solid = Solid::try_from(extrude_shape(&face, (0.0, 0.0, 5.0)).unwrap()).unwrap();
        assert!((solid_volume(&solid).unwrap() - 420.0).abs() < 1e-3);

        let w0 = make_rect_wire(4.0, 4.0, 0.0);
        let w1 = make_rect_wire(2.0, 2.0, 5.0);
        let lofted = make_loft(&[w0.into_shape(), w1.into_shape()], true, true).unwrap();
        assert_eq!(lofted.shape_type(), ShapeType::Solid);
        let loft_solid = Solid::try_from(lofted).unwrap();
        // Frustum volume: h/3 * (A1 + A2 + sqrt(A1*A2)) = 5/3 * (16 + 4 + 8) = 140/3
        assert!((solid_volume(&loft_solid).unwrap() - (140.0 / 3.0)).abs() < 1e-2);
    }

    #[test]
    fn new_edges_detects_added_edges() {
        let b1 = make_box_solid(10.0, 10.0, 10.0);
        let b2 = Solid::from_raw_checked(
            topo_ds::shape_located(
                make_box_solid(10.0, 10.0, 10.0).as_occt(),
                &Location::from_position((5.0, 5.0, 0.0)).to_trsf4x4().m,
            )
            .unwrap(),
        )
        .unwrap();
        let fused = b1.fuse(&b2).unwrap();
        let added = new_edges([&b1], &fused).unwrap();
        assert!(!added.is_empty());
    }
}
