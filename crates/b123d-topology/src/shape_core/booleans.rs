//! Boolean, section, split, general-fuse, BOP, and plane/axis intersection
//! operations on [`Shape`].
//!
//! All mutating boolean operations honor [`SkipClean::should_clean`], preserve
//! base shape metadata (`label`, `color`, `material`, `joints`,
//! `for_construction`), normalize null OCCT outputs to an empty
//! `TopoDS_Compound`, and unwrap redundant single-child compounds.

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{BopOperation, Keep, ShapeOrientation, ShapeType};
use b123d_core::geometry::{Axis, Plane, Vector};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_algo::ffi::{self as algo_ffi, OcctAlgoResult};
use b123d_occt_sys::brep_algo::{self, AlgoResult};

pub use b123d_occt_sys::brep_algo::ffi::BoolOpOptions;
use b123d_occt_sys::brep_builder;
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::geom;
use b123d_occt_sys::hlr_extrema;
use b123d_occt_sys::topo_ds;

use crate::types::{Shape, ShapeHistory, SkipClean};

use super::{
    extract_subshapes, make_compound_from_shapes, pack_shapes_to_compound, unpack_compound,
    unwrap_compound, ShapeInput,
};

// ---------------------------------------------------------------------------
// Public configuration & cleaning helpers
// ---------------------------------------------------------------------------

/// Build a [`BoolOpOptions`] with build123d's safe defaults
/// (`non_destructive = true`, `glue_mode = OFF`, `fill_history = true`,
/// `check_inverted = true`).
///
/// Passing `fuzzy_value = None` or `Some(v)` with `v <= 0.0` retains OCCT's
/// default precision.
#[inline]
pub fn default_bool_opts(
    fuzzy_value: Option<f64>,
    parallel: bool,
    simplify: bool,
) -> BoolOpOptions {
    BoolOpOptions {
        fuzzy_value: fuzzy_value
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0),
        parallel,
        non_destructive: true,
        glue_mode: brep_algo::glue_mode::OFF,
        simplify_result: simplify,
        fill_history: true,
        check_inverted: true,
    }
}

/// Clean `shape` via [`Shape::clean`] when [`SkipClean::should_clean`] is
/// `true`, otherwise returning `shape` unchanged.
///
/// Follows upstream best-effort boolean cleaning semantics: empty shapes are
/// returned unchanged, and if `ShapeUpgrade_UnifySameDomain` fails on an exotic
/// shape, the uncleaned `shape` is preserved rather than aborting the caller.
pub fn clean_if_enabled(shape: Shape) -> Result<Shape> {
    if shape.is_empty() || !SkipClean::should_clean() {
        return Ok(shape);
    }
    match shape.clean() {
        Ok(cleaned) if !cleaned.is_null() => Ok(cleaned),
        _ => Ok(shape),
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn unpack_algo_result(
    raw: UniquePtr<OcctAlgoResult>,
    base_meta: Option<&Shape>,
    before: Vec<Shape>,
    brought: Vec<Shape>,
    unwrap_single_compound: bool,
) -> Result<(Shape, ShapeHistory)> {
    let algo_res = AlgoResult::from_raw(raw);
    let mut shape = if algo_res.shape.is_null() {
        Shape::empty_compound()
    } else {
        Shape::from_raw(algo_res.shape)
    };
    if shape.is_null() {
        shape = Shape::empty_compound();
    }
    if unwrap_single_compound {
        shape = unwrap_compound(shape)?;
    }
    if let Some(meta) = base_meta {
        shape.with_meta_from(meta);
    }
    let history = ShapeHistory::from_raw(algo_res.history).with_inputs(before, brought);
    Ok((shape, history))
}

fn empty_with_history(before: Vec<Shape>, brought: Vec<Shape>) -> (Shape, ShapeHistory) {
    (
        Shape::empty_compound(),
        ShapeHistory::empty().with_inputs(before, brought),
    )
}

fn collect_non_empty_shapes<I, S>(shapes: I) -> Vec<Shape>
where
    I: IntoIterator<Item = S>,
    S: ShapeInput,
{
    shapes
        .into_iter()
        .map(|s| s.as_shape().clone())
        .filter(|s| !s.is_empty())
        .collect()
}

fn shape_dimension(shape: &Shape) -> Option<u8> {
    if shape.is_empty() {
        return None;
    }
    match shape.shape_type() {
        ShapeType::Vertex => Some(0),
        ShapeType::Edge | ShapeType::Wire => Some(1),
        ShapeType::Face | ShapeType::Shell => Some(2),
        ShapeType::Solid | ShapeType::CompSolid => Some(3),
        ShapeType::Compound | ShapeType::Shape => None,
    }
}

/// Compute the center of mass (or vertex point) for a non-empty topological piece.
fn piece_center_of_mass(shape: &Shape) -> Result<Vector> {
    if shape.is_empty() {
        return Err(B123dError::NullShape);
    }
    match shape.shape_type() {
        ShapeType::Vertex => {
            let p = topo_ds::vertex_point(shape.as_occt()).map_err(B123dError::occt)?;
            Ok(Vector::from(p))
        }
        ShapeType::Edge | ShapeType::Wire => {
            let props = topo_ds::shape_linear_props(shape.as_occt()).map_err(B123dError::occt)?;
            Ok(Vector::from(props.center_of_mass))
        }
        ShapeType::Face | ShapeType::Shell => {
            let props = topo_ds::shape_surface_props(shape.as_occt()).map_err(B123dError::occt)?;
            Ok(Vector::from(props.center_of_mass))
        }
        ShapeType::Solid | ShapeType::CompSolid | ShapeType::Compound => {
            let props = topo_ds::shape_volume_props(shape.as_occt()).map_err(B123dError::occt)?;
            if props.mass.abs() > TOLERANCE {
                return Ok(Vector::from(props.center_of_mass));
            }
            let sprops = topo_ds::shape_surface_props(shape.as_occt()).map_err(B123dError::occt)?;
            if sprops.mass.abs() > TOLERANCE {
                return Ok(Vector::from(sprops.center_of_mass));
            }
            let lprops = topo_ds::shape_linear_props(shape.as_occt()).map_err(B123dError::occt)?;
            if lprops.mass.abs() > TOLERANCE {
                return Ok(Vector::from(lprops.center_of_mass));
            }
            let bbox = topo_ds::shape_bounding_box(shape.as_occt(), false, 0.0)
                .map_err(B123dError::occt)?;
            Ok(Vector::new(
                0.5 * (bbox.xmin + bbox.xmax),
                0.5 * (bbox.ymin + bbox.ymax),
                0.5 * (bbox.zmin + bbox.zmax),
            ))
        }
        ShapeType::Shape => Err(B123dError::NullShape),
    }
}

/// Build a generously sized bounded planar `Face` on `plane` covering `target`'s
/// bounding box, suitable for OCCT `Common` and `Splitter` operations.
fn bounded_plane_face_for_shape(target: &Shape, plane: &Plane) -> Result<Shape> {
    let bbox =
        topo_ds::shape_bounding_box(target.as_occt(), false, 0.0).map_err(B123dError::occt)?;
    let (center, diag) = if bbox.is_void {
        (plane.origin, 100.0)
    } else {
        let cx = 0.5 * (bbox.xmin + bbox.xmax);
        let cy = 0.5 * (bbox.ymin + bbox.ymax);
        let cz = 0.5 * (bbox.zmin + bbox.zmax);
        let dx = bbox.xmax - bbox.xmin;
        let dy = bbox.ymax - bbox.ymin;
        let dz = bbox.zmax - bbox.zmin;
        (
            Vector::new(cx, cy, cz),
            (dx * dx + dy * dy + dz * dz).sqrt(),
        )
    };
    let local_c = plane.to_local_coords(center);
    let half_span = diag.max(1.0) * 2.0 + 10.0;
    let surf = geom::geom_make_plane(
        plane.origin.to_array(),
        plane.z_dir.to_array(),
        plane.x_dir.to_array(),
    )
    .map_err(B123dError::occt)?;
    let face = brep_builder::make_face_from_surface(
        &surf,
        local_c.x - half_span,
        local_c.x + half_span,
        local_c.y - half_span,
        local_c.y + half_span,
        TOLERANCE,
    )
    .map_err(B123dError::occt)?;
    Ok(Shape::from_raw(face))
}

/// Build a finite line `Edge` along `axis` centered on the projection of
/// `target`'s bounding box and extending well beyond `target`.
fn bounded_axis_edge_for_shape(target: &Shape, axis: &Axis) -> Result<Shape> {
    let bbox =
        topo_ds::shape_bounding_box(target.as_occt(), false, 0.0).map_err(B123dError::occt)?;
    let (center, diag) = if bbox.is_void {
        (axis.position, 100.0)
    } else {
        let cx = 0.5 * (bbox.xmin + bbox.xmax);
        let cy = 0.5 * (bbox.ymin + bbox.ymax);
        let cz = 0.5 * (bbox.zmin + bbox.zmax);
        let dx = bbox.xmax - bbox.xmin;
        let dy = bbox.ymax - bbox.ymin;
        let dz = bbox.zmax - bbox.zmin;
        (
            Vector::new(cx, cy, cz),
            (dx * dx + dy * dy + dz * dz).sqrt(),
        )
    };
    let t_proj = (center - axis.position).dot(axis.direction);
    let p_center = axis.position + axis.direction * t_proj;
    let half_len = diag.max(1.0) * 2.0 + 10.0;
    let p1 = p_center - axis.direction * half_len;
    let p2 = p_center + axis.direction * half_len;
    let edge = brep_builder::make_edge_two_pts(&p1.to_array(), &p2.to_array())
        .map_err(B123dError::occt)?;
    Ok(Shape::from_raw(edge))
}

/// Deduplicate shapes by topological `IsSame` equality while preserving order.
fn dedup_shapes(shapes: Vec<Shape>) -> Vec<Shape> {
    let mut unique: Vec<Shape> = Vec::with_capacity(shapes.len());
    for s in shapes {
        if s.is_empty() {
            continue;
        }
        if !unique.iter().any(|existing| existing.is_same(&s)) {
            unique.push(s);
        }
    }
    unique
}

/// Pack a list of result pieces into a single `Shape` (empty compound for 0,
/// unwrapped single shape for 1, compound for >1).
fn pack_result_pieces(pieces: Vec<Shape>, meta: Option<&Shape>) -> Result<Shape> {
    let pieces = dedup_shapes(pieces);
    let mut out = match pieces.len() {
        0 => Shape::empty_compound(),
        1 => pieces.into_iter().next().unwrap(),
        _ => make_compound_from_shapes(&pieces)?,
    };
    if let Some(m) = meta {
        out.with_meta_from(m);
    }
    Ok(out)
}

/// Clean each split piece individually (never unifying across distinct split
/// pieces, which would otherwise merge coplanar split faces back together).
fn clean_split_pieces(pieces: Vec<Shape>) -> Result<Vec<Shape>> {
    if !SkipClean::should_clean() {
        return Ok(pieces);
    }
    let mut out = Vec::with_capacity(pieces.len());
    for piece in pieces {
        out.push(clean_if_enabled(piece)?);
    }
    Ok(out)
}

/// Reassemble classified split pieces for a single side, sewing shell faces
/// back into a shell when the original shape was a `Shell`.
fn assemble_split_side(
    original_type: ShapeType,
    pieces: Vec<Shape>,
    meta: &Shape,
) -> Result<Shape> {
    if pieces.is_empty() {
        return Ok(Shape::empty_compound());
    }
    if original_type == ShapeType::Shell && pieces.len() > 1 {
        let comp = pack_shapes_to_compound(&pieces)?;
        let sewn = brep_builder::sew_shapes(&comp, TOLERANCE).map_err(B123dError::occt)?;
        let mut shape = unwrap_compound(Shape::from_raw(sewn))?;
        shape.with_meta_from(meta);
        return clean_if_enabled(shape);
    }
    let cleaned = clean_split_pieces(pieces)?;
    pack_result_pieces(cleaned, Some(meta))
}

/// Extract the parts to classify after `BRepAlgoAPI_Splitter` runs.
///
/// Solids, faces, edges, and compounds separate into top-level shapes directly;
/// shells and wires may remain joined across the cut and are therefore
/// decomposed into faces / edges for side classification.
fn extract_split_parts(original_type: ShapeType, split_result: &Shape) -> Result<Vec<Shape>> {
    match original_type {
        ShapeType::Shell => extract_subshapes(split_result, ShapeType::Face),
        ShapeType::Wire => extract_subshapes(split_result, ShapeType::Edge),
        _ => unpack_compound(split_result),
    }
}

/// Classify whether `point` lies on the positive (`+normal`, i.e., "top") side
/// of a cutting face or shell `tool`.
fn is_point_on_positive_side_of_tool(point: Vector, tool: &Shape) -> Result<bool> {
    let faces = if tool.shape_type() == ShapeType::Face {
        vec![tool.clone()]
    } else {
        extract_subshapes(tool, ShapeType::Face)?
    };
    if faces.is_empty() {
        return Err(B123dError::invalid_argument(
            "split_by_shape requires a Face, Shell, or Solid cutting tool to classify Top/Bottom",
        ));
    }

    let mut best_dist = f64::INFINITY;
    let mut best_signed = 0.0;
    for face in &faces {
        let surf = geom::face_geom_surface(face.as_occt()).map_err(B123dError::occt)?;
        let proj = geom::geom_project_point_on_surface(&surf, point.to_array())
            .map_err(B123dError::occt)?;
        if !proj.found {
            continue;
        }
        if proj.distance < best_dist {
            let mut normal = Vector::from(
                geom::geom_surface_normal(&surf, proj.u, proj.v).map_err(B123dError::occt)?,
            );
            if face.shape_orientation() == ShapeOrientation::Reversed {
                normal = -normal;
            }
            let proj_pt = Vector::from(proj.point);
            best_dist = proj.distance;
            best_signed = (point - proj_pt).dot(normal);
        }
    }

    if !best_dist.is_finite() {
        return Err(B123dError::boolean_failure(
            "failed to project split piece center onto cutting tool surface",
        ));
    }
    Ok(best_signed >= 0.0)
}

/// Minimum Euclidean distance between two non-empty shapes via
/// `BRepExtrema_DistShapeShape`.
fn min_distance(a: &Shape, b: &Shape) -> Result<f64> {
    let res = hlr_extrema::ffi::extrema_dist_shape_shape(a.as_occt(), b.as_occt(), 0.0, true)
        .map_err(B123dError::occt)?;
    Ok(res.distance)
}

/// Pairwise dimensional intersection between two non-compound, non-empty shapes
/// matching upstream `Shape._intersect` semantics across 0D, 1D, 2D, and 3D.
fn intersect_atomic(a: &Shape, b: &Shape, tolerance: f64) -> Result<(Vec<Shape>, ShapeHistory)> {
    let dim_a = shape_dimension(a).unwrap_or(0);
    let dim_b = shape_dimension(b).unwrap_or(0);

    // Canonicalize so `hi` has dimension >= `lo`.
    let (hi, lo, dim_hi, dim_lo) = if dim_a >= dim_b {
        (a, b, dim_a, dim_b)
    } else {
        (b, a, dim_b, dim_a)
    };

    match (dim_hi, dim_lo) {
        // 0D ∩ 0D: vertex coincidence within tolerance.
        (0, 0) => {
            let p1 = Vector::from(topo_ds::vertex_point(hi.as_occt()).map_err(B123dError::occt)?);
            let p2 = Vector::from(topo_ds::vertex_point(lo.as_occt()).map_err(B123dError::occt)?);
            let hist = ShapeHistory::empty().with_inputs(vec![a.clone()], vec![b.clone()]);
            if (p1 - p2).length() <= tolerance {
                Ok((vec![hi.clone()], hist))
            } else {
                Ok((Vec::new(), hist))
            }
        }

        // 3D ∩ 0D: solid point containment (`IN` or `ON`).
        (3, 0) => {
            let pt = topo_ds::vertex_point(lo.as_occt()).map_err(B123dError::occt)?;
            let state = algo_ffi::brep_classify_point_in_solid(hi.as_occt(), &pt, tolerance)
                .map_err(B123dError::occt)?;
            let hist = ShapeHistory::empty().with_inputs(vec![a.clone()], vec![b.clone()]);
            if state == brep_algo::top_abs_state::IN || state == brep_algo::top_abs_state::ON {
                Ok((vec![lo.clone()], hist))
            } else {
                Ok((Vec::new(), hist))
            }
        }

        // 2D ∩ 0D or 1D ∩ 0D: distance from vertex to surface/curve <= tolerance.
        (2, 0) | (1, 0) => {
            let dist = min_distance(hi, lo)?;
            let hist = ShapeHistory::empty().with_inputs(vec![a.clone()], vec![b.clone()]);
            if dist <= tolerance {
                Ok((vec![lo.clone()], hist))
            } else {
                Ok((Vec::new(), hist))
            }
        }

        // 3D ∩ {3D, 2D, 1D}: OCCT `BRepAlgoAPI_Common`.
        (3, _) => {
            let (res, hist) = hi.common_with_history(lo)?;
            let pieces = unpack_compound(&res)?;
            Ok((pieces, hist))
        }

        // 2D ∩ 2D: coplanar overlap (`Common`) + transverse crossing curves (`Section`).
        (2, 2) => {
            let (common_res, hist) = hi.common_with_history(lo)?;
            let common_faces = unpack_compound(&common_res)?;
            let section_res = hi.section(lo)?;
            let section_edges = extract_subshapes(&section_res, ShapeType::Edge)?;

            let mut results = Vec::new();
            results.extend(common_faces.iter().cloned());

            if common_faces.is_empty() {
                results.extend(section_edges);
            } else {
                // Filter out section edges lying on boundaries of coplanar overlap faces.
                let mut common_edges = Vec::new();
                for face in &common_faces {
                    common_edges.extend(extract_subshapes(face, ShapeType::Edge)?);
                }
                for edge in section_edges {
                    let mut on_boundary = false;
                    for ce in &common_edges {
                        if min_distance(&edge, ce)? <= tolerance {
                            on_boundary = true;
                            break;
                        }
                    }
                    if !on_boundary {
                        results.push(edge);
                    }
                }
            }
            Ok((results, hist))
        }

        // 2D ∩ 1D: `BRepAlgoAPI_Section` yields on-surface edges and piercing vertices.
        (2, 1) => {
            let (sec, hist) = hi.section_with_history(lo)?;
            let pieces = unpack_compound(&sec)?;
            Ok((pieces, hist))
        }

        // 1D ∩ 1D: collinear overlap (`Common`) + crossing points (`Section` vertices).
        (1, 1) => {
            let (common_res, hist) = hi.common_with_history(lo)?;
            let common_edges = unpack_compound(&common_res)?;
            let section_res = hi.section(lo)?;
            let section_verts = extract_subshapes(&section_res, ShapeType::Vertex)?;

            let mut results = Vec::new();
            results.extend(common_edges.iter().cloned());
            for v in section_verts {
                let mut on_common_edge = false;
                for ce in &common_edges {
                    if min_distance(&v, ce)? <= tolerance {
                        on_common_edge = true;
                        break;
                    }
                }
                if !on_common_edge {
                    results.push(v);
                }
            }
            Ok((results, hist))
        }

        _ => {
            let (res, hist) = a.common_with_history(b)?;
            Ok((unpack_compound(&res)?, hist))
        }
    }
}

// ---------------------------------------------------------------------------
// Boolean, section, split, general-fuse, BOP & geometric intersection methods
// ---------------------------------------------------------------------------

impl Shape {
    // -----------------------------------------------------------------------
    // Fuse (Union)
    // -----------------------------------------------------------------------

    /// Boolean union (`self ∪ other`), respecting [`SkipClean::should_clean`].
    pub fn fuse(&self, other: impl ShapeInput) -> Result<Shape> {
        self.fuse_with_history(other).map(|(shape, _)| shape)
    }

    /// Boolean union (`self ∪ other`) returning `(result, history)`, respecting
    /// [`SkipClean::should_clean`].
    pub fn fuse_with_history(&self, other: impl ShapeInput) -> Result<(Shape, ShapeHistory)> {
        let opts = default_bool_opts(None, true, SkipClean::should_clean());
        self.fuse_with_options(other, opts)
    }

    /// Boolean union (`self ∪ other`) with explicit [`BoolOpOptions`].
    pub fn fuse_with_options(
        &self,
        other: impl ShapeInput,
        opts: BoolOpOptions,
    ) -> Result<(Shape, ShapeHistory)> {
        let tool = other.as_shape();
        match (self.is_empty(), tool.is_empty()) {
            (true, true) => Ok(empty_with_history(Vec::new(), Vec::new())),
            (true, false) => {
                let shape = if opts.simplify_result {
                    clean_if_enabled(tool.clone())?
                } else {
                    tool.clone()
                };
                Ok((
                    shape,
                    ShapeHistory::empty().with_inputs(Vec::new(), vec![tool.clone()]),
                ))
            }
            (false, true) => {
                let shape = if opts.simplify_result {
                    clean_if_enabled(self.clone())?
                } else {
                    self.clone()
                };
                Ok((
                    shape,
                    ShapeHistory::empty().with_inputs(vec![self.clone()], Vec::new()),
                ))
            }
            (false, false) => {
                let raw = algo_ffi::brep_fuse(self.as_occt(), tool.as_occt(), &opts)
                    .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
                unpack_algo_result(
                    raw,
                    Some(self),
                    vec![self.clone()],
                    vec![tool.clone()],
                    true,
                )
            }
        }
    }

    /// Multi-tool boolean union (`self ∪ others...`), respecting
    /// [`SkipClean::should_clean`].
    pub fn fuse_many<I, S>(&self, others: I) -> Result<Shape>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        self.fuse_many_with_history(others).map(|(shape, _)| shape)
    }

    /// Multi-tool boolean union (`self ∪ others...`) returning
    /// `(result, history)`, respecting [`SkipClean::should_clean`].
    pub fn fuse_many_with_history<I, S>(&self, others: I) -> Result<(Shape, ShapeHistory)>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        let opts = default_bool_opts(None, true, SkipClean::should_clean());
        self.fuse_many_with_options(others, opts)
    }

    /// Multi-tool boolean union (`self ∪ others...`) with explicit
    /// [`BoolOpOptions`].
    pub fn fuse_many_with_options<I, S>(
        &self,
        others: I,
        opts: BoolOpOptions,
    ) -> Result<(Shape, ShapeHistory)>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        let tools = collect_non_empty_shapes(others);
        if self.is_empty() {
            return match tools.len() {
                0 => Ok(empty_with_history(Vec::new(), Vec::new())),
                1 => {
                    let only = tools.into_iter().next().unwrap();
                    let shape = if opts.simplify_result {
                        clean_if_enabled(only.clone())?
                    } else {
                        only.clone()
                    };
                    Ok((
                        shape,
                        ShapeHistory::empty().with_inputs(Vec::new(), vec![only]),
                    ))
                }
                _ => tools[0].fuse_many_with_options(&tools[1..], opts),
            };
        }
        if tools.is_empty() {
            let shape = if opts.simplify_result {
                clean_if_enabled(self.clone())?
            } else {
                self.clone()
            };
            return Ok((
                shape,
                ShapeHistory::empty().with_inputs(vec![self.clone()], Vec::new()),
            ));
        }

        let args_comp = pack_shapes_to_compound([self])?;
        let tools_comp = pack_shapes_to_compound(&tools)?;
        let raw = algo_ffi::brep_fuse_many(&args_comp, &tools_comp, &opts)
            .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
        unpack_algo_result(raw, Some(self), vec![self.clone()], tools, true)
    }

    // -----------------------------------------------------------------------
    // Cut (Difference)
    // -----------------------------------------------------------------------

    /// Boolean subtraction (`self \ other`), respecting
    /// [`SkipClean::should_clean`].
    pub fn cut(&self, other: impl ShapeInput) -> Result<Shape> {
        self.cut_with_history(other).map(|(shape, _)| shape)
    }

    /// Boolean subtraction (`self \ other`) returning `(result, history)`,
    /// respecting [`SkipClean::should_clean`].
    pub fn cut_with_history(&self, other: impl ShapeInput) -> Result<(Shape, ShapeHistory)> {
        let opts = default_bool_opts(None, true, SkipClean::should_clean());
        self.cut_with_options(other, opts)
    }

    /// Boolean subtraction (`self \ other`) with explicit [`BoolOpOptions`].
    pub fn cut_with_options(
        &self,
        other: impl ShapeInput,
        opts: BoolOpOptions,
    ) -> Result<(Shape, ShapeHistory)> {
        let tool = other.as_shape();
        if self.is_empty() {
            return Ok(empty_with_history(
                Vec::new(),
                if tool.is_empty() {
                    Vec::new()
                } else {
                    vec![tool.clone()]
                },
            ));
        }
        if tool.is_empty() {
            let shape = if opts.simplify_result {
                clean_if_enabled(self.clone())?
            } else {
                self.clone()
            };
            return Ok((
                shape,
                ShapeHistory::empty().with_inputs(vec![self.clone()], Vec::new()),
            ));
        }
        let raw = algo_ffi::brep_cut(self.as_occt(), tool.as_occt(), &opts)
            .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
        unpack_algo_result(
            raw,
            Some(self),
            vec![self.clone()],
            vec![tool.clone()],
            true,
        )
    }

    /// Multi-tool boolean subtraction (`self \ (∪ others)`), respecting
    /// [`SkipClean::should_clean`].
    pub fn cut_many<I, S>(&self, others: I) -> Result<Shape>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        self.cut_many_with_history(others).map(|(shape, _)| shape)
    }

    /// Multi-tool boolean subtraction (`self \ (∪ others)`) returning
    /// `(result, history)`, respecting [`SkipClean::should_clean`].
    pub fn cut_many_with_history<I, S>(&self, others: I) -> Result<(Shape, ShapeHistory)>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        let opts = default_bool_opts(None, true, SkipClean::should_clean());
        self.cut_many_with_options(others, opts)
    }

    /// Multi-tool boolean subtraction (`self \ (∪ others)`) with explicit
    /// [`BoolOpOptions`].
    pub fn cut_many_with_options<I, S>(
        &self,
        others: I,
        opts: BoolOpOptions,
    ) -> Result<(Shape, ShapeHistory)>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        let tools = collect_non_empty_shapes(others);
        if self.is_empty() {
            return Ok(empty_with_history(Vec::new(), tools));
        }
        if tools.is_empty() {
            let shape = if opts.simplify_result {
                clean_if_enabled(self.clone())?
            } else {
                self.clone()
            };
            return Ok((
                shape,
                ShapeHistory::empty().with_inputs(vec![self.clone()], Vec::new()),
            ));
        }

        let args_comp = pack_shapes_to_compound([self])?;
        let tools_comp = pack_shapes_to_compound(&tools)?;
        let raw = algo_ffi::brep_cut_many(&args_comp, &tools_comp, &opts)
            .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
        unpack_algo_result(raw, Some(self), vec![self.clone()], tools, true)
    }

    // -----------------------------------------------------------------------
    // Common (OCCT BRepAlgoAPI_Common)
    // -----------------------------------------------------------------------

    /// OCCT boolean common (`self ∩ other`), respecting
    /// [`SkipClean::should_clean`].
    pub fn common(&self, other: impl ShapeInput) -> Result<Shape> {
        self.common_with_history(other).map(|(shape, _)| shape)
    }

    /// OCCT boolean common (`self ∩ other`) returning `(result, history)`,
    /// respecting [`SkipClean::should_clean`].
    pub fn common_with_history(&self, other: impl ShapeInput) -> Result<(Shape, ShapeHistory)> {
        let opts = default_bool_opts(None, true, SkipClean::should_clean());
        self.common_with_options(other, opts)
    }

    /// OCCT boolean common (`self ∩ other`) with explicit [`BoolOpOptions`].
    pub fn common_with_options(
        &self,
        other: impl ShapeInput,
        opts: BoolOpOptions,
    ) -> Result<(Shape, ShapeHistory)> {
        let tool = other.as_shape();
        if self.is_empty() || tool.is_empty() {
            return Ok(empty_with_history(
                if self.is_empty() {
                    Vec::new()
                } else {
                    vec![self.clone()]
                },
                if tool.is_empty() {
                    Vec::new()
                } else {
                    vec![tool.clone()]
                },
            ));
        }
        let raw = algo_ffi::brep_common(self.as_occt(), tool.as_occt(), &opts)
            .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
        unpack_algo_result(
            raw,
            Some(self),
            vec![self.clone()],
            vec![tool.clone()],
            true,
        )
    }

    /// Multi-tool OCCT boolean common (`BRepAlgoAPI_Common` with `Arguments = [self]`
    /// and `Tools = others`, i.e., `self ∩ (∪ others)`), respecting
    /// [`SkipClean::should_clean`].
    pub fn common_many<I, S>(&self, others: I) -> Result<Shape>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        self.common_many_with_history(others)
            .map(|(shape, _)| shape)
    }

    /// Multi-tool OCCT boolean common returning `(result, history)`, respecting
    /// [`SkipClean::should_clean`].
    pub fn common_many_with_history<I, S>(&self, others: I) -> Result<(Shape, ShapeHistory)>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        let opts = default_bool_opts(None, true, SkipClean::should_clean());
        self.common_many_with_options(others, opts)
    }

    /// Multi-tool OCCT boolean common with explicit [`BoolOpOptions`].
    pub fn common_many_with_options<I, S>(
        &self,
        others: I,
        opts: BoolOpOptions,
    ) -> Result<(Shape, ShapeHistory)>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        let tools = collect_non_empty_shapes(others);
        if self.is_empty() || tools.is_empty() {
            return Ok(empty_with_history(
                if self.is_empty() {
                    Vec::new()
                } else {
                    vec![self.clone()]
                },
                tools,
            ));
        }

        let args_comp = pack_shapes_to_compound([self])?;
        let tools_comp = pack_shapes_to_compound(&tools)?;
        let raw = algo_ffi::brep_common_many(&args_comp, &tools_comp, &opts)
            .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
        unpack_algo_result(raw, Some(self), vec![self.clone()], tools, true)
    }

    // -----------------------------------------------------------------------
    // Intersect (upstream dimensional semantics: Shape, Plane, Axis)
    // -----------------------------------------------------------------------

    /// Dimensional intersection of `self` with `other`, matching upstream
    /// `Shape.intersect` semantics across 0D, 1D, 2D, 3D, and `Compound`
    /// operands and respecting [`SkipClean::should_clean`].
    ///
    /// - `Solid ∩ Solid/Face/Edge` → overlap `Solid`/`Face`/`Edge` (`Common`)
    /// - `Face ∩ Face` → coplanar overlap `Face` (`Common`) + crossing `Edge` (`Section`)
    /// - `Face ∩ Edge` → on-surface `Edge` + piercing `Vertex` (`Section`)
    /// - `Edge ∩ Edge` → collinear overlap `Edge` (`Common`) + crossing `Vertex` (`Section`)
    /// - `Shape ∩ Vertex` → `Vertex` if contained within [`TOLERANCE`]
    /// - `Compound` operands distribute with OR semantics over their top-level shapes.
    pub fn intersect(&self, other: impl ShapeInput) -> Result<Shape> {
        self.intersect_with_history(other).map(|(shape, _)| shape)
    }

    /// Dimensional intersection of `self` with `other` returning
    /// `(result, history)`, respecting [`SkipClean::should_clean`].
    pub fn intersect_with_history(&self, other: impl ShapeInput) -> Result<(Shape, ShapeHistory)> {
        let tool = other.as_shape();
        if self.is_empty() || tool.is_empty() {
            return Ok(empty_with_history(
                if self.is_empty() {
                    Vec::new()
                } else {
                    vec![self.clone()]
                },
                if tool.is_empty() {
                    Vec::new()
                } else {
                    vec![tool.clone()]
                },
            ));
        }

        let lhs_parts = unpack_compound(self)?;
        let rhs_parts = unpack_compound(tool)?;

        if lhs_parts.len() == 1 && rhs_parts.len() == 1 {
            let (pieces, hist) = intersect_atomic(&lhs_parts[0], &rhs_parts[0], TOLERANCE)?;
            let mut out = pack_result_pieces(pieces, Some(self))?;
            out = clean_if_enabled(out)?;
            return Ok((out, hist));
        }

        let mut all_pieces = Vec::new();
        for a in &lhs_parts {
            for b in &rhs_parts {
                let (pieces, _) = intersect_atomic(a, b, TOLERANCE)?;
                all_pieces.extend(pieces);
            }
        }
        let mut out = pack_result_pieces(all_pieces, Some(self))?;
        out = clean_if_enabled(out)?;
        let hist = ShapeHistory::empty().with_inputs(vec![self.clone()], vec![tool.clone()]);
        Ok((out, hist))
    }

    /// Intersect `self` with an infinite [`Plane`], matching upstream
    /// `Shape.intersect(plane)` semantics and respecting
    /// [`SkipClean::should_clean`].
    ///
    /// - `Solid ∩ Plane` → cross-section `Face`(s) lying on `plane`
    /// - `Face/Shell ∩ Plane` → coplanar `Face`(s) and/or crossing `Edge`(s)
    /// - `Edge/Wire ∩ Plane` → in-plane `Edge`(s) and/or piercing `Vertex`(es)
    /// - `Vertex ∩ Plane` → `Vertex` if it lies on `plane` within [`TOLERANCE`]
    /// - `Compound ∩ Plane` → union of per-child intersections
    pub fn intersect_with_plane(&self, plane: &Plane) -> Result<Shape> {
        self.intersect_with_plane_with_history(plane)
            .map(|(shape, _)| shape)
    }

    /// Intersect `self` with an infinite [`Plane`], returning
    /// `(result, history)`.
    pub fn intersect_with_plane_with_history(
        &self,
        plane: &Plane,
    ) -> Result<(Shape, ShapeHistory)> {
        if self.is_empty() {
            return Ok(empty_with_history(Vec::new(), Vec::new()));
        }

        let parts = unpack_compound(self)?;
        if parts.is_empty() {
            return Ok(empty_with_history(vec![self.clone()], Vec::new()));
        }

        if parts.len() == 1 {
            let part = &parts[0];
            match part.shape_type() {
                ShapeType::Vertex => {
                    let pt = Vector::from(
                        topo_ds::vertex_point(part.as_occt()).map_err(B123dError::occt)?,
                    );
                    let hist = ShapeHistory::empty().with_inputs(vec![self.clone()], Vec::new());
                    return if plane.contains_point(pt, TOLERANCE) {
                        Ok((part.clone(), hist))
                    } else {
                        Ok((Shape::empty_compound(), hist))
                    };
                }
                ShapeType::Edge | ShapeType::Wire => {
                    let (mut res, hist) = part.section_plane_with_history(plane)?;
                    res.with_meta_from(self);
                    res = clean_if_enabled(res)?;
                    return Ok((res, hist));
                }
                _ => {
                    let plane_face = bounded_plane_face_for_shape(part, plane)?;
                    let (pieces, hist) = intersect_atomic(part, &plane_face, TOLERANCE)?;
                    let mut out = pack_result_pieces(pieces, Some(self))?;
                    out = clean_if_enabled(out)?;
                    return Ok((out, hist));
                }
            }
        }

        let mut all_pieces = Vec::new();
        for part in &parts {
            let sub = part.intersect_with_plane(plane)?;
            all_pieces.extend(unpack_compound(&sub)?);
        }
        let mut out = pack_result_pieces(all_pieces, Some(self))?;
        out = clean_if_enabled(out)?;
        let hist = ShapeHistory::empty().with_inputs(vec![self.clone()], Vec::new());
        Ok((out, hist))
    }

    /// Intersect `self` with an infinite [`Axis`], matching upstream
    /// `Shape.intersect(axis)` semantics and respecting
    /// [`SkipClean::should_clean`].
    ///
    /// - `Solid ∩ Axis` → `Edge`(s) segment passing through the solid
    /// - `Face/Shell ∩ Axis` → on-surface `Edge`(s) and/or piercing `Vertex`(es)
    /// - `Edge/Wire ∩ Axis` → collinear `Edge`(s) and/or crossing `Vertex`(es)
    /// - `Vertex ∩ Axis` → `Vertex` if it lies on `axis` within [`TOLERANCE`]
    /// - `Compound ∩ Axis` → union of per-child intersections
    pub fn intersect_with_axis(&self, axis: &Axis) -> Result<Shape> {
        self.intersect_with_axis_with_history(axis)
            .map(|(shape, _)| shape)
    }

    /// Intersect `self` with an infinite [`Axis`], returning
    /// `(result, history)`.
    pub fn intersect_with_axis_with_history(&self, axis: &Axis) -> Result<(Shape, ShapeHistory)> {
        if self.is_empty() {
            return Ok(empty_with_history(Vec::new(), Vec::new()));
        }

        let parts = unpack_compound(self)?;
        if parts.is_empty() {
            return Ok(empty_with_history(vec![self.clone()], Vec::new()));
        }

        if parts.len() == 1 {
            let part = &parts[0];
            if part.shape_type() == ShapeType::Vertex {
                let pt =
                    Vector::from(topo_ds::vertex_point(part.as_occt()).map_err(B123dError::occt)?);
                let hist = ShapeHistory::empty().with_inputs(vec![self.clone()], Vec::new());
                return if axis.distance_to_point(pt) <= TOLERANCE {
                    Ok((part.clone(), hist))
                } else {
                    Ok((Shape::empty_compound(), hist))
                };
            }
            let axis_edge = bounded_axis_edge_for_shape(part, axis)?;
            let (pieces, hist) = intersect_atomic(part, &axis_edge, TOLERANCE)?;
            let mut out = pack_result_pieces(pieces, Some(self))?;
            out = clean_if_enabled(out)?;
            return Ok((out, hist));
        }

        let mut all_pieces = Vec::new();
        for part in &parts {
            let sub = part.intersect_with_axis(axis)?;
            all_pieces.extend(unpack_compound(&sub)?);
        }
        let mut out = pack_result_pieces(all_pieces, Some(self))?;
        out = clean_if_enabled(out)?;
        let hist = ShapeHistory::empty().with_inputs(vec![self.clone()], Vec::new());
        Ok((out, hist))
    }

    // -----------------------------------------------------------------------
    // Section (BRepAlgoAPI_Section)
    // -----------------------------------------------------------------------

    /// Compute the boundary intersection curves and vertices between `self`
    /// and `other` via `BRepAlgoAPI_Section`, respecting
    /// [`SkipClean::should_clean`].
    pub fn section(&self, other: impl ShapeInput) -> Result<Shape> {
        self.section_with_history(other).map(|(shape, _)| shape)
    }

    /// Compute `BRepAlgoAPI_Section` between `self` and `other`, returning
    /// `(result, history)` and respecting [`SkipClean::should_clean`].
    pub fn section_with_history(&self, other: impl ShapeInput) -> Result<(Shape, ShapeHistory)> {
        let opts = default_bool_opts(None, true, SkipClean::should_clean());
        self.section_with_options(other, true, true, true, opts)
    }

    /// Compute `BRepAlgoAPI_Section` between `self` and `other` with full
    /// approximation, p-curve, and [`BoolOpOptions`] control.
    pub fn section_with_options(
        &self,
        other: impl ShapeInput,
        approx: bool,
        compute_pcurve_on_1: bool,
        compute_pcurve_on_2: bool,
        opts: BoolOpOptions,
    ) -> Result<(Shape, ShapeHistory)> {
        let tool = other.as_shape();
        if self.is_empty() || tool.is_empty() {
            return Ok(empty_with_history(
                if self.is_empty() {
                    Vec::new()
                } else {
                    vec![self.clone()]
                },
                if tool.is_empty() {
                    Vec::new()
                } else {
                    vec![tool.clone()]
                },
            ));
        }
        let raw = algo_ffi::brep_section(
            self.as_occt(),
            tool.as_occt(),
            approx,
            compute_pcurve_on_1,
            compute_pcurve_on_2,
            &opts,
        )
        .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
        unpack_algo_result(
            raw,
            Some(self),
            vec![self.clone()],
            vec![tool.clone()],
            true,
        )
    }

    /// Compute the wireframe boundary intersection curves and vertices between
    /// `self` and an infinite [`Plane`] via `BRepAlgoAPI_Section`, respecting
    /// [`SkipClean::should_clean`].
    pub fn section_plane(&self, plane: &Plane) -> Result<Shape> {
        self.section_plane_with_history(plane)
            .map(|(shape, _)| shape)
    }

    /// Compute the wireframe boundary intersection between `self` and `plane`,
    /// returning `(result, history)`.
    pub fn section_plane_with_history(&self, plane: &Plane) -> Result<(Shape, ShapeHistory)> {
        if self.is_empty() {
            return Ok(empty_with_history(Vec::new(), Vec::new()));
        }
        let opts = default_bool_opts(None, true, SkipClean::should_clean());
        let raw = algo_ffi::brep_section_plane(
            self.as_occt(),
            &plane.origin.to_array(),
            &plane.z_dir.to_array(),
            true,
            &opts,
        )
        .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
        unpack_algo_result(raw, Some(self), vec![self.clone()], Vec::new(), true)
    }

    // -----------------------------------------------------------------------
    // Split (BRepAlgoAPI_Splitter)
    // -----------------------------------------------------------------------

    /// Split `self` by a cutting shape `tool` (`Face`, `Shell`, or `Solid`)
    /// and retain the side(s) requested by `keep`, respecting
    /// [`SkipClean::should_clean`].
    ///
    /// - [`Keep::Top`]: pieces on the `+normal` side of `tool`
    /// - [`Keep::Bottom`]: pieces on the `-normal` side of `tool`
    /// - [`Keep::Both`]: top and bottom pieces packed into a compound
    /// - [`Keep::All`]: all split pieces (unwrapped if single)
    /// - [`Keep::Inside`] / [`Keep::Outside`]: supported when `tool` is a `Solid`
    pub fn split_by_shape(&self, tool: impl ShapeInput, keep: Keep) -> Result<Shape> {
        self.split_by_shape_with_history(tool, keep)
            .map(|(shape, _)| shape)
    }

    /// Split `self` by a cutting shape `tool`, returning `(result, history)`.
    pub fn split_by_shape_with_history(
        &self,
        tool: impl ShapeInput,
        keep: Keep,
    ) -> Result<(Shape, ShapeHistory)> {
        let cutter = tool.as_shape();
        if cutter.is_empty() {
            return Err(B123dError::invalid_argument(
                "cannot split with an empty tool",
            ));
        }
        if matches!(keep, Keep::Inside | Keep::Outside) && cutter.shape_type() != ShapeType::Solid {
            return Err(B123dError::invalid_argument(format!(
                "{keep:?} is only valid when splitting with a Solid tool"
            )));
        }
        if self.is_empty() {
            return Ok(empty_with_history(Vec::new(), vec![cutter.clone()]));
        }

        // Never run UnifySameDomain across the raw splitter compound (which
        // would re-merge coplanar split faces); clean individual kept pieces
        // below when SkipClean::should_clean() is true.
        let opts = default_bool_opts(None, true, false);
        let objects_comp = pack_shapes_to_compound([self])?;
        let tools_comp = pack_shapes_to_compound([cutter])?;
        let raw = algo_ffi::brep_splitter(&objects_comp, &tools_comp, &opts)
            .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
        let (split_result, history) = unpack_algo_result(
            raw,
            Some(self),
            vec![self.clone()],
            vec![cutter.clone()],
            true,
        )?;

        if keep == Keep::All {
            let pieces = clean_split_pieces(unpack_compound(&split_result)?)?;
            let out = pack_result_pieces(pieces, Some(self))?;
            return Ok((out, history));
        }

        let orig_type = self.shape_type();
        let parts = extract_split_parts(orig_type, &split_result)?;

        if matches!(keep, Keep::Inside | Keep::Outside) {
            let mut inside = Vec::new();
            let mut outside = Vec::new();
            for part in parts {
                let center = piece_center_of_mass(&part)?;
                let state = algo_ffi::brep_classify_point_in_solid(
                    cutter.as_occt(),
                    &center.to_array(),
                    TOLERANCE,
                )
                .map_err(B123dError::occt)?;
                if state == brep_algo::top_abs_state::IN || state == brep_algo::top_abs_state::ON {
                    inside.push(part);
                } else {
                    outside.push(part);
                }
            }
            let chosen = if keep == Keep::Inside {
                inside
            } else {
                outside
            };
            let out = assemble_split_side(orig_type, chosen, self)?;
            return Ok((out, history));
        }

        let mut tops = Vec::new();
        let mut bottoms = Vec::new();
        for part in parts {
            let center = piece_center_of_mass(&part)?;
            if is_point_on_positive_side_of_tool(center, cutter)? {
                tops.push(part);
            } else {
                bottoms.push(part);
            }
        }

        let out = match keep {
            Keep::Top => assemble_split_side(orig_type, tops, self)?,
            Keep::Bottom => assemble_split_side(orig_type, bottoms, self)?,
            Keep::Both => {
                let top = assemble_split_side(orig_type, tops, self)?;
                let bottom = assemble_split_side(orig_type, bottoms, self)?;
                pack_result_pieces(vec![top, bottom], Some(self))?
            }
            Keep::All | Keep::Inside | Keep::Outside => unreachable!(),
        };
        Ok((out, history))
    }

    /// Split `self` by a cutting shape `tool` and return `(top, bottom)` as
    /// separate shapes.
    pub fn split_by_shape_both(&self, tool: impl ShapeInput) -> Result<(Shape, Shape)> {
        let cutter = tool.as_shape();
        if cutter.is_empty() {
            return Err(B123dError::invalid_argument(
                "cannot split with an empty tool",
            ));
        }
        if self.is_empty() {
            return Ok((Shape::empty_compound(), Shape::empty_compound()));
        }

        let opts = default_bool_opts(None, true, false);
        let objects_comp = pack_shapes_to_compound([self])?;
        let tools_comp = pack_shapes_to_compound([cutter])?;
        let raw = algo_ffi::brep_splitter(&objects_comp, &tools_comp, &opts)
            .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
        let (split_result, _) = unpack_algo_result(
            raw,
            Some(self),
            vec![self.clone()],
            vec![cutter.clone()],
            true,
        )?;

        let orig_type = self.shape_type();
        let parts = extract_split_parts(orig_type, &split_result)?;
        let mut tops = Vec::new();
        let mut bottoms = Vec::new();
        for part in parts {
            let center = piece_center_of_mass(&part)?;
            if is_point_on_positive_side_of_tool(center, cutter)? {
                tops.push(part);
            } else {
                bottoms.push(part);
            }
        }
        let top = assemble_split_side(orig_type, tops, self)?;
        let bottom = assemble_split_side(orig_type, bottoms, self)?;
        Ok((top, bottom))
    }

    /// Split `self` by an infinite [`Plane`] and retain the side(s) specified
    /// by `keep`, respecting [`SkipClean::should_clean`].
    ///
    /// - [`Keep::Top`]: pieces on the `+plane.z_dir` side
    /// - [`Keep::Bottom`]: pieces on the `-plane.z_dir` side
    /// - [`Keep::Both`]: top and bottom pieces packed into a compound
    /// - [`Keep::All`]: all split pieces
    /// - [`Keep::Inside`] / [`Keep::Outside`]: rejected with
    ///   [`B123dError::InvalidArgument`] (matching upstream `Shape.split`)
    pub fn split_by_plane(&self, plane: &Plane, keep: Keep) -> Result<Shape> {
        self.split_by_plane_with_history(plane, keep)
            .map(|(shape, _)| shape)
    }

    /// Split `self` by an infinite [`Plane`], returning `(result, history)`.
    pub fn split_by_plane_with_history(
        &self,
        plane: &Plane,
        keep: Keep,
    ) -> Result<(Shape, ShapeHistory)> {
        if matches!(keep, Keep::Inside | Keep::Outside) {
            return Err(B123dError::invalid_argument(format!(
                "{keep:?} is invalid for split_by_plane"
            )));
        }
        if self.is_empty() {
            return Ok(empty_with_history(Vec::new(), Vec::new()));
        }

        let plane_face = bounded_plane_face_for_shape(self, plane)?;
        let opts = default_bool_opts(None, true, false);
        let objects_comp = pack_shapes_to_compound([self])?;
        let tools_comp = pack_shapes_to_compound([&plane_face])?;
        let raw = algo_ffi::brep_splitter(&objects_comp, &tools_comp, &opts)
            .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
        let (split_result, history) =
            unpack_algo_result(raw, Some(self), vec![self.clone()], vec![plane_face], true)?;

        if keep == Keep::All {
            let pieces = clean_split_pieces(unpack_compound(&split_result)?)?;
            let out = pack_result_pieces(pieces, Some(self))?;
            return Ok((out, history));
        }

        let orig_type = self.shape_type();
        let parts = extract_split_parts(orig_type, &split_result)?;
        let mut tops = Vec::new();
        let mut bottoms = Vec::new();
        for part in parts {
            let center = piece_center_of_mass(&part)?;
            if plane.to_local_coords(center).z >= 0.0 {
                tops.push(part);
            } else {
                bottoms.push(part);
            }
        }

        let out = match keep {
            Keep::Top => assemble_split_side(orig_type, tops, self)?,
            Keep::Bottom => assemble_split_side(orig_type, bottoms, self)?,
            Keep::Both => {
                let top = assemble_split_side(orig_type, tops, self)?;
                let bottom = assemble_split_side(orig_type, bottoms, self)?;
                pack_result_pieces(vec![top, bottom], Some(self))?
            }
            Keep::All | Keep::Inside | Keep::Outside => unreachable!(),
        };
        Ok((out, history))
    }

    /// Split `self` by an infinite [`Plane`] and return `(top, bottom)` as
    /// separate shapes (`top` on `+plane.z_dir`, `bottom` on `-plane.z_dir`).
    pub fn split_by_plane_both(&self, plane: &Plane) -> Result<(Shape, Shape)> {
        if self.is_empty() {
            return Ok((Shape::empty_compound(), Shape::empty_compound()));
        }
        let plane_face = bounded_plane_face_for_shape(self, plane)?;
        let opts = default_bool_opts(None, true, false);
        let objects_comp = pack_shapes_to_compound([self])?;
        let tools_comp = pack_shapes_to_compound([&plane_face])?;
        let raw = algo_ffi::brep_splitter(&objects_comp, &tools_comp, &opts)
            .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
        let (split_result, _) =
            unpack_algo_result(raw, Some(self), vec![self.clone()], vec![plane_face], true)?;

        let orig_type = self.shape_type();
        let parts = extract_split_parts(orig_type, &split_result)?;
        let mut tops = Vec::new();
        let mut bottoms = Vec::new();
        for part in parts {
            let center = piece_center_of_mass(&part)?;
            if plane.to_local_coords(center).z >= 0.0 {
                tops.push(part);
            } else {
                bottoms.push(part);
            }
        }
        let top = assemble_split_side(orig_type, tops, self)?;
        let bottom = assemble_split_side(orig_type, bottoms, self)?;
        Ok((top, bottom))
    }

    // -----------------------------------------------------------------------
    // General Fuse (BOPAlgo_Builder) & Generic BOP (BOPAlgo_BOP)
    // -----------------------------------------------------------------------

    /// General Fuse (`BOPAlgo_Builder`) over `self` and `others`, partitioning
    /// overlapping regions into shared non-overlapping cells while preserving
    /// internal boundaries and respecting [`SkipClean::should_clean`].
    pub fn general_fuse<I, S>(&self, others: I) -> Result<Shape>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        self.general_fuse_with_history(others)
            .map(|(shape, _)| shape)
    }

    /// General Fuse (`BOPAlgo_Builder`) returning `(result, history)`,
    /// respecting [`SkipClean::should_clean`].
    pub fn general_fuse_with_history<I, S>(&self, others: I) -> Result<(Shape, ShapeHistory)>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        let opts = default_bool_opts(None, true, SkipClean::should_clean());
        self.general_fuse_with_options(others, opts)
    }

    /// General Fuse (`BOPAlgo_Builder`) with explicit [`BoolOpOptions`].
    pub fn general_fuse_with_options<I, S>(
        &self,
        others: I,
        opts: BoolOpOptions,
    ) -> Result<(Shape, ShapeHistory)>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        let extra = collect_non_empty_shapes(others);
        let mut args = Vec::with_capacity(extra.len() + 1);
        if !self.is_empty() {
            args.push(self.clone());
        }
        args.extend(extra.iter().cloned());

        match args.len() {
            0 => Ok(empty_with_history(Vec::new(), Vec::new())),
            1 => {
                let only = args.into_iter().next().unwrap();
                let shape = if opts.simplify_result {
                    clean_if_enabled(only.clone())?
                } else {
                    only.clone()
                };
                Ok((
                    shape,
                    ShapeHistory::empty().with_inputs(vec![only], Vec::new()),
                ))
            }
            _ => {
                let args_comp = pack_shapes_to_compound(&args)?;
                let raw = algo_ffi::bop_general_fuse(&args_comp, &opts)
                    .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
                let before = if self.is_empty() {
                    Vec::new()
                } else {
                    vec![self.clone()]
                };
                unpack_algo_result(raw, Some(self), before, extra, true)
            }
        }
    }

    /// Execute a generic OCCT `BOPAlgo_Operation` (`Common`, `Fuse`, `Cut`,
    /// `Cut21`, `Section`) between `self` and `tools`, respecting
    /// [`SkipClean::should_clean`].
    pub fn bop_op<I, S>(&self, tools: I, op: BopOperation) -> Result<Shape>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        self.bop_op_with_history(tools, op).map(|(shape, _)| shape)
    }

    /// Execute a generic OCCT `BOPAlgo_Operation` returning `(result, history)`,
    /// respecting [`SkipClean::should_clean`].
    pub fn bop_op_with_history<I, S>(
        &self,
        tools: I,
        op: BopOperation,
    ) -> Result<(Shape, ShapeHistory)>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        let opts = default_bool_opts(None, true, SkipClean::should_clean());
        self.bop_op_with_options(tools, op, opts)
    }

    /// Execute a generic OCCT `BOPAlgo_Operation` with explicit
    /// [`BoolOpOptions`].
    pub fn bop_op_with_options<I, S>(
        &self,
        tools: I,
        op: BopOperation,
        opts: BoolOpOptions,
    ) -> Result<(Shape, ShapeHistory)>
    where
        I: IntoIterator<Item = S>,
        S: ShapeInput,
    {
        if op == BopOperation::Unknown {
            return Err(B123dError::invalid_argument(
                "BopOperation::Unknown cannot be executed",
            ));
        }

        let tool_list = collect_non_empty_shapes(tools);
        match (self.is_empty(), tool_list.is_empty(), op) {
            (_, _, BopOperation::Unknown) => {
                return Err(B123dError::invalid_argument(
                    "BOP operation must not be Unknown",
                ));
            }
            (true, true, _) => return Ok(empty_with_history(Vec::new(), Vec::new())),
            (true, false, BopOperation::Common | BopOperation::Cut | BopOperation::Section) => {
                return Ok(empty_with_history(Vec::new(), tool_list));
            }
            (false, true, BopOperation::Common | BopOperation::Cut21 | BopOperation::Section) => {
                return Ok(empty_with_history(vec![self.clone()], Vec::new()));
            }
            (false, true, BopOperation::Fuse | BopOperation::Cut) => {
                let shape = if opts.simplify_result {
                    clean_if_enabled(self.clone())?
                } else {
                    self.clone()
                };
                return Ok((
                    shape,
                    ShapeHistory::empty().with_inputs(vec![self.clone()], Vec::new()),
                ));
            }
            (true, false, BopOperation::Fuse | BopOperation::Cut21) => {
                let mut shape = pack_result_pieces(tool_list.clone(), None)?;
                if opts.simplify_result {
                    shape = clean_if_enabled(shape)?;
                }
                return Ok((
                    shape,
                    ShapeHistory::empty().with_inputs(Vec::new(), tool_list),
                ));
            }
            (false, false, _) => {}
        }

        let objects_comp = pack_shapes_to_compound([self])?;
        let tools_comp = pack_shapes_to_compound(&tool_list)?;
        let op_code = op.to_occt_int() as u8;
        let raw = algo_ffi::bop_builder_op(&objects_comp, &tools_comp, op_code, &opts)
            .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
        unpack_algo_result(raw, Some(self), vec![self.clone()], tool_list, true)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape_core::compound_direct_children;
    use crate::types::{AnyShape, Compound, Edge, Face, Solid, Vertex};

    fn make_box(p1: [f64; 3], p2: [f64; 3]) -> Shape {
        Shape::from_raw(brep_builder::make_box_two_pts(&p1, &p2).expect("make_box_two_pts"))
    }

    fn make_rect_face_xy(x0: f64, y0: f64, x1: f64, y1: f64, z: f64) -> Shape {
        let pts = [x0, y0, z, x1, y0, z, x1, y1, z, x0, y1, z];
        let wire = brep_builder::make_polygon(&pts, true).expect("make_polygon");
        Shape::from_raw(brep_builder::make_face_from_wire(&wire, true).expect("make_face"))
    }

    fn make_rect_face_xz(x0: f64, z0: f64, x1: f64, z1: f64, y: f64) -> Shape {
        let pts = [x0, y, z0, x1, y, z0, x1, y, z1, x0, y, z1];
        let wire = brep_builder::make_polygon(&pts, true).expect("make_polygon");
        Shape::from_raw(brep_builder::make_face_from_wire(&wire, true).expect("make_face"))
    }

    fn volume(shape: &Shape) -> f64 {
        if shape.is_empty() {
            return 0.0;
        }
        topo_ds::shape_volume_props(shape.as_occt())
            .expect("volume_props")
            .mass
    }

    fn area(shape: &Shape) -> f64 {
        if shape.is_empty() {
            return 0.0;
        }
        topo_ds::shape_surface_props(shape.as_occt())
            .expect("surface_props")
            .mass
    }

    fn length(shape: &Shape) -> f64 {
        if shape.is_empty() {
            return 0.0;
        }
        topo_ds::shape_linear_props(shape.as_occt())
            .expect("linear_props")
            .mass
    }

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected} ± {tol}, got {actual} (diff = {})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn default_bool_opts_defaults_and_clamping() {
        let opts = default_bool_opts(None, true, true);
        assert_eq!(opts.fuzzy_value, 0.0);
        assert!(opts.parallel);
        assert!(opts.non_destructive);
        assert_eq!(opts.glue_mode, brep_algo::glue_mode::OFF);
        assert!(opts.simplify_result);
        assert!(opts.fill_history);
        assert!(opts.check_inverted);

        let neg = default_bool_opts(Some(-1e-3), false, false);
        assert_eq!(neg.fuzzy_value, 0.0);
        assert!(!neg.parallel);
        assert!(!neg.simplify_result);

        let pos = default_bool_opts(Some(1e-4), true, false);
        assert_eq!(pos.fuzzy_value, 1e-4);
    }

    #[test]
    fn shape_lifecycle_validation_packing_and_input_trait() {
        let mut b1 = make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
        b1.label = "box1".into();
        let b2 = make_box([10.0, 0.0, 0.0], [20.0, 10.0, 10.0]);

        assert!(b1.is_valid());
        assert!(!Shape::null().is_valid());
        assert!(Shape::empty_compound().is_valid());
        assert!(b1.fix().unwrap().is_valid());
        assert!(Shape::null().fix().is_err());

        let faces = extract_subshapes(&b1, ShapeType::Face).unwrap();
        assert_eq!(faces.len(), 6);
        assert!(faces[0].topo_parent().unwrap().is_same(&b1));

        // Pack, unpack, and unwrap compound helpers.
        let nested = make_compound_from_shapes([&b1]).unwrap();
        let outer = make_compound_from_shapes([&nested, &b2]).unwrap();
        assert_eq!(compound_direct_children(&outer).unwrap().len(), 2);
        assert_eq!(unpack_compound(&outer).unwrap().len(), 2);

        let single_wrapped = make_compound_from_shapes([&b1]).unwrap();
        let unwrapped = unwrap_compound(single_wrapped).unwrap();
        assert_eq!(unwrapped.shape_type(), ShapeType::Solid);

        let raw_comp = pack_shapes_to_compound([&b1, &b2]).unwrap();
        assert_eq!(topo_ds::compound_nb_children(&raw_comp), 2);

        // ShapeInput works across typed wrappers and AnyShape.
        let solid2 = Solid::try_from(b2.clone()).unwrap();
        let any2 = AnyShape::from_shape(b2.clone()).unwrap();
        let fused_from_solid = b1.fuse(&solid2).unwrap();
        let fused_from_any = b1.fuse(&any2).unwrap();
        assert_close(volume(&fused_from_solid), 2000.0, 1e-4);
        assert_close(volume(&fused_from_any), 2000.0, 1e-4);
        assert_eq!(fused_from_solid.label, "box1");
    }

    #[test]
    fn fuse_cut_common_and_skip_clean() {
        let b1 = make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
        let b2 = make_box([10.0, 0.0, 0.0], [20.0, 10.0, 10.0]);
        let b_mid = make_box([5.0, 0.0, 0.0], [15.0, 10.0, 10.0]);

        // Adjacent boxes fused with default cleaning: 6 unified faces.
        let (fused_clean, fuse_hist) = b1.fuse_with_history(&b2).unwrap();
        assert!(fused_clean.is_valid());
        assert_close(volume(&fused_clean), 2000.0, 1e-4);
        assert_eq!(
            fused_clean
                .extract_subshapes(ShapeType::Face)
                .unwrap()
                .len(),
            6
        );
        assert!(!fuse_hist.is_null());

        // Inside SkipClean: internal seam edges remain (10 faces on the two fused boxes).
        let uncleaned = {
            let _guard = SkipClean::enter();
            assert!(!SkipClean::should_clean());
            let f = b1.fuse(&b2).unwrap();
            assert_eq!(f.extract_subshapes(ShapeType::Face).unwrap().len(), 10);
            // `clean()` also respects SkipClean.
            let still_dirty = f.clean().unwrap();
            assert_eq!(
                still_dirty
                    .extract_subshapes(ShapeType::Face)
                    .unwrap()
                    .len(),
                10
            );
            f
        };
        assert!(SkipClean::should_clean());
        let (cleaned_after, clean_hist) = uncleaned.clean_with_history().unwrap();
        assert_eq!(
            cleaned_after
                .extract_subshapes(ShapeType::Face)
                .unwrap()
                .len(),
            6
        );
        assert!(!clean_hist.is_null());

        // Cut and common.
        let (cut_res, cut_hist) = b1.cut_with_history(&b_mid).unwrap();
        assert_close(volume(&cut_res), 500.0, 1e-4);
        assert!(!cut_hist.is_null());

        let (common_res, common_hist) = b1.common_with_history(&b_mid).unwrap();
        assert_close(volume(&common_res), 500.0, 1e-4);
        assert!(!common_hist.is_null());

        // Cutting a shape completely away yields empty compound.
        let gone = b1.cut(&b1).unwrap();
        assert!(gone.is_empty());

        // Disjoint common yields empty compound.
        let far = make_box([100.0, 0.0, 0.0], [110.0, 10.0, 10.0]);
        assert!(b1.common(&far).unwrap().is_empty());
    }

    #[test]
    fn fuse_cut_common_many_and_empty_identities() {
        let b1 = make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
        let b2 = make_box([10.0, 0.0, 0.0], [20.0, 10.0, 10.0]);
        let b3 = make_box([20.0, 0.0, 0.0], [30.0, 10.0, 10.0]);

        let fused = b1.fuse_many([&b2, &b3]).unwrap();
        assert_close(volume(&fused), 3000.0, 1e-4);
        assert_eq!(fused.extract_subshapes(ShapeType::Face).unwrap().len(), 6);

        let cut = fused.cut_many([&b1, &b3]).unwrap();
        assert_close(volume(&cut), 1000.0, 1e-4);

        let common_both = fused.common_many([&b1, &b3]).unwrap();
        assert_close(volume(&common_both), 2000.0, 1e-4);

        // Empty identity laws.
        let empty = Shape::empty_compound();
        assert_close(volume(&empty.fuse(&b1).unwrap()), 1000.0, 1e-4);
        assert_close(volume(&b1.fuse(&empty).unwrap()), 1000.0, 1e-4);
        assert!(empty.cut(&b1).unwrap().is_empty());
        assert_close(volume(&b1.cut(&empty).unwrap()), 1000.0, 1e-4);
        assert!(empty.common(&b1).unwrap().is_empty());
        assert!(b1.common(&empty).unwrap().is_empty());
    }

    #[test]
    fn intersect_dimensions_plane_and_axis() {
        let cube = make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);

        // 3D ∩ Plane -> 2D cross-section Face of area 100.
        let mid_plane = Plane::xy().offset(5.0);
        let slice_face = cube.intersect_with_plane(&mid_plane).unwrap();
        assert_eq!(slice_face.shape_type(), ShapeType::Face);
        assert_close(area(&slice_face), 100.0, 1e-4);

        // 3D ∩ Axis -> 1D Edge segment of length 10.
        let ray = Axis::new((5.0, 5.0, -20.0), Vector::Z).unwrap();
        let seg = cube.intersect_with_axis(&ray).unwrap();
        assert_eq!(seg.shape_type(), ShapeType::Edge);
        assert_close(length(&seg), 10.0, 1e-4);

        // 2D ∩ 2D crossing faces -> crossing Edge of length 10.
        let f_xy = make_rect_face_xy(0.0, 0.0, 10.0, 10.0, 5.0);
        let f_xz = make_rect_face_xz(0.0, 0.0, 10.0, 10.0, 5.0);
        let crossing = f_xy.intersect(&f_xz).unwrap();
        assert_eq!(crossing.shape_type(), ShapeType::Edge);
        assert_close(length(&crossing), 10.0, 1e-4);

        // 2D ∩ Axis piercing -> Vertex at (5, 5, 5).
        let hit_v = f_xy.intersect_with_axis(&ray).unwrap();
        assert_eq!(hit_v.shape_type(), ShapeType::Vertex);
        let hit_pt = topo_ds::vertex_point(hit_v.as_occt()).unwrap();
        assert_close(hit_pt[0], 5.0, 1e-5);
        assert_close(hit_pt[1], 5.0, 1e-5);
        assert_close(hit_pt[2], 5.0, 1e-5);

        // 1D ∩ 1D crossing edges -> Vertex at (5, 5, 0).
        let e1 = Shape::from_raw(
            brep_builder::make_edge_two_pts(&[0.0, 5.0, 0.0], &[10.0, 5.0, 0.0]).unwrap(),
        );
        let e2 = Shape::from_raw(
            brep_builder::make_edge_two_pts(&[5.0, 0.0, 0.0], &[5.0, 10.0, 0.0]).unwrap(),
        );
        let cross_v = e1.intersect(&e2).unwrap();
        assert_eq!(cross_v.shape_type(), ShapeType::Vertex);

        // 1D ∩ Plane piercing -> Vertex.
        let vert_edge = Shape::from_raw(
            brep_builder::make_edge_two_pts(&[3.0, 4.0, 0.0], &[3.0, 4.0, 10.0]).unwrap(),
        );
        let pierce_v = vert_edge.intersect_with_plane(&mid_plane).unwrap();
        assert_eq!(pierce_v.shape_type(), ShapeType::Vertex);
        let pierce_pt = topo_ds::vertex_point(pierce_v.as_occt()).unwrap();
        assert_close(pierce_pt[2], 5.0, 1e-5);

        // 0D ∩ Plane / Axis / Solid.
        let v_in = Vertex::from_raw(brep_builder::make_vertex(5.0, 5.0, 5.0).unwrap());
        let v_out = Vertex::from_raw(brep_builder::make_vertex(50.0, 5.0, 5.0).unwrap());
        assert!(!cube.intersect(&v_in).unwrap().is_empty());
        assert!(cube.intersect(&v_out).unwrap().is_empty());
        assert!(!v_in.intersect_with_plane(&mid_plane).unwrap().is_empty());
        assert!(!v_in.intersect_with_axis(&ray).unwrap().is_empty());
        assert!(v_out.intersect_with_axis(&ray).unwrap().is_empty());

        // Silence unused type import warnings while verifying Face/Edge/Compound.
        let _ = (
            Face::try_from(f_xy).unwrap(),
            Edge::try_from(e1).unwrap(),
            Compound::empty(),
        );
    }

    #[test]
    fn section_split_general_fuse_and_bop_op() {
        let cube = make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
        let cut_plane = Plane::xy().offset(4.0);

        // Section plane -> perimeter length 40.
        let sec = cube.section_plane(&cut_plane).unwrap();
        assert_close(length(&sec), 40.0, 1e-4);

        // Split by plane: top has z in [4, 10] (vol 600), bottom has z in [0, 4] (vol 400).
        let top = cube.split_by_plane(&cut_plane, Keep::Top).unwrap();
        let bottom = cube.split_by_plane(&cut_plane, Keep::Bottom).unwrap();
        let all = cube.split_by_plane(&cut_plane, Keep::All).unwrap();
        let (top2, bottom2) = cube.split_by_plane_both(&cut_plane).unwrap();
        assert_close(volume(&top), 600.0, 1e-4);
        assert_close(volume(&bottom), 400.0, 1e-4);
        assert_close(volume(&top2), 600.0, 1e-4);
        assert_close(volume(&bottom2), 400.0, 1e-4);
        assert_eq!(unpack_compound(&all).unwrap().len(), 2);
        assert!(cube.split_by_plane(&cut_plane, Keep::Inside).is_err());

        // Split planar face by plane preserves both coplanar halves even with cleaning enabled.
        let flat = make_rect_face_xy(0.0, 0.0, 10.0, 10.0, 0.0);
        let yz_mid = Plane::yz().offset(5.0);
        let split_faces = flat.split_by_plane(&yz_mid, Keep::All).unwrap();
        assert_eq!(unpack_compound(&split_faces).unwrap().len(), 2);

        // Split by face tool.
        let cutter_face = make_rect_face_xy(-5.0, -5.0, 15.0, 15.0, 4.0);
        let (ft, fb) = cube.split_by_shape_both(&cutter_face).unwrap();
        assert_close(volume(&ft) + volume(&fb), 1000.0, 1e-4);
        assert!((volume(&ft) - 600.0).abs() < 1e-3 || (volume(&fb) - 600.0).abs() < 1e-3);

        // General fuse of two overlapping boxes produces 3 non-overlapping cells.
        let b_shift = make_box([5.0, 0.0, 0.0], [15.0, 10.0, 10.0]);
        let (gf, gf_hist) = cube.general_fuse_with_history([&b_shift]).unwrap();
        assert_eq!(unpack_compound(&gf).unwrap().len(), 3);
        assert_close(volume(&gf), 1500.0, 1e-4);
        assert!(!gf_hist.is_null());

        // Generic BOP operations.
        let bop_fuse = cube.bop_op([&b_shift], BopOperation::Fuse).unwrap();
        assert_close(volume(&bop_fuse), 1500.0, 1e-4);
        let bop_cut = cube.bop_op([&b_shift], BopOperation::Cut).unwrap();
        assert_close(volume(&bop_cut), 500.0, 1e-4);
        let bop_cut21 = cube.bop_op([&b_shift], BopOperation::Cut21).unwrap();
        assert_close(volume(&bop_cut21), 500.0, 1e-4);
        let bop_common = cube.bop_op([&b_shift], BopOperation::Common).unwrap();
        assert_close(volume(&bop_common), 500.0, 1e-4);
        let bop_sec = cube.bop_op([&b_shift], BopOperation::Section).unwrap();
        assert!(!bop_sec.is_empty());
        assert!(cube.bop_op([&b_shift], BopOperation::Unknown).is_err());
    }
}
