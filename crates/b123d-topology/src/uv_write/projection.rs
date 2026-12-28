//! Wire, edge, polygon, and text projection onto arbitrary parametric surfaces
//! using [`super::UvFrame`], [`super::ConeSector`], [`super::Run`],
//! [`super::VertexPool`], seam splitting/wrapping, and 3D edge reconstruction
//! via OCCT `Geom_BSplineCurve`.
//!
//! Completes the projection layer mirroring upstream
//! `build123d/topology/uv_write.py` (`write_edge`, `write_wire`, `_lift_edge`,
//! `_seam_cutters`, `_in_range`, `_affine_image`, `_conic_image`, and seam-aware
//! loop assembly).

use std::path::Path;

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{FontStyle, GeomType, ShapeOrientation, ShapeType, TextAlign};
use b123d_core::geometry::{Location, Matrix, Vector};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_builder;
use b123d_occt_sys::geom;
use b123d_occt_sys::topo_ds;
use b123d_text::{occt_render_text_by_name, occt_render_text_by_path};

use crate::types::{Edge, Shape, Wire};

use super::{
    chain_runs, periods_crossed, Period, Run, UvFrame, UvMapping, VertexPool, ON_LINE_TOL,
    SAME_POINT_TOL,
};

/// Maximum number of adaptive refinement doublings when lifting curved edges
/// onto non-affine surfaces (matches upstream `_lift_edge` loop of 8 rounds).
const MAX_LIFT_REFINEMENTS: usize = 8;

/// Initial subdivision count when adaptively lifting an edge onto UV space.
const INITIAL_LIFT_SEGMENTS: usize = 8;

// ---------------------------------------------------------------------------
// Projection output types
// ---------------------------------------------------------------------------

/// A single reconstructed 3D edge projected onto a surface together with its
/// UV-space polyline and measured 3D approximation error.
#[derive(Clone, Debug)]
pub struct ProjectedEdge {
    /// Reconstructed 3D edge on the target surface.
    pub edge: Edge,
    /// Ordered `(u, v)` parameter samples along the projected curve.
    pub uv_points: Vec<(f64, f64)>,
    /// Maximum midpoint 3D deviation measured against `S(u, v)` (meters/units).
    pub max_error_3d: f64,
    /// `true` if the curve was reconstructed as an exact straight 3D line.
    pub is_line: bool,
}

/// Result of projecting 2D text outlines onto a surface through a [`UvFrame`].
#[derive(Clone, Debug)]
pub struct ProjectedText {
    /// Projected 3D wires (split at surface seams where needed).
    pub wires: Vec<Wire>,
    /// Flattened list of all projected 3D edges across `wires`.
    pub edges: Vec<Edge>,
    /// Original rendered text string.
    pub text: String,
    /// Requested font size.
    pub font_size: f64,
}

/// Parameters of an ellipse (or circle) produced by transforming a 2D conic
/// through an affine [`Matrix`] via SVD (port of upstream `uv_write._conic_image`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AffineConicImage {
    /// Transformed conic center `(cx, cy, 0)`.
    pub center: Vector,
    /// Transformed major unit axis direction in XY.
    pub major_axis: Vector,
    /// Transformed minor unit axis direction in XY.
    pub minor_axis: Vector,
    /// Semi-major radius (`>= minor_radius`).
    pub major_radius: f64,
    /// Semi-minor radius.
    pub minor_radius: f64,
    /// Transformed parameter start angle.
    pub first_param: f64,
    /// Transformed parameter end angle.
    pub last_param: f64,
    /// `true` if the affine map reversed the conic orientation (reflected).
    pub reversed: bool,
}

// ---------------------------------------------------------------------------
// Exact 2D affine conic transformation (SVD)
// ---------------------------------------------------------------------------

/// Compute the exact affine image of a 2D circle or ellipse `(center, x_dir,
/// y_dir, major, minor)` over `[first, last]` under `map` using SVD.
///
/// Mirrors upstream `uv_write._conic_image`: decomposes `L = map * C` into
/// `left * diag(scales) * right` so semi-axes, principal directions, and
/// shifted/reversed parameter bounds are exact.
#[allow(clippy::too_many_arguments)]
pub fn affine_map_conic_axes(
    map: &Matrix,
    center: Vector,
    x_dir: Vector,
    y_dir: Vector,
    major: f64,
    minor: f64,
    first: f64,
    last: f64,
) -> Result<AffineConicImage> {
    let xu = x_dir.try_normalized()? * major;
    let yv = y_dir.try_normalized()? * minor;
    let img_center = map.transform_point(Vector::new(center.x, center.y, 0.0));

    let circle_to_conic = Matrix::from_rows_3x4([
        [xu.x, yv.x, 0.0, 0.0],
        [xu.y, yv.y, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]);
    let (left, scales, right) = map.multiply(circle_to_conic).svd();
    let handed = if left.data[(2, 2)] > 0.0 { 1.0 } else { -1.0 };

    let major_axis = Vector::new(left.data[(0, 0)], left.data[(1, 0)], 0.0)
        .try_normalized()
        .unwrap_or(Vector::X);
    let minor_axis = Vector::new(left.data[(0, 1)], left.data[(1, 1)], 0.0) * handed;
    let minor_axis = minor_axis.try_normalized().unwrap_or(Vector::Y);

    let r00 = right.data[(0, 0)];
    let r01 = right.data[(0, 1)];
    let r10 = right.data[(1, 0)] * handed;
    let r11 = right.data[(1, 1)] * handed;
    let rotation = r10.atan2(r00);
    let det = r00 * r11 - r01 * r10;

    let (first_param, last_param, reversed) = if det > 0.0 {
        (first + rotation, last + rotation, false)
    } else {
        (first - rotation, last - rotation, true)
    };

    Ok(AffineConicImage {
        center: Vector::new(img_center.x, img_center.y, 0.0),
        major_axis,
        minor_axis,
        major_radius: scales.x,
        minor_radius: scales.y,
        first_param,
        last_param,
        reversed,
    })
}

// ---------------------------------------------------------------------------
// UV-plane seam crossing, wrapping & orientation utilities
// ---------------------------------------------------------------------------

/// Compute all interior seam crossing parameters along a UV segment `(a, b)`
/// for every periodic direction in `periods`, sorted ascending in `(0, 1)`.
///
/// Uses [`super::periods_crossed`] so endpoints merely touching a seam within
/// `1e-9` are not counted as crossings.
pub fn seam_crossings_on_segment(a: (f64, f64), b: (f64, f64), periods: &[Period]) -> Vec<f64> {
    let mut ts = Vec::new();
    for p in periods {
        let (p0, p1) = if p.is_u() { (a.0, b.0) } else { (a.1, b.1) };
        let (lo, hi) = if p0 <= p1 { (p0, p1) } else { (p1, p0) };
        if (p1 - p0).abs() <= ON_LINE_TOL {
            continue;
        }
        for k in periods_crossed(lo - p.start, hi - p.start, p.period) {
            let seam = p.start + (k as f64) * p.period;
            let t = (seam - p0) / (p1 - p0);
            if t > 1e-9 && t < 1.0 - 1e-9 {
                ts.push(t);
            }
        }
    }
    ts.sort_by(f64::total_cmp);
    ts.dedup_by(|x, y| (*x - *y).abs() <= 1e-9);
    ts
}

/// Split a UV polyline wherever any segment crosses a surface seam line,
/// returning contiguous sub-polylines shifted into each period's fundamental
/// interval `[start, start + period]`.
pub fn split_uv_polyline_at_seams(uvs: &[(f64, f64)], periods: &[Period]) -> Vec<Vec<(f64, f64)>> {
    if uvs.len() < 2 {
        return Vec::new();
    }
    if periods.is_empty() {
        return vec![uvs.to_vec()];
    }

    let mut pieces: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut current: Vec<(f64, f64)> = vec![uvs[0]];

    for pair in uvs.windows(2) {
        let a = pair[0];
        let b = pair[1];
        let crossings = seam_crossings_on_segment(a, b, periods);
        if crossings.is_empty() {
            current.push(b);
            continue;
        }
        for t in crossings {
            let hit = (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
            current.push(hit);
            if current.len() >= 2 {
                pieces.push(wrap_polyline_in_range(&current, periods));
            }
            current = vec![hit];
        }
        current.push(b);
    }

    if current.len() >= 2 {
        pieces.push(wrap_polyline_in_range(&current, periods));
    }
    pieces
}

/// Shift an entire continuous UV polyline by whole integer periods so its
/// midpoint lies inside each periodic direction's `[start, start + period)`.
pub fn wrap_polyline_in_range(uvs: &[(f64, f64)], periods: &[Period]) -> Vec<(f64, f64)> {
    if uvs.is_empty() || periods.is_empty() {
        return uvs.to_vec();
    }
    let n = uvs.len() as f64;
    let mid = (
        uvs.iter().map(|p| p.0).sum::<f64>() / n,
        uvs.iter().map(|p| p.1).sum::<f64>() / n,
    );
    let mut du = 0.0;
    let mut dv = 0.0;
    for p in periods {
        if p.is_u() {
            let k = ((mid.0 - p.start) / p.period).floor();
            du -= k * p.period;
        } else if p.is_v() {
            let k = ((mid.1 - p.start) / p.period).floor();
            dv -= k * p.period;
        }
    }
    uvs.iter().map(|&(u, v)| (u + du, v + dv)).collect()
}

/// Wrap a single `(u, v)` coordinate into `[start, start + period)` for every
/// periodic direction in `periods`.
#[inline]
pub fn wrap_uv_in_range(uv: (f64, f64), periods: &[Period]) -> (f64, f64) {
    let (mut u, mut v) = uv;
    for p in periods {
        if p.is_u() {
            u = (u - p.start).rem_euclid(p.period) + p.start;
            if u >= p.start + p.period {
                u = p.start;
            }
        } else if p.is_v() {
            v = (v - p.start).rem_euclid(p.period) + p.start;
            if v >= p.start + p.period {
                v = p.start;
            }
        }
    }
    (u, v)
}

/// Twice the signed area enclosed by a closed UV-plane polyline (positive when
/// counter-clockwise, negative when clockwise).
///
/// Mirrors upstream `uv_write._signed_area`.
pub fn signed_area_uv(points: &[(f64, f64)]) -> f64 {
    if points.len() < 3 {
        return 0.0;
    }
    points
        .iter()
        .enumerate()
        .map(|(i, &(ax, ay))| {
            let (bx, by) = points[(i + 1) % points.len()];
            ax * by - bx * ay
        })
        .sum()
}

/// Return `true` if a closed UV-plane polyline winds clockwise.
#[inline]
pub fn is_clockwise_uv(points: &[(f64, f64)]) -> bool {
    signed_area_uv(points) < 0.0
}

/// Chain directed [`Run`]s into closed loops using [`super::chain_runs`] and
/// return each loop along with its signed orientation (`true` = CCW outer loop).
pub fn chain_projected_runs(runs: Vec<Run>) -> Result<Vec<(Vec<Run>, bool)>> {
    let loops = chain_runs(runs)?;
    let mut out = Vec::with_capacity(loops.len());
    for loop_runs in loops {
        let pts: Vec<(f64, f64)> = loop_runs.iter().map(|r| (r.start.x, r.start.y)).collect();
        let is_ccw = signed_area_uv(&pts) >= 0.0;
        out.push((loop_runs, is_ccw));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Adaptive curve lifting (flat XY -> UV space)
// ---------------------------------------------------------------------------

/// Adaptively lift a flat XY curve evaluator `xy_at(t)` (`t ∈ [t0, t1]`) onto
/// `frame`'s `(u, v)` space, checking for periodic jumps (poles) and verifying
/// midpoint 3D surface error `<= frame.tolerance`.
///
/// Mirrors upstream `UVFrame._lift_edge`.
pub fn lift_curve_adaptive<F>(
    frame: &UvFrame,
    t0: f64,
    t1: f64,
    xy_at: F,
) -> Result<Vec<(f64, f64)>>
where
    F: Fn(f64) -> Result<(f64, f64)>,
{
    let periods = frame.periods();

    // Fast path for affine mappings (planes & cylinders): uniform sampling is
    // exact for lines and high-accuracy for curves without pole jumps.
    if matches!(frame.mapping, UvMapping::Affine(_)) {
        let mut segments = INITIAL_LIFT_SEGMENTS;
        for _ in 0..MAX_LIFT_REFINEMENTS {
            let mut uvs = Vec::with_capacity(segments + 1);
            for i in 0..=segments {
                let t = t0 + (t1 - t0) * (i as f64 / segments as f64);
                let (x, y) = xy_at(t)?;
                uvs.push(frame.to_uv(x, y)?);
            }
            let max_err = max_lift_midpoint_error(frame, t0, t1, &uvs, &xy_at)?;
            if max_err <= frame.tolerance {
                return Ok(uvs);
            }
            segments *= 2;
        }
        // Final pass returned with best accuracy.
        let mut uvs = Vec::with_capacity(segments + 1);
        for i in 0..=segments {
            let t = t0 + (t1 - t0) * (i as f64 / segments as f64);
            let (x, y) = xy_at(t)?;
            uvs.push(frame.to_uv(x, y)?);
        }
        return Ok(uvs);
    }

    // Non-affine mappings (cone sector, sphere azimuthal, geodesic exponential).
    let mut segments = INITIAL_LIFT_SEGMENTS;
    let mut last_error = f64::INFINITY;
    let mut had_jump = false;

    for _ in 0..MAX_LIFT_REFINEMENTS {
        let mut uvs = Vec::with_capacity(segments + 1);
        for i in 0..=segments {
            let t = t0 + (t1 - t0) * (i as f64 / segments as f64);
            let (x, y) = xy_at(t)?;
            uvs.push(frame.to_uv(x, y)?);
        }

        had_jump = has_period_jump(&uvs, &periods);
        last_error = max_lift_midpoint_error(frame, t0, t1, &uvs, &xy_at)?;
        if last_error <= frame.tolerance && !had_jump {
            return Ok(uvs);
        }
        segments *= 2;
    }

    if had_jump {
        return Err(B123dError::invalid_geometry(
            "the map jumps along an edge of the shape: it surrounds a pole of the face, \
             or reaches the far side of the surface",
        ));
    }
    Err(B123dError::invalid_geometry(format!(
        "the image of an edge is still {last_error:.3e} from the mapped curve, \
         over the tolerance of {}",
        frame.tolerance
    )))
}

/// Lift an OCCT planar [`Edge`] (on `Plane.XY`) into `(u, v)` parameter samples.
pub fn lift_edge_to_uv(frame: &UvFrame, edge: &Edge) -> Result<Vec<(f64, f64)>> {
    let occt = edge.try_as_occt()?;
    let curve = geom::edge_geom_curve(occt).map_err(B123dError::occt)?;
    let [t0, t1] = geom::edge_curve_bounds(occt).map_err(B123dError::occt)?;
    let curve_type = GeomType::from_occt_curve_int(geom::edge_curve_type(occt).unwrap_or(0))
        .unwrap_or(GeomType::Other);

    // Exact 2-point fast path for straight lines under affine maps.
    if curve_type == GeomType::Line && matches!(frame.mapping, UvMapping::Affine(_)) {
        let p0 = geom::geom_curve_value(&curve, t0).map_err(B123dError::occt)?;
        let p1 = geom::geom_curve_value(&curve, t1).map_err(B123dError::occt)?;
        let uv0 = frame.to_uv(p0[0], p0[1])?;
        let uv1 = frame.to_uv(p1[0], p1[1])?;
        let mut out = vec![uv0, uv1];
        if edge.shape_orientation() == ShapeOrientation::Reversed {
            out.reverse();
        }
        return Ok(out);
    }

    let mut uvs = lift_curve_adaptive(frame, t0, t1, |t| {
        let p = geom::geom_curve_value(&curve, t).map_err(B123dError::occt)?;
        Ok((p[0], p[1]))
    })?;
    if edge.shape_orientation() == ShapeOrientation::Reversed {
        uvs.reverse();
    }
    Ok(uvs)
}

// ---------------------------------------------------------------------------
// 3D edge reconstruction via OCCT BSpline curves
// ---------------------------------------------------------------------------

/// Reconstruct a 3D [`Edge`] on `frame`'s surface from a continuous UV polyline,
/// using an exact straight line when collinear within `frame.tolerance` and an
/// OCCT `Geom_BSplineCurve` otherwise.
pub fn reconstruct_3d_edge_from_uv(
    frame: &UvFrame,
    uv_points: &[(f64, f64)],
) -> Result<ProjectedEdge> {
    if uv_points.len() < 2 {
        return Err(B123dError::invalid_argument(
            "cannot reconstruct 3D edge from fewer than 2 UV points",
        ));
    }

    let mut pts_3d = Vec::with_capacity(uv_points.len());
    for &(u, v) in uv_points {
        pts_3d.push(frame.eval_point(u, v)?);
    }

    // Check if the 3D curve is a straight line within tolerance (e.g. planar
    // lines or cylindrical generatrices).
    let p_start = pts_3d[0];
    let p_end = *pts_3d.last().unwrap();
    let chord = p_end - p_start;
    let chord_len = chord.length();
    if chord_len <= TOLERANCE * 1e-3 {
        return Err(B123dError::invalid_geometry(
            "projected edge collapsed to zero length",
        ));
    }

    let is_straight = pts_3d[1..pts_3d.len() - 1].iter().all(|&p| {
        let proj = (p - p_start).dot(chord) / (chord_len * chord_len);
        let closest = p_start + chord * proj.clamp(0.0, 1.0);
        (p - closest).length() <= frame.tolerance
    });

    if is_straight {
        // Double-check midpoint directly on the surface so curved arcs aren't
        // falsely linearized when only 2 UV samples were passed.
        let mid_uv = (
            0.5 * (uv_points[0].0 + uv_points[uv_points.len() - 1].0),
            0.5 * (uv_points[0].1 + uv_points[uv_points.len() - 1].1),
        );
        let mid_surf = frame.eval_point(mid_uv.0, mid_uv.1)?;
        let mid_chord = (p_start + p_end) * 0.5;
        let mid_err = (mid_surf - mid_chord).length();
        if mid_err <= frame.tolerance {
            let raw = brep_builder::make_edge_two_pts(
                &[p_start.x, p_start.y, p_start.z],
                &[p_end.x, p_end.y, p_end.z],
            )
            .map_err(B123dError::occt)?;
            return Ok(ProjectedEdge {
                edge: Edge::from_raw_checked(raw)?,
                uv_points: uv_points.to_vec(),
                max_error_3d: mid_err,
                is_line: true,
            });
        }
    }

    // Subdivide sparse UV polylines (e.g., 2-point affine circle/line that bends
    // on a cylinder) before fitting the 3D BSpline curve.
    let mut dense_uvs = uv_points.to_vec();
    let mut max_err = f64::INFINITY;
    for _ in 0..MAX_LIFT_REFINEMENTS {
        let (edge, err) = build_bspline_edge_on_surface(frame, &dense_uvs)?;
        max_err = err;
        if max_err <= frame.tolerance || dense_uvs.len() >= 1025 {
            return Ok(ProjectedEdge {
                edge,
                uv_points: dense_uvs,
                max_error_3d: max_err,
                is_line: false,
            });
        }
        dense_uvs = subdivide_uv_polyline(&dense_uvs);
    }

    let (edge, err) = build_bspline_edge_on_surface(frame, &dense_uvs)?;
    Ok(ProjectedEdge {
        edge,
        uv_points: dense_uvs,
        max_error_3d: err.min(max_err),
        is_line: false,
    })
}

fn build_bspline_edge_on_surface(frame: &UvFrame, uv_points: &[(f64, f64)]) -> Result<(Edge, f64)> {
    let mut pts_xyz = Vec::with_capacity(uv_points.len() * 3);
    for &(u, v) in uv_points {
        let p = frame.eval_point(u, v)?;
        pts_xyz.push(p.x);
        pts_xyz.push(p.y);
        pts_xyz.push(p.z);
    }

    let deg_max = (uv_points.len() as i32 - 1).clamp(1, 5);
    let deg_min = deg_max.min(3);
    let approx_tol = (frame.tolerance * 0.25).max(1e-9);
    let curve = geom::geom_points_to_bspline(&pts_xyz, deg_min, deg_max, approx_tol)
        .map_err(B123dError::occt)?;
    let u0 = geom::geom_curve_first_param(&curve).map_err(B123dError::occt)?;
    let u1 = geom::geom_curve_last_param(&curve).map_err(B123dError::occt)?;

    // Measure midpoint deviation against the exact surface.
    let mut max_err = 0.0_f64;
    let n = uv_points.len() - 1;
    let stride = (n / 32).max(1);
    for i in (0..n).step_by(stride) {
        let t_mid = u0 + (u1 - u0) * ((i as f64 + 0.5) / n as f64);
        let p_curve = geom::geom_curve_value(&curve, t_mid).map_err(B123dError::occt)?;
        let c_vec = Vector::new(p_curve[0], p_curve[1], p_curve[2]);
        let uv_mid = (
            0.5 * (uv_points[i].0 + uv_points[i + 1].0),
            0.5 * (uv_points[i].1 + uv_points[i + 1].1),
        );
        let p_surf = frame.eval_point(uv_mid.0, uv_mid.1)?;
        max_err = max_err.max((p_surf - c_vec).length());
    }

    let raw = brep_builder::make_edge_from_curve(&curve, u0, u1).map_err(B123dError::occt)?;
    Ok((Edge::from_raw_checked(raw)?, max_err))
}

// ---------------------------------------------------------------------------
// Public high-level edge, wire, polygon & text projection APIs
// ---------------------------------------------------------------------------

/// Project a single planar [`Edge`] (on `Plane.XY`) onto `frame`'s surface,
/// shifting the whole curve into the surface's fundamental parameter range
/// without splitting at seams (mirrors upstream `UVFrame.write_edge`).
pub fn project_edge(frame: &UvFrame, edge: &Edge) -> Result<Edge> {
    Ok(project_edge_detailed(frame, edge)?.edge)
}

/// Project a planar [`Edge`] onto `frame`'s surface and return full
/// reconstruction diagnostics ([`ProjectedEdge`]).
pub fn project_edge_detailed(frame: &UvFrame, edge: &Edge) -> Result<ProjectedEdge> {
    let lifted = lift_edge_to_uv(frame, edge)?;
    let wrapped = wrap_polyline_in_range(&lifted, &frame.periods());
    reconstruct_3d_edge_from_uv(frame, &wrapped)
}

/// Project a planar [`Edge`] onto `frame`'s surface, splitting wherever it
/// crosses a periodic seam and wrapping each piece into the fundamental period.
pub fn project_edge_split_at_seams(frame: &UvFrame, edge: &Edge) -> Result<Vec<Edge>> {
    let lifted = lift_edge_to_uv(frame, edge)?;
    let pieces = split_uv_polyline_at_seams(&lifted, &frame.periods());
    let mut out = Vec::with_capacity(pieces.len());
    for piece in pieces {
        out.push(reconstruct_3d_edge_from_uv(frame, &piece)?.edge);
    }
    Ok(out)
}

/// Project a planar [`Wire`] (on `Plane.XY`) onto `frame`'s surface, splitting
/// edges at periodic seams and assembling connected 3D wires with shared
/// [`VertexPool`] endpoints (mirrors upstream `UVFrame.write_wire`).
pub fn project_wire(frame: &UvFrame, wire: &Wire) -> Result<Vec<Wire>> {
    let ordered = ordered_edges_from_wire(wire.try_as_occt()?)?;
    if ordered.is_empty() {
        return Err(B123dError::invalid_geometry("cannot project an empty wire"));
    }

    let periods = frame.periods();
    let mut pool = VertexPool::with_tolerance(SAME_POINT_TOL.max(frame.tolerance))?;
    let mut all_edges: Vec<Edge> = Vec::new();
    let mut seam_cut_occurred = false;

    for edge in &ordered {
        let lifted = lift_edge_to_uv(frame, edge)?;
        let pieces = split_uv_polyline_at_seams(&lifted, &periods);
        if pieces.len() > 1 {
            seam_cut_occurred = true;
        }
        for piece in pieces {
            if piece.len() < 2 {
                continue;
            }
            let proj = reconstruct_3d_edge_from_uv(frame, &piece)?;
            // Register shared vertices at the curve endpoints in the pool.
            let p0 = frame.eval_point(piece[0].0, piece[0].1)?;
            let last = *piece.last().unwrap();
            let p1 = frame.eval_point(last.0, last.1)?;
            let v0 = pool.at(p0)?;
            let v1 = pool.at(p1)?;
            let _ = pool.cover(&v0, p0)?;
            let _ = pool.cover(&v1, p1)?;
            all_edges.push(proj.edge);
        }
    }

    if all_edges.is_empty() {
        return Err(B123dError::invalid_geometry(
            "wire projection produced no valid edges",
        ));
    }

    if !seam_cut_occurred {
        let single = assemble_wire_from_edges(&all_edges)?;
        return Ok(vec![single]);
    }

    // Group edges into connected chains when a seam split separated pieces.
    let chains = group_edges_into_chains(all_edges, SAME_POINT_TOL.max(frame.tolerance * 10.0))?;
    let mut wires = Vec::with_capacity(chains.len());
    for chain in chains {
        wires.push(assemble_wire_from_edges(&chain)?);
    }
    Ok(wires)
}

/// Project a planar [`Wire`] as a single continuous 3D [`Wire`] without cutting
/// across periodic seams (useful for helical curves or closed loops wrapped
/// smoothly around a cylinder).
pub fn project_wire_continuous(frame: &UvFrame, wire: &Wire) -> Result<Wire> {
    let ordered = ordered_edges_from_wire(wire.try_as_occt()?)?;
    if ordered.is_empty() {
        return Err(B123dError::invalid_geometry("cannot project an empty wire"));
    }
    let mut edges = Vec::with_capacity(ordered.len());
    for edge in &ordered {
        let lifted = lift_edge_to_uv(frame, edge)?;
        edges.push(reconstruct_3d_edge_from_uv(frame, &lifted)?.edge);
    }
    assemble_wire_from_edges(&edges)
}

/// Project a 2D polyline / polygon defined in `frame`'s flat `(x, y)` coordinates
/// directly onto the target surface.
pub fn project_polygon(
    frame: &UvFrame,
    points_xy: &[(f64, f64)],
    close: bool,
) -> Result<Vec<Wire>> {
    if points_xy.len() < 2 {
        return Err(B123dError::invalid_argument(
            "project_polygon requires at least 2 points",
        ));
    }
    let mut flat = Vec::with_capacity(points_xy.len() * 3);
    for &(x, y) in points_xy {
        flat.push(x);
        flat.push(y);
        flat.push(0.0);
    }
    let raw_wire = brep_builder::make_polygon(&flat, close).map_err(B123dError::occt)?;
    let wire = Wire::from_raw_checked(raw_wire)?;
    project_wire(frame, &wire)
}

/// Render `text` using a named system font via `b123d-text` and project all
/// resulting glyph outline wires onto `frame`'s surface.
pub fn project_text(
    frame: &UvFrame,
    text: &str,
    font_name: &str,
    font_size: f64,
    font_style: FontStyle,
    text_align: (TextAlign, TextAlign),
    placement: Option<Location>,
) -> Result<ProjectedText> {
    let raw = occt_render_text_by_name(font_name, font_style, font_size, text, text_align, false)?;
    project_rendered_text_shape(frame, raw, text, font_size, placement)
}

/// Render `text` using an explicit font file path via `b123d-text` and project
/// all resulting glyph outline wires onto `frame`'s surface.
pub fn project_text_by_path(
    frame: &UvFrame,
    text: &str,
    font_path: &Path,
    face_id: i32,
    font_size: f64,
    text_align: (TextAlign, TextAlign),
    placement: Option<Location>,
) -> Result<ProjectedText> {
    let raw = occt_render_text_by_path(font_path, face_id, font_size, text, text_align, false)?;
    project_rendered_text_shape(frame, raw, text, font_size, placement)
}

fn project_rendered_text_shape(
    frame: &UvFrame,
    raw_shape: b123d_occt_sys::cxx::UniquePtr<b123d_occt_sys::common::OcctShape>,
    text: &str,
    font_size: f64,
    placement: Option<Location>,
) -> Result<ProjectedText> {
    let positioned = match placement {
        Some(loc) => {
            let mat = loc.to_trsf4x4().m;
            brep_builder::transform_shape(&raw_shape, &mat, true).map_err(B123dError::occt)?
        }
        None => raw_shape,
    };

    let wires_comp = topo_ds::shape_explore(
        &positioned,
        ShapeType::Wire.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;
    let nb_wires = topo_ds::compound_nb_children(&wires_comp);

    let mut projected_wires = Vec::new();
    let mut projected_edges = Vec::new();

    for i in 0..nb_wires {
        let w_raw = topo_ds::compound_get_child(&wires_comp, i).map_err(B123dError::occt)?;
        let w = Wire::from_raw_checked(w_raw)?;
        let mapped = project_wire(frame, &w)?;
        for mw in mapped {
            let edges_comp = topo_ds::shape_explore(
                mw.as_occt(),
                ShapeType::Edge.to_occt_int(),
                ShapeType::Shape.to_occt_int(),
            )
            .map_err(B123dError::occt)?;
            for j in 0..topo_ds::compound_nb_children(&edges_comp) {
                let e_raw =
                    topo_ds::compound_get_child(&edges_comp, j).map_err(B123dError::occt)?;
                projected_edges.push(Edge::from_raw_checked(e_raw)?);
            }
            projected_wires.push(mw);
        }
    }

    Ok(ProjectedText {
        wires: projected_wires,
        edges: projected_edges,
        text: text.to_string(),
        font_size,
    })
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn has_period_jump(uvs: &[(f64, f64)], periods: &[Period]) -> bool {
    uvs.windows(2).any(|w| {
        let du = w[1].0 - w[0].0;
        let dv = w[1].1 - w[0].1;
        periods.iter().any(|p| {
            let delta = if p.is_u() { du } else { dv };
            delta.abs() > 0.5 * p.period
        })
    })
}

fn max_lift_midpoint_error<F>(
    frame: &UvFrame,
    t0: f64,
    t1: f64,
    uvs: &[(f64, f64)],
    xy_at: &F,
) -> Result<f64>
where
    F: Fn(f64) -> Result<(f64, f64)>,
{
    let n = uvs.len() - 1;
    let mut max_err = 0.0_f64;
    for i in 0..n {
        let t_mid = t0 + (t1 - t0) * ((i as f64 + 0.5) / n as f64);
        let (x, y) = xy_at(t_mid)?;
        let (u_exact, v_exact) = frame.to_uv(x, y)?;
        let p_exact = frame.eval_point(u_exact, v_exact)?;

        let u_interp = 0.5 * (uvs[i].0 + uvs[i + 1].0);
        let v_interp = 0.5 * (uvs[i].1 + uvs[i + 1].1);
        let p_interp = frame.eval_point(u_interp, v_interp)?;
        max_err = max_err.max((p_exact - p_interp).length());
    }
    Ok(max_err)
}

fn subdivide_uv_polyline(uvs: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(uvs.len() * 2 - 1);
    for w in uvs.windows(2) {
        out.push(w[0]);
        out.push((0.5 * (w[0].0 + w[1].0), 0.5 * (w[0].1 + w[1].1)));
    }
    out.push(*uvs.last().unwrap());
    out
}

fn ordered_edges_from_wire(wire: &b123d_occt_sys::common::OcctShape) -> Result<Vec<Edge>> {
    let comp = topo_ds::shape_explore(
        wire,
        ShapeType::Edge.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;
    let nb = topo_ds::compound_nb_children(&comp);
    let mut edges = Vec::with_capacity(nb);
    for i in 0..nb {
        let raw = topo_ds::compound_get_child(&comp, i).map_err(B123dError::occt)?;
        edges.push(Edge::from_raw_checked(raw)?);
    }
    Ok(edges)
}

fn assemble_wire_from_edges(edges: &[Edge]) -> Result<Wire> {
    let mut comp = topo_ds::shape_make_compound();
    for edge in edges {
        topo_ds::compound_add(comp.as_mut().unwrap(), edge.try_as_occt()?)
            .map_err(B123dError::occt)?;
    }
    let raw_wire = brep_builder::make_wire_from_edges(&comp).map_err(B123dError::occt)?;
    Wire::from_raw_checked(raw_wire)
}

fn edge_end_points(edge: &Edge) -> Result<(Vector, Vector)> {
    let occt = edge.try_as_occt()?;
    let curve = geom::edge_geom_curve(occt).map_err(B123dError::occt)?;
    let [t0, t1] = geom::edge_curve_bounds(occt).map_err(B123dError::occt)?;
    let p0 = geom::geom_curve_value(&curve, t0).map_err(B123dError::occt)?;
    let p1 = geom::geom_curve_value(&curve, t1).map_err(B123dError::occt)?;
    let v0 = Vector::new(p0[0], p0[1], p0[2]);
    let v1 = Vector::new(p1[0], p1[1], p1[2]);
    if edge.shape_orientation() == ShapeOrientation::Reversed {
        Ok((v1, v0))
    } else {
        Ok((v0, v1))
    }
}

fn group_edges_into_chains(edges: Vec<Edge>, tol: f64) -> Result<Vec<Vec<Edge>>> {
    let mut remaining: Vec<(Edge, Vector, Vector)> = Vec::with_capacity(edges.len());
    for e in edges {
        let (s, t) = edge_end_points(&e)?;
        remaining.push((e, s, t));
    }

    let mut chains = Vec::new();
    while !remaining.is_empty() {
        let (first_e, first_s, first_t) = remaining.remove(0);
        let mut chain = vec![first_e];
        let mut head = first_s;
        let mut tail = first_t;

        loop {
            let mut progressed = false;
            if let Some(idx) = remaining
                .iter()
                .position(|(_, s, t)| (*s - tail).length() <= tol || (*t - tail).length() <= tol)
            {
                let (e, s, t) = remaining.remove(idx);
                tail = if (s - tail).length() <= tol { t } else { s };
                chain.push(e);
                progressed = true;
            } else if let Some(idx) = remaining
                .iter()
                .position(|(_, s, t)| (*s - head).length() <= tol || (*t - head).length() <= tol)
            {
                let (e, s, t) = remaining.remove(idx);
                head = if (t - head).length() <= tol { s } else { t };
                chain.insert(0, e);
                progressed = true;
            }
            if !progressed {
                break;
            }
        }
        chains.push(chain);
    }
    Ok(chains)
}

/// Utility helper checking whether a `Shape` is a valid edge/wire container.
pub fn count_projected_edges(wire: &Wire) -> Result<usize> {
    let comp = topo_ds::shape_explore(
        wire.try_as_occt()?,
        ShapeType::Edge.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;
    Ok(topo_ds::compound_nb_children(&comp))
}

/// Convenience helper returning the total 3D arc length of a projected [`Wire`].
pub fn projected_wire_length(wire: &Wire) -> Result<f64> {
    let edges = ordered_edges_from_wire(wire.try_as_occt()?)?;
    let mut total = 0.0;
    for e in &edges {
        total += geom::edge_length(e.try_as_occt()?).map_err(B123dError::occt)?;
    }
    Ok(total)
}

/// Convenience helper wrapping a [`Shape`] into a UV-space [`Edge`] list.
pub fn shape_edges_len(shape: &Shape) -> Result<usize> {
    let comp = topo_ds::shape_explore(
        shape.try_as_occt()?,
        ShapeType::Edge.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;
    Ok(topo_ds::compound_nb_children(&comp))
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{FRAC_PI_2, TAU};
    use std::sync::Arc;

    use b123d_core::enums::Intrinsic;

    use super::super::AnalyticSphere;
    use crate::types::Face;

    fn extract_face_of_type(solid: &b123d_occt_sys::common::OcctShape, kind: GeomType) -> Face {
        let comp = topo_ds::shape_explore(
            solid,
            ShapeType::Face.to_occt_int(),
            ShapeType::Shape.to_occt_int(),
        )
        .unwrap();
        for i in 0..topo_ds::compound_nb_children(&comp) {
            let child = topo_ds::compound_get_child(&comp, i).unwrap();
            if GeomType::from_occt_surface_int(geom::face_surface_type(&child).unwrap())
                == Some(kind)
            {
                return Face::from_raw_checked(child).unwrap();
            }
        }
        panic!("no face of type {kind:?} found");
    }

    fn assert_close(a: f64, b: f64, tol: f64, label: &str) {
        assert!(
            (a - b).abs() <= tol,
            "{label}: expected {b:.9}, got {a:.9} (diff = {:.3e})",
            (a - b).abs()
        );
    }

    #[test]
    fn affine_conic_image_stretches_circle_to_ellipse() {
        let scale = Matrix::from_rows_3x4([
            [2.0, 0.0, 0.0, 1.0],
            [0.0, 0.5, 0.0, -3.0],
            [0.0, 0.0, 1.0, 0.0],
        ]);
        let img = affine_map_conic_axes(
            &scale,
            Vector::ZERO,
            Vector::X,
            Vector::Y,
            1.0,
            1.0,
            0.0,
            TAU,
        )
        .unwrap();
        assert_close(img.center.x, 1.0, 1e-12, "center x");
        assert_close(img.center.y, -3.0, 1e-12, "center y");
        assert_close(img.major_radius, 2.0, 1e-12, "major radius");
        assert_close(img.minor_radius, 0.5, 1e-12, "minor radius");
        assert!(!img.reversed);

        // Reflection flips orientation.
        let mirror = Matrix::from_rows_3x4([
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]);
        let m_img = affine_map_conic_axes(
            &mirror,
            Vector::ZERO,
            Vector::X,
            Vector::Y,
            3.0,
            2.0,
            0.0,
            FRAC_PI_2,
        )
        .unwrap();
        assert!(m_img.reversed);
        assert_close(m_img.major_radius, 3.0, 1e-12, "mirror major");
        assert_close(m_img.minor_radius, 2.0, 1e-12, "mirror minor");
    }

    #[test]
    fn seam_splitting_and_signed_area_and_chaining() {
        let periods = vec![Period::u(0.0, TAU)];
        let uvs = vec![(5.0, 1.0), (7.5, 3.5)];
        let pieces = split_uv_polyline_at_seams(&uvs, &periods);
        assert_eq!(pieces.len(), 2, "segment crossing 2pi must split into 2");

        // First piece ends right at 2pi, second starts wrapped at 0.
        assert_close(pieces[0].last().unwrap().0, TAU, 1e-9, "first end u=2pi");
        assert_close(pieces[1].first().unwrap().0, 0.0, 1e-9, "second start u=0");
        assert_close(
            pieces[0].last().unwrap().1,
            pieces[1].first().unwrap().1,
            1e-9,
            "v matches across seam",
        );

        let ccw = vec![(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)];
        assert!(signed_area_uv(&ccw) > 0.0);
        assert!(!is_clockwise_uv(&ccw));
        let mut cw = ccw;
        cw.reverse();
        assert!(is_clockwise_uv(&cw));

        // chain_projected_runs detects CCW loop.
        let mk_e = |a: Vector, b: Vector| {
            Edge::from_raw_checked(
                brep_builder::make_edge_two_pts(&[a.x, a.y, 0.0], &[b.x, b.y, 0.0]).unwrap(),
            )
            .unwrap()
        };
        let p0 = Vector::new(0.0, 0.0, 0.0);
        let p1 = Vector::new(3.0, 0.0, 0.0);
        let p2 = Vector::new(3.0, 2.0, 0.0);
        let p3 = Vector::new(0.0, 2.0, 0.0);
        let runs = vec![
            Run::new(mk_e(p0, p1), false, p0, p1),
            Run::new(mk_e(p2, p3), false, p2, p3),
            Run::new(mk_e(p1, p2), false, p1, p2),
            Run::new(mk_e(p3, p0), false, p3, p0),
        ];
        let loops = chain_projected_runs(runs).unwrap();
        assert_eq!(loops.len(), 1);
        assert!(loops[0].1, "loop should be CCW");
    }

    #[test]
    fn project_edge_and_wire_onto_cylinder_preserves_arc_length_and_radius() {
        let radius = 4.0_f64;
        let cyl_solid = brep_builder::make_cylinder(radius, 20.0, TAU).unwrap();
        let cyl_face = extract_face_of_type(&cyl_solid, GeomType::Cylinder);

        let loc = Location::from_position_and_orientation(
            Vector::new(radius, 0.0, 5.0),
            Vector::new(0.0, 0.0, 90.0),
            Intrinsic::XYZ,
        );
        let frame = UvFrame::at(&cyl_face, loc, 1e-4).unwrap();

        // Diagonal flat edge (0,0) -> (6, 8) (length 10) becomes a helix of length 10!
        let diag = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[0.0, 0.0, 0.0], &[6.0, 8.0, 0.0]).unwrap(),
        )
        .unwrap();
        let proj = project_edge_detailed(&frame, &diag).unwrap();
        assert!(!proj.is_line);
        assert!(proj.max_error_3d <= 1e-4);
        let len = geom::edge_length(proj.edge.as_occt()).unwrap();
        assert_close(len, 10.0, 1e-3, "helix length");

        // Project a flat closed rectangle crossing u = 0 / 2pi seam.
        let rect = [(-2.0, -1.0), (2.0, -1.0), (2.0, 3.0), (-2.0, 3.0)];
        let wires = project_polygon(&frame, &rect, true).unwrap();
        assert!(!wires.is_empty());
        let mut total_len = 0.0;
        for w in &wires {
            total_len += projected_wire_length(w).unwrap();
            let comp = topo_ds::shape_explore(
                w.as_occt(),
                ShapeType::Edge.to_occt_int(),
                ShapeType::Shape.to_occt_int(),
            )
            .unwrap();
            for i in 0..topo_ds::compound_nb_children(&comp) {
                let e = topo_ds::compound_get_child(&comp, i).unwrap();
                let c = geom::edge_geom_curve(&e).unwrap();
                let [t0, t1] = geom::edge_curve_bounds(&e).unwrap();
                for k in 0..=4 {
                    let p = geom::geom_curve_value(&c, t0 + (t1 - t0) * (k as f64 / 4.0)).unwrap();
                    assert_close(p[0].hypot(p[1]), radius, 1e-3, "point on cylinder");
                }
            }
        }
        assert_close(total_len, 16.0, 1e-2, "projected rectangle perimeter");
    }

    #[test]
    fn project_edge_onto_sphere_and_cone_surfaces() {
        // Sphere R = 10: project flat segment along equator (0,0) -> (5, 0).
        let sphere = Arc::new(AnalyticSphere::new(Vector::ZERO, 10.0).unwrap());
        let s_frame = UvFrame::from_parametric(sphere, (0.0, 0.0), Vector::Y, 1e-4).unwrap();
        let line = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[0.0, 0.0, 0.0], &[5.0, 0.0, 0.0]).unwrap(),
        )
        .unwrap();
        let s_proj = project_edge_detailed(&s_frame, &line).unwrap();
        let s_len = geom::edge_length(s_proj.edge.as_occt()).unwrap();
        assert_close(s_len, 5.0, 1e-3, "sphere great-circle length");
        let sc = geom::edge_geom_curve(s_proj.edge.as_occt()).unwrap();
        let [t0, t1] = geom::edge_curve_bounds(s_proj.edge.as_occt()).unwrap();
        for k in 0..=8 {
            let p = geom::geom_curve_value(&sc, t0 + (t1 - t0) * (k as f64 / 8.0)).unwrap();
            assert_close(
                Vector::new(p[0], p[1], p[2]).length(),
                10.0,
                1e-3,
                "on sphere",
            );
        }

        // Cone frustum: R1=5, R2=2, H=6.
        let cone_solid = brep_builder::make_cone(5.0, 2.0, 6.0, TAU).unwrap();
        let cone_face = extract_face_of_type(&cone_solid, GeomType::Cone);
        let cone_surf = super::super::SurfaceAdaptor::from_face(&cone_face).unwrap();
        let p_mid = cone_surf.eval_point(0.0, 2.0).unwrap();
        let c_frame = UvFrame::at(
            &cone_face,
            Location::from_position_and_orientation(
                p_mid,
                Vector::new(0.0, 0.0, 90.0),
                Intrinsic::XYZ,
            ),
            1e-4,
        )
        .unwrap();
        let c_wire =
            project_polygon(&c_frame, &[(0.0, 0.0), (2.0, 0.0), (2.0, 1.5)], true).unwrap();
        assert!(!c_wire.is_empty());
        let c_len = c_wire
            .iter()
            .map(|w| projected_wire_length(w).unwrap())
            .sum::<f64>();
        assert_close(
            c_len,
            2.0 + 1.5 + 2.5,
            1e-2,
            "cone isometric triangle perimeter",
        );
    }

    #[test]
    fn project_text_onto_cylinder_with_available_font() {
        let fonts = b123d_text::available_fonts();
        let Some(font) = fonts.first() else {
            return; // Skip gracefully if environment has no system fonts.
        };
        let radius = 10.0_f64;
        let cyl_solid = brep_builder::make_cylinder(radius, 30.0, TAU).unwrap();
        let cyl_face = extract_face_of_type(&cyl_solid, GeomType::Cylinder);
        let frame = UvFrame::at(
            &cyl_face,
            Location::from_position_and_orientation(
                Vector::new(radius, 0.0, 10.0),
                Vector::new(0.0, 0.0, 90.0),
                Intrinsic::XYZ,
            ),
            1e-3,
        )
        .unwrap();

        let style = font.styles.first().copied().unwrap_or(FontStyle::Regular);
        let projected = project_text(
            &frame,
            "A",
            &font.name,
            5.0,
            style,
            (TextAlign::Center, TextAlign::Center),
            None,
        )
        .unwrap();
        assert_eq!(projected.text, "A");
        assert!(!projected.wires.is_empty());
        assert!(!projected.edges.is_empty());
    }
}
