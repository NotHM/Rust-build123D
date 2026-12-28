//! 2D planar sketch operations for `b123d-builder`.
//!
//! Ports upstream `build123d/operations_sketch.py`:
//! - [`full_round`]: replace a face edge with the Voronoi largest empty circle
//!   arc (using a pure-Rust Bowyer–Watson 2D Voronoi engine replacing
//!   `scipy.spatial.Voronoi`).
//! - [`hull`] (aliased as [`make_hull`]): 2D convex hull of edges/points via
//!   [`b123d_topology::one_d::curve_math::convex_hull_2d_indices`].
//! - [`make_face`]: build a planar face from perimeter edges/wires/curves.
//! - [`trace`]: convert open/closed edges or wires into planar ribbons of width
//!   `line_width`.
//! - Pure-Rust 2D Voronoi helpers: [`voronoi_2d`] (Bowyer–Watson Delaunay
//!   circumcenters) and [`voronoi_clipped_cells`] (Sutherland–Hodgman clipped
//!   convex Voronoi polygons).

use std::collections::HashSet;
use std::f64::consts::TAU;

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{GeomType, Keep, Kind, Mode, PositionMode, ShapeType};
use b123d_core::geometry::{Plane, Vector};
use b123d_core::{B123dError, Result};
use b123d_topology::one_d::curve_math::convex_hull_2d_indices;
use b123d_topology::one_d::Mixin1D;
use b123d_topology::shape_core::{unpack_compound, ShapeInput};
use b123d_topology::two_d::Mixin2D;
use b123d_topology::zero_d::topo_explore_common_vertex;
use b123d_topology::{Edge, Face, Shape, ShapeList, Sketch, Wire};

use crate::common::builder::Builder;
use crate::common::types::BuildSketch;

/// Minimum squared distance below which two 2D points are considered coincident.
const COINCIDENT_SQ: f64 = 1e-20;

/// Number of arc samples per radian when building a sampled convex hull for
/// arbitrary curves (circles/arcs use analytic outer tangents directly when possible).
const HULL_SAMPLES_PER_EDGE: usize = 64;

/// Default sampling count for `full_round` Voronoi circle estimation.
pub const DEFAULT_VORONOI_POINT_COUNT: usize = 100;

// ---------------------------------------------------------------------------
// Pure-Rust 2D Voronoi (Bowyer–Watson Delaunay dual + clipped convex cells)
// ---------------------------------------------------------------------------

/// A single clipped 2D Voronoi cell polygon (counter-clockwise vertices).
#[derive(Clone, Debug, PartialEq)]
pub struct VoronoiCell {
    /// Generating site coordinates `[x, y]`.
    pub site: [f64; 2],
    /// Ordered CCW polygon vertices clipped to the requested bounding box.
    pub vertices: Vec<[f64; 2]>,
}

/// Output of [`voronoi_2d`]: generating sites, finite Voronoi vertices
/// (Delaunay triangle circumcenters), and optionally clipped cells.
#[derive(Clone, Debug, PartialEq)]
pub struct VoronoiDiagram2D {
    /// Input sites (deduplicated).
    pub sites: Vec<[f64; 2]>,
    /// Finite Voronoi vertices (circumcenters of Delaunay triangles).
    pub vertices: Vec<[f64; 2]>,
    /// Delaunay triangle vertex index triples into `sites`.
    pub triangles: Vec<[usize; 3]>,
}

#[derive(Clone, Copy, Debug)]
struct BowyerTriangle {
    a: usize,
    b: usize,
    c: usize,
    cx: f64,
    cy: f64,
    r2: f64,
}

/// Compute circumcenter `(cx, cy)` and squared radius `r2` of triangle `(p0, p1, p2)`.
fn circumcircle(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2]) -> Option<(f64, f64, f64)> {
    let ax = p0[0];
    let ay = p0[1];
    let bx = p1[0];
    let by = p1[1];
    let cx = p2[0];
    let cy = p2[1];

    let d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
    if d.abs() < 1e-18 {
        return None;
    }

    let a2 = ax * ax + ay * ay;
    let b2 = bx * bx + by * by;
    let c2 = cx * cx + cy * cy;

    let ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d;
    let uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d;
    let dx = ux - ax;
    let dy = uy - ay;
    let r2 = dx * dx + dy * dy;
    if ux.is_finite() && uy.is_finite() && r2.is_finite() {
        Some((ux, uy, r2))
    } else {
        None
    }
}

fn make_bowyer_triangle(pts: &[[f64; 2]], a: usize, b: usize, c: usize) -> Option<BowyerTriangle> {
    let (cx, cy, r2) = circumcircle(pts[a], pts[b], pts[c])?;
    Some(BowyerTriangle {
        a,
        b,
        c,
        cx,
        cy,
        r2,
    })
}

/// Compute the 2D Voronoi diagram dual (Delaunay triangulation + circumcenters)
/// for `raw_sites` using the Bowyer–Watson incremental algorithm.
///
/// Mirrors the Voronoi vertex output of `scipy.spatial.Voronoi(points).vertices`
/// in pure Rust with zero external dependencies.
pub fn voronoi_2d(raw_sites: &[[f64; 2]]) -> VoronoiDiagram2D {
    // Deduplicate near-coincident sites so Bowyer–Watson remains well-conditioned.
    let mut sites: Vec<[f64; 2]> = Vec::with_capacity(raw_sites.len());
    for &p in raw_sites {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        let dup = sites.iter().any(|q| {
            let dx = p[0] - q[0];
            let dy = p[1] - q[1];
            dx * dx + dy * dy <= COINCIDENT_SQ
        });
        if !dup {
            sites.push(p);
        }
    }

    let n = sites.len();
    if n < 3 {
        return VoronoiDiagram2D {
            sites,
            vertices: Vec::new(),
            triangles: Vec::new(),
        };
    }

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[x, y] in &sites {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }

    let dx = max_x - min_x;
    let dy = max_y - min_y;
    let delta_max = dx.max(dy).max(1.0);
    let mid_x = 0.5 * (min_x + max_x);
    let mid_y = 0.5 * (min_y + max_y);

    // Append a super-triangle enclosing all sites.
    let mut pts = sites.clone();
    let s0 = n;
    let s1 = n + 1;
    let s2 = n + 2;
    pts.push([mid_x - 20.0 * delta_max, mid_y - 20.0 * delta_max]);
    pts.push([mid_x, mid_y + 20.0 * delta_max]);
    pts.push([mid_x + 20.0 * delta_max, mid_y - 20.0 * delta_max]);

    let mut tris: Vec<BowyerTriangle> = Vec::with_capacity(n * 2);
    if let Some(root) = make_bowyer_triangle(&pts, s0, s1, s2) {
        tris.push(root);
    }

    for i in 0..n {
        let [px, py] = pts[i];
        let mut bad_indices: Vec<usize> = Vec::new();
        for (ti, t) in tris.iter().enumerate() {
            let ex = px - t.cx;
            let ey = py - t.cy;
            if ex * ex + ey * ey <= t.r2 + 1e-12 * t.r2.max(1.0) {
                bad_indices.push(ti);
            }
        }
        if bad_indices.is_empty() {
            continue;
        }

        let bad_set: HashSet<usize> = bad_indices.iter().copied().collect();
        let mut edge_counts: Vec<((usize, usize), usize)> = Vec::new();
        for &ti in &bad_indices {
            let t = tris[ti];
            for (u, v) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                if let Some(entry) = edge_counts.iter_mut().find(|(k, _)| *k == key) {
                    entry.1 += 1;
                } else {
                    edge_counts.push((key, 1));
                }
            }
        }

        let mut kept: Vec<BowyerTriangle> = Vec::with_capacity(tris.len());
        for (ti, t) in tris.into_iter().enumerate() {
            if !bad_set.contains(&ti) {
                kept.push(t);
            }
        }
        tris = kept;

        for ((u, v), count) in edge_counts {
            if count == 1 {
                if let Some(nt) = make_bowyer_triangle(&pts, u, v, i) {
                    tris.push(nt);
                }
            }
        }
    }

    let mut triangles = Vec::new();
    let mut vertices = Vec::new();
    for t in tris {
        if t.a < n && t.b < n && t.c < n {
            triangles.push([t.a, t.b, t.c]);
            vertices.push([t.cx, t.cy]);
        }
    }

    VoronoiDiagram2D {
        sites,
        vertices,
        triangles,
    }
}

/// Clip a convex 2D polygon against the half-plane `dot(p - origin, normal) <= 0`
/// using the Sutherland–Hodgman algorithm.
fn clip_polygon_half_plane(poly: &[[f64; 2]], origin: [f64; 2], normal: [f64; 2]) -> Vec<[f64; 2]> {
    let n = poly.len();
    if n == 0 {
        return Vec::new();
    }
    let dist = |p: [f64; 2]| (p[0] - origin[0]) * normal[0] + (p[1] - origin[1]) * normal[1];
    let mut out = Vec::with_capacity(n + 1);

    for i in 0..n {
        let curr = poly[i];
        let next = poly[(i + 1) % n];
        let d_curr = dist(curr);
        let d_next = dist(next);
        let in_curr = d_curr <= 1e-12;
        let in_next = d_next <= 1e-12;

        if in_curr {
            out.push(curr);
        }
        if in_curr != in_next {
            let denom = d_curr - d_next;
            if denom.abs() > 1e-18 {
                let t = (d_curr / denom).clamp(0.0, 1.0);
                out.push([
                    curr[0] + t * (next[0] - curr[0]),
                    curr[1] + t * (next[1] - curr[1]),
                ]);
            }
        }
    }
    const DEDUP_EPS_SQ: f64 = 1e-20;
    let mut dedup: Vec<[f64; 2]> = Vec::with_capacity(out.len());
    for p in out {
        if let Some(prev) = dedup.last() {
            let dx = p[0] - prev[0];
            let dy = p[1] - prev[1];
            if dx * dx + dy * dy <= DEDUP_EPS_SQ {
                continue;
            }
        }
        dedup.push(p);
    }
    if dedup.len() > 1 {
        let first = dedup[0];
        let last = dedup[dedup.len() - 1];
        let dx = last[0] - first[0];
        let dy = last[1] - first[1];
        if dx * dx + dy * dy <= DEDUP_EPS_SQ {
            dedup.pop();
        }
    }
    dedup
}

/// Compute exact clipped convex 2D Voronoi cells for `sites` bounded inside the
/// axis-aligned rectangle `[min_xy, max_xy]` via perpendicular-bisector
/// Sutherland–Hodgman half-plane clipping.
pub fn voronoi_clipped_cells(sites: &[[f64; 2]], bounds: ([f64; 2], [f64; 2])) -> Vec<VoronoiCell> {
    let (min_xy, max_xy) = bounds;
    let base_rect = vec![
        [min_xy[0], min_xy[1]],
        [max_xy[0], min_xy[1]],
        [max_xy[0], max_xy[1]],
        [min_xy[0], max_xy[1]],
    ];

    let mut cells = Vec::with_capacity(sites.len());
    for (i, &si) in sites.iter().enumerate() {
        let mut poly = base_rect.clone();
        for (j, &sj) in sites.iter().enumerate() {
            if i == j {
                continue;
            }
            let nx = sj[0] - si[0];
            let ny = sj[1] - si[1];
            if nx * nx + ny * ny <= COINCIDENT_SQ {
                continue;
            }
            let mid = [0.5 * (si[0] + sj[0]), 0.5 * (si[1] + sj[1])];
            poly = clip_polygon_half_plane(&poly, mid, [nx, ny]);
            if poly.is_empty() {
                break;
            }
        }
        cells.push(VoronoiCell {
            site: si,
            vertices: poly,
        });
    }
    cells
}

// ---------------------------------------------------------------------------
// Shared internal helpers
// ---------------------------------------------------------------------------

/// Ensure a planar face on XY has upward (`+Z`) normal.
fn ensure_upward_face(face: Face) -> Result<Face> {
    if let Ok(n) = face.normal_at(0.5, 0.5) {
        if n.z < 0.0 {
            return face.reversed();
        }
    }
    Ok(face)
}

/// Extract edges from a slice of shapes (`Edge`, `Wire`, `Curve`, or `Compound`).
fn collect_edges_from_shapes(shapes: &[Shape]) -> Result<Vec<Edge>> {
    let mut out = Vec::new();
    for s in shapes {
        if s.is_empty() {
            continue;
        }
        match s.shape_type() {
            ShapeType::Edge => out.push(Edge::try_from(s.clone())?),
            ShapeType::Wire | ShapeType::Face | ShapeType::Shell => {
                out.extend(s.edges().into_vec());
            }
            ShapeType::Compound => {
                let items = unpack_compound(s)?;
                out.extend(collect_edges_from_shapes(&items)?);
            }
            other => {
                return Err(B123dError::invalid_argument(format!(
                    "expected Edge, Wire, or Curve, got {other}"
                )));
            }
        }
    }
    Ok(out)
}

/// Return edges in `parent` sharing a vertex with `target` (excluding `target`).
fn explore_connected_edges(target: &Edge, parent: &Shape) -> Result<Vec<Edge>> {
    let mut connected = Vec::new();
    for e in parent.edges() {
        if e.as_shape().is_same(target.as_shape()) {
            continue;
        }
        if topo_explore_common_vertex(target, &e)?.is_some() {
            connected.push(e);
        }
    }
    Ok(connected)
}

/// Wrap a single `Face` into a `Sketch` and optionally integrate into `ctx`.
fn finalize_sketch_op(ctx: Option<&mut BuildSketch>, face: Face, mode: Mode) -> Result<Sketch> {
    let sketch = Sketch::from_face(face.clone());
    if let Some(builder) = ctx {
        if mode != Mode::Private {
            builder.add_to_context(&[face.into_shape()], false, true, mode)?;
        }
        builder.pending_edges = ShapeList::new();
    }
    Ok(sketch)
}

// ---------------------------------------------------------------------------
// full_round
// ---------------------------------------------------------------------------

/// Replace `edge` from a parent face/sketch with the arc of the Voronoi largest
/// empty circle fitting between `edge` and its two connected neighbor edges.
///
/// Mirrors upstream `operations_sketch.full_round`, using pure-Rust
/// [`voronoi_2d`] instead of `scipy.spatial.Voronoi`.
pub fn full_round(
    ctx: Option<&mut BuildSketch>,
    edge: &Edge,
    invert: bool,
    voronoi_point_count: usize,
    mode: Mode,
) -> Result<Sketch> {
    let parent = edge
        .as_shape()
        .topo_parent()
        .ok_or_else(|| B123dError::invalid_argument("edge must be extracted from shape"))?
        .clone();

    let connected = explore_connected_edges(edge, &parent)?;
    if connected.len() != 2 {
        return Err(B123dError::invalid_argument(
            "Invalid geometry - 3 or more edges required",
        ));
    }

    let n_samples = voronoi_point_count.max(8);
    let params: Vec<f64> = (0..=n_samples)
        .map(|i| i as f64 / n_samples as f64)
        .collect();

    let edge_group = [edge.clone(), connected[0].clone(), connected[1].clone()];
    let mut sample_pts_2d = Vec::with_capacity(3 * (n_samples + 1));
    for e in &edge_group {
        for p in e.positions(&params, PositionMode::Parameter)? {
            sample_pts_2d.push([p.x, p.y]);
        }
    }

    let vor = voronoi_2d(&sample_pts_2d);
    if vor.vertices.len() < 3 {
        return Err(B123dError::invalid_geometry(
            "failed to compute Voronoi vertices for full_round",
        ));
    }

    // Select the 3 Voronoi vertices minimizing max(|d_i - avg_d|) across edge_group.
    let mut best_three = [(f64::INFINITY, 0usize); 3];
    for (idx, &[vx, vy]) in vor.vertices.iter().enumerate() {
        let v = Vector::new(vx, vy, 0.0);
        let d0 = edge_group[0].as_shape().distance_to_point(v)?;
        let d1 = edge_group[1].as_shape().distance_to_point(v)?;
        let d2 = edge_group[2].as_shape().distance_to_point(v)?;
        let avg = (d0 + d1 + d2) / 3.0;
        let diff = (d0 - avg).abs().max((d1 - avg).abs()).max((d2 - avg).abs());
        if diff < best_three[2].0 {
            best_three[2] = (diff, idx);
            best_three.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
    }

    let center = best_three.iter().fold(Vector::ZERO, |acc, &(_, i)| {
        acc + Vector::new(vor.vertices[i][0], vor.vertices[i][1], 0.0)
    }) / 3.0;

    let end_p0 = connected[0]
        .as_shape()
        .distance_to_point_with_closest_points(center)?
        .1;
    let end_p1 = connected[1]
        .as_shape()
        .distance_to_point_with_closest_points(center)?
        .1;
    let mut mid_arc_pt = edge
        .as_shape()
        .distance_to_point_with_closest_points(center)?
        .1;

    // Trim both connected edges at the split plane passing through (end_p0, end_p1),
    // keeping the sub-edge farthest from the removed target edge.
    let origin = (end_p0 + end_p1) * 0.5;
    let x_dir = (end_p1 - end_p0).try_normalized()?;
    let to_arc = origin - mid_arc_pt;
    let z_dir = (to_arc - x_dir * to_arc.dot(x_dir)).try_normalized()?;
    let split_plane = Plane::new(origin, Some(x_dir), z_dir)?;

    let mut trimmed_connected = Vec::with_capacity(2);
    for ce in &connected {
        let split_res = ce.split_by_plane(&split_plane, Keep::All)?;
        let pieces = split_res.edges();
        if pieces.is_empty() {
            return Err(B123dError::invalid_geometry(
                "Invalid geometry to create the end arc",
            ));
        }
        // Select the trimmed piece on the kept side (farthest from `mid_arc_pt`).
        let mut chosen = pieces[0].clone();
        if pieces.len() > 1 {
            let mut best_dist = -1.0_f64;
            for p in &pieces {
                let mid = p.position_at(0.5, PositionMode::Parameter)?;
                let d = (mid - mid_arc_pt).length();
                if d > best_dist {
                    best_dist = d;
                    chosen = p.clone();
                }
            }
        }
        trimmed_connected.push(chosen);
    }

    if invert {
        mid_arc_pt = center * 2.0 - mid_arc_pt;
    }
    let new_arc = Edge::make_three_point_arc(end_p0, mid_arc_pt, end_p1)?;

    // Gather remaining unrelated edges of the parent face.
    let mut new_edges = trimmed_connected;
    new_edges.push(new_arc);
    for e in parent.edges() {
        let is_target = e.as_shape().is_same(edge.as_shape());
        let is_conn = connected.iter().any(|c| e.as_shape().is_same(c.as_shape()));
        if !is_target && !is_conn {
            new_edges.push(e);
        }
    }

    let mut wires = Wire::combine_edges(&new_edges, TOLERANCE)?.into_vec();
    if wires.is_empty() {
        return Err(B123dError::invalid_geometry(
            "full_round failed to assemble boundary wire",
        ));
    }
    wires.sort_by(|a, b| {
        let la = a.as_shape().length();
        let lb = b.as_shape().length();
        lb.total_cmp(&la)
    });

    let mut result_face = Face::make_from_wires(&wires[0], &wires[1..])?;
    if let Some(parent_face) = parent.faces().first() {
        if let (Ok(pn), Ok(rn)) = (
            parent_face.normal_at(0.5, 0.5),
            result_face.normal_at(0.5, 0.5),
        ) {
            if pn.dot(rn) < 0.0 {
                result_face = result_face.reversed()?;
            }
        }
    }

    finalize_sketch_op(ctx, result_face, mode)
}

// ---------------------------------------------------------------------------
// make_face
// ---------------------------------------------------------------------------

/// Create a planar [`Face`] from the given perimeter edges/wires/curves (or
/// `ctx.pending_edges` when `edges` is `None`).
///
/// Mirrors upstream `operations_sketch.make_face`.
pub fn make_face(
    ctx: Option<&mut BuildSketch>,
    edges: Option<&[Shape]>,
    mode: Mode,
) -> Result<Sketch> {
    let outer_edges = match edges {
        Some(list) => {
            if list.is_empty() {
                return Ok(Sketch::empty());
            }
            let collected = collect_edges_from_shapes(list)?;
            if collected.is_empty() {
                return Ok(Sketch::empty());
            }
            collected
        }
        None => match ctx.as_ref() {
            Some(builder) => {
                if builder.pending_edges.is_empty() {
                    return Err(B123dError::invalid_argument("No objects to create a face"));
                }
                builder.pending_edges.as_slice().to_vec()
            }
            None => {
                return Err(B123dError::invalid_argument("No objects to create a face"));
            }
        },
    };

    let wires = Wire::combine_edges(&outer_edges, TOLERANCE)?;
    let outer_wire = wires
        .first()
        .ok_or_else(|| B123dError::invalid_geometry("edges failed to form a wire"))?;
    let face = ensure_upward_face(Face::make_from_wire(outer_wire, true)?)?;

    finalize_sketch_op(ctx, face, mode)
}

// ---------------------------------------------------------------------------
// hull / make_hull
// ---------------------------------------------------------------------------

/// Input element accepted by [`hull`] (`Shape` or bare 2D/3D point).
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum HullInput {
    Shape(Shape),
    Point(Vector),
}

impl From<Vector> for HullInput {
    fn from(v: Vector) -> Self {
        Self::Point(v)
    }
}

impl From<(f64, f64)> for HullInput {
    fn from((x, y): (f64, f64)) -> Self {
        Self::Point(Vector::new(x, y, 0.0))
    }
}

impl From<Shape> for HullInput {
    fn from(s: Shape) -> Self {
        Self::Shape(s)
    }
}

/// Circle primitive extracted for exact tangent-line convex hulls.
#[derive(Clone, Copy, Debug)]
struct Circle2D {
    cx: f64,
    cy: f64,
    r: f64,
}

/// Compute the 2D convex hull of `limits` (edges, wires, vertices, points, or
/// `ctx.pending_edges` + `ctx.sketch_local.edges()` when `limits` is `None`).
///
/// Uses [`convex_hull_2d_indices`] from `b123d_topology::one_d::curve_math`.
/// When inputs consist strictly of full circles and/or points, builds the exact
/// analytic circle+tangent-line hull; for arbitrary curves (arcs, splines,
/// ellipses), samples densely and constructs the hull polygon using
/// [`convex_hull_2d_indices`].
pub fn hull(
    ctx: Option<&mut BuildSketch>,
    limits: Option<&[HullInput]>,
    mode: Mode,
) -> Result<Sketch> {
    let mut edges: Vec<Edge> = Vec::new();
    let mut points: Vec<Vector> = Vec::new();

    match limits {
        Some(items) => {
            if items.is_empty() {
                return Ok(Sketch::empty());
            }
            for item in items {
                match item {
                    HullInput::Point(v) => points.push(*v),
                    HullInput::Shape(s) => {
                        if s.is_empty() {
                            continue;
                        }
                        match s.shape_type() {
                            ShapeType::Vertex => {
                                points
                                    .push(b123d_topology::Vertex::try_from(s.clone())?.to_vector());
                            }
                            ShapeType::Edge
                            | ShapeType::Wire
                            | ShapeType::Face
                            | ShapeType::Shell => {
                                edges.extend(s.edges().into_vec());
                            }
                            ShapeType::Compound => {
                                for sub in unpack_compound(s)? {
                                    if sub.shape_type() == ShapeType::Vertex {
                                        points.push(
                                            b123d_topology::Vertex::try_from(sub)?.to_vector(),
                                        );
                                    } else {
                                        edges.extend(sub.edges().into_vec());
                                    }
                                }
                            }
                            other => {
                                return Err(B123dError::invalid_argument(format!(
                                    "unsupported shape type for hull: {other}"
                                )));
                            }
                        }
                    }
                }
            }
            if edges.is_empty() && points.is_empty() {
                return Ok(Sketch::empty());
            }
        }
        None => match ctx.as_ref() {
            Some(builder) => {
                edges.extend(builder.pending_edges.iter().cloned());
                edges.extend(builder.sketch_local.edges().into_vec());
                if edges.is_empty() {
                    return Err(B123dError::invalid_argument("No objects to create a hull"));
                }
            }
            None => {
                return Err(B123dError::invalid_argument("No objects to create a hull"));
            }
        },
    }

    // Fast exact analytic path when every edge is a full circle in XY.
    let face = if let Some(circles) = try_extract_full_circles(&edges)? {
        if !circles.is_empty() {
            build_exact_circles_and_points_hull(&circles, &points)?
        } else {
            build_sampled_convex_hull(&edges, &points)?
        }
    } else {
        build_sampled_convex_hull(&edges, &points)?
    };

    finalize_sketch_op(ctx, ensure_upward_face(face)?, mode)
}

/// Alias matching upstream `operations_sketch.make_hull`.
#[inline]
pub fn make_hull(
    ctx: Option<&mut BuildSketch>,
    limits: Option<&[HullInput]>,
    mode: Mode,
) -> Result<Sketch> {
    hull(ctx, limits, mode)
}

/// Attempt to treat every edge in `edges` as a full XY circle (`r = 0` points
/// are passed separately).
fn try_extract_full_circles(edges: &[Edge]) -> Result<Option<Vec<Circle2D>>> {
    let mut out = Vec::with_capacity(edges.len());
    for e in edges {
        if e.geom_type()? != GeomType::Circle || !e.is_closed()? {
            return Ok(None);
        }
        let r = e.radius()?;
        let bb = e.as_shape().bounding_box()?;
        let c = bb.center();
        out.push(Circle2D {
            cx: c.x,
            cy: c.y,
            r,
        });
    }
    Ok(Some(out))
}

/// Exact 2D convex hull of full circles and discrete points, returning a planar
/// face bounded by exact circular arcs and tangent straight segments.
fn build_exact_circles_and_points_hull(circles: &[Circle2D], points: &[Vector]) -> Result<Face> {
    // Represent points as radius-0 disks uniformly.
    let mut disks: Vec<Circle2D> = circles.to_vec();
    for p in points {
        disks.push(Circle2D {
            cx: p.x,
            cy: p.y,
            r: 0.0,
        });
    }

    // Remove disks completely contained inside another disk.
    let mut active = Vec::with_capacity(disks.len());
    for (i, d) in disks.iter().enumerate() {
        let covered = disks.iter().enumerate().any(|(j, other)| {
            if i == j {
                return false;
            }
            let dist = (d.cx - other.cx).hypot(d.cy - other.cy);
            dist + d.r <= other.r + 1e-9 && (other.r > d.r + 1e-9 || j < i)
        });
        if !covered {
            active.push(*d);
        }
    }

    if active.len() == 1 {
        let d = active[0];
        let plane = Plane::new(Vector::new(d.cx, d.cy, 0.0), Some(Vector::X), Vector::Z)?;
        return Face::make_circle(d.r, &plane);
    }

    // Sample densely around each disk to determine the CCW cyclic sequence of
    // disks along the outer convex hull boundary using `convex_hull_2d_indices`.
    const DISK_SAMPLES: usize = 96;
    let mut sample_pts: Vec<[f64; 2]> = Vec::new();
    let mut sample_owner: Vec<usize> = Vec::new();
    for (idx, d) in active.iter().enumerate() {
        if d.r <= 1e-12 {
            sample_pts.push([d.cx, d.cy]);
            sample_owner.push(idx);
        } else {
            for k in 0..DISK_SAMPLES {
                let ang = TAU * (k as f64) / (DISK_SAMPLES as f64);
                sample_pts.push([d.cx + d.r * ang.cos(), d.cy + d.r * ang.sin()]);
                sample_owner.push(idx);
            }
        }
    }

    let hull_idx = convex_hull_2d_indices(&sample_pts);
    if hull_idx.len() < 3 {
        return Err(B123dError::invalid_geometry("degenerate convex hull"));
    }

    // Compress consecutive hull vertices sharing the same owner into a cyclic
    // sequence of disk visits.
    let mut seq: Vec<usize> = Vec::new();
    for &hi in &hull_idx {
        let owner = sample_owner[hi];
        if seq.last() != Some(&owner) {
            seq.push(owner);
        }
    }
    if seq.len() > 1 && seq.first() == seq.last() {
        seq.pop();
    }

    if seq.len() == 1 {
        let d = active[seq[0]];
        let plane = Plane::new(Vector::new(d.cx, d.cy, 0.0), Some(Vector::X), Vector::Z)?;
        return Face::make_circle(d.r, &plane);
    }

    // Compute exact CCW outer bitangent normal angle for each consecutive pair `(a -> b)`.
    let m = seq.len();
    let mut pair_normals: Vec<f64> = Vec::with_capacity(m);
    for i in 0..m {
        let a = active[seq[i]];
        let b = active[seq[(i + 1) % m]];
        let dx = b.cx - a.cx;
        let dy = b.cy - a.cy;
        let dist = dx.hypot(dy);
        let dir_angle = dy.atan2(dx);
        let cos_alpha = ((a.r - b.r) / dist).clamp(-1.0, 1.0);
        // Right-hand outward normal of CCW edge from `a` to `b`.
        let normal_angle = dir_angle - cos_alpha.acos();
        pair_normals.push(normal_angle);
    }

    let mut boundary_edges: Vec<Edge> = Vec::with_capacity(2 * m);
    for i in 0..m {
        let curr = active[seq[i]];
        let next = active[seq[(i + 1) % m]];
        let prev_n = pair_normals[(i + m - 1) % m];
        let curr_n = pair_normals[i];

        // Emit circular arc on `curr` from `prev_n` to `curr_n` (CCW) if `curr.r > 0`.
        if curr.r > 1e-12 {
            let sweep = (curr_n - prev_n).rem_euclid(TAU);
            if sweep > 1e-7 && sweep < TAU - 1e-7 {
                let plane = Plane::new(
                    Vector::new(curr.cx, curr.cy, 0.0),
                    Some(Vector::X),
                    Vector::Z,
                )?;
                let a1 = prev_n.to_degrees();
                let a2 = a1 + sweep.to_degrees();
                boundary_edges.push(Edge::make_circle(curr.r, plane, a1, a2)?);
            }
        }

        // Emit exact outer bitangent segment from `curr` to `next`.
        let p0 = Vector::new(
            curr.cx + curr.r * curr_n.cos(),
            curr.cy + curr.r * curr_n.sin(),
            0.0,
        );
        let p1 = Vector::new(
            next.cx + next.r * curr_n.cos(),
            next.cy + next.r * curr_n.sin(),
            0.0,
        );
        if (p1 - p0).length() > TOLERANCE {
            boundary_edges.push(Edge::make_line(p0, p1)?);
        }
    }

    let wire = Wire::make_wire_sequenced(&boundary_edges, true)?;
    Face::make_from_wire(&wire, true)
}

/// General 2D convex hull constructed by sampling edges and running
/// [`convex_hull_2d_indices`].
fn build_sampled_convex_hull(edges: &[Edge], points: &[Vector]) -> Result<Face> {
    let mut pts_2d: Vec<[f64; 2]> = Vec::with_capacity(points.len() + edges.len() * 8);
    for p in points {
        pts_2d.push([p.x, p.y]);
    }
    for e in edges {
        let gtype = e.geom_type().unwrap_or(GeomType::Other);
        if gtype == GeomType::Line {
            let p0 = e.position_at(0.0, PositionMode::Parameter)?;
            let p1 = e.position_at(1.0, PositionMode::Parameter)?;
            pts_2d.push([p0.x, p0.y]);
            pts_2d.push([p1.x, p1.y]);
        } else {
            let params: Vec<f64> = (0..=HULL_SAMPLES_PER_EDGE)
                .map(|i| i as f64 / HULL_SAMPLES_PER_EDGE as f64)
                .collect();
            for p in e.positions(&params, PositionMode::Parameter)? {
                pts_2d.push([p.x, p.y]);
            }
        }
    }

    let hull_idx = convex_hull_2d_indices(&pts_2d);
    if hull_idx.len() < 3 {
        return Err(B123dError::invalid_geometry(
            "convex hull requires at least 3 non-collinear points",
        ));
    }

    let hull_pts: Vec<Vector> = hull_idx
        .into_iter()
        .map(|i| Vector::new(pts_2d[i][0], pts_2d[i][1], 0.0))
        .collect();
    let wire = Wire::make_polygon(&hull_pts, true)?;
    Face::make_from_wire(&wire, true)
}

// ---------------------------------------------------------------------------
// trace
// ---------------------------------------------------------------------------

/// Convert edges, wires, curves, or `ctx.pending_edges` into planar ribbon
/// faces of total width `line_width`.
///
/// Mirrors upstream `operations_sketch.trace`.
pub fn trace(
    ctx: Option<&mut BuildSketch>,
    lines: Option<&[Shape]>,
    line_width: f64,
    mode: Mode,
) -> Result<Sketch> {
    if !line_width.is_finite() || line_width <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "line_width must be finite and positive, got {line_width}"
        )));
    }

    let trace_edges = match lines {
        Some(list) => {
            if list.is_empty() {
                return Ok(Sketch::empty());
            }
            let collected = collect_edges_from_shapes(list)?;
            if collected.is_empty() {
                return Ok(Sketch::empty());
            }
            collected
        }
        None => match ctx.as_ref() {
            Some(builder) => {
                if builder.pending_edges.is_empty() {
                    return Err(B123dError::invalid_argument("No objects to trace"));
                }
                builder.pending_edges.as_slice().to_vec()
            }
            None => {
                return Err(B123dError::invalid_argument("No objects to trace"));
            }
        },
    };

    let half_w = 0.5 * line_width;
    let wires = Wire::combine_edges(&trace_edges, TOLERANCE)?;
    let mut ribbon_faces: Vec<Face> = Vec::new();

    for wire in &wires {
        let edges = wire.edges()?;
        if edges.is_empty() {
            continue;
        }
        // Build a planar ribbon for each edge and fuse them together for clean
        // corners matching upstream `Transition.RIGHT` miter sweeps.
        let mut edge_faces = Vec::with_capacity(edges.len());
        for e in &edges {
            edge_faces.push(trace_single_edge(e, half_w)?);
        }
        let wire_face = if edge_faces.len() == 1 {
            edge_faces.remove(0)
        } else {
            let fused = edge_faces[0]
                .as_shape()
                .fuse_many(edge_faces[1..].iter().map(ShapeInput::as_shape))?;
            let faces = fused.faces();
            if faces.len() == 1 {
                faces.into_vec().remove(0)
            } else {
                // Keep compound if disjoint.
                ribbon_faces.extend(faces.into_vec());
                continue;
            }
        };
        ribbon_faces.push(wire_face);
    }

    if ribbon_faces.is_empty() {
        return Ok(Sketch::empty());
    }

    let combined_shape = if ribbon_faces.len() == 1 {
        ribbon_faces.remove(0).into_shape()
    } else {
        ribbon_faces[0]
            .as_shape()
            .fuse_many(ribbon_faces[1..].iter().map(ShapeInput::as_shape))?
    };

    let faces = combined_shape.faces();
    let result_sketch = Sketch::from_shapes(faces.into_vec())?;

    if let Some(builder) = ctx {
        if mode != Mode::Private {
            let to_add: Vec<Shape> = result_sketch
                .faces()
                .into_vec()
                .into_iter()
                .map(Shape::from)
                .collect();
            builder.add_to_context(&to_add, false, true, mode)?;
        }
        builder.pending_edges = ShapeList::new();
    }

    Ok(result_sketch)
}

/// Build a planar ribbon face of half-width `half_w` centered on a single edge.
fn trace_single_edge(edge: &Edge, half_w: f64) -> Result<Face> {
    if edge.geom_type()? == GeomType::Line {
        let p0 = edge.position_at(0.0, PositionMode::Parameter)?;
        let p1 = edge.position_at(1.0, PositionMode::Parameter)?;
        let dir = (p1 - p0).try_normalized()?;
        let perp = Vector::new(-dir.y, dir.x, 0.0) * half_w;
        let pts = [p0 - perp, p1 - perp, p1 + perp, p0 + perp, p0 - perp];
        let wire = Wire::make_polygon(&pts, true)?;
        return ensure_upward_face(Face::make_from_wire(&wire, true)?);
    }

    // For curved edges, offset both sides and bridge with straight end caps.
    let left = edge.offset_2d(half_w, Some(Plane::xy()), Kind::Arc)?;
    let right = edge.offset_2d(-half_w, Some(Plane::xy()), Kind::Arc)?;
    let l0 = left.position_at(0.0, PositionMode::Parameter)?;
    let l1 = left.position_at(1.0, PositionMode::Parameter)?;
    let r0 = right.position_at(0.0, PositionMode::Parameter)?;
    let r1 = right.position_at(1.0, PositionMode::Parameter)?;

    if edge.is_closed()? {
        let outer = Wire::make_wire(std::slice::from_ref(&left))?;
        let inner = Wire::make_wire(std::slice::from_ref(&right))?;
        let (o, i) = if outer.as_shape().length() >= inner.as_shape().length() {
            (outer, inner)
        } else {
            (inner, outer)
        };
        let outer_face = ensure_upward_face(Face::make_from_wire(&o, true)?)?;
        let inner_face = ensure_upward_face(Face::make_from_wire(&i, true)?)?;
        let cut_shape = outer_face.as_shape().cut(inner_face.as_shape())?;
        let face = cut_shape
            .faces()
            .into_vec()
            .into_iter()
            .next()
            .ok_or_else(|| B123dError::invalid_geometry("closed trace cut produced no face"))?;
        return ensure_upward_face(face);
    }

    let cap_end = Edge::make_line(l1, r1)?;
    let cap_start = Edge::make_line(r0, l0)?;
    let wire = Wire::make_wire_sequenced(&[left, cap_end, right.reversed()?, cap_start], true)?;
    ensure_upward_face(Face::make_from_wire(&wire, true)?)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::sketch::{CircleObj, TrapezoidObj};
    use std::f64::consts::PI;

    const EPS: f64 = 1e-3;

    #[test]
    fn voronoi_2d_and_clipped_cells_exact_square() {
        let sites = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]];
        let diag = voronoi_2d(&sites);
        assert_eq!(diag.sites.len(), 4);
        assert!(!diag.vertices.is_empty());
        // All 4 corners of the square are cocircular around (1, 1).
        for v in &diag.vertices {
            assert!((v[0] - 1.0).abs() < 1e-6);
            assert!((v[1] - 1.0).abs() < 1e-6);
        }

        // Clipped to [0, 2] x [0, 2], each of the 4 sites owns a 1x1 quadrant cell.
        let cells = voronoi_clipped_cells(&sites, ([0.0, 0.0], [2.0, 2.0]));
        assert_eq!(cells.len(), 4);
        for cell in &cells {
            assert_eq!(cell.vertices.len(), 4);
            let mut area2 = 0.0;
            for i in 0..cell.vertices.len() {
                let a = cell.vertices[i];
                let b = cell.vertices[(i + 1) % cell.vertices.len()];
                area2 += a[0] * b[1] - b[0] * a[1];
            }
            assert!((0.5 * area2.abs() - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn make_face_and_flipped_normal() {
        let w = Wire::make_polygon(&[(0.0, 0.0), (2.0, 0.0), (1.0, 2.0)], true).unwrap();
        let edge_shapes: Vec<Shape> = w
            .edges()
            .unwrap()
            .into_vec()
            .into_iter()
            .map(Shape::from)
            .collect();
        let sk = make_face(None, Some(&edge_shapes), Mode::Add).unwrap();
        assert_eq!(sk.faces().len(), 1);
        assert!((sk.area() - 2.0).abs() < EPS);
        assert!(sk.faces()[0].normal_at(0.5, 0.5).unwrap().z > 0.0);

        assert!(make_face(None, None, Mode::Add).is_err());
        assert!(make_face(None, Some(&[]), Mode::Add)
            .unwrap()
            .as_shape()
            .is_empty());
    }

    #[test]
    fn hull_circles_points_and_general_edges() {
        let c1 = CircleObj::new(10.0)
            .build()
            .unwrap()
            .as_shape()
            .translated((-10.0, 0.0, 0.0))
            .unwrap();
        let c2 = CircleObj::new(7.0)
            .build()
            .unwrap()
            .as_shape()
            .translated((10.0, 0.0, 0.0))
            .unwrap();

        let limits = vec![
            HullInput::Shape(c1.edges()[0].clone().into_shape()),
            HullInput::Shape(c2.edges()[0].clone().into_shape()),
        ];
        let sk = hull(None, Some(&limits), Mode::Add).unwrap();
        assert!((sk.area() - 577.8808).abs() < 0.05);

        let square = hull(
            None,
            Some(&[
                HullInput::from((0.0, 0.0)),
                HullInput::from((1.0, 0.0)),
                HullInput::from((1.0, 1.0)),
                HullInput::from((0.0, 1.0)),
            ]),
            Mode::Add,
        )
        .unwrap();
        assert!((square.area() - 1.0).abs() < EPS);

        let teardrop = hull(
            None,
            Some(&[
                HullInput::from((0.0, 3.0)),
                HullInput::Shape(
                    Edge::make_circle(1.0, Plane::xy(), 0.0, 360.0)
                        .unwrap()
                        .into(),
                ),
            ]),
            Mode::Add,
        )
        .unwrap();
        assert!((teardrop.area() - 4.7391).abs() < 0.05);
        assert!(teardrop.faces()[0].normal_at(0.5, 0.5).unwrap().z > 0.0);
        assert!(hull(None, None, Mode::Add).is_err());
    }

    #[test]
    fn trace_line_and_polyline() {
        let seg = Edge::make_line((0.0, 0.0, 0.0), (10.0, 0.0, 0.0)).unwrap();
        let sk = trace(None, Some(&[seg.into()]), 1.0, Mode::Add).unwrap();
        assert_eq!(sk.faces().len(), 1);
        assert!((sk.area() - 10.0).abs() < EPS);

        let poly = Wire::make_polygon(&[(0.0, 0.0), (10.0, 10.0), (20.0, 10.0)], false).unwrap();
        let traced = trace(None, Some(&[poly.into()]), 4.0, Mode::Add).unwrap();
        assert_eq!(traced.faces().len(), 1);
        assert!(traced.area() > 60.0);

        let circ = Edge::make_circle(5.0, Plane::xy(), 0.0, 360.0).unwrap();
        let ring = trace(None, Some(&[circ.into()]), 2.0, Mode::Add).unwrap();
        assert_eq!(ring.faces().len(), 1);
        assert!((ring.area() - (PI * (36.0 - 16.0))).abs() < 0.1);

        assert!(trace(None, None, 1.0, Mode::Add).is_err());
    }

    #[test]
    fn full_round_trapezoid_top_edge() {
        let trap = TrapezoidObj::new(0.5, 1.0, 90.0 - 8.0).build().unwrap();
        let edges = trap.edges().unwrap();
        let top_edge = edges
            .iter()
            .max_by(|a, b| {
                let ya = a.as_shape().bounding_box().unwrap().center().y;
                let yb = b.as_shape().bounding_box().unwrap().center().y;
                ya.total_cmp(&yb)
            })
            .unwrap()
            .clone();
        // Ensure topo_parent is the trapezoid face.
        let rounded = full_round(None, &top_edge, false, 40, Mode::Replace).unwrap();
        assert!(rounded.area() < trap.area().unwrap());

        // Standalone edge without parent must error.
        let orphan = Edge::make_line((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)).unwrap();
        assert!(full_round(None, &orphan, false, 40, Mode::Replace).is_err());
    }
}
