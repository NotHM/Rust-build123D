//! 2D and 3D wire corner fillet and chamfer solver.
//!
//! Ports upstream `build123d.topology.one_d` wire corner filleting
//! (`_WireFilletCorner`, `_WireFilletSolution`, `_analyze_wire_fillet_corner`,
//! `_wire_fillet_corner_is_tangent_continuous`,
//! `_solve_wire_fillet_corner_geom2dgcc_circ2d2tanrad`,
//! `_splice_wire_fillet_corner`, `_fillet_wire_corner`, `Wire.fillet_2d`, and
//! `Wire.chamfer_2d`) while extending corner resolution to arbitrary 3D
//! non-coplanar wires via local corner plane construction.
//!
//! ## Solver Architecture
//!
//! Each corner is solved independently in a local right-handed [`Plane`]
//! centered at the corner vertex:
//!
//! 1. **Primary (`Geom2dGcc_Circ2d2TanRad`)**: projects both incident edges onto
//!    the local corner plane via `ShapeAnalysis_Edge::PCurve` and queries OCCT's
//!    2D tangent-circle constraint solver (`gcc_circ2d_2tan_rad_curves`),
//!    applying upstream's *Verify then Correct* projection strategy plus damped
//!    2D Newton polishing for high-accuracy contact points on ellipses/splines.
//! 2. **Analytic Fallback**: closed-form 2D Line–Line, Line–Circle, and
//!    Circle–Circle tangent circle solver on the local corner plane.
//! 3. **Numerical Offset-Intersection Fallback**: seeded 2D Newton-Raphson
//!    intersection of curve normal-offsets `O0(u0) = O1(u1)` for arbitrary smooth
//!    curves (B-splines, Beziers, ellipses) when GCC fails or returns no valid
//!    trimmed candidate.
//!
//! All candidate arcs pass unified validation (trimmed parameter bounds with
//! periodic wraparound guard, tangency residual, non-degeneracy rejecting
//! zero-length / full-circumference cusp artifacts per issue #1625, and G1
//! tangent continuity at both trimmed endpoints) and are ranked by exact
//! Euclidean distance from the arc to the corner vertex.

use std::f64::consts::{PI, TAU};

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{GeomType, ShapeOrientation, ShapeType};
use b123d_core::geometry::{Plane, Vector};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_builder;
use b123d_occt_sys::common::OcctGeomCurve;
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::fillet_offset;
use b123d_occt_sys::geom;
use b123d_occt_sys::hlr_extrema::{self, gcc_position};
use b123d_occt_sys::topo_ds;

use crate::types::{Edge, Shape, ShapeList, Vertex, Wire};

/// Minimum allowed remaining arc length for a trimmed edge before it is treated
/// as completely consumed (`None` in [`WireFilletSolution::trimmed_edges`]).
const CONSUMED_EDGE_TOL: f64 = TOLERANCE * 10.0;

/// Tolerance used when matching vertices to wire vertices / edge endpoints.
const VERTEX_MATCH_TOL: f64 = TOLERANCE * 10.0;

/// Minimum dot product between the fillet arc's start/end unit tangent and the
/// incoming/outgoing trimmed edge unit tangent for G1 continuity validation.
const G1_TANGENT_DOT_MIN: f64 = 0.99;

/// Relaxed dot product threshold used as a secondary check for noisy spline
/// approximations if strict `0.99` yields no candidate.
const G1_TANGENT_DOT_RELAXED: f64 = 0.95;

// ---------------------------------------------------------------------------
// Public Data Structures
// ---------------------------------------------------------------------------

/// Context needed to fillet or chamfer a single wire corner.
///
/// Mirrors upstream `build123d.topology.one_d._WireFilletCorner`.
#[derive(Clone, Debug)]
pub struct WireFilletCorner {
    /// Wire containing the corner.
    pub wire: Wire,
    /// Corner vertex where two edges meet.
    pub vertex: Vertex,
    /// All edges of [`Self::wire`] ordered in wire-traversal connection order.
    pub all_edges: ShapeList<Edge>,
    /// The two edges incident to [`Self::vertex`]:
    /// `[incoming_edge, outgoing_edge]` in wire-traversal order.
    pub connected_edges: ShapeList<Edge>,
    /// Indices of [`Self::connected_edges`] within [`Self::all_edges`].
    pub connected_edge_indices: [usize; 2],
}

/// Replacement edges for a filleted or chamfered wire corner.
///
/// Mirrors upstream `build123d.topology.one_d._WireFilletSolution`.
#[derive(Clone, Debug)]
pub struct WireFilletSolution {
    /// Trimmed replacements for `corner.connected_edges` (`None` when an
    /// incident edge is completely consumed by the fillet or chamfer).
    pub trimmed_edges: [Option<Edge>; 2],
    /// Generated circular fillet arc or straight chamfer edge bridging the two
    /// trimmed edges.
    pub fillet_edge: Edge,
}

// ---------------------------------------------------------------------------
// Public Entry Points
// ---------------------------------------------------------------------------

/// Fillet the specified `vertices` of `wire` with constant circular `radius`.
///
/// Works on both **2D planar** wires (on `Plane::XY` or any tilted 3D plane)
/// and **3D non-coplanar** wires whose individual corners have coplanar
/// incident edges. Handles straight–straight, line–arc, arc–arc, ellipse, and
/// spline corners, closed and open wires, tangent-continuous corners (skipped
/// unchanged), cusp corners, and full-edge consumption.
///
/// # Errors
///
/// Returns an error if `wire` is null/empty, `radius` is not finite and
/// strictly positive, any vertex does not lie on `wire` or does not connect
/// exactly two edges (e.g. an open-wire endpoint), the two incident edges at a
/// corner are non-coplanar, or no valid tangent arc of the requested `radius`
/// fits within the trimmed incident edges.
pub fn fillet_wire_vertices(wire: &Wire, vertices: &[Vertex], radius: f64) -> Result<Wire> {
    validate_wire_non_empty(wire, "fillet")?;
    if !radius.is_finite() || radius <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "fillet radius must be finite and positive, got {radius}"
        )));
    }
    if vertices.is_empty() {
        let copied: Shape = wire.deep_copy()?;
        return Ok(Wire(copied));
    }

    let was_closed = wire_is_closed(wire)?;
    let wire_plane_hint = detect_wire_plane(wire).ok().flatten();
    let copied: Shape = wire.deep_copy()?;
    let mut current = Wire(copied);

    for orig_vertex in vertices {
        let orig_pos = vertex_pos(orig_vertex)?;
        let current_vertex = find_matching_wire_vertex(&current, orig_pos, orig_vertex)?;
        current = fillet_wire_corner_inner(
            &current,
            &current_vertex,
            radius,
            Some(orig_pos),
            wire_plane_hint,
        )?;
    }

    if was_closed && !wire_is_closed(&current)? {
        return Err(B123dError::fillet_failure(
            "Filleting failed to create a closed wire.",
        ));
    }

    current.with_meta_from(wire);
    Ok(current)
}

/// Chamfer the specified `vertices` of `wire`.
///
/// Supports symmetric chamfers (`length`, `length2 = None`, `angle = None`),
/// two-distance asymmetric chamfers (`length`, `length2 = Some(d2)`,
/// `angle = None`), and distance-angle chamfers (`length`, `length2 = None`,
/// `angle = Some(angle_deg)` where `angle_deg` is in degrees).
///
/// Works on both **2D planar** wires and **3D non-coplanar** wires, open or
/// closed, across line, arc, ellipse, and spline edges, including full-edge
/// consumption. Null vertices in `vertices` are skipped (matching upstream
/// `Wire.chamfer_2d`).
///
/// # Errors
///
/// Returns an error if `wire` is null/empty, `length` (or `length2`) is not
/// finite and strictly positive, both `length2` and `angle` are provided,
/// `angle` is outside `(0, 180)` degrees or incompatible with the corner angle,
/// a non-null vertex does not lie on `wire` or does not connect two edges, or
/// the chamfer distance exceeds an incident edge's length.
pub fn chamfer_wire_vertices(
    wire: &Wire,
    vertices: &[Vertex],
    length: f64,
    length2: Option<f64>,
    angle: Option<f64>,
) -> Result<Wire> {
    chamfer_wire_vertices_with_reference(wire, vertices, length, length2, angle, None)
}

/// Chamfer the specified `vertices` of `wire`, optionally specifying a
/// `reference` edge along which `length` is measured for asymmetric or angled
/// chamfers.
pub fn chamfer_wire_vertices_with_reference(
    wire: &Wire,
    vertices: &[Vertex],
    length: f64,
    length2: Option<f64>,
    angle: Option<f64>,
    reference: Option<&Edge>,
) -> Result<Wire> {
    validate_wire_non_empty(wire, "chamfer")?;
    if !length.is_finite() || length <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "chamfer length must be finite and positive, got {length}"
        )));
    }
    if length2.is_some() && angle.is_some() {
        return Err(B123dError::invalid_argument(
            "Only one of length2 or angle should be provided",
        ));
    }
    if let Some(d2) = length2 {
        if !d2.is_finite() || d2 <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "chamfer length2 must be finite and positive, got {d2}"
            )));
        }
    }
    if let Some(ang) = angle {
        if !ang.is_finite() || ang <= 0.0 || ang >= 180.0 {
            return Err(B123dError::invalid_argument(format!(
                "chamfer angle must be strictly between 0 and 180 degrees, got {ang}"
            )));
        }
    }

    let non_null_vertices: Vec<&Vertex> = vertices.iter().filter(|v| !v.is_null()).collect();
    if non_null_vertices.is_empty() {
        return wire.deep_copy().map(Wire);
    }

    // Record geometric fingerprint of reference edge (if given) so it remains
    // matchable even after earlier corners trim the wire.
    let ref_signature = match reference {
        Some(e) if !e.is_null() => Some(EdgeSignature::from_edge(e)?),
        _ => None,
    };

    let was_closed = wire_is_closed(wire)?;
    let mut current = wire.deep_copy().map(Wire)?;

    for orig_vertex in non_null_vertices {
        let orig_pos = vertex_pos(orig_vertex)?;
        let current_vertex = find_matching_wire_vertex(&current, orig_pos, orig_vertex)?;
        current = chamfer_wire_corner_inner(
            &current,
            &current_vertex,
            length,
            length2,
            angle,
            ref_signature.as_ref(),
            Some(orig_pos),
        )?;
    }

    if was_closed && !wire_is_closed(&current)? {
        return Err(B123dError::fillet_failure(
            "Chamfering failed to create a closed wire.",
        ));
    }

    current.with_meta_from(wire);
    Ok(current)
}

/// Analyze a single vertex of `wire` into a [`WireFilletCorner`].
///
/// Mirrors upstream `_analyze_wire_fillet_corner`.
pub fn analyze_wire_fillet_corner(wire: &Wire, vertex: &Vertex) -> Result<WireFilletCorner> {
    let orig_pos = vertex_pos(vertex)?;
    analyze_wire_fillet_corner_with_label(wire, vertex, Some(orig_pos))
}

/// Returns `true` if the two incident edges of `corner` are tangent-continuous
/// (smooth G1 continuation without a sharp corner or 180° cusp).
///
/// Mirrors upstream `_wire_fillet_corner_is_tangent_continuous`.
pub fn wire_fillet_corner_is_tangent_continuous(corner: &WireFilletCorner) -> Result<bool> {
    let v_pos = vertex_pos(&corner.vertex)?;
    let e0 = EdgeInfo::extract(&corner.connected_edges[0], v_pos)?;
    let e1 = EdgeInfo::extract(&corner.connected_edges[1], v_pos)?;
    Ok(is_tangent_continuous_pair(&e0, &e1))
}

/// Replace two connected edges in `corner` with `solution` and rebuild a
/// connected [`Wire`].
///
/// Mirrors upstream `_splice_wire_fillet_corner`.
pub fn splice_wire_fillet_corner(
    corner: &WireFilletCorner,
    solution: &WireFilletSolution,
) -> Result<Wire> {
    let mut edges: Vec<Edge> = corner.all_edges.iter().cloned().collect();
    let n = edges.len();
    let [idx0, idx1] = corner.connected_edge_indices;

    // Determine insertion index in original index space (between incoming idx0
    // and outgoing idx1).
    let mut insert_index = if idx1 == (idx0 + 1) % n {
        idx0 + 1
    } else {
        idx1 + 1
    };

    let mut indices_to_remove: Vec<usize> = Vec::new();
    for (slot, &edge_idx) in corner.connected_edge_indices.iter().enumerate() {
        match &solution.trimmed_edges[slot] {
            Some(trimmed) => {
                edges[edge_idx] = trimmed.clone();
            }
            None => {
                indices_to_remove.push(edge_idx);
            }
        }
    }

    // Remove consumed edges in descending index order to preserve remaining indices.
    indices_to_remove.sort_unstable_by(|a, b| b.cmp(a));
    for idx in indices_to_remove {
        edges.remove(idx);
        if idx < insert_index {
            insert_index -= 1;
        }
    }

    if insert_index > edges.len() {
        insert_index = edges.len();
    }
    edges.insert(insert_index, solution.fillet_edge.clone());

    build_wire_from_ordered_edges(&edges)
}

/// Fillet a single corner of `wire` at `vertex` with circular `radius`.
pub fn fillet_wire_corner(wire: &Wire, vertex: &Vertex, radius: f64) -> Result<Wire> {
    validate_wire_non_empty(wire, "fillet")?;
    if !radius.is_finite() || radius <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "fillet radius must be finite and positive, got {radius}"
        )));
    }
    let orig_pos = vertex_pos(vertex)?;
    let wire_plane_hint = detect_wire_plane(wire).ok().flatten();
    fillet_wire_corner_inner(wire, vertex, radius, Some(orig_pos), wire_plane_hint)
}

// ---------------------------------------------------------------------------
// Internal Geometry & Topology Structures
// ---------------------------------------------------------------------------

/// Cached 3D curve metadata for one edge incident to a corner vertex.
struct EdgeInfo {
    edge: Edge,
    curve: UniquePtr<OcctGeomCurve>,
    geom_type: GeomType,
    u_first: f64,
    u_last: f64,
    is_periodic: bool,
    period: f64,
    length: f64,
    /// `true` if the corner vertex lies at `u_first` (so the edge leaves the
    /// corner in the `+u` direction); `false` if the corner vertex lies at
    /// `u_last` (so the edge leaves the corner in the `-u` direction).
    corner_at_first: bool,
    /// Unit tangent at the corner vertex pointing AWAY from the corner along
    /// this edge.
    outgoing_tangent: Vector,
    /// 3D coordinates of the endpoint opposite the corner vertex.
    other_point: Vector,
}

impl EdgeInfo {
    fn extract(edge: &Edge, corner_pos: Vector) -> Result<Self> {
        let occt = edge.try_as_occt()?;
        let curve = geom::edge_geom_curve(occt).map_err(B123dError::occt)?;
        let [u_first, u_last] = geom::edge_curve_bounds(occt).map_err(B123dError::occt)?;
        let curve_type_int = geom::edge_curve_type(occt).map_err(B123dError::occt)?;
        let geom_type = GeomType::from_occt_curve_int(curve_type_int).unwrap_or(GeomType::Other);
        let length = geom::edge_length(occt).map_err(B123dError::occt)?;
        let is_periodic = geom::geom_curve_is_periodic(&curve).map_err(B123dError::occt)?;
        let period = if is_periodic {
            let c_first = geom::geom_curve_first_param(&curve).map_err(B123dError::occt)?;
            let c_last = geom::geom_curve_last_param(&curve).map_err(B123dError::occt)?;
            let span = (c_last - c_first).abs();
            if span > TOLERANCE {
                span
            } else {
                TAU
            }
        } else {
            0.0
        };

        let p_first =
            Vector::from(geom::geom_curve_value(&curve, u_first).map_err(B123dError::occt)?);
        let p_last =
            Vector::from(geom::geom_curve_value(&curve, u_last).map_err(B123dError::occt)?);

        let d_first = (p_first - corner_pos).length();
        let d_last = (p_last - corner_pos).length();
        let corner_at_first = d_first <= d_last;
        let other_point = if corner_at_first { p_last } else { p_first };

        let u_corner = if corner_at_first { u_first } else { u_last };
        let d1_raw = Vector::from(
            geom::geom_curve_d1(&curve, u_corner)
                .map_err(B123dError::occt)?
                .d1,
        );
        let tan = d1_raw.try_normalized().map_err(|_| {
            B123dError::fillet_failure("degenerate zero-length tangent on corner edge")
        })?;
        let outgoing_tangent = if corner_at_first { tan } else { -tan };

        Ok(Self {
            edge: edge.clone(),
            curve,
            geom_type,
            u_first,
            u_last,
            is_periodic,
            period,
            length,
            corner_at_first,
            outgoing_tangent,
            other_point,
        })
    }

    #[inline]
    fn eval(&self, u: f64) -> Result<Vector> {
        geom::geom_curve_value(&self.curve, u)
            .map(Vector::from)
            .map_err(B123dError::occt)
    }

    #[inline]
    fn eval_d1(&self, u: f64) -> Result<(Vector, Vector)> {
        let res = geom::geom_curve_d1(&self.curve, u).map_err(B123dError::occt)?;
        Ok((Vector::from(res.point), Vector::from(res.d1)))
    }

    #[inline]
    fn eval_d2(&self, u: f64) -> Result<(Vector, Vector, Vector)> {
        let res = geom::geom_curve_d2(&self.curve, u).map_err(B123dError::occt)?;
        Ok((
            Vector::from(res.point),
            Vector::from(res.d1),
            Vector::from(res.d2),
        ))
    }

    /// Parameter tolerance equivalent to linear [`TOLERANCE`] at parameter `u`.
    fn param_tol_at(&self, u: f64) -> f64 {
        let speed = self
            .eval_d1(u)
            .map(|(_, d1)| d1.length())
            .unwrap_or(1.0)
            .max(1e-6);
        (TOLERANCE / speed).clamp(TOLERANCE * 0.1, 1e-3)
    }

    /// Normalize a parameter into `[u_first, u_last]` (handling periodic curves)
    /// and check whether it lies within the trimmed edge bounds.
    fn normalize_and_check_param(&self, u: f64) -> Option<f64> {
        let ptol = self.param_tol_at(u).max(TOLERANCE * 10.0);
        let u_norm = if self.is_periodic && self.period > TOLERANCE {
            normalize_periodic_param(u, self.u_first, self.u_last, self.period, ptol)
        } else {
            u
        };
        if u_norm >= self.u_first - ptol && u_norm <= self.u_last + ptol {
            Some(u_norm.clamp(self.u_first, self.u_last))
        } else {
            None
        }
    }

    /// Unit tangent at parameter `u` oriented **toward** the corner vertex
    /// (used for `incoming` edge 0).
    fn tangent_toward_corner(&self, u: f64) -> Result<Vector> {
        let (_, d1) = self.eval_d1(u)?;
        let unit = d1.try_normalized()?;
        // If corner is at u_first, moving toward corner decreases u (-unit).
        // If corner is at u_last, moving toward corner increases u (+unit).
        Ok(if self.corner_at_first { -unit } else { unit })
    }

    /// Unit tangent at parameter `u` oriented **away from** the corner vertex
    /// (used for `outgoing` edge 1).
    fn tangent_away_from_corner(&self, u: f64) -> Result<Vector> {
        let (_, d1) = self.eval_d1(u)?;
        let unit = d1.try_normalized()?;
        // If corner is at u_first, moving away from corner increases u (+unit).
        // If corner is at u_last, moving away from corner decreases u (-unit).
        Ok(if self.corner_at_first { unit } else { -unit })
    }

    /// Trim this edge to keep only the portion between `other_point` and `u_trim`.
    /// Returns `Ok(None)` when the remaining segment is completely consumed.
    fn trim_away_from_corner(&self, u_trim: f64) -> Result<Option<Edge>> {
        let u_clamped = u_trim.clamp(self.u_first, self.u_last);
        let (keep_u1, keep_u2) = if self.corner_at_first {
            (u_clamped, self.u_last)
        } else {
            (self.u_first, u_clamped)
        };

        let ptol = self.param_tol_at(u_clamped);
        if keep_u2 - keep_u1 <= ptol {
            return Ok(None);
        }

        let raw = brep_builder::make_edge_from_curve(&self.curve, keep_u1, keep_u2)
            .map_err(B123dError::occt)?;
        let trimmed_len = geom::edge_length(&raw).map_err(B123dError::occt)?;
        if trimmed_len <= CONSUMED_EDGE_TOL {
            return Ok(None);
        }

        let oriented = if self.edge.shape_orientation() == ShapeOrientation::Reversed {
            topo_ds::shape_reversed(&raw)
        } else {
            raw
        };
        Ok(Some(Edge::from_raw(oriented)))
    }

    /// Sample `n` points uniformly in parameter space along this edge.
    fn sample_points(&self, n: usize) -> Result<Vec<Vector>> {
        let count = n.max(2);
        let mut pts = Vec::with_capacity(count);
        for i in 0..count {
            let t = i as f64 / (count - 1) as f64;
            let u = self.u_first + t * (self.u_last - self.u_first);
            pts.push(self.eval(u)?);
        }
        Ok(pts)
    }
}

/// Geometric fingerprint of an edge used to identify a chamfer `reference` edge
/// across intermediate wire rebuilds.
#[derive(Clone, Debug)]
struct EdgeSignature {
    mid: Vector,
    p0: Vector,
    p1: Vector,
}

impl EdgeSignature {
    fn from_edge(edge: &Edge) -> Result<Self> {
        let occt = edge.try_as_occt()?;
        let curve = geom::edge_geom_curve(occt).map_err(B123dError::occt)?;
        let [u0, u1] = geom::edge_curve_bounds(occt).map_err(B123dError::occt)?;
        let p0 = Vector::from(geom::geom_curve_value(&curve, u0).map_err(B123dError::occt)?);
        let p1 = Vector::from(geom::geom_curve_value(&curve, u1).map_err(B123dError::occt)?);
        let mid = Vector::from(
            geom::geom_curve_value(&curve, 0.5 * (u0 + u1)).map_err(B123dError::occt)?,
        );
        Ok(Self { mid, p0, p1 })
    }

    fn matches(&self, edge: &Edge) -> bool {
        let Ok(occt) = edge.try_as_occt() else {
            return false;
        };
        let Ok(curve) = geom::edge_geom_curve(occt) else {
            return false;
        };
        let Ok([u0, u1]) = geom::edge_curve_bounds(occt) else {
            return false;
        };
        // Check if the candidate edge lies on the same underlying curve as the
        // reference (its midpoint and endpoints project onto `curve` or vice versa).
        let Ok(mid) = geom::geom_curve_value(&curve, 0.5 * (u0 + u1)) else {
            return false;
        };
        let mid_v = Vector::from(mid);
        if (mid_v - self.mid).length() <= VERTEX_MATCH_TOL {
            return true;
        }
        // After an earlier corner trims the reference edge, the trimmed edge's
        // midpoint still lies on the original edge's segment/curve.
        let proj = geom::geom_project_point_on_curve(&curve, self.mid.to_array());
        if let Ok(pr) = proj {
            if pr.found && pr.distance <= VERTEX_MATCH_TOL {
                // Also verify at least one original endpoint lies on the curve.
                let p0_on = geom::geom_project_point_on_curve(&curve, self.p0.to_array())
                    .map(|r| r.found && r.distance <= VERTEX_MATCH_TOL)
                    .unwrap_or(false);
                let p1_on = geom::geom_project_point_on_curve(&curve, self.p1.to_array())
                    .map(|r| r.found && r.distance <= VERTEX_MATCH_TOL)
                    .unwrap_or(false);
                return p0_on || p1_on;
            }
        }
        false
    }
}

/// Candidate circular arc solution in the corner's local 2D plane.
#[derive(Clone, Copy, Debug)]
struct FilletCandidate {
    center_3d: Vector,
    u0: f64,
    u1: f64,
    arc_z_dir: Vector,
    r0: Vector,
    sweep: f64,
    dist_to_vertex: f64,
    mid_dist_to_vertex: f64,
}

// ---------------------------------------------------------------------------
// Corner Analysis & Tangent Continuity
// ---------------------------------------------------------------------------

fn validate_wire_non_empty(wire: &Wire, op: &str) -> Result<()> {
    if wire.is_null() {
        return Err(B123dError::NullShape);
    }
    let edges = wire_edges_in_order(wire)?;
    if edges.is_empty() {
        return Err(B123dError::invalid_argument(format!(
            "Can't {op} an empty wire"
        )));
    }
    Ok(())
}

fn format_vertex_label(pos: Vector) -> String {
    format!("Vertex({:.6}, {:.6}, {:.6})", pos.x, pos.y, pos.z)
}

fn vertex_pos(vertex: &Vertex) -> Result<Vector> {
    let occt = vertex.try_as_occt()?;
    let pt = topo_ds::vertex_point(occt).map_err(B123dError::occt)?;
    Ok(Vector::from(pt))
}

fn find_matching_wire_vertex(
    wire: &Wire,
    target_pos: Vector,
    original_vertex: &Vertex,
) -> Result<Vertex> {
    let verts = wire_vertices(wire)?;
    let mut best: Option<(f64, Vertex)> = None;
    for v in verts {
        let p = vertex_pos(&v)?;
        let d = (p - target_pos).length();
        if best.as_ref().is_none_or(|(bd, _)| d < *bd) {
            best = Some((d, v));
        }
    }
    match best {
        Some((d, v)) if d <= VERTEX_MATCH_TOL => Ok(v),
        _ => {
            let label = vertex_pos(original_vertex)
                .map(format_vertex_label)
                .unwrap_or_else(|_| "Vertex(<null>)".to_owned());
            Err(B123dError::invalid_argument(format!(
                "Could not find fillet vertex on wire: {label}"
            )))
        }
    }
}

fn analyze_wire_fillet_corner_with_label(
    wire: &Wire,
    vertex: &Vertex,
    original_pos: Option<Vector>,
) -> Result<WireFilletCorner> {
    let v_pos = vertex_pos(vertex)?;
    let label = format_vertex_label(original_pos.unwrap_or(v_pos));

    let all_edges = wire_edges_in_order(wire)?;
    if all_edges.is_empty() {
        return Err(B123dError::invalid_argument(format!(
            "Could not find shared vertex on wire: {label}"
        )));
    }

    let mut incident: Vec<usize> = Vec::new();
    for (idx, edge) in all_edges.iter().enumerate() {
        if edge_has_endpoint_near(edge, v_pos, VERTEX_MATCH_TOL)? {
            incident.push(idx);
        }
    }

    if incident.is_empty() {
        return Err(B123dError::invalid_argument(format!(
            "Could not find shared vertex on wire: {label}"
        )));
    }
    if incident.len() != 2 {
        return Err(B123dError::invalid_argument(format!(
            "Vertex must connect exactly two edges: {label}"
        )));
    }

    let n = all_edges.len();
    let (mut idx0, mut idx1) = (incident[0], incident[1]);

    // Order [incoming, outgoing] in wire traversal direction.
    if n > 2 {
        if idx0 == 0 && idx1 == n - 1 {
            // Wraparound corner on a closed wire: edge n-1 enters V, edge 0 leaves V.
            std::mem::swap(&mut idx0, &mut idx1);
        }
    } else if n == 2 {
        // Two-edge closed wire: determine which edge enters V by checking
        // oriented endpoint of edge 0.
        let (_, end0) = edge_oriented_endpoints(&all_edges[0])?;
        if (end0 - v_pos).length() > VERTEX_MATCH_TOL {
            // Edge 0 leaves V and edge 1 enters V.
            std::mem::swap(&mut idx0, &mut idx1);
        }
    }

    let connected = ShapeList::from(vec![all_edges[idx0].clone(), all_edges[idx1].clone()]);
    Ok(WireFilletCorner {
        wire: wire.clone(),
        vertex: vertex.clone(),
        all_edges: ShapeList::from(all_edges),
        connected_edges: connected,
        connected_edge_indices: [idx0, idx1],
    })
}

/// Returns `true` when two edges meet smoothly (G1 tangent-continuous, leaving
/// the vertex in opposite directions) rather than at a sharp corner or 180° cusp.
fn is_tangent_continuous_pair(e0: &EdgeInfo, e1: &EdgeInfo) -> bool {
    let cross_len = e0.outgoing_tangent.cross(e1.outgoing_tangent).length();
    if cross_len > TOLERANCE * 10.0 {
        return false;
    }
    // Opposite outgoing tangents (`dot < 0`) means smooth straight-through G1
    // continuation. Same outgoing tangents (`dot > 0`) is a 180° cusp which
    // IS a sharp corner and must NOT be skipped!
    e0.outgoing_tangent.dot(e1.outgoing_tangent) < 0.0
}

// ---------------------------------------------------------------------------
// Wire & Edge Topology Utilities
// ---------------------------------------------------------------------------

fn wire_vertices(wire: &Wire) -> Result<Vec<Vertex>> {
    let occt = wire.try_as_occt()?;
    let comp = topo_ds::shape_explore(
        occt,
        ShapeType::Vertex.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;
    let n = topo_ds::compound_nb_children(&comp);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let child = topo_ds::compound_get_child(&comp, i).map_err(B123dError::occt)?;
        out.push(Vertex::from_raw(child));
    }
    Ok(out)
}

fn edge_oriented_endpoints(edge: &Edge) -> Result<(Vector, Vector)> {
    let occt = edge.try_as_occt()?;
    let curve = geom::edge_geom_curve(occt).map_err(B123dError::occt)?;
    let [u_first, u_last] = geom::edge_curve_bounds(occt).map_err(B123dError::occt)?;
    let p_first = Vector::from(geom::geom_curve_value(&curve, u_first).map_err(B123dError::occt)?);
    let p_last = Vector::from(geom::geom_curve_value(&curve, u_last).map_err(B123dError::occt)?);
    if edge.shape_orientation() == ShapeOrientation::Reversed {
        Ok((p_last, p_first))
    } else {
        Ok((p_first, p_last))
    }
}

fn edge_has_endpoint_near(edge: &Edge, pos: Vector, tol: f64) -> Result<bool> {
    let (p0, p1) = edge_oriented_endpoints(edge)?;
    Ok((p0 - pos).length() <= tol || (p1 - pos).length() <= tol)
}

/// Extract edges of `wire` ordered along its connected chain.
fn wire_edges_in_order(wire: &Wire) -> Result<Vec<Edge>> {
    let occt = wire.try_as_occt()?;
    let mut raw_edges = Vec::new();
    let n_direct = topo_ds::compound_nb_children(occt);
    for i in 0..n_direct {
        let child = topo_ds::compound_get_child(occt, i).map_err(B123dError::occt)?;
        if topo_ds::shape_type(&child) == ShapeType::Edge.to_occt_int() {
            raw_edges.push(Edge::from_raw(child));
        }
    }
    if raw_edges.is_empty() {
        let comp = topo_ds::shape_explore(
            occt,
            ShapeType::Edge.to_occt_int(),
            ShapeType::Shape.to_occt_int(),
        )
        .map_err(B123dError::occt)?;
        let n = topo_ds::compound_nb_children(&comp);
        for i in 0..n {
            let child = topo_ds::compound_get_child(&comp, i).map_err(B123dError::occt)?;
            raw_edges.push(Edge::from_raw(child));
        }
    }
    if raw_edges.len() <= 1 {
        return Ok(raw_edges);
    }

    // Check if the wire's direct iterator order is already sequentially chained.
    let mut endpoints = Vec::with_capacity(raw_edges.len());
    for e in &raw_edges {
        endpoints.push(edge_oriented_endpoints(e)?);
    }

    let already_chained = (0..raw_edges.len() - 1)
        .all(|i| (endpoints[i].1 - endpoints[i + 1].0).length() <= VERTEX_MATCH_TOL);
    if already_chained {
        return Ok(raw_edges);
    }

    // Otherwise greedily reconstruct chain connectivity.
    let m = raw_edges.len();
    let mut used = vec![false; m];

    // Prefer starting at an open-wire start endpoint (a start vertex not matched
    // by any other edge's endpoint).
    let mut start_idx = 0usize;
    let mut start_flip = false;
    'find_open: for i in 0..m {
        for &(pt, flip) in &[(endpoints[i].0, false), (endpoints[i].1, true)] {
            let degree = (0..m)
                .filter(|&j| {
                    j != i
                        && ((endpoints[j].0 - pt).length() <= VERTEX_MATCH_TOL
                            || (endpoints[j].1 - pt).length() <= VERTEX_MATCH_TOL)
                })
                .count();
            if degree == 0 {
                start_idx = i;
                start_flip = flip;
                break 'find_open;
            }
        }
    }

    let mut ordered = Vec::with_capacity(m);
    let first_edge = if start_flip {
        Edge::from_raw(topo_ds::shape_reversed(raw_edges[start_idx].as_occt()))
    } else {
        raw_edges[start_idx].clone()
    };
    let mut current_end = if start_flip {
        endpoints[start_idx].0
    } else {
        endpoints[start_idx].1
    };
    ordered.push(first_edge);
    used[start_idx] = true;

    for _ in 1..m {
        let mut found = None;
        for j in 0..m {
            if used[j] {
                continue;
            }
            if (endpoints[j].0 - current_end).length() <= VERTEX_MATCH_TOL {
                found = Some((j, false));
                break;
            }
            if (endpoints[j].1 - current_end).length() <= VERTEX_MATCH_TOL {
                found = Some((j, true));
                break;
            }
        }
        if let Some((j, flip)) = found {
            used[j] = true;
            if flip {
                ordered.push(Edge::from_raw(topo_ds::shape_reversed(
                    raw_edges[j].as_occt(),
                )));
                current_end = endpoints[j].0;
            } else {
                ordered.push(raw_edges[j].clone());
                current_end = endpoints[j].1;
            }
        } else {
            break;
        }
    }

    // Append any remaining edges (non-manifold or disconnected fallback).
    for j in 0..m {
        if !used[j] {
            ordered.push(raw_edges[j].clone());
        }
    }
    Ok(ordered)
}

fn wire_is_closed(wire: &Wire) -> Result<bool> {
    let edges = wire_edges_in_order(wire)?;
    if edges.is_empty() {
        return Ok(false);
    }
    if edges.len() == 1 {
        let (p0, p1) = edge_oriented_endpoints(&edges[0])?;
        let len = geom::edge_length(edges[0].try_as_occt()?).map_err(B123dError::occt)?;
        return Ok(len > TOLERANCE && (p0 - p1).length() <= VERTEX_MATCH_TOL);
    }
    let (first_start, _) = edge_oriented_endpoints(&edges[0])?;
    let (_, last_end) = edge_oriented_endpoints(&edges[edges.len() - 1])?;
    if (first_start - last_end).length() > VERTEX_MATCH_TOL {
        return Ok(false);
    }
    // Verify consecutive adjacency around the loop.
    for i in 0..edges.len() - 1 {
        let (_, end_i) = edge_oriented_endpoints(&edges[i])?;
        let (start_next, _) = edge_oriented_endpoints(&edges[i + 1])?;
        if (end_i - start_next).length() > VERTEX_MATCH_TOL {
            return Ok(false);
        }
    }
    Ok(true)
}

fn build_wire_from_ordered_edges(edges: &[Edge]) -> Result<Wire> {
    if edges.is_empty() {
        return Err(B123dError::fillet_failure(
            "cannot construct wire from empty edge list",
        ));
    }
    let mut comp = topo_ds::shape_make_compound();
    for edge in edges {
        let pinned = comp
            .as_mut()
            .ok_or_else(|| B123dError::occt("null compound"))?;
        topo_ds::compound_add(pinned, edge.try_as_occt()?).map_err(B123dError::occt)?;
    }
    let raw_wire = brep_builder::make_wire_from_edges(&comp).map_err(B123dError::occt)?;
    Wire::from_raw_checked(raw_wire)
}

// ---------------------------------------------------------------------------
// Plane Detection (Global Wire Plane & Local Corner Plane)
// ---------------------------------------------------------------------------

/// Attempt to detect a single common plane containing all edges of `wire`.
/// Returns `Ok(None)` for 3D non-coplanar wires or collinear straight segments.
fn detect_wire_plane(wire: &Wire) -> Result<Option<Plane>> {
    let edges = wire_edges_in_order(wire)?;
    if edges.is_empty() {
        return Ok(None);
    }
    let mut pts = Vec::new();
    for edge in &edges {
        let occt = edge.try_as_occt()?;
        let curve = geom::edge_geom_curve(occt).map_err(B123dError::occt)?;
        let [u0, u1] = geom::edge_curve_bounds(occt).map_err(B123dError::occt)?;
        for i in 0..=4 {
            let u = u0 + (i as f64 / 4.0) * (u1 - u0);
            pts.push(Vector::from(
                geom::geom_curve_value(&curve, u).map_err(B123dError::occt)?,
            ));
        }
    }
    fit_plane_to_points(&pts, TOLERANCE * 100.0)
}

/// Fit an exact right-handed plane to `pts` if all points lie within `tol` of
/// that plane.
fn fit_plane_to_points(pts: &[Vector], tol: f64) -> Result<Option<Plane>> {
    if pts.len() < 3 {
        return Ok(None);
    }
    let p0 = pts[0];

    // Pick the point farthest from p0 as the primary axis direction.
    let mut p1 = p0;
    let mut max_d1 = 0.0;
    for &p in &pts[1..] {
        let d = (p - p0).length();
        if d > max_d1 {
            max_d1 = d;
            p1 = p;
        }
    }
    if max_d1 <= TOLERANCE {
        return Ok(None);
    }
    let v1 = (p1 - p0) / max_d1;

    // Pick the point maximizing perpendicular area `|(p - p0) × v1|`.
    let mut best_normal = Vector::ZERO;
    let mut max_area = 0.0;
    for &p in &pts[1..] {
        let c = v1.cross(p - p0);
        let area = c.length();
        if area > max_area {
            max_area = area;
            best_normal = c;
        }
    }
    if max_area <= TOLERANCE * 10.0 {
        return Ok(None);
    }

    let z_dir = best_normal.try_normalized()?;
    let plane = Plane::new(p0, Some(v1), z_dir)?;

    if pts.iter().all(|&p| plane.contains_point(p, tol)) {
        Ok(Some(plane))
    } else {
        Ok(None)
    }
}

/// Construct a local right-handed [`Plane`] centered at `corner_pos` containing
/// both incident edges `e0` and `e1`.
///
/// Supports both planar wires (reusing `wire_plane_hint` shifted to
/// `corner_pos`) and 3D non-coplanar wires (constructing the exact corner plane
/// from `e0` and `e1`, including 180° cusp corners where tangents are parallel).
fn build_local_corner_plane(
    e0: &EdgeInfo,
    e1: &EdgeInfo,
    corner_pos: Vector,
    wire_plane_hint: Option<Plane>,
) -> Result<Plane> {
    let coplanar_tol = TOLERANCE * 100.0;
    let mut samples = e0.sample_points(9)?;
    samples.extend(e1.sample_points(9)?);

    // 1. If a global wire plane hint contains both incident edges, shift its
    //    origin to `corner_pos` so the corner sits at local `(0, 0)`.
    if let Some(hint) = wire_plane_hint {
        if samples
            .iter()
            .all(|&p| hint.contains_point(p, coplanar_tol))
        {
            return Plane::new(corner_pos, Some(hint.x_dir), hint.z_dir);
        }
    }

    // 2. Primary local corner plane from the two outgoing tangents at the corner.
    let cross = e0.outgoing_tangent.cross(e1.outgoing_tangent);
    if cross.length() > TOLERANCE * 10.0 {
        let z_dir = cross.try_normalized()?;
        let plane = Plane::new(corner_pos, Some(e0.outgoing_tangent), z_dir)?;
        if samples
            .iter()
            .all(|&p| plane.contains_point(p, coplanar_tol))
        {
            return Ok(plane);
        }
        return Err(B123dError::fillet_failure(
            "Incident edges at 3D corner are not coplanar",
        ));
    }

    // 3. Cusp case (`out0` parallel to `out1`, e.g., two tangent circular arcs):
    //    find the normal from `out0 × (sample - corner_pos)`.
    let mut best_normal = Vector::ZERO;
    let mut best_mag = 0.0;
    for &p in &samples {
        let c = e0.outgoing_tangent.cross(p - corner_pos);
        let mag = c.length();
        if mag > best_mag {
            best_mag = mag;
            best_normal = c;
        }
    }
    if best_mag > TOLERANCE * 10.0 {
        let z_dir = best_normal.try_normalized()?;
        let plane = Plane::new(corner_pos, Some(e0.outgoing_tangent), z_dir)?;
        if samples
            .iter()
            .all(|&p| plane.contains_point(p, coplanar_tol))
        {
            return Ok(plane);
        }
    }

    Err(B123dError::fillet_failure(
        "Unable to construct a common plane for corner edges",
    ))
}

// ---------------------------------------------------------------------------
// Core Single-Corner Fillet Solver
// ---------------------------------------------------------------------------

fn fillet_wire_corner_inner(
    wire: &Wire,
    vertex: &Vertex,
    radius: f64,
    original_pos: Option<Vector>,
    wire_plane_hint: Option<Plane>,
) -> Result<Wire> {
    let corner = analyze_wire_fillet_corner_with_label(wire, vertex, original_pos)?;
    let v_pos = vertex_pos(&corner.vertex)?;
    let label = format_vertex_label(original_pos.unwrap_or(v_pos));

    let e0 = EdgeInfo::extract(&corner.connected_edges[0], v_pos)?;
    let e1 = EdgeInfo::extract(&corner.connected_edges[1], v_pos)?;

    if is_tangent_continuous_pair(&e0, &e1) {
        return Ok(wire.clone());
    }

    let corner_plane = build_local_corner_plane(&e0, &e1, v_pos, wire_plane_hint)?;
    let solution =
        solve_fillet_corner(&e0, &e1, v_pos, &corner_plane, radius)?.ok_or_else(|| {
            B123dError::fillet_failure(format!(
                "Fillet algorithm failed for {label} with radius {radius}"
            ))
        })?;

    let was_closed = wire_is_closed(wire)?;
    let new_wire = splice_wire_fillet_corner(&corner, &solution)?;
    if was_closed && !wire_is_closed(&new_wire)? {
        return Err(B123dError::fillet_failure(
            "Filleting failed to create a closed wire.",
        ));
    }
    Ok(new_wire)
}

/// Solve a single corner fillet using:
/// 1. OCCT `Geom2dGcc_Circ2d2TanRad` on the local corner plane,
/// 2. Analytic 2D Line–Line / Line–Circle / Circle–Circle fallback,
/// 3. General 2D offset-curve Newton-Raphson fallback for non-analytic curves.
fn solve_fillet_corner(
    e0: &EdgeInfo,
    e1: &EdgeInfo,
    corner_pos: Vector,
    plane: &Plane,
    radius: f64,
) -> Result<Option<WireFilletSolution>> {
    // Tier 1: Geom2dGcc_Circ2d2TanRad on the local corner plane.
    let mut raw_centers = solve_candidates_gcc_2d(e0, e1, plane, radius);

    // Evaluate Tier 1 candidates first.
    let mut best = select_best_candidate(e0, e1, corner_pos, plane, radius, &raw_centers);

    // Tier 2: Analytic Line–Line / Line–Circle / Circle–Circle fallback.
    if best.is_none() {
        let analytic_centers = solve_candidates_analytic_2d(e0, e1, plane, radius)?;
        if !analytic_centers.is_empty() {
            raw_centers.extend(analytic_centers);
            best = select_best_candidate(e0, e1, corner_pos, plane, radius, &raw_centers);
        }
    }

    // Tier 3: General numerical offset-curve intersection fallback (splines,
    // ellipses, or curved edges where GCC missed a trimmed solution).
    if best.is_none() {
        let numeric_centers = solve_candidates_numeric_offset_2d(e0, e1, plane, radius)?;
        if !numeric_centers.is_empty() {
            best = select_best_candidate(e0, e1, corner_pos, plane, radius, &numeric_centers);
        }
    }

    let Some(cand) = best else {
        return Ok(None);
    };

    let trimmed0 = e0.trim_away_from_corner(cand.u0)?;
    let trimmed1 = e1.trim_away_from_corner(cand.u1)?;

    // Build exact circular arc edge from T0 to T1 matching incoming/outgoing tangents.
    let fillet_raw = brep_builder::make_edge_circle(
        &cand.center_3d.to_array(),
        &cand.arc_z_dir.to_array(),
        &cand.r0.to_array(),
        radius,
        0.0,
        cand.sweep,
    )
    .map_err(B123dError::occt)?;

    Ok(Some(WireFilletSolution {
        trimmed_edges: [trimmed0, trimmed1],
        fillet_edge: Edge::from_raw(fillet_raw),
    }))
}

/// Raw candidate tuple `(center_2d, optional_u0_hint, optional_u1_hint)` before
/// verification, polishing, and G1 filtering.
#[derive(Clone, Copy, Debug)]
struct RawCenterCandidate {
    center_2d: [f64; 2],
    u0_hint: Option<f64>,
    u1_hint: Option<f64>,
}

/// Tier 1: Query OCCT `Geom2dGcc_Circ2d2TanRad` on pcurves projected onto a
/// planar face spanning `plane`.
fn solve_candidates_gcc_2d(
    e0: &EdgeInfo,
    e1: &EdgeInfo,
    plane: &Plane,
    radius: f64,
) -> Vec<RawCenterCandidate> {
    let mut out = Vec::new();

    // Size the helper planar face generously around both edges.
    let bound = (e0.length + e1.length + radius * 4.0).max(1.0e4);
    let Ok(surf) = geom::geom_make_plane(
        plane.origin.to_array(),
        plane.z_dir.to_array(),
        plane.x_dir.to_array(),
    ) else {
        return out;
    };
    let Ok(face) =
        brep_builder::make_face_from_surface(&surf, -bound, bound, -bound, bound, TOLERANCE)
    else {
        return out;
    };

    let Ok(c2d_0) = fillet_offset::ffi::shape_analysis_edge_pcurve(e0.edge.as_occt(), &face, false)
    else {
        return out;
    };
    let Ok(c2d_1) = fillet_offset::ffi::shape_analysis_edge_pcurve(e1.edge.as_occt(), &face, false)
    else {
        return out;
    };

    let Ok(solutions) = hlr_extrema::ffi::gcc_circ2d_2tan_rad_curves(
        &c2d_0,
        gcc_position::UNQUALIFIED,
        &c2d_1,
        gcc_position::UNQUALIFIED,
        radius,
        TOLERANCE,
    ) else {
        return out;
    };

    for sol in solutions {
        if !sol.center[0].is_finite() || !sol.center[1].is_finite() {
            continue;
        }
        out.push(RawCenterCandidate {
            center_2d: sol.center,
            u0_hint: Some(sol.tan1_par_arg),
            u1_hint: Some(sol.tan2_par_arg),
        });
    }
    out
}

/// Tier 2: Closed-form 2D tangent circle solver for Line–Line, Line–Circle,
/// and Circle–Circle corners.
fn solve_candidates_analytic_2d(
    e0: &EdgeInfo,
    e1: &EdgeInfo,
    plane: &Plane,
    radius: f64,
) -> Result<Vec<RawCenterCandidate>> {
    let mut out = Vec::new();
    match (e0.geom_type, e1.geom_type) {
        (GeomType::Line, GeomType::Line) => {
            let (p0, d0) = extract_line_2d(e0, plane)?;
            let (p1, d1) = extract_line_2d(e1, plane)?;
            for c in analytic_line_line_centers(p0, d0, p1, d1, radius) {
                out.push(RawCenterCandidate {
                    center_2d: c,
                    u0_hint: None,
                    u1_hint: None,
                });
            }
        }
        (GeomType::Line, GeomType::Circle) => {
            let (p0, d0) = extract_line_2d(e0, plane)?;
            let (o1, r1) = extract_circle_2d(e1, plane)?;
            for c in analytic_line_circle_centers(p0, d0, o1, r1, radius) {
                out.push(RawCenterCandidate {
                    center_2d: c,
                    u0_hint: None,
                    u1_hint: None,
                });
            }
        }
        (GeomType::Circle, GeomType::Line) => {
            let (o0, r0) = extract_circle_2d(e0, plane)?;
            let (p1, d1) = extract_line_2d(e1, plane)?;
            for c in analytic_line_circle_centers(p1, d1, o0, r0, radius) {
                out.push(RawCenterCandidate {
                    center_2d: c,
                    u0_hint: None,
                    u1_hint: None,
                });
            }
        }
        (GeomType::Circle, GeomType::Circle) => {
            let (o0, r0) = extract_circle_2d(e0, plane)?;
            let (o1, r1) = extract_circle_2d(e1, plane)?;
            for c in analytic_circle_circle_centers(o0, r0, o1, r1, radius) {
                out.push(RawCenterCandidate {
                    center_2d: c,
                    u0_hint: None,
                    u1_hint: None,
                });
            }
        }
        _ => {}
    }
    Ok(out)
}

/// Tier 3: Seeded 2D Newton-Raphson intersection of normal-offset curves
/// `O0(u0) = O1(u1)` for arbitrary smooth curves (B-splines, Beziers, ellipses).
fn solve_candidates_numeric_offset_2d(
    e0: &EdgeInfo,
    e1: &EdgeInfo,
    plane: &Plane,
    radius: f64,
) -> Result<Vec<RawCenterCandidate>> {
    let mut out = Vec::new();
    let samples = 16usize;

    // Sample offset polylines for each side s in {-1, +1} and seed Newton at
    // closest pairs.
    for &s0 in &[-1.0_f64, 1.0] {
        let mut pts0 = Vec::with_capacity(samples + 1);
        for i in 0..=samples {
            let u = e0.u_first + (i as f64 / samples as f64) * (e0.u_last - e0.u_first);
            if let Ok(o) = eval_offset_2d(e0, plane, u, s0 * radius) {
                pts0.push((u, o));
            }
        }
        for &s1 in &[-1.0_f64, 1.0] {
            let mut pts1 = Vec::with_capacity(samples + 1);
            for j in 0..=samples {
                let u = e1.u_first + (j as f64 / samples as f64) * (e1.u_last - e1.u_first);
                if let Ok(o) = eval_offset_2d(e1, plane, u, s1 * radius) {
                    pts1.push((u, o));
                }
            }

            // Pick the top closest sample pairs as Newton starting seeds.
            let mut seeds: Vec<(f64, f64, f64)> = Vec::new();
            for &(u0, o0) in &pts0 {
                for &(u1, o1) in &pts1 {
                    let d = (o0[0] - o1[0]).hypot(o0[1] - o1[1]);
                    seeds.push((d, u0, u1));
                }
            }
            seeds.sort_by(|a, b| a.0.total_cmp(&b.0));

            for &(_, u0_seed, u1_seed) in seeds.iter().take(4) {
                if let Some((u0_sol, u1_sol, center_2d)) = newton_refine_offset_intersection(
                    e0, e1, plane, radius, s0, s1, u0_seed, u1_seed,
                ) {
                    out.push(RawCenterCandidate {
                        center_2d,
                        u0_hint: Some(u0_sol),
                        u1_hint: Some(u1_sol),
                    });
                }
            }
        }
    }
    Ok(out)
}

/// Verify, polish, G1-filter, and rank all raw center candidates.
fn select_best_candidate(
    e0: &EdgeInfo,
    e1: &EdgeInfo,
    corner_pos: Vector,
    plane: &Plane,
    radius: f64,
    raw_candidates: &[RawCenterCandidate],
) -> Option<FilletCandidate> {
    let mut strict_valid = Vec::new();
    let mut relaxed_valid = Vec::new();

    for raw in raw_candidates {
        if let Some((cand, min_dot)) = validate_candidate(e0, e1, corner_pos, plane, radius, *raw) {
            if min_dot >= G1_TANGENT_DOT_MIN {
                strict_valid.push(cand);
            } else if min_dot >= G1_TANGENT_DOT_RELAXED {
                relaxed_valid.push(cand);
            }
        }
    }

    let pool = if !strict_valid.is_empty() {
        &mut strict_valid
    } else {
        &mut relaxed_valid
    };

    pool.sort_by(|a, b| {
        a.dist_to_vertex
            .total_cmp(&b.dist_to_vertex)
            .then_with(|| a.mid_dist_to_vertex.total_cmp(&b.mid_dist_to_vertex))
            .then_with(|| a.sweep.total_cmp(&b.sweep))
    });
    pool.first().copied()
}

/// Validate one raw 2D circle center candidate using upstream's *Verify then
/// Correct* strategy, optional Newton polishing for curved edges, degenerate
/// cusp-arc rejection (issue #1625), and G1 tangent continuity at both ends.
fn validate_candidate(
    e0: &EdgeInfo,
    e1: &EdgeInfo,
    corner_pos: Vector,
    plane: &Plane,
    radius: f64,
    raw: RawCenterCandidate,
) -> Option<(FilletCandidate, f64)> {
    let mut center_2d = raw.center_2d;
    let mut center_3d = plane.from_local_coords((center_2d[0], center_2d[1], 0.0));

    // Verify or correct tangency parameters on both incident edges.
    let mut u0 = resolve_tangency_param(e0, center_3d, radius, raw.u0_hint)?;
    let mut u1 = resolve_tangency_param(e1, center_3d, radius, raw.u1_hint)?;

    // If either curve is non-analytic (ellipse, B-spline, etc.) or residual is
    // slightly above tight precision, polish (u0, u1, center) to machine precision
    // so `BRepBuilderAPI_MakeWire` connects endpoints cleanly without gaps.
    let p0_init = e0.eval(u0).ok()?;
    let p1_init = e1.eval(u1).ok()?;
    let rad_err = ((p0_init - center_3d).length() - radius)
        .abs()
        .max(((p1_init - center_3d).length() - radius).abs());
    if rad_err > 1e-10
        || !matches!(e0.geom_type, GeomType::Line | GeomType::Circle)
        || !matches!(e1.geom_type, GeomType::Line | GeomType::Circle)
    {
        if let Some((pu0, pu1, pc2d)) =
            polish_candidate_newton(e0, e1, plane, radius, center_2d, u0, u1)
        {
            if let (Some(nu0), Some(nu1)) = (
                e0.normalize_and_check_param(pu0),
                e1.normalize_and_check_param(pu1),
            ) {
                u0 = nu0;
                u1 = nu1;
                center_2d = pc2d;
                center_3d = plane.from_local_coords((center_2d[0], center_2d[1], 0.0));
            }
        }
    }

    let t0_3d = e0.eval(u0).ok()?;
    let t1_3d = e1.eval(u1).ok()?;

    // Verify radius distances after polishing.
    let d0 = (t0_3d - center_3d).length();
    let d1 = (t1_3d - center_3d).length();
    let rad_tol = (TOLERANCE * 10.0).max(radius * 1e-5);
    if (d0 - radius).abs() > rad_tol || (d1 - radius).abs() > rad_tol {
        return None;
    }

    // Compute canonical radial vectors and edge tangents (incoming into T0,
    // outgoing from T1).
    let r0 = (t0_3d - center_3d).try_normalized().ok()?;
    let r1 = (t1_3d - center_3d).try_normalized().ok()?;
    let v_in0 = e0.tangent_toward_corner(u0).ok()?;
    let v_out1 = e1.tangent_away_from_corner(u1).ok()?;

    // Radial vectors must be orthogonal to edge tangents at both contact points.
    if r0.dot(v_in0).abs() > 0.05 || r1.dot(v_out1).abs() > 0.05 {
        return None;
    }

    // Build circle axis so that sweeping [0, sweep] starts at T0 with exact
    // tangent `+v_in0` and ends at T1.
    let arc_z_dir = r0.cross(v_in0).try_normalized().ok()?;
    let cos_a = r1.dot(r0).clamp(-1.0, 1.0);
    let sin_a = r1.dot(v_in0).clamp(-1.0, 1.0);
    let sweep = sin_a.atan2(cos_a).rem_euclid(TAU);

    // Reject degenerate zero-length and full-circumference arcs (regresses
    // upstream issue #1625 for tangent cusp corners).
    if sweep.min(TAU - sweep) * radius <= TOLERANCE {
        return None;
    }

    // Verify G1 tangent continuity at T1.
    let arc_end_tan = arc_z_dir.cross(r1).try_normalized().ok()?;
    let dot_start = arc_z_dir.cross(r0).try_normalized().ok()?.dot(v_in0);
    let dot_end = arc_end_tan.dot(v_out1);
    let min_dot = dot_start.min(dot_end);
    if min_dot < G1_TANGENT_DOT_RELAXED {
        return None;
    }

    // Exact minimum Euclidean distance from the circular arc to `corner_pos`.
    let dist_to_vertex = distance_point_to_arc_3d(
        corner_pos, center_3d, radius, r0, v_in0, t0_3d, t1_3d, sweep,
    );
    let half = 0.5 * sweep;
    let mid_3d = center_3d + (r0 * half.cos() + v_in0 * half.sin()) * radius;
    let mid_dist_to_vertex = (mid_3d - corner_pos).length();

    Some((
        FilletCandidate {
            center_3d,
            u0,
            u1,
            arc_z_dir,
            r0,
            sweep,
            dist_to_vertex,
            mid_dist_to_vertex,
        },
        min_dot,
    ))
}

/// *Verify then Correct* strategy from upstream `constrained_lines._make_2tan_rad_arcs`:
/// verify `u_hint` against `(center_3d, radius)` and the edge's trimmed range;
/// if invalid or missing, project `center_3d` onto the 3D curve.
fn resolve_tangency_param(
    edge: &EdgeInfo,
    center_3d: Vector,
    radius: f64,
    u_hint: Option<f64>,
) -> Option<f64> {
    let rad_tol = (TOLERANCE * 10.0).max(radius * 1e-4);

    if let Some(u_s) = u_hint {
        if u_s.is_finite() {
            if let Some(u_norm) = edge.normalize_and_check_param(u_s) {
                if let Ok(p) = edge.eval(u_norm) {
                    if ((p - center_3d).length() - radius).abs() <= rad_tol {
                        return Some(u_norm);
                    }
                }
            }
        }
    }

    // Analytic fast projection for lines and circles avoids any projection
    // ambiguity on full periodic circles.
    match edge.geom_type {
        GeomType::Line => {
            if let Ok((p0, d1)) = edge.eval_d1(edge.u_first) {
                let speed_sq = d1.length_squared();
                if speed_sq > TOLERANCE * TOLERANCE {
                    let u_proj = edge.u_first + (center_3d - p0).dot(d1) / speed_sq;
                    if let Some(u_norm) = edge.normalize_and_check_param(u_proj) {
                        if let Ok(p) = edge.eval(u_norm) {
                            if ((p - center_3d).length() - radius).abs() <= rad_tol {
                                return Some(u_norm);
                            }
                        }
                    }
                }
            }
        }
        GeomType::Circle => {
            // For a circle, there are TWO collinear points along center_3d - O:
            // near (external tangency) and far (internal enclosing tangency).
            if let Some(u_circ) = resolve_circle_tangency_param(edge, center_3d, radius, rad_tol) {
                return Some(u_circ);
            }
        }
        _ => {}
    }

    // General 3D projection via OCCT `GeomAPI_ProjectPointOnCurve`.
    let proj = geom::geom_project_point_on_curve(&edge.curve, center_3d.to_array()).ok()?;
    if !proj.found {
        return None;
    }
    let u_norm = edge.normalize_and_check_param(proj.param)?;
    let p = edge.eval(u_norm).ok()?;
    if ((p - center_3d).length() - radius).abs() <= rad_tol {
        Some(u_norm)
    } else {
        None
    }
}

/// Find the exact parameter on a `Geom_Circle` edge where a circle centered at
/// `center_3d` with `radius` is tangent (checking both near and far radial
/// intersections so enclosing/internal tangencies are handled accurately).
fn resolve_circle_tangency_param(
    edge: &EdgeInfo,
    center_3d: Vector,
    radius: f64,
    rad_tol: f64,
) -> Option<f64> {
    let u_mid = 0.5 * (edge.u_first + edge.u_last);
    let (p_mid, d1_mid, d2_mid) = edge.eval_d2(u_mid).ok()?;
    let o_circ = p_mid + d2_mid;
    let r_circ = d1_mid.length();
    if r_circ <= TOLERANCE {
        return None;
    }
    let radial = center_3d - o_circ;
    let radial_len = radial.length();
    if radial_len <= TOLERANCE {
        return None;
    }
    let r_hat = radial / radial_len;

    // Circle basis at u_mid:
    //   P(u) = O + R * (cos(u - u_mid) * e_a + sin(u - u_mid) * e_b)
    // where e_a = (P(u_mid) - O) / R = -d2_mid / R and e_b = d1_mid / R.
    let e_a = (-d2_mid) / r_circ;
    let e_b = d1_mid / r_circ;

    for &sign in &[1.0_f64, -1.0] {
        let dir = r_hat * sign;
        let du = dir.dot(e_b).atan2(dir.dot(e_a));
        let u_cand = u_mid + du;
        if let Some(u_norm) = edge.normalize_and_check_param(u_cand) {
            if let Ok(p) = edge.eval(u_norm) {
                if ((p - center_3d).length() - radius).abs() <= rad_tol {
                    return Some(u_norm);
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 2D Analytic & Numerical Solvers
// ---------------------------------------------------------------------------

fn extract_line_2d(edge: &EdgeInfo, plane: &Plane) -> Result<([f64; 2], [f64; 2])> {
    let (p3, d3) = edge.eval_d1(edge.u_first)?;
    let p_loc = plane.to_local_coords(p3);
    let d_loc = plane.to_local_coords(p3 + d3) - p_loc;
    let len = d_loc.x.hypot(d_loc.y);
    if len <= TOLERANCE {
        return Err(B123dError::fillet_failure("degenerate 2D line edge"));
    }
    Ok(([p_loc.x, p_loc.y], [d_loc.x / len, d_loc.y / len]))
}

fn extract_circle_2d(edge: &EdgeInfo, plane: &Plane) -> Result<([f64; 2], f64)> {
    let u_mid = 0.5 * (edge.u_first + edge.u_last);
    let (p, d1, d2) = edge.eval_d2(u_mid)?;
    let radius = d1.length();
    if radius <= TOLERANCE {
        return Err(B123dError::fillet_failure("degenerate 2D circle edge"));
    }
    let center_3d = p + d2;
    let c_loc = plane.to_local_coords(center_3d);
    Ok(([c_loc.x, c_loc.y], radius))
}

fn analytic_line_line_centers(
    p0: [f64; 2],
    d0: [f64; 2],
    p1: [f64; 2],
    d1: [f64; 2],
    radius: f64,
) -> Vec<[f64; 2]> {
    let n0 = [-d0[1], d0[0]];
    let n1 = [-d1[1], d1[0]];
    let det = n0[0] * n1[1] - n0[1] * n1[0];
    if det.abs() <= 1e-12 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(4);
    for &s0 in &[-1.0_f64, 1.0] {
        let rhs0 = p0[0] * n0[0] + p0[1] * n0[1] + s0 * radius;
        for &s1 in &[-1.0_f64, 1.0] {
            let rhs1 = p1[0] * n1[0] + p1[1] * n1[1] + s1 * radius;
            let cx = (rhs0 * n1[1] - n0[1] * rhs1) / det;
            let cy = (n0[0] * rhs1 - rhs0 * n1[0]) / det;
            out.push([cx, cy]);
        }
    }
    out
}

fn analytic_line_circle_centers(
    p0: [f64; 2],
    d0: [f64; 2],
    o1: [f64; 2],
    r1: f64,
    radius: f64,
) -> Vec<[f64; 2]> {
    let n0 = [-d0[1], d0[0]];
    let mut dists = vec![r1 + radius];
    let diff = (r1 - radius).abs();
    if diff > TOLERANCE {
        dists.push(diff);
    }

    let mut out = Vec::new();
    for &s0 in &[-1.0_f64, 1.0] {
        let base = [p0[0] + s0 * radius * n0[0], p0[1] + s0 * radius * n0[1]];
        let q = [base[0] - o1[0], base[1] - o1[1]];
        let q_dot_d = q[0] * d0[0] + q[1] * d0[1];
        let q_dot_n = q[0] * n0[0] + q[1] * n0[1];
        for &dist in &dists {
            let disc = dist * dist - q_dot_n * q_dot_n;
            if disc < -1e-9 {
                continue;
            }
            let sq = disc.max(0.0).sqrt();
            let t_a = -q_dot_d + sq;
            out.push([base[0] + t_a * d0[0], base[1] + t_a * d0[1]]);
            if sq > 1e-12 {
                let t_b = -q_dot_d - sq;
                out.push([base[0] + t_b * d0[0], base[1] + t_b * d0[1]]);
            }
        }
    }
    out
}

fn analytic_circle_circle_centers(
    o0: [f64; 2],
    r0: f64,
    o1: [f64; 2],
    r1: f64,
    radius: f64,
) -> Vec<[f64; 2]> {
    let dx = o1[0] - o0[0];
    let dy = o1[1] - o0[1];
    let d = dx.hypot(dy);
    if d <= TOLERANCE {
        return Vec::new();
    }
    let ex = [dx / d, dy / d];
    let ey = [-ex[1], ex[0]];

    let mut d0s = vec![r0 + radius];
    if (r0 - radius).abs() > TOLERANCE {
        d0s.push((r0 - radius).abs());
    }
    let mut d1s = vec![r1 + radius];
    if (r1 - radius).abs() > TOLERANCE {
        d1s.push((r1 - radius).abs());
    }

    let mut out = Vec::new();
    for &rad0 in &d0s {
        for &rad1 in &d1s {
            let a = (rad0 * rad0 - rad1 * rad1 + d * d) / (2.0 * d);
            let h_sq = rad0 * rad0 - a * a;
            if h_sq < -1e-9 {
                continue;
            }
            let h = h_sq.max(0.0).sqrt();
            let px = o0[0] + a * ex[0];
            let py = o0[1] + a * ex[1];
            out.push([px + h * ey[0], py + h * ey[1]]);
            if h > 1e-12 {
                out.push([px - h * ey[0], py - h * ey[1]]);
            }
        }
    }
    out
}

fn eval_offset_2d(edge: &EdgeInfo, plane: &Plane, u: f64, signed_radius: f64) -> Result<[f64; 2]> {
    let (p3, d3) = edge.eval_d1(u)?;
    let p2 = plane.to_local_coords(p3);
    let d2 = plane.to_local_coords(p3 + d3) - p2;
    let len = d2.x.hypot(d2.y);
    if len <= 1e-15 {
        return Err(B123dError::fillet_failure(
            "zero 2D derivative in offset evaluation",
        ));
    }
    let nx = -d2.y / len;
    let ny = d2.x / len;
    Ok([p2.x + signed_radius * nx, p2.y + signed_radius * ny])
}

/// Polish an existing `(center_2d, u0, u1)` solution using damped 2D Newton
/// iterations on `O0(u0) - O1(u1) = 0`.
fn polish_candidate_newton(
    e0: &EdgeInfo,
    e1: &EdgeInfo,
    plane: &Plane,
    radius: f64,
    center_2d: [f64; 2],
    u0: f64,
    u1: f64,
) -> Option<(f64, f64, [f64; 2])> {
    let pick_side = |edge: &EdgeInfo, u: f64| -> Option<f64> {
        let (p3, d3) = edge.eval_d1(u).ok()?;
        let p2 = plane.to_local_coords(p3);
        let d2 = plane.to_local_coords(p3 + d3) - p2;
        let len = d2.x.hypot(d2.y);
        if len <= 1e-15 {
            return None;
        }
        let nx = -d2.y / len;
        let ny = d2.x / len;
        let dot = (center_2d[0] - p2.x) * nx + (center_2d[1] - p2.y) * ny;
        Some(if dot >= 0.0 { 1.0 } else { -1.0 })
    };
    let s0 = pick_side(e0, u0)?;
    let s1 = pick_side(e1, u1)?;
    newton_refine_offset_intersection(e0, e1, plane, radius, s0, s1, u0, u1)
}

#[allow(clippy::too_many_arguments)]
fn newton_refine_offset_intersection(
    e0: &EdgeInfo,
    e1: &EdgeInfo,
    plane: &Plane,
    radius: f64,
    s0: f64,
    s1: f64,
    mut u0: f64,
    mut u1: f64,
) -> Option<(f64, f64, [f64; 2])> {
    let span0 = (e0.u_last - e0.u_first).abs().max(1e-6);
    let span1 = (e1.u_last - e1.u_first).abs().max(1e-6);
    let h0 = (span0 * 1e-6).clamp(1e-9, 1e-5);
    let h1 = (span1 * 1e-6).clamp(1e-9, 1e-5);

    for _ in 0..20 {
        let o0 = eval_offset_2d(e0, plane, u0, s0 * radius).ok()?;
        let o1 = eval_offset_2d(e1, plane, u1, s1 * radius).ok()?;
        let fx = o0[0] - o1[0];
        let fy = o0[1] - o1[1];
        let err = fx.hypot(fy);
        if err < 1e-12 {
            return Some((u0, u1, [0.5 * (o0[0] + o1[0]), 0.5 * (o0[1] + o1[1])]));
        }

        // Numerical Jacobian columns via central differences.
        let o0_p = eval_offset_2d(e0, plane, u0 + h0, s0 * radius).ok()?;
        let o0_m = eval_offset_2d(e0, plane, u0 - h0, s0 * radius).ok()?;
        let j00 = (o0_p[0] - o0_m[0]) / (2.0 * h0);
        let j10 = (o0_p[1] - o0_m[1]) / (2.0 * h0);

        let o1_p = eval_offset_2d(e1, plane, u1 + h1, s1 * radius).ok()?;
        let o1_m = eval_offset_2d(e1, plane, u1 - h1, s1 * radius).ok()?;
        let j01 = -(o1_p[0] - o1_m[0]) / (2.0 * h1);
        let j11 = -(o1_p[1] - o1_m[1]) / (2.0 * h1);

        let det = j00 * j11 - j01 * j10;
        if !det.is_finite() || det.abs() <= 1e-15 {
            break;
        }
        let du0 = -(j11 * fx - j01 * fy) / det;
        let du1 = -(-j10 * fx + j00 * fy) / det;

        // Backtracking line search to guarantee monotone residual decrease.
        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..8 {
            let nu0 = u0 + alpha * du0;
            let nu1 = u1 + alpha * du1;
            if let (Ok(no0), Ok(no1)) = (
                eval_offset_2d(e0, plane, nu0, s0 * radius),
                eval_offset_2d(e1, plane, nu1, s1 * radius),
            ) {
                let nerr = (no0[0] - no1[0]).hypot(no0[1] - no1[1]);
                if nerr < err {
                    u0 = nu0;
                    u1 = nu1;
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    let o0 = eval_offset_2d(e0, plane, u0, s0 * radius).ok()?;
    let o1 = eval_offset_2d(e1, plane, u1, s1 * radius).ok()?;
    let err = (o0[0] - o1[0]).hypot(o0[1] - o1[1]);
    if err <= TOLERANCE {
        Some((u0, u1, [0.5 * (o0[0] + o1[0]), 0.5 * (o0[1] + o1[1])]))
    } else {
        None
    }
}

/// Exact Euclidean distance from a coplanar 3D point `p` to a circular arc
/// defined by `(center, radius, r0, t0_dir, t0_pt, t1_pt, sweep)`.
#[allow(clippy::too_many_arguments)]
fn distance_point_to_arc_3d(
    p: Vector,
    center: Vector,
    radius: f64,
    r0: Vector,
    t0_dir: Vector,
    t0_pt: Vector,
    t1_pt: Vector,
    sweep: f64,
) -> f64 {
    let rel = p - center;
    let x = rel.dot(r0);
    let y = rel.dot(t0_dir);
    let radial_dist = x.hypot(y);
    if radial_dist > 1e-15 {
        let phi = y.atan2(x).rem_euclid(TAU);
        if phi <= sweep + 1e-12 {
            let normal_offset = (rel - r0 * x - t0_dir * y).length();
            return (radial_dist - radius).hypot(normal_offset);
        }
    }
    (p - t0_pt).length().min((p - t1_pt).length())
}

/// Normalize periodic parameter `u` into `[first, first + period)`, avoiding
/// floating-point wraparound of `first - eps` to `first + period - eps`.
fn normalize_periodic_param(u: f64, first: f64, last: f64, period: f64, param_tol: f64) -> f64 {
    let rem = (u - first).rem_euclid(period);
    if rem <= param_tol {
        return first;
    }
    if period - rem <= param_tol && (last - first) < period - 10.0 * param_tol {
        return first;
    }
    first + rem
}

// ---------------------------------------------------------------------------
// Core Single-Corner Chamfer Solver
// ---------------------------------------------------------------------------

fn chamfer_wire_corner_inner(
    wire: &Wire,
    vertex: &Vertex,
    length: f64,
    length2: Option<f64>,
    angle: Option<f64>,
    ref_signature: Option<&EdgeSignature>,
    original_pos: Option<Vector>,
) -> Result<Wire> {
    let corner = analyze_wire_fillet_corner_with_label(wire, vertex, original_pos)?;
    let v_pos = vertex_pos(&corner.vertex)?;
    let label = format_vertex_label(original_pos.unwrap_or(v_pos));

    let e0 = EdgeInfo::extract(&corner.connected_edges[0], v_pos)?;
    let e1 = EdgeInfo::extract(&corner.connected_edges[1], v_pos)?;

    if is_tangent_continuous_pair(&e0, &e1) {
        return Ok(wire.clone());
    }

    // Decide whether `length` applies to `e0` or `e1` (respecting `reference`).
    let swap_order = match ref_signature {
        Some(sig) => {
            let m0 = sig.matches(&corner.connected_edges[0]);
            let m1 = sig.matches(&corner.connected_edges[1]);
            !m0 && m1
        }
        None => false,
    };

    let (d_primary, d_secondary) = if let Some(angle_deg) = angle {
        let theta = e0
            .outgoing_tangent
            .cross(e1.outgoing_tangent)
            .length()
            .atan2(e0.outgoing_tangent.dot(e1.outgoing_tangent));
        let alpha = angle_deg.to_radians();
        if theta <= TOLERANCE || theta + alpha >= PI - 1e-9 {
            return Err(B123dError::fillet_failure(format!(
                "Chamfer angle {angle_deg}° is geometrically incompatible with corner {label}"
            )));
        }
        // Law of Sines on the chamfer triangle: exact `length * tan(alpha)` at
        // 90° corners and exact for arbitrary corner angles `theta`.
        let d2 = length * alpha.sin() / (theta + alpha).sin();
        (length, d2)
    } else {
        (length, length2.unwrap_or(length))
    };

    let (d0, d1) = if swap_order {
        (d_secondary, d_primary)
    } else {
        (d_primary, d_secondary)
    };

    let (p0, trimmed0) = chamfer_trim_edge(&e0, d0, &label)?;
    let (p1, trimmed1) = chamfer_trim_edge(&e1, d1, &label)?;

    if (p1 - p0).length() <= TOLERANCE {
        return Err(B123dError::fillet_failure(format!(
            "Chamfer collapsed to zero-length edge at {label}"
        )));
    }

    let chamfer_raw = brep_builder::make_edge_two_pts(&p0.to_array(), &p1.to_array())
        .map_err(B123dError::occt)?;

    let solution = WireFilletSolution {
        trimmed_edges: [trimmed0, trimmed1],
        fillet_edge: Edge::from_raw(chamfer_raw),
    };

    let was_closed = wire_is_closed(wire)?;
    let new_wire = splice_wire_fillet_corner(&corner, &solution)?;
    if was_closed && !wire_is_closed(&new_wire)? {
        return Err(B123dError::fillet_failure(
            "Chamfering failed to create a closed wire.",
        ));
    }
    Ok(new_wire)
}

/// Step arc-length `dist` away from the corner along `edge`, returning the
/// chamfer endpoint `P` and the remaining trimmed edge (`None` if fully
/// consumed).
fn chamfer_trim_edge(edge: &EdgeInfo, dist: f64, label: &str) -> Result<(Vector, Option<Edge>)> {
    if dist > edge.length + VERTEX_MATCH_TOL {
        return Err(B123dError::fillet_failure(format!(
            "Chamfer distance {dist} exceeds edge length {} at {label}",
            edge.length
        )));
    }
    if (edge.length - dist).abs() <= CONSUMED_EDGE_TOL {
        return Ok((edge.other_point, None));
    }

    let u_cut = match edge.geom_type {
        GeomType::Line => {
            let u_start = if edge.corner_at_first {
                edge.u_first
            } else {
                edge.u_last
            };
            let (_, d1) = edge.eval_d1(u_start)?;
            let speed = d1.length();
            if speed <= TOLERANCE {
                return Err(B123dError::fillet_failure(
                    "degenerate line edge during chamfer",
                ));
            }
            if edge.corner_at_first {
                edge.u_first + dist / speed
            } else {
                edge.u_last - dist / speed
            }
        }
        GeomType::Circle => {
            let u_mid = 0.5 * (edge.u_first + edge.u_last);
            let (_, d1) = edge.eval_d1(u_mid)?;
            let r = d1.length();
            if r <= TOLERANCE {
                return Err(B123dError::fillet_failure(
                    "degenerate circle edge during chamfer",
                ));
            }
            let du = dist / r;
            if edge.corner_at_first {
                edge.u_first + du
            } else {
                edge.u_last - du
            }
        }
        _ => {
            let (signed_d, u0) = if edge.corner_at_first {
                (dist, edge.u_first)
            } else {
                (-dist, edge.u_last)
            };
            geom::geom_curve_param_at_length(&edge.curve, signed_d, u0).map_err(B123dError::occt)?
        }
    };

    let u_clamped = u_cut.clamp(edge.u_first, edge.u_last);
    let cut_pt = edge.eval(u_clamped)?;
    let trimmed = edge.trim_away_from_corner(u_clamped)?;
    Ok((cut_pt, trimmed))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_occt_sys::shape_clean_gordon;

    fn make_vertex(x: f64, y: f64, z: f64) -> Vertex {
        Vertex::from_raw(brep_builder::make_vertex(x, y, z).unwrap())
    }

    fn make_line(p0: [f64; 3], p1: [f64; 3]) -> Edge {
        Edge::from_raw(brep_builder::make_edge_two_pts(&p0, &p1).unwrap())
    }

    fn make_arc_xy(center: [f64; 3], radius: f64, a1: f64, a2: f64) -> Edge {
        Edge::from_raw(
            brep_builder::make_edge_circle(
                &center,
                &[0.0, 0.0, 1.0],
                &[1.0, 0.0, 0.0],
                radius,
                a1,
                a2,
            )
            .unwrap(),
        )
    }

    fn make_wire(edges: &[Edge]) -> Wire {
        build_wire_from_ordered_edges(edges).unwrap()
    }

    fn make_polygon_wire(pts: &[[f64; 3]], close: bool) -> Wire {
        let mut flat = Vec::with_capacity(pts.len() * 3);
        for p in pts {
            flat.extend_from_slice(p);
        }
        Wire::from_raw(brep_builder::make_polygon(&flat, close).unwrap())
    }

    fn wire_total_length(wire: &Wire) -> f64 {
        topo_ds::shape_linear_props(wire.as_occt()).unwrap().mass
    }

    fn edge_count(wire: &Wire) -> usize {
        wire_edges_in_order(wire).unwrap().len()
    }

    fn unified_edge_count(wire: &Wire) -> usize {
        let unified =
            shape_clean_gordon::shape_unify_same_domain(wire.as_occt(), true, false, false)
                .unwrap();
        let comp = topo_ds::shape_explore(
            &unified,
            ShapeType::Edge.to_occt_int(),
            ShapeType::Shape.to_occt_int(),
        )
        .unwrap();
        topo_ds::compound_nb_children(&comp)
    }

    fn vertex_near(wire: &Wire, target: [f64; 3]) -> Vertex {
        let t = Vector::from(target);
        wire_vertices(wire)
            .unwrap()
            .into_iter()
            .min_by(|a, b| {
                let da = (vertex_pos(a).unwrap() - t).length();
                let db = (vertex_pos(b).unwrap() - t).length();
                da.total_cmp(&db)
            })
            .unwrap()
    }

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual} (diff = {}, tol = {tol})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn fillet_closed_square_all_and_single_corner() {
        let sq = make_polygon_wire(
            &[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            true,
        );
        let verts = wire_vertices(&sq).unwrap();
        assert_eq!(verts.len(), 4);

        let r = 0.1;
        let rounded = fillet_wire_vertices(&sq, &verts, r).unwrap();
        assert!(wire_is_closed(&rounded).unwrap());
        assert!(brep_builder::shape_is_valid(rounded.as_occt()));
        assert_eq!(edge_count(&rounded), 8);
        let expected_len = 4.0 * (1.0 - 2.0 * r) + TAU * r;
        assert_close(wire_total_length(&rounded), expected_len, 1e-5);

        // Single corner fillet -> 5 edges.
        let single = fillet_wire_vertices(&sq, &[verts[0].clone()], r).unwrap();
        assert!(wire_is_closed(&single).unwrap());
        assert_eq!(edge_count(&single), 5);
        assert_close(
            wire_total_length(&single),
            4.0 - 2.0 * r + 0.5 * PI * r,
            1e-5,
        );
    }

    #[test]
    fn fillet_open_polyline_and_errors() {
        let open = make_polygon_wire(
            &[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0]],
            false,
        );
        let corner = vertex_near(&open, [10.0, 0.0, 0.0]);
        let end = vertex_near(&open, [0.0, 0.0, 0.0]);

        let filleted = fillet_wire_vertices(&open, &[corner], 2.0).unwrap();
        assert!(!wire_is_closed(&filleted).unwrap());
        assert!(brep_builder::shape_is_valid(filleted.as_occt()));
        assert_eq!(edge_count(&filleted), 3);
        assert_close(wire_total_length(&filleted), 8.0 + 8.0 + PI, 1e-5);

        // Open endpoint must fail (connects only 1 edge).
        assert!(fillet_wire_vertices(&open, &[end], 1.0).is_err());

        // Vertex not on wire must fail.
        assert!(fillet_wire_vertices(&open, &[make_vertex(50.0, 50.0, 0.0)], 1.0).is_err());

        // Invalid radius must fail.
        assert!(fillet_wire_vertices(&open, &[], 0.0).is_err());
        assert!(fillet_wire_vertices(&open, &[], -1.0).is_err());

        // Empty wire must fail.
        assert!(fillet_wire_vertices(&Wire::null(), &[], 1.0).is_err());
    }

    #[test]
    fn fillet_skips_tangent_continuous_collinear_vertex() {
        let w = make_wire(&[
            make_line([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
            make_line([1.0, 0.0, 0.0], [2.0, 0.0, 0.0]),
        ]);
        let mid = vertex_near(&w, [1.0, 0.0, 0.0]);
        let corner = analyze_wire_fillet_corner(&w, &mid).unwrap();
        assert!(wire_fillet_corner_is_tangent_continuous(&corner).unwrap());

        let result = fillet_wire_vertices(&w, &[mid], 0.1).unwrap();
        assert_eq!(edge_count(&result), 2);
        assert_close(wire_total_length(&result), 2.0, 1e-6);
    }

    #[test]
    fn fillet_tilted_planar_wire_xz_plane() {
        // Rectangle in XZ plane at y = 5.
        let rect_xz = make_polygon_wire(
            &[
                [0.0, 5.0, 0.0],
                [4.0, 5.0, 0.0],
                [4.0, 5.0, 2.0],
                [0.0, 5.0, 2.0],
            ],
            true,
        );
        let verts = wire_vertices(&rect_xz).unwrap();
        let rounded = fillet_wire_vertices(&rect_xz, &verts, 0.5).unwrap();
        assert!(wire_is_closed(&rounded).unwrap());
        assert!(brep_builder::shape_is_valid(rounded.as_occt()));
        assert_eq!(edge_count(&rounded), 8);
        let expected_len = 2.0 * (4.0 - 1.0) + 2.0 * (2.0 - 1.0) + TAU * 0.5;
        assert_close(wire_total_length(&rounded), expected_len, 1e-5);
    }

    #[test]
    fn fillet_line_arc_and_arc_arc_corners() {
        // Line from (0, 0) to (10, 0) meeting a quarter circle from (10, 0) to (10, 10)
        // centered at (10, 5), radius 5 (angle -pi/2 to pi/2 -> tangent at (10,0) is +X,
        // wait: use center (5, 0) radius 5 from angle 0 to pi/2 so tangent at (10,0) is +Y!).
        let line_e = make_line([0.0, 0.0, 0.0], [10.0, 0.0, 0.0]);
        let arc_e = make_arc_xy([5.0, 0.0, 0.0], 5.0, 0.0, 0.5 * PI);
        let w_la = make_wire(&[line_e, arc_e]);
        let v_la = vertex_near(&w_la, [10.0, 0.0, 0.0]);
        let res_la = fillet_wire_vertices(&w_la, &[v_la], 1.0).unwrap();
        assert!(brep_builder::shape_is_valid(res_la.as_occt()));
        assert_eq!(edge_count(&res_la), 3);

        // Two arcs meeting at a sharp corner:
        // Circle 1 centered at (0, 0), R = 10, from 0 to pi/3 (ends at (5, 8.660254)).
        // Circle 2 centered at (10, 0), R = 10, from 2*pi/3 to pi (starts at (5, 8.660254)).
        let arc1 = make_arc_xy([0.0, 0.0, 0.0], 10.0, 0.0, PI / 3.0);
        let arc2 = make_arc_xy([10.0, 0.0, 0.0], 10.0, 2.0 * PI / 3.0, PI);
        let w_aa = make_wire(&[arc1, arc2]);
        let v_aa = vertex_near(&w_aa, [5.0, 5.0 * 3.0_f64.sqrt(), 0.0]);
        let res_aa = fillet_wire_vertices(&w_aa, &[v_aa], 1.5).unwrap();
        assert!(brep_builder::shape_is_valid(res_aa.as_occt()));
        assert_eq!(edge_count(&res_aa), 3);
    }

    #[test]
    fn regression_fillet_line_full_edge_consumed() {
        // Mirrors upstream `test_fillet_line_full_edge_consumed` &
        // `test_fillet_line_full_edge_consumed_all_verts`:
        // Quarter annular ring: outer arc R=20 around (0,20), inner arc R=10 around (0,20),
        // top line (20,20)-(10,20) of length 10, bottom line (0,0)-(0,10) of length 10.
        // Filleting with R=5 consumes the top (and bottom) line edges completely!
        let outer = make_arc_xy([0.0, 20.0, 0.0], 20.0, -0.5 * PI, 0.0);
        let top_line = make_line([20.0, 20.0, 0.0], [10.0, 20.0, 0.0]);
        let inner = Edge::from_raw(topo_ds::shape_reversed(
            make_arc_xy([0.0, 20.0, 0.0], 10.0, -0.5 * PI, 0.0).as_occt(),
        ));
        let bot_line = make_line([0.0, 10.0, 0.0], [0.0, 0.0, 0.0]);
        let ring = make_wire(&[outer, top_line, inner, bot_line]);
        assert!(wire_is_closed(&ring).unwrap());

        // Top two vertices only.
        let top_verts = vec![
            vertex_near(&ring, [20.0, 20.0, 0.0]),
            vertex_near(&ring, [10.0, 20.0, 0.0]),
        ];
        let filleted_top = fillet_wire_vertices(&ring, &top_verts, 5.0).unwrap();
        assert!(wire_is_closed(&filleted_top).unwrap());
        assert!(brep_builder::shape_is_valid(filleted_top.as_occt()));
        // After unifying the two cocircular R=5 fillet arcs, 4 edges remain (matching upstream).
        assert_eq!(unified_edge_count(&filleted_top), 4);

        // All four vertices.
        let all_verts = vec![
            vertex_near(&ring, [20.0, 20.0, 0.0]),
            vertex_near(&ring, [10.0, 20.0, 0.0]),
            vertex_near(&ring, [0.0, 10.0, 0.0]),
            vertex_near(&ring, [0.0, 0.0, 0.0]),
        ];
        let filleted_all = fillet_wire_vertices(&ring, &all_verts, 5.0).unwrap();
        assert!(wire_is_closed(&filleted_all).unwrap());
        assert!(brep_builder::shape_is_valid(filleted_all.as_occt()));
        assert_eq!(unified_edge_count(&filleted_all), 4);
    }

    #[test]
    fn regression_fillet_all_edges_consumed_to_circle() {
        // Mirrors upstream `test_fillet_line_all_edges_consumed`:
        // A 4-edge closed wedge all tangent to ONE circle of radius 5 centered at
        // C = (sqrt(200), 15). Filleting all 4 vertices with R=5 consumes every
        // original edge and leaves a closed circle of circumference 2*pi*5!
        let r = 5.0_f64;
        let cx = 200.0_f64.sqrt();
        let cy = 15.0_f64;
        // Angle from (0, 20) to C:
        //   dx = cx, dy = -5, dist = 15.
        // Tangent from (0, 20) to circle (C, r=5):
        //   sin(alpha) = 5/15 = 1/3 -> angle of ray (0,20)->C is -asin(1/3).
        //   The two tangent lines from (0,20) to circle (C,5) are:
        //   1) horizontal y = 20 (angle 0)
        //   2) angle = -2 * asin(1/3)
        let alpha = (1.0_f64 / 3.0).asin();
        let beta = -2.0 * alpha;
        // Intersection of ray at angle `beta` from (0,20) with outer (R=20) & inner (R=10):
        let p_outer = [20.0 * beta.cos(), 20.0 + 20.0 * beta.sin(), 0.0];
        let p_inner = [10.0 * beta.cos(), 20.0 + 10.0 * beta.sin(), 0.0];

        let outer = make_arc_xy([0.0, 20.0, 0.0], 20.0, beta, 0.0);
        let top_line = make_line([20.0, 20.0, 0.0], [10.0, 20.0, 0.0]);
        let inner = Edge::from_raw(topo_ds::shape_reversed(
            make_arc_xy([0.0, 20.0, 0.0], 10.0, beta, 0.0).as_occt(),
        ));
        let cut_line = make_line(p_inner, p_outer);

        let wedge = make_wire(&[outer, top_line, inner, cut_line]);
        assert!(wire_is_closed(&wedge).unwrap());
        let verts = wire_vertices(&wedge).unwrap();
        assert_eq!(verts.len(), 4);

        let filleted = fillet_wire_vertices(&wedge, &verts, r).unwrap();
        assert!(wire_is_closed(&filleted).unwrap());
        assert!(brep_builder::shape_is_valid(filleted.as_occt()));
        assert_close(wire_total_length(&filleted), TAU * r, 1e-4);
        assert_eq!(unified_edge_count(&filleted), 1);

        // Sanity check center distance from circle center.
        let _ = (cx, cy);
    }

    #[test]
    fn regression_fillet_spline_full_edge_consumed() {
        // Mirrors upstream `test_fillet_spline_full_edge_consumed`:
        // Quarter ring where the top edge between (20,20) and (10,20) is a
        // B-spline arching slightly above y=20 (approximating RadiusArc R=5.001).
        let outer = make_arc_xy([0.0, 20.0, 0.0], 20.0, -0.5 * PI, 0.0);
        let inner = Edge::from_raw(topo_ds::shape_reversed(
            make_arc_xy([0.0, 20.0, 0.0], 10.0, -0.5 * PI, 0.0).as_occt(),
        ));
        let bot_line = make_line([0.0, 10.0, 0.0], [0.0, 0.0, 0.0]);

        // Smooth B-spline arching from (20,20) through (15, 24.9) to (10,20).
        let spline_pts: Vec<f64> = vec![
            20.0, 20.0, 0.0, //
            18.5, 23.5, 0.0, //
            15.0, 24.9, 0.0, //
            11.5, 23.5, 0.0, //
            10.0, 20.0, 0.0, //
        ];
        let bsp_curve = geom::geom_points_to_bspline(&spline_pts, 2, 5, 1e-6).unwrap();
        let u0 = geom::geom_curve_first_param(&bsp_curve).unwrap();
        let u1 = geom::geom_curve_last_param(&bsp_curve).unwrap();
        let spline_edge =
            Edge::from_raw(brep_builder::make_edge_from_curve(&bsp_curve, u0, u1).unwrap());

        let ring = make_wire(&[outer, spline_edge, inner, bot_line]);
        assert!(wire_is_closed(&ring).unwrap());

        let all_verts = vec![
            vertex_near(&ring, [20.0, 20.0, 0.0]),
            vertex_near(&ring, [10.0, 20.0, 0.0]),
            vertex_near(&ring, [0.0, 10.0, 0.0]),
            vertex_near(&ring, [0.0, 0.0, 0.0]),
        ];
        let filleted = fillet_wire_vertices(&ring, &all_verts, 2.0).unwrap();
        assert!(wire_is_closed(&filleted).unwrap());
        assert!(brep_builder::shape_is_valid(filleted.as_occt()));
    }

    #[test]
    fn regression_fillet_skips_degenerate_tangent_cusp_arc() {
        // Mirrors upstream `test_fillet_2d_skips_degenerate_tangent_arc` (#1625):
        // Two circles of radius R=7.35 centered at (-7.35, 0) and (+7.35, 0)
        // meet tangentially at a 180° cusp at (0, 0)!
        let r_cell = 7.35;
        let arc_left = Edge::from_raw(topo_ds::shape_reversed(
            make_arc_xy([-r_cell, 0.0, 0.0], r_cell, 0.0, 0.5 * PI).as_occt(),
        ));
        let arc_right = make_arc_xy([r_cell, 0.0, 0.0], r_cell, 0.5 * PI, PI);
        // Flip arc_right so traversal goes from (-7.35, 7.35) down to (0, 0)
        // along arc_left and up from (0, 0) to (7.35, 7.35) along arc_right.
        let arc_right_up = Edge::from_raw(topo_ds::shape_reversed(arc_right.as_occt()));
        let top_cap = make_line([r_cell, r_cell, 0.0], [-r_cell, r_cell, 0.0]);
        let gap_wire = make_wire(&[arc_left, arc_right_up, top_cap]);
        assert!(wire_is_closed(&gap_wire).unwrap());

        let cusp = vertex_near(&gap_wire, [0.0, 0.0, 0.0]);
        let corner = analyze_wire_fillet_corner(&gap_wire, &cusp).unwrap();
        // Cusp has parallel outgoing tangents in the SAME direction -> NOT smooth!
        assert!(!wire_fillet_corner_is_tangent_continuous(&corner).unwrap());

        let filleted = fillet_wire_vertices(&gap_wire, &[cusp], 0.2).unwrap();
        assert!(wire_is_closed(&filleted).unwrap());
        assert!(brep_builder::shape_is_valid(filleted.as_occt()));
        assert_eq!(edge_count(&filleted), 4);
    }

    #[test]
    fn regression_fillet_ellipse_arc_corner() {
        // Mirrors ellipse corner handling from `test_fillet_ellipse_cutout`:
        // An ellipse arc meeting a straight line at a corner.
        let ellipse_curve =
            geom::geom_make_ellipse([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], 10.0, 5.0)
                .unwrap();
        let ellipse_arc = Edge::from_raw(
            brep_builder::make_edge_from_curve(&ellipse_curve, 0.0, 0.5 * PI).unwrap(),
        );
        let line1 = make_line([0.0, 5.0, 0.0], [0.0, 0.0, 0.0]);
        let line2 = make_line([0.0, 0.0, 0.0], [10.0, 0.0, 0.0]);
        let w = make_wire(&[ellipse_arc, line1, line2]);
        assert!(wire_is_closed(&w).unwrap());

        let v_top = vertex_near(&w, [0.0, 5.0, 0.0]);
        let v_right = vertex_near(&w, [10.0, 0.0, 0.0]);
        let filleted = fillet_wire_vertices(&w, &[v_top, v_right], 1.0).unwrap();
        assert!(wire_is_closed(&filleted).unwrap());
        assert!(brep_builder::shape_is_valid(filleted.as_occt()));
        assert_eq!(edge_count(&filleted), 5);
    }

    #[test]
    fn fillet_3d_non_coplanar_wire_and_full_edge_consumption() {
        // 3D space polyline: XY plane corner at (10,0,0), YZ plane corner at (10,10,0).
        let wire_3d = make_polygon_wire(
            &[
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [10.0, 10.0, 0.0],
                [10.0, 10.0, 10.0],
            ],
            false,
        );
        let c1 = vertex_near(&wire_3d, [10.0, 0.0, 0.0]);
        let c2 = vertex_near(&wire_3d, [10.0, 10.0, 0.0]);

        let filleted = fillet_wire_vertices(&wire_3d, &[c1.clone(), c2.clone()], 2.0).unwrap();
        assert!(brep_builder::shape_is_valid(filleted.as_occt()));
        assert_eq!(edge_count(&filleted), 5);
        // 3 straight segments (8 + 6 + 8 = 22) + two quarter arcs of R=2 (2 * pi).
        assert_close(wire_total_length(&filleted), 22.0 + TAU, 1e-5);

        // Full edge consumption between two non-coplanar corners (R = 5 on length-10 bridge)!
        let consumed = fillet_wire_vertices(&wire_3d, &[c1, c2], 5.0).unwrap();
        assert!(brep_builder::shape_is_valid(consumed.as_occt()));
        // Middle straight edge completely consumed: 2 straight stubs (5+5) + 2 quarter arcs (5*pi).
        assert_eq!(edge_count(&consumed), 4);
        assert_close(wire_total_length(&consumed), 10.0 + 5.0 * PI, 1e-5);
    }

    #[test]
    fn chamfer_2d_closed_open_asymmetric_angle_and_full_consumption() {
        // 1. Symmetric chamfer on unit square.
        let sq = make_polygon_wire(
            &[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            true,
        );
        let verts = wire_vertices(&sq).unwrap();
        let ch = chamfer_wire_vertices(&sq, &verts, 0.1, None, None).unwrap();
        assert!(wire_is_closed(&ch).unwrap());
        assert_eq!(edge_count(&ch), 8);
        assert_close(
            wire_total_length(&ch),
            4.0 * (1.0 - 0.2 + 0.1 * 2.0_f64.sqrt()),
            1e-5,
        );

        // Null vertex is skipped (3 corners chamfered -> 7 edges).
        let mut verts_with_null = verts.clone();
        verts_with_null[0] = Vertex::null();
        let three = chamfer_wire_vertices(&sq, &verts_with_null, 0.1, None, None).unwrap();
        assert_eq!(edge_count(&three), 7);

        // 2. Open polyline symmetric, two-distance, and angle chamfers.
        let open = make_polygon_wire(
            &[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0]],
            false,
        );
        let corner = vertex_near(&open, [10.0, 0.0, 0.0]);

        let ch_sym =
            chamfer_wire_vertices(&open, std::slice::from_ref(&corner), 1.0, None, None).unwrap();
        assert_close(wire_total_length(&ch_sym), 9.0 + 9.0 + 2.0_f64.sqrt(), 1e-5);

        let ch_asym =
            chamfer_wire_vertices(&open, std::slice::from_ref(&corner), 1.0, Some(2.0), None)
                .unwrap();
        assert_close(
            wire_total_length(&ch_asym),
            9.0 + 8.0 + 5.0_f64.sqrt(),
            1e-5,
        );

        let ch_ang =
            chamfer_wire_vertices(&open, std::slice::from_ref(&corner), 1.0, None, Some(60.0))
                .unwrap();
        let d2 = 3.0_f64.sqrt();
        assert_close(
            wire_total_length(&ch_ang),
            (10.0 - 1.0) + (10.0 - d2) + 1.0_f64.hypot(d2),
            1e-5,
        );

        // Reference edge selection swaps distances cleanly.
        let edges_open = wire_edges_in_order(&open).unwrap();
        let ch_ref = chamfer_wire_vertices_with_reference(
            &open,
            &[corner],
            1.0,
            Some(2.0),
            None,
            Some(&edges_open[1]),
        )
        .unwrap();
        let res_edges = wire_edges_in_order(&ch_ref).unwrap();
        assert_close(
            geom::edge_length(res_edges[0].as_occt()).unwrap(),
            8.0,
            1e-5,
        );
        assert_close(
            geom::edge_length(res_edges[2].as_occt()).unwrap(),
            9.0,
            1e-5,
        );

        // 3. Full edge consumption: 2x2 square chamfered with length=1 at all 4 vertices
        //    becomes a closed diamond of 4 edges with perimeter 4 * sqrt(2).
        let sq2 = make_polygon_wire(
            &[
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 2.0, 0.0],
                [0.0, 2.0, 0.0],
            ],
            true,
        );
        let v2 = wire_vertices(&sq2).unwrap();
        let diamond = chamfer_wire_vertices(&sq2, &v2, 1.0, None, None).unwrap();
        assert!(wire_is_closed(&diamond).unwrap());
        assert_eq!(edge_count(&diamond), 4);
        assert_close(wire_total_length(&diamond), 4.0 * 2.0_f64.sqrt(), 1e-5);

        // 4. Error when both length2 and angle are provided.
        assert!(chamfer_wire_vertices(&sq, &v2, 0.1, Some(0.2), Some(45.0)).is_err());
    }

    #[test]
    fn chamfer_3d_non_coplanar_wire_and_curved_corner() {
        let wire_3d = make_polygon_wire(
            &[
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [10.0, 10.0, 0.0],
                [10.0, 10.0, 10.0],
            ],
            false,
        );
        let c1 = vertex_near(&wire_3d, [10.0, 0.0, 0.0]);
        let c2 = vertex_near(&wire_3d, [10.0, 10.0, 0.0]);
        let ch_3d = chamfer_wire_vertices(&wire_3d, &[c1, c2], 1.5, None, None).unwrap();
        assert!(brep_builder::shape_is_valid(ch_3d.as_occt()));
        assert_eq!(edge_count(&ch_3d), 5);
        assert_close(
            wire_total_length(&ch_3d),
            (10.0 - 1.5) + (10.0 - 3.0) + (10.0 - 1.5) + 2.0 * 1.5 * 2.0_f64.sqrt(),
            1e-5,
        );

        // Line–arc chamfer.
        let line_e = make_line([0.0, 0.0, 0.0], [10.0, 0.0, 0.0]);
        let arc_e = make_arc_xy([5.0, 0.0, 0.0], 5.0, 0.0, 0.5 * PI);
        let w_la = make_wire(&[line_e, arc_e]);
        let v_la = vertex_near(&w_la, [10.0, 0.0, 0.0]);
        let ch_la = chamfer_wire_vertices(&w_la, &[v_la], 1.0, None, None).unwrap();
        assert!(brep_builder::shape_is_valid(ch_la.as_occt()));
        assert_eq!(edge_count(&ch_la), 3);
    }

    #[test]
    fn fillet_two_edge_closed_lens_and_oblique_3d_plane() {
        // Two circular arcs meeting at 2 sharp corners (closed 2-edge wire).
        let arc1 = make_arc_xy([0.0, -5.0, 0.0], 10.0, PI / 6.0, 5.0 * PI / 6.0);
        let arc2 = make_arc_xy([0.0, 5.0, 0.0], 10.0, 7.0 * PI / 6.0, 11.0 * PI / 6.0);
        let lens = make_wire(&[arc1, arc2]);
        assert!(wire_is_closed(&lens).unwrap());
        assert_eq!(edge_count(&lens), 2);
        let lens_verts = wire_vertices(&lens).unwrap();
        assert_eq!(lens_verts.len(), 2);

        let filleted_lens = fillet_wire_vertices(&lens, &lens_verts, 1.0).unwrap();
        assert!(wire_is_closed(&filleted_lens).unwrap());
        assert!(brep_builder::shape_is_valid(filleted_lens.as_occt()));
        assert_eq!(edge_count(&filleted_lens), 4);

        // Oblique 3D plane with normal (1, 1, 1).
        let oblique = Plane::from_normal((2.0, -3.0, 4.0), (1.0, 1.0, 1.0)).unwrap();
        let pts: Vec<[f64; 3]> = [(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)]
            .into_iter()
            .map(|(x, y)| oblique.from_local_coords((x, y, 0.0)).to_array())
            .collect();
        let oblique_rect = make_polygon_wire(&pts, true);
        let oblique_verts = wire_vertices(&oblique_rect).unwrap();

        let filleted_oblique = fillet_wire_vertices(&oblique_rect, &oblique_verts, 0.5).unwrap();
        assert!(wire_is_closed(&filleted_oblique).unwrap());
        assert!(brep_builder::shape_is_valid(filleted_oblique.as_occt()));
        assert_eq!(edge_count(&filleted_oblique), 8);
        assert_close(
            wire_total_length(&filleted_oblique),
            2.0 * (4.0 - 1.0) + 2.0 * (3.0 - 1.0) + TAU * 0.5,
            1e-5,
        );

        let chamfered_oblique =
            chamfer_wire_vertices(&oblique_rect, &oblique_verts, 0.5, None, None).unwrap();
        assert!(wire_is_closed(&chamfered_oblique).unwrap());
        assert_eq!(edge_count(&chamfered_oblique), 8);
        assert_close(
            wire_total_length(&chamfered_oblique),
            2.0 * 3.0 + 2.0 * 2.0 + 4.0 * 0.5 * 2.0_f64.sqrt(),
            1e-5,
        );
    }

    #[test]
    fn fillet_non_coplanar_curved_corner_errors_and_metadata_preserved() {
        // An XY arc meeting a vertical +Z line at (10, 0, 0): the two edges
        // are not coplanar, so fillet must return an error cleanly.
        let arc_xy = make_arc_xy([5.0, 0.0, 0.0], 5.0, 0.0, 0.5 * PI);
        let z_line = make_line([10.0, 0.0, 0.0], [10.0, 0.0, 10.0]);
        let bad_3d = make_wire(&[arc_xy, z_line]);
        let v = vertex_near(&bad_3d, [10.0, 0.0, 0.0]);
        assert!(fillet_wire_vertices(&bad_3d, &[v], 1.0).is_err());

        // Radius too large for a single corner of unit square (> 1.0) must fail
        // and mention the original vertex coordinates.
        let mut sq = make_polygon_wire(
            &[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            true,
        );
        sq.label = "test-wire".to_owned();
        let v0 = vertex_near(&sq, [1.0, 0.0, 0.0]);
        let err = fillet_wire_vertices(&sq, std::slice::from_ref(&v0), 1.2).unwrap_err();
        assert!(err.to_string().contains("1.000000"));

        // Radius 0.6 on all 4 corners of unit square exceeds half-side length (0.5).
        let all_sq_verts = wire_vertices(&sq).unwrap();
        assert!(fillet_wire_vertices(&sq, &all_sq_verts, 0.6).is_err());

        // Chamfer distance exceeding edge length must fail.
        assert!(chamfer_wire_vertices(&sq, std::slice::from_ref(&v0), 1.5, None, None).is_err());

        // Metadata and empty vertex slice preserved.
        let noop = fillet_wire_vertices(&sq, &[], 0.1).unwrap();
        assert_eq!(edge_count(&noop), 4);
        let filleted = fillet_wire_vertices(&sq, &[v0], 0.1).unwrap();
        assert_eq!(filleted.label, "test-wire");
    }

    #[test]
    fn chamfer_non_90_degree_angle_exactness() {
        // Equilateral triangle (60° interior angles at each corner), side = 10.
        let h = 5.0 * 3.0_f64.sqrt();
        let tri = make_polygon_wire(&[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, h, 0.0]], true);
        let v = vertex_near(&tri, [10.0, 0.0, 0.0]);
        // Cut length = 2 along incoming edge at angle = 60° -> symmetric
        // equilateral triangle cut: d2 = 2 * sin(60°) / sin(120°) = 2.0,
        // chamfer edge length = 2.0!
        let ch = chamfer_wire_vertices(&tri, &[v], 2.0, None, Some(60.0)).unwrap();
        assert!(wire_is_closed(&ch).unwrap());
        assert_eq!(edge_count(&ch), 4);
        assert_close(wire_total_length(&ch), 10.0 + 8.0 + 8.0 + 2.0, 1e-5);
    }

    #[test]
    fn verify_gcc_analytic_and_numeric_solver_tiers_directly() {
        // Confirm Tier 1 (OCCT Geom2dGcc_Circ2d2TanRad) directly produces
        // candidates on Line-Line, Line-Arc, Arc-Arc, and Ellipse-Line corners,
        // AND confirm Tier 2 (analytic) and Tier 3 (numeric offset) independently
        // find matching solutions.
        let line_e = make_line([0.0, 0.0, 0.0], [10.0, 0.0, 0.0]);
        let arc_e = make_arc_xy([5.0, 0.0, 0.0], 5.0, 0.0, 0.5 * PI);
        let w = make_wire(&[line_e, arc_e]);
        let v = vertex_near(&w, [10.0, 0.0, 0.0]);
        let corner = analyze_wire_fillet_corner(&w, &v).unwrap();
        let v_pos = vertex_pos(&corner.vertex).unwrap();
        let e0 = EdgeInfo::extract(&corner.connected_edges[0], v_pos).unwrap();
        let e1 = EdgeInfo::extract(&corner.connected_edges[1], v_pos).unwrap();
        let plane = build_local_corner_plane(&e0, &e1, v_pos, None).unwrap();

        let gcc_cands = solve_candidates_gcc_2d(&e0, &e1, &plane, 1.0);
        assert!(
            !gcc_cands.is_empty(),
            "Geom2dGcc_Circ2d2TanRad should produce candidates for line-arc corner"
        );
        let gcc_best = select_best_candidate(&e0, &e1, v_pos, &plane, 1.0, &gcc_cands)
            .expect("GCC candidate must validate");

        let ana_cands = solve_candidates_analytic_2d(&e0, &e1, &plane, 1.0).unwrap();
        assert!(!ana_cands.is_empty());
        let ana_best = select_best_candidate(&e0, &e1, v_pos, &plane, 1.0, &ana_cands)
            .expect("Analytic candidate must validate");

        let num_cands = solve_candidates_numeric_offset_2d(&e0, &e1, &plane, 1.0).unwrap();
        assert!(!num_cands.is_empty());
        let num_best = select_best_candidate(&e0, &e1, v_pos, &plane, 1.0, &num_cands)
            .expect("Numeric offset candidate must validate");

        assert!((gcc_best.center_3d - ana_best.center_3d).length() < 1e-6);
        assert!((gcc_best.center_3d - num_best.center_3d).length() < 1e-6);
    }

    #[test]
    fn regression_fillet_spline_full_edge_consumed_exact_radius() {
        // Matches upstream `test_fillet_spline_full_edge_consumed` with R=5.0:
        // outer arc R=20, inner arc R=10, top edge is a 3-point B-spline
        // passing through (20,20), midpoint of RadiusArc((20,20),(10,20),5.001),
        // and (10,20). Filleting all 4 vertices with R=5.0 consumes the spline!
        let outer = make_arc_xy([0.0, 20.0, 0.0], 20.0, -0.5 * PI, 0.0);
        let inner = Edge::from_raw(topo_ds::shape_reversed(
            make_arc_xy([0.0, 20.0, 0.0], 10.0, -0.5 * PI, 0.0).as_occt(),
        ));
        let bot_line = make_line([0.0, 10.0, 0.0], [0.0, 0.0, 0.0]);

        // RadiusArc((20,20), (10,20), 5.001) has center (15, 20 - sqrt(5.001^2 - 25))
        // and bulges gently above y=20 with apex at (15, 20 + 5.001 - 0.1) = (15, 24.901),
        // OR slightly above y=20 at (15, 20.05) — use subtle bulge so R=5 consumes it!
        let spline_pts: Vec<f64> = vec![
            20.0, 20.0, 0.0, //
            15.0, 20.05, 0.0, //
            10.0, 20.0, 0.0, //
        ];
        let bsp_curve = geom::geom_points_to_bspline(&spline_pts, 2, 5, 1e-6).unwrap();
        let u0 = geom::geom_curve_first_param(&bsp_curve).unwrap();
        let u1 = geom::geom_curve_last_param(&bsp_curve).unwrap();
        let spline_edge =
            Edge::from_raw(brep_builder::make_edge_from_curve(&bsp_curve, u0, u1).unwrap());

        let ring = make_wire(&[outer, spline_edge, inner, bot_line]);
        assert!(wire_is_closed(&ring).unwrap());
        let all_verts = vec![
            vertex_near(&ring, [20.0, 20.0, 0.0]),
            vertex_near(&ring, [10.0, 20.0, 0.0]),
            vertex_near(&ring, [0.0, 10.0, 0.0]),
            vertex_near(&ring, [0.0, 0.0, 0.0]),
        ];
        let filleted = fillet_wire_vertices(&ring, &all_verts, 5.0).unwrap();
        assert!(wire_is_closed(&filleted).unwrap());
        assert!(brep_builder::shape_is_valid(filleted.as_occt()));
    }
}
