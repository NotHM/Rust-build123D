//! Factory constructors on [`Wire`], backed by OCCT 8.0.2.
//!
//! Ports the `Wire` construction helpers from upstream
//! `build123d/topology/one_d.py`:
//!
//! - [`Wire::make_wire`] and [`Wire::make_wire_sequenced`]
//! - [`Wire::make_polygon`]
//! - [`Wire::make_circle`]
//! - [`Wire::make_ellipse`]
//! - [`Wire::make_rect`] and [`Wire::make_rect_rounded`]
//! - [`Wire::make_regular_polygon`]
//! - [`Wire::make_helix`] (cylindrical and conical sampled B-spline helix)
//! - [`Wire::combine_edges`] and [`Wire::combine`] (connected-component wire
//!   builders)

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::AngularDirection;
use b123d_core::geometry::{Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::{brep_builder, geom, topo_ds};

use crate::one_d::mixin_1d::Mixin1D;
use crate::shape_core::pack_shapes_to_compound;
use crate::types::{Edge, ShapeList, Wire};

/// Minimum distance between distinct construction points.
const POINT_EPS: f64 = 1e-12;

/// Angular equality tolerance in degrees for detecting full circles/ellipses.
const ANGLE_DEG_EPS: f64 = 1e-9;

/// Default tolerance used by [`Wire::combine_edges`] when callers pass `0.0`.
const DEFAULT_COMBINE_TOL: f64 = 1e-9;

/// Default approximation tolerance used for [`Wire::make_helix`].
const HELIX_TOL: f64 = 1e-6;

/// Target number of helix samples per revolution.
const HELIX_SAMPLES_PER_TURN: f64 = 64.0;

/// Minimum total number of samples for [`Wire::make_helix`].
const HELIX_MIN_SAMPLES: usize = 32;

/// Maximum total number of samples for [`Wire::make_helix`].
const HELIX_MAX_SAMPLES: usize = 8192;

// ---------------------------------------------------------------------------
// Internal validation & geometry helpers
// ---------------------------------------------------------------------------

#[inline]
fn ensure_finite_scalar(val: f64, name: &str) -> Result<f64> {
    if !val.is_finite() {
        return Err(B123dError::invalid_argument(format!(
            "{name} must be finite, got {val}"
        )));
    }
    Ok(val)
}

#[inline]
fn ensure_positive_scalar(val: f64, name: &str) -> Result<f64> {
    if !val.is_finite() || val <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "{name} must be finite and positive, got {val}"
        )));
    }
    Ok(val)
}

#[inline]
fn ensure_finite_vec(v: Vector, name: &str) -> Result<Vector> {
    if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
        return Err(B123dError::invalid_argument(format!(
            "{name} must have finite coordinates"
        )));
    }
    Ok(v)
}

/// Normalize `angle` into `(base, base + TAU]` (strictly positive wrap modulo `TAU`).
#[inline]
fn wrap_positive_angle(mut angle: f64, base: f64) -> f64 {
    while angle <= base {
        angle += TAU;
    }
    while angle - base > TAU {
        angle -= TAU;
    }
    angle
}

/// Validate a plane's origin and orthonormal axes for OCCT `gp_Ax2`.
fn validate_plane(plane: &Plane, fn_name: &str) -> Result<(Vector, Vector, Vector, Vector)> {
    let origin = ensure_finite_vec(plane.origin, &format!("{fn_name}: plane.origin"))?;
    let x_dir = ensure_finite_vec(plane.x_dir, &format!("{fn_name}: plane.x_dir"))?
        .try_normalized()
        .map_err(|_| {
            B123dError::invalid_geometry(format!("{fn_name}: plane.x_dir must be non-zero"))
        })?;
    let z_dir = ensure_finite_vec(plane.z_dir, &format!("{fn_name}: plane.z_dir"))?
        .try_normalized()
        .map_err(|_| {
            B123dError::invalid_geometry(format!("{fn_name}: plane.z_dir must be non-zero"))
        })?;
    let y_dir = z_dir.cross(x_dir).try_normalized().map_err(|_| {
        B123dError::invalid_geometry(format!(
            "{fn_name}: plane.x_dir and plane.z_dir must not be parallel"
        ))
    })?;
    let x_ortho = y_dir.cross(z_dir).normalized();
    Ok((origin, z_dir, x_ortho, y_dir))
}

/// Returns `true` when `[start_deg, end_deg]` denotes a full 360° closed curve.
#[inline]
fn is_full_turn(start_deg: f64, end_deg: f64) -> bool {
    let span = (end_deg - start_deg).abs();
    span <= ANGLE_DEG_EPS || span >= 360.0 - ANGLE_DEG_EPS
}

/// Build an OCCT `TopoDS_Wire` from a non-empty slice of non-empty [`Edge`]s.
fn build_occt_wire(edges: &[Edge]) -> Result<Wire> {
    let compound = pack_shapes_to_compound(edges)?;
    let raw = brep_builder::make_wire_from_edges(&compound).map_err(B123dError::occt)?;
    Wire::from_raw_checked(raw)
}

/// Greedily order `edges` so each next edge has an endpoint closest to the
/// running chain tail, matching upstream `Wire._make_wire(edges, sequenced=True)`.
fn sequence_edges_greedy(edges: &[Edge]) -> Result<Vec<Edge>> {
    if edges.len() <= 1 {
        return Ok(edges.to_vec());
    }

    let mut endpoints = Vec::with_capacity(edges.len());
    for edge in edges {
        endpoints.push((edge.start_point()?, edge.end_point()?));
    }

    let mut used = vec![false; edges.len()];
    let mut ordered = Vec::with_capacity(edges.len());
    used[0] = true;
    ordered.push(edges[0].clone());
    let mut tail = endpoints[0].1;

    for _ in 1..edges.len() {
        let mut best: Option<(usize, Vector, f64)> = None;
        for (idx, &(s, e)) in endpoints.iter().enumerate() {
            if used[idx] {
                continue;
            }
            let d_start = (tail - s).length();
            let d_end = (tail - e).length();
            let (dist, next_tail) = if d_start <= d_end {
                (d_start, e)
            } else {
                (d_end, s)
            };
            if best.is_none_or(|(_, _, b_dist)| dist < b_dist) {
                best = Some((idx, next_tail, dist));
            }
        }
        if let Some((idx, next_tail, _)) = best {
            used[idx] = true;
            ordered.push(edges[idx].clone());
            tail = next_tail;
        }
    }

    Ok(ordered)
}

/// Build a straight line edge from `p1` to `p2`.
fn make_line_edge(p1: Vector, p2: Vector) -> Result<Edge> {
    if (p2 - p1).length() <= POINT_EPS {
        return Err(B123dError::invalid_geometry(
            "cannot build degenerate zero-length line edge",
        ));
    }
    let raw = brep_builder::make_edge_two_pts(&p1.to_array(), &p2.to_array())
        .map_err(B123dError::occt)?;
    Edge::from_raw_checked(raw)
}

/// Compute connected components of non-closed edges by endpoint proximity,
/// returning each component as a head-to-tail ordered `Vec<Edge>`.
fn group_connected_edge_chains(edges: &[Edge], tol: f64) -> Result<Vec<Vec<Edge>>> {
    let mut endpoints = Vec::with_capacity(edges.len());
    for edge in edges {
        endpoints.push((edge.start_point()?, edge.end_point()?));
    }

    let n = edges.len();
    // Build endpoint adjacency: two edges connect if any pair of endpoints is
    // within `tol`.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        let (si, ei) = endpoints[i];
        for j in (i + 1)..n {
            let (sj, ej) = endpoints[j];
            if si.approx_eq(sj, tol)
                || si.approx_eq(ej, tol)
                || ei.approx_eq(sj, tol)
                || ei.approx_eq(ej, tol)
            {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }

    // Check degree of each edge endpoint so open chains start cleanly from a
    // degree-1 endpoint whenever one exists.
    let mut has_open_start = vec![false; n];
    for i in 0..n {
        let (si, ei) = endpoints[i];
        let mut deg_s = 0usize;
        let mut deg_e = 0usize;
        for &j in &adj[i] {
            let (sj, ej) = endpoints[j];
            if si.approx_eq(sj, tol) || si.approx_eq(ej, tol) {
                deg_s += 1;
            }
            if ei.approx_eq(sj, tol) || ei.approx_eq(ej, tol) {
                deg_e += 1;
            }
        }
        has_open_start[i] = deg_s == 0 || deg_e == 0;
    }

    let mut visited = vec![false; n];
    let mut components: Vec<Vec<Edge>> = Vec::new();

    // First start components from open endpoints, then pick up closed loops.
    let mut start_order: Vec<usize> = (0..n).filter(|&i| has_open_start[i]).collect();
    start_order.extend((0..n).filter(|&i| !has_open_start[i]));

    for start_idx in start_order {
        if visited[start_idx] {
            continue;
        }
        visited[start_idx] = true;

        // Orient the seed edge so its free endpoint (if any) starts the chain.
        let (s0, e0) = endpoints[start_idx];
        let mut start_deg = 0usize;
        for &j in &adj[start_idx] {
            let (sj, ej) = endpoints[j];
            if s0.approx_eq(sj, tol) || s0.approx_eq(ej, tol) {
                start_deg += 1;
            }
        }
        let (seed_edge, mut tail) = if start_deg > 0 && has_open_start[start_idx] {
            (edges[start_idx].reversed()?, s0)
        } else {
            (edges[start_idx].clone(), e0)
        };

        let mut chain = vec![seed_edge];

        loop {
            let mut next_match: Option<(usize, bool, Vector)> = None;
            for j in 0..n {
                if visited[j] {
                    continue;
                }
                let (sj, ej) = endpoints[j];
                if tail.approx_eq(sj, tol) {
                    next_match = Some((j, false, ej));
                    break;
                }
                if tail.approx_eq(ej, tol) {
                    next_match = Some((j, true, sj));
                    break;
                }
            }

            if let Some((j, flip, next_tail)) = next_match {
                visited[j] = true;
                let oriented = if flip {
                    edges[j].reversed()?
                } else {
                    edges[j].clone()
                };
                chain.push(oriented);
                tail = next_tail;
            } else {
                // Collect any branching edges still attached to already-visited
                // nodes in this component so non-manifold components stay grouped.
                let mut found_branch = None;
                for i in 0..n {
                    if !visited[i] {
                        continue;
                    }
                    let (si, ei) = endpoints[i];
                    for &j in &adj[i] {
                        if !visited[j] {
                            let (sj, ej) = endpoints[j];
                            if si.approx_eq(sj, tol)
                                || si.approx_eq(ej, tol)
                                || ei.approx_eq(sj, tol)
                                || ei.approx_eq(ej, tol)
                            {
                                found_branch = Some(j);
                                break;
                            }
                        }
                    }
                    if found_branch.is_some() {
                        break;
                    }
                }
                if let Some(branch_j) = found_branch {
                    visited[branch_j] = true;
                    chain.push(edges[branch_j].clone());
                    tail = endpoints[branch_j].1;
                } else {
                    break;
                }
            }
        }
        components.push(chain);
    }

    Ok(components)
}

// ---------------------------------------------------------------------------
// Wire factory constructors
// ---------------------------------------------------------------------------

impl Wire {
    /// Build a [`Wire`] from a slice of connected [`Edge`]s in the given order.
    ///
    /// Null and empty edges are ignored; returns an error if no valid edges
    /// remain or if OCCT rejects the wire (e.g. disconnected edges).
    pub fn make_wire(edges: &[Edge]) -> Result<Wire> {
        Self::make_wire_sequenced(edges, false)
    }

    /// Build a [`Wire`] from a slice of [`Edge`]s, optionally greedily
    /// sequencing unsorted edges head-to-tail before calling OCCT.
    pub fn make_wire_sequenced(edges: &[Edge], sequenced: bool) -> Result<Wire> {
        let valid: Vec<Edge> = edges
            .iter()
            .filter(|e| !e.is_null() && !e.is_empty())
            .cloned()
            .collect();
        if valid.is_empty() {
            return Err(B123dError::invalid_argument(
                "make_wire: at least one non-empty edge is required",
            ));
        }

        let ordered = if sequenced {
            sequence_edges_greedy(&valid)?
        } else {
            valid
        };

        build_occt_wire(&ordered)
    }

    /// Build a polygonal [`Wire`] through `vertices`.
    ///
    /// When `close` is `true` and the first and last points do not already
    /// coincide within [`TOLERANCE`], a closing segment back to `vertices[0]`
    /// is appended.
    pub fn make_polygon<P: VectorLike>(vertices: &[P], close: bool) -> Result<Wire> {
        if vertices.len() < 2 {
            return Err(B123dError::invalid_argument(
                "make_polygon: at least 2 vertices are required",
            ));
        }

        let mut pts = Vec::with_capacity(vertices.len());
        for (i, v) in vertices.iter().enumerate() {
            let p = ensure_finite_vec(v.to_vector(), &format!("make_polygon: vertex[{i}]"))?;
            if pts
                .last()
                .is_none_or(|prev: &Vector| (p - *prev).length() > POINT_EPS)
            {
                pts.push(p);
            }
        }

        if pts.len() < 2 {
            return Err(B123dError::invalid_geometry(
                "make_polygon: vertices must contain at least 2 distinct points",
            ));
        }

        let already_closed = pts
            .first()
            .unwrap()
            .approx_eq(*pts.last().unwrap(), TOLERANCE);
        let need_close = close && !already_closed;
        if close && !already_closed && pts.len() < 3 {
            return Err(B123dError::invalid_argument(
                "make_polygon: a closed polygon requires at least 3 distinct vertices",
            ));
        }
        if close && already_closed && pts.len() < 4 {
            return Err(B123dError::invalid_argument(
                "make_polygon: a closed polygon requires at least 3 distinct vertices",
            ));
        }

        let mut flat = Vec::with_capacity(pts.len() * 3);
        for p in &pts {
            flat.push(p.x);
            flat.push(p.y);
            flat.push(p.z);
        }

        let raw = brep_builder::make_polygon(&flat, need_close).map_err(B123dError::occt)?;
        Wire::from_raw_checked(raw)
    }

    /// Build a closed circular [`Wire`] centered at `plane.origin` with the
    /// given positive `radius`.
    pub fn make_circle(radius: f64, plane: Plane) -> Result<Wire> {
        ensure_positive_scalar(radius, "make_circle: radius")?;
        let (origin, z_dir, x_dir, _) = validate_plane(&plane, "make_circle")?;

        let raw_edge = brep_builder::make_edge_circle(
            &origin.to_array(),
            &z_dir.to_array(),
            &x_dir.to_array(),
            radius,
            0.0,
            TAU,
        )
        .map_err(B123dError::occt)?;
        let edge = Edge::from_raw_checked(raw_edge)?;
        build_occt_wire(&[edge])
    }

    /// Build a full ellipse or elliptical arc [`Wire`] centered at
    /// `plane.origin` with semi-axis `x_radius` along `plane.x_dir` and
    /// `y_radius` along `plane.y_dir`.
    ///
    /// Mirrors upstream `Wire.make_ellipse`:
    /// - When `start_angle_deg == end_angle_deg` (or the span is 360°), builds
    ///   a full closed ellipse.
    /// - When `y_radius > x_radius`, rotates the local OCCT axis by +90° and
    ///   shifts the angles by −90° so OCCT's `major >= minor` invariant holds
    ///   while preserving the caller's X/Y radii.
    /// - When `start_angle_deg != end_angle_deg` and `closed` is `true`, adds
    ///   a straight chord closing the arc endpoints.
    pub fn make_ellipse(
        x_radius: f64,
        y_radius: f64,
        plane: Plane,
        start_angle_deg: f64,
        end_angle_deg: f64,
        angular_direction: AngularDirection,
        closed: bool,
    ) -> Result<Wire> {
        ensure_positive_scalar(x_radius, "make_ellipse: x_radius")?;
        ensure_positive_scalar(y_radius, "make_ellipse: y_radius")?;
        ensure_finite_scalar(start_angle_deg, "make_ellipse: start_angle_deg")?;
        ensure_finite_scalar(end_angle_deg, "make_ellipse: end_angle_deg")?;
        let (origin, z_dir, x_dir, y_dir) = validate_plane(&plane, "make_ellipse")?;

        let (occt_major, occt_minor, eff_x_dir, correction_deg) = if y_radius > x_radius {
            (y_radius, x_radius, y_dir, 90.0)
        } else {
            (x_radius, y_radius, x_dir, 0.0)
        };

        let curve = geom::geom_make_ellipse(
            origin.to_array(),
            z_dir.to_array(),
            eff_x_dir.to_array(),
            occt_major,
            occt_minor,
        )
        .map_err(B123dError::occt)?;

        let full = is_full_turn(start_angle_deg, end_angle_deg);
        let arc_edge = if full {
            let raw =
                brep_builder::make_edge_from_curve(&curve, 0.0, TAU).map_err(B123dError::occt)?;
            let raw = if angular_direction == AngularDirection::Clockwise {
                topo_ds::shape_reversed(&raw)
            } else {
                raw
            };
            Edge::from_raw_checked(raw)?
        } else {
            let start = (start_angle_deg - correction_deg).to_radians();
            let end = (end_angle_deg - correction_deg).to_radians();
            match angular_direction {
                AngularDirection::CounterClockwise => {
                    let a2 = wrap_positive_angle(end, start);
                    let raw = brep_builder::make_edge_from_curve(&curve, start, a2)
                        .map_err(B123dError::occt)?;
                    Edge::from_raw_checked(raw)?
                }
                AngularDirection::Clockwise => {
                    let a2 = wrap_positive_angle(start, end);
                    let raw = brep_builder::make_edge_from_curve(&curve, end, a2)
                        .map_err(B123dError::occt)?;
                    let rev = topo_ds::shape_reversed(&raw);
                    Edge::from_raw_checked(rev)?
                }
            }
        };

        if !full && closed {
            let chord = make_line_edge(arc_edge.end_point()?, arc_edge.start_point()?)?;
            build_occt_wire(&[arc_edge, chord])
        } else {
            build_occt_wire(&[arc_edge])
        }
    }

    /// Build a closed rectangular [`Wire`] centered on `plane.origin` with
    /// local extent `width` along `plane.x_dir` and `height` along
    /// `plane.y_dir`.
    pub fn make_rect(width: f64, height: f64, plane: Plane) -> Result<Wire> {
        ensure_positive_scalar(width, "make_rect: width")?;
        ensure_positive_scalar(height, "make_rect: height")?;
        let _ = validate_plane(&plane, "make_rect")?;

        let hw = 0.5 * width;
        let hh = 0.5 * height;
        let corners = [
            plane.from_local_coords((-hw, -hh, 0.0)),
            plane.from_local_coords((hw, -hh, 0.0)),
            plane.from_local_coords((hw, hh, 0.0)),
            plane.from_local_coords((-hw, hh, 0.0)),
        ];
        Self::make_polygon(&corners, true)
    }

    /// Build a closed rounded-rectangle [`Wire`] centered on `plane.origin`
    /// with local extent `width × height` and corner fillet `radius`.
    ///
    /// - When `radius == 0.0`, delegates to [`Self::make_rect`].
    /// - When `2.0 * radius` equals `width` or `height` (within [`TOLERANCE`]),
    ///   zero-length straight edges are omitted automatically (producing a
    ///   stadium or circle).
    pub fn make_rect_rounded(width: f64, height: f64, radius: f64, plane: Plane) -> Result<Wire> {
        ensure_positive_scalar(width, "make_rect_rounded: width")?;
        ensure_positive_scalar(height, "make_rect_rounded: height")?;
        ensure_finite_scalar(radius, "make_rect_rounded: radius")?;
        let (_, z_dir, x_dir, _) = validate_plane(&plane, "make_rect_rounded")?;

        if radius < 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "make_rect_rounded: radius must be non-negative, got {radius}"
            )));
        }
        if radius <= POINT_EPS {
            return Self::make_rect(width, height, plane);
        }

        let max_r = 0.5 * width.min(height);
        if radius > max_r + TOLERANCE {
            return Err(B123dError::invalid_argument(format!(
                "make_rect_rounded: radius ({radius}) exceeds half the shortest side ({max_r})"
            )));
        }
        let r = radius.min(max_r);

        let hx = 0.5 * width - r;
        let hy = 0.5 * height - r;
        let pt = |lx: f64, ly: f64| plane.from_local_coords((lx, ly, 0.0));

        // Counter-clockwise arc centers and angular intervals (in radians).
        let corners: [(f64, f64, f64, f64); 4] = [
            (hx, -hy, 3.0 * FRAC_PI_2, TAU), // bottom-right
            (hx, hy, 0.0, FRAC_PI_2),        // top-right
            (-hx, hy, FRAC_PI_2, PI),        // top-left
            (-hx, -hy, PI, 3.0 * FRAC_PI_2), // bottom-left
        ];

        // Straight segments following each corner arc.
        let straights: [((f64, f64), (f64, f64)); 4] = [
            ((hx + r, -hy), (hx + r, hy)),   // right edge
            ((hx, hy + r), (-hx, hy + r)),   // top edge
            ((-hx - r, hy), (-hx - r, -hy)), // left edge
            ((-hx, -hy - r), (hx, -hy - r)), // bottom edge
        ];

        let mut edges = Vec::with_capacity(8);
        for i in 0..4 {
            let (cx, cy, a1, a2) = corners[i];
            let center = pt(cx, cy);
            let raw_arc = brep_builder::make_edge_circle(
                &center.to_array(),
                &z_dir.to_array(),
                &x_dir.to_array(),
                r,
                a1,
                a2,
            )
            .map_err(B123dError::occt)?;
            edges.push(Edge::from_raw_checked(raw_arc)?);

            let ((x0, y0), (x1, y1)) = straights[i];
            let p0 = pt(x0, y0);
            let p1 = pt(x1, y1);
            if (p1 - p0).length() > TOLERANCE {
                edges.push(make_line_edge(p0, p1)?);
            }
        }

        build_occt_wire(&edges)
    }

    /// Build a closed regular polygon [`Wire`] with `side_count >= 3` sides
    /// centered at `plane.origin`.
    ///
    /// - `major_radius == true`: `radius` is the circumradius (origin to vertex).
    /// - `major_radius == false`: `radius` is the apothem / inradius (origin to
    ///   edge midpoint).
    /// - `rotation_deg`: angular rotation in degrees around `plane.z_dir`.
    pub fn make_regular_polygon(
        radius: f64,
        side_count: usize,
        plane: Plane,
        major_radius: bool,
        rotation_deg: f64,
    ) -> Result<Wire> {
        ensure_positive_scalar(radius, "make_regular_polygon: radius")?;
        ensure_finite_scalar(rotation_deg, "make_regular_polygon: rotation_deg")?;
        if side_count < 3 {
            return Err(B123dError::invalid_argument(format!(
                "make_regular_polygon: side_count must be >= 3, got {side_count}"
            )));
        }
        let _ = validate_plane(&plane, "make_regular_polygon")?;

        let circum_r = if major_radius {
            radius
        } else {
            radius / (PI / side_count as f64).cos()
        };

        let base_rad = rotation_deg.to_radians();
        let step = TAU / (side_count as f64);
        let mut pts = Vec::with_capacity(side_count);
        for i in 0..side_count {
            let angle = base_rad + (i as f64) * step;
            pts.push(plane.from_local_coords((
                circum_r * angle.cos(),
                circum_r * angle.sin(),
                0.0,
            )));
        }

        Self::make_polygon(&pts, true)
    }

    /// Build a cylindrical or conical helical [`Wire`] approximated as a single
    /// smooth B-spline curve edge.
    ///
    /// - `pitch`: axial rise per full revolution (positive).
    /// - `height`: total axial height (positive).
    /// - `radius`: starting radius at `center` (positive).
    /// - `center`: helix base origin.
    /// - `dir`: helix axis direction (non-zero).
    /// - `angle_deg`: conical half-angle in degrees (`(-90, 90)`); `0.0` yields
    ///   a cylindrical helix, positive values flare outward with height.
    /// - `lefthand`: `false` for right-handed (CCW about `+dir`), `true` for
    ///   left-handed (CW about `+dir`).
    pub fn make_helix(
        pitch: f64,
        height: f64,
        radius: f64,
        center: impl VectorLike,
        dir: impl VectorLike,
        angle_deg: f64,
        lefthand: bool,
    ) -> Result<Wire> {
        ensure_positive_scalar(pitch, "make_helix: pitch")?;
        ensure_positive_scalar(height, "make_helix: height")?;
        ensure_positive_scalar(radius, "make_helix: radius")?;
        ensure_finite_scalar(angle_deg, "make_helix: angle_deg")?;
        if angle_deg.abs() >= 90.0 {
            return Err(B123dError::invalid_argument(format!(
                "make_helix: conical angle_deg must be in (-90, 90), got {angle_deg}"
            )));
        }

        let origin = ensure_finite_vec(center.to_vector(), "make_helix: center")?;
        let axis_raw = ensure_finite_vec(dir.to_vector(), "make_helix: dir")?;
        let plane = Plane::from_normal(origin, axis_raw).map_err(|_| {
            B123dError::invalid_geometry("make_helix: axis direction must be non-zero")
        })?;

        let tan_angle = angle_deg.to_radians().tan();
        let end_radius = radius + height * tan_angle;
        if end_radius < 0.0 {
            return Err(B123dError::invalid_geometry(format!(
                "make_helix: conical taper produces negative end radius ({end_radius})"
            )));
        }

        let turns = height / pitch;
        let sign = if lefthand { -1.0 } else { 1.0 };
        let total_angle = sign * TAU * turns;

        let n_samples = ((turns * HELIX_SAMPLES_PER_TURN).ceil() as usize + 1)
            .clamp(HELIX_MIN_SAMPLES, HELIX_MAX_SAMPLES);

        let mut pts_xyz = Vec::with_capacity(n_samples * 3);
        let denom = (n_samples - 1) as f64;
        for i in 0..n_samples {
            let t = (i as f64) / denom;
            let z = t * height;
            let theta = t * total_angle;
            let r = radius + z * tan_angle;
            let p = plane.origin
                + plane.x_dir * (r * theta.cos())
                + plane.y_dir * (r * theta.sin())
                + plane.z_dir * z;
            pts_xyz.push(p.x);
            pts_xyz.push(p.y);
            pts_xyz.push(p.z);
        }

        let curve =
            geom::geom_points_to_bspline(&pts_xyz, 3, 8, HELIX_TOL).map_err(B123dError::occt)?;
        let u1 = geom::geom_curve_first_param(&curve).map_err(B123dError::occt)?;
        let u2 = geom::geom_curve_last_param(&curve).map_err(B123dError::occt)?;

        let raw_edge =
            brep_builder::make_edge_from_curve(&curve, u1, u2).map_err(B123dError::occt)?;
        let edge = Edge::from_raw_checked(raw_edge)?;
        build_occt_wire(&[edge])
    }

    /// Group unsorted [`Edge`]s into connected-component [`Wire`]s using
    /// endpoint proximity within `tol`.
    ///
    /// Passing `tol == 0.0` selects the default tolerance (`1e-9`). Closed
    /// single edges (such as full circles) are emitted as standalone 1-edge
    /// wires.
    pub fn combine_edges(edges: &[Edge], tol: f64) -> Result<ShapeList<Wire>> {
        if !tol.is_finite() || tol < 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "combine_edges: tol must be finite and non-negative, got {tol}"
            )));
        }
        let eff_tol = if tol == 0.0 { DEFAULT_COMBINE_TOL } else { tol };

        let mut wires = Vec::new();
        let mut open_edges = Vec::new();

        for edge in edges {
            if edge.is_null() || edge.is_empty() {
                continue;
            }
            if edge.is_closed().unwrap_or(false) {
                wires.push(build_occt_wire(std::slice::from_ref(edge))?);
            } else {
                open_edges.push(edge.clone());
            }
        }

        if !open_edges.is_empty() {
            let components = group_connected_edge_chains(&open_edges, eff_tol)?;
            for component in components {
                wires.push(build_occt_wire(&component)?);
            }
        }

        Ok(ShapeList::from(wires))
    }

    /// Combine a collection of [`Wire`]s into connected-component [`Wire`]s
    /// using endpoint proximity within `tol`.
    pub fn combine(wires: &[Wire], tol: f64) -> Result<ShapeList<Wire>> {
        let mut all_edges = Vec::new();
        for wire in wires {
            if wire.is_null() || wire.is_empty() {
                continue;
            }
            let explored = topo_ds::shape_explore(
                wire.as_occt(),
                b123d_core::enums::ShapeType::Edge.to_occt_int(),
                b123d_core::enums::ShapeType::Shape.to_occt_int(),
            )
            .map_err(B123dError::occt)?;
            let count = topo_ds::compound_nb_children(&explored);
            for i in 0..count {
                let raw = topo_ds::compound_get_child(&explored, i).map_err(B123dError::occt)?;
                if !raw.is_null() {
                    all_edges.push(Edge::from_raw(raw));
                }
            }
        }
        Self::combine_edges(&all_edges, tol)
    }
}

// ---------------------------------------------------------------------------
// Unit tests (live OCCT 8.0.2 validation)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::enums::PositionMode;

    const EPS: f64 = 1e-5;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {actual} within {tol} of {expected} (diff = {})",
            (actual - expected).abs()
        );
    }

    fn line_edge(p1: [f64; 3], p2: [f64; 3]) -> Edge {
        Edge::from_raw_checked(brep_builder::make_edge_two_pts(&p1, &p2).unwrap()).unwrap()
    }

    #[test]
    fn make_wire_and_sequenced() {
        let e1 = line_edge([0.0, 0.0, 0.0], [10.0, 0.0, 0.0]);
        let e2 = line_edge([10.0, 5.0, 0.0], [10.0, 0.0, 0.0]);
        let e3 = line_edge([10.0, 5.0, 0.0], [0.0, 5.0, 0.0]);

        let w = Wire::make_wire(&[e1.clone(), e2.clone(), e3.clone()]).unwrap();
        assert!(w.is_valid());
        assert!(!w.is_closed().unwrap());
        assert_close(w.length().unwrap(), 25.0, EPS);

        // Unsorted order requires `sequenced = true`.
        let w_seq = Wire::make_wire_sequenced(&[e1, e3, e2], true).unwrap();
        assert!(w_seq.is_valid());
        assert_close(w_seq.length().unwrap(), 25.0, EPS);

        assert!(Wire::make_wire(&[]).is_err());
    }

    #[test]
    fn make_polygon_open_and_closed() {
        let pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (0.0, 5.0)];
        let closed = Wire::make_polygon(&pts, true).unwrap();
        assert!(closed.is_valid());
        assert!(closed.is_closed().unwrap());
        assert_close(closed.length().unwrap(), 30.0, EPS);

        // Already-closed input must not create a degenerate closing edge.
        let dup_pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (0.0, 5.0), (0.0, 0.0)];
        let closed_dup = Wire::make_polygon(&dup_pts, true).unwrap();
        assert!(closed_dup.is_closed().unwrap());
        assert_close(closed_dup.length().unwrap(), 30.0, EPS);

        let open = Wire::make_polygon(&pts, false).unwrap();
        assert!(!open.is_closed().unwrap());
        assert_close(open.length().unwrap(), 25.0, EPS);

        assert!(Wire::make_polygon(&[(0.0, 0.0)], false).is_err());
        assert!(Wire::make_polygon(&[(0.0, 0.0), (1.0, 0.0)], true).is_err());
    }

    #[test]
    fn make_circle_xy_and_tilted() {
        let c = Wire::make_circle(5.0, Plane::XY).unwrap();
        assert!(c.is_valid());
        assert!(c.is_closed().unwrap());
        assert_close(c.length().unwrap(), TAU * 5.0, 1e-4);

        let tilted = Wire::make_circle(3.0, Plane::XZ).unwrap();
        assert!(tilted.is_valid());
        assert_close(tilted.length().unwrap(), TAU * 3.0, 1e-4);
        assert!(tilted.normal().unwrap().is_parallel(Plane::XZ.z_dir, 1e-3));

        assert!(Wire::make_circle(0.0, Plane::XY).is_err());
        assert!(Wire::make_circle(-2.0, Plane::XY).is_err());
    }

    #[test]
    fn make_ellipse_full_and_arc() {
        let full = Wire::make_ellipse(
            4.0,
            2.0,
            Plane::XY,
            0.0,
            360.0,
            AngularDirection::CounterClockwise,
            true,
        )
        .unwrap();
        assert!(full.is_valid());
        assert!(full.is_closed().unwrap());

        // Ramanujan approximation for ellipse perimeter (a=4, b=2).
        let a = 4.0_f64;
        let b = 2.0_f64;
        let h = ((a - b) / (a + b)).powi(2);
        let approx_p = PI * (a + b) * (1.0 + 3.0 * h / (10.0 + (4.0 - 3.0 * h).sqrt()));
        // BRepGProp::LinearProperties and GCPnts_AbscissaPoint::Length both have
        // ~0.025 quadrature error on a single-span full ellipse.
        assert_close(full.length().unwrap(), approx_p, 3e-2);

        // Tall ellipse (y_radius > x_radius) swaps major/minor transparently.
        let tall = Wire::make_ellipse(
            2.0,
            4.0,
            Plane::XY,
            0.0,
            360.0,
            AngularDirection::CounterClockwise,
            true,
        )
        .unwrap();
        assert_close(tall.length().unwrap(), approx_p, 3e-2);

        // Closed half-ellipse adds a straight chord.
        let half_closed = Wire::make_ellipse(
            4.0,
            2.0,
            Plane::XY,
            0.0,
            180.0,
            AngularDirection::CounterClockwise,
            true,
        )
        .unwrap();
        assert!(half_closed.is_closed().unwrap());
        assert_close(half_closed.length().unwrap(), 0.5 * approx_p + 8.0, 1e-2);

        // Open half-ellipse has no closing chord.
        let half_open = Wire::make_ellipse(
            4.0,
            2.0,
            Plane::XY,
            0.0,
            180.0,
            AngularDirection::CounterClockwise,
            false,
        )
        .unwrap();
        assert!(!half_open.is_closed().unwrap());
        assert_close(half_open.length().unwrap(), 0.5 * approx_p, 1e-2);
    }

    #[test]
    fn make_rect_and_rounded() {
        let r = Wire::make_rect(10.0, 4.0, Plane::XY).unwrap();
        assert!(r.is_valid());
        assert!(r.is_closed().unwrap());
        assert_close(r.length().unwrap(), 28.0, EPS);
        let bb = r.bounding_box(None, true).unwrap();
        assert_close(bb.xmin, -5.0, EPS);
        assert_close(bb.xmax, 5.0, EPS);
        assert_close(bb.ymin, -2.0, EPS);
        assert_close(bb.ymax, 2.0, EPS);

        let rr = Wire::make_rect_rounded(10.0, 4.0, 1.0, Plane::XY).unwrap();
        assert!(rr.is_valid());
        assert!(rr.is_closed().unwrap());
        // Perimeter = 2*(w-2r) + 2*(h-2r) + 2*pi*r
        assert_close(
            rr.length().unwrap(),
            2.0 * 8.0 + 2.0 * 2.0 + TAU * 1.0,
            1e-4,
        );

        // Stadium shape when radius == min(w, h) / 2.
        let stadium = Wire::make_rect_rounded(10.0, 4.0, 2.0, Plane::XY).unwrap();
        assert!(stadium.is_closed().unwrap());
        assert_close(stadium.length().unwrap(), 2.0 * 6.0 + TAU * 2.0, 1e-4);

        // Too-large radius must fail.
        assert!(Wire::make_rect_rounded(10.0, 4.0, 2.5, Plane::XY).is_err());
    }

    #[test]
    fn make_regular_polygon_major_and_minor() {
        let hex = Wire::make_regular_polygon(10.0, 6, Plane::XY, true, 0.0).unwrap();
        assert!(hex.is_valid());
        assert!(hex.is_closed().unwrap());
        // Regular hexagon side length == circumradius.
        assert_close(hex.length().unwrap(), 60.0, EPS);

        let sq_in = Wire::make_regular_polygon(5.0, 4, Plane::XY, false, 0.0).unwrap();
        // Square with apothem 5 has side length 10 and perimeter 40.
        assert_close(sq_in.length().unwrap(), 40.0, EPS);

        assert!(Wire::make_regular_polygon(5.0, 2, Plane::XY, true, 0.0).is_err());
    }

    #[test]
    fn make_helix_cylindrical() {
        let pitch = 4.0;
        let height = 8.0; // 2 turns
        let radius = 3.0;
        let h =
            Wire::make_helix(pitch, height, radius, Vector::ZERO, Vector::Z, 0.0, false).unwrap();
        assert!(h.is_valid());
        assert!(!h.is_closed().unwrap());

        let turns = height / pitch;
        let expected_len = turns * ((TAU * radius).powi(2) + pitch.powi(2)).sqrt();
        assert_close(h.length().unwrap(), expected_len, 1e-2);
        assert!(h
            .position_at(0.0, PositionMode::Parameter)
            .unwrap()
            .approx_eq(Vector::new(radius, 0.0, 0.0), 1e-3));
        assert!(h
            .position_at(1.0, PositionMode::Parameter)
            .unwrap()
            .approx_eq(Vector::new(radius, 0.0, height), 1e-3));

        assert!(
            Wire::make_helix(0.0, height, radius, Vector::ZERO, Vector::Z, 0.0, false).is_err()
        );
        assert!(
            Wire::make_helix(pitch, height, radius, Vector::ZERO, Vector::Z, 90.0, false).is_err()
        );
    }

    #[test]
    fn combine_edges_multiple_components() {
        let a1 = line_edge([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
        let a2 = line_edge([1.0, 0.0, 0.0], [1.0, 1.0, 0.0]);
        let b1 = line_edge([10.0, 0.0, 0.0], [12.0, 0.0, 0.0]);
        let b2 = line_edge([12.0, 3.0, 0.0], [12.0, 0.0, 0.0]);
        let circ = Edge::from_raw_checked(
            brep_builder::make_edge_circle(
                &[20.0, 0.0, 0.0],
                &[0.0, 0.0, 1.0],
                &[1.0, 0.0, 0.0],
                1.0,
                0.0,
                TAU,
            )
            .unwrap(),
        )
        .unwrap();

        let wires = Wire::combine_edges(&[b2, circ, a1, b1, a2], 1e-6).unwrap();
        assert_eq!(wires.len(), 3);
        let mut lengths: Vec<f64> = wires.iter().map(|w| w.length().unwrap()).collect();
        lengths.sort_by(|x, y| x.partial_cmp(y).unwrap());
        assert_close(lengths[0], 2.0, EPS);
        assert_close(lengths[1], 5.0, EPS);
        assert_close(lengths[2], TAU, 1e-4);
    }
}
