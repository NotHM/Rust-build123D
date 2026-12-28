//! Core 1-dimensional curve and wire properties and operations ([`Mixin1D`]),
//! implemented for [`Edge`] and [`Wire`], along with shared hidden-line-removal
//! viewport projection helpers ([`project_to_viewport`], [`drawing_view`]).
//!
//! Ports `Mixin1D` and `DrawingViewOutput` handling from upstream
//! `build123d/topology/one_d.py` cleanly onto `b123d-occt-sys`.

use std::collections::HashSet;

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{
    CenterOf, FrameMethod, GeomType, PositionMode, ShapeOrientation, ShapeType,
};
use b123d_core::geometry::{BoundBox, Location, Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::common::OcctGeomCurve;
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::hlr_extrema::ffi::HlrCamera;
use b123d_occt_sys::{brep_builder, fillet_offset, geom, hlr_extrema, topo_ds};

use crate::one_d::{CurveSample, FrenetFrame, ProjectionOptions, ZERO_CURVATURE_EPS};
use crate::types::{DrawingViewOutput, Edge, Shape, ShapeList, Wire};

/// Tolerance used for exact endpoint snapping and zero-length guards.
const ENDPOINT_EPS: f64 = 1e-12;

/// Number of integration steps used for Rotation Minimizing Frame (RMF)
/// parallel transport across a curve segment.
const RMF_STEPS_PER_UNIT: usize = 32;

/// 5-point Gauss–Legendre nodes on `[-1, 1]` for high-accuracy sub-interval
/// arc-length integration on non-analytic curves (e.g. ellipses and B-splines).
const GL5_NODES: [f64; 5] = [
    -0.906_179_845_938_664,
    -0.538_469_310_105_683_1,
    0.0,
    0.538_469_310_105_683_1,
    0.906_179_845_938_664,
];

/// 5-point Gauss–Legendre weights on `[-1, 1]`.
const GL5_WEIGHTS: [f64; 5] = [
    0.236_926_885_056_189_1,
    0.478_628_670_499_366_5,
    0.568_888_888_888_888_9,
    0.478_628_670_499_366_5,
    0.236_926_885_056_189_1,
];

// ---------------------------------------------------------------------------
// Public HLR projection helpers (usable by both `Mixin1D` and `Shape`)
// ---------------------------------------------------------------------------

/// Project any non-null [`Shape`] into 2D visible and hidden drawing edges
/// using OCCT's `HLRBRep_Algo` with the supplied [`HlrCamera`].
///
/// Usable by both [`Mixin1D::project_to_viewport`] and
/// `Shape::project_to_viewport` (for faces, shells, solids, compounds, etc.).
pub fn project_to_viewport(shape: &Shape, camera: &HlrCamera) -> Result<DrawingViewOutput> {
    project_to_viewport_with_min_length(shape, camera, TOLERANCE)
}

/// Project any non-null [`Shape`] into visible and hidden drawing edges from
/// high-level [`ProjectionOptions`], mirroring upstream
/// `Mixin1D.drawing_view`.
///
/// When `options.look_at` is `None`, the target defaults to the center of the
/// shape's bounding box.
pub fn drawing_view(shape: &Shape, options: &ProjectionOptions) -> Result<DrawingViewOutput> {
    if shape.is_null() || shape.is_empty() {
        return Err(B123dError::NullShape);
    }
    let default_look_at = if options.look_at.is_some() {
        Vector::ZERO
    } else {
        let bbox = BoundBox::from_bbox_data(
            topo_ds::shape_bounding_box(shape.as_occt(), true, 0.0).map_err(B123dError::occt)?,
        );
        bbox.center()
    };
    let camera = options.to_hlr_camera(default_look_at)?;
    project_to_viewport_with_min_length(shape, &camera, options.min_edge_length)
}

fn project_to_viewport_with_min_length(
    shape: &Shape,
    camera: &HlrCamera,
    min_edge_length: f64,
) -> Result<DrawingViewOutput> {
    if shape.is_null() || shape.is_empty() {
        return Err(B123dError::NullShape);
    }
    let raw = hlr_extrema::ffi::hlr_project(shape.as_occt(), camera).map_err(B123dError::occt)?;
    let hlr = hlr_extrema::HlrResult::from_raw(raw);

    let min_len = min_edge_length.max(0.0);
    let mut visible = Vec::new();
    let mut visible_hashes = HashSet::new();

    // Matches upstream `drawing_view`: VCompound, Rg1LineVCompound, OutLineVCompound
    // (+ IsoLineVCompound when requested via `camera.nb_iso > 0`).
    collect_hlr_edges(
        &hlr.visible_sharp,
        min_len,
        &mut visible_hashes,
        &mut visible,
    )?;
    collect_hlr_edges(
        &hlr.visible_smooth,
        min_len,
        &mut visible_hashes,
        &mut visible,
    )?;
    collect_hlr_edges(
        &hlr.visible_outline,
        min_len,
        &mut visible_hashes,
        &mut visible,
    )?;
    if camera.nb_iso > 0 {
        collect_hlr_edges(&hlr.visible_iso, min_len, &mut visible_hashes, &mut visible)?;
    }

    let mut hidden = Vec::new();
    let mut hidden_hashes = HashSet::new();

    // Matches upstream `drawing_view`: HCompound, OutLineHCompound, Rg1LineHCompound
    // (+ IsoLineHCompound when requested via `camera.nb_iso > 0`).
    collect_hlr_edges(&hlr.hidden_sharp, min_len, &mut hidden_hashes, &mut hidden)?;
    collect_hlr_edges(
        &hlr.hidden_outline,
        min_len,
        &mut hidden_hashes,
        &mut hidden,
    )?;
    collect_hlr_edges(&hlr.hidden_smooth, min_len, &mut hidden_hashes, &mut hidden)?;
    if camera.nb_iso > 0 {
        collect_hlr_edges(&hlr.hidden_iso, min_len, &mut hidden_hashes, &mut hidden)?;
    }

    Ok(DrawingViewOutput::new(
        ShapeList::from(visible),
        ShapeList::from(hidden),
    ))
}

fn collect_hlr_edges(
    compound_ptr: &UniquePtr<b123d_occt_sys::OcctShape>,
    min_edge_length: f64,
    seen_hashes: &mut HashSet<u64>,
    out: &mut Vec<Edge>,
) -> Result<()> {
    if compound_ptr.is_null() {
        return Ok(());
    }
    let Some(compound) = compound_ptr.as_ref() else {
        return Ok(());
    };
    if compound.is_null() {
        return Ok(());
    }

    let explored = topo_ds::shape_explore(
        compound,
        ShapeType::Edge.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;

    let count = topo_ds::compound_nb_children(&explored);
    for idx in 0..count {
        let raw_edge = topo_ds::compound_get_child(&explored, idx).map_err(B123dError::occt)?;
        if raw_edge.is_null() {
            continue;
        }
        let hash = topo_ds::shape_hash_code(&raw_edge);
        if !seen_hashes.insert(hash) {
            continue;
        }
        let len = geom::edge_length(&raw_edge).unwrap_or(0.0);
        if len > min_edge_length {
            out.push(Edge::from_raw(raw_edge));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Internal curve / wire evaluation helpers
// ---------------------------------------------------------------------------

/// Ensure `shape` is non-null and non-empty before running OCCT queries.
#[inline]
fn require_non_empty(shape: &Shape) -> Result<&b123d_occt_sys::OcctShape> {
    if shape.is_null() || shape.is_empty() {
        return Err(B123dError::NullShape);
    }
    Ok(shape.as_occt())
}

/// Deterministic unit vector orthogonal to unit tangent `tangent`, matching
/// OCCT's canonical perpendicular direction for a plane normal.
fn fallback_perpendicular(tangent: Vector) -> Result<Vector> {
    let plane = Plane::from_normal(Vector::ZERO, tangent)?;
    Ok(plane.x_dir)
}

/// Compute a right-handed [`FrenetFrame`] from position, oriented first/second
/// derivatives, and scalar curvature `kappa`.
fn frenet_frame_from_d2(origin: Vector, d1: Vector, d2: Vector, kappa: f64) -> Result<FrenetFrame> {
    let tangent = d1.try_normalized().map_err(|_| {
        B123dError::invalid_geometry("curve first derivative is zero; tangent is undefined")
    })?;

    // Component of second derivative orthogonal to unit tangent points toward
    // the center of curvature (principal normal).
    let a_perp = d2 - tangent * d2.dot(tangent);
    let normal = if a_perp.length() > ZERO_CURVATURE_EPS {
        a_perp.normalized()
    } else {
        fallback_perpendicular(tangent)?
    };
    let binormal = tangent.cross(normal).try_normalized().map_err(|_| {
        B123dError::invalid_geometry("failed to construct orthonormal Frenet binormal")
    })?;

    let clean_kappa = if kappa.is_finite() && kappa > ZERO_CURVATURE_EPS {
        kappa
    } else {
        0.0
    };

    Ok(FrenetFrame::new(
        origin,
        tangent,
        normal,
        binormal,
        clean_kappa,
    ))
}

/// Rotate vector `u` by the minimal-arc rotation sending unit vector `t_prev`
/// to unit vector `t_next` (Rodrigues formula with antiparallel guard).
fn parallel_transport_dir(u: Vector, t_prev: Vector, t_next: Vector) -> Vector {
    let cos_a = t_prev.dot(t_next).clamp(-1.0, 1.0);
    if cos_a >= 1.0 - 1e-12 {
        let proj = u - t_next * u.dot(t_next);
        return proj.try_normalized().unwrap_or(u);
    }
    let axis = t_prev.cross(t_next);
    let sin_a = axis.length();
    if sin_a <= 1e-12 {
        // Antiparallel reversal: reflect across a vector perpendicular to t_next.
        let proj = u - t_next * u.dot(t_next);
        return (-proj).try_normalized().unwrap_or(u);
    }
    let k = axis / sin_a;
    // Rodrigues rotation of `u` around unit axis `k` by angle `a`:
    // u_rot = u cos(a) + (k × u) sin(a) + k (k · u) (1 - cos(a))
    let u_rot = u * cos_a + k.cross(u) * sin_a + k * (k.dot(u) * (1.0 - cos_a));
    let ortho = u_rot - t_next * u_rot.dot(t_next);
    ortho.try_normalized().unwrap_or(u_rot)
}

/// Single double-reflection step of Wang et al. (2008) Rotation Minimizing Frame.
fn rmf_step(p0: Vector, t0: Vector, u0: Vector, p1: Vector, t1: Vector) -> Vector {
    let v1 = p1 - p0;
    let c1 = v1.length_squared();
    if c1 <= 1e-24 {
        return parallel_transport_dir(u0, t0, t1);
    }
    let t_l = t0 - v1 * (2.0 * v1.dot(t0) / c1);
    let u_l = u0 - v1 * (2.0 * v1.dot(u0) / c1);
    let v2 = t1 - t_l;
    let c2 = v2.length_squared();
    let u1 = if c2 > 1e-24 {
        u_l - v2 * (2.0 * v2.dot(u_l) / c2)
    } else {
        u_l
    };
    let ortho = u1 - t1 * u1.dot(t1);
    ortho
        .try_normalized()
        .unwrap_or_else(|_| parallel_transport_dir(u0, t0, t1))
}

/// Evaluate an [`Edge`] at OCCT parameter `u`, returning a [`CurveSample`] with
/// derivatives oriented according to `edge`'s traversal direction.
fn eval_edge_sample_at_param(
    edge: &Edge,
    curve: &OcctGeomCurve,
    u: f64,
    fraction: f64,
) -> Result<CurveSample> {
    let is_forward = edge.is_forward()?;
    let d2 = geom::geom_curve_d2(curve, u).map_err(B123dError::occt)?;
    let point = Vector::from(d2.point);
    let raw_d1 = Vector::from(d2.d1);
    let v1 = if is_forward { raw_d1 } else { -raw_d1 };
    let v2 = Vector::from(d2.d2);

    let kappa = geom::geom_curve_curvature(curve, u).unwrap_or_else(|_| {
        let speed = v1.length();
        if speed > ZERO_CURVATURE_EPS {
            v1.cross(v2).length() / (speed * speed * speed)
        } else {
            0.0
        }
    });

    let frame = frenet_frame_from_d2(point, v1, v2, kappa)?;
    Ok(CurveSample {
        fraction,
        parameter: u,
        point: frame.origin,
        tangent: frame.tangent,
        normal: frame.normal,
        binormal: frame.binormal,
        curvature: frame.curvature,
    })
}

/// Map `(t, mode)` to `(curve, occt_param, normalized_fraction)` on an [`Edge`].
fn edge_curve_and_param(
    edge: &Edge,
    t: f64,
    mode: PositionMode,
) -> Result<(UniquePtr<OcctGeomCurve>, f64, f64)> {
    if !t.is_finite() {
        return Err(B123dError::invalid_argument(
            "curve position parameter must be finite",
        ));
    }
    let occt = require_non_empty(edge.as_ref())?;
    let curve = geom::edge_geom_curve(occt).map_err(B123dError::occt)?;
    let [u_first, u_last] = geom::edge_curve_bounds(occt).map_err(B123dError::occt)?;
    let total_len = geom::edge_length(occt).map_err(B123dError::occt)?;
    let is_forward = edge.is_forward()?;

    let (arc_dist_from_first, normalized_fraction) = match mode {
        PositionMode::Parameter => {
            let geom_frac = if is_forward { t } else { 1.0 - t };
            (total_len * geom_frac, t)
        }
        PositionMode::Length => {
            if total_len <= ENDPOINT_EPS {
                let geom_frac = if is_forward { 0.0 } else { 1.0 };
                (0.0, geom_frac)
            } else {
                let geom_dist = if is_forward { t } else { total_len - t };
                (geom_dist, t / total_len)
            }
        }
    };

    if total_len <= ENDPOINT_EPS {
        let geom_frac = if is_forward {
            normalized_fraction
        } else {
            1.0 - normalized_fraction
        };
        let u = u_first + geom_frac.clamp(0.0, 1.0) * (u_last - u_first);
        return Ok((curve, u, normalized_fraction));
    }

    // Fast, exact endpoint paths avoid tiny numerical drift past bounded curve limits.
    if arc_dist_from_first.abs() <= ENDPOINT_EPS {
        return Ok((curve, u_first, normalized_fraction));
    }
    if (arc_dist_from_first - total_len).abs() <= ENDPOINT_EPS {
        return Ok((curve, u_last, normalized_fraction));
    }

    let u = geom::geom_curve_param_at_length(&curve, arc_dist_from_first, u_first)
        .map_err(B123dError::occt)?;
    Ok((curve, u, normalized_fraction))
}

/// Integrate arc length of `curve` over `[u_a, u_b]` using composite 5-point
/// Gauss–Legendre quadrature (exact to machine precision for smooth curves).
fn curve_arc_length_between(curve: &OcctGeomCurve, u_a: f64, u_b: f64) -> Result<f64> {
    let span = u_b - u_a;
    if span.abs() <= ENDPOINT_EPS {
        return Ok(0.0);
    }
    const SUBINTERVALS: usize = 4;
    let h = span / (SUBINTERVALS as f64);
    let mut sum = 0.0;
    for k in 0..SUBINTERVALS {
        let a = u_a + (k as f64) * h;
        let mid = a + 0.5 * h;
        let half = 0.5 * h;
        for i in 0..5 {
            let u = mid + half * GL5_NODES[i];
            let d1 = geom::geom_curve_d1(curve, u).map_err(B123dError::occt)?;
            let speed = Vector::from(d1.d1).length();
            sum += GL5_WEIGHTS[i] * speed;
        }
    }
    Ok((0.5 * h * sum).abs())
}

/// Project `point` onto an [`Edge`], returning `(distance, closest_point,
/// normalized_arc_fraction)`.
fn edge_closest_point_info(edge: &Edge, point: Vector) -> Result<(f64, Vector, f64)> {
    let occt = require_non_empty(edge.as_ref())?;
    let vtx = brep_builder::make_vertex(point.x, point.y, point.z).map_err(B123dError::occt)?;
    let extrema = hlr_extrema::ffi::extrema_dist_shape_shape(&vtx, occt, 0.0, false)
        .map_err(B123dError::occt)?;

    let sol = extrema
        .solutions
        .first()
        .ok_or_else(|| B123dError::invalid_geometry("failed to compute closest point on edge"))?;
    let closest = Vector::from(sol.point2);

    let [u_first, u_last] = geom::edge_curve_bounds(occt).map_err(B123dError::occt)?;
    let total_len = geom::edge_length(occt).map_err(B123dError::occt)?;
    let is_forward = edge.is_forward()?;

    if total_len <= ENDPOINT_EPS {
        return Ok((extrema.distance, closest, 0.0));
    }

    let u_hit = if sol.has_edge_param2 {
        sol.edge_param2
    } else {
        // Vertex support: pick whichever endpoint matches `closest`.
        let curve = geom::edge_geom_curve(occt).map_err(B123dError::occt)?;
        let p_first =
            Vector::from(geom::geom_curve_value(&curve, u_first).map_err(B123dError::occt)?);
        let p_last =
            Vector::from(geom::geom_curve_value(&curve, u_last).map_err(B123dError::occt)?);
        if (closest - p_first).length_squared() <= (closest - p_last).length_squared() {
            u_first
        } else {
            u_last
        }
    };

    let curve_type = edge.geom_type()?;
    let u_span = u_last - u_first;

    // Fold periodic parameter back into `[u_first, u_last]` if OCCT wrapped it.
    let mut u_folded = u_hit;
    if u_span > ENDPOINT_EPS
        && (u_folded < u_first - ENDPOINT_EPS || u_folded > u_last + ENDPOINT_EPS)
    {
        let curve = geom::edge_geom_curve(occt).map_err(B123dError::occt)?;
        if geom::geom_curve_is_periodic(&curve).unwrap_or(false) {
            let period = geom::geom_curve_last_param(&curve).unwrap_or(u_last)
                - geom::geom_curve_first_param(&curve).unwrap_or(u_first);
            if period > ENDPOINT_EPS {
                u_folded = u_first + (u_hit - u_first).rem_euclid(period);
            }
        }
        u_folded = u_folded.clamp(u_first, u_last);
    } else {
        u_folded = u_folded.clamp(u_first, u_last);
    }

    let raw_frac =
        if matches!(curve_type, GeomType::Line | GeomType::Circle) && u_span.abs() > ENDPOINT_EPS {
            ((u_folded - u_first) / u_span).clamp(0.0, 1.0)
        } else {
            let curve = geom::edge_geom_curve(occt).map_err(B123dError::occt)?;
            let s = curve_arc_length_between(&curve, u_first, u_folded)?;
            (s / total_len).clamp(0.0, 1.0)
        };

    let frac = if is_forward { raw_frac } else { 1.0 - raw_frac };
    Ok((extrema.distance, closest, frac.clamp(0.0, 1.0)))
}

/// Extract ordered, traversal-oriented edges from a [`Wire`].
///
/// The returned edges are ordered head-to-tail along the wire's effective
/// traversal direction (honoring `wire.is_forward()`) so that every wire
/// evaluation method reduces cleanly to delegating to the active directed edge.
fn wire_directed_edges(wire: &Wire) -> Result<Vec<Edge>> {
    let occt = require_non_empty(wire.as_ref())?;
    let is_forward = wire.is_forward()?;

    // Extract direct child edges from the forward-oriented wire so `TopoDS_Iterator`
    // does not invert individual edge orientations independently of sequence order.
    let forward_raw = if is_forward {
        None
    } else {
        Some(topo_ds::shape_reversed(occt))
    };
    let iter_shape = match forward_raw.as_ref().and_then(|p| p.as_ref()) {
        Some(rev) => rev,
        None => occt,
    };

    let count = topo_ds::compound_nb_children(iter_shape);
    if count == 0 {
        return Err(B123dError::InvalidGeometry(
            "wire contains no edges".to_owned(),
        ));
    }

    let mut edges = Vec::with_capacity(count);
    let mut fallback_edges = Vec::with_capacity(count);
    for idx in 0..count {
        let raw_child = topo_ds::compound_get_child(iter_shape, idx).map_err(B123dError::occt)?;
        if raw_child.is_null() {
            continue;
        }
        if topo_ds::shape_type(&raw_child) != ShapeType::Edge.to_occt_int() {
            continue;
        }
        let has_curve = fillet_offset::ffi::shape_analysis_edge_has_curve3d(&raw_child);
        let edge = Edge::from_raw(raw_child);
        if has_curve && geom::edge_length(edge.as_occt()).unwrap_or(0.0) > ENDPOINT_EPS {
            edges.push(edge);
        } else if has_curve {
            fallback_edges.push(edge);
        }
    }

    if edges.is_empty() {
        edges = fallback_edges;
    }
    if edges.is_empty() {
        return Err(B123dError::InvalidGeometry(
            "wire contains no evaluable 3D edges".to_owned(),
        ));
    }

    // Ensure edges are chained head-to-tail (important if wire was constructed
    // from unordered edges).
    edges = chain_edges_head_to_tail(edges)?;

    if !is_forward {
        edges.reverse();
        for edge in &mut edges {
            *edge = edge.reversed()?;
        }
    }

    Ok(edges)
}

/// Preserve existing order if `edges` are already chained head-to-tail;
/// otherwise greedily chain them by endpoint proximity.
fn chain_edges_head_to_tail(edges: Vec<Edge>) -> Result<Vec<Edge>> {
    if edges.len() <= 1 {
        return Ok(edges);
    }

    let mut endpoints = Vec::with_capacity(edges.len());
    for e in &edges {
        endpoints.push((e.start_point()?, e.end_point()?));
    }

    let chain_tol = TOLERANCE * 100.0;
    let already_chained =
        (0..edges.len() - 1).all(|i| endpoints[i].1.approx_eq(endpoints[i + 1].0, chain_tol));
    if already_chained {
        return Ok(edges);
    }

    // Greedy chain starting from edge 0.
    let mut used = vec![false; edges.len()];
    let mut ordered = Vec::with_capacity(edges.len());
    used[0] = true;
    let mut tail = endpoints[0].1;
    ordered.push(edges[0].clone());

    for _ in 1..edges.len() {
        let mut best: Option<(usize, bool, f64)> = None;
        for (idx, &(s, e)) in endpoints.iter().enumerate() {
            if used[idx] {
                continue;
            }
            let d_start = (s - tail).length();
            let d_end = (e - tail).length();
            let (flip, dist) = if d_start <= d_end {
                (false, d_start)
            } else {
                (true, d_end)
            };
            if best.is_none_or(|(_, _, b_dist)| dist < b_dist) {
                best = Some((idx, flip, dist));
            }
        }

        if let Some((idx, flip, _)) = best {
            used[idx] = true;
            if flip {
                let rev = edges[idx].reversed()?;
                tail = endpoints[idx].0;
                ordered.push(rev);
            } else {
                tail = endpoints[idx].1;
                ordered.push(edges[idx].clone());
            }
        }
    }

    Ok(ordered)
}

/// Resolve `(t, mode)` on a [`Wire`] to `(target_edge, local_distance,
/// normalized_wire_fraction, total_wire_length)`.
fn wire_locate_edge(wire: &Wire, t: f64, mode: PositionMode) -> Result<(Edge, f64, f64, f64)> {
    if !t.is_finite() {
        return Err(B123dError::invalid_argument(
            "wire position parameter must be finite",
        ));
    }
    let edges = wire_directed_edges(wire)?;
    let mut lengths = Vec::with_capacity(edges.len());
    let mut total_len = 0.0;
    for e in &edges {
        let l = e.length()?;
        lengths.push(l);
        total_len += l;
    }

    if total_len <= ENDPOINT_EPS {
        return Ok((edges[0].clone(), 0.0, 0.0, 0.0));
    }

    let raw_dist = match mode {
        PositionMode::Parameter => t * total_len,
        PositionMode::Length => t,
    };

    // Wires clamp out-of-range positions to [0.0, total_len] (matching upstream).
    let clamped_dist = raw_dist.clamp(0.0, total_len);
    let wire_frac = (clamped_dist / total_len).clamp(0.0, 1.0);

    if clamped_dist <= 0.0 {
        return Ok((edges[0].clone(), 0.0, 0.0, total_len));
    }
    if clamped_dist >= total_len {
        let last_idx = edges.len() - 1;
        return Ok((edges[last_idx].clone(), lengths[last_idx], 1.0, total_len));
    }

    let mut cumulative = 0.0;
    for (edge, &edge_len) in edges.into_iter().zip(&lengths) {
        let next_cum = cumulative + edge_len;
        if clamped_dist <= next_cum || (clamped_dist - next_cum).abs() <= ENDPOINT_EPS {
            let local_dist = (clamped_dist - cumulative).clamp(0.0, edge_len);
            return Ok((edge, local_dist, wire_frac, total_len));
        }
        cumulative = next_cum;
    }

    unreachable!("clamped_dist is strictly within (0, total_len)")
}

/// Compute a Rotation Minimizing Frame (RMF) along any [`Mixin1D`] from `0.0`
/// to `target_frac` in `[0.0, 1.0]`.
fn compute_rmf_frame<T: Mixin1D>(shape: &T, target_frac: f64) -> Result<FrenetFrame> {
    let clamped_target = target_frac.clamp(0.0, 1.0);
    let start_sample = shape.sample_at(0.0, PositionMode::Parameter)?;
    if clamped_target <= ENDPOINT_EPS {
        return Ok(start_sample.frenet_frame());
    }

    let steps = ((clamped_target * (RMF_STEPS_PER_UNIT as f64)).ceil() as usize).max(4);
    let mut prev_p = start_sample.point;
    let mut prev_t = start_sample.tangent;
    let mut prev_u = start_sample.normal;
    let mut last_kappa = start_sample.curvature;

    for i in 1..=steps {
        let frac = clamped_target * (i as f64) / (steps as f64);
        let sample = shape.sample_at(frac, PositionMode::Parameter)?;
        prev_u = rmf_step(prev_p, prev_t, prev_u, sample.point, sample.tangent);
        prev_p = sample.point;
        prev_t = sample.tangent;
        last_kappa = sample.curvature;
    }

    let binormal = prev_t
        .cross(prev_u)
        .try_normalized()
        .map_err(|_| B123dError::invalid_geometry("failed to construct RMF binormal vector"))?;
    Ok(FrenetFrame::new(
        prev_p, prev_t, prev_u, binormal, last_kappa,
    ))
}

/// Build a [`Location`] from a [`FrenetFrame`] and optional `x_dir` override.
fn location_from_frame(frame: FrenetFrame, x_dir: Option<Vector>) -> Result<Location> {
    match x_dir {
        Some(vx) => {
            let plane = Plane::new(frame.origin, Some(vx), frame.tangent).map_err(|_| {
                B123dError::invalid_geometry(format!(
                    "unable to create location with x_dir ({}, {}, {}): must be non-zero and not parallel to tangent ({}, {}, {})",
                    vx.x, vx.y, vx.z, frame.tangent.x, frame.tangent.y, frame.tangent.z
                ))
            })?;
            Ok(Location::from_plane(plane))
        }
        None => frame.to_location(),
    }
}

/// Extract all edges from an arbitrary [`Shape`] (edge, wire, or compound).
fn extract_edges_from_shape(shape: &Shape) -> Result<Vec<Edge>> {
    if shape.is_null() || shape.is_empty() {
        return Ok(Vec::new());
    }
    if shape.shape_type() == ShapeType::Edge {
        return Ok(vec![Edge(shape.clone())]);
    }
    let explored = topo_ds::shape_explore(
        shape.as_occt(),
        ShapeType::Edge.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;
    let count = topo_ds::compound_nb_children(&explored);
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let raw = topo_ds::compound_get_child(&explored, idx).map_err(B123dError::occt)?;
        if !raw.is_null() {
            out.push(Edge::from_raw(raw));
        }
    }
    Ok(out)
}

/// Find a common plane containing `edges`, returning `Ok(None)` if non-planar
/// or empty. Matches upstream `Mixin1D.common_plane`.
fn common_plane_for_edges(edges: &[Edge], tolerance: f64) -> Result<Option<Plane>> {
    if edges.is_empty() {
        return Ok(None);
    }

    let mut midpoints = Vec::with_capacity(edges.len());
    let mut all_lines = true;
    for edge in edges {
        if edge.is_null() || edge.is_empty() {
            return Ok(None);
        }
        if edge.geom_type()? != GeomType::Line {
            all_lines = false;
        }
        midpoints.push(edge.position_at(0.5, PositionMode::Parameter)?);
    }

    let mean_mid = midpoints
        .iter()
        .copied()
        .fold(Vector::ZERO, |acc, p| acc + p)
        / (midpoints.len() as f64);

    // Coaxial straight lines lie on infinitely many planes; pick a canonical one.
    if all_lines {
        let p0 = edges[0].start_point()?;
        let dir0 = edges[0].tangent_at(0.0, PositionMode::Parameter)?;
        let coaxial = edges.iter().all(|e| {
            let Ok(s) = e.start_point() else {
                return false;
            };
            let Ok(t) = e.end_point() else {
                return false;
            };
            (s - p0).cross(dir0).length() <= tolerance && (t - p0).cross(dir0).length() <= tolerance
        });
        if coaxial {
            let z_dir = fallback_perpendicular(dir0)?;
            let plane = Plane::new(mean_mid, Some(dir0), z_dir)?;
            return Ok(Some(plane));
        }
    }

    // Sample points along each edge (2 for lines, 8 for curved edges).
    let mut unique_points: Vec<Vector> = Vec::new();
    for edge in edges {
        let num_pts = if edge.geom_type()? == GeomType::Line {
            2
        } else {
            8
        };
        for i in 0..num_pts {
            let frac = (i as f64) / ((num_pts - 1) as f64);
            let p = edge.position_at(frac, PositionMode::Parameter)?;
            if !unique_points.iter().any(|q| q.approx_eq(p, tolerance)) {
                unique_points.push(p);
            }
        }
    }

    if unique_points.len() < 3 {
        return Ok(None);
    }

    // Limit candidate points for the O(n^3) largest-area triangle search while
    // still validating all `unique_points` against the resulting plane.
    let candidates: Vec<Vector> = if unique_points.len() <= 36 {
        unique_points.clone()
    } else {
        let step = (unique_points.len() as f64) / 36.0;
        (0..36)
            .map(|i| unique_points[((i as f64) * step) as usize])
            .collect()
    };

    let mut best_area_sq = 0.0;
    let mut best_triplet: Option<(Vector, Vector, Vector)> = None;
    let n = candidates.len();
    for i in 0..n {
        for j in (i + 1)..n {
            let v1 = candidates[j] - candidates[i];
            for k in (j + 1)..n {
                let v2 = candidates[k] - candidates[i];
                let area_sq = v1.cross(v2).length_squared();
                if area_sq > best_area_sq {
                    best_area_sq = area_sq;
                    best_triplet = Some((candidates[i], candidates[j], candidates[k]));
                }
            }
        }
    }

    let Some((p0, p1, p2)) = best_triplet else {
        return Ok(None);
    };
    if best_area_sq.sqrt() <= tolerance * tolerance {
        return Ok(None);
    }

    let Ok(plane) = Plane::from_three_points(p0, p1, p2) else {
        return Ok(None);
    };

    if !unique_points
        .iter()
        .all(|&p| plane.contains_point(p, tolerance))
    {
        return Ok(None);
    }

    let projected_center = mean_mid.project_to_plane(plane);
    let centered = plane.shift_origin(projected_center)?;
    Ok(Some(centered))
}

// ---------------------------------------------------------------------------
// Mixin1D trait
// ---------------------------------------------------------------------------

/// Core 1-dimensional topological curve and wire interface, mirroring upstream
/// `build123d.topology.one_d.Mixin1D`.
///
/// Implemented directly for [`Edge`] and [`Wire`].
///
/// ## Parameterization Conventions
///
/// - [`PositionMode::Parameter`]: `t` is a normalized arc-length fraction in
///   `[0.0, 1.0]` where `0.0` is [`Self::start_point`] and `1.0` is
///   [`Self::end_point`], honoring [`Self::is_forward`].
/// - [`PositionMode::Length`]: `t` is an absolute arc-length distance in
///   `[0.0, length]` measured from [`Self::start_point`].
pub trait Mixin1D: AsRef<Shape> + Sized {
    /// Topological dimension of 1D shapes (always `1`).
    #[inline]
    fn dim(&self) -> usize {
        1
    }

    /// Total arc length of this edge or wire.
    fn length(&self) -> Result<f64> {
        let occt = require_non_empty(self.as_ref())?;
        let props = topo_ds::shape_linear_props(occt).map_err(B123dError::occt)?;
        Ok(props.mass)
    }

    /// Returns `true` if the start and end points coincide.
    fn is_closed(&self) -> Result<bool>;

    /// Returns `true` if the underlying `TopoDS_Shape` has `TopAbs_FORWARD`
    /// orientation.
    fn is_forward(&self) -> Result<bool> {
        let _ = require_non_empty(self.as_ref())?;
        Ok(self.as_ref().shape_orientation() == ShapeOrientation::Forward)
    }

    /// Geometric curve kind (`GeomType::Line`, `GeomType::Circle`,
    /// `GeomType::BSpline`, `GeomType::Other`, etc.).
    fn geom_type(&self) -> Result<GeomType>;

    /// Radius of a circular edge (or of the first edge of a wire).
    ///
    /// Returns [`B123dError::InvalidGeometry`] if the curve is not circular.
    fn radius(&self) -> Result<f64>;

    /// Volume of a 1D shape (always `0.0`).
    #[inline]
    fn volume(&self) -> f64 {
        0.0
    }

    /// Parameter bounds `(u_first, u_last)`.
    ///
    /// For [`Edge`], returns OCCT's native `[first_param, last_param]`.
    /// For [`Wire`], returns `(0.0, length)`.
    fn param_bounds(&self) -> Result<(f64, f64)>;

    /// Map `(t, mode)` to the curve's native parameter (native OCCT parameter
    /// for [`Edge`], cumulative arc length in `[0.0, length]` for [`Wire`]).
    fn param_at(&self, t: f64, mode: PositionMode) -> Result<f64>;

    /// Normalized arc-length fraction in `[0.0, 1.0]` of the closest point on
    /// this curve/wire to `point` (unconstrained projection).
    fn closest_param_to_point(&self, point: impl VectorLike) -> Result<f64>;

    /// Normalized arc-length fraction in `[0.0, 1.0]` for `point` lying on
    /// this curve/wire within [`TOLERANCE`].
    ///
    /// Returns [`B123dError::InvalidArgument`] if `point` is farther than
    /// [`TOLERANCE`] from the curve/wire.
    fn param_at_point(&self, point: impl VectorLike) -> Result<f64> {
        let p = point.to_vector();
        let dist = self.distance_to_point(p)?;
        if dist > TOLERANCE {
            return Err(B123dError::invalid_argument(format!(
                "point ({}, {}, {}) is {} away from curve (exceeds tolerance {})",
                p.x, p.y, p.z, dist, TOLERANCE
            )));
        }
        self.closest_param_to_point(p)
    }

    /// Evaluate the 3D position at `(t, mode)` (upstream `@` operator).
    fn position_at(&self, t: f64, mode: PositionMode) -> Result<Vector>;

    /// Evaluate 3D positions at every parameter in `params`.
    fn positions(&self, params: &[f64], mode: PositionMode) -> Result<Vec<Vector>> {
        let mut out = Vec::with_capacity(params.len());
        for &p in params {
            out.push(self.position_at(p, mode)?);
        }
        Ok(out)
    }

    /// Evaluate the `order`-th curve derivative (`0`, `1`, or `2`) at `(t, mode)`,
    /// honoring traversal orientation (odd derivatives negate on reversed
    /// shapes; even derivatives preserve sign).
    fn derivative_at(&self, t: f64, order: u32, mode: PositionMode) -> Result<Vector>;

    /// Unit tangent vector at `(t, mode)` (upstream `%` operator).
    fn tangent_at(&self, t: f64, mode: PositionMode) -> Result<Vector> {
        let d1 = self.derivative_at(t, 1, mode)?;
        d1.try_normalized().map_err(|_| {
            B123dError::invalid_geometry("curve tangent is undefined (zero first derivative)")
        })
    }

    /// Tangent angle in degrees in `[0.0, 360.0)` measured in `plane` from
    /// `plane.x_dir` around `plane.z_dir`.
    fn tangent_angle_at(&self, t: f64, mode: PositionMode, plane: Plane) -> Result<f64> {
        let tangent = self.tangent_at(t, mode)?;
        let angle = plane.x_dir.get_signed_angle(tangent, Some(plane.z_dir));
        Ok((angle + 360.0).rem_euclid(360.0))
    }

    /// Principal unit normal vector `N` at `(t, mode)` (orthogonal to tangent,
    /// pointing toward the center of curvature where curved, with a
    /// deterministic perpendicular fallback on straight segments).
    fn normal_at(&self, t: f64, mode: PositionMode) -> Result<Vector> {
        Ok(self.frenet_frame_at(t, mode)?.normal)
    }

    /// Unit binormal vector `B = T × N` at `(t, mode)`.
    fn binormal_at(&self, t: f64, mode: PositionMode) -> Result<Vector> {
        Ok(self.frenet_frame_at(t, mode)?.binormal)
    }

    /// Planar curve normal (normal to the plane containing this planar edge or
    /// wire), matching upstream `Mixin1D.normal()`.
    fn normal(&self) -> Result<Vector> {
        let plane = self.common_plane(&[], TOLERANCE)?.ok_or_else(|| {
            B123dError::invalid_geometry("normal not defined for non-planar curve")
        })?;
        Ok(plane.z_dir)
    }

    /// Unsigned scalar curvature `κ >= 0.0` at `(t, mode)` (`0.0` for lines).
    fn curvature_at(&self, t: f64, mode: PositionMode) -> Result<f64> {
        Ok(self.sample_at(t, mode)?.curvature)
    }

    /// Radius of curvature `1 / κ` at `(t, mode)`, returning [`f64::INFINITY`]
    /// on straight segments or inflection points where `κ ≈ 0`.
    fn radius_of_curvature_at(&self, t: f64, mode: PositionMode) -> Result<f64> {
        Ok(self.sample_at(t, mode)?.radius_of_curvature())
    }

    /// Complete [`FrenetFrame`] `(origin, tangent, normal, binormal, curvature)`
    /// at `(t, mode)`.
    fn frenet_frame_at(&self, t: f64, mode: PositionMode) -> Result<FrenetFrame> {
        Ok(self.sample_at(t, mode)?.frenet_frame())
    }

    /// Evaluate a full [`CurveSample`] at `(t, mode)`.
    fn sample_at(&self, t: f64, mode: PositionMode) -> Result<CurveSample>;

    /// Compute the local [`Location`] frame at `(t, mode)` (upstream `^`
    /// operator), where local `+Z` aligns with the tangent and local `+X`
    /// aligns with `x_dir` (if provided) or the selected moving frame's normal.
    fn location_at(
        &self,
        t: f64,
        mode: PositionMode,
        frame_method: FrameMethod,
        x_dir: Option<Vector>,
    ) -> Result<Location> {
        let sample = self.sample_at(t, mode)?;
        if x_dir.is_some() {
            return location_from_frame(sample.frenet_frame(), x_dir);
        }
        let frame = match frame_method {
            FrameMethod::Frenet => sample.frenet_frame(),
            FrameMethod::Corrected | FrameMethod::Continuous => {
                compute_rmf_frame(self, sample.fraction)?
            }
        };
        location_from_frame(frame, None)
    }

    /// Compute [`Location`] frames at every value in `params`.
    fn locations(
        &self,
        params: &[f64],
        mode: PositionMode,
        frame_method: FrameMethod,
        x_dir: Option<Vector>,
    ) -> Result<Vec<Location>> {
        let mut out = Vec::with_capacity(params.len());
        for &p in params {
            out.push(self.location_at(p, mode, frame_method, x_dir)?);
        }
        Ok(out)
    }

    /// Sample `count` 3D points uniformly by arc length along this curve/wire.
    ///
    /// - `count == 0` returns an empty `Vec`.
    /// - `count == 1` returns `[position_at(0.5, PositionMode::Parameter)]`.
    /// - `count >= 2` includes both endpoints (`0.0` and `1.0`).
    fn sample_points(&self, count: usize) -> Result<Vec<Vector>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if count == 1 {
            return Ok(vec![self.position_at(0.5, PositionMode::Parameter)?]);
        }
        let mut pts = Vec::with_capacity(count);
        let denom = (count - 1) as f64;
        for i in 0..count {
            let frac = (i as f64) / denom;
            pts.push(self.position_at(frac, PositionMode::Parameter)?);
        }
        Ok(pts)
    }

    /// Sample `count` full [`CurveSample`]s uniformly by arc length along this
    /// curve/wire.
    fn sample_curve(&self, count: usize) -> Result<Vec<CurveSample>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if count == 1 {
            return Ok(vec![self.sample_at(0.5, PositionMode::Parameter)?]);
        }
        let mut samples = Vec::with_capacity(count);
        let denom = (count - 1) as f64;
        for i in 0..count {
            let frac = (i as f64) / denom;
            samples.push(self.sample_at(frac, PositionMode::Parameter)?);
        }
        Ok(samples)
    }

    /// Start point of this edge or wire (respecting traversal orientation).
    fn start_point(&self) -> Result<Vector> {
        self.position_at(0.0, PositionMode::Parameter)
    }

    /// End point of this edge or wire (respecting traversal orientation).
    fn end_point(&self) -> Result<Vector> {
        self.position_at(1.0, PositionMode::Parameter)
    }

    /// Center of this edge or wire according to `center_of`.
    fn center(&self, center_of: CenterOf) -> Result<Vector> {
        let occt = require_non_empty(self.as_ref())?;
        match center_of {
            CenterOf::Geometry => self.position_at(0.5, PositionMode::Parameter),
            CenterOf::Mass => {
                let props = topo_ds::shape_linear_props(occt).map_err(B123dError::occt)?;
                Ok(Vector::from(props.center_of_mass))
            }
            CenterOf::BoundingBox => Ok(self.bounding_box(None, true)?.center()),
        }
    }

    /// Axis-aligned bounding box of this edge or wire.
    fn bounding_box(&self, tolerance: Option<f64>, optimal: bool) -> Result<BoundBox> {
        let occt = require_non_empty(self.as_ref())?;
        let tol = tolerance.unwrap_or(0.0);
        let data = topo_ds::shape_bounding_box(occt, optimal, tol).map_err(B123dError::occt)?;
        Ok(BoundBox::from_bbox_data(data))
    }

    /// Find a common plane containing `self` and all shapes in `others`, or
    /// `Ok(None)` if they are non-coplanar or empty.
    fn common_plane(&self, others: &[&Shape], tolerance: f64) -> Result<Option<Plane>> {
        let mut edges = extract_edges_from_shape(self.as_ref())?;
        for other in others {
            if other.is_null() || other.is_empty() {
                return Ok(None);
            }
            edges.extend(extract_edges_from_shape(other)?);
        }
        common_plane_for_edges(&edges, tolerance)
    }

    /// Build a straight line [`Edge`] of length `length` centered at `t`
    /// (normalized fraction) lying in `plane` and perpendicular to the curve's
    /// tangent at `t`.
    fn perpendicular_line(&self, length: f64, t: f64, plane: Plane) -> Result<Edge> {
        if !length.is_finite() || length <= 0.0 {
            return Err(B123dError::invalid_argument(
                "perpendicular_line length must be positive and finite",
            ));
        }
        let start = self.position_at(t, PositionMode::Parameter)?;
        let tangent = self.tangent_at(t, PositionMode::Parameter)?;
        let local_plane = Plane::new(start, Some(tangent), plane.z_dir)?;
        let half = local_plane.y_dir * (length * 0.5);
        let p1 = start + half;
        let p2 = start - half;
        let raw = brep_builder::make_edge_two_pts(&p1.to_array(), &p2.to_array())
            .map_err(B123dError::occt)?;
        Edge::from_raw_checked(raw)
    }

    /// Hidden-line-removal projection using high-level [`ProjectionOptions`].
    fn drawing_view(&self, options: &ProjectionOptions) -> Result<DrawingViewOutput> {
        drawing_view(self.as_ref(), options)
    }

    /// Hidden-line-removal projection using an explicit OCCT [`HlrCamera`].
    fn project_to_viewport(&self, camera: &HlrCamera) -> Result<DrawingViewOutput> {
        project_to_viewport(self.as_ref(), camera)
    }

    /// Minimum Euclidean distance between `self` and `other` via
    /// `BRepExtrema_DistShapeShape`.
    fn distance_to(&self, other: &Shape) -> Result<f64> {
        let occt1 = require_non_empty(self.as_ref())?;
        let occt2 = require_non_empty(other)?;
        let extrema = hlr_extrema::ffi::extrema_dist_shape_shape(occt1, occt2, 0.0, false)
            .map_err(B123dError::occt)?;
        Ok(extrema.distance)
    }

    /// Minimum Euclidean distance between `self` and 3D `point`.
    fn distance_to_point(&self, point: impl VectorLike) -> Result<f64> {
        let occt = require_non_empty(self.as_ref())?;
        let p = point.to_vector();
        let vtx = brep_builder::make_vertex(p.x, p.y, p.z).map_err(B123dError::occt)?;
        let extrema = hlr_extrema::ffi::extrema_dist_shape_shape(occt, &vtx, 0.0, false)
            .map_err(B123dError::occt)?;
        Ok(extrema.distance)
    }

    /// Closest 3D point on `self` to `point`.
    fn closest_point(&self, point: impl VectorLike) -> Result<Vector> {
        let occt = require_non_empty(self.as_ref())?;
        let p = point.to_vector();
        let vtx = brep_builder::make_vertex(p.x, p.y, p.z).map_err(B123dError::occt)?;
        let extrema = hlr_extrema::ffi::extrema_dist_shape_shape(occt, &vtx, 0.0, false)
            .map_err(B123dError::occt)?;
        let sol = extrema.solutions.first().ok_or_else(|| {
            B123dError::invalid_geometry("failed to compute closest point on 1D shape")
        })?;
        Ok(Vector::from(sol.point1))
    }

    /// Return a copy of `self` with reversed topological orientation,
    /// preserving shape metadata.
    fn reversed(&self) -> Result<Self>;
}

// ---------------------------------------------------------------------------
// Mixin1D implementation for Edge
// ---------------------------------------------------------------------------

impl Mixin1D for Edge {
    fn length(&self) -> Result<f64> {
        let occt = require_non_empty(self.as_ref())?;
        geom::edge_length(occt).map_err(B123dError::occt)
    }

    fn is_closed(&self) -> Result<bool> {
        let occt = require_non_empty(self.as_ref())?;
        if fillet_offset::ffi::shape_analysis_edge_is_closed3d(occt) {
            return Ok(true);
        }
        let tol = topo_ds::edge_tolerance(occt)
            .unwrap_or(TOLERANCE)
            .max(TOLERANCE);
        let start = self.start_point()?;
        let end = self.end_point()?;
        Ok(start.approx_eq(end, tol))
    }

    fn geom_type(&self) -> Result<GeomType> {
        let occt = require_non_empty(self.as_ref())?;
        let raw = geom::edge_curve_type(occt).map_err(B123dError::occt)?;
        Ok(GeomType::from_occt_curve_int(raw).unwrap_or(GeomType::Other))
    }

    fn radius(&self) -> Result<f64> {
        if self.geom_type()? != GeomType::Circle {
            return Err(B123dError::invalid_geometry(
                "shape could not be reduced to a circle",
            ));
        }
        let k = self.curvature_at(0.5, PositionMode::Parameter)?;
        if !k.is_finite() || k <= ZERO_CURVATURE_EPS {
            return Err(B123dError::invalid_geometry(
                "circular edge has degenerate zero curvature",
            ));
        }
        Ok(1.0 / k)
    }

    fn param_bounds(&self) -> Result<(f64, f64)> {
        let occt = require_non_empty(self.as_ref())?;
        let [u_first, u_last] = geom::edge_curve_bounds(occt).map_err(B123dError::occt)?;
        Ok((u_first, u_last))
    }

    fn param_at(&self, t: f64, mode: PositionMode) -> Result<f64> {
        let (_, u, _) = edge_curve_and_param(self, t, mode)?;
        Ok(u)
    }

    fn closest_param_to_point(&self, point: impl VectorLike) -> Result<f64> {
        let (_, _, frac) = edge_closest_point_info(self, point.to_vector())?;
        Ok(frac)
    }

    fn position_at(&self, t: f64, mode: PositionMode) -> Result<Vector> {
        let (curve, u, _) = edge_curve_and_param(self, t, mode)?;
        let pt = geom::geom_curve_value(&curve, u).map_err(B123dError::occt)?;
        Ok(Vector::from(pt))
    }

    fn derivative_at(&self, t: f64, order: u32, mode: PositionMode) -> Result<Vector> {
        let (curve, u, _) = edge_curve_and_param(self, t, mode)?;
        let is_forward = self.is_forward()?;
        match order {
            0 => {
                let pt = geom::geom_curve_value(&curve, u).map_err(B123dError::occt)?;
                Ok(Vector::from(pt))
            }
            1 => {
                let d1 = geom::geom_curve_d1(&curve, u).map_err(B123dError::occt)?;
                let v = Vector::from(d1.d1);
                Ok(if is_forward { v } else { -v })
            }
            2 => {
                let d2 = geom::geom_curve_d2(&curve, u).map_err(B123dError::occt)?;
                Ok(Vector::from(d2.d2))
            }
            other => Err(B123dError::invalid_argument(format!(
                "derivative order {other} is not supported (supported orders: 0, 1, 2)"
            ))),
        }
    }

    fn normal(&self) -> Result<Vector> {
        let gtype = self.geom_type()?;
        if matches!(gtype, GeomType::Circle | GeomType::Ellipse) {
            let occt = require_non_empty(self.as_ref())?;
            let curve = geom::edge_geom_curve(occt).map_err(B123dError::occt)?;
            let [u_first, u_last] = geom::edge_curve_bounds(occt).map_err(B123dError::occt)?;
            let u_mid = 0.5 * (u_first + u_last);
            let d2 = geom::geom_curve_d2(&curve, u_mid).map_err(B123dError::occt)?;
            let v1 = Vector::from(d2.d1).try_normalized()?;
            let v2 = Vector::from(d2.d2);
            let n_perp = (v2 - v1 * v2.dot(v1)).try_normalized()?;
            return v1.cross(n_perp).try_normalized();
        }
        let plane = self.common_plane(&[], TOLERANCE)?.ok_or_else(|| {
            B123dError::invalid_geometry("normal not defined for non-planar edge")
        })?;
        Ok(plane.z_dir)
    }

    fn sample_at(&self, t: f64, mode: PositionMode) -> Result<CurveSample> {
        let (curve, u, frac) = edge_curve_and_param(self, t, mode)?;
        eval_edge_sample_at_param(self, &curve, u, frac)
    }

    fn start_point(&self) -> Result<Vector> {
        let occt = require_non_empty(self.as_ref())?;
        let curve = geom::edge_geom_curve(occt).map_err(B123dError::occt)?;
        let [u_first, u_last] = geom::edge_curve_bounds(occt).map_err(B123dError::occt)?;
        let u = if self.is_forward()? { u_first } else { u_last };
        let pt = geom::geom_curve_value(&curve, u).map_err(B123dError::occt)?;
        Ok(Vector::from(pt))
    }

    fn end_point(&self) -> Result<Vector> {
        let occt = require_non_empty(self.as_ref())?;
        let curve = geom::edge_geom_curve(occt).map_err(B123dError::occt)?;
        let [u_first, u_last] = geom::edge_curve_bounds(occt).map_err(B123dError::occt)?;
        let u = if self.is_forward()? { u_last } else { u_first };
        let pt = geom::geom_curve_value(&curve, u).map_err(B123dError::occt)?;
        Ok(Vector::from(pt))
    }

    fn reversed(&self) -> Result<Self> {
        let occt = require_non_empty(self.as_ref())?;
        let mut shape = Shape::from_raw(topo_ds::shape_reversed(occt));
        shape.with_meta_from(self.as_ref());
        Ok(Edge(shape))
    }
}

// ---------------------------------------------------------------------------
// Mixin1D implementation for Wire
// ---------------------------------------------------------------------------

impl Mixin1D for Wire {
    fn is_closed(&self) -> Result<bool> {
        let edges = wire_directed_edges(self)?;
        if edges.len() == 1 {
            return edges[0].is_closed();
        }
        let start = edges[0].start_point()?;
        let end = edges[edges.len() - 1].end_point()?;
        let tol = edges
            .iter()
            .filter_map(|e| topo_ds::edge_tolerance(e.as_occt()).ok())
            .fold(TOLERANCE, f64::max);
        Ok(start.approx_eq(end, tol))
    }

    fn geom_type(&self) -> Result<GeomType> {
        let _ = require_non_empty(self.as_ref())?;
        Ok(GeomType::Other)
    }

    fn radius(&self) -> Result<f64> {
        let edges = wire_directed_edges(self)?;
        edges[0].radius()
    }

    fn param_bounds(&self) -> Result<(f64, f64)> {
        let total = self.length()?;
        Ok((0.0, total))
    }

    fn param_at(&self, t: f64, mode: PositionMode) -> Result<f64> {
        let (_, _, wire_frac, total_len) = wire_locate_edge(self, t, mode)?;
        Ok(wire_frac * total_len)
    }

    fn closest_param_to_point(&self, point: impl VectorLike) -> Result<f64> {
        let p = point.to_vector();
        let edges = wire_directed_edges(self)?;
        let mut lengths = Vec::with_capacity(edges.len());
        let mut total_len = 0.0;
        for e in &edges {
            let l = e.length()?;
            lengths.push(l);
            total_len += l;
        }
        if total_len <= ENDPOINT_EPS {
            return Ok(0.0);
        }

        let mut best_dist = f64::INFINITY;
        let mut best_arc = 0.0;
        let mut cumulative = 0.0;

        for (edge, &edge_len) in edges.iter().zip(&lengths) {
            let (dist, _, local_frac) = edge_closest_point_info(edge, p)?;
            if dist < best_dist {
                best_dist = dist;
                best_arc = cumulative + local_frac * edge_len;
            }
            cumulative += edge_len;
        }

        Ok((best_arc / total_len).clamp(0.0, 1.0))
    }

    fn position_at(&self, t: f64, mode: PositionMode) -> Result<Vector> {
        let (edge, local_dist, _, _) = wire_locate_edge(self, t, mode)?;
        edge.position_at(local_dist, PositionMode::Length)
    }

    fn derivative_at(&self, t: f64, order: u32, mode: PositionMode) -> Result<Vector> {
        let (edge, local_dist, _, _) = wire_locate_edge(self, t, mode)?;
        edge.derivative_at(local_dist, order, PositionMode::Length)
    }

    fn sample_at(&self, t: f64, mode: PositionMode) -> Result<CurveSample> {
        let (edge, local_dist, wire_frac, total_len) = wire_locate_edge(self, t, mode)?;
        let mut sample = edge.sample_at(local_dist, PositionMode::Length)?;
        sample.fraction = wire_frac;
        sample.parameter = wire_frac * total_len;
        Ok(sample)
    }

    fn start_point(&self) -> Result<Vector> {
        let edges = wire_directed_edges(self)?;
        edges[0].start_point()
    }

    fn end_point(&self) -> Result<Vector> {
        let edges = wire_directed_edges(self)?;
        edges[edges.len() - 1].end_point()
    }

    fn reversed(&self) -> Result<Self> {
        let occt = require_non_empty(self.as_ref())?;
        let mut shape = Shape::from_raw(topo_ds::shape_reversed(occt));
        shape.with_meta_from(self.as_ref());
        Ok(Wire(shape))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI};

    use super::*;

    const EPS: f64 = 1e-6;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {actual} to be within {tol} of {expected} (diff = {})",
            (actual - expected).abs()
        );
    }

    fn make_line_edge(p1: [f64; 3], p2: [f64; 3]) -> Edge {
        Edge::from_raw_checked(brep_builder::make_edge_two_pts(&p1, &p2).unwrap()).unwrap()
    }

    fn make_circle_edge(origin: [f64; 3], radius: f64, angle1: f64, angle2: f64) -> Edge {
        Edge::from_raw_checked(
            brep_builder::make_edge_circle(
                &origin,
                &[0.0, 0.0, 1.0],
                &[1.0, 0.0, 0.0],
                radius,
                angle1,
                angle2,
            )
            .unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn line_edge_evaluation() {
        let edge = make_line_edge([0.0, 0.0, 0.0], [10.0, 0.0, 0.0]);

        assert_eq!(edge.dim(), 1);
        assert_eq!(edge.volume(), 0.0);
        assert_close(edge.length().unwrap(), 10.0, EPS);
        assert!(!edge.is_closed().unwrap());
        assert!(edge.is_forward().unwrap());
        assert_eq!(edge.geom_type().unwrap(), GeomType::Line);
        assert!(edge.radius().is_err());

        let (u0, u1) = edge.param_bounds().unwrap();
        assert_close(u1 - u0, 10.0, EPS);

        assert!(edge.start_point().unwrap().approx_eq(Vector::ZERO, EPS));
        assert!(edge
            .end_point()
            .unwrap()
            .approx_eq(Vector::new(10.0, 0.0, 0.0), EPS));

        // Position in Parameter vs Length mode.
        assert!(edge
            .position_at(0.25, PositionMode::Parameter)
            .unwrap()
            .approx_eq(Vector::new(2.5, 0.0, 0.0), EPS));
        assert!(edge
            .position_at(7.5, PositionMode::Length)
            .unwrap()
            .approx_eq(Vector::new(7.5, 0.0, 0.0), EPS));

        // Tangent, normal, curvature, and radius of curvature.
        let tan = edge.tangent_at(0.5, PositionMode::Parameter).unwrap();
        assert!(tan.approx_eq(Vector::X, EPS));
        assert_close(
            edge.tangent_angle_at(0.5, PositionMode::Parameter, Plane::XY)
                .unwrap(),
            0.0,
            1e-5,
        );
        let normal = edge.normal_at(0.5, PositionMode::Parameter).unwrap();
        assert_close(normal.length(), 1.0, EPS);
        assert_close(normal.dot(tan), 0.0, EPS);
        assert_close(
            edge.curvature_at(0.5, PositionMode::Parameter).unwrap(),
            0.0,
            EPS,
        );
        assert!(edge
            .radius_of_curvature_at(0.5, PositionMode::Parameter)
            .unwrap()
            .is_infinite());

        // Location frame: local +Z matches curve tangent.
        let loc = edge
            .location_at(0.5, PositionMode::Parameter, FrameMethod::Frenet, None)
            .unwrap();
        assert!(loc.position.approx_eq(Vector::new(5.0, 0.0, 0.0), EPS));
        assert!(loc.z_axis().direction.approx_eq(Vector::X, EPS));

        // Explicit x_dir override on location_at.
        let loc_custom = edge
            .location_at(
                0.5,
                PositionMode::Parameter,
                FrameMethod::Frenet,
                Some(Vector::Z),
            )
            .unwrap();
        assert!(loc_custom.x_axis().direction.approx_eq(Vector::Z, EPS));
        assert!(loc_custom.z_axis().direction.approx_eq(Vector::X, EPS));
        // x_dir parallel to tangent must fail.
        assert!(edge
            .location_at(
                0.5,
                PositionMode::Parameter,
                FrameMethod::Frenet,
                Some(Vector::X),
            )
            .is_err());

        // Sampling, center, bounding box, distance, and param_at_point.
        let pts = edge.sample_points(5).unwrap();
        assert_eq!(pts.len(), 5);
        assert!(pts[0].approx_eq(Vector::ZERO, EPS));
        assert!(pts[2].approx_eq(Vector::new(5.0, 0.0, 0.0), EPS));
        assert!(pts[4].approx_eq(Vector::new(10.0, 0.0, 0.0), EPS));

        assert!(edge
            .center(CenterOf::Geometry)
            .unwrap()
            .approx_eq(Vector::new(5.0, 0.0, 0.0), EPS));
        assert!(edge
            .center(CenterOf::Mass)
            .unwrap()
            .approx_eq(Vector::new(5.0, 0.0, 0.0), EPS));
        let bbox = edge.bounding_box(None, true).unwrap();
        assert_close(bbox.xmin, 0.0, EPS);
        assert_close(bbox.xmax, 10.0, EPS);

        assert_close(edge.distance_to_point((3.0, 4.0, 0.0)).unwrap(), 4.0, EPS);
        assert!(edge
            .closest_point((3.0, 4.0, 0.0))
            .unwrap()
            .approx_eq(Vector::new(3.0, 0.0, 0.0), EPS));
        assert_close(edge.param_at_point((3.0, 0.0, 0.0)).unwrap(), 0.3, EPS);
        assert!(edge.param_at_point((3.0, 1.0, 0.0)).is_err());

        // Perpendicular line in XY plane.
        let perp = edge.perpendicular_line(4.0, 0.5, Plane::XY).unwrap();
        assert_close(perp.length().unwrap(), 4.0, EPS);
        assert!(perp
            .center(CenterOf::Geometry)
            .unwrap()
            .approx_eq(Vector::new(5.0, 0.0, 0.0), EPS));
        assert_close(
            perp.tangent_at(0.5, PositionMode::Parameter)
                .unwrap()
                .dot(Vector::X),
            0.0,
            EPS,
        );
    }

    #[test]
    fn reversed_edge_evaluation() {
        let edge = make_line_edge([0.0, 0.0, 0.0], [10.0, 0.0, 0.0]);
        let rev = edge.reversed().unwrap();

        assert!(!rev.is_forward().unwrap());
        assert_close(rev.length().unwrap(), 10.0, EPS);
        assert!(rev
            .start_point()
            .unwrap()
            .approx_eq(Vector::new(10.0, 0.0, 0.0), EPS));
        assert!(rev.end_point().unwrap().approx_eq(Vector::ZERO, EPS));
        assert!(rev
            .position_at(0.25, PositionMode::Parameter)
            .unwrap()
            .approx_eq(Vector::new(7.5, 0.0, 0.0), EPS));
        assert!(rev
            .tangent_at(0.5, PositionMode::Parameter)
            .unwrap()
            .approx_eq(-Vector::X, EPS));
        assert_close(rev.param_at_point((2.5, 0.0, 0.0)).unwrap(), 0.75, EPS);
    }

    #[test]
    fn circle_edge_evaluation() {
        let radius = 5.0;
        let center = [1.0, 2.0, 0.0];
        let full = make_circle_edge(center, radius, 0.0, 2.0 * PI);
        let arc = make_circle_edge(center, radius, 0.0, FRAC_PI_2);

        assert!(full.is_closed().unwrap());
        assert!(!arc.is_closed().unwrap());
        assert_eq!(full.geom_type().unwrap(), GeomType::Circle);
        assert_close(full.length().unwrap(), 2.0 * PI * radius, 1e-5);
        assert_close(arc.length().unwrap(), FRAC_PI_2 * radius, 1e-5);
        assert_close(full.radius().unwrap(), radius, 1e-5);
        assert_close(arc.radius().unwrap(), radius, 1e-5);

        // At t = 0.0 on the arc: point = (1 + 5, 2, 0), tangent = +Y, normal = -X, binormal = +Z.
        let frame0 = arc.frenet_frame_at(0.0, PositionMode::Parameter).unwrap();
        assert!(frame0.origin.approx_eq(Vector::new(6.0, 2.0, 0.0), EPS));
        assert!(frame0.tangent.approx_eq(Vector::Y, EPS));
        assert!(frame0.normal.approx_eq(-Vector::X, EPS));
        assert!(frame0.binormal.approx_eq(Vector::Z, EPS));
        assert_close(frame0.curvature, 1.0 / radius, 1e-5);
        assert_close(frame0.radius_of_curvature(), radius, 1e-5);

        // Planar normal of a circle in XY is +Z.
        assert!(full.normal().unwrap().approx_eq(Vector::Z, EPS));

        // Midpoint of quarter arc is at 45 degrees.
        let s45 = radius * std::f64::consts::FRAC_1_SQRT_2;
        assert!(arc
            .position_at(0.5, PositionMode::Parameter)
            .unwrap()
            .approx_eq(Vector::new(1.0 + s45, 2.0 + s45, 0.0), 1e-5));

        // Corrected / RMF locations along the arc remain smooth and right-handed.
        let locs = arc
            .locations(
                &[0.0, 0.5, 1.0],
                PositionMode::Parameter,
                FrameMethod::Corrected,
                None,
            )
            .unwrap();
        assert_eq!(locs.len(), 3);
        assert!(locs[0].z_axis().direction.approx_eq(Vector::Y, EPS));
        assert!(locs[2].z_axis().direction.approx_eq(-Vector::X, EPS));
    }

    #[test]
    fn wire_evaluation_and_reversal() {
        let open_pts = [0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 10.0, 10.0, 0.0];
        let wire =
            Wire::from_raw_checked(brep_builder::make_polygon(&open_pts, false).unwrap()).unwrap();

        assert!(!wire.is_closed().unwrap());
        assert!(wire.is_forward().unwrap());
        assert_close(wire.length().unwrap(), 20.0, EPS);
        assert!(wire.start_point().unwrap().approx_eq(Vector::ZERO, EPS));
        assert!(wire
            .end_point()
            .unwrap()
            .approx_eq(Vector::new(10.0, 10.0, 0.0), EPS));

        assert!(wire
            .position_at(0.25, PositionMode::Parameter)
            .unwrap()
            .approx_eq(Vector::new(5.0, 0.0, 0.0), EPS));
        assert!(wire
            .position_at(0.75, PositionMode::Parameter)
            .unwrap()
            .approx_eq(Vector::new(10.0, 5.0, 0.0), EPS));
        assert!(wire
            .tangent_at(0.25, PositionMode::Parameter)
            .unwrap()
            .approx_eq(Vector::X, EPS));
        assert!(wire
            .tangent_at(0.75, PositionMode::Parameter)
            .unwrap()
            .approx_eq(Vector::Y, EPS));

        // Common plane of XY wire has z_dir parallel to Z.
        let pln = wire.common_plane(&[], TOLERANCE).unwrap().unwrap();
        assert_close(pln.z_dir.z.abs(), 1.0, EPS);
        assert_close(wire.param_at_point((10.0, 5.0, 0.0)).unwrap(), 0.75, EPS);

        // Reversed wire traverses (10,10,0) -> (10,0,0) -> (0,0,0).
        let rev = wire.reversed().unwrap();
        assert!(!rev.is_forward().unwrap());
        assert!(rev
            .start_point()
            .unwrap()
            .approx_eq(Vector::new(10.0, 10.0, 0.0), EPS));
        assert!(rev.end_point().unwrap().approx_eq(Vector::ZERO, EPS));
        assert!(rev
            .position_at(0.25, PositionMode::Parameter)
            .unwrap()
            .approx_eq(Vector::new(10.0, 5.0, 0.0), EPS));
        assert!(rev
            .tangent_at(0.25, PositionMode::Parameter)
            .unwrap()
            .approx_eq(-Vector::Y, EPS));

        // Closed rectangular wire.
        let sq_pts = [
            0.0, 0.0, 0.0, //
            4.0, 0.0, 0.0, //
            4.0, 4.0, 0.0, //
            0.0, 4.0, 0.0, //
        ];
        let square =
            Wire::from_raw_checked(brep_builder::make_polygon(&sq_pts, true).unwrap()).unwrap();
        assert!(square.is_closed().unwrap());
        assert_close(square.length().unwrap(), 16.0, EPS);

        // Distance between wire and translated edge.
        let far_edge = make_line_edge([0.0, 0.0, 3.0], [4.0, 0.0, 3.0]);
        assert_close(square.distance_to(far_edge.as_ref()).unwrap(), 3.0, EPS);
    }

    #[test]
    fn hlr_projection_on_box() {
        let box_shape =
            Shape::from_raw_checked(brep_builder::make_box(10.0, 10.0, 10.0).unwrap()).unwrap();

        // Isometric viewpoint looking at box center (5, 5, 5):
        // a cube has 12 edges -> 9 visible and 3 hidden.
        let opts = ProjectionOptions::new((100.0, 100.0, 100.0));
        let view = drawing_view(&box_shape, &opts).unwrap();
        assert_eq!(view.visible.len(), 9);
        assert_eq!(view.hidden.len(), 3);

        for edge in &view.visible {
            assert!(edge.length().unwrap() > TOLERANCE);
        }
        for edge in &view.hidden {
            assert!(edge.length().unwrap() > TOLERANCE);
        }

        // Direct HlrCamera helper (`project_to_viewport`) matches `drawing_view`.
        let camera = opts.to_hlr_camera(Vector::new(5.0, 5.0, 5.0)).unwrap();
        let direct = project_to_viewport(&box_shape, &camera).unwrap();
        assert_eq!(direct.visible.len(), 9);
        assert_eq!(direct.hidden.len(), 3);
    }

    #[test]
    fn null_shape_returns_errors() {
        let null_edge = Edge::null();
        assert!(null_edge.length().is_err());
        assert!(null_edge.is_closed().is_err());
        assert!(null_edge.position_at(0.5, PositionMode::Parameter).is_err());
        assert!(project_to_viewport(null_edge.as_ref(), &HlrCamera::default()).is_err());

        let null_wire = Wire::null();
        assert!(null_wire.length().is_err());
        assert!(null_wire.is_closed().is_err());
        assert!(null_wire.start_point().is_err());
    }
}
