//! Topology and modeling operations on [`Wire`], backed by OCCT 8.0.2.
//!
//! Complements `impl Mixin1D for Wire` (in [`crate::one_d::mixin_1d`]) without
//! duplicating trait implementations, and delegates 2D corner fillets/chamfers
//! to [`crate::one_d::wire_fillet`].

use std::collections::HashSet;

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{GeomType, Keep, Kind, ShapeOrientation, ShapeType};
use b123d_core::geometry::{BoundBox, Matrix, Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::common;
use b123d_occt_sys::{brep_algo, brep_builder, fillet_offset, geom, shape_clean_gordon, topo_ds};

use crate::one_d::mixin_1d::Mixin1D;
use crate::one_d::wire_fillet;
use crate::shape_core::{default_bool_opts, extract_subshapes};
use crate::types::{Edge, Face, Shape, ShapeList, Vertex, Wire};

/// Minimum non-degenerate edge length threshold.
const EDGE_EPS: f64 = 1e-12;

/// Default tolerance used when chaining or matching coincident endpoints.
const CHAIN_TOL: f64 = TOLERANCE * 10.0;

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn require_non_empty_wire(wire: &Wire) -> Result<&b123d_occt_sys::OcctShape> {
    if wire.is_null() {
        return Err(B123dError::NullShape);
    }
    if wire.is_empty() {
        return Err(B123dError::InvalidGeometry("wire is empty".to_owned()));
    }
    Ok(wire.as_occt())
}

fn matrix_to_row_major(mat: &Matrix) -> [f64; 16] {
    let m = &mat.data;
    [
        m[(0, 0)],
        m[(0, 1)],
        m[(0, 2)],
        m[(0, 3)],
        m[(1, 0)],
        m[(1, 1)],
        m[(1, 2)],
        m[(1, 3)],
        m[(2, 0)],
        m[(2, 1)],
        m[(2, 2)],
        m[(2, 3)],
        m[(3, 0)],
        m[(3, 1)],
        m[(3, 2)],
        m[(3, 3)],
    ]
}

fn translation_matrix(delta: Vector) -> [f64; 16] {
    [
        1.0, 0.0, 0.0, delta.x, 0.0, 1.0, 0.0, delta.y, 0.0, 0.0, 1.0, delta.z, 0.0, 0.0, 0.0, 1.0,
    ]
}

fn vertex_position(v: &Vertex) -> Result<Vector> {
    let pt = topo_ds::vertex_point(v.try_as_occt()?).map_err(B123dError::occt)?;
    Ok(Vector::from(pt))
}

/// Replace any `GeomType::Offset` edges in `wire` with BSpline approximations
/// so the output can be exported cleanly (e.g. to STEP), matching upstream
/// issue #1073.
fn convert_offset_edges_to_bspline(wire: &Wire) -> Result<Wire> {
    let edges = wire.ordered_edges()?;
    let mut modified = false;
    let mut out_edges = Vec::with_capacity(edges.len());

    for edge in edges {
        if edge.geom_type()? == GeomType::Offset {
            let occt = edge.as_occt();
            if let (Ok(curve), Ok([u0, u1])) =
                (geom::edge_geom_curve(occt), geom::edge_curve_bounds(occt))
            {
                if let Ok(bspline) = shape_clean_gordon::curve_to_bspline(&curve) {
                    let (bu0, bu1) = match (
                        geom::geom_curve_first_param(&bspline),
                        geom::geom_curve_last_param(&bspline),
                    ) {
                        (Ok(bf), Ok(bl)) if u0 >= bf - 1e-9 && u1 <= bl + 1e-9 => (u0, u1),
                        (Ok(bf), Ok(bl)) => (bf, bl),
                        _ => (u0, u1),
                    };
                    if let Ok(raw_edge) = brep_builder::make_edge_from_curve(&bspline, bu0, bu1) {
                        let oriented = if edge.shape_orientation() == ShapeOrientation::Reversed {
                            topo_ds::shape_reversed(&raw_edge)
                        } else {
                            raw_edge
                        };
                        out_edges.push(Edge::from_raw_checked(oriented)?);
                        modified = true;
                        continue;
                    }
                }
            }
        }
        out_edges.push(edge);
    }

    if !modified {
        return Ok(wire.clone());
    }
    let mut rebuilt = Wire::make_wire(&out_edges)?;
    rebuilt.with_meta_from(wire);
    Ok(rebuilt)
}

/// Unwrap an OCCT offset result shape (which may be a `Wire`, `Edge`, or
/// `Compound` of wires/edges) into a single [`Wire`].
fn extract_primary_wire(
    raw: b123d_occt_sys::cxx::UniquePtr<b123d_occt_sys::OcctShape>,
) -> Result<Wire> {
    let shape = Shape::from_raw_checked(raw)?;
    match shape.shape_type() {
        ShapeType::Wire => Ok(Wire(shape)),
        ShapeType::Edge => Wire::make_wire(&[Edge(shape)]),
        ShapeType::Compound => {
            let wires = extract_subshapes(&shape, ShapeType::Wire)?;
            if let Some(first) = wires.into_iter().next() {
                return Ok(Wire(first));
            }
            let edges: Vec<Edge> = extract_subshapes(&shape, ShapeType::Edge)?
                .into_iter()
                .map(Edge)
                .collect();
            if edges.is_empty() {
                return Err(B123dError::offset_failure(
                    "offset produced no wires or edges",
                ));
            }
            let combined = Wire::combine_edges(&edges, CHAIN_TOL)?;
            combined
                .into_iter()
                .next()
                .ok_or_else(|| B123dError::offset_failure("offset produced no wire"))
        }
        other => Err(B123dError::topology_mismatch("Wire", other.to_string())),
    }
}

/// Extract wires from an arbitrary split/section result shape.
fn extract_wires_from_shape(shape: &Shape, tol: f64) -> Result<ShapeList<Wire>> {
    if shape.is_null() || shape.is_empty() {
        return Ok(ShapeList::new());
    }
    match shape.shape_type() {
        ShapeType::Wire => Ok(ShapeList::from(vec![Wire(shape.clone())])),
        ShapeType::Edge => Ok(ShapeList::from(vec![Wire::make_wire(&[Edge(
            shape.clone(),
        )])?])),
        ShapeType::Compound => {
            let wire_shapes = extract_subshapes(shape, ShapeType::Wire)?;
            if !wire_shapes.is_empty() {
                return Ok(ShapeList::from(
                    wire_shapes.into_iter().map(Wire).collect::<Vec<_>>(),
                ));
            }
            let edges: Vec<Edge> = extract_subshapes(shape, ShapeType::Edge)?
                .into_iter()
                .map(Edge)
                .collect();
            if edges.is_empty() {
                return Ok(ShapeList::new());
            }
            Wire::combine_edges(&edges, tol)
        }
        _ => Ok(ShapeList::new()),
    }
}

/// Project `bbox` corners onto `dir_unit`, returning `(min_t, max_t)`.
fn bbox_extent_along(bbox: &BoundBox, dir_unit: Vector) -> (f64, f64) {
    let xs = [bbox.xmin, bbox.xmax];
    let ys = [bbox.ymin, bbox.ymax];
    let zs = [bbox.zmin, bbox.zmax];
    let mut min_t = f64::INFINITY;
    let mut max_t = f64::NEG_INFINITY;
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                let t = Vector::new(x, y, z).dot(dir_unit);
                min_t = min_t.min(t);
                max_t = max_t.max(t);
            }
        }
    }
    (min_t, max_t)
}

/// Chain `edges` head-to-tail in wire traversal order, preserving order when
/// already chained.
fn chain_edges_in_order(edges: Vec<Edge>) -> Result<Vec<Edge>> {
    if edges.len() <= 1 {
        return Ok(edges);
    }

    let mut endpoints = Vec::with_capacity(edges.len());
    for e in &edges {
        endpoints.push((e.start_point()?, e.end_point()?));
    }

    let already_chained =
        (0..edges.len() - 1).all(|i| endpoints[i].1.approx_eq(endpoints[i + 1].0, CHAIN_TOL));
    if already_chained {
        return Ok(edges);
    }

    let mut used = vec![false; edges.len()];
    let mut ordered = Vec::with_capacity(edges.len());
    used[0] = true;
    ordered.push(edges[0].clone());
    let mut tail = endpoints[0].1;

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
                ordered.push(edges[idx].reversed()?);
                tail = endpoints[idx].0;
            } else {
                ordered.push(edges[idx].clone());
                tail = endpoints[idx].1;
            }
        }
    }

    Ok(ordered)
}

/// Trim a single [`Edge`] to the local arc-length sub-interval `[d0, d1]`.
fn trim_edge_by_length(edge: &Edge, d0: f64, d1: f64, edge_len: f64) -> Result<Option<Edge>> {
    let occt = edge.try_as_occt()?;
    let [u_first, u_last] = geom::edge_curve_bounds(occt).map_err(B123dError::occt)?;
    let curve = geom::edge_geom_curve(occt).map_err(B123dError::occt)?;
    let is_forward = edge.is_forward()?;

    let (geom_d0, geom_d1) = if is_forward {
        (d0.clamp(0.0, edge_len), d1.clamp(0.0, edge_len))
    } else {
        (
            (edge_len - d1).clamp(0.0, edge_len),
            (edge_len - d0).clamp(0.0, edge_len),
        )
    };

    if (geom_d1 - geom_d0) <= EDGE_EPS {
        return Ok(None);
    }

    let u0 = if geom_d0 <= EDGE_EPS {
        u_first
    } else if (edge_len - geom_d0) <= EDGE_EPS {
        u_last
    } else {
        geom::geom_curve_param_at_length(&curve, geom_d0, u_first).map_err(B123dError::occt)?
    };
    let u1 = if geom_d1 <= EDGE_EPS {
        u_first
    } else if (edge_len - geom_d1) <= EDGE_EPS {
        u_last
    } else {
        geom::geom_curve_param_at_length(&curve, geom_d1, u_first).map_err(B123dError::occt)?
    };

    let (lo, hi) = if u0 <= u1 { (u0, u1) } else { (u1, u0) };
    if (hi - lo) <= EDGE_EPS {
        return Ok(None);
    }

    let raw = brep_builder::make_edge_from_curve(&curve, lo, hi).map_err(B123dError::occt)?;
    let oriented = if is_forward {
        raw
    } else {
        topo_ds::shape_reversed(&raw)
    };
    let trimmed = Edge::from_raw_checked(oriented)?;
    if trimmed.length()? <= EDGE_EPS {
        return Ok(None);
    }
    Ok(Some(trimmed))
}

// ---------------------------------------------------------------------------
// Wire inherent methods
// ---------------------------------------------------------------------------

impl Wire {
    /// Return all unique edges in this wire in connection order (appending any
    /// remaining branch edges for non-manifold wires).
    ///
    /// Each returned edge records `self` in its `topo_path`.
    pub fn edges(&self) -> Result<ShapeList<Edge>> {
        if self.is_null() {
            return Err(B123dError::NullShape);
        }
        if self.is_empty() {
            return Ok(ShapeList::new());
        }

        let occt = self.as_occt();
        let mut seen = HashSet::new();
        let mut out = Vec::new();

        // Direct children follow TopoDS_Wire edge sequence.
        let n_direct = topo_ds::compound_nb_children(occt);
        for i in 0..n_direct {
            let raw = topo_ds::compound_get_child(occt, i).map_err(B123dError::occt)?;
            if raw.is_null() || topo_ds::shape_type(&raw) != ShapeType::Edge.to_occt_int() {
                continue;
            }
            let hash = topo_ds::shape_hash_code(&raw);
            if seen.insert(hash) {
                let mut edge = Edge::from_raw(raw);
                edge.set_extracted_from(self.as_ref());
                out.push(edge);
            }
        }

        // Catch any edges skipped by direct iteration (e.g. branching wires).
        let explored = topo_ds::shape_explore(
            occt,
            ShapeType::Edge.to_occt_int(),
            ShapeType::Shape.to_occt_int(),
        )
        .map_err(B123dError::occt)?;
        let n_all = topo_ds::compound_nb_children(&explored);
        for i in 0..n_all {
            let raw = topo_ds::compound_get_child(&explored, i).map_err(B123dError::occt)?;
            if raw.is_null() {
                continue;
            }
            let hash = topo_ds::shape_hash_code(&raw);
            if seen.insert(hash) {
                let mut edge = Edge::from_raw(raw);
                edge.set_extracted_from(self.as_ref());
                out.push(edge);
            }
        }

        Ok(ShapeList::from(out))
    }

    /// Return all unique vertices in this wire.
    ///
    /// Each returned vertex records `self` in its `topo_path`.
    pub fn vertices(&self) -> Result<ShapeList<Vertex>> {
        if self.is_null() {
            return Err(B123dError::NullShape);
        }
        if self.is_empty() {
            return Ok(ShapeList::new());
        }
        let raw_verts = extract_subshapes(self, ShapeType::Vertex)?;
        Ok(ShapeList::from(
            raw_verts.into_iter().map(Vertex).collect::<Vec<_>>(),
        ))
    }

    /// Return the edges of this wire chained head-to-tail along the wire's
    /// traversal direction (honoring [`Mixin1D::is_forward`]).
    pub fn ordered_edges(&self) -> Result<ShapeList<Edge>> {
        if self.is_null() {
            return Err(B123dError::NullShape);
        }
        if self.is_empty() {
            return Ok(ShapeList::new());
        }

        let is_forward = self.is_forward()?;
        let forward_raw = if is_forward {
            None
        } else {
            Some(topo_ds::shape_reversed(self.as_occt()))
        };
        let iter_shape = match forward_raw.as_ref().and_then(|p| p.as_ref()) {
            Some(rev) => rev,
            None => self.as_occt(),
        };

        let count = topo_ds::compound_nb_children(iter_shape);
        let mut edges = Vec::with_capacity(count);
        for i in 0..count {
            let raw = topo_ds::compound_get_child(iter_shape, i).map_err(B123dError::occt)?;
            if raw.is_null() || topo_ds::shape_type(&raw) != ShapeType::Edge.to_occt_int() {
                continue;
            }
            if fillet_offset::ffi::shape_analysis_edge_has_curve3d(&raw) {
                let mut e = Edge::from_raw(raw);
                e.set_extracted_from(self.as_ref());
                edges.push(e);
            }
        }

        let mut ordered = chain_edges_in_order(edges)?;
        if !is_forward {
            ordered.reverse();
            for edge in &mut ordered {
                let mut rev = edge.reversed()?;
                rev.set_extracted_from(self.as_ref());
                *edge = rev;
            }
        }

        Ok(ShapeList::from(ordered))
    }

    /// Return the vertices of this wire in traversal order along
    /// [`Self::ordered_edges`].
    ///
    /// Closed wires do not duplicate the closing start/end vertex.
    pub fn ordered_vertices(&self) -> Result<ShapeList<Vertex>> {
        let edges = self.ordered_edges()?;
        if edges.is_empty() {
            return Ok(ShapeList::new());
        }

        let all_verts = self.vertices()?;
        let mut vert_pts = Vec::with_capacity(all_verts.len());
        for v in &all_verts {
            vert_pts.push(vertex_position(v)?);
        }

        let find_vertex = |pos: Vector| -> Result<Vertex> {
            let mut best: Option<(f64, usize)> = None;
            for (i, &vp) in vert_pts.iter().enumerate() {
                let d = (vp - pos).length();
                if best.is_none_or(|(bd, _)| d < bd) {
                    best = Some((d, i));
                }
            }
            match best {
                Some((d, i)) if d <= CHAIN_TOL => Ok(all_verts[i].clone()),
                _ => {
                    let raw =
                        brep_builder::make_vertex(pos.x, pos.y, pos.z).map_err(B123dError::occt)?;
                    let mut v = Vertex::from_raw_checked(raw)?;
                    v.set_extracted_from(self.as_ref());
                    Ok(v)
                }
            }
        };

        let closed = self.is_closed()?;
        let mut out = Vec::with_capacity(edges.len() + if closed { 0 } else { 1 });
        for edge in &edges {
            out.push(find_vertex(edge.start_point()?)?);
        }
        if !closed {
            out.push(find_vertex(edges[edges.len() - 1].end_point()?)?);
        }

        Ok(ShapeList::from(out))
    }

    /// Returns `true` if the wire's start and end points coincide.
    #[inline]
    pub fn is_closed(&self) -> Result<bool> {
        <Self as Mixin1D>::is_closed(self)
    }

    /// Returns `true` if no vertex in the wire has degree greater than `2`
    /// (i.e. no branching / T-junctions).
    pub fn is_manifold(&self) -> Result<bool> {
        let _ = require_non_empty_wire(self)?;
        let edges = self.edges()?;
        if edges.is_empty() {
            return Ok(false);
        }
        if edges.len() == 1 {
            return Ok(true);
        }

        // Cluster endpoint positions within tolerance and count incident edges.
        let mut nodes: Vec<(Vector, usize)> = Vec::new();
        let mut add_endpoint = |p: Vector| {
            if let Some((_, deg)) = nodes.iter_mut().find(|(np, _)| np.approx_eq(p, CHAIN_TOL)) {
                *deg += 1;
            } else {
                nodes.push((p, 1));
            }
        };

        for edge in &edges {
            if edge.is_closed().unwrap_or(false) {
                let p = edge.start_point()?;
                add_endpoint(p);
                add_endpoint(p);
            } else {
                add_endpoint(edge.start_point()?);
                add_endpoint(edge.end_point()?);
            }
        }

        Ok(nodes.iter().all(|&(_, deg)| deg <= 2))
    }

    /// Returns `true` if all edges of this wire lie on a common plane within
    /// `tolerance`.
    pub fn is_planar(&self, tolerance: f64) -> Result<bool> {
        let _ = require_non_empty_wire(self)?;
        if !tolerance.is_finite() || tolerance < 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "is_planar: tolerance must be finite and non-negative, got {tolerance}"
            )));
        }
        let tol = if tolerance == 0.0 {
            TOLERANCE
        } else {
            tolerance
        };
        Ok(self.common_plane(&[], tol)?.is_some())
    }

    /// Return the unit normal of the plane containing this planar wire.
    #[inline]
    pub fn normal(&self) -> Result<Vector> {
        <Self as Mixin1D>::normal(self)
    }

    /// Offset this planar wire by signed distance `amount` in its plane.
    ///
    /// - `kind`: corner transition style (`Arc`, `Tangent`, or `Intersection`).
    /// - `closed`: whether to produce a closed offset loop.
    /// - Converts any resulting `GeomType::Offset` curves to B-splines for
    ///   broad CAD interoperability (use [`Self::offset_2d_with_options`] to
    ///   opt out).
    pub fn offset_2d(&self, amount: f64, kind: Kind, closed: bool) -> Result<Wire> {
        self.offset_2d_with_options(amount, kind, closed, true)
    }

    /// Offset this planar wire with explicit control over whether offset
    /// curves are fitted to B-splines (`as_bspline`).
    pub fn offset_2d_with_options(
        &self,
        amount: f64,
        kind: Kind,
        closed: bool,
        as_bspline: bool,
    ) -> Result<Wire> {
        let _ = require_non_empty_wire(self)?;
        if !amount.is_finite() {
            return Err(B123dError::invalid_argument(format!(
                "offset_2d: amount must be finite, got {amount}"
            )));
        }
        if amount.abs() <= EDGE_EPS {
            return Ok(Wire(self.0.deep_copy()?));
        }

        let plane = self
            .common_plane(&[], TOLERANCE)?
            .ok_or_else(|| B123dError::offset_failure("offset_2d requires a planar wire"))?;
        let is_xy = plane.z_dir.approx_eq(Vector::Z, TOLERANCE)
            && plane.origin.z.abs() <= TOLERANCE
            && plane.x_dir.approx_eq(Vector::X, TOLERANCE);

        let local_wire = if is_xy {
            Wire(self.0.clone())
        } else {
            let fwd = matrix_to_row_major(&plane.forward_transform());
            let raw = brep_builder::transform_shape(self.as_occt(), &fwd, true)
                .map_err(B123dError::occt)?;
            Wire::from_raw_checked(raw)?
        };

        let join_u8 = kind.to_occt_int() as u8;
        let res_ptr = fillet_offset::ffi::make_offset_2d_wire(
            local_wire.as_occt(),
            amount,
            0.0,
            join_u8,
            !closed,
            false,
        )
        .map_err(|e| B123dError::offset_failure(e.to_string()))?;
        let algo_res = brep_algo::AlgoResult::from_raw(res_ptr);
        let offset_local = extract_primary_wire(algo_res.shape)?;

        let mut result = if is_xy {
            offset_local
        } else {
            let rev = matrix_to_row_major(&plane.reverse_transform());
            let raw = brep_builder::transform_shape(offset_local.as_occt(), &rev, true)
                .map_err(B123dError::occt)?;
            Wire::from_raw_checked(raw)?
        };

        if as_bspline {
            result = convert_offset_edges_to_bspline(&result)?;
        }

        result.with_meta_from(self);
        Ok(result)
    }

    /// Fillet the specified `vertices` of this wire with circular `radius`,
    /// delegating to [`wire_fillet::fillet_wire_vertices`].
    #[inline]
    pub fn fillet_2d(&self, radius: f64, vertices: &[Vertex]) -> Result<Wire> {
        wire_fillet::fillet_wire_vertices(self, vertices, radius)
    }

    /// Chamfer the specified `vertices` of this wire, delegating to
    /// [`wire_fillet::chamfer_wire_vertices`].
    ///
    /// Supports symmetric (`length2 = None, angle = None`), asymmetric
    /// (`length2 = Some(d2)`), and distance-angle (`angle = Some(deg)`).
    #[inline]
    pub fn chamfer_2d(
        &self,
        vertices: &[Vertex],
        length: f64,
        length2: Option<f64>,
        angle: Option<f64>,
    ) -> Result<Wire> {
        wire_fillet::chamfer_wire_vertices(self, vertices, length, length2, angle)
    }

    /// Chamfer the specified `vertices` of this wire with an optional
    /// `reference` edge along which `length` is measured.
    #[inline]
    pub fn chamfer_2d_with_reference(
        &self,
        vertices: &[Vertex],
        length: f64,
        length2: Option<f64>,
        angle: Option<f64>,
        reference: Option<&Edge>,
    ) -> Result<Wire> {
        wire_fillet::chamfer_wire_vertices_with_reference(
            self, vertices, length, length2, angle, reference,
        )
    }

    /// Stitch `self` and `other` into a single connected [`Wire`].
    pub fn stitch(&self, other: &Wire) -> Result<Wire> {
        let _ = require_non_empty_wire(self)?;
        let _ = require_non_empty_wire(other)?;

        let mut edges: Vec<Edge> = self.edges()?.into_vec();
        edges.extend(other.edges()?.into_vec());
        let mut stitched = Wire::make_wire_sequenced(&edges, true)?;
        stitched.with_meta_from(self);
        Ok(stitched)
    }

    /// Close an open wire by adding a straight line segment from its end point
    /// back to its start point. Returns a clone unchanged if already closed.
    pub fn close(&self) -> Result<Wire> {
        let _ = require_non_empty_wire(self)?;
        if self.is_closed()? {
            return Ok(self.clone());
        }

        let start = self.start_point()?;
        let end = self.end_point()?;
        let closing_raw = brep_builder::make_edge_two_pts(&end.to_array(), &start.to_array())
            .map_err(B123dError::occt)?;
        let closing = Edge::from_raw_checked(closing_raw)?;

        let mut edges: Vec<Edge> = self.ordered_edges()?.into_vec();
        edges.push(closing);
        let mut closed = Wire::make_wire(&edges)?;
        closed.with_meta_from(self);
        Ok(closed)
    }

    /// Repair topological and geometric wire defects using OCCT
    /// `ShapeFix_Wire`.
    pub fn fix_wire(&self, precision: f64, closed_wire_mode: bool) -> Result<Wire> {
        let occt = require_non_empty_wire(self)?;
        if !precision.is_finite() || precision < 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "fix_wire: precision must be finite and non-negative, got {precision}"
            )));
        }
        let null_face = common::shape_new_null();
        let fixed_raw =
            fillet_offset::ffi::shape_fix_wire(occt, &null_face, precision, closed_wire_mode)
                .map_err(B123dError::occt)?;
        let mut out = Wire::from_raw_checked(fixed_raw)?;
        out.with_meta_from(self);
        Ok(out)
    }

    /// Trim this wire to the normalized arc-length interval `[start, end]`
    /// within `[0.0, 1.0]`.
    pub fn trim(&self, start: f64, end: f64) -> Result<Wire> {
        let _ = require_non_empty_wire(self)?;
        if !start.is_finite() || !end.is_finite() {
            return Err(B123dError::invalid_argument(
                "trim: start and end must be finite",
            ));
        }
        if !(0.0..=1.0).contains(&start) || !(0.0..=1.0).contains(&end) {
            return Err(B123dError::invalid_argument(format!(
                "trim: start ({start}) and end ({end}) must lie in [0.0, 1.0]"
            )));
        }
        let (u0, u1) = if start <= end {
            (start, end)
        } else {
            (end, start)
        };
        if (u1 - u0) <= TOLERANCE {
            return Err(B123dError::invalid_argument(
                "trim: start and end must be distinct",
            ));
        }

        let ordered = self.ordered_edges()?;
        let total_len = self.length()?;
        let start_len = u0 * total_len;
        let end_len = u1 * total_len;

        let mut trimmed_edges = Vec::new();
        let mut cur_len = 0.0;

        for edge in ordered {
            let edge_len = edge.length()?;
            let edge_start = cur_len;
            let edge_end = cur_len + edge_len;
            cur_len = edge_end;

            if edge_end <= start_len + EDGE_EPS || edge_start >= end_len - EDGE_EPS {
                continue;
            }
            if edge_start >= start_len - EDGE_EPS && edge_end <= end_len + EDGE_EPS {
                trimmed_edges.push(edge);
            } else {
                let local_start = (start_len - edge_start).max(0.0);
                let local_end = (end_len - edge_start).min(edge_len);
                if let Some(trimmed) = trim_edge_by_length(&edge, local_start, local_end, edge_len)?
                {
                    trimmed_edges.push(trimmed);
                }
            }
        }

        if trimmed_edges.is_empty() {
            return Err(B123dError::invalid_geometry("trim produced an empty wire"));
        }

        let mut result = Wire::make_wire(&trimmed_edges)?;
        result.with_meta_from(self);
        Ok(result)
    }

    /// Project this wire along `direction` onto `face` by intersecting the
    /// extruded ribbon surface with `face` via OCCT `BRepAlgoAPI_Section`.
    ///
    /// Returned wires are ordered nearest-first from this wire's center.
    pub fn project_to_face(
        &self,
        face: &Face,
        direction: impl VectorLike,
    ) -> Result<ShapeList<Wire>> {
        let _ = require_non_empty_wire(self)?;
        let face_occt = face.try_as_occt()?;
        let dir_unit = direction.to_vector().try_normalized().map_err(|_| {
            B123dError::invalid_argument("project_to_face: direction must be non-zero")
        })?;

        let wire_bb = BoundBox::from_bbox_data(
            topo_ds::shape_bounding_box(self.as_occt(), true, 0.0).map_err(B123dError::occt)?,
        );
        let face_bb = BoundBox::from_bbox_data(
            topo_ds::shape_bounding_box(face_occt, true, 0.0).map_err(B123dError::occt)?,
        );
        let combined = wire_bb.add_bbox(&face_bb);
        let (min_t, max_t) = bbox_extent_along(&combined, dir_unit);
        let (w_min_t, w_max_t) = bbox_extent_along(&wire_bb, dir_unit);
        let pad = combined.diagonal().max(1.0) * 0.25 + 1.0;

        let shift_dist = (min_t - pad) - w_min_t;
        let extrude_len = (max_t + pad) - (min_t - pad);
        let _ = w_max_t;

        let shifted_raw = brep_builder::transform_shape(
            self.as_occt(),
            &translation_matrix(dir_unit * shift_dist),
            true,
        )
        .map_err(B123dError::occt)?;
        let sweep_vec = dir_unit * extrude_len;
        let ribbon_raw = brep_builder::make_prism(&shifted_raw, &sweep_vec.to_array(), true)
            .map_err(B123dError::occt)?;

        let opts = default_bool_opts(None, true, false);
        let res_ptr =
            brep_algo::ffi::brep_section(&ribbon_raw, face_occt, true, false, false, &opts)
                .map_err(|e| B123dError::boolean_failure(e.to_string()))?;
        let section = brep_algo::AlgoResult::from_raw(res_ptr);
        let section_shape = Shape::from_raw(section.shape);
        let mut wires = extract_wires_from_shape(&section_shape, CHAIN_TOL)?;

        if wires.len() > 1 {
            let origin_center = self.bounding_box(None, true)?.center();
            let mut keyed = Vec::with_capacity(wires.len());
            for w in wires {
                let d = (w.bounding_box(None, true)?.center() - origin_center).length();
                keyed.push((d, w));
            }
            keyed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            wires = ShapeList::from(keyed.into_iter().map(|(_, w)| w).collect::<Vec<_>>());
        }

        Ok(wires)
    }

    /// Project this wire onto `plane`, either orthogonally (`direction = None`)
    /// or obliquely along `direction`.
    pub fn project_to_plane(&self, plane: Plane, direction: Option<Vector>) -> Result<Wire> {
        let _ = require_non_empty_wire(self)?;
        let proj_dir = match direction {
            Some(d) => d.try_normalized().map_err(|_| {
                B123dError::invalid_argument("project_to_plane: direction must be non-zero")
            })?,
            None => plane.z_dir.normalized(),
        };
        if proj_dir.dot(plane.z_dir).abs() <= TOLERANCE {
            return Err(B123dError::invalid_argument(
                "project_to_plane: projection direction must not be parallel to plane",
            ));
        }

        // Build a bounded analytic plane face large enough to capture the entire
        // projected wire (including oblique projections).
        let wire_bb = self.bounding_box(None, true)?;
        let corners = [
            Vector::new(wire_bb.xmin, wire_bb.ymin, wire_bb.zmin),
            Vector::new(wire_bb.xmax, wire_bb.ymin, wire_bb.zmin),
            Vector::new(wire_bb.xmin, wire_bb.ymax, wire_bb.zmin),
            Vector::new(wire_bb.xmax, wire_bb.ymax, wire_bb.zmin),
            Vector::new(wire_bb.xmin, wire_bb.ymin, wire_bb.zmax),
            Vector::new(wire_bb.xmax, wire_bb.ymin, wire_bb.zmax),
            Vector::new(wire_bb.xmin, wire_bb.ymax, wire_bb.zmax),
            Vector::new(wire_bb.xmax, wire_bb.ymax, wire_bb.zmax),
        ];
        let denom = proj_dir.dot(plane.z_dir);
        let mut umin = f64::INFINITY;
        let mut umax = f64::NEG_INFINITY;
        let mut vmin = f64::INFINITY;
        let mut vmax = f64::NEG_INFINITY;
        for c in corners {
            let t = (plane.origin - c).dot(plane.z_dir) / denom;
            let hit = c + proj_dir * t;
            let local = plane.to_local_coords(hit);
            umin = umin.min(local.x);
            umax = umax.max(local.x);
            vmin = vmin.min(local.y);
            vmax = vmax.max(local.y);
        }
        let span = (umax - umin).max(vmax - vmin).max(1.0);
        let pad = span * 0.5 + 1.0;

        let surf = geom::geom_make_plane(
            plane.origin.to_array(),
            plane.z_dir.to_array(),
            plane.x_dir.to_array(),
        )
        .map_err(B123dError::occt)?;
        let face_raw = brep_builder::make_face_from_surface(
            &surf,
            umin - pad,
            umax + pad,
            vmin - pad,
            vmax + pad,
            TOLERANCE,
        )
        .map_err(B123dError::occt)?;
        let plane_face = Face::from_raw_checked(face_raw)?;

        let projected = self.project_to_face(&plane_face, proj_dir)?;
        let mut result = projected.into_iter().next().ok_or_else(|| {
            B123dError::invalid_geometry("project_to_plane produced an empty projection")
        })?;
        result.with_meta_from(self);
        Ok(result)
    }

    /// Axis-aligned bounding box of this wire.
    #[inline]
    pub fn bounding_box(&self, tolerance: Option<f64>, optimal: bool) -> Result<BoundBox> {
        <Self as Mixin1D>::bounding_box(self, tolerance, optimal)
    }

    /// Return a copy of this wire with reversed topological orientation,
    /// preserving shape metadata.
    #[inline]
    pub fn reversed_wire(&self) -> Result<Wire> {
        <Self as Mixin1D>::reversed(self)
    }

    /// Split this wire by an infinite [`Plane`], returning the resulting
    /// [`Wire`] piece(s) selected by `keep`.
    pub fn split_by_plane(&self, plane: &Plane, keep: Keep) -> Result<ShapeList<Wire>> {
        let _ = require_non_empty_wire(self)?;
        let split_shape = self.0.split_by_plane(plane, keep)?;
        extract_wires_from_shape(&split_shape, CHAIN_TOL)
    }

    /// Build a [`Face`] bounded by this closed [`Wire`].
    pub fn to_face(&self, only_plane: bool) -> Result<Face> {
        let occt = require_non_empty_wire(self)?;
        if !self.is_closed()? {
            return Err(B123dError::invalid_geometry(
                "to_face requires a closed wire",
            ));
        }
        let raw = brep_builder::make_face_from_wire(occt, only_plane).map_err(B123dError::occt)?;
        let mut face = Face::from_raw_checked(raw)?;
        face.with_meta_from(self);
        Ok(face)
    }
}

// ---------------------------------------------------------------------------
// Unit tests (live OCCT 8.0.2 validation)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::f64::consts::{PI, TAU};

    use super::*;
    use crate::one_d::mixin_1d::Mixin1D;
    use crate::shape_core::pack_shapes_to_compound;

    const EPS: f64 = 1e-5;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {actual} within {tol} of {expected} (diff = {})",
            (actual - expected).abs()
        );
    }

    fn make_line(p1: [f64; 3], p2: [f64; 3]) -> Edge {
        Edge::from_raw_checked(brep_builder::make_edge_two_pts(&p1, &p2).unwrap()).unwrap()
    }

    fn make_rect_wire(w: f64, h: f64) -> Wire {
        let hw = 0.5 * w;
        let hh = 0.5 * h;
        let pts = [
            -hw, -hh, 0.0, //
            hw, -hh, 0.0, //
            hw, hh, 0.0, //
            -hw, hh, 0.0, //
        ];
        Wire::from_raw_checked(brep_builder::make_polygon(&pts, true).unwrap()).unwrap()
    }

    fn make_circle_wire(radius: f64, plane: Plane) -> Wire {
        let edge = Edge::from_raw_checked(
            brep_builder::make_edge_circle(
                &plane.origin.to_array(),
                &plane.z_dir.to_array(),
                &plane.x_dir.to_array(),
                radius,
                0.0,
                TAU,
            )
            .unwrap(),
        )
        .unwrap();
        let comp = pack_shapes_to_compound([&edge]).unwrap();
        Wire::from_raw_checked(brep_builder::make_wire_from_edges(&comp).unwrap()).unwrap()
    }

    #[test]
    fn ordered_edges_and_vertices() {
        let rect = make_rect_wire(4.0, 2.0);
        let edges = rect.ordered_edges().unwrap();
        assert_eq!(edges.len(), 4);
        for pair in edges.windows(2) {
            assert!(pair[0]
                .end_point()
                .unwrap()
                .approx_eq(pair[1].start_point().unwrap(), 1e-6));
        }

        let verts = rect.ordered_vertices().unwrap();
        assert_eq!(verts.len(), 4);

        // Open L-shape has 2 edges and 3 ordered vertices.
        let l_pts = [0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 3.0, 4.0, 0.0];
        let l_wire =
            Wire::from_raw_checked(brep_builder::make_polygon(&l_pts, false).unwrap()).unwrap();
        assert_eq!(l_wire.ordered_edges().unwrap().len(), 2);
        assert_eq!(l_wire.ordered_vertices().unwrap().len(), 3);
    }

    #[test]
    fn closed_manifold_planar_normal_and_bbox() {
        let rect = make_rect_wire(6.0, 4.0);
        assert!(rect.is_closed().unwrap());
        assert!(rect.is_manifold().unwrap());
        assert!(rect.is_planar(TOLERANCE).unwrap());
        assert!(rect.normal().unwrap().is_parallel(Vector::Z, 1e-3));

        let bb = rect.bounding_box(None, true).unwrap();
        assert_close(bb.xmin, -3.0, EPS);
        assert_close(bb.xmax, 3.0, EPS);
        assert_close(bb.ymin, -2.0, EPS);
        assert_close(bb.ymax, 2.0, EPS);

        // Non-planar 3D polyline.
        let pts_3d = [
            0.0, 0.0, 0.0, //
            1.0, 0.0, 0.0, //
            1.0, 1.0, 0.0, //
            0.0, 0.0, 1.0, //
        ];
        let w3d =
            Wire::from_raw_checked(brep_builder::make_polygon(&pts_3d, false).unwrap()).unwrap();
        assert!(!w3d.is_planar(TOLERANCE).unwrap());
        assert!(!w3d.is_closed().unwrap());
        assert!(w3d.is_manifold().unwrap());

        // Branching (T-junction) wire is non-manifold.
        let e1 = make_line([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
        let e2 = make_line([0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]);
        let e3 = make_line([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let comp = pack_shapes_to_compound([&e1, &e2, &e3]).unwrap();
        if let Ok(raw) = brep_builder::make_wire_from_edges(&comp) {
            if let Ok(branch) = Wire::from_raw_checked(raw) {
                assert!(!branch.is_manifold().unwrap());
            }
        }
    }

    #[test]
    fn offset_2d_rect_and_circle() {
        let rect = make_rect_wire(10.0, 6.0);
        let grown = rect.offset_2d(1.0, Kind::Arc, true).unwrap();
        assert!(grown.is_valid());
        assert!(grown.is_closed().unwrap());
        assert_close(grown.length().unwrap(), 2.0 * 10.0 + 2.0 * 6.0 + TAU, 1e-3);

        let circ = make_circle_wire(5.0, Plane::XY);
        let bigger = circ.offset_2d(2.0, Kind::Arc, true).unwrap();
        assert!(bigger.is_closed().unwrap());
        assert_close(bigger.length().unwrap(), TAU * 7.0, 1e-3);
    }

    #[test]
    fn fillet_2d_and_chamfer_2d() {
        let sq = make_rect_wire(10.0, 10.0);
        let verts = sq.vertices().unwrap();
        assert_eq!(verts.len(), 4);

        let filleted = sq.fillet_2d(1.0, &verts).unwrap();
        assert!(filleted.is_closed().unwrap());
        assert_close(
            filleted.length().unwrap(),
            4.0 * (10.0 - 2.0) + TAU * 1.0,
            1e-3,
        );

        let chamfered = sq.chamfer_2d(&verts, 1.0, Some(1.0), None).unwrap();
        assert!(chamfered.is_closed().unwrap());
        assert_close(
            chamfered.length().unwrap(),
            4.0 * (10.0 - 2.0 + 2.0_f64.sqrt()),
            1e-3,
        );
    }

    #[test]
    fn stitch_close_fix_and_reverse() {
        let p1 = [0.0, 0.0, 0.0, 5.0, 0.0, 0.0];
        let p2 = [5.0, 0.0, 0.0, 5.0, 5.0, 0.0];
        let w1 = Wire::from_raw_checked(brep_builder::make_polygon(&p1, false).unwrap()).unwrap();
        let w2 = Wire::from_raw_checked(brep_builder::make_polygon(&p2, false).unwrap()).unwrap();

        let stitched = w1.stitch(&w2).unwrap();
        assert!(stitched.is_valid());
        assert!(!stitched.is_closed().unwrap());
        assert_close(stitched.length().unwrap(), 10.0, EPS);

        let rev = stitched.reversed_wire().unwrap();
        assert!(rev
            .start_point()
            .unwrap()
            .approx_eq(stitched.end_point().unwrap(), EPS));
        assert!(rev
            .end_point()
            .unwrap()
            .approx_eq(stitched.start_point().unwrap(), EPS));

        let closed = stitched.close().unwrap();
        assert!(closed.is_closed().unwrap());
        assert_close(closed.length().unwrap(), 10.0 + 50.0_f64.sqrt(), EPS);

        let fixed = closed.fix_wire(TOLERANCE, true).unwrap();
        assert!(fixed.is_valid());
        assert!(fixed.is_closed().unwrap());
    }

    #[test]
    fn trim_wire() {
        let rect = make_rect_wire(4.0, 2.0); // perimeter 12
        let half = rect.trim(0.0, 0.5).unwrap();
        assert!(half.is_valid());
        assert!(!half.is_closed().unwrap());
        assert_close(half.length().unwrap(), 6.0, 1e-4);

        let mid = rect.trim(0.25, 0.75).unwrap();
        assert_close(mid.length().unwrap(), 6.0, 1e-4);

        assert!(rect.trim(0.5, 0.5).is_err());
        assert!(rect.trim(-0.1, 0.5).is_err());
    }

    #[test]
    fn project_to_plane_and_face() {
        // Circle tilted at 45° projected orthogonally onto XY yields an ellipse
        // with semi-axes (r, r * cos(45°)).
        let plane_45 = Plane::XY.rotated((45.0, 0.0, 0.0), b123d_core::enums::Intrinsic::XYZ);
        let tilted_circle = make_circle_wire(5.0, plane_45);
        let projected = tilted_circle.project_to_plane(Plane::XY, None).unwrap();
        assert!(projected.is_valid());
        let bb = projected.bounding_box(None, true).unwrap();
        assert_close(bb.zmin, 0.0, 1e-4);
        assert_close(bb.zmax, 0.0, 1e-4);
        assert_close(bb.xmax - bb.xmin, 10.0, 1e-3);
        assert_close(bb.ymax - bb.ymin, 10.0 * (PI / 4.0).cos(), 1e-3);

        // Project a lifted rectangle straight down onto an XY face.
        let base_face = make_rect_wire(20.0, 20.0).to_face(true).unwrap();
        let lifted_pts = [
            -2.0, -1.0, 10.0, //
            2.0, -1.0, 10.0, //
            2.0, 1.0, 10.0, //
            -2.0, 1.0, 10.0, //
        ];
        let lifted =
            Wire::from_raw_checked(brep_builder::make_polygon(&lifted_pts, true).unwrap()).unwrap();
        let hits = lifted
            .project_to_face(&base_face, (0.0, 0.0, -1.0))
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_close(hits[0].length().unwrap(), 12.0, 1e-4);
        let hbb = hits[0].bounding_box(None, true).unwrap();
        assert_close(hbb.zmin, 0.0, 1e-4);
        assert_close(hbb.zmax, 0.0, 1e-4);
    }

    #[test]
    fn split_by_plane_and_to_face() {
        let rect = make_rect_wire(10.0, 6.0);
        let top = rect.split_by_plane(&Plane::XZ, Keep::Top).unwrap();
        assert_eq!(top.len(), 1);
        assert_close(top[0].length().unwrap(), 16.0, 1e-4);

        let face = rect.to_face(true).unwrap();
        assert!(face.is_valid());
        let props = topo_ds::shape_surface_props(face.as_occt()).unwrap();
        assert_close(props.mass, 60.0, 1e-4);

        let open = Wire::from_raw_checked(
            brep_builder::make_polygon(&[0.0, 0.0, 0.0, 5.0, 0.0, 0.0], false).unwrap(),
        )
        .unwrap();
        assert!(open.to_face(true).is_err());
    }
}
