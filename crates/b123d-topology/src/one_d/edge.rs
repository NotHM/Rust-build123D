//! 1-dimensional [`Edge`] operations beyond [`Mixin1D`] trait implementations
//! and `Edge::make_*` factory constructors (`edge_factories`).
//!
//! Ports the core instance methods of `Edge` from upstream
//! `build123d/topology/one_d.py` cleanly onto `b123d-occt-sys` and pure-Rust
//! [`super::curve_math`] helpers.
//!
//! Note: Trait implementations of [`Mixin1D`] live in `one_d::mixin_1d`, and
//! primitive `Edge::make_*` factories live in `one_d::edge_factories`. This
//! module provides inherent convenience wrappers and edge-specific geometric
//! operations without duplicating either module.

use std::f64::consts::TAU;

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{GeomType, Keep, Kind, PositionMode, ShapeOrientation, ShapeType};
use b123d_core::geometry::{Axis, BoundBox, Location, Plane, Vector};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::common::OcctGeomCurve;
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::{
    brep_algo, brep_builder, fillet_offset, geom, hlr_extrema, shape_clean_gordon, topo_ds,
};

use crate::one_d::curve_math::brent_root;
use crate::one_d::mixin_1d::Mixin1D;
use crate::one_d::ZERO_CURVATURE_EPS;
use crate::types::{Edge, Face, Shape, Vertex};

/// Threshold above which a linear edge is considered infinite (matching upstream).
const INFINITE_EDGE_LEN: f64 = 1e100;

/// Smallest valid parameter span when trimming or splitting an edge.
const MIN_PARAM_SPAN: f64 = 1e-12;

/// Number of base intervals sampled when searching for tangent-angle roots.
const TANGENT_SEARCH_SAMPLES: usize = 128;

/// Number of samples used when projecting general curves onto a plane.
const PROJECT_CURVE_SAMPLES: usize = 64;

/// Deduplicate 3D points within `tol`, preserving insertion order.
fn dedup_points(points: Vec<Vector>, tol: f64) -> Vec<Vector> {
    let mut out: Vec<Vector> = Vec::with_capacity(points.len());
    for p in points {
        if !out.iter().any(|q| q.approx_eq(p, tol)) {
            out.push(p);
        }
    }
    out
}

/// Extract all unique topological vertices belonging to `shape`.
fn extract_vertices_raw(shape: &Shape) -> Result<Vec<Vertex>> {
    if shape.is_null() || shape.is_empty() {
        return Ok(Vec::new());
    }
    if shape.shape_type() == ShapeType::Vertex {
        return Ok(vec![Vertex(shape.clone())]);
    }
    let explored = topo_ds::shape_explore(
        shape.as_occt(),
        ShapeType::Vertex.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;
    let count = topo_ds::compound_nb_children(&explored);
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let raw = topo_ds::compound_get_child(&explored, idx).map_err(B123dError::occt)?;
        if !raw.is_null() {
            out.push(Vertex::from_raw(raw));
        }
    }
    Ok(out)
}

/// Extract all unique edges from `shape`.
fn extract_edges_raw(shape: &Shape) -> Result<Vec<Edge>> {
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

/// Build a bounded planar face large enough to cover `edge`'s bounding box.
fn bounded_plane_face_for_edge(edge: &Edge, plane: &Plane) -> Result<Shape> {
    let bbox = Mixin1D::bounding_box(edge, None, false)?;
    let (center, diag) = if bbox.is_void {
        (plane.origin, 100.0)
    } else {
        (bbox.center(), bbox.diagonal())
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

/// Build a single-edge wire from `edge`.
fn wrap_edge_in_wire(edge: &Edge) -> Result<Shape> {
    let mut compound = topo_ds::shape_make_compound();
    let pinned = compound.as_mut().ok_or(B123dError::NullShape)?;
    topo_ds::compound_add(pinned, edge.try_as_occt()?).map_err(B123dError::occt)?;
    let wire_raw = brep_builder::make_wire_from_edges(&compound).map_err(B123dError::occt)?;
    Ok(Shape::from_raw(wire_raw))
}

/// Build an edge on `curve` over `[u0, u1]`, reversing orientation if `flip` is
/// `true` so traversal matches the caller's direction.
fn build_trimmed_edge(curve: &OcctGeomCurve, u0: f64, u1: f64, flip: bool) -> Result<Edge> {
    let (lo, hi) = if u0 <= u1 { (u0, u1) } else { (u1, u0) };
    if (hi - lo) <= MIN_PARAM_SPAN {
        return Err(B123dError::invalid_geometry(
            "trimmed edge parameter span is degenerate",
        ));
    }
    let raw = brep_builder::make_edge_from_curve(curve, lo, hi).map_err(B123dError::occt)?;
    let edge = Edge::from_raw_checked(raw)?;
    if flip {
        Mixin1D::reversed(&edge)
    } else {
        Ok(edge)
    }
}

/// Compute the center of a circle or ellipse edge from OCCT's exact
/// second-derivative identity: for `P(u) = C + a cos(u) X + b sin(u) Y`,
/// `P''(u) = -(P(u) - C)`, hence `C = P(u) + P''(u)`.
fn conic_center(edge: &Edge) -> Result<Vector> {
    let gtype = Mixin1D::geom_type(edge)?;
    match gtype {
        GeomType::Circle | GeomType::Ellipse => {
            let curve = edge.as_curve_handle()?;
            let (u_first, u_last) = Mixin1D::param_bounds(edge)?;
            let u_mid = 0.5 * (u_first + u_last);
            let d2 = geom::geom_curve_d2(&curve, u_mid).map_err(B123dError::occt)?;
            Ok(Vector::from(d2.point) + Vector::from(d2.d2))
        }
        other => Err(B123dError::invalid_geometry(format!(
            "{other:?} has no arc center"
        ))),
    }
}

impl Edge {
    // -----------------------------------------------------------------------
    // Core inherent wrappers (available without importing `Mixin1D`)
    // -----------------------------------------------------------------------

    /// Start 3D point of this edge, respecting traversal orientation.
    #[inline]
    pub fn start_point(&self) -> Result<Vector> {
        Mixin1D::start_point(self)
    }

    /// End 3D point of this edge, respecting traversal orientation.
    #[inline]
    pub fn end_point(&self) -> Result<Vector> {
        Mixin1D::end_point(self)
    }

    /// Native OCCT parameter bounds `(u_first, u_last)` of this edge.
    #[inline]
    pub fn param_bounds(&self) -> Result<(f64, f64)> {
        Mixin1D::param_bounds(self)
    }

    /// Geometric curve type (`GeomType::Line`, `GeomType::Circle`,
    /// `GeomType::BSpline`, etc.).
    #[inline]
    pub fn geom_type(&self) -> Result<GeomType> {
        Mixin1D::geom_type(self)
    }

    /// Alias for [`Self::geom_type`].
    #[inline]
    pub fn curve_type(&self) -> Result<GeomType> {
        Mixin1D::geom_type(self)
    }

    /// Returns `true` if the edge's start and end points coincide.
    #[inline]
    pub fn is_closed(&self) -> Result<bool> {
        Mixin1D::is_closed(self)
    }

    /// Returns `true` if the underlying `Geom_Curve` is periodic.
    pub fn is_periodic(&self) -> Result<bool> {
        let curve = self.as_curve_handle()?;
        geom::geom_curve_is_periodic(&curve).map_err(B123dError::occt)
    }

    /// Returns `true` if the underlying curve is a straight line segment.
    #[inline]
    pub fn is_line(&self) -> Result<bool> {
        Ok(self.geom_type()? == GeomType::Line)
    }

    /// Returns `true` if this edge carries `TopAbs_INTERNAL` orientation.
    pub fn is_interior(&self) -> Result<bool> {
        let _ = self.try_as_occt()?;
        Ok(self.shape_orientation() == ShapeOrientation::Internal)
    }

    /// Returns `true` if this is a linear edge with length exceeding `1e100`.
    pub fn is_infinite(&self) -> Result<bool> {
        Ok(self.is_line()? && Mixin1D::length(self)? > INFINITE_EDGE_LEN)
    }

    /// Axis-aligned bounding box of this edge.
    #[inline]
    pub fn bounding_box(&self, tolerance: Option<f64>, optimal: bool) -> Result<BoundBox> {
        Mixin1D::bounding_box(self, tolerance, optimal)
    }

    /// Geometric tolerance stored on this `TopoDS_Edge`.
    pub fn tolerance(&self) -> Result<f64> {
        let occt = self.try_as_occt()?;
        topo_ds::edge_tolerance(occt).map_err(B123dError::occt)
    }

    /// Extract the underlying 3D `Geom_Curve` handle transformed by the edge's
    /// `TopLoc_Location`.
    pub fn as_curve_handle(&self) -> Result<UniquePtr<OcctGeomCurve>> {
        let occt = self.try_as_occt()?;
        geom::edge_geom_curve(occt).map_err(B123dError::occt)
    }

    // -----------------------------------------------------------------------
    // Vertex accessors & distributed locations
    // -----------------------------------------------------------------------

    /// Vertex at the start of this edge (reuses the edge's topological vertex
    /// when it matches `start_point`, otherwise constructs a new vertex).
    pub fn start_vertex(&self) -> Result<Vertex> {
        let p = self.start_point()?;
        let tol = self.tolerance().unwrap_or(TOLERANCE).max(TOLERANCE);
        for v in extract_vertices_raw(self.as_ref())? {
            if let Ok(vp) = topo_ds::vertex_point(v.as_occt()) {
                if Vector::from(vp).approx_eq(p, tol) {
                    return Ok(v);
                }
            }
        }
        let raw = brep_builder::make_vertex(p.x, p.y, p.z).map_err(B123dError::occt)?;
        Vertex::from_raw_checked(raw)
    }

    /// Vertex at the end of this edge (reuses the edge's topological vertex
    /// when it matches `end_point`, otherwise constructs a new vertex).
    pub fn end_vertex(&self) -> Result<Vertex> {
        let p = self.end_point()?;
        let tol = self.tolerance().unwrap_or(TOLERANCE).max(TOLERANCE);
        for v in extract_vertices_raw(self.as_ref())? {
            if let Ok(vp) = topo_ds::vertex_point(v.as_occt()) {
                if Vector::from(vp).approx_eq(p, tol) {
                    return Ok(v);
                }
            }
        }
        let raw = brep_builder::make_vertex(p.x, p.y, p.z).map_err(B123dError::occt)?;
        Vertex::from_raw_checked(raw)
    }

    /// Construct a [`Vertex`] evaluated at `(t, mode)` along this edge.
    pub fn vertex_at(&self, t: f64, mode: PositionMode) -> Result<Vertex> {
        let p = Mixin1D::position_at(self, t, mode)?;
        let raw = brep_builder::make_vertex(p.x, p.y, p.z).map_err(B123dError::occt)?;
        Vertex::from_raw_checked(raw)
    }

    /// Distribute `count` (`>= 2`) [`Location`] frames evenly along the
    /// normalized parameter interval `[start, stop]`.
    ///
    /// When `positions_only` is `true`, each location's orientation is reset
    /// to `(0, 0, 0)`, matching upstream `Edge.distribute_locations`.
    pub fn distribute_locations(
        &self,
        count: usize,
        start: f64,
        stop: f64,
        positions_only: bool,
    ) -> Result<Vec<Location>> {
        if count < 2 {
            return Err(B123dError::invalid_argument(
                "distribute_locations requires count >= 2",
            ));
        }
        if !start.is_finite() || !stop.is_finite() {
            return Err(B123dError::invalid_argument(
                "distribute_locations start and stop must be finite",
            ));
        }

        let denom = (count - 1) as f64;
        let t_values: Vec<f64> = (0..count)
            .map(|i| start + (i as f64) * (stop - start) / denom)
            .collect();

        let mut locs = Mixin1D::locations(
            self,
            &t_values,
            PositionMode::Parameter,
            b123d_core::enums::FrameMethod::Frenet,
            None,
        )?;
        if positions_only {
            for loc in &mut locs {
                loc.set_orientation(Vector::ZERO);
            }
        }
        Ok(locs)
    }

    // -----------------------------------------------------------------------
    // Trimming, splitting & reversal
    // -----------------------------------------------------------------------

    /// Return a new edge keeping the section between normalized arc-length
    /// parameters `start` and `end` in `[0.0, 1.0]`.
    ///
    /// If `start > end`, the returned edge runs from `start` back to `end`.
    pub fn trim(&self, start: f64, end: f64) -> Result<Edge> {
        if !start.is_finite() || !end.is_finite() {
            return Err(B123dError::invalid_argument(
                "trim parameters must be finite",
            ));
        }
        if (end - start).abs() <= MIN_PARAM_SPAN {
            return Err(B123dError::invalid_argument(
                "trim start and end must be distinct",
            ));
        }

        let curve = self.as_curve_handle()?;
        let u_start = Mixin1D::param_at(self, start, PositionMode::Parameter)?;
        let u_end = Mixin1D::param_at(self, end, PositionMode::Parameter)?;
        let want_forward = start < end;
        let is_forward = Mixin1D::is_forward(self)?;
        let flip = want_forward != is_forward;

        let mut edge = build_trimmed_edge(&curve, u_start, u_end, flip)?;
        edge.with_meta_from(self.as_ref());
        Ok(edge)
    }

    /// Return a new edge starting at normalized parameter `start` and running
    /// for arc-length `length` along this edge's traversal direction.
    pub fn trim_to_length(&self, start: f64, length: f64) -> Result<Edge> {
        if !start.is_finite() || !length.is_finite() {
            return Err(B123dError::invalid_argument(
                "trim_to_length arguments must be finite",
            ));
        }
        if length.abs() <= MIN_PARAM_SPAN {
            return Err(B123dError::invalid_argument(
                "trim_to_length length must be non-zero",
            ));
        }

        let curve = self.as_curve_handle()?;
        let is_forward = Mixin1D::is_forward(self)?;
        let u_start = Mixin1D::param_at(self, start, PositionMode::Parameter)?;
        let signed_len = if is_forward { length } else { -length };
        let u_end = geom::geom_curve_param_at_length(&curve, signed_len, u_start)
            .map_err(B123dError::occt)?;
        let want_reverse = is_forward == (length < 0.0);
        let mut edge = build_trimmed_edge(&curve, u_start, u_end, want_reverse)?;
        edge.with_meta_from(self.as_ref());
        Ok(edge)
    }

    /// Trim an infinite linear edge (`length > 1e100`) to `[-half_length,
    /// +half_length]` centered at its midpoint. Non-infinite edges are returned
    /// cloned unchanged.
    pub fn trim_infinite(&self, half_length: f64) -> Result<Edge> {
        if !self.is_infinite()? {
            return Ok(self.clone());
        }
        if !half_length.is_finite() || half_length <= 0.0 {
            return Err(B123dError::invalid_argument(
                "trim_infinite half_length must be positive and finite",
            ));
        }
        let origin = Mixin1D::center(self, b123d_core::enums::CenterOf::Geometry)?;
        let dir = self.line_direction()?;
        let p1 = origin - dir * half_length;
        let p2 = origin + dir * half_length;
        let raw = brep_builder::make_edge_two_pts(&p1.to_array(), &p2.to_array())
            .map_err(B123dError::occt)?;
        let mut out = Edge::from_raw_checked(raw)?;
        out.with_meta_from(self.as_ref());
        Ok(out)
    }

    /// Split this edge at normalized arc-length fraction `t` strictly inside
    /// `(0.0, 1.0)`, returning `(first_half, second_half)`.
    pub fn split_at_param(&self, t: f64) -> Result<(Edge, Edge)> {
        if !t.is_finite() || t <= MIN_PARAM_SPAN || t >= 1.0 - MIN_PARAM_SPAN {
            return Err(B123dError::invalid_argument(format!(
                "split_at_param requires 0.0 < t < 1.0, got {t}"
            )));
        }
        let first = self.trim(0.0, t)?;
        let second = self.trim(t, 1.0)?;
        Ok((first, second))
    }

    /// Split this edge at arc-length distance `length` strictly inside
    /// `(0.0, total_length)`, returning `(first_half, second_half)`.
    pub fn split_at_length(&self, length: f64) -> Result<(Edge, Edge)> {
        let total = Mixin1D::length(self)?;
        if !length.is_finite() || length <= MIN_PARAM_SPAN || length >= total - MIN_PARAM_SPAN {
            return Err(B123dError::invalid_argument(format!(
                "split_at_length requires 0.0 < length < {total}, got {length}"
            )));
        }
        self.split_at_param(length / total)
    }

    /// Split this edge by `plane`, returning the retained shape according to
    /// `keep`.
    pub fn split_by_plane(&self, plane: &Plane, keep: Keep) -> Result<Shape> {
        self.as_ref().split_by_plane(plane, keep)
    }

    /// Split this edge by `plane` and return all resulting split [`Edge`]s.
    pub fn split_by_plane_edges(&self, plane: &Plane) -> Result<Vec<Edge>> {
        let shape = self.as_ref().split_by_plane(plane, Keep::All)?;
        extract_edges_raw(&shape)
    }

    /// Return a copy of this edge with opposite traversal direction.
    ///
    /// When `reconstruct` is `false`, flips the topological `TopAbs_Orientation`
    /// flag. When `reconstruct` is `true`, rebuilds the underlying curve with
    /// reversed parameterization so the returned edge is `TopAbs_FORWARD`.
    pub fn reversed_edge(&self, reconstruct: bool) -> Result<Edge> {
        if !reconstruct {
            return Mixin1D::reversed(self);
        }

        let gtype = self.geom_type()?;
        let mut out = match gtype {
            GeomType::Line => {
                let p_start = self.end_point()?;
                let p_end = self.start_point()?;
                let raw = brep_builder::make_edge_two_pts(&p_start.to_array(), &p_end.to_array())
                    .map_err(B123dError::occt)?;
                Edge::from_raw_checked(raw)?
            }
            _ => {
                let was_forward = Mixin1D::is_forward(self)?;
                let bspline = self.to_bspline()?;
                let (edge_u0, edge_u1) = bspline.param_bounds()?;
                let curve = bspline.as_curve_handle()?;
                if was_forward {
                    let c0 = geom::geom_curve_first_param(&curve).map_err(B123dError::occt)?;
                    let c1 = geom::geom_curve_last_param(&curve).map_err(B123dError::occt)?;
                    let rev_curve = shape_clean_gordon::bspline_curve_reverse(&curve)
                        .map_err(B123dError::occt)?;
                    // OCCT Geom_BSplineCurve::ReversedParameter(u) == c0 + c1 - u.
                    let rev_u0 = c0 + c1 - edge_u1;
                    let rev_u1 = c0 + c1 - edge_u0;
                    let raw = brep_builder::make_edge_from_curve(&rev_curve, rev_u0, rev_u1)
                        .map_err(B123dError::occt)?;
                    Edge::from_raw_checked(raw)?
                } else {
                    let raw = brep_builder::make_edge_from_curve(&curve, edge_u0, edge_u1)
                        .map_err(B123dError::occt)?;
                    Edge::from_raw_checked(raw)?
                }
            }
        };
        out.with_meta_from(self.as_ref());
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // Offsetting, conversion, intersections & projection
    // -----------------------------------------------------------------------

    /// Offset this planar edge in 2D by signed `distance` within `plane`
    /// (defaulting to the edge's common plane, or XY if collinear/degenerate).
    ///
    /// For straight lines and circles, uses exact analytic construction in the
    /// requested plane; for general curves, delegates to OCCT's
    /// `BRepOffsetAPI_MakeOffset` (`make_offset_2d_wire`).
    pub fn offset_2d(&self, distance: f64, plane: Option<Plane>, kind: Kind) -> Result<Edge> {
        if !distance.is_finite() {
            return Err(B123dError::invalid_argument(
                "offset_2d distance must be finite",
            ));
        }
        if distance.abs() <= MIN_PARAM_SPAN {
            return Ok(self.clone());
        }

        let work_plane = match plane {
            Some(p) => p,
            None => Mixin1D::common_plane(self, &[], TOLERANCE)?.unwrap_or(Plane::XY),
        };

        let mut out = match self.geom_type()? {
            GeomType::Line => {
                let p0 = self.start_point()?;
                let p1 = self.end_point()?;
                let dir = (p1 - p0).try_normalized().map_err(|_| {
                    B123dError::invalid_geometry("cannot offset zero-length line edge")
                })?;
                let side = work_plane.z_dir.cross(dir).try_normalized().map_err(|_| {
                    B123dError::invalid_geometry("line edge is parallel to offset plane normal")
                })?;
                let shift = side * distance;
                let np0 = p0 + shift;
                let np1 = p1 + shift;
                let raw = brep_builder::make_edge_two_pts(&np0.to_array(), &np1.to_array())
                    .map_err(B123dError::occt)?;
                Edge::from_raw_checked(raw)?
            }
            GeomType::Circle => {
                let center = self.arc_center()?;
                let radius = Mixin1D::radius(self)?;
                let new_r = radius + distance;
                if new_r <= MIN_PARAM_SPAN {
                    return Err(B123dError::offset_failure(format!(
                        "circle offset {distance} collapses radius {radius}"
                    )));
                }
                let p0 = self.start_point()?;
                let p1 = self.end_point()?;
                let x_dir = (p0 - center).try_normalized()?;
                let tan0 = Mixin1D::tangent_at(self, 0.0, PositionMode::Parameter)?;
                let z_dir = x_dir.cross(tan0).try_normalized()?;
                let span = if self.is_closed()? {
                    TAU
                } else {
                    let y_dir = z_dir.cross(x_dir).normalized();
                    let rel = p1 - center;
                    let ang = rel.dot(y_dir).atan2(rel.dot(x_dir));
                    if ang <= 0.0 {
                        ang + TAU
                    } else {
                        ang
                    }
                };
                let raw = brep_builder::make_edge_circle(
                    &center.to_array(),
                    &z_dir.to_array(),
                    &x_dir.to_array(),
                    new_r,
                    0.0,
                    span,
                )
                .map_err(B123dError::occt)?;
                Edge::from_raw_checked(raw)?
            }
            _ => {
                let wire = wrap_edge_in_wire(self)?;
                let is_open = !self.is_closed()?;
                let res = fillet_offset::ffi::make_offset_2d_wire(
                    wire.as_occt(),
                    distance,
                    0.0,
                    kind.to_occt_int() as u8,
                    is_open,
                    false,
                )
                .map_err(|e| B123dError::offset_failure(e.to_string()))?;
                let algo = b123d_occt_sys::brep_algo::AlgoResult::from_raw(res);
                if algo.shape.is_null() {
                    return Err(B123dError::offset_failure(
                        "make_offset_2d_wire produced a null shape",
                    ));
                }
                let offset_shape = Shape::from_raw(algo.shape);
                let mut edges = extract_edges_raw(&offset_shape)?;
                edges.pop().ok_or_else(|| {
                    B123dError::offset_failure("make_offset_2d_wire produced no edges")
                })?
            }
        };
        out.with_meta_from(self.as_ref());
        Ok(out)
    }

    /// Convert this edge's underlying bounded curve into a `Geom_BSplineCurve`
    /// edge.
    ///
    /// Uses OCCT's `GeomConvert::CurveToBSplineCurve` directly for bounded
    /// curves, with a fallback to endpoint degree-1 B-spline construction for
    /// linear edges or `geom_points_to_bspline` sampling if needed.
    pub fn to_bspline(&self) -> Result<Edge> {
        if self.geom_type()? == GeomType::BSpline {
            return Ok(self.clone());
        }

        let is_forward = Mixin1D::is_forward(self)?;
        let (u_first, u_last) = self.param_bounds()?;
        let curve = self.as_curve_handle()?;

        let bspline_curve = if self.is_line()? {
            let p0 = geom::geom_curve_value(&curve, u_first).map_err(B123dError::occt)?;
            let p1 = geom::geom_curve_value(&curve, u_last).map_err(B123dError::occt)?;
            let poles = [p0[0], p0[1], p0[2], p1[0], p1[1], p1[2]];
            shape_clean_gordon::make_bspline_curve(1, &poles, &[], &[0.0, 1.0], &[2, 2], false)
                .map_err(B123dError::occt)?
        } else if let Ok(bs) = shape_clean_gordon::curve_to_bspline(&curve) {
            bs
        } else {
            let mut flat = Vec::with_capacity(PROJECT_CURVE_SAMPLES * 3);
            for i in 0..PROJECT_CURVE_SAMPLES {
                let frac = (i as f64) / ((PROJECT_CURVE_SAMPLES - 1) as f64);
                let u = u_first + frac * (u_last - u_first);
                let p = geom::geom_curve_value(&curve, u).map_err(B123dError::occt)?;
                flat.extend_from_slice(&p);
            }
            geom::geom_points_to_bspline(&flat, 3, 6, TOLERANCE).map_err(B123dError::occt)?
        };

        let bs_first = geom::geom_curve_first_param(&bspline_curve).map_err(B123dError::occt)?;
        let bs_last = geom::geom_curve_last_param(&bspline_curve).map_err(B123dError::occt)?;

        let mut out = if self.is_line()? {
            build_trimmed_edge(&bspline_curve, bs_first, bs_last, !is_forward)?
        } else {
            let start_u = u_first.max(bs_first);
            let end_u = u_last.min(bs_last);
            if end_u - start_u > MIN_PARAM_SPAN {
                build_trimmed_edge(&bspline_curve, start_u, end_u, !is_forward)?
            } else {
                build_trimmed_edge(&bspline_curve, bs_first, bs_last, !is_forward)?
            }
        };
        out.with_meta_from(self.as_ref());
        Ok(out)
    }

    /// Find intersection points between `self` and `other`.
    pub fn intersect_edge(&self, other: &Edge) -> Result<Vec<Vector>> {
        let inter = self.as_ref().intersect(other.as_ref())?;
        let mut pts = Vec::new();
        for v in extract_vertices_raw(&inter)? {
            if let Ok(p) = topo_ds::vertex_point(v.as_occt()) {
                pts.push(Vector::from(p));
            }
        }
        if pts.is_empty() {
            // Fallback via BRepExtrema for tangent/grazing touches OCCT BOP may skip.
            let extrema = hlr_extrema::ffi::extrema_dist_shape_shape(
                self.try_as_occt()?,
                other.try_as_occt()?,
                0.0,
                false,
            )
            .map_err(B123dError::occt)?;
            if extrema.distance <= TOLERANCE {
                for sol in extrema.solutions {
                    pts.push(Vector::from(sol.point1));
                }
            }
        }
        Ok(dedup_points(pts, TOLERANCE))
    }

    /// Find intersection points where this edge crosses `face`.
    pub fn intersect_face(&self, face: &Face) -> Result<Vec<Vector>> {
        let curve = self.as_curve_handle()?;
        let (u_first, u_last) = self.param_bounds()?;
        let hits =
            brep_algo::ffi::brep_intersect_curve_shape(face.try_as_occt()?, &curve, TOLERANCE)
                .map_err(B123dError::occt)?;
        let pts = hits
            .into_iter()
            .filter(|h| h.w >= u_first - TOLERANCE && h.w <= u_last + TOLERANCE)
            .map(|h| Vector::from(h.point))
            .collect();
        Ok(dedup_points(pts, TOLERANCE))
    }

    /// Find intersection points where this edge crosses `plane`.
    pub fn intersect_plane(&self, plane: &Plane) -> Result<Vec<Vector>> {
        let plane_face = bounded_plane_face_for_edge(self, plane)?;
        let curve = self.as_curve_handle()?;
        let (u_first, u_last) = self.param_bounds()?;
        let hits =
            brep_algo::ffi::brep_intersect_curve_shape(plane_face.as_occt(), &curve, TOLERANCE)
                .map_err(B123dError::occt)?;
        let pts = hits
            .into_iter()
            .filter(|h| h.w >= u_first - TOLERANCE && h.w <= u_last + TOLERANCE)
            .map(|h| Vector::from(h.point))
            .collect();
        Ok(dedup_points(pts, TOLERANCE))
    }

    /// Orthogonally project this edge onto `plane`.
    ///
    /// Lines are projected exactly via their endpoints; general curves are
    /// projected via sampled B-spline interpolation onto `plane`.
    pub fn project_to_plane(&self, plane: &Plane) -> Result<Edge> {
        let mut out = if self.is_line()? {
            let p0 = self.start_point()?.project_to_plane(*plane);
            let p1 = self.end_point()?.project_to_plane(*plane);
            if p0.approx_eq(p1, MIN_PARAM_SPAN) {
                return Err(B123dError::invalid_geometry(
                    "edge is perpendicular to plane and projects to a single point",
                ));
            }
            let raw = brep_builder::make_edge_two_pts(&p0.to_array(), &p1.to_array())
                .map_err(B123dError::occt)?;
            Edge::from_raw_checked(raw)?
        } else {
            let mut flat = Vec::with_capacity(PROJECT_CURVE_SAMPLES * 3);
            let denom = (PROJECT_CURVE_SAMPLES - 1) as f64;
            for i in 0..PROJECT_CURVE_SAMPLES {
                let frac = (i as f64) / denom;
                let p = Mixin1D::position_at(self, frac, PositionMode::Parameter)?
                    .project_to_plane(*plane);
                flat.extend_from_slice(&p.to_array());
            }
            let curve =
                geom::geom_points_to_bspline(&flat, 3, 6, TOLERANCE).map_err(B123dError::occt)?;
            let u0 = geom::geom_curve_first_param(&curve).map_err(B123dError::occt)?;
            let u1 = geom::geom_curve_last_param(&curve).map_err(B123dError::occt)?;
            let raw =
                brep_builder::make_edge_from_curve(&curve, u0, u1).map_err(B123dError::occt)?;
            Edge::from_raw_checked(raw)?
        };
        out.with_meta_from(self.as_ref());
        Ok(out)
    }

    /// Find all normalized parameter values `u` in `[0.0, 1.0]` where this
    /// edge's XY-plane tangent angle equals `angle_deg` (degrees, modulo 360°).
    ///
    /// Replaces upstream's spline-intersection trick with pure-Rust
    /// [`brent_root`] bracketing for machine-precision accuracy.
    pub fn find_tangent(&self, angle_deg: f64) -> Result<Vec<f64>> {
        if !angle_deg.is_finite() {
            return Err(B123dError::invalid_argument(
                "find_tangent angle must be finite",
            ));
        }
        let target = angle_deg.rem_euclid(360.0);

        if self.is_line()? {
            let actual = Mixin1D::tangent_angle_at(self, 0.0, PositionMode::Parameter, Plane::XY)?;
            let diff = ((actual - target + 180.0).rem_euclid(360.0) - 180.0).abs();
            return Ok(if diff <= 1e-6 { vec![0.0] } else { Vec::new() });
        }

        // Signed angular difference in (-180, 180] handles the 0°/360° wrap cleanly.
        let angle_diff = |u: f64| -> Result<f64> {
            let a = Mixin1D::tangent_angle_at(self, u, PositionMode::Parameter, Plane::XY)?;
            Ok((a - target + 180.0).rem_euclid(360.0) - 180.0)
        };

        let mut roots = Vec::new();
        let mut prev_u = 0.0;
        let mut prev_d = angle_diff(prev_u)?;

        if prev_d.abs() <= 1e-8 {
            roots.push(0.0);
        }

        let is_closed = self.is_closed()?;
        for i in 1..=TANGENT_SEARCH_SAMPLES {
            let u = (i as f64) / (TANGENT_SEARCH_SAMPLES as f64);
            let d = angle_diff(u)?;

            // Guard against the ±180° branch cut (only genuine roots cross near 0°).
            let near_branch_cut = (prev_d - d).abs() > 180.0;
            if !near_branch_cut && (prev_d * d < 0.0 || d.abs() <= 1e-8) {
                if d.abs() <= 1e-8 {
                    roots.push(u);
                } else {
                    let res =
                        brent_root(|t| angle_diff(t).unwrap_or(f64::NAN), prev_u, u, 1e-10, 100);
                    if let Ok(r) = res {
                        if r.f_val.abs() <= 1e-5 {
                            roots.push(r.root);
                        }
                    }
                }
            }

            prev_u = u;
            prev_d = d;
        }

        // Deduplicate closely spaced roots (and 0.0/1.0 seam on closed edges).
        roots.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mut unique: Vec<f64> = Vec::with_capacity(roots.len());
        for r in roots {
            if is_closed && (r - 1.0).abs() <= 1e-5 && unique.first().is_some_and(|&f| f <= 1e-5) {
                continue;
            }
            if unique.last().is_none_or(|&prev| (r - prev).abs() > 1e-5) {
                unique.push(r);
            }
        }
        Ok(unique)
    }

    // -----------------------------------------------------------------------
    // Arc / Ellipse / Line helpers
    // -----------------------------------------------------------------------

    /// Center point of a circular or elliptical edge.
    #[inline]
    pub fn arc_center(&self) -> Result<Vector> {
        conic_center(self)
    }

    /// Radius of a circular edge.
    #[inline]
    pub fn arc_radius(&self) -> Result<f64> {
        Mixin1D::radius(self)
    }

    /// Semi-axes `(major_radius, minor_radius)` of a circular or elliptical
    /// edge, derived exactly from position and derivatives relative to the
    /// conic center.
    pub fn ellipse_radii(&self) -> Result<(f64, f64)> {
        match self.geom_type()? {
            GeomType::Circle => {
                let r = Mixin1D::radius(self)?;
                Ok((r, r))
            }
            GeomType::Ellipse => {
                let curve = self.as_curve_handle()?;
                let (u_first, u_last) = self.param_bounds()?;
                let u_mid = 0.5 * (u_first + u_last);
                let d2 = geom::geom_curve_d2(&curve, u_mid).map_err(B123dError::occt)?;
                // r = P(u) - C = -P''(u), v = P'(u).
                // Apollonius invariants: a² + b² = |r|² + |v|², a*b = |r × v|.
                let r = -Vector::from(d2.d2);
                let v = Vector::from(d2.d1);
                let sum_sq = r.length_squared() + v.length_squared();
                let prod = r.cross(v).length();
                let disc = (sum_sq * sum_sq - 4.0 * prod * prod).max(0.0).sqrt();
                let a = (0.5 * (sum_sq + disc)).max(0.0).sqrt();
                let b = (0.5 * (sum_sq - disc)).max(0.0).sqrt();
                Ok((a, b))
            }
            other => Err(B123dError::invalid_geometry(format!(
                "{other:?} has no ellipse radii"
            ))),
        }
    }

    /// Unit direction vector of a linear edge (from `start_point` to `end_point`).
    pub fn line_direction(&self) -> Result<Vector> {
        if !self.is_line()? {
            return Err(B123dError::invalid_geometry(
                "line_direction requires a linear edge",
            ));
        }
        (self.end_point()? - self.start_point()?)
            .try_normalized()
            .map_err(|_| B123dError::invalid_geometry("linear edge has zero length"))
    }

    /// Returns `true` if `self` and `other` are both lines and parallel within
    /// `angular_tol_deg` degrees.
    pub fn is_line_parallel_to(&self, other: &Edge, angular_tol_deg: f64) -> Result<bool> {
        let d1 = self.line_direction()?;
        let d2 = other.line_direction()?;
        Ok(d1.is_parallel(d2, angular_tol_deg))
    }

    /// Returns `true` if `self` and `other` are both lines and perpendicular
    /// within `angular_tol_deg` degrees.
    pub fn is_line_perpendicular_to(&self, other: &Edge, angular_tol_deg: f64) -> Result<bool> {
        let d1 = self.line_direction()?;
        let d2 = other.line_direction()?;
        Ok(d1.is_normal(d2, angular_tol_deg))
    }

    /// Construct a finite linear edge running along `axis` starting at
    /// `axis.position` with the specified non-zero `length`.
    pub fn line_from_axis(axis: Axis, length: f64) -> Result<Edge> {
        if !length.is_finite() || length.abs() <= MIN_PARAM_SPAN {
            return Err(B123dError::invalid_argument(
                "line_from_axis length must be finite and non-zero",
            ));
        }
        let dir = axis
            .direction
            .try_normalized()
            .map_err(|_| B123dError::invalid_geometry("axis direction must be non-zero"))?;
        let p0 = axis.position;
        let p1 = p0 + dir * length;
        let raw = brep_builder::make_edge_two_pts(&p0.to_array(), &p1.to_array())
            .map_err(B123dError::occt)?;
        Edge::from_raw_checked(raw)
    }

    /// Compare two edges for geometric equality within `tol`, independent of
    /// topological identity.
    pub fn geom_equal(
        &self,
        other: &Edge,
        tol: f64,
        num_interpolation_points: usize,
    ) -> Result<bool> {
        let t1 = self.geom_type()?;
        let t2 = other.geom_type()?;
        if t1 != t2 {
            return Ok(false);
        }
        if !self.start_point()?.approx_eq(other.start_point()?, tol)
            || !self.end_point()?.approx_eq(other.end_point()?, tol)
        {
            return Ok(false);
        }
        match t1 {
            GeomType::Line => Ok(true),
            GeomType::Circle => {
                let r_ok = (self.arc_radius()? - other.arc_radius()?).abs() <= tol;
                let c_ok = self.arc_center()?.approx_eq(other.arc_center()?, tol);
                let n1 = Mixin1D::normal(self)?;
                let n2 = Mixin1D::normal(other)?;
                let n_ok = n1.is_parallel(n2, 1e-4);
                Ok(r_ok && c_ok && n_ok)
            }
            GeomType::Ellipse => {
                let (a1, b1) = self.ellipse_radii()?;
                let (a2, b2) = other.ellipse_radii()?;
                let c_ok = self.arc_center()?.approx_eq(other.arc_center()?, tol);
                let r_ok = (a1 - a2).abs() <= tol && (b1 - b2).abs() <= tol;
                Ok(c_ok && r_ok)
            }
            _ => {
                let samples = num_interpolation_points.max(1);
                for i in 1..=samples {
                    let frac = (i as f64) / ((samples + 1) as f64);
                    let p1 = Mixin1D::position_at(self, frac, PositionMode::Parameter)?;
                    let p2 = Mixin1D::position_at(other, frac, PositionMode::Parameter)?;
                    if !p1.approx_eq(p2, tol) {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
        }
    }

    /// Close this edge: returns `self` unchanged if already closed, otherwise
    /// adds a straight closing segment and returns the resulting closed wire as
    /// a [`Shape`].
    pub fn close(&self) -> Result<Shape> {
        if self.is_closed()? {
            return Ok(self.as_ref().clone());
        }
        let p_end = self.end_point()?;
        let p_start = self.start_point()?;
        let closing = brep_builder::make_edge_two_pts(&p_end.to_array(), &p_start.to_array())
            .map_err(B123dError::occt)?;
        let mut compound = topo_ds::shape_make_compound();
        {
            let mut pinned = compound.as_mut().ok_or(B123dError::NullShape)?;
            topo_ds::compound_add(pinned.as_mut(), self.try_as_occt()?)
                .map_err(B123dError::occt)?;
            topo_ds::compound_add(pinned, &closing).map_err(B123dError::occt)?;
        }
        let wire_raw = brep_builder::make_wire_from_edges(&compound).map_err(B123dError::occt)?;
        let mut out = Shape::from_raw(wire_raw);
        out.with_meta_from(self.as_ref());
        Ok(out)
    }

    /// Return the scalar curvature of this edge at normalized midpoint `0.5`.
    #[inline]
    pub fn midpoint_curvature(&self) -> Result<f64> {
        let k = Mixin1D::curvature_at(self, 0.5, PositionMode::Parameter)?;
        Ok(if k.is_finite() && k > ZERO_CURVATURE_EPS {
            k
        } else {
            0.0
        })
    }
}

// ---------------------------------------------------------------------------
// Unit tests on real OCCT 8.0.2 edges
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI};

    use super::*;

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

    fn make_circle(center: [f64; 3], radius: f64, a1: f64, a2: f64) -> Edge {
        Edge::from_raw_checked(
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
        .unwrap()
    }

    fn make_ellipse(center: [f64; 3], major: f64, minor: f64) -> Edge {
        let curve = geom::geom_make_ellipse(center, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], major, minor)
            .unwrap();
        let u0 = geom::geom_curve_first_param(&curve).unwrap();
        let u1 = geom::geom_curve_last_param(&curve).unwrap();
        Edge::from_raw_checked(brep_builder::make_edge_from_curve(&curve, u0, u1).unwrap()).unwrap()
    }

    #[test]
    fn edge_basic_queries_and_vertices() {
        let line = make_line([0.0, 0.0, 0.0], [10.0, 0.0, 0.0]);
        assert!(line.start_point().unwrap().approx_eq(Vector::ZERO, EPS));
        assert!(line
            .end_point()
            .unwrap()
            .approx_eq(Vector::new(10.0, 0.0, 0.0), EPS));
        assert_eq!(line.geom_type().unwrap(), GeomType::Line);
        assert_eq!(line.curve_type().unwrap(), GeomType::Line);
        assert!(line.is_line().unwrap());
        assert!(!line.is_closed().unwrap());
        assert!(!line.is_periodic().unwrap());
        assert!(!line.is_interior().unwrap());
        assert!(!line.is_infinite().unwrap());
        assert!(line.tolerance().unwrap() > 0.0);

        let (u0, u1) = line.param_bounds().unwrap();
        assert_close(u1 - u0, 10.0, EPS);
        assert!(!line.as_curve_handle().unwrap().is_null());

        let sv = line.start_vertex().unwrap();
        let ev = line.end_vertex().unwrap();
        let mv = line.vertex_at(0.5, PositionMode::Parameter).unwrap();
        assert!(
            Vector::from(topo_ds::vertex_point(sv.as_occt()).unwrap()).approx_eq(Vector::ZERO, EPS)
        );
        assert!(Vector::from(topo_ds::vertex_point(ev.as_occt()).unwrap())
            .approx_eq(Vector::new(10.0, 0.0, 0.0), EPS));
        assert!(Vector::from(topo_ds::vertex_point(mv.as_occt()).unwrap())
            .approx_eq(Vector::new(5.0, 0.0, 0.0), EPS));

        let bbox = line.bounding_box(None, true).unwrap();
        assert_close(bbox.xmin, 0.0, EPS);
        assert_close(bbox.xmax, 10.0, EPS);

        let locs = line.distribute_locations(3, 0.0, 1.0, false).unwrap();
        assert_eq!(locs.len(), 3);
        assert!(locs[1].position.approx_eq(Vector::new(5.0, 0.0, 0.0), EPS));
        let locs_pos = line.distribute_locations(3, 0.0, 1.0, true).unwrap();
        assert!(locs_pos[0].orientation().approx_eq(Vector::ZERO, EPS));
        assert!(line.distribute_locations(1, 0.0, 1.0, false).is_err());
    }

    #[test]
    fn edge_trim_split_and_reverse() {
        let line = make_line([0.0, 0.0, 0.0], [10.0, 0.0, 0.0]);
        let trimmed = line.trim(0.2, 0.7).unwrap();
        assert_close(Mixin1D::length(&trimmed).unwrap(), 5.0, EPS);
        assert!(trimmed
            .start_point()
            .unwrap()
            .approx_eq(Vector::new(2.0, 0.0, 0.0), EPS));
        assert!(trimmed
            .end_point()
            .unwrap()
            .approx_eq(Vector::new(7.0, 0.0, 0.0), EPS));

        let by_len = line.trim_to_length(0.3, 4.0).unwrap();
        assert_close(Mixin1D::length(&by_len).unwrap(), 4.0, EPS);
        assert!(by_len
            .start_point()
            .unwrap()
            .approx_eq(Vector::new(3.0, 0.0, 0.0), EPS));

        let (a, b) = line.split_at_param(0.4).unwrap();
        assert_close(Mixin1D::length(&a).unwrap(), 4.0, EPS);
        assert_close(Mixin1D::length(&b).unwrap(), 6.0, EPS);

        let (c, d) = line.split_at_length(2.5).unwrap();
        assert_close(Mixin1D::length(&c).unwrap(), 2.5, EPS);
        assert_close(Mixin1D::length(&d).unwrap(), 7.5, EPS);

        let plane = Plane::new((5.0, 0.0, 0.0), Some(Vector::Y), Vector::X).unwrap();
        let pieces = line.split_by_plane_edges(&plane).unwrap();
        assert_eq!(pieces.len(), 2);

        let rev_flag = line.reversed_edge(false).unwrap();
        assert!(rev_flag
            .start_point()
            .unwrap()
            .approx_eq(Vector::new(10.0, 0.0, 0.0), EPS));
        let rev_recon = line.reversed_edge(true).unwrap();
        assert!(rev_recon
            .start_point()
            .unwrap()
            .approx_eq(Vector::new(10.0, 0.0, 0.0), EPS));
        assert!(rev_recon.end_point().unwrap().approx_eq(Vector::ZERO, EPS));
        assert_eq!(rev_recon.shape_orientation(), ShapeOrientation::Forward);

        let circle = make_circle([0.0, 0.0, 0.0], 2.0, 0.0, PI);
        let rev_circ = circle.reversed_edge(true).unwrap();
        assert!(rev_circ
            .start_point()
            .unwrap()
            .approx_eq(circle.end_point().unwrap(), EPS));
        assert!(rev_circ
            .end_point()
            .unwrap()
            .approx_eq(circle.start_point().unwrap(), EPS));
    }

    #[test]
    fn edge_arc_ellipse_and_bspline_helpers() {
        let circle = make_circle([1.0, 2.0, 3.0], 4.0, 0.0, TAU);
        assert!(circle.is_closed().unwrap());
        assert!(circle.is_periodic().unwrap());
        assert!(circle
            .arc_center()
            .unwrap()
            .approx_eq(Vector::new(1.0, 2.0, 3.0), EPS));
        assert_close(circle.arc_radius().unwrap(), 4.0, EPS);
        assert_close(circle.midpoint_curvature().unwrap(), 0.25, EPS);

        let bs = circle.to_bspline().unwrap();
        assert_eq!(bs.geom_type().unwrap(), GeomType::BSpline);
        assert_close(Mixin1D::length(&bs).unwrap(), 2.0 * PI * 4.0, 1e-4);

        let ellipse = make_ellipse([2.0, -1.0, 0.0], 5.0, 3.0);
        assert!(ellipse
            .arc_center()
            .unwrap()
            .approx_eq(Vector::new(2.0, -1.0, 0.0), EPS));
        let (maj, min) = ellipse.ellipse_radii().unwrap();
        assert_close(maj, 5.0, EPS);
        assert_close(min, 3.0, EPS);

        let line = make_line([0.0, 0.0, 0.0], [5.0, 0.0, 0.0]);
        assert!(line.arc_center().is_err());
        assert!(line.line_direction().unwrap().approx_eq(Vector::X, EPS));
        let line_par = make_line([0.0, 2.0, 0.0], [10.0, 2.0, 0.0]);
        let line_perp = make_line([0.0, 0.0, 0.0], [0.0, 5.0, 0.0]);
        assert!(line.is_line_parallel_to(&line_par, 1e-4).unwrap());
        assert!(line.is_line_perpendicular_to(&line_perp, 1e-4).unwrap());

        let from_axis = Edge::line_from_axis(Axis::Y, 7.0).unwrap();
        assert_close(Mixin1D::length(&from_axis).unwrap(), 7.0, EPS);
        assert!(from_axis
            .geom_equal(&make_line([0.0, 0.0, 0.0], [0.0, 7.0, 0.0]), EPS, 5)
            .unwrap());
    }

    #[test]
    fn edge_intersections_offset_project_and_find_tangent() {
        let e1 = make_line([-5.0, 0.0, 0.0], [5.0, 0.0, 0.0]);
        let e2 = make_line([0.0, -5.0, 0.0], [0.0, 5.0, 0.0]);
        let hits = e1.intersect_edge(&e2).unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].approx_eq(Vector::ZERO, EPS));

        // Intersect with plane.
        let p_hits = e1.intersect_plane(&Plane::YZ).unwrap();
        assert_eq!(p_hits.len(), 1);
        assert!(p_hits[0].approx_eq(Vector::ZERO, EPS));

        // Intersect with face.
        let face_raw = brep_builder::make_face_from_surface(
            &geom::geom_make_plane([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).unwrap(),
            -5.0,
            5.0,
            -5.0,
            5.0,
            TOLERANCE,
        )
        .unwrap();
        let face = Face::from_raw_checked(face_raw).unwrap();
        let f_hits = e1.intersect_face(&face).unwrap();
        assert_eq!(f_hits.len(), 1);
        assert!(f_hits[0].approx_eq(Vector::ZERO, EPS));

        // Offset line & circle in XY.
        let off_line = e1.offset_2d(2.0, Some(Plane::XY), Kind::Arc).unwrap();
        assert!(off_line
            .start_point()
            .unwrap()
            .approx_eq(Vector::new(-5.0, 2.0, 0.0), EPS));
        let circle = make_circle([0.0, 0.0, 0.0], 3.0, 0.0, TAU);
        let off_circ = circle.offset_2d(1.5, None, Kind::Arc).unwrap();
        assert_close(off_circ.arc_radius().unwrap(), 4.5, EPS);

        // Project slanted line onto XY.
        let slanted = make_line([0.0, 0.0, 5.0], [4.0, 3.0, 9.0]);
        let proj = slanted.project_to_plane(&Plane::XY).unwrap();
        assert!(proj.start_point().unwrap().approx_eq(Vector::ZERO, EPS));
        assert!(proj
            .end_point()
            .unwrap()
            .approx_eq(Vector::new(4.0, 3.0, 0.0), EPS));

        // Find tangent on unit circle: angle 180° (pointing -X) occurs at top (u = 0.25).
        let unit_c = make_circle([0.0, 0.0, 0.0], 1.0, 0.0, TAU);
        let u_180 = unit_c.find_tangent(180.0).unwrap();
        assert_eq!(u_180.len(), 1);
        assert_close(u_180[0], 0.25, 1e-4);

        let u_90 = unit_c.find_tangent(90.0).unwrap();
        assert_eq!(u_90.len(), 1);
        assert_close(u_90[0], 0.0, 1e-4);

        // Close a semicircle -> closed wire of length pi + 2.
        let semi = make_circle([0.0, 0.0, 0.0], 1.0, 0.0, PI);
        let closed = semi.close().unwrap();
        assert_eq!(closed.shape_type(), ShapeType::Wire);
        let props = topo_ds::shape_linear_props(closed.as_occt()).unwrap();
        assert_close(props.mass, PI + 2.0, 1e-4);

        // Verify FRAC_PI_2 arc tangent at midpoint.
        let q = make_circle([0.0, 0.0, 0.0], 2.0, 0.0, FRAC_PI_2);
        let u_135 = q.find_tangent(135.0).unwrap();
        assert_eq!(u_135.len(), 1);
        assert_close(u_135[0], 0.5, 1e-4);
    }
}
