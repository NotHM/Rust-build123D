//! Shared 2D surface mixin trait ([`Mixin2D`]) implemented for [`Face`] and [`Shell`].
//!
//! Ports the shared 2D topological queries, parametric surface evaluations,
//! orientation helpers, 2D planar fillets/chamfers, 2D/3D offsets, thickening,
//! and sewing from upstream `build123d/topology/two_d.py`.

use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;

use b123d_core::constants::{DEG2RAD, TOLERANCE};
use b123d_core::enums::{GeomType, Kind, ShapeOrientation, ShapeType};
use b123d_core::geometry::{BoundBox, Location, Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_algo::AlgoResult;
use b123d_occt_sys::common::OcctShape;
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::fillet_offset::{self, join_type, offset_mode};
use b123d_occt_sys::{brep_builder, geom, hlr_extrema, topo_ds};

use crate::types::{Edge, Face, Shape, ShapeList, Shell, Solid, Vertex, Wire};

use super::{FaceNormalOptions, SurfaceSample, UvBounds, OCCT_INFINITE_BOUND};

/// Number of curve samples per non-linear edge when computing trimmed UV bounds.
const CURVE_UV_SAMPLES: usize = 16;

// ---------------------------------------------------------------------------
// Mixin2D trait
// ---------------------------------------------------------------------------

/// Shared 2D topological and surface-modeling interface for [`Face`] and [`Shell`].
///
/// Mirrors upstream `build123d.topology.two_d.Mixin2D` together with the core
/// surface queries common to 2D B-Rep entities.
pub trait Mixin2D: AsRef<Shape> + Sized {
    /// Topological dimension of 2D shapes (`2`).
    #[inline]
    fn dim(&self) -> usize {
        2
    }

    /// Returns `true` if OCCT's `BRepCheck_Analyzer` reports this shape valid.
    #[inline]
    fn is_valid(&self) -> bool {
        let shape = self.as_ref();
        !shape.is_null() && brep_builder::shape_is_valid(shape.as_occt())
    }

    /// Geometric tolerance associated with this 2D shape.
    fn tolerance(&self) -> Result<f64>;

    /// Total surface area computed via OCCT `BRepGProp::SurfaceProperties`.
    fn area(&self) -> Result<f64> {
        let props =
            topo_ds::shape_surface_props(self.as_ref().try_as_occt()?).map_err(B123dError::occt)?;
        Ok(props.mass)
    }

    /// Surface center of mass (centroid) computed via `BRepGProp::SurfaceProperties`.
    fn center_of_mass(&self) -> Result<Vector> {
        let props =
            topo_ds::shape_surface_props(self.as_ref().try_as_occt()?).map_err(B123dError::occt)?;
        Ok(Vector::from(props.center_of_mass))
    }

    /// Axis-aligned 3D bounding box computed via `BRepBndLib`.
    fn bounding_box(&self, optimal: bool, tolerance: f64) -> Result<BoundBox> {
        if !tolerance.is_finite() || tolerance < 0.0 {
            return Err(B123dError::invalid_argument(
                "bounding_box tolerance must be finite and non-negative",
            ));
        }
        let data = topo_ds::shape_bounding_box(self.as_ref().try_as_occt()?, optimal, tolerance)
            .map_err(B123dError::occt)?;
        Ok(BoundBox::from_bbox_data(data))
    }

    /// Returns `true` if this face or shell lies in a single geometric plane
    /// within [`TOLERANCE`].
    fn is_planar(&self) -> Result<bool>;

    /// Underlying OCCT surface geometry type (`Plane`, `Cylinder`, `BSpline`, ...).
    ///
    /// For a [`Shell`], returns the common [`GeomType`] if every face shares
    /// the same surface type, or [`GeomType::Other`] for mixed-surface shells.
    fn geom_type(&self) -> Result<GeomType>;

    /// Return the supporting [`Plane`] if this shape is planar, or
    /// [`B123dError::InvalidGeometry`] otherwise.
    fn plane(&self) -> Result<Plane> {
        if !self.is_planar()? {
            return Err(B123dError::invalid_geometry("2D shape is not planar"));
        }
        let origin = self.center_of_mass()?;
        let normal = self.normal_at(0.5, 0.5)?;
        Plane::from_normal(origin, normal)
    }

    /// Returns `true` if this shape is planar and coplanar with `plane` within
    /// [`TOLERANCE`].
    fn is_coplanar(&self, plane: &Plane) -> Result<bool> {
        if !self.is_planar()? {
            return Ok(false);
        }
        let origin = self.center_of_mass()?;
        let normal = self.normal_at(0.5, 0.5)?;
        let dist = (origin - plane.origin).dot(plane.z_dir).abs();
        let aligned = (1.0 - normal.dot(plane.z_dir).abs()).abs() <= TOLERANCE;
        Ok(dist <= TOLERANCE && aligned)
    }

    /// Parametric `(U, V)` domain bounds of the trimmed surface (or union of
    /// face UV bounds for a [`Shell`]).
    fn uv_bounds(&self) -> Result<UvBounds>;

    /// Evaluate the 3D surface position at normalized `(u, v)` coordinates in
    /// `[0.0, 1.0]`.
    fn position_at(&self, u: f64, v: f64) -> Result<Vector>;

    /// Evaluate the unit surface normal at normalized `(u, v)` coordinates in
    /// `[0.0, 1.0]`, respecting topological face orientation.
    #[inline]
    fn normal_at(&self, u: f64, v: f64) -> Result<Vector> {
        self.normal_at_with_options(u, v, FaceNormalOptions::default())
    }

    /// Evaluate the unit surface normal at `(u, v)` using custom
    /// [`FaceNormalOptions`].
    fn normal_at_with_options(&self, u: f64, v: f64, options: FaceNormalOptions) -> Result<Vector>;

    /// Evaluate the unit surface normal at the closest surface projection of a
    /// 3D `point`.
    fn normal_at_point(&self, point: impl VectorLike) -> Result<Vector>;

    /// Evaluate a full [`SurfaceSample`] (3D point, unit normal, and raw `(u, v)`)
    /// at `(u, v)` using `options`.
    fn sample_at(&self, u: f64, v: f64, options: FaceNormalOptions) -> Result<SurfaceSample>;

    /// Project a 3D `point` onto the closest point of this surface, returning a
    /// [`SurfaceSample`].
    fn project_point(&self, point: impl VectorLike) -> Result<SurfaceSample>;

    /// Surface coordinate frame ([`Location`]) at normalized `(u, v)` with
    /// local `+Z` along the surface normal and optional local `+X` override.
    fn location_at(&self, u: f64, v: f64, x_dir: Option<Vector>) -> Result<Location>;

    /// Surface coordinate frame ([`Location`]) at the closest surface point to
    /// `point`, with local `+Z` along the surface normal and optional local `+X`
    /// override.
    fn location_at_point(&self, point: impl VectorLike, x_dir: Option<Vector>) -> Result<Location>;

    /// All [`Face`] sub-shapes belonging to this 2D shape.
    fn faces(&self) -> Result<ShapeList<Face>>;

    /// Outer perimeter [`Wire`] of this face (or free-boundary loop of a shell).
    fn outer_wire(&self) -> Result<Wire>;

    /// Inner hole [`Wire`]s of this face (or secondary boundary loops of a shell).
    fn inner_wires(&self) -> Result<ShapeList<Wire>>;

    /// All unique [`Wire`] sub-shapes in discovery order.
    fn wires(&self) -> Result<ShapeList<Wire>> {
        explore_typed(self.as_ref(), ShapeType::Wire)
    }

    /// All unique [`Edge`] sub-shapes in discovery order.
    fn edges(&self) -> Result<ShapeList<Edge>> {
        explore_typed(self.as_ref(), ShapeType::Edge)
    }

    /// All unique [`Vertex`] sub-shapes in discovery order.
    fn vertices(&self) -> Result<ShapeList<Vertex>> {
        explore_typed(self.as_ref(), ShapeType::Vertex)
    }

    /// Grow (`amount > 0`) or shrink (`amount < 0`) planar boundary wires
    /// within the surface plane, returning the resulting [`Face`]s.
    fn offset_2d(&self, amount: f64, kind: Kind) -> Result<ShapeList<Face>>;

    /// Offset this face or shell along its own surface normals by `amount`
    /// (`BRepOffsetAPI_MakeOffsetShape`).
    fn offset(&self, amount: f64) -> Result<Self>;

    /// Thicken this 2D surface into a closed [`Solid`] by `depth`.
    ///
    /// When `both` is `true`, material is added symmetrically on both sides of
    /// the surface (total thickness `2 * |depth|`).
    fn thicken(&self, depth: f64, both: bool) -> Result<Solid>;

    /// Apply 2D planar corner fillets of `radius` at the specified `vertices`.
    fn fillet_2d(&self, radius: f64, vertices: &[Vertex]) -> Result<Self>;

    /// Apply 2D planar corner chamfers at the specified `vertices`.
    ///
    /// When `distance2` is `None`, symmetric chamfers of `(distance, distance)`
    /// are applied. When `edge` is `Some`, `distance` is measured along `edge`
    /// and `distance2` along the adjacent edge meeting at each vertex.
    fn chamfer_2d(
        &self,
        distance: f64,
        distance2: Option<f64>,
        vertices: &[Vertex],
        edge: Option<&Edge>,
    ) -> Result<Self>;

    /// Apply 2D planar distance-angle chamfers (`distance` along `edge`,
    /// `angle_deg` in degrees) at the specified `vertices`.
    fn chamfer_2d_angle(
        &self,
        distance: f64,
        angle_deg: f64,
        vertices: &[Vertex],
        edge: Option<&Edge>,
    ) -> Result<Self>;

    /// Return a copy of this shape with reversed topological orientation
    /// (flipping the outward surface normal).
    fn reversed(&self) -> Result<Self>;

    /// Returns `true` if the 3D `point` lies on the material or boundary of
    /// this trimmed 2D surface within `tolerance`.
    fn is_inside_2d(&self, point: impl VectorLike, tolerance: f64) -> Result<bool> {
        if !tolerance.is_finite() || tolerance < 0.0 {
            return Err(B123dError::invalid_argument(
                "is_inside_2d tolerance must be finite and non-negative",
            ));
        }
        let pt = point.to_vector();
        if !pt.x.is_finite() || !pt.y.is_finite() || !pt.z.is_finite() {
            return Err(B123dError::invalid_argument(
                "is_inside_2d point must have finite coordinates",
            ));
        }
        let target = self.as_ref().try_as_occt()?;
        let vtx = brep_builder::make_vertex(pt.x, pt.y, pt.z).map_err(B123dError::occt)?;
        let deflection = (tolerance * 1e-3).max(1e-9);
        let extrema = hlr_extrema::ffi::extrema_dist_shape_shape(&vtx, target, deflection, false)
            .map_err(B123dError::occt)?;
        Ok(!extrema.solutions.is_empty() && extrema.distance <= tolerance)
    }

    /// Returns `true` if the point evaluated at normalized `(u, v)` lies on
    /// the trimmed surface material or boundary within `tolerance`.
    fn is_inside_uv(&self, u: f64, v: f64, tolerance: f64) -> Result<bool> {
        let pt = self.position_at(u, v)?;
        self.is_inside_2d(pt, tolerance)
    }

    /// Sew this 2D shape's faces together with `other` faces into a single
    /// connected [`Shell`] within `tolerance`.
    fn sew(&self, other: &[Face], tolerance: f64) -> Result<Shell> {
        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(B123dError::invalid_argument(
                "sew tolerance must be finite and positive",
            ));
        }
        let mut all_faces = self.faces()?.into_vec();
        for f in other {
            if !f.is_null() {
                all_faces.push(f.clone());
            }
        }
        if all_faces.is_empty() {
            return Err(B123dError::NullShape);
        }
        sew_faces_into_shell(&all_faces, tolerance)
    }
}

// ---------------------------------------------------------------------------
// Internal topology & OCCT helpers
// ---------------------------------------------------------------------------

fn explore_typed<T>(source: &Shape, target: ShapeType) -> Result<ShapeList<T>>
where
    T: TryFrom<Shape, Error = B123dError> + AsMut<Shape>,
{
    let occt = source.try_as_occt()?;
    let compound =
        topo_ds::shape_explore(occt, target.to_occt_int(), ShapeType::Shape.to_occt_int())
            .map_err(B123dError::occt)?;
    let count = topo_ds::compound_nb_children(&compound);
    let mut out = ShapeList::with_capacity(count);
    for idx in 0..count {
        let raw = topo_ds::compound_get_child(&compound, idx).map_err(B123dError::occt)?;
        let mut item = T::try_from(Shape::from_raw_checked(raw)?)?;
        item.as_mut().set_extracted_from(source);
        out.push(item);
    }
    Ok(out)
}

fn pack_shapes_compound<'a>(
    shapes: impl IntoIterator<Item = &'a Shape>,
) -> Result<(UniquePtr<OcctShape>, usize)> {
    let mut compound = topo_ds::shape_make_compound();
    let mut count = 0usize;
    for s in shapes {
        if s.is_null() {
            continue;
        }
        let pinned = compound.as_mut().ok_or(B123dError::NullShape)?;
        topo_ds::compound_add(pinned, s.as_occt()).map_err(B123dError::occt)?;
        count += 1;
    }
    Ok((compound, count))
}

fn is_u_periodic_surface(geom_type: GeomType) -> bool {
    matches!(
        geom_type,
        GeomType::Cylinder | GeomType::Cone | GeomType::Sphere | GeomType::Torus
    )
}

fn is_v_periodic_surface(geom_type: GeomType) -> bool {
    matches!(geom_type, GeomType::Torus)
}

#[inline]
fn unwrap_periodic(val: f64, reference: f64, period: f64) -> f64 {
    val + period * ((reference - val) / period).round()
}

/// Compute the parametric UV bounding box of a set of edges lying on `face`.
fn edges_uv_bounds_on_face(face: &Face, edges: &[Edge]) -> Result<Option<UvBounds>> {
    let face_occt = face.try_as_occt()?;
    let surf = geom::face_geom_surface(face_occt).map_err(B123dError::occt)?;
    let surf_type = GeomType::from_occt_surface_int(
        geom::face_surface_type(face_occt).map_err(B123dError::occt)?,
    )
    .unwrap_or(GeomType::Other);

    let mut has_bound_uv = false;
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;

    let include_uv = |u: f64,
                      v: f64,
                      has: &mut bool,
                      umin: &mut f64,
                      umax: &mut f64,
                      vmin: &mut f64,
                      vmax: &mut f64| {
        if u.is_finite()
            && v.is_finite()
            && u.abs() < OCCT_INFINITE_BOUND
            && v.abs() < OCCT_INFINITE_BOUND
        {
            *umin = umin.min(u);
            *umax = umax.max(u);
            *vmin = vmin.min(v);
            *vmax = vmax.max(v);
            *has = true;
        }
    };

    // Pass 1: exact OCCT pcurve endpoint bounds from ShapeAnalysis_Edge::BoundUV.
    for edge in edges {
        if edge.is_null() {
            continue;
        }
        let b = fillet_offset::ffi::shape_analysis_edge_bound_uv(edge.as_occt(), face_occt);
        if b.valid {
            include_uv(
                b.first_u,
                b.first_v,
                &mut has_bound_uv,
                &mut u_min,
                &mut u_max,
                &mut v_min,
                &mut v_max,
            );
            include_uv(
                b.last_u,
                b.last_v,
                &mut has_bound_uv,
                &mut u_min,
                &mut u_max,
                &mut v_min,
                &mut v_max,
            );
        }
    }

    let ref_u_mid = if has_bound_uv {
        Some(0.5 * (u_min + u_max))
    } else {
        None
    };
    let ref_v_mid = if has_bound_uv {
        Some(0.5 * (v_min + v_max))
    } else {
        None
    };
    let u_periodic = is_u_periodic_surface(surf_type);
    let v_periodic = is_v_periodic_surface(surf_type);

    // Pass 2: sample interior points on curved edges (or any edge when Pass 1
    // produced a collapsed span, e.g. a single closed circular boundary edge).
    let needs_all_edges =
        !has_bound_uv || (u_max - u_min).abs() <= TOLERANCE || (v_max - v_min).abs() <= TOLERANCE;

    for edge in edges {
        if edge.is_null() {
            continue;
        }
        let ctype = geom::edge_curve_type(edge.as_occt())
            .ok()
            .and_then(GeomType::from_occt_curve_int)
            .unwrap_or(GeomType::Other);
        if !needs_all_edges && ctype == GeomType::Line {
            continue;
        }
        let Ok(curve) = geom::edge_geom_curve(edge.as_occt()) else {
            continue;
        };
        let Ok([t0, t1]) = geom::edge_curve_bounds(edge.as_occt()) else {
            continue;
        };
        if !t0.is_finite() || !t1.is_finite() || (t1 - t0).abs() <= TOLERANCE {
            continue;
        }
        for k in 0..=CURVE_UV_SAMPLES {
            let frac = (k as f64) / (CURVE_UV_SAMPLES as f64);
            let t = t0 + frac * (t1 - t0);
            let Ok(pt) = geom::geom_curve_value(&curve, t) else {
                continue;
            };
            let Ok(proj) = geom::geom_project_point_on_surface(&surf, pt) else {
                continue;
            };
            if !proj.found {
                continue;
            }
            let u = match (u_periodic, ref_u_mid) {
                (true, Some(mid)) => unwrap_periodic(proj.u, mid, TAU),
                _ => proj.u,
            };
            let v = match (v_periodic, ref_v_mid) {
                (true, Some(mid)) => unwrap_periodic(proj.v, mid, TAU),
                _ => proj.v,
            };
            include_uv(
                u,
                v,
                &mut has_bound_uv,
                &mut u_min,
                &mut u_max,
                &mut v_min,
                &mut v_max,
            );
        }
    }

    if has_bound_uv {
        Ok(Some(UvBounds::new(u_min, u_max, v_min, v_max)))
    } else {
        Ok(None)
    }
}

fn face_uv_bounds_impl(face: &Face) -> Result<UvBounds> {
    let face_occt = face.try_as_occt()?;
    let surf = geom::face_geom_surface(face_occt).map_err(B123dError::occt)?;
    let edges = explore_typed::<Edge>(face.as_ref(), ShapeType::Edge)?;

    let mut bounds = edges_uv_bounds_on_face(face, &edges)?;

    // Fill missing or collapsed spans from finite underlying Geom_Surface bounds.
    if bounds.is_none_or(UvBounds::is_degenerate) {
        if let Ok(raw) = geom::geom_surface_bounds(&surf) {
            let surf_bounds = UvBounds::from_array(raw);
            match bounds.as_mut() {
                Some(b) => {
                    if (b.u_max - b.u_min).abs() <= TOLERANCE
                        && surf_bounds.u_min.is_finite()
                        && surf_bounds.u_max.is_finite()
                        && surf_bounds.u_min.abs() < OCCT_INFINITE_BOUND
                        && surf_bounds.u_max.abs() < OCCT_INFINITE_BOUND
                    {
                        b.u_min = surf_bounds.u_min;
                        b.u_max = surf_bounds.u_max;
                    }
                    if (b.v_max - b.v_min).abs() <= TOLERANCE
                        && surf_bounds.v_min.is_finite()
                        && surf_bounds.v_max.is_finite()
                        && surf_bounds.v_min.abs() < OCCT_INFINITE_BOUND
                        && surf_bounds.v_max.abs() < OCCT_INFINITE_BOUND
                    {
                        b.v_min = surf_bounds.v_min;
                        b.v_max = surf_bounds.v_max;
                    }
                }
                None if surf_bounds.is_finite() => {
                    bounds = Some(surf_bounds);
                }
                None => {}
            }
        }
    }

    match bounds {
        Some(b) if b.is_finite() => Ok(b),
        _ => Err(B123dError::invalid_geometry(
            "could not determine finite UV bounds for face",
        )),
    }
}

fn face_normal_raw_uv(
    face: &Face,
    u_raw: f64,
    v_raw: f64,
    respect_orientation: bool,
) -> Result<Vector> {
    let face_occt = face.try_as_occt()?;
    let surf = geom::face_geom_surface(face_occt).map_err(B123dError::occt)?;
    let raw = geom::geom_surface_normal(&surf, u_raw, v_raw).map_err(B123dError::occt)?;
    let mut n = Vector::from(raw).try_normalized()?;
    if respect_orientation && face.shape_orientation() == ShapeOrientation::Reversed {
        n = -n;
    }
    Ok(n)
}

fn face_sample_impl(
    face: &Face,
    u: f64,
    v: f64,
    options: FaceNormalOptions,
) -> Result<SurfaceSample> {
    if !u.is_finite() || !v.is_finite() {
        return Err(B123dError::invalid_argument(
            "surface (u, v) parameters must be finite",
        ));
    }
    let face_occt = face.try_as_occt()?;
    let surf = geom::face_geom_surface(face_occt).map_err(B123dError::occt)?;
    let (u_raw, v_raw) = if options.normalized_uv {
        face_uv_bounds_impl(face)?.denormalize(u, v)
    } else {
        (u, v)
    };
    let pt_arr = geom::geom_surface_value(&surf, u_raw, v_raw).map_err(B123dError::occt)?;
    let normal = face_normal_raw_uv(face, u_raw, v_raw, options.respect_orientation)?;
    Ok(SurfaceSample::new(
        Vector::from(pt_arr),
        normal,
        u_raw,
        v_raw,
    ))
}

fn face_location_raw_uv(
    face: &Face,
    u_raw: f64,
    v_raw: f64,
    bounds: Option<UvBounds>,
    x_dir: Option<Vector>,
) -> Result<Location> {
    let face_occt = face.try_as_occt()?;
    let surf = geom::face_geom_surface(face_occt).map_err(B123dError::occt)?;
    let origin =
        Vector::from(geom::geom_surface_value(&surf, u_raw, v_raw).map_err(B123dError::occt)?);
    let z_dir = face_normal_raw_uv(face, u_raw, v_raw, true)?;

    let resolved_x = match x_dir {
        Some(vx) => Some(vx),
        None => {
            let eps = bounds
                .map(|b| (b.u_span().abs() * 1e-5).clamp(1e-7, 1e-3))
                .unwrap_or(1e-5);
            let p_plus = geom::geom_surface_value(&surf, u_raw + eps, v_raw)
                .ok()
                .map(Vector::from);
            let p_minus = geom::geom_surface_value(&surf, u_raw - eps, v_raw)
                .ok()
                .map(Vector::from);
            match (p_plus, p_minus) {
                (Some(pp), Some(pm)) => {
                    let du = pp - pm;
                    if du.cross(z_dir).length() > TOLERANCE {
                        Some(du)
                    } else {
                        None
                    }
                }
                (Some(pp), None) => {
                    let du = pp - origin;
                    if du.cross(z_dir).length() > TOLERANCE {
                        Some(du)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
    };

    let plane = match resolved_x {
        Some(vx) => {
            Plane::new(origin, Some(vx), z_dir).or_else(|_| Plane::from_normal(origin, z_dir))?
        }
        None => Plane::from_normal(origin, z_dir)?,
    };
    Ok(Location::from_plane(plane))
}

fn face_is_planar_impl(face: &Face) -> Result<bool> {
    let gtype = face.geom_type()?;
    match gtype {
        GeomType::Plane => return Ok(true),
        GeomType::Cylinder | GeomType::Cone | GeomType::Sphere | GeomType::Torus => {
            return Ok(false);
        }
        _ => {}
    }

    // For general surfaces (BSpline, Bezier, Extrusion, Revolution, Offset, Other),
    // verify that sampled interior points and all boundary vertices lie in one plane
    // with consistent unit normals.
    let bounds = face_uv_bounds_impl(face)?;
    let opts = FaceNormalOptions::default();
    let ref_sample = face_sample_impl(face, 0.5, 0.5, opts)?;
    let p0 = ref_sample.point;
    let n0 = ref_sample.normal;

    for &uf in &[0.15, 0.5, 0.85] {
        for &vf in &[0.15, 0.5, 0.85] {
            let (u_raw, v_raw) = bounds.denormalize(uf, vf);
            if let Ok(s) = face_sample_impl(face, u_raw, v_raw, opts.raw_uv()) {
                let dist = (s.point - p0).dot(n0).abs();
                if dist > TOLERANCE || (1.0 - s.normal.dot(n0).abs()) > TOLERANCE {
                    return Ok(false);
                }
            }
        }
    }

    for v in face.vertices()? {
        let p = Vector::from(topo_ds::vertex_point(v.as_occt()).map_err(B123dError::occt)?);
        if (p - p0).dot(n0).abs() > TOLERANCE {
            return Ok(false);
        }
    }

    Ok(true)
}

/// Score a wire on `face` by its UV bounding box area (matching OCCT's
/// `BRepTools::OuterWire` heuristic), falling back to 3D bounding box diagonal
/// and perimeter length.
fn wire_outer_score(face: &Face, wire: &Wire) -> (f64, f64) {
    let edges = explore_typed::<Edge>(wire.as_ref(), ShapeType::Edge)
        .map(ShapeList::into_vec)
        .unwrap_or_default();
    let uv_area = edges_uv_bounds_on_face(face, &edges)
        .ok()
        .flatten()
        .map(UvBounds::area)
        .unwrap_or(0.0);
    let diag_3d = topo_ds::shape_bounding_box(wire.as_occt(), false, 0.0)
        .map(|d| BoundBox::from_bbox_data(d).diagonal())
        .unwrap_or(0.0);
    (uv_area, diag_3d)
}

fn wire_3d_score(wire: &Wire) -> (f64, f64) {
    let diag = topo_ds::shape_bounding_box(wire.as_occt(), false, 0.0)
        .map(|d| BoundBox::from_bbox_data(d).diagonal())
        .unwrap_or(0.0);
    let len = topo_ds::shape_linear_props(wire.as_occt())
        .map(|p| p.mass)
        .unwrap_or(0.0);
    (diag, len)
}

fn build_face_from_wires_oriented(
    outer: &Wire,
    inners: &[Wire],
    expected_normal: Vector,
) -> Result<Face> {
    let raw_face = if inners.is_empty() {
        brep_builder::make_face_from_wire(outer.try_as_occt()?, true).map_err(B123dError::occt)?
    } else {
        let (holes_comp, _) = pack_shapes_compound(inners.iter().map(AsRef::as_ref))?;
        let unfixed = brep_builder::make_face_with_holes(outer.try_as_occt()?, &holes_comp)
            .map_err(B123dError::occt)?;
        fillet_offset::ffi::shape_fix_face(&unfixed, TOLERANCE, true, false)
            .map_err(B123dError::occt)?
    };
    let mut face = Face::from_raw_checked(raw_face)?;
    if let Ok(n) = face.normal_at(0.5, 0.5) {
        if n.dot(expected_normal) < 0.0 {
            face = face.reversed()?;
        }
    }
    Ok(face)
}

fn vertex_position(v: &Vertex) -> Result<Vector> {
    let arr = topo_ds::vertex_point(v.try_as_occt()?).map_err(B123dError::occt)?;
    Ok(Vector::from(arr))
}

fn edge_contains_vertex(edge: &Edge, target: &Vertex, target_pos: Vector) -> Result<bool> {
    let edge_verts = explore_typed::<Vertex>(edge.as_ref(), ShapeType::Vertex)?;
    for ev in edge_verts {
        if ev.is_same(target) {
            return Ok(true);
        }
        let pos = vertex_position(&ev)?;
        if (pos - target_pos).length() <= TOLERANCE {
            return Ok(true);
        }
    }
    Ok(false)
}

fn filter_vertices_on_shape(shape: &Shape, candidates: &[Vertex]) -> Result<Vec<Vertex>> {
    let owned = explore_typed::<Vertex>(shape, ShapeType::Vertex)?;
    let mut owned_positions = Vec::with_capacity(owned.len());
    for v in &owned {
        owned_positions.push((v, vertex_position(v)?));
    }
    let mut matched = Vec::new();
    for cand in candidates {
        if cand.is_null() {
            continue;
        }
        let cand_pos = vertex_position(cand)?;
        if let Some((actual, _)) = owned_positions
            .iter()
            .find(|(ov, op)| ov.is_same(cand) || (*op - cand_pos).length() <= TOLERANCE)
        {
            if !matched.iter().any(|m: &Vertex| m.is_same(actual)) {
                matched.push((*actual).clone());
            }
        }
    }
    Ok(matched)
}

fn fillet_planar_face_direct(face: &Face, vertices: &[Vertex], radius: f64) -> Result<Face> {
    let (v_comp, count) = pack_shapes_compound(vertices.iter().map(AsRef::as_ref))?;
    if count == 0 {
        return Ok(Face(face.deep_copy()?));
    }
    let algo = fillet_offset::ffi::fillet_2d(face.try_as_occt()?, &v_comp, radius)
        .map_err(|e| B123dError::fillet_failure(e.to_string()))?;
    let res = AlgoResult::from_raw(algo);
    let mut out = Face::from_raw_checked(res.shape)?;
    out.with_meta_from(face);
    Ok(out)
}

fn resolve_chamfer_edge_pairs(
    face: &Face,
    vertices: &[Vertex],
    ref_edge: Option<&Edge>,
) -> Result<(Vec<Edge>, Vec<Edge>)> {
    let face_edges = face.edges()?;
    let mut edges1 = Vec::with_capacity(vertices.len());
    let mut edges2 = Vec::with_capacity(vertices.len());

    for v in vertices {
        let v_pos = vertex_position(v)?;
        let mut incident: Vec<Edge> = Vec::new();
        for e in &face_edges {
            if edge_contains_vertex(e, v, v_pos)?
                && !incident.iter().any(|existing| existing.is_same(e))
            {
                incident.push(e.clone());
            }
        }
        if incident.len() < 2 {
            return Err(B123dError::fillet_failure(format!(
                "cannot chamfer vertex: found {} incident edge(s), expected 2",
                incident.len()
            )));
        }

        let (e1, e2) = if let Some(preferred) = ref_edge {
            if incident[0].is_same(preferred) {
                (incident[0].clone(), incident[1].clone())
            } else if incident[1].is_same(preferred) {
                (incident[1].clone(), incident[0].clone())
            } else {
                return Err(B123dError::invalid_argument(
                    "chamfer_2d vertex is not incident to the specified reference edge",
                ));
            }
        } else {
            (incident[0].clone(), incident[1].clone())
        };
        edges1.push(e1);
        edges2.push(e2);
    }

    Ok((edges1, edges2))
}

fn chamfer_planar_face_direct(
    face: &Face,
    vertices: &[Vertex],
    d1: f64,
    d2: f64,
    ref_edge: Option<&Edge>,
) -> Result<Face> {
    if vertices.is_empty() {
        return Ok(Face(face.deep_copy()?));
    }
    let (edges1, edges2) = resolve_chamfer_edge_pairs(face, vertices, ref_edge)?;
    let (e1_comp, _) = pack_shapes_compound(edges1.iter().map(AsRef::as_ref))?;
    let (e2_comp, _) = pack_shapes_compound(edges2.iter().map(AsRef::as_ref))?;

    let algo =
        fillet_offset::ffi::chamfer_2d_distances(face.try_as_occt()?, &e1_comp, &e2_comp, d1, d2)
            .map_err(|e| B123dError::fillet_failure(e.to_string()))?;
    let res = AlgoResult::from_raw(algo);
    let mut out = Face::from_raw_checked(res.shape)?;
    out.with_meta_from(face);
    Ok(out)
}

fn chamfer_planar_face_angle_direct(
    face: &Face,
    vertices: &[Vertex],
    distance: f64,
    angle_rad: f64,
    ref_edge: Option<&Edge>,
) -> Result<Face> {
    if vertices.is_empty() {
        return Ok(Face(face.deep_copy()?));
    }
    let (edges1, _) = resolve_chamfer_edge_pairs(face, vertices, ref_edge)?;
    let (e_comp, _) = pack_shapes_compound(edges1.iter().map(AsRef::as_ref))?;
    let (v_comp, _) = pack_shapes_compound(vertices.iter().map(AsRef::as_ref))?;

    let algo = fillet_offset::ffi::chamfer_2d_distance_angle(
        face.try_as_occt()?,
        &e_comp,
        &v_comp,
        distance,
        angle_rad,
    )
    .map_err(|e| B123dError::fillet_failure(e.to_string()))?;
    let res = AlgoResult::from_raw(algo);
    let mut out = Face::from_raw_checked(res.shape)?;
    out.with_meta_from(face);
    Ok(out)
}

/// Group planar offset wires into outer faces with their enclosed inner hole wires.
fn build_faces_from_offset_wires(
    wires: Vec<Wire>,
    expected_normal: Vector,
) -> Result<ShapeList<Face>> {
    if wires.is_empty() {
        return Err(B123dError::offset_failure(
            "offset_2d collapsed the face to empty",
        ));
    }
    if wires.len() == 1 {
        let face = build_face_from_wires_oriented(&wires[0], &[], expected_normal)?;
        if face.area()? <= TOLERANCE {
            return Err(B123dError::offset_failure(
                "offset_2d collapsed the face to zero area",
            ));
        }
        return Ok(ShapeList(vec![face]));
    }

    // Build candidate planar faces and sort largest area first so enclosing
    // outer loops are always discovered before inner hole loops.
    let mut candidates: Vec<(Wire, Face, f64)> = Vec::with_capacity(wires.len());
    for wire in wires {
        let f = build_face_from_wires_oriented(&wire, &[], expected_normal)?;
        let a = f.area()?;
        if a > TOLERANCE {
            candidates.push((wire, f, a));
        }
    }
    if candidates.is_empty() {
        return Err(B123dError::offset_failure(
            "offset_2d collapsed all regions to zero area",
        ));
    }
    candidates.sort_by(|a, b| b.2.total_cmp(&a.2));

    let mut groups: Vec<(Wire, Face, Vec<Wire>)> = Vec::new();
    for (wire, face, _area) in candidates {
        // Sample a vertex on `wire` and check whether it lies strictly inside an
        // existing outer region (ignoring boundary overlap).
        let sample_pt = explore_typed::<Vertex>(wire.as_ref(), ShapeType::Vertex)?
            .first()
            .and_then(|v| vertex_position(v).ok());

        let mut enclosing_idx: Option<usize> = None;
        if let Some(pt) = sample_pt {
            // Walk from smallest enclosing outer region upward.
            for idx in (0..groups.len()).rev() {
                if groups[idx].1.is_inside_2d(pt, TOLERANCE)? {
                    enclosing_idx = Some(idx);
                    break;
                }
            }
        }

        if let Some(idx) = enclosing_idx {
            groups[idx].2.push(wire);
        } else {
            groups.push((wire, face, Vec::new()));
        }
    }

    let mut out = ShapeList::with_capacity(groups.len());
    for (outer, prebuilt, holes) in groups {
        let face = if holes.is_empty() {
            prebuilt
        } else {
            build_face_from_wires_oriented(&outer, &holes, expected_normal)?
        };
        if face.area()? > TOLERANCE {
            out.push(face);
        }
    }
    if out.is_empty() {
        return Err(B123dError::offset_failure(
            "offset_2d produced no valid faces",
        ));
    }
    Ok(out)
}

fn translate_shape(shape: &Shape, delta: Vector) -> Result<Shape> {
    let mat = [
        1.0, 0.0, 0.0, delta.x, //
        0.0, 1.0, 0.0, delta.y, //
        0.0, 0.0, 1.0, delta.z, //
        0.0, 0.0, 0.0, 1.0, //
    ];
    let raw = brep_builder::transform_shape(shape.try_as_occt()?, &mat, true)
        .map_err(B123dError::occt)?;
    Shape::from_raw_checked(raw)
}

fn finalize_solid(raw: UniquePtr<OcctShape>) -> Result<Solid> {
    let shape = Shape::from_raw_checked(raw)?;
    let solid_shape = match shape.shape_type() {
        ShapeType::Solid => shape,
        ShapeType::Shell => {
            let s = brep_builder::make_solid_from_shell(shape.as_occt())
                .map_err(|e| B123dError::offset_failure(e.to_string()))?;
            Shape::from_raw_checked(s)?
        }
        _ => {
            let solids = explore_typed::<Solid>(&shape, ShapeType::Solid)?;
            if solids.len() == 1 {
                solids.into_vec().remove(0).into_shape()
            } else {
                return Err(B123dError::topology_mismatch(
                    "Solid",
                    shape.shape_type().to_string(),
                ));
            }
        }
    };

    let oriented = brep_builder::orient_closed_solid(solid_shape.as_occt())
        .ok()
        .and_then(|ptr| Shape::from_raw_checked(ptr).ok())
        .unwrap_or(solid_shape);
    let oriented = match topo_ds::shape_volume_props(oriented.as_occt()) {
        Ok(props) if props.mass < 0.0 => {
            Shape::from_raw_checked(topo_ds::shape_reversed(oriented.as_occt())).unwrap_or(oriented)
        }
        _ => oriented,
    };
    Solid::try_from(oriented)
}

fn thicken_via_occt(shape: &Shape, depth: f64, both: bool) -> Result<Solid> {
    let empty_closing = topo_ds::shape_make_compound();
    let run_single = |base: &OcctShape, d: f64| -> Result<Solid> {
        // For faces and shells, OCCT's `MakeThickSolidBySimple` directly builds a
        // closed solid by thickening along surface normals, whereas
        // `MakeThickSolidByJoin` with an empty closing-face list returns an open
        // offset shell.
        if let Ok(res) = fillet_offset::ffi::make_thick_solid_by_simple(base, d) {
            let algo = AlgoResult::from_raw(res);
            if let Ok(solid) = finalize_solid(algo.shape) {
                if brep_builder::shape_is_valid(solid.as_occt()) {
                    return Ok(solid);
                }
            }
        }
        let res = fillet_offset::ffi::make_thick_solid_by_join(
            base,
            &empty_closing,
            d,
            TOLERANCE,
            offset_mode::SKIN,
            false,
            false,
            join_type::ARC,
            false,
        )
        .map_err(|e| B123dError::offset_failure(e.to_string()))?;
        let algo = AlgoResult::from_raw(res);
        finalize_solid(algo.shape)
    };

    if !both {
        return run_single(shape.try_as_occt()?, depth);
    }

    // Offset base surface by -depth, then thicken across the full 2*depth span.
    let base_occt = shape.try_as_occt()?;
    let shifted_algo = fillet_offset::ffi::make_offset_shape_by_join(
        base_occt,
        -depth,
        TOLERANCE,
        offset_mode::SKIN,
        true,
        false,
        join_type::INTERSECTION,
        true,
    )
    .or_else(|_| fillet_offset::ffi::make_offset_shape_by_simple(base_occt, -depth))
    .map_err(|e| B123dError::offset_failure(e.to_string()))?;
    let shifted = Shape::from_raw_checked(AlgoResult::from_raw(shifted_algo).shape)?;
    run_single(shifted.as_occt(), 2.0 * depth)
}

fn sew_faces_into_shell(faces: &[Face], tolerance: f64) -> Result<Shell> {
    if faces.is_empty() {
        return Err(B123dError::NullShape);
    }
    let (comp, count) = pack_shapes_compound(faces.iter().map(AsRef::as_ref))?;
    if count == 0 {
        return Err(B123dError::NullShape);
    }
    let sewn = brep_builder::sew_shapes(&comp, tolerance).map_err(B123dError::occt)?;
    let shape = Shape::from_raw_checked(sewn)?;
    match shape.shape_type() {
        ShapeType::Shell => Ok(Shell(shape)),
        ShapeType::Face if count == 1 => {
            // OCCT sewing returns the lone Face unchanged; promote via zero-tol
            // shell construction from its surface or fail clearly if non-shell.
            Err(B123dError::topology_mismatch(
                "Shell (at least two connected faces required to sew a Shell)",
                "Face",
            ))
        }
        other => Err(B123dError::invalid_geometry(format!(
            "faces did not sew into a single connected Shell (got {other})"
        ))),
    }
}

/// Extract free (boundary) edges of a multi-face shell grouped into connected
/// boundary [`Wire`] loops, ordered largest-first by 3D bounding box diagonal.
fn shell_boundary_wires(shell: &Shell) -> Result<Vec<Wire>> {
    let faces = shell.faces()?;
    if faces.is_empty() {
        return Ok(Vec::new());
    }
    if faces.len() == 1 {
        return Ok(faces[0].wires()?.into_vec());
    }

    // Count how many faces share each edge (using `is_same` bucketed by `hash_code`).
    let mut buckets: HashMap<u64, Vec<(Edge, usize)>> = HashMap::new();
    for face in &faces {
        for edge in face.edges()? {
            let entry = buckets.entry(edge.hash_code()).or_default();
            if let Some((_, cnt)) = entry.iter_mut().find(|(e, _)| e.is_same(&edge)) {
                *cnt += 1;
            } else {
                entry.push((edge, 1));
            }
        }
    }

    let free_edges: Vec<Edge> = buckets
        .into_values()
        .flatten()
        .filter_map(|(edge, cnt)| (cnt == 1).then_some(edge))
        .collect();
    if free_edges.is_empty() {
        return Ok(Vec::new());
    }

    // Partition free edges into connected components by quantized endpoint coordinates.
    let mut edge_keys: Vec<Vec<(i64, i64, i64)>> = Vec::with_capacity(free_edges.len());
    let mut vertex_to_edges: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for (idx, edge) in free_edges.iter().enumerate() {
        let verts = explore_typed::<Vertex>(edge.as_ref(), ShapeType::Vertex)?;
        let mut keys = Vec::with_capacity(verts.len());
        for v in verts {
            let key = vertex_position(&v)?.geom_key();
            keys.push(key);
            vertex_to_edges.entry(key).or_default().push(idx);
        }
        edge_keys.push(keys);
    }

    let mut visited = HashSet::with_capacity(free_edges.len());
    let mut wires = Vec::new();
    for start in 0..free_edges.len() {
        if !visited.insert(start) {
            continue;
        }
        let mut stack = vec![start];
        let mut comp_edges = Vec::new();
        while let Some(curr) = stack.pop() {
            comp_edges.push(&free_edges[curr]);
            for key in &edge_keys[curr] {
                if let Some(neighbors) = vertex_to_edges.get(key) {
                    for &next in neighbors {
                        if visited.insert(next) {
                            stack.push(next);
                        }
                    }
                }
            }
        }

        let (comp, _) = pack_shapes_compound(comp_edges.iter().map(|e| e.as_ref()))?;
        let raw_wire = brep_builder::make_wire_from_edges(&comp).map_err(B123dError::occt)?;
        let mut wire = Wire::from_raw_checked(raw_wire)?;
        wire.set_extracted_from(shell.as_ref());
        wires.push(wire);
    }

    wires.sort_by(|a, b| {
        let sa = wire_3d_score(a);
        let sb = wire_3d_score(b);
        sb.0.total_cmp(&sa.0).then_with(|| sb.1.total_cmp(&sa.1))
    });
    Ok(wires)
}

fn shell_face_and_uv(
    shell: &Shell,
    u: f64,
    v: f64,
    options: FaceNormalOptions,
) -> Result<(Face, f64, f64)> {
    if !u.is_finite() || !v.is_finite() {
        return Err(B123dError::invalid_argument(
            "surface (u, v) parameters must be finite",
        ));
    }
    let faces = shell.faces()?;
    if faces.is_empty() {
        return Err(B123dError::invalid_geometry("shell contains no faces"));
    }
    if faces.len() == 1 {
        return Ok((faces.into_vec().remove(0), u, v));
    }
    if !options.normalized_uv {
        for face in &faces {
            if let Ok(bounds) = face.uv_bounds() {
                if bounds.contains(u, v, options.tolerance) {
                    return Ok((face.clone(), u, v));
                }
            }
        }
        return Ok((faces.into_vec().remove(0), u, v));
    }

    // For normalized UV queries on a multi-face shell, partition u in [0, 1]
    // evenly across faces so position_at, normal_at, and sample_at agree.
    let n = faces.len();
    let clamped_u = u.clamp(0.0, 1.0);
    let scaled = clamped_u * (n as f64);
    let idx = (scaled.floor() as usize).min(n - 1);
    let local_u = (scaled - (idx as f64)).clamp(0.0, 1.0);
    let face = faces.into_vec().swap_remove(idx);
    Ok((face, local_u, v))
}

fn shell_closest_face(shell: &Shell, pt: Vector) -> Result<Face> {
    let faces = shell.faces()?;
    if faces.is_empty() {
        return Err(B123dError::invalid_geometry("shell contains no faces"));
    }
    if faces.len() == 1 {
        return Ok(faces.into_vec().remove(0));
    }
    let vtx = brep_builder::make_vertex(pt.x, pt.y, pt.z).map_err(B123dError::occt)?;
    let mut best_face: Option<Face> = None;
    let mut best_dist = f64::INFINITY;
    for face in faces {
        if let Ok(ext) =
            hlr_extrema::ffi::extrema_dist_shape_shape(&vtx, face.as_occt(), 1e-6, false)
        {
            if ext.distance < best_dist {
                best_dist = ext.distance;
                best_face = Some(face);
            }
        }
    }
    best_face.ok_or_else(|| B123dError::invalid_geometry("failed to locate closest face on shell"))
}

// ---------------------------------------------------------------------------
// Mixin2D implementation for Face
// ---------------------------------------------------------------------------

impl Mixin2D for Face {
    fn tolerance(&self) -> Result<f64> {
        topo_ds::face_tolerance(self.try_as_occt()?).map_err(B123dError::occt)
    }

    fn is_planar(&self) -> Result<bool> {
        face_is_planar_impl(self)
    }

    fn geom_type(&self) -> Result<GeomType> {
        let code = geom::face_surface_type(self.try_as_occt()?).map_err(B123dError::occt)?;
        Ok(GeomType::from_occt_surface_int(code).unwrap_or(GeomType::Other))
    }

    fn uv_bounds(&self) -> Result<UvBounds> {
        face_uv_bounds_impl(self)
    }

    fn position_at(&self, u: f64, v: f64) -> Result<Vector> {
        if !u.is_finite() || !v.is_finite() {
            return Err(B123dError::invalid_argument(
                "position_at (u, v) parameters must be finite",
            ));
        }
        let face_occt = self.try_as_occt()?;
        let surf = geom::face_geom_surface(face_occt).map_err(B123dError::occt)?;
        let (u_raw, v_raw) = self.uv_bounds()?.denormalize(u, v);
        let arr = geom::geom_surface_value(&surf, u_raw, v_raw).map_err(B123dError::occt)?;
        Ok(Vector::from(arr))
    }

    fn normal_at_with_options(&self, u: f64, v: f64, options: FaceNormalOptions) -> Result<Vector> {
        if !u.is_finite() || !v.is_finite() {
            return Err(B123dError::invalid_argument(
                "normal_at (u, v) parameters must be finite",
            ));
        }
        let (u_raw, v_raw) = if options.normalized_uv {
            self.uv_bounds()?.denormalize(u, v)
        } else {
            (u, v)
        };
        face_normal_raw_uv(self, u_raw, v_raw, options.respect_orientation)
    }

    fn normal_at_point(&self, point: impl VectorLike) -> Result<Vector> {
        Ok(self.project_point(point)?.normal)
    }

    fn sample_at(&self, u: f64, v: f64, options: FaceNormalOptions) -> Result<SurfaceSample> {
        face_sample_impl(self, u, v, options)
    }

    fn project_point(&self, point: impl VectorLike) -> Result<SurfaceSample> {
        let pt = point.to_vector();
        if !pt.x.is_finite() || !pt.y.is_finite() || !pt.z.is_finite() {
            return Err(B123dError::invalid_argument(
                "project_point coordinates must be finite",
            ));
        }
        let face_occt = self.try_as_occt()?;
        let surf = geom::face_geom_surface(face_occt).map_err(B123dError::occt)?;
        let proj =
            geom::geom_project_point_on_surface(&surf, pt.to_array()).map_err(B123dError::occt)?;
        if !proj.found {
            return Err(B123dError::invalid_geometry(
                "point could not be projected onto face surface",
            ));
        }
        let normal = face_normal_raw_uv(self, proj.u, proj.v, true)?;
        Ok(SurfaceSample::new(
            Vector::from(proj.point),
            normal,
            proj.u,
            proj.v,
        ))
    }

    fn location_at(&self, u: f64, v: f64, x_dir: Option<Vector>) -> Result<Location> {
        if !u.is_finite() || !v.is_finite() {
            return Err(B123dError::invalid_argument(
                "location_at (u, v) parameters must be finite",
            ));
        }
        let bounds = self.uv_bounds()?;
        let (u_raw, v_raw) = bounds.denormalize(u, v);
        face_location_raw_uv(self, u_raw, v_raw, Some(bounds), x_dir)
    }

    fn location_at_point(&self, point: impl VectorLike, x_dir: Option<Vector>) -> Result<Location> {
        let sample = self.project_point(point)?;
        let bounds = self.uv_bounds().ok();
        face_location_raw_uv(self, sample.u, sample.v, bounds, x_dir)
    }

    fn faces(&self) -> Result<ShapeList<Face>> {
        let _ = self.try_as_occt()?;
        Ok(ShapeList(vec![self.clone()]))
    }

    fn outer_wire(&self) -> Result<Wire> {
        let wires = self.wires()?;
        if wires.is_empty() {
            return Err(B123dError::invalid_geometry("face has no boundary wires"));
        }
        if wires.len() == 1 {
            return Ok(wires.into_vec().remove(0));
        }
        let mut best: Option<(Wire, (f64, f64))> = None;
        for wire in wires {
            let score = wire_outer_score(self, &wire);
            let replace = match &best {
                None => true,
                Some((_, best_score)) => {
                    score.0 > best_score.0 + TOLERANCE
                        || ((score.0 - best_score.0).abs() <= TOLERANCE && score.1 > best_score.1)
                }
            };
            if replace {
                best = Some((wire, score));
            }
        }
        best.map(|(w, _)| w)
            .ok_or_else(|| B123dError::invalid_geometry("face has no boundary wires"))
    }

    fn inner_wires(&self) -> Result<ShapeList<Wire>> {
        let wires = self.wires()?;
        if wires.len() <= 1 {
            return Ok(ShapeList::new());
        }
        let outer = self.outer_wire()?;
        let inners: Vec<Wire> = wires.into_iter().filter(|w| !w.is_same(&outer)).collect();
        Ok(ShapeList(inners))
    }

    fn offset_2d(&self, amount: f64, kind: Kind) -> Result<ShapeList<Face>> {
        if !amount.is_finite() {
            return Err(B123dError::invalid_argument(
                "offset_2d amount must be finite",
            ));
        }
        let face_occt = self.try_as_occt()?;
        if amount == 0.0 {
            return Ok(ShapeList(vec![Face(self.deep_copy()?)]));
        }
        if !self.is_planar()? {
            return Err(B123dError::offset_failure(
                "offset_2d requires a planar face; use offset() for curved surfaces",
            ));
        }

        let expected_normal = self.normal_at(0.5, 0.5)?;
        let empty_extra = topo_ds::shape_make_compound();
        let algo = fillet_offset::ffi::make_offset_2d_face(
            face_occt,
            &empty_extra,
            amount,
            0.0,
            kind.to_occt_int() as u8,
            false,
            false,
        )
        .map_err(|e| B123dError::offset_failure(e.to_string()))?;

        let raw_result = AlgoResult::from_raw(algo).shape;
        let offset_shape = Shape::from_raw_checked(raw_result)
            .map_err(|_| B123dError::offset_failure("offset_2d collapsed the face to empty"))?;
        let offset_wires = explore_typed::<Wire>(&offset_shape, ShapeType::Wire)?.into_vec();
        let mut faces = build_faces_from_offset_wires(offset_wires, expected_normal)?;
        for f in &mut *faces {
            f.with_meta_from(self);
        }
        Ok(faces)
    }

    fn offset(&self, amount: f64) -> Result<Self> {
        if !amount.is_finite() {
            return Err(B123dError::invalid_argument("offset amount must be finite"));
        }
        let face_occt = self.try_as_occt()?;
        if amount == 0.0 {
            return Ok(Face(self.deep_copy()?));
        }

        let algo = fillet_offset::ffi::make_offset_shape_by_join(
            face_occt,
            amount,
            TOLERANCE,
            offset_mode::SKIN,
            true,
            false,
            join_type::INTERSECTION,
            true,
        )
        .or_else(|_| fillet_offset::ffi::make_offset_shape_by_simple(face_occt, amount))
        .map_err(|e| B123dError::offset_failure(e.to_string()))?;

        let shape = Shape::from_raw_checked(AlgoResult::from_raw(algo).shape)
            .map_err(|_| B123dError::offset_failure("offset produced null shape"))?;
        let mut result = match shape.shape_type() {
            ShapeType::Face => Face(shape),
            _ => {
                let faces = explore_typed::<Face>(&shape, ShapeType::Face)?;
                if faces.len() == 1 {
                    faces.into_vec().remove(0)
                } else {
                    return Err(B123dError::offset_failure(format!(
                        "Face::offset expected 1 resulting face, found {}",
                        faces.len()
                    )));
                }
            }
        };
        if result.area()? <= TOLERANCE {
            return Err(B123dError::offset_failure(format!(
                "offsetting Face by {amount} collapsed it to zero area"
            )));
        }
        result.with_meta_from(self);
        Ok(result)
    }

    fn thicken(&self, depth: f64, both: bool) -> Result<Solid> {
        if !depth.is_finite() || depth.abs() <= TOLERANCE {
            return Err(B123dError::invalid_argument(
                "thicken depth must be finite and non-zero",
            ));
        }
        let face_occt = self.try_as_occt()?;
        if self.is_planar()? {
            let normal = self.normal_at(0.5, 0.5)?;
            let raw = if both {
                let shifted = translate_shape(self.as_ref(), normal * (-depth))?;
                let vec = (normal * (2.0 * depth)).to_array();
                brep_builder::make_prism(shifted.as_occt(), &vec, true)
                    .map_err(|e| B123dError::offset_failure(e.to_string()))?
            } else {
                let vec = (normal * depth).to_array();
                brep_builder::make_prism(face_occt, &vec, true)
                    .map_err(|e| B123dError::offset_failure(e.to_string()))?
            };
            let mut solid = finalize_solid(raw)?;
            solid.with_meta_from(self);
            return Ok(solid);
        }

        let mut solid = thicken_via_occt(self.as_ref(), depth, both)?;
        solid.with_meta_from(self);
        Ok(solid)
    }

    fn fillet_2d(&self, radius: f64, vertices: &[Vertex]) -> Result<Self> {
        if !radius.is_finite() || radius <= 0.0 {
            return Err(B123dError::invalid_argument(
                "fillet_2d radius must be finite and positive",
            ));
        }
        let _ = self.try_as_occt()?;
        if vertices.is_empty() {
            return Ok(Face(self.deep_copy()?));
        }
        if !self.is_planar()? {
            return Err(B123dError::fillet_failure(
                "fillet_2d requires a planar face",
            ));
        }

        let inners = self.inner_wires()?;
        if inners.is_empty() {
            let matched = filter_vertices_on_shape(self.as_ref(), vertices)?;
            if matched.is_empty() {
                return Err(B123dError::invalid_argument(
                    "none of the provided vertices belong to this face",
                ));
            }
            return fillet_planar_face_direct(self, &matched, radius);
        }

        // BRepFilletAPI_MakeFillet2d merges inner/outer wires on faces with holes;
        // fillet each wire independently and rebuild the face (matching upstream).
        let expected_normal = self.normal_at(0.5, 0.5)?;
        let outer = self.outer_wire()?;
        let mut all_wires = Vec::with_capacity(1 + inners.len());
        all_wires.push(outer);
        all_wires.extend(inners);

        let mut any_matched = false;
        let mut rebuilt_wires = Vec::with_capacity(all_wires.len());
        for wire in all_wires {
            let matched = filter_vertices_on_shape(wire.as_ref(), vertices)?;
            if matched.is_empty() {
                rebuilt_wires.push(wire);
            } else {
                any_matched = true;
                let temp_face = build_face_from_wires_oriented(&wire, &[], expected_normal)?;
                let temp_matched = filter_vertices_on_shape(temp_face.as_ref(), &matched)?;
                let filleted = fillet_planar_face_direct(&temp_face, &temp_matched, radius)?;
                rebuilt_wires.push(filleted.outer_wire()?);
            }
        }
        if !any_matched {
            return Err(B123dError::invalid_argument(
                "none of the provided vertices belong to this face",
            ));
        }

        let mut out = build_face_from_wires_oriented(
            &rebuilt_wires[0],
            &rebuilt_wires[1..],
            expected_normal,
        )?;
        out.with_meta_from(self);
        Ok(out)
    }

    fn chamfer_2d(
        &self,
        distance: f64,
        distance2: Option<f64>,
        vertices: &[Vertex],
        edge: Option<&Edge>,
    ) -> Result<Self> {
        let d2 = distance2.unwrap_or(distance);
        if !distance.is_finite() || distance <= 0.0 || !d2.is_finite() || d2 <= 0.0 {
            return Err(B123dError::invalid_argument(
                "chamfer_2d distances must be finite and positive",
            ));
        }
        let _ = self.try_as_occt()?;
        if vertices.is_empty() {
            return Ok(Face(self.deep_copy()?));
        }
        if !self.is_planar()? {
            return Err(B123dError::fillet_failure(
                "chamfer_2d requires a planar face",
            ));
        }

        let inners = self.inner_wires()?;
        if inners.is_empty() {
            let matched = filter_vertices_on_shape(self.as_ref(), vertices)?;
            if matched.is_empty() {
                return Err(B123dError::invalid_argument(
                    "none of the provided vertices belong to this face",
                ));
            }
            return chamfer_planar_face_direct(self, &matched, distance, d2, edge);
        }

        let expected_normal = self.normal_at(0.5, 0.5)?;
        let outer = self.outer_wire()?;
        let mut all_wires = Vec::with_capacity(1 + inners.len());
        all_wires.push(outer);
        all_wires.extend(inners);

        let mut any_matched = false;
        let mut rebuilt_wires = Vec::with_capacity(all_wires.len());
        for wire in all_wires {
            let matched = filter_vertices_on_shape(wire.as_ref(), vertices)?;
            if matched.is_empty() {
                rebuilt_wires.push(wire);
            } else {
                any_matched = true;
                let temp_face = build_face_from_wires_oriented(&wire, &[], expected_normal)?;
                let temp_matched = filter_vertices_on_shape(temp_face.as_ref(), &matched)?;
                let chamfered =
                    chamfer_planar_face_direct(&temp_face, &temp_matched, distance, d2, edge)?;
                rebuilt_wires.push(chamfered.outer_wire()?);
            }
        }
        if !any_matched {
            return Err(B123dError::invalid_argument(
                "none of the provided vertices belong to this face",
            ));
        }

        let mut out = build_face_from_wires_oriented(
            &rebuilt_wires[0],
            &rebuilt_wires[1..],
            expected_normal,
        )?;
        out.with_meta_from(self);
        Ok(out)
    }

    fn chamfer_2d_angle(
        &self,
        distance: f64,
        angle_deg: f64,
        vertices: &[Vertex],
        edge: Option<&Edge>,
    ) -> Result<Self> {
        if !distance.is_finite() || distance <= 0.0 {
            return Err(B123dError::invalid_argument(
                "chamfer_2d_angle distance must be finite and positive",
            ));
        }
        if !angle_deg.is_finite() || angle_deg <= 0.0 || angle_deg >= 180.0 {
            return Err(B123dError::invalid_argument(
                "chamfer_2d_angle angle_deg must be in (0, 180)",
            ));
        }
        let _ = self.try_as_occt()?;
        if vertices.is_empty() {
            return Ok(Face(self.deep_copy()?));
        }
        if !self.is_planar()? {
            return Err(B123dError::fillet_failure(
                "chamfer_2d_angle requires a planar face",
            ));
        }

        let matched = filter_vertices_on_shape(self.as_ref(), vertices)?;
        if matched.is_empty() {
            return Err(B123dError::invalid_argument(
                "none of the provided vertices belong to this face",
            ));
        }
        chamfer_planar_face_angle_direct(self, &matched, distance, angle_deg * DEG2RAD, edge)
    }

    fn reversed(&self) -> Result<Self> {
        let raw = topo_ds::shape_reversed(self.try_as_occt()?);
        let mut out = Face::from_raw_checked(raw)?;
        out.with_meta_from(self);
        out.topo_path.clear();
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Mixin2D implementation for Shell
// ---------------------------------------------------------------------------

impl Mixin2D for Shell {
    fn tolerance(&self) -> Result<f64> {
        // Return maximum face tolerance across the shell (`mode = 1` = max in OCCT).
        fillet_offset::ffi::shape_analysis_tolerance(
            self.try_as_occt()?,
            1,
            ShapeType::Face.to_occt_int(),
        )
        .map_err(B123dError::occt)
    }

    fn is_planar(&self) -> Result<bool> {
        let faces = self.faces()?;
        if faces.is_empty() {
            return Ok(false);
        }
        if !faces[0].is_planar()? {
            return Ok(false);
        }
        if faces.len() == 1 {
            return Ok(true);
        }
        let ref_plane = faces[0].plane()?;
        for face in &faces[1..] {
            if !face.is_coplanar(&ref_plane)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn geom_type(&self) -> Result<GeomType> {
        let faces = self.faces()?;
        if faces.is_empty() {
            return Err(B123dError::invalid_geometry("shell contains no faces"));
        }
        let first = faces[0].geom_type()?;
        for face in &faces[1..] {
            if face.geom_type()? != first {
                return Ok(GeomType::Other);
            }
        }
        Ok(first)
    }

    fn uv_bounds(&self) -> Result<UvBounds> {
        let faces = self.faces()?;
        if faces.is_empty() {
            return Err(B123dError::invalid_geometry("shell contains no faces"));
        }
        let mut iter = faces.into_iter();
        let mut acc = iter
            .next()
            .ok_or_else(|| B123dError::invalid_geometry("shell contains no faces"))?
            .uv_bounds()?;
        for face in iter {
            acc = acc.union(face.uv_bounds()?);
        }
        Ok(acc)
    }

    fn position_at(&self, u: f64, v: f64) -> Result<Vector> {
        let (face, fu, fv) = shell_face_and_uv(self, u, v, FaceNormalOptions::default())?;
        face.position_at(fu, fv)
    }

    fn normal_at_with_options(&self, u: f64, v: f64, options: FaceNormalOptions) -> Result<Vector> {
        let (face, fu, fv) = shell_face_and_uv(self, u, v, options)?;
        face.normal_at_with_options(fu, fv, options)
    }

    fn normal_at_point(&self, point: impl VectorLike) -> Result<Vector> {
        Ok(self.project_point(point)?.normal)
    }

    fn sample_at(&self, u: f64, v: f64, options: FaceNormalOptions) -> Result<SurfaceSample> {
        let (face, fu, fv) = shell_face_and_uv(self, u, v, options)?;
        face.sample_at(fu, fv, options)
    }

    fn project_point(&self, point: impl VectorLike) -> Result<SurfaceSample> {
        let pt = point.to_vector();
        if !pt.x.is_finite() || !pt.y.is_finite() || !pt.z.is_finite() {
            return Err(B123dError::invalid_argument(
                "project_point coordinates must be finite",
            ));
        }
        let closest = shell_closest_face(self, pt)?;
        closest.project_point(pt)
    }

    fn location_at(&self, u: f64, v: f64, x_dir: Option<Vector>) -> Result<Location> {
        let (face, fu, fv) = shell_face_and_uv(self, u, v, FaceNormalOptions::default())?;
        face.location_at(fu, fv, x_dir)
    }

    fn location_at_point(&self, point: impl VectorLike, x_dir: Option<Vector>) -> Result<Location> {
        let pt = point.to_vector();
        let closest = shell_closest_face(self, pt)?;
        closest.location_at_point(pt, x_dir)
    }

    fn faces(&self) -> Result<ShapeList<Face>> {
        explore_typed(self.as_ref(), ShapeType::Face)
    }

    fn outer_wire(&self) -> Result<Wire> {
        let faces = self.faces()?;
        if faces.is_empty() {
            return Err(B123dError::invalid_geometry("shell contains no faces"));
        }
        if faces.len() == 1 {
            return faces[0].outer_wire();
        }
        let mut loops = shell_boundary_wires(self)?;
        if loops.is_empty() {
            return Err(B123dError::invalid_geometry(
                "closed shell has no outer boundary wire",
            ));
        }
        Ok(loops.remove(0))
    }

    fn inner_wires(&self) -> Result<ShapeList<Wire>> {
        let faces = self.faces()?;
        if faces.is_empty() {
            return Ok(ShapeList::new());
        }
        if faces.len() == 1 {
            return faces[0].inner_wires();
        }
        let mut loops = shell_boundary_wires(self)?;
        if loops.len() <= 1 {
            return Ok(ShapeList::new());
        }
        loops.remove(0);
        Ok(ShapeList(loops))
    }

    fn offset_2d(&self, amount: f64, kind: Kind) -> Result<ShapeList<Face>> {
        if !amount.is_finite() {
            return Err(B123dError::invalid_argument(
                "offset_2d amount must be finite",
            ));
        }
        let faces = self.faces()?;
        if faces.is_empty() {
            return Err(B123dError::invalid_geometry("shell contains no faces"));
        }
        let mut out = ShapeList::new();
        for face in faces {
            out.extend(face.offset_2d(amount, kind)?);
        }
        Ok(out)
    }

    fn offset(&self, amount: f64) -> Result<Self> {
        if !amount.is_finite() {
            return Err(B123dError::invalid_argument("offset amount must be finite"));
        }
        let shell_occt = self.try_as_occt()?;
        if amount == 0.0 {
            return Ok(Shell(self.deep_copy()?));
        }

        let algo = fillet_offset::ffi::make_offset_shape_by_join(
            shell_occt,
            amount,
            TOLERANCE,
            offset_mode::SKIN,
            true,
            false,
            join_type::INTERSECTION,
            true,
        )
        .or_else(|_| fillet_offset::ffi::make_offset_shape_by_simple(shell_occt, amount))
        .map_err(|e| B123dError::offset_failure(e.to_string()))?;

        let shape = Shape::from_raw_checked(AlgoResult::from_raw(algo).shape)
            .map_err(|_| B123dError::offset_failure("offset produced null shape"))?;
        let mut result = match shape.shape_type() {
            ShapeType::Shell => Shell(shape),
            _ => {
                let shells = explore_typed::<Shell>(&shape, ShapeType::Shell)?;
                if shells.len() == 1 {
                    shells.into_vec().remove(0)
                } else {
                    let faces = explore_typed::<Face>(&shape, ShapeType::Face)?.into_vec();
                    sew_faces_into_shell(&faces, TOLERANCE)?
                }
            }
        };
        if result.area()? <= TOLERANCE {
            return Err(B123dError::offset_failure(format!(
                "offsetting Shell by {amount} collapsed it to zero area"
            )));
        }
        result.with_meta_from(self);
        Ok(result)
    }

    fn thicken(&self, depth: f64, both: bool) -> Result<Solid> {
        if !depth.is_finite() || depth.abs() <= TOLERANCE {
            return Err(B123dError::invalid_argument(
                "thicken depth must be finite and non-zero",
            ));
        }
        let mut solid = thicken_via_occt(self.as_ref(), depth, both)?;
        solid.with_meta_from(self);
        Ok(solid)
    }

    fn fillet_2d(&self, radius: f64, vertices: &[Vertex]) -> Result<Self> {
        if !radius.is_finite() || radius <= 0.0 {
            return Err(B123dError::invalid_argument(
                "fillet_2d radius must be finite and positive",
            ));
        }
        let faces = self.faces()?;
        if faces.is_empty() {
            return Err(B123dError::invalid_geometry("shell contains no faces"));
        }
        if vertices.is_empty() {
            return Ok(Shell(self.deep_copy()?));
        }

        let mut updated = Vec::with_capacity(faces.len());
        let mut any_modified = false;
        for face in faces {
            let matched = filter_vertices_on_shape(face.as_ref(), vertices)?;
            if matched.is_empty() {
                updated.push(face);
            } else {
                any_modified = true;
                updated.push(face.fillet_2d(radius, &matched)?);
            }
        }
        if !any_modified {
            return Err(B123dError::invalid_argument(
                "none of the provided vertices belong to this shell",
            ));
        }
        let mut out = sew_faces_into_shell(&updated, TOLERANCE)?;
        out.with_meta_from(self);
        Ok(out)
    }

    fn chamfer_2d(
        &self,
        distance: f64,
        distance2: Option<f64>,
        vertices: &[Vertex],
        edge: Option<&Edge>,
    ) -> Result<Self> {
        let d2 = distance2.unwrap_or(distance);
        if !distance.is_finite() || distance <= 0.0 || !d2.is_finite() || d2 <= 0.0 {
            return Err(B123dError::invalid_argument(
                "chamfer_2d distances must be finite and positive",
            ));
        }
        let faces = self.faces()?;
        if faces.is_empty() {
            return Err(B123dError::invalid_geometry("shell contains no faces"));
        }
        if vertices.is_empty() {
            return Ok(Shell(self.deep_copy()?));
        }

        let mut updated = Vec::with_capacity(faces.len());
        let mut any_modified = false;
        for face in faces {
            let matched = filter_vertices_on_shape(face.as_ref(), vertices)?;
            if matched.is_empty() {
                updated.push(face);
            } else {
                any_modified = true;
                updated.push(face.chamfer_2d(distance, distance2, &matched, edge)?);
            }
        }
        if !any_modified {
            return Err(B123dError::invalid_argument(
                "none of the provided vertices belong to this shell",
            ));
        }
        let mut out = sew_faces_into_shell(&updated, TOLERANCE)?;
        out.with_meta_from(self);
        Ok(out)
    }

    fn chamfer_2d_angle(
        &self,
        distance: f64,
        angle_deg: f64,
        vertices: &[Vertex],
        edge: Option<&Edge>,
    ) -> Result<Self> {
        if !distance.is_finite() || distance <= 0.0 {
            return Err(B123dError::invalid_argument(
                "chamfer_2d_angle distance must be finite and positive",
            ));
        }
        if !angle_deg.is_finite() || angle_deg <= 0.0 || angle_deg >= 180.0 {
            return Err(B123dError::invalid_argument(
                "chamfer_2d_angle angle_deg must be in (0, 180)",
            ));
        }
        let faces = self.faces()?;
        if faces.is_empty() {
            return Err(B123dError::invalid_geometry("shell contains no faces"));
        }
        if vertices.is_empty() {
            return Ok(Shell(self.deep_copy()?));
        }

        let mut updated = Vec::with_capacity(faces.len());
        let mut any_modified = false;
        for face in faces {
            let matched = filter_vertices_on_shape(face.as_ref(), vertices)?;
            if matched.is_empty() {
                updated.push(face);
            } else {
                any_modified = true;
                updated.push(face.chamfer_2d_angle(distance, angle_deg, &matched, edge)?);
            }
        }
        if !any_modified {
            return Err(B123dError::invalid_argument(
                "none of the provided vertices belong to this shell",
            ));
        }
        let mut out = sew_faces_into_shell(&updated, TOLERANCE)?;
        out.with_meta_from(self);
        Ok(out)
    }

    fn reversed(&self) -> Result<Self> {
        let raw = topo_ds::shape_reversed(self.try_as_occt()?);
        let mut out = Shell::from_raw_checked(raw)?;
        out.with_meta_from(self);
        out.topo_path.clear();
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn make_rect_face(x0: f64, y0: f64, x1: f64, y1: f64, z: f64) -> Face {
        let pts = [
            x0, y0, z, //
            x1, y0, z, //
            x1, y1, z, //
            x0, y1, z, //
        ];
        let wire = brep_builder::make_polygon(&pts, true).expect("rect polygon");
        let face = brep_builder::make_face_from_wire(&wire, true).expect("rect face");
        Face::from_raw_checked(face).expect("valid Face")
    }

    fn make_rect_face_with_hole() -> Face {
        let outer_pts = [
            0.0, 0.0, 0.0, //
            10.0, 0.0, 0.0, //
            10.0, 10.0, 0.0, //
            0.0, 10.0, 0.0, //
        ];
        let inner_pts = [
            3.0, 3.0, 0.0, //
            3.0, 7.0, 0.0, //
            7.0, 7.0, 0.0, //
            7.0, 3.0, 0.0, //
        ];
        let outer = brep_builder::make_polygon(&outer_pts, true).expect("outer polygon");
        let inner = brep_builder::make_polygon(&inner_pts, true).expect("inner polygon");
        let unfixed = brep_builder::make_face_with_holes(&outer, &inner).expect("face with hole");
        let fixed =
            fillet_offset::ffi::shape_fix_face(&unfixed, TOLERANCE, true, false).expect("fix face");
        Face::from_raw_checked(fixed).expect("valid Face with hole")
    }

    fn make_box_shell(dx: f64, dy: f64, dz: f64) -> Shell {
        let box_solid = brep_builder::make_box(dx, dy, dz).expect("box");
        let shells = topo_ds::shape_explore(
            &box_solid,
            ShapeType::Shell.to_occt_int(),
            ShapeType::Shape.to_occt_int(),
        )
        .expect("explore shells");
        let raw_shell = topo_ds::compound_get_child(&shells, 0).expect("shell child");
        Shell::from_raw_checked(raw_shell).expect("valid Shell")
    }

    fn make_cylinder_lateral_face(radius: f64, height: f64) -> Face {
        let cyl = brep_builder::make_cylinder(radius, height, TAU).expect("cylinder");
        let faces = topo_ds::shape_explore(
            &cyl,
            ShapeType::Face.to_occt_int(),
            ShapeType::Shape.to_occt_int(),
        )
        .expect("explore faces");
        let n = topo_ds::compound_nb_children(&faces);
        for i in 0..n {
            let raw = topo_ds::compound_get_child(&faces, i).expect("face");
            let f = Face::from_raw_checked(raw).expect("Face");
            if f.geom_type().expect("geom_type") == GeomType::Cylinder {
                return f;
            }
        }
        panic!("cylinder lateral face not found");
    }

    fn make_two_face_planar_shell() -> Shell {
        let f1 = make_rect_face(0.0, 0.0, 10.0, 10.0, 0.0);
        let f2 = make_rect_face(10.0, 0.0, 20.0, 10.0, 0.0);
        f1.sew(&[f2], TOLERANCE).expect("sewn planar shell")
    }

    #[test]
    fn helper_types_uv_bounds_sample_and_options() {
        let mut b = UvBounds::new(0.0, 10.0, -2.0, 6.0);
        assert!(b.is_finite());
        assert!(!b.is_degenerate());
        assert!((b.u_span() - 10.0).abs() < 1e-12);
        assert!((b.v_span() - 8.0).abs() < 1e-12);
        assert!((b.area() - 80.0).abs() < 1e-12);
        assert_eq!(b.denormalize(0.5, 0.5), (5.0, 2.0));
        let (un, vn) = b.normalize(5.0, 2.0).expect("normalize");
        assert!((un - 0.5).abs() < 1e-12);
        assert!((vn - 0.5).abs() < 1e-12);
        assert!(b.contains(5.0, 2.0, 1e-6));
        assert!(!b.contains(12.0, 2.0, 1e-6));
        assert_eq!(b.clamp(12.0, -5.0), (10.0, -2.0));

        b.expand(12.0, -4.0);
        assert_eq!(b.to_array(), [0.0, 12.0, -4.0, 6.0]);

        let sample = SurfaceSample::new(Vector::new(1.0, 2.0, 3.0), Vector::Z, 0.5, 0.5);
        assert_eq!(sample.flipped().normal, -Vector::Z);
        let pln = sample.plane().expect("plane");
        assert!(pln.z_dir.approx_eq(Vector::Z, 1e-9));
        let loc = sample.location().expect("location");
        assert!(loc.position.approx_eq(Vector::new(1.0, 2.0, 3.0), 1e-9));

        let opts = FaceNormalOptions::default()
            .raw_uv()
            .ignore_orientation()
            .with_tolerance(1e-5);
        assert!(!opts.normalized_uv);
        assert!(!opts.respect_orientation);
        assert_eq!(opts.tolerance, 1e-5);
    }

    #[test]
    fn face_basic_queries_uv_normals_and_reversed() {
        let face = make_rect_face(0.0, 0.0, 10.0, 5.0, 2.0);
        assert_eq!(face.dim(), 2);
        assert!(face.is_valid());
        assert!((face.area().expect("area") - 50.0).abs() < 1e-6);
        assert!(face.is_planar().expect("is_planar"));
        assert_eq!(face.geom_type().expect("geom_type"), GeomType::Plane);

        let com = face.center_of_mass().expect("com");
        assert!(com.approx_eq(Vector::new(5.0, 2.5, 2.0), 1e-6));

        let bounds = face.uv_bounds().expect("uv_bounds");
        assert!(bounds.is_finite());
        assert!(!bounds.is_degenerate());

        let pos = face.position_at(0.5, 0.5).expect("position_at");
        assert!(pos.approx_eq(Vector::new(5.0, 2.5, 2.0), 1e-5));

        let n = face.normal_at(0.5, 0.5).expect("normal_at");
        assert!((n.length() - 1.0).abs() < 1e-9);
        assert!(n.approx_eq(Vector::Z, 1e-6));

        let n_pt = face
            .normal_at_point(Vector::new(2.0, 1.0, 2.0))
            .expect("normal_at_point");
        assert!(n_pt.approx_eq(n, 1e-6));

        let rev = face.reversed().expect("reversed");
        let n_rev = rev.normal_at(0.5, 0.5).expect("rev normal");
        assert!(n_rev.approx_eq(-n, 1e-6));
        let n_rev_raw = rev
            .normal_at_with_options(0.5, 0.5, FaceNormalOptions::default().ignore_orientation())
            .expect("rev raw normal");
        assert!(n_rev_raw.approx_eq(n, 1e-6));

        let loc = face.location_at(0.5, 0.5, None).expect("location_at");
        assert!(loc.position.approx_eq(Vector::new(5.0, 2.5, 2.0), 1e-5));
        assert!(loc.z_axis().direction.approx_eq(n, 1e-6));

        assert_eq!(face.wires().expect("wires").len(), 1);
        assert_eq!(face.edges().expect("edges").len(), 4);
        assert_eq!(face.vertices().expect("vertices").len(), 4);
        assert!(face.inner_wires().expect("inner_wires").is_empty());
        assert!(face.outer_wire().is_ok());

        let xy_at_2 = Plane::XY.offset(2.0);
        assert!(face.is_coplanar(&xy_at_2).expect("is_coplanar"));
        assert!(!face.is_coplanar(&Plane::XY).expect("not coplanar"));
    }

    #[test]
    fn face_with_hole_outer_inner_wires_and_is_inside_2d() {
        let face = make_rect_face_with_hole();
        // 10*10 - 4*4 = 84
        assert!((face.area().expect("area") - 84.0).abs() < 1e-5);
        assert_eq!(face.wires().expect("wires").len(), 2);

        let outer = face.outer_wire().expect("outer_wire");
        let inners = face.inner_wires().expect("inner_wires");
        assert_eq!(inners.len(), 1);
        assert!(!outer.is_same(&inners[0]));

        let outer_len = topo_ds::shape_linear_props(outer.as_occt())
            .expect("outer len")
            .mass;
        let inner_len = topo_ds::shape_linear_props(inners[0].as_occt())
            .expect("inner len")
            .mass;
        assert!((outer_len - 40.0).abs() < 1e-5);
        assert!((inner_len - 16.0).abs() < 1e-5);

        // Material point, boundary point, hole center, exterior point, off-plane point.
        assert!(face
            .is_inside_2d((1.0, 1.0, 0.0), TOLERANCE)
            .expect("material"));
        assert!(face
            .is_inside_2d((0.0, 5.0, 0.0), TOLERANCE)
            .expect("boundary"));
        assert!(!face
            .is_inside_2d((5.0, 5.0, 0.0), TOLERANCE)
            .expect("in hole"));
        assert!(!face
            .is_inside_2d((15.0, 5.0, 0.0), TOLERANCE)
            .expect("outside"));
        assert!(!face
            .is_inside_2d((1.0, 1.0, 2.0), TOLERANCE)
            .expect("off-plane"));
    }

    #[test]
    fn face_curved_cylinder_queries_and_offset() {
        let cyl_face = make_cylinder_lateral_face(5.0, 10.0);
        assert_eq!(cyl_face.geom_type().expect("geom_type"), GeomType::Cylinder);
        assert!(!cyl_face.is_planar().expect("not planar"));
        assert!(cyl_face.plane().is_err());

        let expected_area = TAU * 5.0 * 10.0;
        assert!((cyl_face.area().expect("area") - expected_area).abs() < 1e-4);

        let bounds = cyl_face.uv_bounds().expect("uv_bounds");
        assert!((bounds.u_span() - TAU).abs() < 1e-4);
        assert!((bounds.v_span() - 10.0).abs() < 1e-4);

        let sample = cyl_face
            .sample_at(0.25, 0.5, FaceNormalOptions::default())
            .expect("sample_at");
        // Point on radius-5 cylinder at mid-height z = 5
        let radial = (sample.point.x.hypot(sample.point.y) - 5.0).abs();
        assert!(radial < 1e-4);
        assert!((sample.point.z - 5.0).abs() < 1e-4);
        assert!(sample.normal.z.abs() < 1e-5);

        let grown = cyl_face.offset(2.0).expect("offset cylinder");
        let expected_grown_area = TAU * 7.0 * 10.0;
        assert!((grown.area().expect("grown area") - expected_grown_area).abs() < 1e-3);
    }

    #[test]
    fn face_offset_2d_fillet_2d_chamfer_2d_and_thicken() {
        let face = make_rect_face(0.0, 0.0, 10.0, 10.0, 0.0);

        // 2D offset outward by 2 with sharp corners => 14x14 = 196
        let expanded = face
            .offset_2d(2.0, Kind::Intersection)
            .expect("offset_2d intersection");
        assert_eq!(expanded.len(), 1);
        assert!((expanded[0].area().expect("expanded area") - 196.0).abs() < 1e-4);

        // 2D offset inward by -2 => 6x6 = 36
        let shrunk = face.offset_2d(-2.0, Kind::Arc).expect("offset_2d inward");
        assert_eq!(shrunk.len(), 1);
        assert!((shrunk[0].area().expect("shrunk area") - 36.0).abs() < 1e-4);

        // 2D fillet all 4 corners with radius 1 => 100 - (4 - pi) * 1^2
        let verts = face.vertices().expect("verts").into_vec();
        let filleted = face.fillet_2d(1.0, &verts).expect("fillet_2d");
        let expected_fillet_area = 100.0 - (4.0 - PI);
        assert!((filleted.area().expect("fillet area") - expected_fillet_area).abs() < 1e-4);

        // 2D symmetric chamfer 1 vertex by (2, 2) => 100 - 0.5 * 2 * 2 = 98
        let chamfered = face
            .chamfer_2d(2.0, None, &verts[..1], None)
            .expect("chamfer_2d");
        assert!((chamfered.area().expect("chamfer area") - 98.0).abs() < 1e-4);

        // 2D asymmetric chamfer 1 vertex by (2, 3) => 100 - 0.5 * 2 * 3 = 97
        let asym = face
            .chamfer_2d(2.0, Some(3.0), &verts[..1], None)
            .expect("chamfer_2d asym");
        assert!((asym.area().expect("asym chamfer area") - 97.0).abs() < 1e-4);

        // 2D distance-angle chamfer (2, 45 deg) => symmetric 2x2 triangle cut => area 98
        let ang_chamfer = face
            .chamfer_2d_angle(2.0, 45.0, &verts[..1], None)
            .expect("chamfer_2d_angle");
        assert!((ang_chamfer.area().expect("angle chamfer area") - 98.0).abs() < 1e-4);

        // Fillet on a face with a hole preserves the hole
        let holed = make_rect_face_with_hole();
        let outer_w = holed.outer_wire().expect("outer");
        let outer_verts =
            explore_typed::<Vertex>(outer_w.as_ref(), ShapeType::Vertex).expect("outer verts");
        let holed_filleted = holed
            .fillet_2d(1.0, &outer_verts)
            .expect("fillet face with hole");
        let expected_holed_area = (100.0 - 16.0) - (4.0 - PI);
        assert!(
            (holed_filleted.area().expect("holed fillet area") - expected_holed_area).abs() < 1e-3
        );
        assert_eq!(holed_filleted.inner_wires().expect("holes kept").len(), 1);

        // Thicken single-sided by 4 => volume 400
        let solid = face.thicken(4.0, false).expect("thicken single");
        let vol = topo_ds::shape_volume_props(solid.as_occt())
            .expect("volume")
            .mass;
        assert!((vol - 400.0).abs() < 1e-4);

        // Thicken both sides by 4 => volume 800
        let solid_both = face.thicken(4.0, true).expect("thicken both");
        let vol_both = topo_ds::shape_volume_props(solid_both.as_occt())
            .expect("volume both")
            .mass;
        assert!((vol_both - 800.0).abs() < 1e-4);
    }

    #[test]
    fn shell_queries_sew_offset_and_thicken() {
        let box_shell = make_box_shell(10.0, 20.0, 30.0);
        assert_eq!(box_shell.dim(), 2);
        assert!(box_shell.is_valid());
        assert_eq!(box_shell.faces().expect("faces").len(), 6);
        assert_eq!(box_shell.edges().expect("edges").len(), 12);
        assert_eq!(box_shell.vertices().expect("vertices").len(), 8);
        assert_eq!(box_shell.geom_type().expect("geom_type"), GeomType::Plane);
        assert!(!box_shell.is_planar().expect("box shell not planar"));
        let expected_area = 2.0 * (10.0 * 20.0 + 20.0 * 30.0 + 10.0 * 30.0);
        assert!((box_shell.area().expect("area") - expected_area).abs() < 1e-4);
        assert!(box_shell
            .center_of_mass()
            .expect("com")
            .approx_eq(Vector::new(5.0, 10.0, 15.0), 1e-5));
        assert!(box_shell.outer_wire().is_err());
        assert!(box_shell.inner_wires().expect("inner_wires").is_empty());

        // Point on top face of box shell
        let top_pt = Vector::new(5.0, 10.0, 30.0);
        assert!(box_shell.is_inside_2d(top_pt, TOLERANCE).expect("on top"));
        assert!(!box_shell
            .is_inside_2d((5.0, 10.0, 15.0), TOLERANCE)
            .expect("hollow interior"));
        let top_n = box_shell.normal_at_point(top_pt).expect("top normal");
        assert!(top_n.approx_eq(Vector::Z, 1e-5));

        let rev_shell = box_shell.reversed().expect("rev shell");
        assert!(rev_shell
            .normal_at_point(top_pt)
            .expect("rev top normal")
            .approx_eq(-Vector::Z, 1e-5));

        // Sewn two-face planar shell
        let planar_shell = make_two_face_planar_shell();
        assert!(planar_shell.is_planar().expect("planar shell"));
        assert!((planar_shell.area().expect("area") - 200.0).abs() < 1e-4);
        let outer = planar_shell.outer_wire().expect("planar shell outer_wire");
        let perim = topo_ds::shape_linear_props(outer.as_occt())
            .expect("perim")
            .mass;
        assert!((perim - 60.0).abs() < 1e-4);

        // Thicken planar shell into a solid (single-sided and both-sided)
        let thick = planar_shell.thicken(2.0, false).expect("thicken shell");
        let thick_vol = topo_ds::shape_volume_props(thick.as_occt())
            .expect("thick vol")
            .mass;
        assert!((thick_vol - 400.0).abs() < 1e-3);

        let thick_both = planar_shell.thicken(2.0, true).expect("thicken shell both");
        let thick_both_vol = topo_ds::shape_volume_props(thick_both.as_occt())
            .expect("thick both vol")
            .mass;
        assert!((thick_both_vol - 800.0).abs() < 1e-3);

        // Curved cylinder face thicken: outer R=6, inner R=5, h=10 => pi*(36-25)*10 = 110*pi
        let cyl = make_cylinder_lateral_face(5.0, 10.0);
        let cyl_thick = cyl.thicken(1.0, false).expect("thicken cylinder face");
        let cyl_vol = topo_ds::shape_volume_props(cyl_thick.as_occt())
            .expect("cyl vol")
            .mass;
        assert!((cyl_vol - 110.0 * PI).abs() < 1e-2);
    }

    #[test]
    fn null_shape_and_invalid_arguments_return_errors() {
        let null_face = Face::null();
        assert!(!null_face.is_valid());
        assert!(matches!(null_face.area(), Err(B123dError::NullShape)));
        assert!(matches!(null_face.reversed(), Err(B123dError::NullShape)));
        assert!(matches!(
            null_face.is_inside_2d((0.0, 0.0, 0.0), TOLERANCE),
            Err(B123dError::NullShape)
        ));

        let rect = make_rect_face(0.0, 0.0, 10.0, 10.0, 0.0);
        assert!(matches!(
            rect.fillet_2d(-1.0, &[]),
            Err(B123dError::InvalidArgument(_))
        ));
        assert!(matches!(
            rect.chamfer_2d(0.0, None, &[], None),
            Err(B123dError::InvalidArgument(_))
        ));
        assert!(matches!(
            rect.thicken(0.0, false),
            Err(B123dError::InvalidArgument(_))
        ));
        assert!(matches!(
            rect.is_inside_2d((0.0, 0.0, 0.0), -1.0),
            Err(B123dError::InvalidArgument(_))
        ));
    }
}
