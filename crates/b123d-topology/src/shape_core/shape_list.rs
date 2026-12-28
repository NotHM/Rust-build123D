//! Filtering, sorting, grouping, and sub-shape extraction helpers for
//! [`ShapeList<T>`] and [`GroupBy<K, T>`].
//!
//! Mirrors upstream `build123d/topology/shape_core.py` (`ShapeList` and
//! `GroupBy`) without duplicating the foundational container traits and
//! accessors already implemented in `crate::types`.

use std::cmp::Ordering;

use b123d_core::enums::{GeomType, ShapeType};
use b123d_core::geometry::{Axis, Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::{brep_builder, geom, hlr_extrema, topo_ds};

use crate::types::{Edge, Face, GroupBy, Shape, ShapeList, Shell, Solid, Vertex, Wire};

use super::{extract_subshapes, ShapeInput};

// ---------------------------------------------------------------------------
// Internal geometry & query helpers (direct `topo_ds` / `geom` calls)
// ---------------------------------------------------------------------------

/// Round `value` to `tol_digits` decimal places, normalizing `-0.0` to `0.0`.
#[inline]
fn round_to_digits(value: f64, tol_digits: i32) -> f64 {
    if !value.is_finite() {
        return value;
    }
    let factor = 10.0_f64.powi(tol_digits);
    let rounded = (value * factor).round() / factor;
    if rounded == 0.0 {
        0.0
    } else {
        rounded
    }
}

/// Deterministic definition-order rank for [`GeomType`] (used for sorting
/// groups without requiring `Ord` on `b123d_core::enums::GeomType`).
#[inline]
const fn geom_type_rank(gt: GeomType) -> u8 {
    match gt {
        GeomType::Plane => 0,
        GeomType::Cylinder => 1,
        GeomType::Cone => 2,
        GeomType::Sphere => 3,
        GeomType::Torus => 4,
        GeomType::Bezier => 5,
        GeomType::BSpline => 6,
        GeomType::Revolution => 7,
        GeomType::Extrusion => 8,
        GeomType::Offset => 9,
        GeomType::Line => 10,
        GeomType::Circle => 11,
        GeomType::Ellipse => 12,
        GeomType::Hyperbola => 13,
        GeomType::Parabola => 14,
        GeomType::Other => 15,
    }
}

/// Query the geometric curve/surface classification of an `Edge` or `Face`.
///
/// Returns `None` for null shapes or topological kinds without a curve/surface
/// classification (e.g. `Vertex`, `Wire`, `Solid`).
fn shape_geom_type(shape: &Shape) -> Option<GeomType> {
    if shape.is_null() {
        return None;
    }
    match shape.shape_type() {
        ShapeType::Edge => geom::edge_curve_type(shape.as_occt())
            .ok()
            .and_then(GeomType::from_occt_curve_int),
        ShapeType::Face => geom::face_surface_type(shape.as_occt())
            .ok()
            .and_then(GeomType::from_occt_surface_int),
        _ => None,
    }
}

/// Compute a representative center point for `shape` using `BRepGProp` (or
/// vertex coordinates / bounding-box midpoint fallback).
fn shape_center(shape: &Shape) -> Vector {
    if shape.is_null() {
        return Vector::ZERO;
    }
    match shape.shape_type() {
        ShapeType::Vertex => topo_ds::vertex_point(shape.as_occt())
            .map(Vector::from)
            .unwrap_or(Vector::ZERO),
        ShapeType::Edge | ShapeType::Wire => topo_ds::shape_linear_props(shape.as_occt())
            .map(|p| Vector::from(p.center_of_mass))
            .unwrap_or_else(|_| bbox_center(shape)),
        ShapeType::Face | ShapeType::Shell => topo_ds::shape_surface_props(shape.as_occt())
            .map(|p| Vector::from(p.center_of_mass))
            .unwrap_or_else(|_| bbox_center(shape)),
        ShapeType::Solid | ShapeType::CompSolid | ShapeType::Compound => {
            if let Ok(vp) = topo_ds::shape_volume_props(shape.as_occt()) {
                if vp.mass.abs() > f64::EPSILON {
                    return Vector::from(vp.center_of_mass);
                }
            }
            if let Ok(sp) = topo_ds::shape_surface_props(shape.as_occt()) {
                if sp.mass.abs() > f64::EPSILON {
                    return Vector::from(sp.center_of_mass);
                }
            }
            if let Ok(lp) = topo_ds::shape_linear_props(shape.as_occt()) {
                if lp.mass.abs() > f64::EPSILON {
                    return Vector::from(lp.center_of_mass);
                }
            }
            bbox_center(shape)
        }
        ShapeType::Shape => Vector::ZERO,
    }
}

fn bbox_center(shape: &Shape) -> Vector {
    match topo_ds::shape_bounding_box(shape.as_occt(), false, 0.0) {
        Ok(b) if !b.is_void => Vector::new(
            0.5 * (b.xmin + b.xmax),
            0.5 * (b.ymin + b.ymax),
            0.5 * (b.zmin + b.zmax),
        ),
        _ => Vector::ZERO,
    }
}

fn shape_length(shape: &Shape) -> f64 {
    if shape.is_null() {
        return 0.0;
    }
    topo_ds::shape_linear_props(shape.as_occt())
        .map(|p| p.mass)
        .unwrap_or(0.0)
}

fn shape_area(shape: &Shape) -> f64 {
    if shape.is_null() {
        return 0.0;
    }
    topo_ds::shape_surface_props(shape.as_occt())
        .map(|p| p.mass)
        .unwrap_or(0.0)
}

fn shape_volume(shape: &Shape) -> f64 {
    if shape.is_null() {
        return 0.0;
    }
    topo_ds::shape_volume_props(shape.as_occt())
        .map(|p| p.mass)
        .unwrap_or(0.0)
}

/// Minimum Euclidean distance from `shape` to a 3D point `target`.
fn shape_min_distance_to_point(
    shape: &Shape,
    target: Vector,
    target_vertex: Option<&Shape>,
) -> f64 {
    if shape.is_null() {
        return f64::INFINITY;
    }
    if let Some(v) = target_vertex {
        if let Ok(res) =
            hlr_extrema::ffi::extrema_dist_shape_shape(shape.as_occt(), v.as_occt(), 0.0, true)
        {
            return res.distance;
        }
    }
    (shape_center(shape) - target).length()
}

fn make_target_vertex(target: Vector) -> Option<Shape> {
    brep_builder::make_vertex(target.x, target.y, target.z)
        .ok()
        .map(Shape::from_raw)
}

/// Return the unit normal vector of a planar `Face`.
fn planar_face_normal(face: &Shape) -> Option<Vector> {
    let surf = geom::face_geom_surface(face.as_occt()).ok()?;
    let raw = match geom::geom_surface_normal(&surf, 0.0, 0.0) {
        Ok(n) => n,
        Err(_) => {
            let center = shape_center(face);
            let proj = geom::geom_project_point_on_surface(&surf, center.to_array()).ok()?;
            if !proj.found {
                return None;
            }
            geom::geom_surface_normal(&surf, proj.u, proj.v).ok()?
        }
    };
    Vector::from(raw).try_normalized().ok()
}

/// Estimate the unit axis of revolution for rotational surfaces
/// (`Cylinder`, `Cone`, `Torus`, `Revolution`).
///
/// For any surface of revolution, surface normals at fixed `v0` and three
/// equally spaced angles `u0`, `u0 + 2π/3`, `u0 + 4π/3` lie on a circle in a
/// plane perpendicular to the axis of revolution.
fn rotational_face_axis_dir(face: &Shape) -> Option<Vector> {
    let surf = geom::face_geom_surface(face.as_occt()).ok()?;
    let (u0, v0) = match geom::geom_project_point_on_surface(&surf, shape_center(face).to_array()) {
        Ok(proj) if proj.found => (proj.u, proj.v),
        _ => (0.0, 0.0),
    };
    let step = 2.0 * std::f64::consts::FRAC_PI_3;
    let n1 = Vector::from(geom::geom_surface_normal(&surf, u0, v0).ok()?);
    let n2 = Vector::from(geom::geom_surface_normal(&surf, u0 + step, v0).ok()?);
    let n3 = Vector::from(geom::geom_surface_normal(&surf, u0 + 2.0 * step, v0).ok()?);
    (n2 - n1).cross(n3 - n1).try_normalized().ok()
}

/// Return the unit tangent direction of a linear `Edge`.
fn linear_edge_direction(edge: &Shape) -> Option<Vector> {
    let curve = geom::edge_geom_curve(edge.as_occt()).ok()?;
    let [u1, _u2] = geom::edge_curve_bounds(edge.as_occt()).ok()?;
    let d1 = geom::geom_curve_d1(&curve, u1).ok()?;
    Vector::from(d1.d1).try_normalized().ok()
}

/// Determine the axis direction associated with `shape` for `filter_by_axis`:
/// - Planar `Face`: surface normal
/// - Rotational `Face` (`Cylinder`, `Cone`, `Torus`, `Revolution`): axis of revolution
/// - Linear `Edge`: tangent direction
fn shape_axis_direction(shape: &Shape) -> Option<Vector> {
    if shape.is_null() {
        return None;
    }
    match (shape.shape_type(), shape_geom_type(shape)) {
        (ShapeType::Face, Some(GeomType::Plane)) => planar_face_normal(shape),
        (
            ShapeType::Face,
            Some(GeomType::Cylinder | GeomType::Cone | GeomType::Torus | GeomType::Revolution),
        ) => rotational_face_axis_dir(shape),
        (ShapeType::Edge, Some(GeomType::Line)) => linear_edge_direction(shape),
        _ => None,
    }
}

/// Determine whether an `Edge` lies parallel to `plane` within `tolerance`.
fn edge_is_parallel_to_plane(edge: &Shape, plane: Plane, tolerance: f64) -> bool {
    if edge.is_null() {
        return false;
    }
    if shape_geom_type(edge) == Some(GeomType::Line) {
        return linear_edge_direction(edge)
            .is_some_and(|dir| dir.is_normal(plane.z_dir, tolerance));
    }
    let Ok(curve) = geom::edge_geom_curve(edge.as_occt()) else {
        return false;
    };
    let Ok([u1, u2]) = geom::edge_curve_bounds(edge.as_occt()) else {
        return false;
    };
    if !u1.is_finite() || !u2.is_finite() {
        return false;
    }
    let Ok(p0_arr) = geom::geom_curve_value(&curve, u1) else {
        return false;
    };
    let p0 = Vector::from(p0_arr);
    const SAMPLES: usize = 8;
    for i in 1..=SAMPLES {
        let t = i as f64 / SAMPLES as f64;
        let u = u1 + (u2 - u1) * t;
        let Ok(p_arr) = geom::geom_curve_value(&curve, u) else {
            return false;
        };
        let p = Vector::from(p_arr);
        if (p - p0).dot(plane.z_dir).abs() > tolerance {
            return false;
        }
    }
    true
}

/// Determine whether `shape` is parallel to `plane` within `tolerance`.
fn shape_is_parallel_to_plane(shape: &Shape, plane: Plane, tolerance: f64) -> bool {
    if shape.is_null() {
        return false;
    }
    match shape.shape_type() {
        ShapeType::Face => {
            if shape_geom_type(shape) != Some(GeomType::Plane) {
                return false;
            }
            planar_face_normal(shape).is_some_and(|n| plane.z_dir.is_parallel(n, tolerance))
        }
        ShapeType::Edge => edge_is_parallel_to_plane(shape, plane, tolerance),
        ShapeType::Wire => match extract_subshapes(shape, ShapeType::Edge) {
            Ok(edges) if !edges.is_empty() => edges
                .iter()
                .all(|e| edge_is_parallel_to_plane(e, plane, tolerance)),
            _ => false,
        },
        _ => false,
    }
}

/// Collect sub-shapes of `target_type` from every element of `list`.
fn extract_all_subshapes<T, U, F>(
    list: &ShapeList<T>,
    target_type: ShapeType,
    wrap: F,
) -> ShapeList<U>
where
    T: ShapeInput,
    F: Fn(Shape) -> U,
{
    let mut out = Vec::new();
    for item in &list.0 {
        if let Ok(subs) = extract_subshapes(item, target_type) {
            out.extend(subs.into_iter().map(&wrap));
        }
    }
    ShapeList(out)
}

/// Group cloned items by key while preserving first-seen group order.
fn group_by_key_preserve_order<T, K, F>(items: &[T], mut key_fn: F) -> GroupBy<K, T>
where
    T: Clone,
    K: PartialEq,
    F: FnMut(&T) -> K,
{
    let mut groups: Vec<(K, ShapeList<T>)> = Vec::new();
    for item in items {
        let key = key_fn(item);
        if let Some((_, bucket)) = groups.iter_mut().find(|(k, _)| *k == key) {
            bucket.0.push(item.clone());
        } else {
            groups.push((key, ShapeList(vec![item.clone()])));
        }
    }
    GroupBy { groups }
}

// ---------------------------------------------------------------------------
// General `ShapeList<T>` methods
// ---------------------------------------------------------------------------

impl<T> ShapeList<T> {
    /// Return a reference to the first element, or an error if the list is empty.
    pub fn first_or_err(&self) -> Result<&T> {
        self.0
            .first()
            .ok_or_else(|| B123dError::invalid_argument("ShapeList is empty"))
    }

    /// Return a reference to the last element, or an error if the list is empty.
    pub fn last_or_err(&self) -> Result<&T> {
        self.0
            .last()
            .ok_or_else(|| B123dError::invalid_argument("ShapeList is empty"))
    }

    /// Return a new [`ShapeList`] containing the elements of `self` followed by
    /// the elements of `other`.
    pub fn concat(&self, other: &ShapeList<T>) -> ShapeList<T>
    where
        T: Clone,
    {
        let mut out = Vec::with_capacity(self.0.len() + other.0.len());
        out.extend(self.0.iter().cloned());
        out.extend(other.0.iter().cloned());
        ShapeList(out)
    }

    /// Filter elements using a predicate closure.
    pub fn filter_by_fn<F>(&self, mut predicate: F) -> ShapeList<T>
    where
        T: Clone,
        F: FnMut(&T) -> bool,
    {
        ShapeList(
            self.0
                .iter()
                .filter(|item| predicate(item))
                .cloned()
                .collect(),
        )
    }

    /// Return a new [`ShapeList`] sorted ascending by a key closure.
    ///
    /// Evaluates `key_fn` exactly once per element.
    pub fn sort_by_fn<K, F>(&self, mut key_fn: F) -> ShapeList<T>
    where
        T: Clone,
        K: PartialOrd,
        F: FnMut(&T) -> K,
    {
        let mut keyed: Vec<(K, T)> = self
            .0
            .iter()
            .cloned()
            .map(|item| {
                let key = key_fn(&item);
                (key, item)
            })
            .collect();
        keyed.sort_by(|(a, _), (b, _)| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        ShapeList(keyed.into_iter().map(|(_, item)| item).collect())
    }

    /// Group elements by an arbitrary key closure, preserving first-seen key
    /// order. Keys need not implement `Hash` or `Ord`.
    pub fn group_by_fn<K, F>(&self, key_fn: F) -> GroupBy<K, T>
    where
        T: Clone,
        K: PartialEq,
        F: FnMut(&T) -> K,
    {
        group_by_key_preserve_order(&self.0, key_fn)
    }
}

// ---------------------------------------------------------------------------
// Shape-aware `ShapeList<T: ShapeInput>` methods
// ---------------------------------------------------------------------------

impl<T: ShapeInput> ShapeList<T> {
    /// Remove duplicate shapes sharing the same topological `IsSame` identity
    /// while preserving first-occurrence order.
    pub fn dedup_by_same(&self) -> ShapeList<T>
    where
        T: Clone,
    {
        let mut unique: Vec<T> = Vec::with_capacity(self.0.len());
        for item in &self.0 {
            let s = item.as_shape();
            if !unique.iter().any(|existing| existing.as_shape().is_same(s)) {
                unique.push(item.clone());
            }
        }
        ShapeList(unique)
    }

    /// Keep elements whose curve/surface [`GeomType`] matches `geom_type`.
    pub fn filter_by_geom_type(&self, geom_type: GeomType) -> ShapeList<T>
    where
        T: Clone,
    {
        ShapeList(
            self.0
                .iter()
                .filter(|item| shape_geom_type(item.as_shape()) == Some(geom_type))
                .cloned()
                .collect(),
        )
    }

    /// Keep planar faces whose normal, rotational faces whose axis of
    /// revolution, or linear edges whose tangent is parallel to `axis` within
    /// `tolerance` (degrees).
    pub fn filter_by_axis(&self, axis: Axis, tolerance: f64) -> ShapeList<T>
    where
        T: Clone,
    {
        ShapeList(
            self.0
                .iter()
                .filter(|item| {
                    shape_axis_direction(item.as_shape())
                        .is_some_and(|dir| axis.direction.is_parallel(dir, tolerance))
                })
                .cloned()
                .collect(),
        )
    }

    /// Keep planar faces, edges, or wires parallel to `plane` within `tolerance`.
    ///
    /// Angular comparison for planar faces and linear edges uses `tolerance` in
    /// degrees; non-linear curve coplanarity uses `tolerance` in model units.
    pub fn filter_by_plane(&self, plane: Plane, tolerance: f64) -> ShapeList<T>
    where
        T: Clone,
    {
        ShapeList(
            self.0
                .iter()
                .filter(|item| shape_is_parallel_to_plane(item.as_shape(), plane, tolerance))
                .cloned()
                .collect(),
        )
    }

    /// Keep shapes whose center coordinate along `axis` falls within
    /// `[minimum, maximum]` (controlled by `inclusive = (min_incl, max_incl)`),
    /// sorted ascending along `axis`.
    pub fn filter_by_position(
        &self,
        axis: Axis,
        minimum: f64,
        maximum: f64,
        inclusive: (bool, bool),
    ) -> ShapeList<T>
    where
        T: Clone,
    {
        let mut kept: Vec<(f64, T)> = self
            .0
            .iter()
            .filter_map(|item| {
                let pos = (shape_center(item.as_shape()) - axis.position).dot(axis.direction);
                let low_ok = if inclusive.0 {
                    pos >= minimum
                } else {
                    pos > minimum
                };
                let high_ok = if inclusive.1 {
                    pos <= maximum
                } else {
                    pos < maximum
                };
                (low_ok && high_ok).then(|| (pos, item.clone()))
            })
            .collect();
        kept.sort_by(|(a, _), (b, _)| a.total_cmp(b));
        ShapeList(kept.into_iter().map(|(_, item)| item).collect())
    }

    /// Sort shapes by the coordinate of their center projected onto `axis`.
    pub fn sort_by_axis(&self, axis: Axis, reverse: bool) -> ShapeList<T>
    where
        T: Clone,
    {
        let mut keyed: Vec<(f64, T)> = self
            .0
            .iter()
            .map(|item| {
                let pos = (shape_center(item.as_shape()) - axis.position).dot(axis.direction);
                (pos, item.clone())
            })
            .collect();
        keyed.sort_by(|(a, _), (b, _)| {
            let ord = a.total_cmp(b);
            if reverse {
                ord.reverse()
            } else {
                ord
            }
        });
        ShapeList(keyed.into_iter().map(|(_, item)| item).collect())
    }

    /// Sort shapes by minimum Euclidean distance to `target`.
    pub fn sort_by_distance(&self, target: impl VectorLike, reverse: bool) -> ShapeList<T>
    where
        T: Clone,
    {
        let pt = target.to_vector();
        let target_v = make_target_vertex(pt);
        let mut keyed: Vec<(f64, T)> = self
            .0
            .iter()
            .map(|item| {
                let dist = shape_min_distance_to_point(item.as_shape(), pt, target_v.as_ref());
                (dist, item.clone())
            })
            .collect();
        keyed.sort_by(|(a, _), (b, _)| {
            let ord = a.total_cmp(b);
            if reverse {
                ord.reverse()
            } else {
                ord
            }
        });
        ShapeList(keyed.into_iter().map(|(_, item)| item).collect())
    }

    /// Sort shapes by linear length (`BRepGProp::LinearProperties`).
    pub fn sort_by_length(&self, reverse: bool) -> ShapeList<T>
    where
        T: Clone,
    {
        let mut keyed: Vec<(f64, T)> = self
            .0
            .iter()
            .map(|item| (shape_length(item.as_shape()), item.clone()))
            .collect();
        keyed.sort_by(|(a, _), (b, _)| {
            let ord = a.total_cmp(b);
            if reverse {
                ord.reverse()
            } else {
                ord
            }
        });
        ShapeList(keyed.into_iter().map(|(_, item)| item).collect())
    }

    /// Sort shapes by surface area (`BRepGProp::SurfaceProperties`).
    pub fn sort_by_area(&self, reverse: bool) -> ShapeList<T>
    where
        T: Clone,
    {
        let mut keyed: Vec<(f64, T)> = self
            .0
            .iter()
            .map(|item| (shape_area(item.as_shape()), item.clone()))
            .collect();
        keyed.sort_by(|(a, _), (b, _)| {
            let ord = a.total_cmp(b);
            if reverse {
                ord.reverse()
            } else {
                ord
            }
        });
        ShapeList(keyed.into_iter().map(|(_, item)| item).collect())
    }

    /// Sort shapes by enclosed volume (`BRepGProp::VolumeProperties`).
    pub fn sort_by_volume(&self, reverse: bool) -> ShapeList<T>
    where
        T: Clone,
    {
        let mut keyed: Vec<(f64, T)> = self
            .0
            .iter()
            .map(|item| (shape_volume(item.as_shape()), item.clone()))
            .collect();
        keyed.sort_by(|(a, _), (b, _)| {
            let ord = a.total_cmp(b);
            if reverse {
                ord.reverse()
            } else {
                ord
            }
        });
        ShapeList(keyed.into_iter().map(|(_, item)| item).collect())
    }

    /// Group shapes by their center coordinate projected onto `axis`, rounded
    /// to `tol_digits` decimal places, with groups sorted ascending by key.
    pub fn group_by_axis(&self, axis: Axis, tol_digits: i32) -> GroupBy<f64, T>
    where
        T: Clone,
    {
        let mut grouped = group_by_key_preserve_order(&self.0, |item| {
            let pos = (shape_center(item.as_shape()) - axis.position).dot(axis.direction);
            round_to_digits(pos, tol_digits)
        });
        grouped.groups.sort_by(|(a, _), (b, _)| a.total_cmp(b));
        grouped
    }

    /// Group shapes by minimum Euclidean distance to `target`, rounded to
    /// `tol_digits` decimal places, with groups sorted ascending by key.
    pub fn group_by_distance(&self, target: impl VectorLike, tol_digits: i32) -> GroupBy<f64, T>
    where
        T: Clone,
    {
        let pt = target.to_vector();
        let target_v = make_target_vertex(pt);
        let mut grouped = group_by_key_preserve_order(&self.0, |item| {
            let dist = shape_min_distance_to_point(item.as_shape(), pt, target_v.as_ref());
            round_to_digits(dist, tol_digits)
        });
        grouped.groups.sort_by(|(a, _), (b, _)| a.total_cmp(b));
        grouped
    }

    /// Group shapes by [`GeomType`] (non-edge/face shapes fall under
    /// [`GeomType::Other`]), with groups sorted in [`GeomType`] definition order.
    pub fn group_by_geom_type(&self) -> GroupBy<GeomType, T>
    where
        T: Clone,
    {
        let mut grouped = group_by_key_preserve_order(&self.0, |item| {
            shape_geom_type(item.as_shape()).unwrap_or(GeomType::Other)
        });
        grouped.groups.sort_by_key(|(gt, _)| geom_type_rank(*gt));
        grouped
    }

    /// Extract all [`Vertex`] sub-shapes from every shape in this list.
    pub fn vertices(&self) -> ShapeList<Vertex> {
        extract_all_subshapes(self, ShapeType::Vertex, Vertex)
    }

    /// Extract all [`Edge`] sub-shapes from every shape in this list.
    pub fn edges(&self) -> ShapeList<Edge> {
        extract_all_subshapes(self, ShapeType::Edge, Edge)
    }

    /// Extract all [`Wire`] sub-shapes from every shape in this list.
    pub fn wires(&self) -> ShapeList<Wire> {
        extract_all_subshapes(self, ShapeType::Wire, Wire)
    }

    /// Extract all [`Face`] sub-shapes from every shape in this list.
    pub fn faces(&self) -> ShapeList<Face> {
        extract_all_subshapes(self, ShapeType::Face, Face)
    }

    /// Extract all [`Shell`] sub-shapes from every shape in this list.
    pub fn shells(&self) -> ShapeList<Shell> {
        extract_all_subshapes(self, ShapeType::Shell, Shell)
    }

    /// Extract all [`Solid`] sub-shapes from every shape in this list.
    pub fn solids(&self) -> ShapeList<Solid> {
        extract_all_subshapes(self, ShapeType::Solid, Solid)
    }
}

// ---------------------------------------------------------------------------
// Additional `GroupBy<K, T>` methods
// ---------------------------------------------------------------------------

impl<K, T> GroupBy<K, T> {
    /// Sort groups ascending by key in place.
    pub fn sort_groups_by_key(&mut self)
    where
        K: PartialOrd,
    {
        self.groups
            .sort_by(|(a, _), (b, _)| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    }

    /// Reverse the order of groups in place.
    pub fn reverse_groups(&mut self) {
        self.groups.reverse();
    }

    /// Flatten all groups into a single [`ShapeList<T>`] preserving group and
    /// element order.
    pub fn flatten(self) -> ShapeList<T> {
        let total: usize = self.groups.iter().map(|(_, g)| g.0.len()).sum();
        let mut out = Vec::with_capacity(total);
        for (_, group) in self.groups {
            out.extend(group.0);
        }
        ShapeList(out)
    }

    /// Transform each group's [`ShapeList<T>`] into a [`ShapeList<U>`],
    /// preserving group keys and order.
    pub fn map_groups<U, F>(self, mut f: F) -> GroupBy<K, U>
    where
        F: FnMut(&K, ShapeList<T>) -> ShapeList<U>,
    {
        let groups = self
            .groups
            .into_iter()
            .map(|(k, g)| {
                let mapped = f(&k, g);
                (k, mapped)
            })
            .collect();
        GroupBy { groups }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_box(p1: [f64; 3], p2: [f64; 3]) -> Shape {
        Shape::from_raw(brep_builder::make_box_two_pts(&p1, &p2).expect("make_box_two_pts"))
    }

    fn make_cylinder(radius: f64, height: f64) -> Shape {
        Shape::from_raw(
            brep_builder::make_cylinder(radius, height, std::f64::consts::TAU)
                .expect("make_cylinder"),
        )
    }

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual} (diff = {})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn filter_by_geom_type_axis_and_plane_on_box_and_cylinder() {
        let bx = make_box([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]);
        let list = ShapeList(vec![bx.clone()]);

        let faces = list.faces();
        let edges = list.edges();
        let verts = list.vertices();
        let wires = list.wires();
        let shells = list.shells();
        let solids = list.solids();

        assert_eq!(faces.len(), 6);
        assert_eq!(edges.len(), 12);
        assert_eq!(verts.len(), 8);
        assert_eq!(wires.len(), 6);
        assert_eq!(shells.len(), 1);
        assert_eq!(solids.len(), 1);

        assert_eq!(faces.filter_by_geom_type(GeomType::Plane).len(), 6);
        assert_eq!(faces.filter_by_geom_type(GeomType::Cylinder).len(), 0);
        assert_eq!(edges.filter_by_geom_type(GeomType::Line).len(), 12);
        assert_eq!(verts.filter_by_axis(Axis::X, 1e-5).len(), 0);

        assert_eq!(faces.filter_by_axis(Axis::X, 1e-5).len(), 2);
        assert_eq!(faces.filter_by_axis(Axis::Y, 1e-5).len(), 2);
        assert_eq!(faces.filter_by_axis(Axis::Z, 1e-5).len(), 2);
        assert_eq!(edges.filter_by_axis(Axis::X, 1e-5).len(), 4);
        assert_eq!(edges.filter_by_axis(Axis::Y, 1e-5).len(), 4);
        assert_eq!(edges.filter_by_axis(Axis::Z, 1e-5).len(), 4);

        let cyl = ShapeList(vec![make_cylinder(1.0, 3.0)]);
        let cyl_faces = cyl.faces();
        let cyl_edges = cyl.edges();
        assert_eq!(cyl_faces.filter_by_geom_type(GeomType::Plane).len(), 2);
        assert_eq!(cyl_faces.filter_by_geom_type(GeomType::Cylinder).len(), 1);
        assert_eq!(cyl_faces.filter_by_axis(Axis::Z, 1e-5).len(), 3);
        assert_eq!(cyl_faces.filter_by_axis(Axis::X, 1e-5).len(), 0);
        assert_eq!(cyl_faces.filter_by_plane(Plane::XY, 1e-5).len(), 2);
        assert_eq!(cyl_edges.filter_by_plane(Plane::XY, 1e-5).len(), 2);
        assert_eq!(cyl.wires().filter_by_plane(Plane::XY, 1e-5).len(), 2);
    }

    #[test]
    fn filter_by_position_and_fn() {
        let bx = make_box([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]);
        let faces = ShapeList(vec![bx]).faces();

        let mid = faces.filter_by_position(Axis::Z, 0.0, 3.0, (false, false));
        assert_eq!(mid.len(), 4);
        let all_z = faces.filter_by_position(Axis::Z, 0.0, 3.0, (true, true));
        assert_eq!(all_z.len(), 6);
        let top_only = faces.filter_by_position(Axis::Z, 1.5, 3.0, (false, true));
        assert_eq!(top_only.len(), 1);
        assert_close(shape_center(top_only[0].as_shape()).z, 3.0, 1e-6);

        let big_faces = faces.filter_by_fn(|f| shape_area(f.as_shape()) > 4.0);
        assert_eq!(big_faces.len(), 2);
    }

    #[test]
    fn sort_by_axis_distance_length_area_volume_and_fn() {
        let bx = make_box([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]);
        let list = ShapeList(vec![bx]);

        let faces_by_area = list.faces().sort_by_area(false);
        assert_close(
            shape_area(faces_by_area.first_or_err().unwrap().as_shape()),
            2.0,
            1e-6,
        );
        assert_close(
            shape_area(faces_by_area.last_or_err().unwrap().as_shape()),
            6.0,
            1e-6,
        );

        let faces_by_area_desc = list.faces().sort_by_area(true);
        assert_close(
            shape_area(faces_by_area_desc.first_or_err().unwrap().as_shape()),
            6.0,
            1e-6,
        );

        let edges_by_len = list.edges().sort_by_length(false);
        assert_close(
            shape_length(edges_by_len.first_or_err().unwrap().as_shape()),
            1.0,
            1e-6,
        );
        assert_close(
            shape_length(edges_by_len.last_or_err().unwrap().as_shape()),
            3.0,
            1e-6,
        );

        let verts_by_z = list.vertices().sort_by_axis(Axis::Z, false);
        assert_close(shape_center(verts_by_z[0].as_shape()).z, 0.0, 1e-6);
        assert_close(shape_center(verts_by_z[7].as_shape()).z, 3.0, 1e-6);

        let verts_by_dist = list.vertices().sort_by_distance((0.0, 0.0, 0.0), false);
        let first_pt = shape_center(verts_by_dist[0].as_shape());
        let last_pt = shape_center(verts_by_dist[7].as_shape());
        assert_close(first_pt.length(), 0.0, 1e-6);
        assert_close(last_pt.length(), (14.0_f64).sqrt(), 1e-6);

        let sorted_by_fn = list.faces().sort_by_fn(|f| shape_center(f.as_shape()).z);
        assert_close(shape_center(sorted_by_fn[0].as_shape()).z, 0.0, 1e-6);
        assert_close(shape_center(sorted_by_fn[5].as_shape()).z, 3.0, 1e-6);

        let b_small = make_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
        let b_med = make_box([10.0, 0.0, 0.0], [12.0, 2.0, 2.0]);
        let b_big = make_box([20.0, 0.0, 0.0], [23.0, 3.0, 3.0]);
        let boxes = ShapeList(vec![b_med, b_big, b_small]).sort_by_volume(false);
        assert_close(shape_volume(&boxes[0]), 1.0, 1e-6);
        assert_close(shape_volume(&boxes[1]), 8.0, 1e-6);
        assert_close(shape_volume(&boxes[2]), 27.0, 1e-6);
    }

    #[test]
    fn group_by_operations_and_group_by_helpers() {
        let bx = make_box([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]);
        let verts = ShapeList(vec![bx.clone()]).vertices();
        let by_z = verts.group_by_axis(Axis::Z, 6);
        assert_eq!(by_z.len(), 2);
        assert_eq!(by_z.first().unwrap().len(), 4);
        assert_eq!(by_z.last().unwrap().len(), 4);
        assert_eq!(by_z.get(&0.0).unwrap().len(), 4);
        assert_eq!(by_z.get(&3.0).unwrap().len(), 4);

        let by_dist = verts.group_by_distance((0.0, 0.0, 0.0), 6);
        assert_eq!(by_dist.first().unwrap().len(), 1);
        assert_eq!(by_dist.last().unwrap().len(), 1);

        let cyl_faces = ShapeList(vec![make_cylinder(1.0, 3.0)]).faces();
        let by_geom = cyl_faces.group_by_geom_type();
        assert_eq!(by_geom.len(), 2);
        assert_eq!(by_geom.get(&GeomType::Plane).unwrap().len(), 2);
        assert_eq!(by_geom.get(&GeomType::Cylinder).unwrap().len(), 1);

        let mut by_area = ShapeList(vec![bx])
            .faces()
            .group_by_fn(|f| round_to_digits(shape_area(f.as_shape()), 4));
        assert_eq!(by_area.len(), 3);
        by_area.sort_groups_by_key();
        assert_close(*by_area.keys().next().unwrap(), 2.0, 1e-6);
        assert_close(*by_area.keys().last().unwrap(), 6.0, 1e-6);

        by_area.reverse_groups();
        assert_close(*by_area.keys().next().unwrap(), 6.0, 1e-6);

        let mapped = by_area
            .map_groups(|_k, group| ShapeList(group.into_vec().into_iter().take(1).collect()));
        assert_eq!(mapped.len(), 3);
        assert_eq!(mapped.flatten().len(), 3);
    }

    #[test]
    fn concat_dedup_and_error_helpers() {
        let empty: ShapeList<Shape> = ShapeList::new();
        assert!(empty.first_or_err().is_err());
        assert!(empty.last_or_err().is_err());

        let bx = make_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
        let faces = ShapeList(vec![bx]).faces();
        let dup = faces.concat(&faces);
        assert_eq!(dup.len(), 12);
        let deduped = dup.dedup_by_same();
        assert_eq!(deduped.len(), 6);
    }
}
