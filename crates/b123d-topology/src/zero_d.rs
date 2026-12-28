//! Zero-dimensional topology: [`Vertex`] methods and trait implementations.
//!
//! Ports upstream `build123d/topology/zero_d.py`.
//!
//! ## Trait Ownership Boundaries
//!
//! - `PartialEq`, `Eq`, and `Hash` are implemented in [`crate::shape_core`].
//! - `Movable`, `Add<Shape>`, `Sub<Shape>`, `BitAnd`, and `Mul` are owned by
//!   `shape_core::queries` / `shape_core::transforms` and intentionally omitted
//!   here to avoid duplicate trait implementations.

use std::fmt;
use std::ops::{Add, Sub};

use b123d_core::geometry::{BoundBox, Location, Matrix, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::{brep_builder, topo_ds};

use crate::types::{Edge, Shape, ShapeList, Vertex};
use crate::utils;

impl Vertex {
    /// Construct a [`Vertex`] at Cartesian coordinates `(x, y, z)`.
    pub fn new(x: f64, y: f64, z: f64) -> Result<Self> {
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return Err(B123dError::invalid_argument(format!(
                "vertex coordinates must be finite, got ({x}, {y}, {z})"
            )));
        }
        let raw = brep_builder::make_vertex(x, y, z).map_err(B123dError::occt)?;
        Self::from_raw_checked(raw)
    }

    /// Construct a [`Vertex`] from any [`VectorLike`] value.
    #[inline]
    pub fn from_vector(v: impl VectorLike) -> Result<Self> {
        let vec = v.to_vector();
        Self::new(vec.x, vec.y, vec.z)
    }

    /// Construct a [`Vertex`] from a `[x, y, z]` coordinate array.
    #[inline]
    pub fn from_point(p: [f64; 3]) -> Result<Self> {
        Self::new(p[0], p[1], p[2])
    }

    /// Construct a [`Vertex`] at the world origin `(0.0, 0.0, 0.0)`.
    #[inline]
    pub fn origin() -> Result<Self> {
        Self::new(0.0, 0.0, 0.0)
    }

    /// Fallibly extract the `[x, y, z]` coordinates (including `Location`).
    pub fn try_coords(&self) -> Result<[f64; 3]> {
        if self.is_null() {
            return Err(B123dError::NullShape);
        }
        topo_ds::vertex_point(self.as_occt()).map_err(B123dError::occt)
    }

    /// Extract the `[x, y, z]` coordinates (returns `[0.0, 0.0, 0.0]` if null).
    #[inline]
    fn coords_or_zero(&self) -> [f64; 3] {
        self.try_coords().unwrap_or([0.0, 0.0, 0.0])
    }

    /// The `X` coordinate of this vertex, including its current `Location`.
    #[inline]
    pub fn x(&self) -> f64 {
        self.coords_or_zero()[0]
    }

    /// The `Y` coordinate of this vertex, including its current `Location`.
    #[inline]
    pub fn y(&self) -> f64 {
        self.coords_or_zero()[1]
    }

    /// The `Z` coordinate of this vertex, including its current `Location`.
    #[inline]
    pub fn z(&self) -> f64 {
        self.coords_or_zero()[2]
    }

    /// Convert this vertex's position into a [`Vector`].
    #[inline]
    pub fn to_vector(&self) -> Vector {
        Vector::from(self.coords_or_zero())
    }

    /// Fallibly convert this vertex's position into a [`Vector`].
    #[inline]
    pub fn try_to_vector(&self) -> Result<Vector> {
        Ok(Vector::from(self.try_coords()?))
    }

    /// Convert this vertex's position into an `(x, y, z)` tuple.
    #[inline]
    pub fn to_tuple(&self) -> (f64, f64, f64) {
        let [x, y, z] = self.coords_or_zero();
        (x, y, z)
    }

    /// Geometric tolerance of this vertex (`BRep_Tool::Tolerance`).
    pub fn tolerance(&self) -> Result<f64> {
        if self.is_null() {
            return Err(B123dError::NullShape);
        }
        topo_ds::vertex_tolerance(self.as_occt()).map_err(B123dError::occt)
    }

    /// The center of a vertex is its own position.
    #[inline]
    pub fn center(&self) -> Vector {
        self.to_vector()
    }

    /// The volume of a vertex, which is always `0.0`.
    #[inline]
    pub const fn volume(&self) -> f64 {
        0.0
    }

    /// The surface area of a vertex, which is always `0.0`.
    #[inline]
    pub const fn area(&self) -> f64 {
        0.0
    }

    /// The mass of a vertex, which is always `0.0`.
    #[inline]
    pub const fn mass(&self) -> f64 {
        0.0
    }

    /// Euclidean distance between `self` and `other`.
    #[inline]
    pub fn distance_to(&self, other: &Vertex) -> f64 {
        (self.to_vector() - other.to_vector()).length()
    }

    /// Euclidean distance between `self` and a [`VectorLike`] point.
    #[inline]
    pub fn distance_to_point(&self, point: impl VectorLike) -> f64 {
        (self.to_vector() - point.to_vector()).length()
    }

    /// Compute the axis-aligned [`BoundBox`] of this vertex.
    pub fn bounding_box(&self, tolerance: Option<f64>, optimal: bool) -> Result<BoundBox> {
        if self.is_null() {
            return Ok(BoundBox::empty());
        }
        let tol = tolerance.unwrap_or(0.0);
        let data =
            topo_ds::shape_bounding_box(self.as_occt(), optimal, tol).map_err(B123dError::occt)?;
        Ok(BoundBox::from_bbox_data(data))
    }

    /// Return a [`ShapeList`] containing `self` (or an empty list if null).
    pub fn vertices(&self) -> ShapeList<Vertex> {
        if self.is_null() {
            ShapeList::new()
        } else {
            ShapeList(vec![self.clone()])
        }
    }

    /// Return `self`.
    #[inline]
    pub fn vertex(&self) -> Vertex {
        self.clone()
    }

    /// Apply a rigid [`Location`] transform via `BRepBuilderAPI_Transform`.
    pub fn relocated(&self, loc: Location) -> Result<Vertex> {
        if self.is_null() {
            return Err(B123dError::NullShape);
        }
        let mat = loc.to_trsf4x4();
        let raw = brep_builder::transform_shape(self.as_occt(), &mat.m, true)
            .map_err(B123dError::occt)?;
        let mut out = Shape::from_raw(raw);
        out.with_meta_from(self);
        Vertex::try_from(out)
    }

    /// Return a new [`Vertex`] transformed by the 4×4 affine matrix `t_matrix`.
    ///
    /// Mirrors upstream `Vertex.transform_shape`.
    pub fn transform_matrix(&self, t_matrix: &Matrix) -> Result<Vertex> {
        let p = self.try_to_vector()?.transform(t_matrix, false);
        let mut v = Vertex::from_vector(p)?;
        v.with_meta_from(self);
        Ok(v)
    }
}

/// Find a shared [`Vertex`] (`IsSame`) between two [`Edge`]s, or `None` if
/// they do not share a vertex.
///
/// Mirrors upstream `topo_explore_common_vertex`.
#[inline]
pub fn topo_explore_common_vertex(edge1: &Edge, edge2: &Edge) -> Result<Option<Vertex>> {
    utils::explore_common_vertex(edge1, edge2)
}

// ---------------------------------------------------------------------------
// Geometry & formatting trait impls
// ---------------------------------------------------------------------------

impl VectorLike for Vertex {
    #[inline]
    fn to_vector(&self) -> Vector {
        Vertex::to_vector(self)
    }
}

impl fmt::Display for Vertex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_null() {
            f.write_str("Vertex()")
        } else {
            let [x, y, z] = self.coords_or_zero();
            write!(f, "Vertex({x:?}, {y:?}, {z:?})")
        }
    }
}

// ---------------------------------------------------------------------------
// Arithmetic operators (`Add<Vector>`, `Sub<Vector>`, `Sub<Vertex> -> Vector`)
// ---------------------------------------------------------------------------

impl Add<Vector> for Vertex {
    type Output = Vertex;

    #[inline]
    fn add(self, rhs: Vector) -> Vertex {
        Vertex::from_vector(self.to_vector() + rhs)
            .expect("Vertex + Vector requires finite coordinates")
    }
}

impl Add<Vector> for &Vertex {
    type Output = Vertex;

    #[inline]
    fn add(self, rhs: Vector) -> Vertex {
        Vertex::from_vector(self.to_vector() + rhs)
            .expect("Vertex + Vector requires finite coordinates")
    }
}

impl Sub<Vector> for Vertex {
    type Output = Vertex;

    #[inline]
    fn sub(self, rhs: Vector) -> Vertex {
        Vertex::from_vector(self.to_vector() - rhs)
            .expect("Vertex - Vector requires finite coordinates")
    }
}

impl Sub<Vector> for &Vertex {
    type Output = Vertex;

    #[inline]
    fn sub(self, rhs: Vector) -> Vertex {
        Vertex::from_vector(self.to_vector() - rhs)
            .expect("Vertex - Vector requires finite coordinates")
    }
}

impl Sub<Vertex> for Vertex {
    type Output = Vector;

    #[inline]
    fn sub(self, rhs: Vertex) -> Vector {
        self.to_vector() - rhs.to_vector()
    }
}

impl Sub<&Vertex> for &Vertex {
    type Output = Vector;

    #[inline]
    fn sub(self, rhs: &Vertex) -> Vector {
        self.to_vector() - rhs.to_vector()
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Solid;
    use b123d_core::geometry::Location;
    use b123d_occt_sys::brep_builder;

    #[test]
    fn constructors_and_coordinates() {
        let v = Vertex::new(1.0, 2.0, 3.0).unwrap();
        assert_eq!(v.x(), 1.0);
        assert_eq!(v.y(), 2.0);
        assert_eq!(v.z(), 3.0);
        assert_eq!(v.to_tuple(), (1.0, 2.0, 3.0));
        assert_eq!(v.to_vector(), Vector::new(1.0, 2.0, 3.0));
        assert_eq!(v.center(), Vector::new(1.0, 2.0, 3.0));
        assert_eq!(VectorLike::to_vector(&v), Vector::new(1.0, 2.0, 3.0));

        let v2 = Vertex::from_vector((4.0, 5.0)).unwrap();
        assert_eq!(v2.to_tuple(), (4.0, 5.0, 0.0));

        let v3 = Vertex::from_point([7.0, 8.0, 9.0]).unwrap();
        assert_eq!(v3.to_tuple(), (7.0, 8.0, 9.0));

        let o = Vertex::origin().unwrap();
        assert_eq!(o.to_tuple(), (0.0, 0.0, 0.0));

        assert!(Vertex::new(f64::NAN, 0.0, 0.0).is_err());
        assert!(Vertex::new(f64::INFINITY, 0.0, 0.0).is_err());
    }

    #[test]
    fn coordinates_include_location() {
        let v = Vertex::new(1.0, 0.0, 0.0).unwrap();
        let moved = Vertex::from_raw_checked(
            topo_ds::shape_located(
                v.as_occt(),
                &Location::from_position((1.0, 2.0, 3.0)).to_trsf4x4().m,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(moved.to_tuple(), (2.0, 2.0, 3.0));
    }

    #[test]
    fn properties_distance_bbox_and_vertices() {
        let a = Vertex::new(1.0, 2.0, 3.0).unwrap();
        let b = Vertex::new(4.0, 6.0, 3.0).unwrap();
        assert_eq!(a.volume(), 0.0);
        assert_eq!(a.area(), 0.0);
        assert_eq!(a.mass(), 0.0);
        assert!(a.tolerance().unwrap() > 0.0);
        assert!((a.distance_to(&b) - 5.0).abs() < 1e-12);
        assert!((a.distance_to_point((4.0, 6.0, 3.0)) - 5.0).abs() < 1e-12);

        let bb = a.bounding_box(None, true).unwrap();
        assert!(!bb.is_empty());
        assert!(bb.center().approx_eq(Vector::new(1.0, 2.0, 3.0), 1e-6));

        assert_eq!(a.vertices().len(), 1);
        assert!(Vertex::null().vertices().is_empty());
    }

    #[test]
    fn arithmetic_and_display() {
        let a = Vertex::new(1.0, 2.0, 3.0).unwrap();
        let offset = Vector::new(10.0, -4.0, 2.0);

        let sum = &a + offset;
        assert_eq!(sum.to_tuple(), (11.0, -2.0, 5.0));

        let diff_v = a.clone() - offset;
        assert_eq!(diff_v.to_tuple(), (-9.0, 6.0, 1.0));

        let delta: Vector = &sum - &a;
        assert!(delta.approx_eq(offset, 1e-12));

        let delta_owned: Vector = sum - a;
        assert!(delta_owned.approx_eq(offset, 1e-12));

        assert_eq!(format!("{}", Vertex::null()), "Vertex()");
        assert_eq!(
            format!("{}", Vertex::new(0.0, 0.0, 0.0).unwrap()),
            "Vertex(0.0, 0.0, 0.0)"
        );
    }

    #[test]
    fn transform_and_common_vertex() {
        let v = Vertex::new(1.0, 2.0, 3.0).unwrap();
        let moved = v
            .relocated(Location::from_position((5.0, -2.0, 1.0)))
            .unwrap();
        assert!(moved
            .to_vector()
            .approx_eq(Vector::new(6.0, 0.0, 4.0), 1e-9));

        let mut m = Matrix::default();
        m.data[(0, 0)] = 2.0;
        m.data[(1, 3)] = 10.0;
        let tv = v.transform_matrix(&m).unwrap();
        assert!(tv.to_vector().approx_eq(Vector::new(2.0, 12.0, 3.0), 1e-9));

        let box_solid =
            Solid::from_raw_checked(brep_builder::make_box(5.0, 5.0, 5.0).unwrap()).unwrap();
        let edges = utils::explore_edges(&box_solid).unwrap();
        let any_shared = edges[1..]
            .iter()
            .any(|e| topo_explore_common_vertex(&edges[0], e).unwrap().is_some());
        assert!(any_shared);
    }
}
