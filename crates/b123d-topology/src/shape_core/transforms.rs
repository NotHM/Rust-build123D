//! Placement, rigid/affine transformation methods, [`Movable`]
//! implementations, and algebraic operators (`+`, `-`, `&`, `*`) for shapes.

use std::ops::{Add, BitAnd, Mul, Sub};

use b123d_core::constants::TOLERANCE;
use b123d_core::geometry::{
    Axis, Location, LocationLike, Matrix, Movable, Plane, Pos, Rotation, Vector, VectorLike,
};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_builder;
use b123d_occt_sys::topo_ds;

use crate::composite::shape_location;
use crate::types::{Compound, Curve, Edge, Face, Part, Shape, Shell, Sketch, Solid, Vertex, Wire};

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn apply_located_raw(shape: &Shape, loc: Location) -> Result<Shape> {
    if shape.is_null() {
        return Err(B123dError::NullShape);
    }
    if shape.is_empty() {
        let mut empty = Shape::empty_compound();
        empty.with_meta_from(shape);
        return Ok(empty);
    }
    let trsf = loc.to_trsf4x4();
    let placed = topo_ds::shape_located(shape.as_occt(), &trsf.m).map_err(B123dError::occt)?;
    let mut out = Shape::from_raw(placed);
    out.with_meta_from(shape);
    Ok(out)
}

fn apply_matrix_exact(shape: &Shape, mat: &Matrix, force_gtransform: bool) -> Result<Shape> {
    if shape.is_null() {
        return Err(B123dError::NullShape);
    }
    if shape.is_empty() {
        let mut empty = Shape::empty_compound();
        empty.with_meta_from(shape);
        return Ok(empty);
    }
    let m = mat.to_trsf4x4().m;
    let raw = if !force_gtransform && mat.is_similarity() {
        brep_builder::transform_shape(shape.as_occt(), &m, true).map_err(B123dError::occt)?
    } else {
        brep_builder::gtransform_shape(shape.as_occt(), &m, true).map_err(B123dError::occt)?
    };
    let mut out = Shape::from_raw(raw);
    out.with_meta_from(shape);
    Ok(out)
}

// ---------------------------------------------------------------------------
// `Shape` placement & transformation methods
// ---------------------------------------------------------------------------

impl Shape {
    /// Return this shape's current local [`Location`] (`TopLoc_Location`).
    ///
    /// Returns [`Location::identity`] for null or empty shapes.
    #[inline]
    pub fn location(&self) -> Location {
        shape_location(self)
    }

    /// Return a shallow copy of this shape with its absolute location set to
    /// `loc`, preserving metadata.
    ///
    /// Mirrors upstream `Shape.located(loc)`.
    #[inline]
    pub fn located(&self, loc: impl LocationLike) -> Result<Shape> {
        apply_located_raw(self, loc.to_location())
    }

    /// Set this shape's absolute location to `loc` in place.
    ///
    /// Mirrors upstream `Shape.locate(loc)`.
    pub fn locate(&mut self, loc: impl LocationLike) -> Result<&mut Self> {
        if self.is_null() {
            return Err(B123dError::NullShape);
        }
        if !self.is_empty() {
            let trsf = loc.to_location().to_trsf4x4();
            self.inner =
                topo_ds::shape_located(self.as_occt(), &trsf.m).map_err(B123dError::occt)?;
        }
        Ok(self)
    }

    /// Return a shallow copy of this shape repositioned by the relative rigid
    /// transform `loc` (`loc * self.location()`), preserving metadata.
    ///
    /// Mirrors upstream `Shape.moved(loc)`.
    #[inline]
    pub fn moved(&self, loc: impl LocationLike) -> Result<Shape> {
        if self.is_null() {
            return Err(B123dError::NullShape);
        }
        if self.is_empty() {
            let mut empty = Shape::empty_compound();
            empty.with_meta_from(self);
            return Ok(empty);
        }
        let target = loc.to_location() * self.location();
        apply_located_raw(self, target)
    }

    /// Reposition this shape in place by the relative rigid transform `loc`
    /// (`loc * self.location()`).
    ///
    /// Mirrors upstream `Shape.move(loc)`.
    pub fn move_in_place(&mut self, loc: impl LocationLike) -> Result<&mut Self> {
        if self.is_null() {
            return Err(B123dError::NullShape);
        }
        if !self.is_empty() {
            let target = loc.to_location() * self.location();
            let trsf = target.to_trsf4x4();
            self.inner =
                topo_ds::shape_located(self.as_occt(), &trsf.m).map_err(B123dError::occt)?;
        }
        Ok(self)
    }

    /// Return a copy of this shape translated by `offset`.
    #[inline]
    pub fn translated(&self, offset: impl VectorLike) -> Result<Shape> {
        self.moved(Location::from_position(offset))
    }

    /// Return a copy of this shape rotated around `axis` by `angle_deg` degrees.
    #[inline]
    pub fn rotated(&self, axis: Axis, angle_deg: f64) -> Result<Shape> {
        if !angle_deg.is_finite() {
            return Err(B123dError::invalid_argument(format!(
                "rotation angle must be finite, got {angle_deg}"
            )));
        }
        self.moved(Rotation::from_axis_angle(axis, angle_deg))
    }

    /// Return a copy of this shape uniformly scaled by `factor` about `about`
    /// (defaulting to the shape's current location position).
    pub fn scaled(&self, factor: f64, about: Option<Vector>) -> Result<Shape> {
        if !factor.is_finite() || factor.abs() <= TOLERANCE {
            return Err(B123dError::invalid_argument(format!(
                "scale factor must be finite and non-zero, got {factor}"
            )));
        }
        let anchor = about.unwrap_or_else(|| self.location().position);
        let mat = Matrix::from_rows_3x4([
            [factor, 0.0, 0.0, anchor.x * (1.0 - factor)],
            [0.0, factor, 0.0, anchor.y * (1.0 - factor)],
            [0.0, 0.0, factor, anchor.z * (1.0 - factor)],
        ]);
        apply_matrix_exact(self, &mat, false)
    }

    /// Return a copy of this shape non-uniformly scaled by `factors` about
    /// `about` (defaulting to the shape's current location position).
    ///
    /// Uses `BRepBuilderAPI_GTransform`, which may convert analytic curves and
    /// surfaces to B-splines.
    pub fn scaled_non_uniform(
        &self,
        factors: impl VectorLike,
        about: Option<Vector>,
    ) -> Result<Shape> {
        let s = factors.to_vector();
        for (name, v) in [("sx", s.x), ("sy", s.y), ("sz", s.z)] {
            if !v.is_finite() || v.abs() <= TOLERANCE {
                return Err(B123dError::invalid_argument(format!(
                    "non-uniform scale factor {name} must be finite and non-zero, got {v}"
                )));
            }
        }
        let anchor = about.unwrap_or_else(|| self.location().position);
        let mat = Matrix::from_rows_3x4([
            [s.x, 0.0, 0.0, anchor.x * (1.0 - s.x)],
            [0.0, s.y, 0.0, anchor.y * (1.0 - s.y)],
            [0.0, 0.0, s.z, anchor.z * (1.0 - s.z)],
        ]);
        let is_uniform = (s.x - s.y).abs() <= TOLERANCE && (s.y - s.z).abs() <= TOLERANCE;
        apply_matrix_exact(self, &mat, !is_uniform)
    }

    /// Return a copy of this shape mirrored across `plane` (defaulting to
    /// [`Plane::XY`]).
    pub fn mirrored(&self, plane: Option<Plane>) -> Result<Shape> {
        let mirror_plane = plane.unwrap_or(Plane::XY);
        let n = mirror_plane.z_dir;
        let len = (n.x * n.x + n.y * n.y + n.z * n.z).sqrt();
        if !len.is_finite() || len <= TOLERANCE {
            return Err(B123dError::invalid_geometry(
                "mirror plane normal must be non-null",
            ));
        }
        let (nx, ny, nz) = (n.x / len, n.y / len, n.z / len);
        let d =
            nx * mirror_plane.origin.x + ny * mirror_plane.origin.y + nz * mirror_plane.origin.z;
        let mat = Matrix::from_rows_3x4([
            [
                1.0 - 2.0 * nx * nx,
                -2.0 * nx * ny,
                -2.0 * nx * nz,
                2.0 * d * nx,
            ],
            [
                -2.0 * ny * nx,
                1.0 - 2.0 * ny * ny,
                -2.0 * ny * nz,
                2.0 * d * ny,
            ],
            [
                -2.0 * nz * nx,
                -2.0 * nz * ny,
                1.0 - 2.0 * nz * nz,
                2.0 * d * nz,
            ],
        ]);
        apply_matrix_exact(self, &mat, false)
    }

    /// Return a copy of this shape transformed by the affine 4×4 `matrix`.
    ///
    /// Dispatches to `BRepBuilderAPI_Transform` when `matrix.is_similarity()`
    /// holds (preserving analytic geometry), and falls back to
    /// `BRepBuilderAPI_GTransform` for general affine transforms (non-uniform
    /// scale, shear).
    #[inline]
    pub fn transformed(&self, matrix: &Matrix) -> Result<Shape> {
        apply_matrix_exact(self, matrix, false)
    }
}

// ---------------------------------------------------------------------------
// `Movable` implementations for `Shape` and all 10 typed wrappers
// ---------------------------------------------------------------------------

impl Movable for Shape {
    #[inline]
    fn moved(&self, loc: Location) -> Self {
        if self.is_null() {
            return self.clone();
        }
        Shape::moved(self, loc).unwrap_or_else(|_| self.clone())
    }
}

macro_rules! impl_movable_wrapper {
    ($($ty:ident),+ $(,)?) => {
        $(
            impl Movable for $ty {
                #[inline]
                fn moved(&self, loc: Location) -> Self {
                    Self(Movable::moved(&self.0, loc))
                }
            }
        )+
    };
}

impl_movable_wrapper!(Vertex, Edge, Wire, Face, Shell, Solid, Compound, Curve, Sketch, Part);

// ---------------------------------------------------------------------------
// Algebraic boolean operators (`+`, `-`, `&`) on `Solid` and `Shape`
// ---------------------------------------------------------------------------

macro_rules! impl_bool_op {
    ($trait:ident, $method:ident, $shape_fn:ident, $lhs:ty, $rhs:ty) => {
        impl $trait<$rhs> for $lhs {
            type Output = Result<Shape>;

            #[inline]
            fn $method(self, rhs: $rhs) -> Self::Output {
                self.as_ref().$shape_fn(rhs)
            }
        }

        impl $trait<&$rhs> for $lhs {
            type Output = Result<Shape>;

            #[inline]
            fn $method(self, rhs: &$rhs) -> Self::Output {
                self.as_ref().$shape_fn(rhs)
            }
        }

        impl $trait<$rhs> for &$lhs {
            type Output = Result<Shape>;

            #[inline]
            fn $method(self, rhs: $rhs) -> Self::Output {
                self.as_ref().$shape_fn(rhs)
            }
        }

        impl $trait<&$rhs> for &$lhs {
            type Output = Result<Shape>;

            #[inline]
            fn $method(self, rhs: &$rhs) -> Self::Output {
                self.as_ref().$shape_fn(rhs)
            }
        }
    };
}

impl_bool_op!(Add, add, fuse, Shape, Shape);
impl_bool_op!(Add, add, fuse, Solid, Solid);
impl_bool_op!(Add, add, fuse, Solid, Shape);
impl_bool_op!(Add, add, fuse, Shape, Solid);

impl_bool_op!(Sub, sub, cut, Shape, Shape);
impl_bool_op!(Sub, sub, cut, Solid, Solid);
impl_bool_op!(Sub, sub, cut, Solid, Shape);
impl_bool_op!(Sub, sub, cut, Shape, Solid);

impl_bool_op!(BitAnd, bitand, common, Shape, Shape);
impl_bool_op!(BitAnd, bitand, common, Solid, Solid);
impl_bool_op!(BitAnd, bitand, common, Solid, Shape);
impl_bool_op!(BitAnd, bitand, common, Shape, Solid);

// ---------------------------------------------------------------------------
// Placement multiplication (`Location` / `Pos` / `Rotation` / `Plane` * Shape)
// ---------------------------------------------------------------------------

macro_rules! impl_loc_mul_shape {
    ($loc:ty, [$($shape:ty),+ $(,)?]) => {
        $(
            impl Mul<$shape> for $loc {
                type Output = $shape;

                #[inline]
                fn mul(self, rhs: $shape) -> Self::Output {
                    Movable::moved(&rhs, self.to_location())
                }
            }

            impl Mul<&$shape> for $loc {
                type Output = $shape;

                #[inline]
                fn mul(self, rhs: &$shape) -> Self::Output {
                    Movable::moved(rhs, self.to_location())
                }
            }

            impl Mul<$shape> for &$loc {
                type Output = $shape;

                #[inline]
                fn mul(self, rhs: $shape) -> Self::Output {
                    Movable::moved(&rhs, self.to_location())
                }
            }

            impl Mul<&$shape> for &$loc {
                type Output = $shape;

                #[inline]
                fn mul(self, rhs: &$shape) -> Self::Output {
                    Movable::moved(rhs, self.to_location())
                }
            }
        )+
    };
}

impl_loc_mul_shape!(
    Location,
    [Shape, Vertex, Edge, Wire, Face, Shell, Solid, Compound, Curve, Sketch, Part]
);
impl_loc_mul_shape!(
    Pos,
    [Shape, Vertex, Edge, Wire, Face, Shell, Solid, Compound, Curve, Sketch, Part]
);
impl_loc_mul_shape!(
    Rotation,
    [Shape, Vertex, Edge, Wire, Face, Shell, Solid, Compound, Curve, Sketch, Part]
);
impl_loc_mul_shape!(
    Plane,
    [Shape, Vertex, Edge, Wire, Face, Shell, Solid, Compound, Curve, Sketch, Part]
);

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_box_solid(dx: f64, dy: f64, dz: f64) -> Solid {
        Solid::from_raw(brep_builder::make_box(dx, dy, dz).expect("make_box"))
    }

    fn approx(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn pos_mul_solid_sub_pos_mul_solid() {
        let a = make_box_solid(10.0, 10.0, 10.0);
        let b = make_box_solid(10.0, 10.0, 10.0);
        let diff = (Pos::new(0.0, 0.0, 0.0) * a - Pos::new(5.0, 0.0, 0.0) * b).unwrap();
        assert!(approx(diff.volume(), 500.0, 1e-4));

        let sum = (Pos::new(0.0, 0.0, 0.0) * make_box_solid(10.0, 10.0, 10.0)
            + Pos::new(5.0, 0.0, 0.0) * make_box_solid(10.0, 10.0, 10.0))
        .unwrap();
        assert!(approx(sum.volume(), 1500.0, 1e-4));

        let inter = ((Pos::new(0.0, 0.0, 0.0) * make_box_solid(10.0, 10.0, 10.0))
            & (Pos::new(5.0, 0.0, 0.0) * make_box_solid(10.0, 10.0, 10.0)))
        .unwrap();
        assert!(approx(inter.volume(), 500.0, 1e-4));
    }

    #[test]
    fn located_locate_moved_and_translated() {
        let mut s = make_box_solid(2.0, 4.0, 6.0).into_shape();
        let placed = s.located(Pos::new(10.0, 20.0, 30.0)).unwrap();
        let p = placed.location().position;
        assert!(approx(p.x, 10.0, 1e-6));
        assert!(approx(p.y, 20.0, 1e-6));
        assert!(approx(p.z, 30.0, 1e-6));

        let moved = placed.moved(Pos::new(1.0, 2.0, 3.0)).unwrap();
        let mp = moved.location().position;
        assert!(approx(mp.x, 11.0, 1e-6));
        assert!(approx(mp.y, 22.0, 1e-6));
        assert!(approx(mp.z, 33.0, 1e-6));

        s.locate(Pos::new(5.0, 6.0, 7.0)).unwrap();
        s.move_in_place(Pos::new(-1.0, -2.0, -3.0)).unwrap();
        assert!(approx(s.location().position.x, 4.0, 1e-6));
        assert!(approx(s.location().position.y, 4.0, 1e-6));
        assert!(approx(s.location().position.z, 4.0, 1e-6));

        let t = s.translated((2.0, 0.0, -4.0)).unwrap();
        assert!(approx(t.location().position.x, 6.0, 1e-6));
        assert!(approx(t.location().position.z, 0.0, 1e-6));
    }

    #[test]
    fn rotated_scaled_mirrored_and_transformed() {
        let b = make_box_solid(10.0, 2.0, 4.0).into_shape();

        // Rotate 90° around Z: box [0,10]x[0,2]x[0,4] -> [-2,0]x[0,10]x[0,4]
        let rot = b.rotated(Axis::Z, 90.0).unwrap();
        let rbb = rot.bounding_box().unwrap();
        assert!(approx(rbb.xmin, -2.0, 1e-5));
        assert!(approx(rbb.xmax, 0.0, 1e-5));
        assert!(approx(rbb.ymin, 0.0, 1e-5));
        assert!(approx(rbb.ymax, 10.0, 1e-5));

        // Uniform scale by 2.0 -> volume scales by 8x
        let sc = b.scaled(2.0, None).unwrap();
        assert!(approx(sc.volume(), 80.0 * 8.0, 1e-4));

        // Non-uniform scale by (2, 3, 4) -> volume scales by 24x
        let nsc = b.scaled_non_uniform((2.0, 3.0, 4.0), None).unwrap();
        assert!(approx(nsc.volume(), 80.0 * 24.0, 1e-3));

        // Mirror across XY plane -> Z spans [-4, 0]
        let mir = b.mirrored(Some(Plane::XY)).unwrap();
        let mbb = mir.bounding_box().unwrap();
        assert!(approx(mbb.zmin, -4.0, 1e-5));
        assert!(approx(mbb.zmax, 0.0, 1e-5));
        assert!(approx(mir.volume(), 80.0, 1e-4));

        // transformed with translation matrix
        let mat = Matrix::from_rows_3x4([
            [1.0, 0.0, 0.0, 7.0],
            [0.0, 1.0, 0.0, -3.0],
            [0.0, 0.0, 1.0, 2.0],
        ]);
        let xf = b.transformed(&mat).unwrap();
        let xbb = xf.bounding_box().unwrap();
        assert!(approx(xbb.xmin, 7.0, 1e-5));
        assert!(approx(xbb.ymin, -3.0, 1e-5));
        assert!(approx(xbb.zmin, 2.0, 1e-5));

        // Rotation / Location / Plane * wrapper types compile and preserve type
        let _s1: Solid = Rotation::from_euler(0.0, 0.0, 90.0) * make_box_solid(1.0, 1.0, 1.0);
        let _s2: Solid = Location::from_position((1.0, 2.0, 3.0)) * make_box_solid(1.0, 1.0, 1.0);
        let _s3: Solid = Plane::XY * make_box_solid(1.0, 1.0, 1.0);
        let _c: Compound = Pos::new(1.0, 0.0, 0.0) * Compound::empty();
        let _k: Curve = Pos::new(1.0, 0.0, 0.0) * Curve::empty();
        let _sk: Sketch = Pos::new(1.0, 0.0, 0.0) * Sketch::empty();
        let _p: Part = Pos::new(1.0, 0.0, 0.0) * Part::empty();
    }
}
