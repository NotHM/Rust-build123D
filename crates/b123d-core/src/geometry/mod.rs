//! Pure-geometry primitives, transforms, bounding boxes, colors, and core
//! conversion traits for `build123d-rs`.
//!
//! This module ports upstream `build123d/geometry.py` while keeping
//! `b123d-core` strictly acyclic (depending only on `b123d-occt-sys` and
//! pure-Rust crates, with no dependency on `b123d-topology`).
//!
//! ## Submodule Architecture
//!
//! - [`types`]: Canonical shared struct definitions (`Vector`, `Axis`, `Plane`,
//!   `Location`, `Rotation`/`Rot`, `Pos`, `Matrix`, `BoundBox`,
//!   `OrientedBoundBox`, `Color`, `RotationOrder`, `GeomIntersection`,
//!   `GeomObject`, `GeomEncoder`) and `pub(crate)` math/FFI helpers.
//! - Behavior submodules (wired after Wave 1B): `vector`, `axis`, `plane`,
//!   `location`, `matrix`, `bbox`, `obb`, `color`, `movable`.
//! - Core traits defined here: [`VectorLike`], [`LocationLike`], [`AxisLike`],
//!   [`PlaneLike`], [`AlignLike`], [`Movable`], and [`ShapeBBoxProvider`].

use b123d_occt_sys::Pnt3;
use nalgebra::{Point3, Vector3};

use crate::enums::{Align, Align2D, Align3D};
use crate::Result;

pub use crate::constants::{DEG2RAD, GEOM_KEY_DIGITS, RAD2DEG, TOL, TOLERANCE, TOL_DIGITS};

pub mod types;

pub mod axis;
pub mod bbox;
pub mod color;
pub mod location;
pub mod matrix;
pub mod movable;
pub mod obb;
pub mod plane;
pub mod vector;

pub use types::{
    from_json_value, to_json_value, Axis, BoundBox, Color, GeomEncoder, GeomIntersection,
    GeomObject, Location, Matrix, OrientedBoundBox, Plane, Pos, Rot, Rotation, RotationOrder,
    Vector,
};

// ---------------------------------------------------------------------------
// Core geometry traits
// ---------------------------------------------------------------------------

/// Types convertible into a 3D [`Vector`].
///
/// Mirrors upstream `VectorLike`. Implemented in `b123d-core` for [`Vector`],
/// 2D/3D `f64` tuples `(f64, f64)` and `(f64, f64, f64)`, fixed arrays
/// `[f64; 2]` and `[f64; 3]`, `nalgebra::Vector3<f64>`, `nalgebra::Point3<f64>`,
/// and `b123d_occt_sys::Pnt3`. Downstream `b123d-topology` implements this trait
/// for `Vertex`.
pub trait VectorLike {
    /// Convert this value into a 3D [`Vector`] (missing Z defaults to `0.0`).
    fn to_vector(&self) -> Vector;
}

impl<T: VectorLike + ?Sized> VectorLike for &T {
    #[inline]
    fn to_vector(&self) -> Vector {
        (*self).to_vector()
    }
}

impl VectorLike for Vector {
    #[inline]
    fn to_vector(&self) -> Vector {
        *self
    }
}

impl VectorLike for (f64, f64) {
    #[inline]
    fn to_vector(&self) -> Vector {
        Vector {
            x: self.0,
            y: self.1,
            z: 0.0,
        }
    }
}

impl VectorLike for (f64, f64, f64) {
    #[inline]
    fn to_vector(&self) -> Vector {
        Vector {
            x: self.0,
            y: self.1,
            z: self.2,
        }
    }
}

impl VectorLike for [f64; 2] {
    #[inline]
    fn to_vector(&self) -> Vector {
        Vector {
            x: self[0],
            y: self[1],
            z: 0.0,
        }
    }
}

impl VectorLike for [f64; 3] {
    #[inline]
    fn to_vector(&self) -> Vector {
        Vector {
            x: self[0],
            y: self[1],
            z: self[2],
        }
    }
}

impl VectorLike for Vector3<f64> {
    #[inline]
    fn to_vector(&self) -> Vector {
        Vector {
            x: self.x,
            y: self.y,
            z: self.z,
        }
    }
}

impl VectorLike for Point3<f64> {
    #[inline]
    fn to_vector(&self) -> Vector {
        Vector {
            x: self.x,
            y: self.y,
            z: self.z,
        }
    }
}

impl VectorLike for Pnt3 {
    #[inline]
    fn to_vector(&self) -> Vector {
        Vector {
            x: self.x,
            y: self.y,
            z: self.z,
        }
    }
}

/// Types convertible into a rigid 3D [`Location`].
///
/// Mirrors upstream `Location | Plane` (including `Pos` and `Rotation`).
/// Downstream `b123d-topology` may also implement this trait for planar frames
/// or joints.
pub trait LocationLike {
    /// Convert this value into a rigid [`Location`].
    fn to_location(&self) -> Location;
}

impl<T: LocationLike + ?Sized> LocationLike for &T {
    #[inline]
    fn to_location(&self) -> Location {
        (*self).to_location()
    }
}

impl LocationLike for Location {
    #[inline]
    fn to_location(&self) -> Location {
        *self
    }
}

impl LocationLike for Pos {
    #[inline]
    fn to_location(&self) -> Location {
        self.inner
    }
}

impl LocationLike for Rotation {
    #[inline]
    fn to_location(&self) -> Location {
        self.inner
    }
}

impl LocationLike for Plane {
    #[inline]
    fn to_location(&self) -> Location {
        Location::from_plane_raw(*self)
    }
}

/// Types convertible into a directed 3D [`Axis`].
///
/// Returns [`Result<Axis>`] so fallible downstream conversions (such as
/// extracting the start tangent axis of a `b123d-topology` `Edge`) share the
/// exact same trait boundary as infallible pure-geometry conversions.
pub trait AxisLike {
    /// Convert this value into an [`Axis`].
    fn to_axis(&self) -> Result<Axis>;
}

impl<T: AxisLike + ?Sized> AxisLike for &T {
    #[inline]
    fn to_axis(&self) -> Result<Axis> {
        (*self).to_axis()
    }
}

impl AxisLike for Axis {
    #[inline]
    fn to_axis(&self) -> Result<Axis> {
        Ok(*self)
    }
}

impl AxisLike for Plane {
    #[inline]
    fn to_axis(&self) -> Result<Axis> {
        Ok(Axis::from_raw_unchecked(self.origin, self.z_dir))
    }
}

impl AxisLike for Location {
    #[inline]
    fn to_axis(&self) -> Result<Axis> {
        let plane = self.to_plane_raw();
        Ok(Axis::from_raw_unchecked(plane.origin, plane.z_dir))
    }
}

impl AxisLike for Pos {
    #[inline]
    fn to_axis(&self) -> Result<Axis> {
        self.inner.to_axis()
    }
}

impl AxisLike for Rotation {
    #[inline]
    fn to_axis(&self) -> Result<Axis> {
        self.inner.to_axis()
    }
}

/// Types convertible into a right-handed 3D [`Plane`].
///
/// Returns [`Result<Plane>`] so downstream `b123d-topology` can implement this
/// trait for `Face` (failing with [`crate::B123dError::InvalidGeometry`] on
/// non-planar faces).
pub trait PlaneLike {
    /// Convert this value into a [`Plane`].
    fn to_plane(&self) -> Result<Plane>;
}

impl<T: PlaneLike + ?Sized> PlaneLike for &T {
    #[inline]
    fn to_plane(&self) -> Result<Plane> {
        (*self).to_plane()
    }
}

impl PlaneLike for Plane {
    #[inline]
    fn to_plane(&self) -> Result<Plane> {
        Ok(*self)
    }
}

impl PlaneLike for Location {
    #[inline]
    fn to_plane(&self) -> Result<Plane> {
        Ok(self.to_plane_raw())
    }
}

impl PlaneLike for Pos {
    #[inline]
    fn to_plane(&self) -> Result<Plane> {
        Ok(self.inner.to_plane_raw())
    }
}

impl PlaneLike for Rotation {
    #[inline]
    fn to_plane(&self) -> Result<Plane> {
        Ok(self.inner.to_plane_raw())
    }
}

impl PlaneLike for Axis {
    #[inline]
    fn to_plane(&self) -> Result<Plane> {
        let z_dir = self.direction;
        let x_dir = types::default_x_dir_for_normal(z_dir);
        let y_dir = types::cross_raw(z_dir, x_dir);
        Ok(Plane::from_raw_unchecked(
            self.position,
            x_dir,
            y_dir,
            z_dir,
        ))
    }
}

/// Alignment specification expandable into per-axis 3D `[Align; 3]`.
///
/// Mirrors upstream `Align | None | Align2D | Align3D` accepted by
/// `to_align_offset` and `BoundBox::to_align_offset`.
pub trait AlignLike {
    /// Expand this alignment specification into `[x, y, z]` axis alignments.
    fn to_align3(&self) -> [Align; 3];
}

impl<T: AlignLike + ?Sized> AlignLike for &T {
    #[inline]
    fn to_align3(&self) -> [Align; 3] {
        (*self).to_align3()
    }
}

impl AlignLike for Align {
    #[inline]
    fn to_align3(&self) -> [Align; 3] {
        [*self, *self, *self]
    }
}

impl AlignLike for Option<Align> {
    #[inline]
    fn to_align3(&self) -> [Align; 3] {
        let a = self.unwrap_or(Align::None);
        [a, a, a]
    }
}

impl AlignLike for (Align, Align) {
    #[inline]
    fn to_align3(&self) -> [Align; 3] {
        [self.0, self.1, Align::None]
    }
}

impl AlignLike for Align2D {
    #[inline]
    fn to_align3(&self) -> [Align; 3] {
        [
            self.0.unwrap_or(Align::None),
            self.1.unwrap_or(Align::None),
            Align::None,
        ]
    }
}

impl AlignLike for (Align, Align, Align) {
    #[inline]
    fn to_align3(&self) -> [Align; 3] {
        [self.0, self.1, self.2]
    }
}

impl AlignLike for Align3D {
    #[inline]
    fn to_align3(&self) -> [Align; 3] {
        [
            self.0.unwrap_or(Align::None),
            self.1.unwrap_or(Align::None),
            self.2.unwrap_or(Align::None),
        ]
    }
}

impl AlignLike for [Align; 2] {
    #[inline]
    fn to_align3(&self) -> [Align; 3] {
        [self[0], self[1], Align::None]
    }
}

impl AlignLike for [Align; 3] {
    #[inline]
    fn to_align3(&self) -> [Align; 3] {
        *self
    }
}

/// Something that can be repositioned by a rigid [`Location`] (or [`Plane`]).
///
/// Mirrors upstream `build123d.geometry.Movable`. Implemented in `b123d-core`
/// (`geometry::movable`) for [`Plane`], [`Axis`], [`Location`], [`Rotation`],
/// and [`Pos`], and in downstream `b123d-topology` for topological shapes
/// (`Vertex`, `Edge`, `Wire`, `Face`, `Shell`, `Solid`, `Compound`).
pub trait Movable: Sized {
    /// Return a copy of `self` repositioned by the rigid transform `loc`.
    fn moved(&self, loc: Location) -> Self;

    /// Convenience helper accepting any [`LocationLike`] (e.g. [`Location`],
    /// [`Plane`], [`Pos`], [`Rotation`]).
    #[inline]
    fn moved_by<L: LocationLike>(&self, loc: &L) -> Self {
        self.moved(loc.to_location())
    }

    /// Reposition `self` in place by the rigid transform `loc`.
    #[inline]
    fn move_in_place(&mut self, loc: Location) {
        *self = self.moved(loc);
    }
}

/// Clean acyclic seam allowing downstream topological shapes (in
/// `b123d-topology`) to supply axis-aligned and oriented bounding boxes to
/// generic `b123d-core` algorithms without introducing a circular dependency.
pub trait ShapeBBoxProvider {
    /// Compute the axis-aligned [`BoundBox`] of this shape.
    ///
    /// Mirrors upstream `Shape.bounding_box(tolerance=None, optimal=True)`.
    fn bounding_box(&self, tolerance: Option<f64>, optimal: bool) -> Result<BoundBox>;

    /// Compute the [`OrientedBoundBox`] of this shape, if supported.
    ///
    /// Default implementation returns [`crate::B123dError::NotImplemented`].
    fn oriented_bounding_box(&self) -> Result<OrientedBoundBox> {
        Err(crate::B123dError::NotImplemented(
            "ShapeBBoxProvider::oriented_bounding_box",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_like_conversions() {
        assert_eq!(
            (1.0, 2.0).to_vector(),
            Vector {
                x: 1.0,
                y: 2.0,
                z: 0.0
            }
        );
        assert_eq!(
            (1.0, 2.0, 3.0).to_vector(),
            Vector {
                x: 1.0,
                y: 2.0,
                z: 3.0
            }
        );
        assert_eq!(
            [4.0, 5.0].to_vector(),
            Vector {
                x: 4.0,
                y: 5.0,
                z: 0.0
            }
        );
        assert_eq!(
            [4.0, 5.0, 6.0].to_vector(),
            Vector {
                x: 4.0,
                y: 5.0,
                z: 6.0
            }
        );
        assert_eq!(
            Pnt3 {
                x: 7.0,
                y: 8.0,
                z: 9.0
            }
            .to_vector(),
            Vector {
                x: 7.0,
                y: 8.0,
                z: 9.0
            }
        );
    }

    #[test]
    fn plane_location_axis_roundtrips() {
        let p = Plane::default();
        let loc = p.to_location();
        assert_eq!(loc, Location::default());
        let p2 = loc.to_plane().unwrap();
        assert_eq!(p2, p);
        let ax = loc.to_axis().unwrap();
        assert_eq!(ax, Axis::default());
        let p_from_ax = ax.to_plane().unwrap();
        assert_eq!(p_from_ax, Plane::default());
    }

    #[test]
    fn align_like_expansions() {
        assert_eq!(Align::Center.to_align3(), [Align::Center; 3]);
        assert_eq!(None::<Align>.to_align3(), [Align::None; 3]);
        assert_eq!(
            (Some(Align::Min), None).to_align3(),
            [Align::Min, Align::None, Align::None]
        );
        assert_eq!(
            (Some(Align::Min), Some(Align::Center), Some(Align::Max)).to_align3(),
            [Align::Min, Align::Center, Align::Max]
        );
    }
}
