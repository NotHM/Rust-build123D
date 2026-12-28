//! Rigid placement (`Movable`), batch location-like application helpers
//! (`all_location_like`, `apply_location_like`), and bounding-box provider
//! implementations (`ShapeBBoxProvider`) for pure geometry primitives.
//!
//! Ports `Movable`, `all_location_like`, and `apply_location_like` from
//! `build123d/geometry.py`.

use nalgebra::Point3;

use crate::constants::TOLERANCE;
use crate::{B123dError, Result};

use super::types::{
    Axis, BoundBox, GeomObject, Location, OrientedBoundBox, Plane, Pos, Rotation, Vector,
};
use super::{LocationLike, Movable, ShapeBBoxProvider};

#[inline]
fn normalize_neg_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

#[inline]
fn clean_vec_zeros(v: Vector) -> Vector {
    Vector {
        x: normalize_neg_zero(v.x),
        y: normalize_neg_zero(v.y),
        z: normalize_neg_zero(v.z),
    }
}

// ---------------------------------------------------------------------------
// `Movable` implementations for core geometry primitives
// ---------------------------------------------------------------------------

impl Movable for Plane {
    /// Reposition a copy of this [`Plane`] by a relative rigid [`Location`],
    /// matching upstream `Plane.moved(loc)` (`Plane(self.location * loc)`).
    #[inline]
    fn moved(&self, loc: Location) -> Self {
        let self_iso = Location::from_plane_raw(*self).to_isometry_raw();
        let moved_loc = Location::from_isometry_raw(self_iso * loc.to_isometry_raw());
        let p = moved_loc.to_plane_raw();
        Plane::from_raw_unchecked(
            clean_vec_zeros(p.origin),
            clean_vec_zeros(p.x_dir),
            clean_vec_zeros(p.y_dir),
            clean_vec_zeros(p.z_dir),
        )
    }
}

impl Movable for Axis {
    /// Reposition a copy of this [`Axis`] by transforming its origin point and
    /// rotating its unit direction by `loc` (`gp_Ax1::Transformed`).
    #[inline]
    fn moved(&self, loc: Location) -> Self {
        let iso = loc.to_isometry_raw();
        let pt = iso.transform_point(&Point3::new(
            self.position.x,
            self.position.y,
            self.position.z,
        ));
        let raw_dir = iso.rotation.transform_vector(&self.direction.to_na_vec3());
        let dir = raw_dir.try_normalize(TOLERANCE).unwrap_or(raw_dir);
        Axis::from_raw_unchecked(
            clean_vec_zeros(Vector {
                x: pt.x,
                y: pt.y,
                z: pt.z,
            }),
            clean_vec_zeros(Vector::from_na_vec3(dir)),
        )
    }
}

impl Movable for Location {
    /// Compose `loc` with `self` (`loc * self`), repositioning this rigid frame
    /// in world coordinates.
    #[inline]
    fn moved(&self, loc: Location) -> Self {
        Location::from_isometry_raw(loc.to_isometry_raw() * self.to_isometry_raw())
    }
}

impl Movable for Rotation {
    /// Reposition this [`Rotation`] by `loc` (`loc * self.inner`).
    #[inline]
    fn moved(&self, loc: Location) -> Self {
        Rotation::from_location_raw(self.inner.moved(loc))
    }
}

impl Movable for Pos {
    /// Reposition this pure-translation [`Pos`] by transforming its position
    /// point under `loc` while preserving the identity-rotation invariant.
    #[inline]
    fn moved(&self, loc: Location) -> Self {
        let iso = loc.to_isometry_raw();
        let pt = iso.transform_point(&Point3::new(
            self.inner.position.x,
            self.inner.position.y,
            self.inner.position.z,
        ));
        Pos::from_vector_raw(clean_vec_zeros(Vector {
            x: pt.x,
            y: pt.y,
            z: pt.z,
        }))
    }
}

// ---------------------------------------------------------------------------
// `TryLocationLike`, `all_location_like`, and `apply_location_like`
// ---------------------------------------------------------------------------

/// Fallible conversion into a rigid [`Location`], reporting the offending
/// geometric type name on failure so [`all_location_like`] can aggregate and
/// sort unique type names just like upstream `NotAllLocationLikeError`.
///
/// Every [`LocationLike`] type (`Location`, `Plane`, `Pos`, `Rotation`, and
/// references to them) implements `TryLocationLike` infallibly, while dynamic
/// tagged values such as [`GeomObject`] succeed for `Location` / `Plane` and
/// report `"Vector"`, `"Axis"`, or `"Color"` otherwise.
pub trait TryLocationLike {
    /// Attempt to convert `self` into a [`Location`], returning the invalid
    /// item's type name on failure.
    fn try_to_location(&self) -> std::result::Result<Location, &'static str>;
}

impl<T: LocationLike + ?Sized> TryLocationLike for T {
    #[inline]
    fn try_to_location(&self) -> std::result::Result<Location, &'static str> {
        Ok(self.to_location())
    }
}

impl TryLocationLike for GeomObject {
    #[inline]
    fn try_to_location(&self) -> std::result::Result<Location, &'static str> {
        match *self {
            Self::Location(loc) => Ok(loc),
            Self::Plane(plane) => Ok(plane.to_location()),
            Self::Vector(_) => Err("Vector"),
            Self::Axis(_) => Err("Axis"),
            Self::Color(_) => Err("Color"),
        }
    }
}

impl TryLocationLike for &GeomObject {
    #[inline]
    fn try_to_location(&self) -> std::result::Result<Location, &'static str> {
        (**self).try_to_location()
    }
}

impl<L: LocationLike> TryLocationLike for std::result::Result<L, &'static str> {
    #[inline]
    fn try_to_location(&self) -> std::result::Result<Location, &'static str> {
        match self {
            Ok(loc) => Ok(loc.to_location()),
            Err(type_name) => Err(type_name),
        }
    }
}

/// Convert an iterable of location-like items into `Vec<Location>`, or return
/// [`B123dError::NotAllLocationLike`] listing the unique sorted names of any
/// non-location-like types encountered.
///
/// Mirrors upstream `build123d.geometry.all_location_like`.
pub fn all_location_like<I, T>(items: I) -> Result<Vec<Location>>
where
    I: IntoIterator<Item = T>,
    T: TryLocationLike,
{
    let iter = items.into_iter();
    let (lower, _) = iter.size_hint();
    let mut locations = Vec::with_capacity(lower);
    let mut wrong_types: Vec<&'static str> = Vec::new();

    for item in iter {
        match item.try_to_location() {
            Ok(loc) => {
                if wrong_types.is_empty() {
                    locations.push(loc);
                }
            }
            Err(type_name) => wrong_types.push(type_name),
        }
    }

    if !wrong_types.is_empty() {
        return Err(B123dError::not_all_location_like_types(wrong_types));
    }

    Ok(locations)
}

/// Operand accepted by [`apply_location_like`], supporting either a single
/// location-like value (yielding `M`) or a collection of location-like values
/// (yielding `Vec<M>`).
pub trait ApplyLocationOperand<M: Movable> {
    /// Resulting placed value (`M` for a single location, `Vec<M>` for a sequence).
    type Output;

    /// Reposition `obj` according to `self`.
    fn apply_to_movable(self, obj: &M) -> Result<Self::Output>;
}

impl<M: Movable, L: LocationLike> ApplyLocationOperand<M> for L {
    type Output = M;

    #[inline]
    fn apply_to_movable(self, obj: &M) -> Result<M> {
        Ok(obj.moved(self.to_location()))
    }
}

impl<M: Movable> ApplyLocationOperand<M> for GeomObject {
    type Output = M;

    #[inline]
    fn apply_to_movable(self, obj: &M) -> Result<M> {
        match self.try_to_location() {
            Ok(loc) => Ok(obj.moved(loc)),
            Err(bad) => Err(B123dError::not_all_location_like_types([bad])),
        }
    }
}

impl<M: Movable> ApplyLocationOperand<M> for &GeomObject {
    type Output = M;

    #[inline]
    fn apply_to_movable(self, obj: &M) -> Result<M> {
        (*self).apply_to_movable(obj)
    }
}

impl<M: Movable, T: TryLocationLike> ApplyLocationOperand<M> for &[T] {
    type Output = Vec<M>;

    fn apply_to_movable(self, obj: &M) -> Result<Vec<M>> {
        let locs = all_location_like(self.iter().map(TryLocationLike::try_to_location))?;
        Ok(locs.into_iter().map(|loc| obj.moved(loc)).collect())
    }
}

impl<M: Movable, T: TryLocationLike> ApplyLocationOperand<M> for &mut [T] {
    type Output = Vec<M>;

    #[inline]
    fn apply_to_movable(self, obj: &M) -> Result<Vec<M>> {
        (&*self).apply_to_movable(obj)
    }
}

impl<M: Movable, T: TryLocationLike> ApplyLocationOperand<M> for Vec<T> {
    type Output = Vec<M>;

    fn apply_to_movable(self, obj: &M) -> Result<Vec<M>> {
        let locs = all_location_like(self)?;
        Ok(locs.into_iter().map(|loc| obj.moved(loc)).collect())
    }
}

impl<M: Movable, T: TryLocationLike> ApplyLocationOperand<M> for &Vec<T> {
    type Output = Vec<M>;

    #[inline]
    fn apply_to_movable(self, obj: &M) -> Result<Vec<M>> {
        self.as_slice().apply_to_movable(obj)
    }
}

impl<M: Movable, T: TryLocationLike, const N: usize> ApplyLocationOperand<M> for [T; N] {
    type Output = Vec<M>;

    fn apply_to_movable(self, obj: &M) -> Result<Vec<M>> {
        let locs = all_location_like(self)?;
        Ok(locs.into_iter().map(|loc| obj.moved(loc)).collect())
    }
}

impl<M: Movable, T: TryLocationLike, const N: usize> ApplyLocationOperand<M> for &[T; N] {
    type Output = Vec<M>;

    #[inline]
    fn apply_to_movable(self, obj: &M) -> Result<Vec<M>> {
        self.as_slice().apply_to_movable(obj)
    }
}

/// Position `obj` by a single [`LocationLike`] (or [`GeomObject`]), or once per
/// item of a slice, array, or `Vec` of location-like items.
///
/// Mirrors upstream `build123d.geometry.apply_location_like`.
#[inline]
pub fn apply_location_like<M, O>(obj: &M, other: O) -> Result<O::Output>
where
    M: Movable,
    O: ApplyLocationOperand<M>,
{
    other.apply_to_movable(obj)
}

// ---------------------------------------------------------------------------
// `ShapeBBoxProvider` for `BoundBox` and `OrientedBoundBox`
// ---------------------------------------------------------------------------

fn validate_optional_tolerance(tolerance: Option<f64>) -> Result<f64> {
    match tolerance {
        None => Ok(0.0),
        Some(tol) if tol.is_finite() && tol >= 0.0 => Ok(tol),
        Some(tol) => Err(B123dError::invalid_argument(format!(
            "bounding box tolerance must be finite and non-negative, got {tol}"
        ))),
    }
}

impl ShapeBBoxProvider for BoundBox {
    fn bounding_box(&self, tolerance: Option<f64>, _optimal: bool) -> Result<BoundBox> {
        let pad = validate_optional_tolerance(tolerance)?;
        if self.is_void {
            return Ok(BoundBox::default());
        }
        if pad == 0.0 {
            return Ok(*self);
        }
        Ok(BoundBox {
            xmin: self.xmin - pad,
            ymin: self.ymin - pad,
            zmin: self.zmin - pad,
            xmax: self.xmax + pad,
            ymax: self.ymax + pad,
            zmax: self.zmax + pad,
            is_void: false,
        })
    }

    fn oriented_bounding_box(&self) -> Result<OrientedBoundBox> {
        if self.is_void {
            return Ok(OrientedBoundBox::default());
        }
        Ok(OrientedBoundBox {
            center: clean_vec_zeros(Vector {
                x: 0.5 * (self.xmin + self.xmax),
                y: 0.5 * (self.ymin + self.ymax),
                z: 0.5 * (self.zmin + self.zmax),
            }),
            x_dir: Vector {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            y_dir: Vector {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
            z_dir: Vector {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            },
            x_size: (self.xmax - self.xmin).max(0.0),
            y_size: (self.ymax - self.ymin).max(0.0),
            z_size: (self.zmax - self.zmin).max(0.0),
            is_void: false,
        })
    }
}

impl ShapeBBoxProvider for OrientedBoundBox {
    fn bounding_box(&self, tolerance: Option<f64>, _optimal: bool) -> Result<BoundBox> {
        let pad = validate_optional_tolerance(tolerance)?;
        if self.is_void {
            return Ok(BoundBox::default());
        }

        let hx = 0.5 * self.x_size.max(0.0);
        let hy = 0.5 * self.y_size.max(0.0);
        let hz = 0.5 * self.z_size.max(0.0);

        let ex = hx * self.x_dir.x.abs() + hy * self.y_dir.x.abs() + hz * self.z_dir.x.abs() + pad;
        let ey = hx * self.x_dir.y.abs() + hy * self.y_dir.y.abs() + hz * self.z_dir.y.abs() + pad;
        let ez = hx * self.x_dir.z.abs() + hy * self.y_dir.z.abs() + hz * self.z_dir.z.abs() + pad;

        Ok(BoundBox {
            xmin: normalize_neg_zero(self.center.x - ex),
            ymin: normalize_neg_zero(self.center.y - ey),
            zmin: normalize_neg_zero(self.center.z - ez),
            xmax: normalize_neg_zero(self.center.x + ex),
            ymax: normalize_neg_zero(self.center.y + ey),
            zmax: normalize_neg_zero(self.center.z + ez),
            is_void: false,
        })
    }

    #[inline]
    fn oriented_bounding_box(&self) -> Result<OrientedBoundBox> {
        Ok(*self)
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use nalgebra::UnitQuaternion;

    use super::*;
    use crate::geometry::types::{quat_from_intrinsic_xyz_deg, Color};

    fn assert_vec_close(actual: Vector, expected: (f64, f64, f64), tol: f64) {
        assert!(
            (actual.x - expected.0).abs() <= tol
                && (actual.y - expected.1).abs() <= tol
                && (actual.z - expected.2).abs() <= tol,
            "expected {:?} within {}, got {:?}",
            expected,
            tol,
            actual
        );
    }

    #[test]
    fn movable_plane_matches_upstream() {
        let s2 = std::f64::consts::FRAC_1_SQRT_2;
        let p = Plane {
            origin: Vector {
                x: 1.0,
                y: 2.0,
                z: 3.0,
            },
            ..Plane::default()
        };
        let loc = Location::from_pos_quat(
            Vector {
                x: 1.0,
                y: 2.0,
                z: -1.0,
            },
            quat_from_intrinsic_xyz_deg(0.0, 0.0, 45.0),
        );
        let moved = p.moved(loc);
        assert_vec_close(moved.origin, (2.0, 4.0, 2.0), 1e-12);
        assert_vec_close(moved.x_dir, (s2, s2, 0.0), 1e-12);
        assert_vec_close(moved.y_dir, (-s2, s2, 0.0), 1e-12);
        assert_vec_close(moved.z_dir, (0.0, 0.0, 1.0), 1e-12);

        let mut in_place = p;
        in_place.move_in_place(loc);
        assert_eq!(in_place, moved);

        // `moved_by` accepts another `Plane` directly via `LocationLike`.
        let xz = Plane::from_raw_unchecked(
            Vector {
                x: 0.0,
                y: -1.0,
                z: 0.0,
            },
            Vector {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            Vector {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            },
            Vector {
                x: 0.0,
                y: -1.0,
                z: 0.0,
            },
        );
        let moved_by_plane = Plane::default().moved_by(&xz);
        assert_vec_close(moved_by_plane.origin, (0.0, -1.0, 0.0), 1e-12);
        assert_vec_close(moved_by_plane.z_dir, (0.0, -1.0, 0.0), 1e-12);
    }

    #[test]
    fn movable_axis_location_rotation_and_pos() {
        let rot_z90 = Location::from_pos_quat(
            Vector {
                x: 10.0,
                y: 20.0,
                z: 30.0,
            },
            quat_from_intrinsic_xyz_deg(0.0, 0.0, 90.0),
        );

        // Axis at (1, 0, 0) pointing +X moved by (translate (10, 20, 30) + Rz(90))
        let ax = Axis::from_raw_unchecked(
            Vector {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            Vector {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
        );
        let moved_ax = ax.moved(rot_z90);
        assert_vec_close(moved_ax.position, (10.0, 21.0, 30.0), 1e-12);
        assert_vec_close(moved_ax.direction, (0.0, 1.0, 0.0), 1e-12);

        // Location composition: `loc * self`
        let base_loc = Location::from_pos_quat(
            Vector {
                x: 2.0,
                y: 0.0,
                z: 5.0,
            },
            quat_from_intrinsic_xyz_deg(45.0, 0.0, 0.0),
        );
        let moved_loc = base_loc.moved(rot_z90);
        assert_vec_close(moved_loc.position, (10.0, 22.0, 35.0), 1e-12);

        // Rotation
        let rot = Rotation::from_location_raw(Location::from_pos_quat(
            Vector::default(),
            quat_from_intrinsic_xyz_deg(0.0, 0.0, 90.0),
        ));
        let moved_rot = rot.moved(rot_z90);
        assert_vec_close(moved_rot.inner.position, (10.0, 20.0, 30.0), 1e-12);
        let expected_q = quat_from_intrinsic_xyz_deg(0.0, 0.0, 180.0);
        assert!(moved_rot.inner.rotation.angle_to(&expected_q) < 1e-12);

        // Pos preserves identity-rotation invariant
        let pos = Pos::from_vector_raw(Vector {
            x: 3.0,
            y: 0.0,
            z: 1.0,
        });
        let moved_pos = pos.moved(rot_z90);
        assert_vec_close(moved_pos.inner.position, (10.0, 23.0, 31.0), 1e-12);
        assert_eq!(moved_pos.inner.rotation, UnitQuaternion::identity());
    }

    #[test]
    fn all_location_like_and_apply_location_like() {
        let l1 = Pos::from_vector_raw(Vector {
            x: 1.0,
            y: 2.0,
            z: 3.0,
        });
        let l2 = Pos::from_vector_raw(Vector {
            x: 4.0,
            y: 5.0,
            z: 6.0,
        });

        let locs = all_location_like([l1, l2]).unwrap();
        assert_eq!(locs.len(), 2);
        assert_eq!(locs[0], l1.to_location());
        assert_eq!(locs[1], l2.to_location());

        // Single location-like operand
        let base_plane = Plane::default();
        let single_placed: Plane = apply_location_like(&base_plane, l1).unwrap();
        assert_vec_close(single_placed.origin, (1.0, 2.0, 3.0), 1e-12);

        // Array, slice, and Vec operands
        let arr_placed: Vec<Plane> = apply_location_like(&base_plane, [l1, l2]).unwrap();
        assert_eq!(arr_placed.len(), 2);
        assert_vec_close(arr_placed[0].origin, (1.0, 2.0, 3.0), 1e-12);
        assert_vec_close(arr_placed[1].origin, (4.0, 5.0, 6.0), 1e-12);

        let slice_placed: Vec<Plane> =
            apply_location_like(&base_plane, &[l1.to_location(), l2.to_location()][..]).unwrap();
        assert_eq!(slice_placed, arr_placed);

        let vec_placed: Vec<Plane> = apply_location_like(&base_plane, vec![l1, l2]).unwrap();
        assert_eq!(vec_placed, arr_placed);

        // Valid mixed `GeomObject` items (`Location` + `Plane`)
        let mixed_ok = [
            GeomObject::Location(l1.to_location()),
            GeomObject::Plane(Plane {
                origin: Vector {
                    x: 7.0,
                    y: 8.0,
                    z: 9.0,
                },
                ..Plane::default()
            }),
        ];
        let mixed_placed: Vec<Plane> = apply_location_like(&base_plane, &mixed_ok[..]).unwrap();
        assert_vec_close(mixed_placed[0].origin, (1.0, 2.0, 3.0), 1e-12);
        assert_vec_close(mixed_placed[1].origin, (7.0, 8.0, 9.0), 1e-12);

        // Invalid `GeomObject` items produce deduplicated sorted `NotAllLocationLike`
        let bad_items = [
            GeomObject::Vector(Vector::default()),
            GeomObject::Location(Location::default()),
            GeomObject::Color(Color::default()),
            GeomObject::Vector(Vector {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            }),
        ];
        let err = all_location_like(bad_items).unwrap_err();
        assert!(matches!(err, B123dError::NotAllLocationLike(_)));
        assert_eq!(
            err.to_string(),
            "not all items are location-like: Color, Vector"
        );

        let apply_err = apply_location_like(&base_plane, &bad_items[..]).unwrap_err();
        assert_eq!(
            apply_err.to_string(),
            "not all items are location-like: Color, Vector"
        );

        // Single invalid `GeomObject` and empty collections
        let single_err =
            apply_location_like(&base_plane, GeomObject::Axis(Axis::default())).unwrap_err();
        assert_eq!(
            single_err.to_string(),
            "not all items are location-like: Axis"
        );

        let single_geom_ok: Plane =
            apply_location_like(&base_plane, &GeomObject::Location(l1.to_location())).unwrap();
        assert_vec_close(single_geom_ok.origin, (1.0, 2.0, 3.0), 1e-12);

        let empty_locs: &[Location] = &[];
        assert!(all_location_like(empty_locs).unwrap().is_empty());
        assert!(apply_location_like(&base_plane, empty_locs)
            .unwrap()
            .is_empty());

        let mut mut_arr = [l1, l2];
        let from_mut_slice: Vec<Plane> =
            apply_location_like(&base_plane, &mut mut_arr[..]).unwrap();
        assert_eq!(from_mut_slice.len(), 2);

        let vec_ref = vec![l1, l2];
        let from_vec_ref: Vec<Plane> = apply_location_like(&base_plane, &vec_ref).unwrap();
        assert_eq!(from_vec_ref.len(), 2);

        let from_arr_ref: Vec<Plane> = apply_location_like(&base_plane, &mut_arr).unwrap();
        assert_eq!(from_arr_ref.len(), 2);

        // `Result<L, &'static str>` items
        let res_items: [std::result::Result<Location, &'static str>; 3] =
            [Err("int"), Ok(Location::default()), Err("float")];
        let res_err = all_location_like(res_items).unwrap_err();
        assert_eq!(
            res_err.to_string(),
            "not all items are location-like: float, int"
        );
    }

    #[test]
    fn shape_bbox_provider_for_bound_box_and_obb() {
        // Void cases
        let void_bb = BoundBox::default();
        assert!(void_bb.bounding_box(None, true).unwrap().is_void);
        assert!(void_bb.bounding_box(Some(0.5), false).unwrap().is_void);
        assert!(void_bb.oriented_bounding_box().unwrap().is_void);

        let void_obb = OrientedBoundBox::default();
        assert!(void_obb.bounding_box(None, true).unwrap().is_void);
        assert!(void_obb.oriented_bounding_box().unwrap().is_void);

        // Invalid tolerance
        assert!(void_bb.bounding_box(Some(-0.1), true).is_err());
        assert!(void_bb.bounding_box(Some(f64::NAN), true).is_err());

        // Finite `BoundBox`
        let bb = BoundBox {
            xmin: -1.0,
            ymin: 2.0,
            zmin: 0.0,
            xmax: 3.0,
            ymax: 6.0,
            zmax: 10.0,
            is_void: false,
        };
        assert_eq!(bb.bounding_box(None, true).unwrap(), bb);
        let padded = bb.bounding_box(Some(0.5), false).unwrap();
        assert_eq!(
            padded,
            BoundBox {
                xmin: -1.5,
                ymin: 1.5,
                zmin: -0.5,
                xmax: 3.5,
                ymax: 6.5,
                zmax: 10.5,
                is_void: false,
            }
        );

        let obb_from_bb = bb.oriented_bounding_box().unwrap();
        assert!(!obb_from_bb.is_void);
        assert_vec_close(obb_from_bb.center, (1.0, 4.0, 5.0), 1e-12);
        assert_eq!(
            (obb_from_bb.x_size, obb_from_bb.y_size, obb_from_bb.z_size),
            (4.0, 4.0, 10.0)
        );
        assert_eq!(obb_from_bb.bounding_box(None, true).unwrap(), bb);

        // Rotated `OrientedBoundBox` (45° around Z, size 2 × 2 × 4 centered at (1, 2, 3))
        let s2 = std::f64::consts::FRAC_1_SQRT_2;
        let rot_obb = OrientedBoundBox {
            center: Vector {
                x: 1.0,
                y: 2.0,
                z: 3.0,
            },
            x_dir: Vector {
                x: s2,
                y: s2,
                z: 0.0,
            },
            y_dir: Vector {
                x: -s2,
                y: s2,
                z: 0.0,
            },
            z_dir: Vector {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            },
            x_size: 2.0,
            y_size: 2.0,
            z_size: 4.0,
            is_void: false,
        };
        assert_eq!(rot_obb.oriented_bounding_box().unwrap(), rot_obb);
        let aabb = rot_obb.bounding_box(None, true).unwrap();
        let half_xy = 2.0_f64.sqrt();
        assert!((aabb.xmin - (1.0 - half_xy)).abs() < 1e-12);
        assert!((aabb.xmax - (1.0 + half_xy)).abs() < 1e-12);
        assert!((aabb.ymin - (2.0 - half_xy)).abs() < 1e-12);
        assert!((aabb.ymax - (2.0 + half_xy)).abs() < 1e-12);
        assert!((aabb.zmin - 1.0).abs() < 1e-12);
        assert!((aabb.zmax - 5.0).abs() < 1e-12);
    }
}
