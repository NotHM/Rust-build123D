//! Behavior, geometric predicates, and intersections for [`Axis`].
//!
//! Mirrors upstream `build123d.geometry.Axis` (`gp_Ax1`). The [`Axis`] struct
//! definition, `PartialEq`, `Default`, `Serialize`, `Deserialize`, and
//! `pub(crate)` unchecked constructor live in [`crate::geometry::types`].

use std::fmt;
use std::ops::Neg;

use nalgebra::Point3;

use crate::constants::{TOLERANCE, TOL_DIGITS};
use crate::geometry::types::{self, Axis, GeomIntersection, Location, Plane, Vector};
use crate::geometry::VectorLike;
use crate::Result;

impl Axis {
    /// Global X axis through the origin pointing along `+X`.
    pub const X: Self = Self {
        position: Vector::ZERO,
        direction: Vector::X,
    };

    /// Global Y axis through the origin pointing along `+Y`.
    pub const Y: Self = Self {
        position: Vector::ZERO,
        direction: Vector::Y,
    };

    /// Global Z axis through the origin pointing along `+Z`.
    pub const Z: Self = Self {
        position: Vector::ZERO,
        direction: Vector::Z,
    };

    /// Construct an [`Axis`] from a position and non-zero direction.
    ///
    /// The direction vector is normalized to unit length.
    pub fn new(position: impl VectorLike, direction: impl VectorLike) -> Result<Self> {
        let pos = position.to_vector();
        let dir = direction.to_vector().try_normalized()?;
        Ok(Self::from_raw_unchecked(pos, dir))
    }

    /// Construct an [`Axis`] from an origin point and a direction vector.
    ///
    /// Alias for [`Self::new`].
    #[inline]
    pub fn from_origin_and_direction(
        origin: impl VectorLike,
        direction: impl VectorLike,
    ) -> Result<Self> {
        Self::new(origin, direction)
    }

    /// Construct an [`Axis`] originating at `origin` pointing toward `end_point`.
    pub fn from_two_points(origin: impl VectorLike, end_point: impl VectorLike) -> Result<Self> {
        let p0 = origin.to_vector();
        let p1 = end_point.to_vector();
        Self::new(p0, p1 - p0)
    }

    /// Construct an [`Axis`] from a rigid [`Location`] (equivalent to
    /// `Axis::Z.located(location)`).
    #[inline]
    pub fn from_location(location: Location) -> Self {
        let plane = location.to_plane_raw();
        Self::from_raw_unchecked(plane.origin, plane.z_dir)
    }

    /// Transform `self` by the rigid transformation `new_location`.
    pub fn located(self, new_location: Location) -> Self {
        let iso = new_location.to_isometry_raw();
        let pos = Vector::from_na_vec3(
            iso.transform_point(&Point3::new(
                self.position.x,
                self.position.y,
                self.position.z,
            ))
            .coords,
        );
        let dir = Vector::from_na_vec3(iso.rotation * self.direction.to_na_vec3());
        let unit_dir = dir.try_normalized().unwrap_or(dir);
        Self::from_raw_unchecked(pos, unit_dir)
    }

    /// Return `true` if `self` and `other` lie on the same infinite line within
    /// `angular_tolerance_deg` (degrees) and `linear_tolerance` (length units).
    ///
    /// Opposite-direction axes on the same line are considered coaxial only when
    /// `allow_opposite` is `true`. Mirrors OCCT `gp_Ax1::IsCoaxial`.
    pub fn is_coaxial(
        self,
        other: Self,
        angular_tolerance_deg: f64,
        linear_tolerance: f64,
        allow_opposite: bool,
    ) -> bool {
        let ang_ok = if allow_opposite {
            self.direction
                .is_parallel(other.direction, angular_tolerance_deg)
        } else {
            self.direction.get_angle(other.direction) <= angular_tolerance_deg
        };
        if !ang_ok {
            return false;
        }
        let d1 = other.distance_to_point(self.position);
        let d2 = self.distance_to_point(other.position);
        d1 <= linear_tolerance && d2 <= linear_tolerance
    }

    /// Return `true` if the directions of `self` and `other` are normal (90°
    /// within `angular_tolerance_deg`).
    #[inline]
    pub fn is_normal(self, other: Self, angular_tolerance_deg: f64) -> bool {
        self.direction
            .is_normal(other.direction, angular_tolerance_deg)
    }

    /// Return `true` if the directions of `self` and `other` are opposite (180°
    /// within `angular_tolerance_deg`).
    #[inline]
    pub fn is_opposite(self, other: Self, angular_tolerance_deg: f64) -> bool {
        self.direction
            .is_opposite(other.direction, angular_tolerance_deg)
    }

    /// Return `true` if the directions of `self` and `other` are parallel (0°
    /// or 180° within `angular_tolerance_deg`).
    #[inline]
    pub fn is_parallel(self, other: Self, angular_tolerance_deg: f64) -> bool {
        self.direction
            .is_parallel(other.direction, angular_tolerance_deg)
    }

    /// Return `true` if `self` and `other` are skew (non-intersecting).
    ///
    /// Mirrors upstream `build123d.geometry.Axis.is_skew`: distinct parallel
    /// lines return `true`, coincident lines return `false`, and non-parallel
    /// lines are compared via the scalar triple product determinant against
    /// `tolerance`.
    pub fn is_skew(self, other: Self, tolerance: f64) -> bool {
        if self.is_parallel(other, tolerance) {
            let parallel_offset = (self.position - other.position).cross(self.direction);
            return parallel_offset.length() > tolerance;
        }
        let coplanarity =
            (self.position - other.position).dot(self.direction.cross(other.direction));
        coplanarity.abs() > tolerance
    }

    /// Unsigned angle between the directions of `self` and `other` in
    /// **degrees** (`[0, 180]`).
    #[inline]
    pub fn angle_between(self, other: Self) -> f64 {
        self.direction.get_angle(other.direction)
    }

    /// Minimum distance from `point` to this infinite axis line.
    #[inline]
    pub fn distance_to_point(self, point: impl VectorLike) -> f64 {
        point.to_vector().distance_to_line(self)
    }

    /// Minimum Euclidean distance between this infinite axis and `other`.
    pub fn distance_to_axis(self, other: Self) -> f64 {
        let cross = self.direction.cross(other.direction);
        let cross_len = cross.length();
        if cross_len <= TOLERANCE * TOLERANCE {
            return other.distance_to_point(self.position);
        }
        (self.position - other.position).dot(cross).abs() / cross_len
    }

    /// Return a copy of `self` with its direction reversed.
    #[inline]
    pub fn reverse(self) -> Self {
        Self::from_raw_unchecked(self.position, -self.direction)
    }

    /// Convert this axis to a rigid [`Location`] centered at `self.position`
    /// with local Z aligned to `self.direction` and OCCT's default X axis.
    ///
    /// Mirrors upstream `Axis.location`.
    pub fn location(self) -> Location {
        let z_dir = self.direction;
        let x_dir = types::default_x_dir_for_normal(z_dir);
        let y_dir = types::cross_raw(z_dir, x_dir);
        let plane = Plane::from_raw_unchecked(self.position, x_dir, y_dir, z_dir);
        Location::from_plane_raw(plane)
    }

    /// Intersect this axis with another axis.
    ///
    /// Returns:
    /// - `Some(GeomIntersection::Axis(self))` if the axes are coaxial (same or
    ///   opposite direction),
    /// - `Some(GeomIntersection::Point(p))` if the axes are coplanar and
    ///   non-parallel,
    /// - `None` if the axes are parallel-distinct or skew.
    pub fn intersect_axis(self, other: Self) -> Option<GeomIntersection> {
        const ANG_TOL_DEG: f64 = 1e-5;
        const LIN_TOL: f64 = 1e-5;

        if self.is_coaxial(other, ANG_TOL_DEG, LIN_TOL, true) {
            return Some(GeomIntersection::Axis(self));
        }
        if self.is_parallel(other, ANG_TOL_DEG) || self.is_skew(other, LIN_TOL) {
            return None;
        }

        let n = self.direction.cross(other.direction);
        let n_sq = n.length_squared();
        if n_sq <= TOLERANCE * TOLERANCE {
            return None;
        }
        let diff = other.position - self.position;
        let t1 = diff.cross(other.direction).dot(n) / n_sq;
        let t2 = diff.cross(self.direction).dot(n) / n_sq;
        let q1 = self.position + self.direction * t1;
        let q2 = other.position + other.direction * t2;
        Some(GeomIntersection::Point((q1 + q2) * 0.5))
    }

    /// Intersect this axis with a [`Plane`].
    ///
    /// Returns:
    /// - `Some(GeomIntersection::Axis(self))` if the axis lies within `plane`,
    /// - `Some(GeomIntersection::Point(p))` if the axis pierces `plane` at `p`,
    /// - `None` if the axis is parallel to and disjoint from `plane`.
    pub fn intersect_plane(self, plane: Plane) -> Option<GeomIntersection> {
        let denom = self.direction.dot(plane.z_dir);
        if denom.abs() <= TOLERANCE {
            let dist = (self.position - plane.origin).dot(plane.z_dir).abs();
            return if dist <= TOLERANCE {
                Some(GeomIntersection::Axis(self))
            } else {
                None
            };
        }
        let t = (plane.origin - self.position).dot(plane.z_dir) / denom;
        Some(GeomIntersection::Point(self.position + self.direction * t))
    }

    /// Return `true` if `self` and `other` have matching positions within
    /// `linear_tol` and matching directions within `angular_tol_deg`.
    #[inline]
    pub fn approx_eq(self, other: Self, linear_tol: f64, angular_tol_deg: f64) -> bool {
        self.position.approx_eq(other.position, linear_tol)
            && self.direction.get_angle(other.direction) <= angular_tol_deg
    }

    /// Canonical rounded integer key matching upstream `Axis._key()`.
    #[inline]
    pub fn geom_key(self) -> ((i64, i64, i64), (i64, i64, i64)) {
        (self.position.geom_key(), self.direction.geom_key())
    }
}

impl Neg for Axis {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        self.reverse()
    }
}

#[inline]
fn fmt_trim(value: f64) -> f64 {
    if value.abs() > TOLERANCE {
        types::rounded_value(value, TOL_DIGITS)
    } else {
        0.0
    }
}

impl fmt::Display for Axis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Axis: (position=({}, {}, {}), direction=({}, {}, {}))",
            fmt_trim(self.position.x),
            fmt_trim(self.position.y),
            fmt_trim(self.position.z),
            fmt_trim(self.direction.x),
            fmt_trim(self.direction.y),
            fmt_trim(self.direction.z),
        )
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{UnitQuaternion, Vector3};

    const EPS: f64 = 1e-9;

    #[test]
    fn constants_and_constructors() {
        assert_eq!(Axis::X.position, Vector::ZERO);
        assert_eq!(Axis::X.direction, Vector::X);
        assert_eq!(Axis::Y.direction, Vector::Y);
        assert_eq!(Axis::Z.direction, Vector::Z);

        let a = Axis::new((1.0, 2.0, 3.0), (0.0, 3.0, 4.0)).unwrap();
        assert_eq!(a.position, Vector::new(1.0, 2.0, 3.0));
        assert!(a.direction.approx_eq(Vector::new(0.0, 0.6, 0.8), EPS));

        let b = Axis::from_origin_and_direction([1.0, 2.0, 3.0], [0.0, 6.0, 8.0]).unwrap();
        assert!(a.approx_eq(b, EPS, EPS));

        let c = Axis::from_two_points((0.0, 0.0, 0.0), (0.0, 10.0, 0.0)).unwrap();
        assert!(c.approx_eq(Axis::Y, EPS, EPS));

        assert!(Axis::new(Vector::ZERO, Vector::ZERO).is_err());
        assert!(Axis::from_two_points(Vector::X, Vector::X).is_err());
    }

    #[test]
    fn from_location_and_located() {
        let q = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 90_f64.to_radians());
        let loc = Location::from_pos_quat(Vector::new(10.0, 0.0, 5.0), q);
        let ax = Axis::from_location(loc);
        assert!(ax.position.approx_eq(Vector::new(10.0, 0.0, 5.0), EPS));
        assert!(ax.direction.approx_eq(Vector::X, EPS));

        let moved = Axis::Z.located(loc);
        assert!(moved.approx_eq(ax, EPS, EPS));

        let loc_back = Axis::Z.location();
        assert_eq!(loc_back, Location::default());

        let ax_x_loc = Axis::X.location();
        assert!(ax_x_loc.to_plane_raw().z_dir.approx_eq(Vector::X, EPS));
    }

    #[test]
    fn predicates_and_distances() {
        let ax1 = Axis::new((0.0, 0.0, 0.0), Vector::X).unwrap();
        let ax1_shifted = Axis::new((5.0, 0.0, 0.0), Vector::X).unwrap();
        let ax1_opp = Axis::new((5.0, 0.0, 0.0), -Vector::X).unwrap();
        let ax_par = Axis::new((0.0, 3.0, 0.0), Vector::X).unwrap();
        let ax_skew = Axis::new((0.0, 0.0, 4.0), Vector::Y).unwrap();

        assert!(ax1.is_coaxial(ax1_shifted, 1e-5, 1e-5, false));
        assert!(!ax1.is_coaxial(ax1_opp, 1e-5, 1e-5, false));
        assert!(ax1.is_coaxial(ax1_opp, 1e-5, 1e-5, true));
        assert!(!ax1.is_coaxial(ax_par, 1e-5, 1e-5, true));

        assert!(ax1.is_normal(Axis::Y, 1e-5));
        assert!(ax1.is_opposite(ax1_opp, 1e-5));
        assert!(ax1.is_parallel(ax_par, 1e-5));
        assert!(ax1.is_parallel(ax1_opp, 1e-5));

        assert!(!ax1.is_skew(ax1_shifted, 1e-5));
        assert!(!ax1.is_skew(Axis::Y, 1e-5));
        assert!(ax1.is_skew(ax_par, 1e-5));
        assert!(ax1.is_skew(ax_skew, 1e-5));

        assert!((ax1.angle_between(Axis::Y) - 90.0).abs() < EPS);
        assert!((ax1.angle_between(ax1_opp) - 180.0).abs() < EPS);
        assert!((ax1.distance_to_point((2.0, 3.0, 4.0)) - 5.0).abs() < EPS);
        assert!((ax1.distance_to_axis(ax_par) - 3.0).abs() < EPS);
        assert!((ax1.distance_to_axis(ax_skew) - 4.0).abs() < EPS);
        assert!((ax1.distance_to_axis(Axis::Y)).abs() < EPS);
    }

    #[test]
    fn reverse_neg_key_and_display() {
        let rev = Axis::Z.reverse();
        assert_eq!(rev, -Axis::Z);
        assert_eq!(rev.direction, -Vector::Z);
        assert_eq!(rev.position, Vector::ZERO);
        assert_eq!(Axis::Z.geom_key(), ((0, 0, 0), (0, 0, 100000)));
        assert_eq!(
            format!("{}", Axis::X),
            "Axis: (position=(0, 0, 0), direction=(1, 0, 0))"
        );
    }

    #[test]
    fn intersect_axis_and_plane() {
        let ax1 = Axis::new((0.0, 0.0, 0.0), Vector::X).unwrap();
        let ax2 = Axis::new((3.0, -2.0, 0.0), Vector::Y).unwrap();
        match ax1.intersect_axis(ax2) {
            Some(GeomIntersection::Point(p)) => {
                assert!(p.approx_eq(Vector::new(3.0, 0.0, 0.0), EPS));
            }
            other => panic!("expected Point intersection, got {other:?}"),
        }

        let ax1_opp = Axis::new((5.0, 0.0, 0.0), -Vector::X).unwrap();
        assert_eq!(
            ax1.intersect_axis(ax1_opp),
            Some(GeomIntersection::Axis(ax1))
        );

        let ax_skew = Axis::new((0.0, 0.0, 1.0), Vector::Y).unwrap();
        assert_eq!(ax1.intersect_axis(ax_skew), None);

        let ax_par = Axis::new((0.0, 2.0, 0.0), Vector::X).unwrap();
        assert_eq!(ax1.intersect_axis(ax_par), None);

        let xy = Plane::default();
        let down = Axis::new((1.0, 2.0, 5.0), -Vector::Z).unwrap();
        match down.intersect_plane(xy) {
            Some(GeomIntersection::Point(p)) => {
                assert!(p.approx_eq(Vector::new(1.0, 2.0, 0.0), EPS));
            }
            other => panic!("expected Point intersection, got {other:?}"),
        }

        assert_eq!(ax1.intersect_plane(xy), Some(GeomIntersection::Axis(ax1)));
        assert_eq!(ax_skew.intersect_plane(xy), None);
    }
}
