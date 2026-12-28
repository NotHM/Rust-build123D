//! Behavior, arithmetic operators, conversions, and geometric predicates for [`Vector`].
//!
//! Mirrors upstream `build123d.geometry.Vector` (`gp_Vec` / `gp_Pnt` / `gp_Dir`).
//! The [`Vector`] struct definition, `PartialEq`, `Default`, `Serialize`,
//! `Deserialize`, and `pub(crate)` raw conversion helpers live in
//! [`crate::geometry::types`].

use std::fmt;
use std::ops::{
    Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign,
};

use b123d_occt_sys::Pnt3;
use nalgebra::{Point3, Unit, UnitQuaternion, Vector3, Vector4};

use crate::constants::{GEOM_KEY_DIGITS, RAD2DEG, TOLERANCE, TOL_DIGITS};
use crate::geometry::types::{self, Axis, Matrix, Plane, Vector};
use crate::{B123dError, Result};

impl Vector {
    /// Zero vector `(0.0, 0.0, 0.0)`.
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    /// Unit vector along the positive X axis `(1.0, 0.0, 0.0)`.
    pub const X: Self = Self {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };

    /// Unit vector along the positive Y axis `(0.0, 1.0, 0.0)`.
    pub const Y: Self = Self {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };

    /// Unit vector along the positive Z axis `(0.0, 0.0, 1.0)`.
    pub const Z: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };

    /// Construct a 3D vector from `(x, y, z)` components.
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    /// Construct a 3D vector in the XY plane (`z = 0.0`).
    #[inline]
    pub const fn from_vec2(x: f64, y: f64) -> Self {
        Self { x, y, z: 0.0 }
    }

    /// Construct a vector in the XY plane from polar coordinates.
    ///
    /// `angle_deg` is measured counter-clockwise from `+X` in **degrees**.
    #[inline]
    pub fn from_polar(radius: f64, angle_deg: f64) -> Self {
        let (sin_a, cos_a) = angle_deg.to_radians().sin_cos();
        Self {
            x: radius * cos_a,
            y: radius * sin_a,
            z: 0.0,
        }
    }

    /// Dot (inner) product `self · other`.
    #[inline]
    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    /// Cross (outer) product `self × other`.
    #[inline]
    pub fn cross(self, other: Self) -> Self {
        types::cross_raw(self, other)
    }

    /// Squared Euclidean length `‖self‖²`.
    #[inline]
    pub fn length_squared(self) -> f64 {
        self.dot(self)
    }

    /// Euclidean length (magnitude) `‖self‖`.
    #[inline]
    pub fn length(self) -> f64 {
        self.length_squared().sqrt()
    }

    /// Return a unit-length copy of `self`, or an error if `self` is zero or non-finite.
    pub fn try_normalized(self) -> Result<Self> {
        let len = self.length();
        if !len.is_finite() || len <= TOLERANCE {
            return Err(B123dError::invalid_geometry(
                "cannot normalize zero-length or non-finite vector",
            ));
        }
        Ok(Self {
            x: self.x / len,
            y: self.y / len,
            z: self.z / len,
        })
    }

    /// Scale `self` to unit length.
    ///
    /// # Panics
    ///
    /// Panics if `self` has length `<= TOLERANCE` or is non-finite. Use
    /// [`Self::try_normalized`] for fallible normalization.
    #[inline]
    pub fn normalized(self) -> Self {
        self.try_normalized()
            .expect("cannot normalize zero-length or non-finite vector")
    }

    /// Return a vector with the same magnitude pointing in the opposite direction.
    #[inline]
    pub fn reverse(self) -> Self {
        -self
    }

    /// Return `self` (matches upstream `Vector.center()` for uniform shape interfaces).
    #[inline]
    pub const fn center(self) -> Self {
        self
    }

    /// Unsigned angle between `self` and `other` in **degrees** (`[0, 180]`).
    ///
    /// Returns `0.0` if either vector has zero length.
    pub fn get_angle(self, other: Self) -> f64 {
        if self.length_squared() == 0.0 || other.length_squared() == 0.0 {
            return 0.0;
        }
        self.cross(other).length().atan2(self.dot(other)) * RAD2DEG
    }

    /// Signed angle from `self` to `other` in **degrees** (`(-180, 180]`).
    ///
    /// Mirrors upstream `Vector.get_signed_angle(vec, normal)` (`gp_Vec::AngleWithRef`):
    /// when `normal` is `None`, the reference normal defaults to `(0, 0, -1)`.
    /// Returns `0.0` if `self`, `other`, or the reference normal has zero length.
    pub fn get_signed_angle(self, other: Self, normal: Option<Self>) -> f64 {
        let ref_normal = normal.unwrap_or(Self {
            x: 0.0,
            y: 0.0,
            z: -1.0,
        });
        if self.length_squared() == 0.0
            || other.length_squared() == 0.0
            || ref_normal.length_squared() == 0.0
        {
            return 0.0;
        }
        let cross = self.cross(other);
        let mut sin_mag = cross.length();
        if cross.dot(ref_normal) < 0.0 {
            sin_mag = -sin_mag;
        }
        sin_mag.atan2(self.dot(other)) * RAD2DEG
    }

    /// Return `true` if `self` and `other` are orthogonal (angle is 90° within
    /// `angular_tolerance_deg`). Returns `false` if either vector has zero length.
    pub fn is_normal(self, other: Self, angular_tolerance_deg: f64) -> bool {
        if self.length_squared() == 0.0 || other.length_squared() == 0.0 {
            return false;
        }
        (self.get_angle(other) - 90.0).abs() <= angular_tolerance_deg
    }

    /// Return `true` if `self` and `other` point in opposite directions (angle is
    /// 180° within `angular_tolerance_deg`). Returns `false` if either vector has
    /// zero length.
    pub fn is_opposite(self, other: Self, angular_tolerance_deg: f64) -> bool {
        if self.length_squared() == 0.0 || other.length_squared() == 0.0 {
            return false;
        }
        (180.0 - self.get_angle(other)).abs() <= angular_tolerance_deg
    }

    /// Return `true` if `self` and `other` are parallel (angle is 0° or 180°
    /// within `angular_tolerance_deg`). Returns `false` if either vector has zero
    /// length.
    pub fn is_parallel(self, other: Self, angular_tolerance_deg: f64) -> bool {
        if self.length_squared() == 0.0 || other.length_squared() == 0.0 {
            return false;
        }
        let angle = self.get_angle(other);
        angle <= angular_tolerance_deg || (180.0 - angle).abs() <= angular_tolerance_deg
    }

    /// Project `self` onto the line through the origin directed by `line`.
    ///
    /// Matches upstream `Vector.project_to_line(line: Vector)`. Returns
    /// [`Vector::ZERO`] if `line` has zero length.
    pub fn project_to_line(self, line: Self) -> Self {
        let len_sq = line.length_squared();
        if len_sq == 0.0 {
            return Self::ZERO;
        }
        line * (self.dot(line) / len_sq)
    }

    /// Minimum unsigned distance from point `self` to the infinite line `line`.
    pub fn distance_to_line(self, line: Axis) -> f64 {
        let dir_len = line.direction.length();
        if dir_len == 0.0 {
            return (self - line.position).length();
        }
        (self - line.position).cross(line.direction).length() / dir_len
    }

    /// Minimum unsigned distance from point `self` to `plane`.
    #[inline]
    pub fn distance_to_plane(self, plane: Plane) -> f64 {
        self.signed_distance_from_plane(plane).abs()
    }

    /// Signed distance from `plane` to point `self` along `plane.z_dir`.
    #[inline]
    pub fn signed_distance_from_plane(self, plane: Plane) -> f64 {
        (self - plane.origin).dot(plane.z_dir)
    }

    /// Orthogonally project point `self` onto `plane`.
    pub fn project_to_plane(self, plane: Plane) -> Self {
        let normal = plane.z_dir;
        let denom = normal.length_squared();
        if denom == 0.0 {
            return self;
        }
        self - normal * ((self - plane.origin).dot(normal) / denom)
    }

    /// Apply a general 4×4 affine transformation matrix to `self`.
    ///
    /// When `is_direction` is `false`, `self` is treated as a 3D point
    /// (translated, rotated, scaled, and sheared; perspective-divided when
    /// `w != 1.0`). When `is_direction` is `true`, `self` is transformed as a
    /// direction vector (translation omitted) and normalized to unit length.
    pub fn transform(self, mat: &Matrix, is_direction: bool) -> Self {
        if is_direction {
            let v = Vector4::new(self.x, self.y, self.z, 0.0);
            let r = mat.data * v;
            Self::new(r.x, r.y, r.z).normalized()
        } else {
            let v = Vector4::new(self.x, self.y, self.z, 1.0);
            let r = mat.data * v;
            if r.w != 0.0 && r.w != 1.0 {
                Self::new(r.x / r.w, r.y / r.w, r.z / r.w)
            } else {
                Self::new(r.x, r.y, r.z)
            }
        }
    }

    /// Rotate `self` as a free vector about `axis.direction` by `angle_deg` degrees.
    ///
    /// Mirrors upstream `Vector.rotate(axis, angle)` (`gp_Vec::Rotated`), which
    /// rotates a free vector around the axis direction (ignoring `axis.position`).
    pub fn rotate(self, axis: Axis, angle_deg: f64) -> Self {
        if axis.direction.length_squared() <= TOLERANCE * TOLERANCE {
            return self;
        }
        let dir = Unit::new_normalize(axis.direction.to_na_vec3());
        let rot = UnitQuaternion::from_axis_angle(&dir, angle_deg.to_radians());
        Self::from_na_vec3(rot * self.to_na_vec3())
    }

    /// Round each component to `digits` decimal places (normalizing `-0.0` to `0.0`).
    #[inline]
    pub fn round(self, digits: u32) -> Self {
        Self {
            x: types::rounded_value(self.x, digits),
            y: types::rounded_value(self.y, digits),
            z: types::rounded_value(self.z, digits),
        }
    }

    /// Return `true` if the Euclidean distance between `self` and `other` is `<= tol`.
    #[inline]
    pub fn approx_eq(self, other: Self, tol: f64) -> bool {
        (self - other).length() <= tol
    }

    /// Canonical rounded integer key matching upstream `Vector._key()`
    /// (`GEOM_KEY_DIGITS = 5`).
    #[inline]
    pub fn geom_key(self) -> (i64, i64, i64) {
        (
            types::rounded_key_i64(self.x, GEOM_KEY_DIGITS),
            types::rounded_key_i64(self.y, GEOM_KEY_DIGITS),
            types::rounded_key_i64(self.z, GEOM_KEY_DIGITS),
        )
    }

    /// Convert to a fixed `[x, y, z]` array.
    #[inline]
    pub const fn to_array(self) -> [f64; 3] {
        self.to_array_raw()
    }

    /// Convert to `b123d_occt_sys::Pnt3`.
    #[inline]
    pub const fn to_pnt3(self) -> Pnt3 {
        Pnt3 {
            x: self.x,
            y: self.y,
            z: self.z,
        }
    }

    // NOTE: `Vector::to_na_vec3(self) -> Vector3<f64>` is already defined as
    // `pub(crate)` in `geometry/types.rs`. Defining a second inherent method
    // with the same name here would fail with E0592; external callers can use
    // `Vector3::<f64>::from(v)` via the `From<Vector> for Vector3<f64>` impl
    // below until `types.rs` widens `to_na_vec3` to `pub`.
}

// ---------------------------------------------------------------------------
// Arithmetic & indexing operators
// ---------------------------------------------------------------------------

impl Add for Vector {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
            z: self.z + rhs.z,
        }
    }
}

impl Sub for Vector {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
        }
    }
}

impl Mul<f64> for Vector {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: f64) -> Self::Output {
        Self {
            x: self.x * rhs,
            y: self.y * rhs,
            z: self.z * rhs,
        }
    }
}

impl Mul<Vector> for f64 {
    type Output = Vector;

    #[inline]
    fn mul(self, rhs: Vector) -> Self::Output {
        rhs * self
    }
}

impl Div<f64> for Vector {
    type Output = Self;

    #[inline]
    fn div(self, rhs: f64) -> Self::Output {
        let inv = 1.0 / rhs;
        self * inv
    }
}

impl Neg for Vector {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }
}

impl AddAssign for Vector {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl SubAssign for Vector {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl MulAssign<f64> for Vector {
    #[inline]
    fn mul_assign(&mut self, rhs: f64) {
        self.x *= rhs;
        self.y *= rhs;
        self.z *= rhs;
    }
}

impl DivAssign<f64> for Vector {
    #[inline]
    fn div_assign(&mut self, rhs: f64) {
        let inv = 1.0 / rhs;
        *self *= inv;
    }
}

impl Index<usize> for Vector {
    type Output = f64;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        match index {
            0 => &self.x,
            1 => &self.y,
            2 => &self.z,
            _ => panic!("Vector index out of bounds: {index} (expected 0..=2)"),
        }
    }
}

impl IndexMut<usize> for Vector {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        match index {
            0 => &mut self.x,
            1 => &mut self.y,
            2 => &mut self.z,
            _ => panic!("Vector index out of bounds: {index} (expected 0..=2)"),
        }
    }
}

// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------

#[inline]
fn format_trimmed(value: f64) -> f64 {
    if value.abs() > TOLERANCE {
        types::rounded_value(value, TOL_DIGITS)
    } else {
        0.0
    }
}

impl fmt::Display for Vector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Vector: (X={}, Y={}, Z={})",
            format_trimmed(self.x),
            format_trimmed(self.y),
            format_trimmed(self.z)
        )
    }
}

// ---------------------------------------------------------------------------
// `From` conversions
// ---------------------------------------------------------------------------

impl From<(f64, f64)> for Vector {
    #[inline]
    fn from((x, y): (f64, f64)) -> Self {
        Self::from_vec2(x, y)
    }
}

impl From<(f64, f64, f64)> for Vector {
    #[inline]
    fn from((x, y, z): (f64, f64, f64)) -> Self {
        Self::new(x, y, z)
    }
}

impl From<[f64; 2]> for Vector {
    #[inline]
    fn from([x, y]: [f64; 2]) -> Self {
        Self::from_vec2(x, y)
    }
}

impl From<[f64; 3]> for Vector {
    #[inline]
    fn from(arr: [f64; 3]) -> Self {
        Self::from_array_raw(arr)
    }
}

impl From<Vector3<f64>> for Vector {
    #[inline]
    fn from(v: Vector3<f64>) -> Self {
        Self::from_na_vec3(v)
    }
}

impl From<Point3<f64>> for Vector {
    #[inline]
    fn from(p: Point3<f64>) -> Self {
        Self::new(p.x, p.y, p.z)
    }
}

impl From<Pnt3> for Vector {
    #[inline]
    fn from(p: Pnt3) -> Self {
        Self::new(p.x, p.y, p.z)
    }
}

impl From<Vector> for [f64; 3] {
    #[inline]
    fn from(v: Vector) -> Self {
        v.to_array()
    }
}

impl From<Vector> for Pnt3 {
    #[inline]
    fn from(v: Vector) -> Self {
        v.to_pnt3()
    }
}

impl From<Vector> for Vector3<f64> {
    #[inline]
    fn from(v: Vector) -> Self {
        v.to_na_vec3()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 1e-9;

    #[test]
    fn constants_and_constructors() {
        assert_eq!(Vector::ZERO, Vector::new(0.0, 0.0, 0.0));
        assert_eq!(Vector::X, Vector::new(1.0, 0.0, 0.0));
        assert_eq!(Vector::Y, Vector::new(0.0, 1.0, 0.0));
        assert_eq!(Vector::Z, Vector::new(0.0, 0.0, 1.0));
        assert_eq!(Vector::from_vec2(3.0, 4.0), Vector::new(3.0, 4.0, 0.0));

        let p = Vector::from_polar(10.0, 90.0);
        assert!(p.approx_eq(Vector::new(0.0, 10.0, 0.0), EPS));

        let p45 = Vector::from_polar(2_f64.sqrt(), 45.0);
        assert!(p45.approx_eq(Vector::new(1.0, 1.0, 0.0), EPS));
    }

    #[test]
    fn arithmetic_and_indexing() {
        let a = Vector::new(1.0, 2.0, 3.0);
        let b = Vector::new(4.0, -1.0, 2.0);
        assert_eq!(a + b, Vector::new(5.0, 1.0, 5.0));
        assert_eq!(a - b, Vector::new(-3.0, 3.0, 1.0));
        assert_eq!(a * 2.0, Vector::new(2.0, 4.0, 6.0));
        assert_eq!(2.0 * a, Vector::new(2.0, 4.0, 6.0));
        assert_eq!(a / 2.0, Vector::new(0.5, 1.0, 1.5));
        assert_eq!(-a, Vector::new(-1.0, -2.0, -3.0));
        assert_eq!(a.reverse(), -a);
        assert_eq!(a.center(), a);

        let mut c = a;
        c += b;
        assert_eq!(c, Vector::new(5.0, 1.0, 5.0));
        c -= b;
        assert_eq!(c, a);
        c *= 3.0;
        assert_eq!(c, Vector::new(3.0, 6.0, 9.0));
        c /= 3.0;
        assert_eq!(c, a);

        assert_eq!(c[0], 1.0);
        assert_eq!(c[1], 2.0);
        assert_eq!(c[2], 3.0);
        c[1] = 10.0;
        assert_eq!(c.y, 10.0);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn index_out_of_bounds_panics() {
        let v = Vector::X;
        let _ = v[3];
    }

    #[test]
    fn conversions_roundtrip() {
        let v = Vector::new(1.5, -2.5, 3.5);
        assert_eq!(Vector::from((1.5, -2.5)), Vector::new(1.5, -2.5, 0.0));
        assert_eq!(Vector::from((1.5, -2.5, 3.5)), v);
        assert_eq!(Vector::from([1.5, -2.5]), Vector::new(1.5, -2.5, 0.0));
        assert_eq!(Vector::from([1.5, -2.5, 3.5]), v);
        assert_eq!(<[f64; 3]>::from(v), [1.5, -2.5, 3.5]);
        assert_eq!(v.to_array(), [1.5, -2.5, 3.5]);

        let na = Vector3::from(v);
        assert_eq!(Vector::from(na), v);
        assert_eq!(Vector::from(Point3::new(1.5, -2.5, 3.5)), v);

        let pnt = Pnt3::from(v);
        assert_eq!(pnt.x, v.x);
        assert_eq!(pnt.y, v.y);
        assert_eq!(pnt.z, v.z);
        assert_eq!(Vector::from(pnt), v);
        assert_eq!(v.to_pnt3().z, 3.5);
    }

    #[test]
    fn dot_cross_length_and_normalize() {
        assert_eq!(Vector::X.dot(Vector::Y), 0.0);
        assert_eq!(Vector::X.cross(Vector::Y), Vector::Z);
        assert_eq!(Vector::new(3.0, 4.0, 0.0).length_squared(), 25.0);
        assert_eq!(Vector::new(3.0, 4.0, 0.0).length(), 5.0);

        let n = Vector::new(3.0, 4.0, 0.0).normalized();
        assert!(n.approx_eq(Vector::new(0.6, 0.8, 0.0), EPS));
        assert!((n.length() - 1.0).abs() < EPS);

        assert!(Vector::ZERO.try_normalized().is_err());
        assert!(Vector::new(f64::NAN, 0.0, 0.0).try_normalized().is_err());
    }

    #[test]
    fn angles_and_predicates() {
        assert!((Vector::X.get_angle(Vector::Y) - 90.0).abs() < EPS);
        assert!((Vector::X.get_angle(-Vector::X) - 180.0).abs() < EPS);
        assert!((Vector::X.get_angle(Vector::X) - 0.0).abs() < EPS);
        assert_eq!(Vector::ZERO.get_angle(Vector::X), 0.0);

        // Default signed-angle normal is (0, 0, -1), matching upstream.
        assert!((Vector::X.get_signed_angle(Vector::Y, None) + 90.0).abs() < EPS);
        assert!((Vector::X.get_signed_angle(Vector::Y, Some(Vector::Z)) - 90.0).abs() < EPS);
        assert!((Vector::Y.get_signed_angle(Vector::X, Some(Vector::Z)) + 90.0).abs() < EPS);

        assert!(Vector::X.is_normal(Vector::Y, 1e-5));
        assert!(!Vector::X.is_normal(Vector::X, 1e-5));
        assert!(!Vector::ZERO.is_normal(Vector::X, 1e-5));

        assert!(Vector::X.is_opposite(-Vector::X, 1e-5));
        assert!(!Vector::X.is_opposite(Vector::X, 1e-5));

        assert!(Vector::X.is_parallel(Vector::new(5.0, 0.0, 0.0), 1e-5));
        assert!(Vector::X.is_parallel(Vector::new(-5.0, 0.0, 0.0), 1e-5));
        assert!(!Vector::X.is_parallel(Vector::Y, 1e-5));
    }

    #[test]
    fn projections_and_distances() {
        let v = Vector::new(3.0, 4.0, 5.0);
        assert!(v
            .project_to_line(Vector::new(2.0, 0.0, 0.0))
            .approx_eq(Vector::new(3.0, 0.0, 0.0), EPS));
        assert_eq!(v.project_to_line(Vector::ZERO), Vector::ZERO);

        let ax = Axis::from_raw_unchecked(Vector::new(0.0, 1.0, 0.0), Vector::X);
        assert!((v.distance_to_line(ax) - 3.0_f64.hypot(5.0)).abs() < EPS);

        let plane =
            Plane::from_raw_unchecked(Vector::new(0.0, 0.0, 2.0), Vector::X, Vector::Y, Vector::Z);
        assert!((v.signed_distance_from_plane(plane) - 3.0).abs() < EPS);
        assert!((v.distance_to_plane(plane) - 3.0).abs() < EPS);
        assert!(v
            .project_to_plane(plane)
            .approx_eq(Vector::new(3.0, 4.0, 2.0), EPS));
    }

    #[test]
    fn transform_and_rotate() {
        let mut m = Matrix::default();
        // Scale X by 2, translate by (10, 20, 30).
        m.data[(0, 0)] = 2.0;
        m.data[(0, 3)] = 10.0;
        m.data[(1, 3)] = 20.0;
        m.data[(2, 3)] = 30.0;

        let p = Vector::new(3.0, 4.0, 5.0).transform(&m, false);
        assert!(p.approx_eq(Vector::new(16.0, 24.0, 35.0), EPS));

        let d = Vector::new(1.0, 1.0, 0.0).transform(&m, true);
        assert!(d.approx_eq(Vector::new(2.0, 1.0, 0.0).normalized(), EPS));
        assert!((d.length() - 1.0).abs() < EPS);

        // Rotate free vector about Z by 90 degrees (ignores axis position).
        let z_off = Axis::from_raw_unchecked(Vector::new(100.0, 0.0, 0.0), Vector::Z);
        let r = Vector::X.rotate(z_off, 90.0);
        assert!(r.approx_eq(Vector::Y, EPS));
    }

    #[test]
    fn rounding_keys_and_display() {
        let v = Vector::new(1.2345678, -0.0000001, -2.5);
        assert_eq!(v.round(2), Vector::new(1.23, 0.0, -2.5));
        assert_eq!(v.geom_key(), (123457, 0, -250000));
        assert_eq!(format!("{v}"), "Vector: (X=1.234568, Y=0, Z=-2.5)");
    }
}
