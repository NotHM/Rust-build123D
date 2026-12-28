//! Rigid 3D transformations ([`Location`], [`Rotation`] / [`super::types::Rot`], and [`Pos`]).
//!
//! This module ports upstream `build123d.geometry.Location`,
//! `build123d.geometry.Rotation` (`Rot`), and `build123d.geometry.Pos` onto
//! `b123d-core`'s SE(3) `(Vector, UnitQuaternion<f64>)` representation defined
//! in [`super::types`].
//!
//! To keep Wave 1B submodules decoupled, this module relies strictly on raw
//! struct fields and `pub(crate)` helpers from [`super::types`].

use std::fmt;
use std::ops::{Deref, Mul, Neg};

use b123d_occt_sys::gp::Trsf4x4;
use nalgebra::{Isometry3, Matrix3, Point3, Rotation3, Unit, UnitQuaternion, Vector3};

use crate::constants::{GEOM_KEY_DIGITS, TOLERANCE, TOL_DIGITS};
use crate::enums::{Extrinsic, Intrinsic};
use crate::{B123dError, Result};

use super::types::{
    canonical_quaternion_components, canonicalize_quaternion, cross_raw,
    quat_from_intrinsic_xyz_deg, rounded_key_i64, rounded_value, Axis, GeomIntersection, Location,
    Plane, Pos, Rotation, RotationOrder, Vector,
};
use super::VectorLike;

const GIMBAL_LOCK_EPS: f64 = 1e-12;

// ---------------------------------------------------------------------------
// Internal vector, formatting, and 24-sequence Euler math helpers
// ---------------------------------------------------------------------------

#[inline]
fn clean_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

#[inline]
fn vec_sub(a: Vector, b: Vector) -> Vector {
    Vector {
        x: a.x - b.x,
        y: a.y - b.y,
        z: a.z - b.z,
    }
}

#[inline]
fn vec_add(a: Vector, b: Vector) -> Vector {
    Vector {
        x: a.x + b.x,
        y: a.y + b.y,
        z: a.z + b.z,
    }
}

#[inline]
fn vec_scale(v: Vector, s: f64) -> Vector {
    Vector {
        x: v.x * s,
        y: v.y * s,
        z: v.z * s,
    }
}

#[inline]
fn vec_dot(a: Vector, b: Vector) -> f64 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

#[inline]
fn vec_len(v: Vector) -> f64 {
    vec_dot(v, v).sqrt()
}

#[inline]
fn vec_normalize_checked(v: Vector, label: &str) -> Result<Vector> {
    let len = vec_len(v);
    if !len.is_finite() || len <= TOLERANCE {
        return Err(B123dError::invalid_geometry(format!(
            "{label} must be non-null"
        )));
    }
    Ok(Vector {
        x: v.x / len,
        y: v.y / len,
        z: v.z / len,
    })
}

#[inline]
fn vec_approx_eq(a: Vector, b: Vector, tol: f64) -> bool {
    (a.x - b.x).abs() <= tol && (a.y - b.y).abs() <= tol && (a.z - b.z).abs() <= tol
}

#[inline]
fn axis_unit_vec(axis_idx: usize) -> Unit<Vector3<f64>> {
    match axis_idx {
        0 => Vector3::x_axis(),
        1 => Vector3::y_axis(),
        _ => Vector3::z_axis(),
    }
}

#[inline]
const fn intrinsic_axes(order: Intrinsic) -> [usize; 3] {
    match order {
        Intrinsic::XYZ => [0, 1, 2],
        Intrinsic::XZY => [0, 2, 1],
        Intrinsic::YZX => [1, 2, 0],
        Intrinsic::YXZ => [1, 0, 2],
        Intrinsic::ZXY => [2, 0, 1],
        Intrinsic::ZYX => [2, 1, 0],
        Intrinsic::XYX => [0, 1, 0],
        Intrinsic::XZX => [0, 2, 0],
        Intrinsic::YZY => [1, 2, 1],
        Intrinsic::YXY => [1, 0, 1],
        Intrinsic::ZXZ => [2, 0, 2],
        Intrinsic::ZYZ => [2, 1, 2],
    }
}

#[inline]
const fn extrinsic_axes(order: Extrinsic) -> [usize; 3] {
    match order {
        Extrinsic::XYZ => [0, 1, 2],
        Extrinsic::XZY => [0, 2, 1],
        Extrinsic::YZX => [1, 2, 0],
        Extrinsic::YXZ => [1, 0, 2],
        Extrinsic::ZXY => [2, 0, 1],
        Extrinsic::ZYX => [2, 1, 0],
        Extrinsic::XYX => [0, 1, 0],
        Extrinsic::XZX => [0, 2, 0],
        Extrinsic::YZY => [1, 2, 1],
        Extrinsic::YXY => [1, 0, 1],
        Extrinsic::ZXZ => [2, 0, 2],
        Extrinsic::ZYZ => [2, 1, 2],
    }
}

/// Cyclic parity `+1.0` for `(X, Y, Z)`, `(Y, Z, X)`, `(Z, X, Y)` and `-1.0`
/// for `(X, Z, Y)`, `(Z, Y, X)`, `(Y, X, Z)`.
#[inline]
const fn cyclic_parity(i: usize, j: usize) -> f64 {
    if (i + 1) % 3 == j {
        1.0
    } else {
        -1.0
    }
}

/// Construct a canonicalized unit quaternion from generalized Euler angles
/// `(a_deg, b_deg, c_deg)` in degrees for any of the 24 [`RotationOrder`]
/// conventions, matching OCCT `gp_Quaternion::SetEulerAngles`.
fn quat_from_euler_order_deg(
    a_deg: f64,
    b_deg: f64,
    c_deg: f64,
    ordering: RotationOrder,
) -> UnitQuaternion<f64> {
    if ordering == RotationOrder::Intrinsic(Intrinsic::XYZ) {
        return quat_from_intrinsic_xyz_deg(a_deg, b_deg, c_deg);
    }

    let a_rad = a_deg.to_radians();
    let b_rad = b_deg.to_radians();
    let c_rad = c_deg.to_radians();

    let q = match ordering {
        RotationOrder::Intrinsic(intr) => {
            let [a1, a2, a3] = intrinsic_axes(intr);
            let q1 = UnitQuaternion::from_axis_angle(&axis_unit_vec(a1), a_rad);
            let q2 = UnitQuaternion::from_axis_angle(&axis_unit_vec(a2), b_rad);
            let q3 = UnitQuaternion::from_axis_angle(&axis_unit_vec(a3), c_rad);
            q1 * q2 * q3
        }
        RotationOrder::Extrinsic(extr) => {
            // Extrinsic rotations act about fixed world axes: first a1 by a,
            // then a2 by b, then a3 by c => active composition R_a3(c) * R_a2(b) * R_a1(a).
            let [a1, a2, a3] = extrinsic_axes(extr);
            let q1 = UnitQuaternion::from_axis_angle(&axis_unit_vec(a1), a_rad);
            let q2 = UnitQuaternion::from_axis_angle(&axis_unit_vec(a2), b_rad);
            let q3 = UnitQuaternion::from_axis_angle(&axis_unit_vec(a3), c_rad);
            q3 * q2 * q1
        }
    };
    canonicalize_quaternion(q)
}

/// Decompose a 3×3 rotation matrix into Intrinsic Euler angles `(alpha, beta, gamma)`
/// in radians for axis triplet `[a1, a2, a3]`.
fn mat_to_intrinsic_axes_rad(m: &Matrix3<f64>, [a1, a2, a3]: [usize; 3]) -> [f64; 3] {
    if a1 != a3 {
        // Tait-Bryan sequence (three distinct axes): R = R_a1(alpha) * R_a2(beta) * R_a3(gamma).
        // Use hypot + atan2 rather than asin to preserve full 53-bit precision near beta = ±90°.
        let i = a1;
        let j = a2;
        let k = a3;
        let sigma = cyclic_parity(i, j);
        let sb = sigma * m[(i, k)];
        let cb = 0.5 * (m[(i, i)].hypot(m[(i, j)]) + m[(j, k)].hypot(m[(k, k)]));
        let beta = sb.atan2(cb);
        let (alpha, gamma) = if cb > GIMBAL_LOCK_EPS {
            (
                (-sigma * m[(j, k)]).atan2(m[(k, k)]),
                (-sigma * m[(i, j)]).atan2(m[(i, i)]),
            )
        } else {
            // Gimbal lock (cb == 0): match OCCT / Shoemake convention (alpha = 0 for Intrinsic).
            (0.0, (sigma * m[(j, i)]).atan2(m[(j, j)]))
        };
        [alpha, beta, gamma]
    } else {
        // Proper Euler sequence (a3 == a1): R = R_i(alpha) * R_j(beta) * R_i(gamma)
        let i = a1;
        let j = a2;
        let k = 3 - i - j;
        let sigma = cyclic_parity(i, j);
        let sb = m[(i, j)].hypot(m[(i, k)]);
        let beta = sb.atan2(m[(i, i)]);
        let (alpha, gamma) = if sb > GIMBAL_LOCK_EPS {
            (
                m[(j, i)].atan2(-sigma * m[(k, i)]),
                m[(i, j)].atan2(sigma * m[(i, k)]),
            )
        } else {
            // Gimbal lock (sb == 0): match OCCT / Shoemake convention (alpha = 0 for Intrinsic).
            (0.0, (-sigma * m[(j, k)]).atan2(m[(j, j)]))
        };
        [alpha, beta, gamma]
    }
}

/// Extract Euler angles `[a_deg, b_deg, c_deg]` in degrees for any of the 24
/// [`RotationOrder`] sequences, matching OCCT `gp_Quaternion::GetEulerAngles`.
fn quat_to_euler_order_deg(q: &UnitQuaternion<f64>, ordering: RotationOrder) -> [f64; 3] {
    let rot = q.to_rotation_matrix();
    let m = rot.matrix();

    let [a_rad, b_rad, c_rad] = match ordering {
        RotationOrder::Intrinsic(intr) => mat_to_intrinsic_axes_rad(m, intrinsic_axes(intr)),
        RotationOrder::Extrinsic(extr) => {
            // Extrinsic (a1, a2, a3) with (alpha, beta, gamma) satisfies
            // R = R_a3(gamma) * R_a2(beta) * R_a1(alpha), which is identical to
            // Intrinsic (a3, a2, a1) with (gamma, beta, alpha).
            let [a1, a2, a3] = extrinsic_axes(extr);
            let [gamma, beta, alpha] = mat_to_intrinsic_axes_rad(m, [a3, a2, a1]);
            [alpha, beta, gamma]
        }
    };

    [
        clean_zero(a_rad.to_degrees()),
        clean_zero(b_rad.to_degrees()),
        clean_zero(c_rad.to_degrees()),
    ]
}

/// Format a floating-point component matching upstream Python `Vector.__format__(".6g")`:
/// values with `|x| <= TOLERANCE` trim to `0`, otherwise rounded to `TOL_DIGITS`
/// decimal places and formatted to `TOL_DIGITS` significant figures with
/// trailing fractional zeros stripped.
fn format_float_tol_g(value: f64) -> String {
    if !value.is_finite() {
        return value.to_string();
    }
    if value.abs() <= TOLERANCE {
        return "0".to_owned();
    }
    let trimmed = rounded_value(value, TOL_DIGITS);
    if trimmed == 0.0 {
        return "0".to_owned();
    }

    let sig = TOL_DIGITS as i32;
    let abs_val = trimmed.abs();
    let mut exp10 = abs_val.log10().floor() as i32;
    // Guard against log10 boundary rounding (e.g. 999.9999 -> exp10 = 3 at 6 sig figs).
    let scale_check = 10_f64.powi(sig - 1 - exp10);
    if (abs_val * scale_check).round() >= 10_f64.powi(sig) {
        exp10 += 1;
    }

    if (-4..sig).contains(&exp10) {
        let frac_digits = (sig - 1 - exp10).max(0) as usize;
        let mut s = format!("{trimmed:.frac_digits$}");
        if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.pop();
            }
        }
        if s == "-0" {
            "0".to_owned()
        } else {
            s
        }
    } else {
        let mantissa = trimmed / 10_f64.powi(exp10);
        let frac_digits = (sig - 1).max(0) as usize;
        let mut m_str = format!("{mantissa:.frac_digits$}");
        if m_str.contains('.') {
            while m_str.ends_with('0') {
                m_str.pop();
            }
            if m_str.ends_with('.') {
                m_str.pop();
            }
        }
        let sign = if exp10 >= 0 { '+' } else { '-' };
        let abs_exp = exp10.unsigned_abs();
        format!("{m_str}e{sign}{abs_exp:02}")
    }
}

#[inline]
fn format_vec_tol_g(v: Vector) -> String {
    format!(
        "({}, {}, {})",
        format_float_tol_g(v.x),
        format_float_tol_g(v.y),
        format_float_tol_g(v.z)
    )
}

fn format_named_location(
    type_name: &str,
    loc: &Location,
    f: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    write!(
        f,
        "{type_name}: (position={}, orientation={})",
        format_vec_tol_g(loc.position),
        format_vec_tol_g(loc.orientation())
    )
}

#[inline]
fn mul_location_location(lhs: Location, rhs: Location) -> Location {
    Location::from_isometry_raw(lhs.to_isometry_raw() * rhs.to_isometry_raw())
}

#[inline]
fn mul_location_plane(lhs: Location, rhs: Plane) -> Plane {
    // Mirrors upstream `Location.__mul__(other: Plane)` -> `other.moved(self)`
    // -> `Plane(other.location * self)`.
    mul_location_location(Location::from_plane_raw(rhs), lhs).to_plane_raw()
}

#[inline]
fn mul_location_vector(lhs: Location, rhs: Vector) -> Vector {
    let pt = lhs
        .to_isometry_raw()
        .transform_point(&Point3::new(rhs.x, rhs.y, rhs.z));
    Vector {
        x: pt.x,
        y: pt.y,
        z: pt.z,
    }
}

// ---------------------------------------------------------------------------
// Location
// ---------------------------------------------------------------------------

impl Location {
    /// Identity rigid transformation (origin `(0, 0, 0)`, identity rotation).
    #[inline]
    pub fn identity() -> Self {
        Self::default()
    }

    /// Construct a pure-translation [`Location`] at `position`.
    #[inline]
    pub fn from_position(position: impl VectorLike) -> Self {
        Self::from_pos_quat(position.to_vector(), UnitQuaternion::identity())
    }

    /// Construct a [`Location`] from `position` and a rotation around the
    /// global Z axis `(0, 0, 1)` by `angle_deg` degrees.
    ///
    /// Mirrors upstream `Location(position, angle)`.
    #[inline]
    pub fn from_position_and_angle(position: impl VectorLike, angle_deg: f64) -> Self {
        let q = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), angle_deg.to_radians());
        Self::from_pos_quat(position.to_vector(), q)
    }

    /// Construct a [`Location`] from `position` and generalized Euler angles
    /// `euler_deg` (in degrees) using `ordering` (supporting all 24
    /// [`Intrinsic`] and [`Extrinsic`] Euler sequences).
    ///
    /// Mirrors upstream `Location(position, orientation, ordering)`.
    #[inline]
    pub fn from_position_and_orientation(
        position: impl VectorLike,
        euler_deg: impl VectorLike,
        ordering: impl Into<RotationOrder>,
    ) -> Self {
        let angles = euler_deg.to_vector();
        let q = quat_from_euler_order_deg(angles.x, angles.y, angles.z, ordering.into());
        Self::from_pos_quat(position.to_vector(), q)
    }

    /// Construct a [`Location`] from `position` and a rotation around
    /// `direction` by `angle_deg` degrees.
    ///
    /// Mirrors upstream `Location(position, direction, angle)`. Returns
    /// [`B123dError::InvalidGeometry`] if `direction` is zero-length or
    /// contains non-finite components, or if `position` / `angle_deg` is
    /// non-finite.
    pub fn from_position_direction_angle(
        position: impl VectorLike,
        direction: impl VectorLike,
        angle_deg: f64,
    ) -> Result<Self> {
        let pos = position.to_vector();
        if !pos.x.is_finite() || !pos.y.is_finite() || !pos.z.is_finite() {
            return Err(B123dError::invalid_geometry(
                "Location position must be finite",
            ));
        }
        if !angle_deg.is_finite() {
            return Err(B123dError::invalid_geometry(
                "Location rotation angle must be finite",
            ));
        }
        let unit_dir = vec_normalize_checked(direction.to_vector(), "Location rotation direction")?;
        let axis = Unit::new_unchecked(unit_dir.to_na_vec3());
        let q = UnitQuaternion::from_axis_angle(&axis, angle_deg.to_radians());
        Ok(Self::from_pos_quat(pos, q))
    }

    /// Construct a [`Location`] matching the coordinate frame of `plane`.
    ///
    /// Mirrors upstream `Location(plane)`.
    #[inline]
    pub fn from_plane(plane: Plane) -> Self {
        Self::from_plane_raw(plane)
    }

    /// Construct a [`Location`] from `plane` translated by `plane_offset` in
    /// `plane`'s local coordinate system (`Location::from_plane(plane) * Location::from_position(plane_offset)`).
    ///
    /// Mirrors upstream `Location(plane, plane_offset)`.
    #[inline]
    pub fn from_plane_offset(plane: Plane, plane_offset: impl VectorLike) -> Self {
        mul_location_location(
            Self::from_plane_raw(plane),
            Self::from_position(plane_offset),
        )
    }

    /// Construct a [`Location`] from a 4×4 affine matrix [`Trsf4x4`], verifying
    /// that it represents a proper rigid SE(3) transformation (finite entries,
    /// bottom row `[0, 0, 0, 1]`, orthonormal 3×3 block, and determinant `+1`
    /// within [`TOLERANCE`]).
    ///
    /// Mirrors upstream `Location(gp_Trsf)` / OCCT `TopLoc_Location(gp_Trsf)`.
    pub fn from_trsf4x4(trsf: Trsf4x4) -> Result<Self> {
        let m = &trsf.m;
        if m.iter().any(|v| !v.is_finite()) {
            return Err(B123dError::invalid_geometry(
                "Trsf4x4 contains non-finite entries",
            ));
        }
        if m[12].abs() > TOLERANCE
            || m[13].abs() > TOLERANCE
            || m[14].abs() > TOLERANCE
            || (m[15] - 1.0).abs() > TOLERANCE
        {
            return Err(B123dError::invalid_geometry(
                "Trsf4x4 bottom row must be [0, 0, 0, 1]",
            ));
        }

        let mat3 = Matrix3::new(m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]);

        for i in 0..3 {
            for j in 0..3 {
                let dot = mat3[(0, i)] * mat3[(0, j)]
                    + mat3[(1, i)] * mat3[(1, j)]
                    + mat3[(2, i)] * mat3[(2, j)];
                let expected = if i == j { 1.0 } else { 0.0 };
                if (dot - expected).abs() > TOLERANCE {
                    return Err(B123dError::invalid_geometry(
                        "Trsf4x4 linear part must be orthonormal for a rigid Location",
                    ));
                }
            }
        }

        let det = mat3.determinant();
        if (det - 1.0).abs() > TOLERANCE {
            return Err(B123dError::invalid_geometry(format!(
                "Trsf4x4 determinant must be +1.0 for a proper rigid Location, found {det}"
            )));
        }

        let rot = Rotation3::from_matrix_unchecked(mat3);
        let raw_quat = UnitQuaternion::from_rotation_matrix(&rot);
        let unit_quat = UnitQuaternion::new_normalize(raw_quat.into_inner());
        let position = Vector {
            x: clean_zero(m[3]),
            y: clean_zero(m[7]),
            z: clean_zero(m[11]),
        };
        Ok(Self::from_pos_quat(position, unit_quat))
    }

    /// Construct a [`Location`] from a `nalgebra::Isometry3<f64>`.
    #[inline]
    pub fn from_isometry(iso: Isometry3<f64>) -> Self {
        Self::from_isometry_raw(iso)
    }

    /// Extract the orientation as Intrinsic XYZ Euler angles in degrees.
    ///
    /// Mirrors upstream `Location.orientation`.
    #[inline]
    pub fn orientation(&self) -> Vector {
        let [rx, ry, rz] =
            quat_to_euler_order_deg(&self.rotation, RotationOrder::Intrinsic(Intrinsic::XYZ));
        Vector {
            x: rx,
            y: ry,
            z: rz,
        }
    }

    /// Extract the orientation as Euler angles in degrees for any of the 24
    /// [`Intrinsic`] / [`Extrinsic`] [`RotationOrder`] conventions.
    #[inline]
    pub fn orientation_with_order(&self, ordering: impl Into<RotationOrder>) -> Vector {
        let [a, b, c] = quat_to_euler_order_deg(&self.rotation, ordering.into());
        Vector { x: a, y: b, z: c }
    }

    /// Update the translation component of `self`, preserving orientation.
    ///
    /// Mirrors upstream `Location.position = value`.
    #[inline]
    pub fn set_position(&mut self, position: impl VectorLike) {
        self.position = position.to_vector();
    }

    /// Update the orientation component from Intrinsic XYZ Euler angles in
    /// degrees, preserving position.
    ///
    /// Mirrors upstream `Location.orientation = rotation`.
    #[inline]
    pub fn set_orientation(&mut self, euler_xyz_deg: impl VectorLike) {
        let v = euler_xyz_deg.to_vector();
        self.rotation = quat_from_intrinsic_xyz_deg(v.x, v.y, v.z);
    }

    /// Update the orientation component from Euler angles in degrees using
    /// `ordering`, preserving position.
    #[inline]
    pub fn set_orientation_with_order(
        &mut self,
        euler_deg: impl VectorLike,
        ordering: impl Into<RotationOrder>,
    ) {
        let v = euler_deg.to_vector();
        self.rotation = quat_from_euler_order_deg(v.x, v.y, v.z, ordering.into());
    }

    /// Local X axis originating at `self.position`.
    ///
    /// Mirrors upstream `Location.x_axis`.
    #[inline]
    pub fn x_axis(&self) -> Axis {
        let plane = self.to_plane_raw();
        Axis::from_raw_unchecked(plane.origin, plane.x_dir)
    }

    /// Local Y axis originating at `self.position`.
    ///
    /// Mirrors upstream `Location.y_axis`.
    #[inline]
    pub fn y_axis(&self) -> Axis {
        let plane = self.to_plane_raw();
        Axis::from_raw_unchecked(plane.origin, plane.y_dir)
    }

    /// Local Z axis originating at `self.position`.
    ///
    /// Mirrors upstream `Location.z_axis`.
    #[inline]
    pub fn z_axis(&self) -> Axis {
        let plane = self.to_plane_raw();
        Axis::from_raw_unchecked(plane.origin, plane.z_dir)
    }

    /// Return the SE(3) group inverse of `self` (`self * self.inverse() == Location::identity()`).
    ///
    /// Mirrors upstream `Location.inverse()`.
    #[inline]
    pub fn inverse(&self) -> Self {
        Self::from_isometry_raw(self.to_isometry_raw().inverse())
    }

    /// Raise `self` to a signed integer group power in SE(3) (`0` yields
    /// identity, negative exponents invert first).
    ///
    /// Mirrors upstream `Location.__pow__` (`TopLoc_Location::Powered`).
    pub fn pow(&self, exponent: i32) -> Self {
        if exponent == 0 {
            return Self::identity();
        }
        if exponent == 1 {
            return Self::from_pos_quat(self.position, self.rotation);
        }
        if exponent == -1 {
            return self.inverse();
        }

        let mut base = if exponent < 0 {
            self.to_isometry_raw().inverse()
        } else {
            self.to_isometry_raw()
        };
        let mut exp = exponent.unsigned_abs();
        let mut acc = Isometry3::identity();
        while exp > 0 {
            if (exp & 1) == 1 {
                acc *= base;
            }
            exp >>= 1;
            if exp > 0 {
                base *= base;
            }
        }
        Self::from_isometry_raw(acc)
    }

    /// Reflect `self` across `mirror_plane` while preserving a valid
    /// right-handed SE(3) orientation frame (reflecting position, local X, and
    /// local Z across `mirror_plane`, then recomputing `Y = Z × X`).
    ///
    /// Mirrors upstream `Location.mirror(mirror_plane)`.
    pub fn mirror(&self, mirror_plane: Plane) -> Self {
        let n = mirror_plane.z_dir;
        let mirror_dir = |v: Vector| -> Vector {
            let d = vec_dot(v, n);
            vec_sub(v, vec_scale(n, 2.0 * d))
        };

        let to_plane = vec_sub(self.position, mirror_plane.origin);
        let distance = vec_dot(to_plane, n);
        let pos = vec_sub(self.position, vec_scale(n, 2.0 * distance));

        let loc_plane = self.to_plane_raw();
        let mx_raw = mirror_dir(loc_plane.x_dir);
        let mz_raw = mirror_dir(loc_plane.z_dir);

        // Re-orthonormalize to prevent any floating-point drift while building
        // the right-handed mirrored frame (Y = Z × X).
        let mz_len = vec_len(mz_raw);
        let mz_dir = if mz_len > TOLERANCE {
            vec_scale(mz_raw, 1.0 / mz_len)
        } else {
            loc_plane.z_dir
        };
        let my_raw = cross_raw(mz_dir, mx_raw);
        let my_len = vec_len(my_raw);
        let my_dir = if my_len > TOLERANCE {
            vec_scale(my_raw, 1.0 / my_len)
        } else {
            loc_plane.y_dir
        };
        let mx_dir = cross_raw(my_dir, mz_dir);

        Self::from_plane_raw(Plane::from_raw_unchecked(pos, mx_dir, my_dir, mz_dir))
    }

    /// Return the position of `self` (useful for spatial sorting, matching
    /// upstream `Location.center()`).
    #[inline]
    pub fn center(&self) -> Vector {
        self.position
    }

    /// Convert `self` to a row-major [`Trsf4x4`].
    #[inline]
    pub fn to_trsf4x4(&self) -> Trsf4x4 {
        self.to_trsf4x4_raw()
    }

    /// Convert `self` to a `nalgebra::Isometry3<f64>`.
    #[inline]
    pub fn to_isometry(&self) -> Isometry3<f64> {
        self.to_isometry_raw()
    }

    /// Intersect this [`Location`] with an [`Axis`].
    ///
    /// Mirrors upstream `Location.intersect(axis)` / `Axis._intersect_location`:
    /// - Returns `None` if `self.position` does not lie on `axis` within [`TOLERANCE`].
    /// - Returns `Some(GeomIntersection::Location(*self))` if `self`'s Z direction
    ///   matches `axis.direction` within [`TOLERANCE`].
    /// - Otherwise returns `Some(GeomIntersection::Point(self.position))`.
    pub fn intersect_axis(&self, axis: Axis) -> Option<GeomIntersection> {
        let vec_to_point = vec_sub(self.position, axis.position);
        let projected_len = vec_dot(vec_to_point, axis.direction);
        let projected = vec_add(axis.position, vec_scale(axis.direction, projected_len));
        if !vec_approx_eq(self.position, projected, TOLERANCE) {
            return None;
        }
        let loc_z = self.to_plane_raw().z_dir;
        if vec_approx_eq(loc_z, axis.direction, TOLERANCE) {
            Some(GeomIntersection::Location(*self))
        } else {
            Some(GeomIntersection::Point(self.position))
        }
    }

    /// Intersect this [`Location`] with a [`Plane`].
    ///
    /// Mirrors upstream `Location.intersect(plane)` / `Plane._intersect_location`:
    /// - Returns `None` if `self.position` does not lie in `plane` within [`TOLERANCE`].
    /// - Returns `Some(GeomIntersection::Location(*self))` if `self`'s Z direction
    ///   matches `plane.z_dir` within [`TOLERANCE`].
    /// - Otherwise returns `Some(GeomIntersection::Point(self.position))`.
    pub fn intersect_plane(&self, plane: Plane) -> Option<GeomIntersection> {
        let signed_dist = vec_dot(vec_sub(self.position, plane.origin), plane.z_dir);
        if signed_dist.abs() > TOLERANCE {
            return None;
        }
        let loc_z = self.to_plane_raw().z_dir;
        if vec_approx_eq(plane.z_dir, loc_z, TOLERANCE) {
            Some(GeomIntersection::Location(*self))
        } else {
            Some(GeomIntersection::Point(self.position))
        }
    }

    /// Intersect this [`Location`] with a 3D point.
    ///
    /// Mirrors upstream `Location.intersect(vector)`.
    #[inline]
    pub fn intersect_vector(&self, point: impl VectorLike) -> Option<GeomIntersection> {
        let pt = point.to_vector();
        if vec_approx_eq(self.position, pt, TOLERANCE) {
            Some(GeomIntersection::Point(pt))
        } else {
            None
        }
    }

    /// Intersect this [`Location`] with another [`Location`].
    ///
    /// Mirrors upstream `Location.intersect(location)`.
    #[inline]
    pub fn intersect_location(&self, other: &Self) -> Option<GeomIntersection> {
        if self.approx_eq(other, TOLERANCE) {
            Some(GeomIntersection::Location(*self))
        } else if vec_approx_eq(self.position, other.position, TOLERANCE) {
            Some(GeomIntersection::Point(self.position))
        } else {
            None
        }
    }

    /// Tolerant comparison accounting for quaternion double cover (`q` vs `-q`).
    #[inline]
    pub fn approx_eq(&self, other: &Self, tol: f64) -> bool {
        if !vec_approx_eq(self.position, other.position, tol) {
            return false;
        }
        let a = self.rotation.into_inner();
        let b = other.rotation.into_inner();
        let same_sign = (a.i - b.i).abs() <= tol
            && (a.j - b.j).abs() <= tol
            && (a.k - b.k).abs() <= tol
            && (a.w - b.w).abs() <= tol;
        let opp_sign = (a.i + b.i).abs() <= tol
            && (a.j + b.j).abs() <= tol
            && (a.k + b.k).abs() <= tol
            && (a.w + b.w).abs() <= tol;
        same_sign || opp_sign
    }

    /// Quantized canonical key `([px, py, pz], [qi, qj, qk, qw])` at
    /// [`GEOM_KEY_DIGITS`] decimal places for tolerance-aware hashing and
    /// map/set indexing, matching upstream `Location._key()`.
    #[inline]
    pub fn geom_key(&self) -> ([i64; 3], [i64; 4]) {
        let pos_key = [
            rounded_key_i64(self.position.x, GEOM_KEY_DIGITS),
            rounded_key_i64(self.position.y, GEOM_KEY_DIGITS),
            rounded_key_i64(self.position.z, GEOM_KEY_DIGITS),
        ];
        let [qi, qj, qk, qw] = canonical_quaternion_components(&self.rotation);
        let rot_key = [
            rounded_key_i64(qi, GEOM_KEY_DIGITS),
            rounded_key_i64(qj, GEOM_KEY_DIGITS),
            rounded_key_i64(qk, GEOM_KEY_DIGITS),
            rounded_key_i64(qw, GEOM_KEY_DIGITS),
        ];
        (pos_key, rot_key)
    }
}

impl Neg for Location {
    type Output = Self;

    /// Flip local Z (and Y to maintain right-handedness) while keeping
    /// `position` and local X unchanged, matching upstream `Location(-Plane(self))`.
    #[inline]
    fn neg(self) -> Self::Output {
        let p = self.to_plane_raw();
        let neg_z = vec_scale(p.z_dir, -1.0);
        let neg_y = vec_scale(p.y_dir, -1.0);
        Self::from_plane_raw(Plane::from_raw_unchecked(p.origin, p.x_dir, neg_y, neg_z))
    }
}

impl Neg for &Location {
    type Output = Location;

    #[inline]
    fn neg(self) -> Self::Output {
        -(*self)
    }
}

impl fmt::Display for Location {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        format_named_location("Location", self, f)
    }
}

// ---------------------------------------------------------------------------
// Rotation (`Rot`)
// ---------------------------------------------------------------------------

impl Rotation {
    /// Construct a [`Rotation`] about the global origin from Intrinsic XYZ
    /// Euler angles in degrees.
    ///
    /// Mirrors upstream `Rotation(X, Y, Z)`.
    #[inline]
    pub fn from_euler(rx_deg: f64, ry_deg: f64, rz_deg: f64) -> Self {
        let q = quat_from_intrinsic_xyz_deg(rx_deg, ry_deg, rz_deg);
        Self::from_location_raw(Location::from_pos_quat(Vector::default(), q))
    }

    /// Construct a [`Rotation`] about the global origin from generalized Euler
    /// angles `euler_deg` (in degrees) using `ordering` (all 24 [`Intrinsic`] /
    /// [`Extrinsic`] sequences).
    ///
    /// Mirrors upstream `Rotation(euler_angles, ordering)`.
    #[inline]
    pub fn from_euler_order(
        euler_deg: impl VectorLike,
        ordering: impl Into<RotationOrder>,
    ) -> Self {
        Self::from_location_raw(Location::from_position_and_orientation(
            Vector::default(),
            euler_deg,
            ordering,
        ))
    }

    /// Construct a [`Rotation`] about `axis` by `angle_deg` degrees.
    ///
    /// When `axis.position` is off-origin, this includes the pivot translation
    /// `p0 - R * p0`, matching OCCT `gp_Trsf::SetRotation(gp_Ax1, angle)` and
    /// upstream `Rotation(axis, angle)`.
    pub fn from_axis_angle(axis: Axis, angle_deg: f64) -> Self {
        if angle_deg == 0.0 {
            return Self::default();
        }
        let Some(unit_dir) = Unit::try_new(axis.direction.to_na_vec3(), TOLERANCE) else {
            return Self::default();
        };
        let q = UnitQuaternion::from_axis_angle(&unit_dir, angle_deg.to_radians());
        let p0 = axis.position.to_na_vec3();
        let trans = p0 - q * p0;
        Self::from_location_raw(Location::from_pos_quat(
            Vector {
                x: clean_zero(trans.x),
                y: clean_zero(trans.y),
                z: clean_zero(trans.z),
            },
            q,
        ))
    }

    /// Wrap an existing [`Location`] as a [`Rotation`], canonicalizing its
    /// quaternion sign while preserving any off-origin pivot translation.
    #[inline]
    pub fn from_location(loc: Location) -> Self {
        Self::from_location_raw(Location::from_pos_quat(loc.position, loc.rotation))
    }
}

impl Deref for Rotation {
    type Target = Location;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl From<Rotation> for Location {
    #[inline]
    fn from(rot: Rotation) -> Self {
        rot.inner
    }
}

impl From<&Rotation> for Location {
    #[inline]
    fn from(rot: &Rotation) -> Self {
        rot.inner
    }
}

impl fmt::Display for Rotation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        format_named_location("Rotation", &self.inner, f)
    }
}

// ---------------------------------------------------------------------------
// Pos
// ---------------------------------------------------------------------------

impl Pos {
    /// Construct a pure-translation [`Pos`] from Cartesian coordinates `(x, y, z)`.
    ///
    /// Mirrors upstream `Pos(X, Y, Z)`.
    #[inline]
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Self::from_vector_raw(Vector { x, y, z })
    }

    /// Construct a pure-translation [`Pos`] from any [`VectorLike`] value.
    ///
    /// Mirrors upstream `Pos(v)`.
    #[inline]
    pub fn from_vector(v: impl VectorLike) -> Self {
        Self::from_vector_raw(v.to_vector())
    }
}

impl Deref for Pos {
    type Target = Location;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl From<Pos> for Location {
    #[inline]
    fn from(pos: Pos) -> Self {
        pos.inner
    }
}

impl From<&Pos> for Location {
    #[inline]
    fn from(pos: &Pos) -> Self {
        pos.inner
    }
}

impl fmt::Display for Pos {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        format_named_location("Pos", &self.inner, f)
    }
}

// ---------------------------------------------------------------------------
// Multiplication (`Mul`) operators owned by `location.rs`
// ---------------------------------------------------------------------------

macro_rules! impl_rigid_mul_rigid {
    ($lhs:ty, $rhs:ty, $to_lhs:expr, $to_rhs:expr) => {
        impl Mul<$rhs> for $lhs {
            type Output = Location;

            #[inline]
            fn mul(self, rhs: $rhs) -> Self::Output {
                mul_location_location($to_lhs(self), $to_rhs(rhs))
            }
        }

        impl Mul<&$rhs> for $lhs {
            type Output = Location;

            #[inline]
            fn mul(self, rhs: &$rhs) -> Self::Output {
                mul_location_location($to_lhs(self), $to_rhs(*rhs))
            }
        }

        impl Mul<$rhs> for &$lhs {
            type Output = Location;

            #[inline]
            fn mul(self, rhs: $rhs) -> Self::Output {
                mul_location_location($to_lhs(*self), $to_rhs(rhs))
            }
        }

        impl Mul<&$rhs> for &$lhs {
            type Output = Location;

            #[inline]
            fn mul(self, rhs: &$rhs) -> Self::Output {
                mul_location_location($to_lhs(*self), $to_rhs(*rhs))
            }
        }
    };
}

macro_rules! impl_rigid_mul_plane_and_vec {
    ($lhs:ty, $to_lhs:expr) => {
        impl Mul<Plane> for $lhs {
            type Output = Plane;

            #[inline]
            fn mul(self, rhs: Plane) -> Self::Output {
                mul_location_plane($to_lhs(self), rhs)
            }
        }

        impl Mul<&Plane> for $lhs {
            type Output = Plane;

            #[inline]
            fn mul(self, rhs: &Plane) -> Self::Output {
                mul_location_plane($to_lhs(self), *rhs)
            }
        }

        impl Mul<Plane> for &$lhs {
            type Output = Plane;

            #[inline]
            fn mul(self, rhs: Plane) -> Self::Output {
                mul_location_plane($to_lhs(*self), rhs)
            }
        }

        impl Mul<&Plane> for &$lhs {
            type Output = Plane;

            #[inline]
            fn mul(self, rhs: &Plane) -> Self::Output {
                mul_location_plane($to_lhs(*self), *rhs)
            }
        }

        impl Mul<Vector> for $lhs {
            type Output = Vector;

            #[inline]
            fn mul(self, rhs: Vector) -> Self::Output {
                mul_location_vector($to_lhs(self), rhs)
            }
        }

        impl Mul<&Vector> for $lhs {
            type Output = Vector;

            #[inline]
            fn mul(self, rhs: &Vector) -> Self::Output {
                mul_location_vector($to_lhs(self), *rhs)
            }
        }

        impl Mul<Vector> for &$lhs {
            type Output = Vector;

            #[inline]
            fn mul(self, rhs: Vector) -> Self::Output {
                mul_location_vector($to_lhs(*self), rhs)
            }
        }

        impl Mul<&Vector> for &$lhs {
            type Output = Vector;

            #[inline]
            fn mul(self, rhs: &Vector) -> Self::Output {
                mul_location_vector($to_lhs(*self), *rhs)
            }
        }
    };
}

// Location * {Location, Rotation, Pos, Plane, Vector}
impl_rigid_mul_rigid!(Location, Location, |l: Location| l, |r: Location| r);
impl_rigid_mul_rigid!(Location, Rotation, |l: Location| l, |r: Rotation| r.inner);
impl_rigid_mul_rigid!(Location, Pos, |l: Location| l, |r: Pos| r.inner);
impl_rigid_mul_plane_and_vec!(Location, |l: Location| l);

// Rotation * {Location, Rotation, Pos, Plane, Vector}
impl_rigid_mul_rigid!(Rotation, Location, |l: Rotation| l.inner, |r: Location| r);
impl_rigid_mul_rigid!(Rotation, Rotation, |l: Rotation| l.inner, |r: Rotation| r
    .inner);
impl_rigid_mul_rigid!(Rotation, Pos, |l: Rotation| l.inner, |r: Pos| r.inner);
impl_rigid_mul_plane_and_vec!(Rotation, |l: Rotation| l.inner);

// Pos * {Location, Pos, Rotation, Plane, Vector}
impl_rigid_mul_rigid!(Pos, Location, |l: Pos| l.inner, |r: Location| r);
impl_rigid_mul_rigid!(Pos, Pos, |l: Pos| l.inner, |r: Pos| r.inner);
impl_rigid_mul_rigid!(Pos, Rotation, |l: Pos| l.inner, |r: Rotation| r.inner);
impl_rigid_mul_plane_and_vec!(Pos, |l: Pos| l.inner);

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::geometry::{LocationLike, Rot};

    const ALL_INTRINSIC: [Intrinsic; 12] = [
        Intrinsic::XYZ,
        Intrinsic::XZY,
        Intrinsic::YZX,
        Intrinsic::YXZ,
        Intrinsic::ZXY,
        Intrinsic::ZYX,
        Intrinsic::XYX,
        Intrinsic::XZX,
        Intrinsic::YZY,
        Intrinsic::YXY,
        Intrinsic::ZXZ,
        Intrinsic::ZYZ,
    ];

    const ALL_EXTRINSIC: [Extrinsic; 12] = [
        Extrinsic::XYZ,
        Extrinsic::XZY,
        Extrinsic::YZX,
        Extrinsic::YXZ,
        Extrinsic::ZXY,
        Extrinsic::ZYX,
        Extrinsic::XYX,
        Extrinsic::XZX,
        Extrinsic::YZY,
        Extrinsic::YXY,
        Extrinsic::ZXZ,
        Extrinsic::ZYZ,
    ];

    fn assert_vec_close(actual: Vector, expected: (f64, f64, f64), tol: f64) {
        assert!(
            (actual.x - expected.0).abs() <= tol
                && (actual.y - expected.1).abs() <= tol
                && (actual.z - expected.2).abs() <= tol,
            "expected {:?}, got {:?} (tol={tol})",
            expected,
            actual
        );
    }

    fn is_proper_euler(order: RotationOrder) -> bool {
        match order {
            RotationOrder::Intrinsic(i) => {
                let [a1, _, a3] = intrinsic_axes(i);
                a1 == a3
            }
            RotationOrder::Extrinsic(e) => {
                let [a1, _, a3] = extrinsic_axes(e);
                a1 == a3
            }
        }
    }

    #[test]
    fn identity_and_basic_constructors() {
        let id = Location::identity();
        assert_eq!(id, Location::default());
        assert_vec_close(id.position, (0.0, 0.0, 0.0), 1e-12);
        assert_vec_close(id.orientation(), (0.0, 0.0, 0.0), 1e-12);

        let loc_pos = Location::from_position((1.0, 2.0, 3.0));
        assert_vec_close(loc_pos.position, (1.0, 2.0, 3.0), 1e-12);
        assert_vec_close(loc_pos.orientation(), (0.0, 0.0, 0.0), 1e-12);
        assert_eq!(loc_pos.center(), loc_pos.position);

        let loc_ang = Location::from_position_and_angle((1.0, 2.0), 34.0);
        assert_vec_close(loc_ang.position, (1.0, 2.0, 0.0), 1e-12);
        assert_vec_close(loc_ang.orientation(), (0.0, 0.0, 34.0), 1e-9);

        let loc_dir =
            Location::from_position_direction_angle((0.0, 0.0, 1.0), (0.0, 0.0, 2.0), 45.0)
                .unwrap();
        assert_vec_close(loc_dir.position, (0.0, 0.0, 1.0), 1e-12);
        assert_vec_close(loc_dir.orientation(), (0.0, 0.0, 45.0), 1e-9);

        assert!(
            Location::from_position_direction_angle((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 45.0)
                .is_err()
        );
    }

    #[test]
    fn all_24_euler_order_roundtrips_and_gimbal_locks() {
        let mut all_orders = Vec::with_capacity(24);
        for intr in ALL_INTRINSIC {
            all_orders.push(RotationOrder::from(intr));
        }
        for extr in ALL_EXTRINSIC {
            all_orders.push(RotationOrder::from(extr));
        }
        assert_eq!(all_orders.len(), 24);

        for &order in &all_orders {
            // 1. Exact principal-domain angle roundtrip (unique Euler solution)
            let samples = if is_proper_euler(order) {
                [(25.0, 65.0, -50.0), (-115.0, 125.0, 135.0)]
            } else {
                [(25.0, -35.0, 50.0), (-115.0, 35.0, -135.0)]
            };

            for sample in samples {
                let loc = Location::from_position_and_orientation((3.0, -4.0, 5.0), sample, order);
                let extracted = loc.orientation_with_order(order);
                assert_vec_close(extracted, sample, 1e-9);

                let rebuilt =
                    Location::from_position_and_orientation(loc.position, extracted, order);
                assert!(
                    loc.approx_eq(&rebuilt, 1e-11),
                    "order {order:?} failed principal roundtrip for {sample:?}"
                );
            }

            // 2. Gimbal-lock roundtrip: extracted angles must reconstruct the identical rotation
            let lock_betas = if is_proper_euler(order) {
                [0.0, 180.0]
            } else {
                [90.0, -90.0]
            };
            for beta in lock_betas {
                let lock_angles = (37.0, beta, -62.0);
                let loc_lock =
                    Location::from_position_and_orientation((1.0, 2.0, 3.0), lock_angles, order);
                let extracted_lock = loc_lock.orientation_with_order(order);
                let rebuilt_lock = Location::from_position_and_orientation(
                    loc_lock.position,
                    extracted_lock,
                    order,
                );
                assert!(
                    loc_lock.approx_eq(&rebuilt_lock, 1e-10),
                    "order {order:?} failed gimbal-lock roundtrip at beta={beta}"
                );
            }
        }

        // Upstream cross-order parity tests from test_location.py & test_rotation.py
        let loc_extr_xyz = Location::from_position_and_orientation(
            (10.0, 20.0, 30.0),
            (90.0, 0.0, 90.0),
            Extrinsic::XYZ,
        );
        assert_vec_close(loc_extr_xyz.orientation(), (0.0, 90.0, 90.0), 1e-9);

        let loc_extr_zyx = Location::from_position_and_orientation(
            (10.0, 20.0, 30.0),
            (30.0, 20.0, 10.0),
            Extrinsic::ZYX,
        );
        assert_vec_close(loc_extr_zyx.orientation(), (10.0, 20.0, 30.0), 1e-9);

        // Intrinsic(A1, A2, A3) with (a, b, c) == Extrinsic(A3, A2, A1) with (c, b, a)
        let loc_i = Location::from_position_and_orientation(
            (0.0, 0.0, 0.0),
            (17.0, -41.0, 73.0),
            Intrinsic::YZX,
        );
        let loc_e = Location::from_position_and_orientation(
            (0.0, 0.0, 0.0),
            (73.0, -41.0, 17.0),
            Extrinsic::XZY,
        );
        assert!(loc_i.approx_eq(&loc_e, 1e-12));
    }

    #[test]
    fn occt_euler_and_trsf4x4_parity() {
        let loc = Location::from_position_and_orientation(
            (4.5, -2.25, 9.0),
            (-115.0, 35.0, -135.0),
            Intrinsic::XYZ,
        );
        let trsf = loc.to_trsf4x4();
        let occt_rot = b123d_occt_sys::gp::gp_trsf_from_euler_xyz(
            (-115.0_f64).to_radians(),
            35.0_f64.to_radians(),
            (-135.0_f64).to_radians(),
        )
        .unwrap();
        for r in 0..3 {
            for c in 0..3 {
                assert!((trsf.m[r * 4 + c] - occt_rot.m[r * 4 + c]).abs() < 1e-12);
            }
        }

        let roundtripped = Location::from_trsf4x4(trsf).unwrap();
        assert!(loc.approx_eq(&roundtripped, 1e-12));

        // Verify gimbal-lock extraction at ry = ±90° matches OCCT gp_trsf_to_euler_xyz verbatim
        for ry_lock in [90.0, -90.0] {
            let lock_loc = Location::from_position_and_orientation(
                (0.0, 0.0, 0.0),
                (37.0, ry_lock, -62.0),
                Intrinsic::XYZ,
            );
            let occt_euler =
                b123d_occt_sys::gp::gp_trsf_to_euler_xyz(&lock_loc.to_trsf4x4()).unwrap();
            assert_vec_close(
                lock_loc.orientation(),
                (
                    occt_euler.rx.to_degrees(),
                    occt_euler.ry.to_degrees(),
                    occt_euler.rz.to_degrees(),
                ),
                1e-9,
            );
        }

        // Reject scale != 1, reflection (det = -1), and non-affine bottom row
        let scale_trsf = b123d_occt_sys::gp::gp_trsf_from_scale(0.0, 0.0, 0.0, 2.0).unwrap();
        assert!(Location::from_trsf4x4(scale_trsf).is_err());

        let mirror_trsf =
            b123d_occt_sys::gp::gp_trsf_from_mirror_plane([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
                .unwrap();
        assert!(Location::from_trsf4x4(mirror_trsf).is_err());

        let mut bad_row = Trsf4x4::identity();
        bad_row.m[15] = 2.0;
        assert!(Location::from_trsf4x4(bad_row).is_err());
    }

    #[test]
    fn quaternion_double_cover_approx_eq_and_geom_key() {
        let loc_pos = Location::from_position_and_orientation(
            (1.0, -2.0, 3.0),
            (25.0, -40.0, 75.0),
            Intrinsic::XYZ,
        );
        let neg_quat = UnitQuaternion::new_unchecked(-loc_pos.rotation.into_inner());
        let loc_neg_unnormalized_sign = Location {
            position: loc_pos.position,
            rotation: neg_quat,
        };

        assert_eq!(loc_pos, loc_neg_unnormalized_sign);
        assert!(loc_pos.approx_eq(&loc_neg_unnormalized_sign, 0.0));
        assert!(loc_pos.approx_eq(&loc_neg_unnormalized_sign, TOLERANCE));
        assert_eq!(loc_pos.geom_key(), loc_neg_unnormalized_sign.geom_key());

        // Near canonicalization sign boundary (qi slightly above/below TOLERANCE with opposite sign)
        let q_a = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 90.0_f64.to_radians())
            * UnitQuaternion::from_axis_angle(&Vector3::x_axis(), 1e-7);
        let q_b = UnitQuaternion::new_unchecked(-(q_a.into_inner()));
        let la = Location {
            position: Vector::default(),
            rotation: q_a,
        };
        let lb = Location {
            position: Vector::default(),
            rotation: q_b,
        };
        assert!(la.approx_eq(&lb, 1e-6));

        let mut keys = HashSet::new();
        keys.insert(loc_pos.geom_key());
        keys.insert(loc_neg_unnormalized_sign.geom_key());
        assert_eq!(keys.len(), 1);
    }

    #[test]
    fn plane_axes_setters_neg_mirror_inverse_and_pow() {
        // Plane.XZ = origin (0,0,0), x=(1,0,0), y=(0,0,1), z=(0,-1,0)
        let plane_xz = Plane::from_raw_unchecked(
            Vector::default(),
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
        let mut loc_xz = Location::from_plane(plane_xz);
        assert_vec_close(loc_xz.orientation(), (90.0, 0.0, 0.0), 1e-9);
        assert_vec_close(loc_xz.inverse().orientation(), (-90.0, 0.0, 0.0), 1e-9);
        assert_vec_close(
            loc_xz.x_axis().direction,
            (plane_xz.x_dir.x, plane_xz.x_dir.y, plane_xz.x_dir.z),
            1e-15,
        );
        assert_vec_close(
            loc_xz.y_axis().direction,
            (plane_xz.y_dir.x, plane_xz.y_dir.y, plane_xz.y_dir.z),
            1e-15,
        );
        assert_vec_close(
            loc_xz.z_axis().direction,
            (plane_xz.z_dir.x, plane_xz.z_dir.y, plane_xz.z_dir.z),
            1e-15,
        );

        // Plane offset in plane's local frame: local (2, 3, 4) on Plane.XZ -> world (2, -4, 3)
        let loc_off = Location::from_plane_offset(plane_xz, (2.0, 3.0, 4.0));
        assert_vec_close(loc_off.position, (2.0, -4.0, 3.0), 1e-12);
        assert_vec_close(loc_off.orientation(), (90.0, 0.0, 0.0), 1e-9);

        // Setters
        loc_xz.set_position((1.0, 2.0, 3.0));
        assert_vec_close(loc_xz.position, (1.0, 2.0, 3.0), 1e-12);
        assert_vec_close(loc_xz.orientation(), (90.0, 0.0, 0.0), 1e-9);
        loc_xz.set_orientation((-90.0, 0.0, 0.0));
        assert_vec_close(loc_xz.position, (1.0, 2.0, 3.0), 1e-12);
        assert_vec_close(loc_xz.orientation(), (-90.0, 0.0, 0.0), 1e-9);

        // Negation: matches upstream test_location.py::test_neg
        let loc_neg_src = Location::from_position_and_orientation(
            (1.0, 2.0, 3.0),
            (0.0, 35.0, 127.0),
            Intrinsic::XYZ,
        );
        let n_loc = -loc_neg_src;
        assert_vec_close(n_loc.position, (1.0, 2.0, 3.0), 1e-12);
        assert!(
            (n_loc.orientation().x.abs() - 180.0).abs() < 1e-9,
            "expected ±180 deg, got {}",
            n_loc.orientation().x
        );
        assert!((n_loc.orientation().y - (-35.0)).abs() < 1e-9);
        assert!((n_loc.orientation().z - (-127.0)).abs() < 1e-9);

        // Mirror: matches upstream test_location.py::test_mirror_location across Plane.YZ
        let plane_yz = Plane::from_raw_unchecked(
            Vector::default(),
            Vector {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
            Vector {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            },
            Vector {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
        );
        let loc_to_mirror = Location::from_position_and_orientation(
            (10.0, 0.0, 5.0),
            (30.0, 45.0, 60.0),
            Intrinsic::XYZ,
        );
        let mirrored = loc_to_mirror.mirror(plane_yz);
        assert_vec_close(mirrored.position, (-10.0, 0.0, 5.0), 1e-12);
        let mp = mirrored.to_plane_raw();
        let handedness = vec_dot(cross_raw(mp.x_dir, mp.y_dir), mp.z_dir);
        assert!((handedness - 1.0).abs() < 1e-12);
        // Mirroring twice returns the original Location
        assert!(mirrored.mirror(plane_yz).approx_eq(&loc_to_mirror, 1e-12));

        // Pow: positive, zero, negative, and screw-motion powers
        let step = Location::from_position_and_orientation(
            (1.0, 2.0, 0.5),
            (10.0, -15.0, 25.0),
            Intrinsic::XYZ,
        );
        assert!(step.pow(0).approx_eq(&Location::identity(), 1e-12));
        assert!(step.pow(1).approx_eq(&step, 1e-12));
        assert!(step.pow(-1).approx_eq(&step.inverse(), 1e-12));
        assert!(step.pow(2).approx_eq(&(step * step), 1e-12));
        let manual_5 = step * step * step * step * step;
        assert!(step.pow(5).approx_eq(&manual_5, 1e-11));
        assert!(step.pow(-5).approx_eq(&manual_5.inverse(), 1e-11));
        assert!((step.pow(7) * step.pow(-7)).approx_eq(&Location::identity(), 1e-11));
    }

    #[test]
    fn rotation_pos_deref_mul_and_off_origin_axis_angle() {
        let pos = Pos::new(1.0, 2.0, -1.0);
        let rot = Rot::from_euler(0.0, 0.0, 45.0);
        assert_eq!(Pos::from_vector((1.0, 2.0, -1.0)), pos);
        assert_eq!(pos.to_location(), Location::from(pos));
        assert_eq!(rot.to_location(), Location::from(rot));
        assert_vec_close(rot.orientation(), (0.0, 0.0, 45.0), 1e-13);

        // Pos * Rot == Location(pos, rot)
        let composed = pos * rot;
        assert_vec_close(composed.position, (1.0, 2.0, -1.0), 1e-12);
        assert_vec_close(composed.orientation(), (0.0, 0.0, 45.0), 1e-9);

        // Location * Plane matches upstream test_plane.py::test_plane_mul_location
        let p = Plane::from_raw_unchecked(
            Vector {
                x: 1.0,
                y: 2.0,
                z: 3.0,
            },
            Vector {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            Vector {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
            Vector {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            },
        );
        let p2 = composed * p;
        let s2 = std::f64::consts::FRAC_1_SQRT_2;
        assert_vec_close(p2.origin, (2.0, 4.0, 2.0), 1e-12);
        assert_vec_close(p2.x_dir, (s2, s2, 0.0), 1e-12);
        assert_vec_close(p2.y_dir, (-s2, s2, 0.0), 1e-12);
        assert_vec_close(p2.z_dir, (0.0, 0.0, 1.0), 1e-12);

        // Location / Pos / Rot * Vector
        assert_vec_close(
            pos * Vector {
                x: 4.0,
                y: 5.0,
                z: 6.0,
            },
            (5.0, 7.0, 5.0),
            1e-12,
        );
        assert_vec_close(
            Rot::from_euler(0.0, 0.0, 90.0)
                * Vector {
                    x: 1.0,
                    y: 0.0,
                    z: 0.0,
                },
            (0.0, 1.0, 0.0),
            1e-12,
        );

        // Off-origin axis-angle Rotation matches OCCT gp_trsf_from_axis_angle
        let off_axis = Axis::from_raw_unchecked(
            Vector {
                x: 2.0,
                y: -3.0,
                z: 1.0,
            },
            Vector {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            },
        );
        let off_rot = Rotation::from_axis_angle(off_axis, 90.0);
        let occt_off = b123d_occt_sys::gp::gp_trsf_from_axis_angle(
            2.0,
            -3.0,
            1.0,
            0.0,
            0.0,
            1.0,
            90.0_f64.to_radians(),
        )
        .unwrap();
        let loc_occt_off = Location::from_trsf4x4(occt_off).unwrap();
        assert!(off_rot.approx_eq(&loc_occt_off, 1e-12));
        assert_eq!(Rotation::from_location(*off_rot), off_rot);
        // Any point on the rotation axis stays fixed
        let axis_pt = Vector {
            x: 2.0,
            y: -3.0,
            z: 99.0,
        };
        assert_vec_close(off_rot * axis_pt, (2.0, -3.0, 99.0), 1e-12);
    }

    #[test]
    fn intersections_and_display() {
        let diag = 1.0 / 3.0_f64.sqrt();
        let axis = Axis::from_raw_unchecked(
            Vector {
                x: 0.5,
                y: 0.5,
                z: 0.5,
            },
            Vector {
                x: diag,
                y: diag,
                z: diag,
            },
        );
        let plane_on_axis = Plane::from_raw_unchecked(
            Vector {
                x: 1.0,
                y: 1.0,
                z: 1.0,
            },
            super::super::types::default_x_dir_for_normal(axis.direction),
            cross_raw(
                axis.direction,
                super::super::types::default_x_dir_for_normal(axis.direction),
            ),
            axis.direction,
        );
        let loc_aligned = Location::from_plane(plane_on_axis);
        assert_eq!(
            loc_aligned.intersect_axis(axis),
            Some(GeomIntersection::Location(loc_aligned))
        );
        assert_eq!(
            loc_aligned.intersect_plane(plane_on_axis),
            Some(GeomIntersection::Location(loc_aligned))
        );

        let loc_unaligned = Location::from_position((1.0, 1.0, 1.0));
        assert_eq!(
            loc_unaligned.intersect_axis(axis),
            Some(GeomIntersection::Point(loc_unaligned.position))
        );
        assert_eq!(
            loc_unaligned.intersect_plane(plane_on_axis),
            Some(GeomIntersection::Point(loc_unaligned.position))
        );

        let loc_off = Location::from_position((1.0, 2.0, 3.0));
        assert_eq!(loc_off.intersect_axis(axis), None);
        assert_eq!(loc_off.intersect_plane(plane_on_axis), None);

        // Display strings match upstream __str__
        assert_eq!(
            Location::identity().to_string(),
            "Location: (position=(0, 0, 0), orientation=(0, 0, 0))"
        );
        let loc_disp = Location::from_position_and_orientation(
            (1.0, 2.0, 3.0),
            (33.0, 45.0, 67.0),
            Intrinsic::XYZ,
        );
        assert_eq!(
            loc_disp.to_string(),
            "Location: (position=(1, 2, 3), orientation=(33, 45, 67))"
        );
        assert_eq!(
            Rotation::from_euler(10.0, 20.0, 30.0).to_string(),
            "Rotation: (position=(0, 0, 0), orientation=(10, 20, 30))"
        );
        assert_eq!(
            Pos::new(1.0, 2.0, 3.0).to_string(),
            "Pos: (position=(1, 2, 3), orientation=(0, 0, 0))"
        );
    }
}
