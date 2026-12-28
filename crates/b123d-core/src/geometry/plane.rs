//! Right-handed 3D coordinate plane (`Plane`) behavior, coordinate transforms,
//! intersections, operators, and formatting.
//!
//! Ports `build123d.geometry.Plane` (`build123d/geometry.py`)
//! on top of the canonical [`Plane`] struct defined in [`super::types`].

use std::borrow::Borrow;
use std::fmt;
use std::ops::{Mul, Neg};

use b123d_occt_sys::gp::Ax3Data;
use b123d_occt_sys::Pnt3;
use nalgebra::{Matrix4, Point3, UnitQuaternion, Vector3};

use crate::constants::{GEOM_KEY_DIGITS, TOLERANCE, TOL_DIGITS};
use crate::enums::{Extrinsic, Intrinsic};
use crate::{B123dError, Result};

use super::types::{
    canonicalize_quaternion, cross_raw, default_x_dir_for_normal, rounded_key_i64, rounded_value,
    Axis, BoundBox, GeomIntersection, Location, Matrix, Plane, RotationOrder, Vector,
};
use super::{AxisLike, LocationLike, VectorLike};

// ---------------------------------------------------------------------------
// Private vector & quaternion arithmetic helpers (standalone over `types.rs`)
// ---------------------------------------------------------------------------

#[inline]
const fn vec3(x: f64, y: f64, z: f64) -> Vector {
    Vector { x, y, z }
}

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

#[inline]
fn is_finite_vec(v: Vector) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

#[inline]
fn ensure_finite_vec(v: Vector, label: &str) -> Result<Vector> {
    if !is_finite_vec(v) {
        return Err(B123dError::invalid_geometry(format!(
            "{label} must have finite coordinates"
        )));
    }
    Ok(clean_vec_zeros(v))
}

#[inline]
fn dot_vec(a: Vector, b: Vector) -> f64 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

#[inline]
fn sub_vec(a: Vector, b: Vector) -> Vector {
    Vector {
        x: a.x - b.x,
        y: a.y - b.y,
        z: a.z - b.z,
    }
}

#[inline]
fn add_vec(a: Vector, b: Vector) -> Vector {
    Vector {
        x: a.x + b.x,
        y: a.y + b.y,
        z: a.z + b.z,
    }
}

#[inline]
fn scale_vec(v: Vector, s: f64) -> Vector {
    Vector {
        x: v.x * s,
        y: v.y * s,
        z: v.z * s,
    }
}

#[inline]
fn neg_vec(v: Vector) -> Vector {
    clean_vec_zeros(Vector {
        x: -v.x,
        y: -v.y,
        z: -v.z,
    })
}

#[inline]
fn len_vec(v: Vector) -> f64 {
    dot_vec(v, v).sqrt()
}

#[inline]
fn normalize_checked(v: Vector, err_msg: &str) -> Result<Vector> {
    if !is_finite_vec(v) {
        return Err(B123dError::invalid_geometry(format!(
            "{err_msg} (non-finite components)"
        )));
    }
    let len = len_vec(v);
    if !len.is_finite() || len <= TOLERANCE {
        return Err(B123dError::invalid_geometry(err_msg));
    }
    Ok(clean_vec_zeros(Vector {
        x: v.x / len,
        y: v.y / len,
        z: v.z / len,
    }))
}

#[inline]
fn vec_key(v: Vector) -> [i64; 3] {
    [
        rounded_key_i64(v.x, GEOM_KEY_DIGITS),
        rounded_key_i64(v.y, GEOM_KEY_DIGITS),
        rounded_key_i64(v.z, GEOM_KEY_DIGITS),
    ]
}

#[inline]
fn vec_approx_eq(a: Vector, b: Vector, tolerance: f64) -> bool {
    tolerance >= 0.0
        && (a.x - b.x).abs() <= tolerance
        && (a.y - b.y).abs() <= tolerance
        && (a.z - b.z).abs() <= tolerance
}

#[derive(Copy, Clone)]
enum CardinalAxis {
    X,
    Y,
    Z,
}

#[inline]
fn axis_rotation_deg(axis: CardinalAxis, angle_deg: f64) -> UnitQuaternion<f64> {
    let rad = angle_deg.to_radians();
    match axis {
        CardinalAxis::X => UnitQuaternion::from_axis_angle(&Vector3::x_axis(), rad),
        CardinalAxis::Y => UnitQuaternion::from_axis_angle(&Vector3::y_axis(), rad),
        CardinalAxis::Z => UnitQuaternion::from_axis_angle(&Vector3::z_axis(), rad),
    }
}

/// Build a canonicalized unit quaternion for any of OCCT's 24 generalized
/// Euler sequences (`gp_EulerSequence`), where `(a1, a2, a3)` are angles in
/// degrees corresponding in order to the three letters of the sequence name
/// (matching `gp_Quaternion::SetEulerAngles(theOrder, alpha, beta, gamma)`).
fn quat_from_euler_order_deg(
    a1: f64,
    a2: f64,
    a3: f64,
    order: RotationOrder,
) -> UnitQuaternion<f64> {
    use CardinalAxis::{X, Y, Z};
    let q = match order {
        RotationOrder::Intrinsic(seq) => {
            let (ax1, ax2, ax3) = match seq {
                Intrinsic::XYZ => (X, Y, Z),
                Intrinsic::XZY => (X, Z, Y),
                Intrinsic::YZX => (Y, Z, X),
                Intrinsic::YXZ => (Y, X, Z),
                Intrinsic::ZXY => (Z, X, Y),
                Intrinsic::ZYX => (Z, Y, X),
                Intrinsic::XYX => (X, Y, X),
                Intrinsic::XZX => (X, Z, X),
                Intrinsic::YZY => (Y, Z, Y),
                Intrinsic::YXY => (Y, X, Y),
                Intrinsic::ZXZ => (Z, X, Z),
                Intrinsic::ZYZ => (Z, Y, Z),
            };
            axis_rotation_deg(ax1, a1) * axis_rotation_deg(ax2, a2) * axis_rotation_deg(ax3, a3)
        }
        RotationOrder::Extrinsic(seq) => {
            let (ax1, ax2, ax3) = match seq {
                Extrinsic::XYZ => (X, Y, Z),
                Extrinsic::XZY => (X, Z, Y),
                Extrinsic::YZX => (Y, Z, X),
                Extrinsic::YXZ => (Y, X, Z),
                Extrinsic::ZXY => (Z, X, Y),
                Extrinsic::ZYX => (Z, Y, X),
                Extrinsic::XYX => (X, Y, X),
                Extrinsic::XZX => (X, Z, X),
                Extrinsic::YZY => (Y, Z, Y),
                Extrinsic::YXY => (Y, X, Y),
                Extrinsic::ZXZ => (Z, X, Z),
                Extrinsic::ZYZ => (Z, Y, Z),
            };
            axis_rotation_deg(ax3, a3) * axis_rotation_deg(ax2, a2) * axis_rotation_deg(ax1, a1)
        }
    };
    canonicalize_quaternion(q)
}

/// Transform an axis-aligned [`BoundBox`] as a whole by an affine 4×4 [`Matrix`],
/// matching OCCT `Bnd_Box::Transformed(gp_Trsf)`.
fn transform_bbox_affine(bbox: &BoundBox, mat: &Matrix) -> BoundBox {
    if bbox.is_void {
        return BoundBox::default();
    }
    let m = &mat.data;
    let mins = [bbox.xmin, bbox.ymin, bbox.zmin];
    let maxs = [bbox.xmax, bbox.ymax, bbox.zmax];

    let mut out_min = [m[(0, 3)], m[(1, 3)], m[(2, 3)]];
    let mut out_max = [m[(0, 3)], m[(1, 3)], m[(2, 3)]];

    for i in 0..3 {
        for j in 0..3 {
            let a = m[(i, j)] * mins[j];
            let b = m[(i, j)] * maxs[j];
            if a < b {
                out_min[i] += a;
                out_max[i] += b;
            } else {
                out_min[i] += b;
                out_max[i] += a;
            }
        }
    }

    BoundBox {
        xmin: normalize_neg_zero(out_min[0]),
        ymin: normalize_neg_zero(out_min[1]),
        zmin: normalize_neg_zero(out_min[2]),
        xmax: normalize_neg_zero(out_max[0]),
        ymax: normalize_neg_zero(out_max[1]),
        zmax: normalize_neg_zero(out_max[2]),
        is_void: false,
    }
}

/// Format a float matching upstream `Vector.__format__` with `.{TOL_DIGITS}g`
/// (`trim_float(x, TOL_DIGITS)` followed by Python `.6g` general formatting).
fn fmt_trimmed_g(value: f64) -> String {
    if !value.is_finite() {
        return value.to_string();
    }
    if value.abs() <= TOLERANCE {
        return "0".to_owned();
    }
    let x = rounded_value(value, TOL_DIGITS);
    if x == 0.0 {
        return "0".to_owned();
    }

    let sig = TOL_DIGITS as i32;
    let exp = x.abs().log10().floor() as i32;
    if (-4..sig).contains(&exp) {
        let frac = (sig - 1 - exp).max(0) as usize;
        let mut s = format!("{x:.frac$}");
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
        let sign = if x < 0.0 { "-" } else { "" };
        let scaled = x.abs() / 10_f64.powi(exp);
        let frac = (sig - 1).max(0) as usize;
        let mut mantissa = format!("{scaled:.frac$}");
        if mantissa.contains('.') {
            while mantissa.ends_with('0') {
                mantissa.pop();
            }
            if mantissa.ends_with('.') {
                mantissa.pop();
            }
        }
        let exp_sign = if exp >= 0 { '+' } else { '-' };
        let exp_abs = exp.unsigned_abs();
        format!("{sign}{mantissa}e{exp_sign}{exp_abs:02}")
    }
}

fn fmt_vec_tuple_g(v: Vector) -> String {
    format!(
        "({}, {}, {})",
        fmt_trimmed_g(v.x),
        fmt_trimmed_g(v.y),
        fmt_trimmed_g(v.z)
    )
}

// ---------------------------------------------------------------------------
// `PlaneOriginLocator` for `Plane::shift_origin`
// ---------------------------------------------------------------------------

/// Locator accepted by [`Plane::shift_origin`], mirroring upstream
/// `Plane.shift_origin(locator: Axis | tuple[float, float] | VectorLike | Vertex)`.
///
/// - **2D coordinates** (`(f64, f64)` and `[f64; 2]`): interpreted as local
///   `(x, y)` coordinates on the plane relative to its current origin.
/// - **3D global points** ([`Vector`], `(f64, f64, f64)`, `[f64; 3]`,
///   `nalgebra::Vector3<f64>`, `nalgebra::Point3<f64>`, `b123d_occt_sys::Pnt3`,
///   and downstream `Vertex`): must lie within the plane within [`TOLERANCE`].
/// - **Directed lines** ([`Axis`]): shifts the origin to the unique intersection
///   point of the axis with the plane (returning an error if parallel or
///   completely contained in the plane).
pub trait PlaneOriginLocator {
    /// Resolve the target global 3D origin point on `plane`.
    fn resolve_plane_origin(&self, plane: &Plane) -> Result<Vector>;
}

impl<T: PlaneOriginLocator + ?Sized> PlaneOriginLocator for &T {
    #[inline]
    fn resolve_plane_origin(&self, plane: &Plane) -> Result<Vector> {
        (*self).resolve_plane_origin(plane)
    }
}

impl PlaneOriginLocator for (f64, f64) {
    #[inline]
    fn resolve_plane_origin(&self, plane: &Plane) -> Result<Vector> {
        if !self.0.is_finite() || !self.1.is_finite() {
            return Err(B123dError::invalid_geometry(
                "local shift_origin coordinates must be finite",
            ));
        }
        Ok(plane.from_local_coords((self.0, self.1, 0.0)))
    }
}

impl PlaneOriginLocator for [f64; 2] {
    #[inline]
    fn resolve_plane_origin(&self, plane: &Plane) -> Result<Vector> {
        (self[0], self[1]).resolve_plane_origin(plane)
    }
}

fn resolve_global_point_on_plane(point: Vector, plane: &Plane) -> Result<Vector> {
    let pt = ensure_finite_vec(point, "shift_origin point")?;
    if !plane.contains_point(pt, TOLERANCE) {
        return Err(B123dError::invalid_geometry(format!(
            "point ({}, {}, {}) is not located within plane",
            pt.x, pt.y, pt.z
        )));
    }
    Ok(pt)
}

impl PlaneOriginLocator for Vector {
    #[inline]
    fn resolve_plane_origin(&self, plane: &Plane) -> Result<Vector> {
        resolve_global_point_on_plane(*self, plane)
    }
}

impl PlaneOriginLocator for (f64, f64, f64) {
    #[inline]
    fn resolve_plane_origin(&self, plane: &Plane) -> Result<Vector> {
        resolve_global_point_on_plane(self.to_vector(), plane)
    }
}

impl PlaneOriginLocator for [f64; 3] {
    #[inline]
    fn resolve_plane_origin(&self, plane: &Plane) -> Result<Vector> {
        resolve_global_point_on_plane(self.to_vector(), plane)
    }
}

impl PlaneOriginLocator for Vector3<f64> {
    #[inline]
    fn resolve_plane_origin(&self, plane: &Plane) -> Result<Vector> {
        resolve_global_point_on_plane(self.to_vector(), plane)
    }
}

impl PlaneOriginLocator for Point3<f64> {
    #[inline]
    fn resolve_plane_origin(&self, plane: &Plane) -> Result<Vector> {
        resolve_global_point_on_plane(self.to_vector(), plane)
    }
}

impl PlaneOriginLocator for Pnt3 {
    #[inline]
    fn resolve_plane_origin(&self, plane: &Plane) -> Result<Vector> {
        resolve_global_point_on_plane(self.to_vector(), plane)
    }
}

impl PlaneOriginLocator for Axis {
    #[inline]
    fn resolve_plane_origin(&self, plane: &Plane) -> Result<Vector> {
        match plane.intersect_axis(self) {
            Some(GeomIntersection::Point(pt)) => Ok(pt),
            _ => Err(B123dError::invalid_geometry(
                "axis does not intersect the plane at a single point",
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// `Plane` inherent implementation
// ---------------------------------------------------------------------------

impl Plane {
    /// Standard global XY plane (`x_dir = +X`, `y_dir = +Y`, `z_dir = +Z`).
    pub const XY: Self = Self::xy();
    /// Standard global YZ plane (`x_dir = +Y`, `y_dir = +Z`, `z_dir = +X`).
    pub const YZ: Self = Self::yz();
    /// Standard global ZX plane (`x_dir = +Z`, `y_dir = +X`, `z_dir = +Y`).
    pub const ZX: Self = Self::zx();
    /// Standard global XZ plane (`x_dir = +X`, `y_dir = +Z`, `z_dir = -Y`).
    pub const XZ: Self = Self::xz();
    /// Standard global YX plane (`x_dir = +Y`, `y_dir = +X`, `z_dir = -Z`).
    pub const YX: Self = Self::yx();
    /// Standard global ZY plane (`x_dir = +Z`, `y_dir = +Y`, `z_dir = -X`).
    pub const ZY: Self = Self::zy();
    /// Standard front view plane (`x_dir = +X`, `y_dir = +Z`, `z_dir = -Y`).
    pub const FRONT: Self = Self::front();
    /// Standard back view plane (`x_dir = -X`, `y_dir = +Z`, `z_dir = +Y`).
    pub const BACK: Self = Self::back();
    /// Standard left view plane (`x_dir = -Y`, `y_dir = +Z`, `z_dir = -X`).
    pub const LEFT: Self = Self::left();
    /// Standard right view plane (`x_dir = +Y`, `y_dir = +Z`, `z_dir = +X`).
    pub const RIGHT: Self = Self::right();
    /// Standard top view plane (`x_dir = +X`, `y_dir = +Y`, `z_dir = +Z`).
    pub const TOP: Self = Self::top();
    /// Standard bottom view plane (`x_dir = +X`, `y_dir = -Y`, `z_dir = -Z`).
    pub const BOTTOM: Self = Self::bottom();

    /// Return the XY plane (`origin = (0, 0, 0)`, `x_dir = +X`, `y_dir = +Y`, `z_dir = +Z`).
    #[inline]
    pub const fn xy() -> Self {
        Self::from_raw_unchecked(
            vec3(0.0, 0.0, 0.0),
            vec3(1.0, 0.0, 0.0),
            vec3(0.0, 1.0, 0.0),
            vec3(0.0, 0.0, 1.0),
        )
    }

    /// Return the YZ plane (`origin = (0, 0, 0)`, `x_dir = +Y`, `y_dir = +Z`, `z_dir = +X`).
    #[inline]
    pub const fn yz() -> Self {
        Self::from_raw_unchecked(
            vec3(0.0, 0.0, 0.0),
            vec3(0.0, 1.0, 0.0),
            vec3(0.0, 0.0, 1.0),
            vec3(1.0, 0.0, 0.0),
        )
    }

    /// Return the ZX plane (`origin = (0, 0, 0)`, `x_dir = +Z`, `y_dir = +X`, `z_dir = +Y`).
    #[inline]
    pub const fn zx() -> Self {
        Self::from_raw_unchecked(
            vec3(0.0, 0.0, 0.0),
            vec3(0.0, 0.0, 1.0),
            vec3(1.0, 0.0, 0.0),
            vec3(0.0, 1.0, 0.0),
        )
    }

    /// Return the XZ plane (`origin = (0, 0, 0)`, `x_dir = +X`, `y_dir = +Z`, `z_dir = -Y`).
    #[inline]
    pub const fn xz() -> Self {
        Self::from_raw_unchecked(
            vec3(0.0, 0.0, 0.0),
            vec3(1.0, 0.0, 0.0),
            vec3(0.0, 0.0, 1.0),
            vec3(0.0, -1.0, 0.0),
        )
    }

    /// Return the YX plane (`origin = (0, 0, 0)`, `x_dir = +Y`, `y_dir = +X`, `z_dir = -Z`).
    #[inline]
    pub const fn yx() -> Self {
        Self::from_raw_unchecked(
            vec3(0.0, 0.0, 0.0),
            vec3(0.0, 1.0, 0.0),
            vec3(1.0, 0.0, 0.0),
            vec3(0.0, 0.0, -1.0),
        )
    }

    /// Return the ZY plane (`origin = (0, 0, 0)`, `x_dir = +Z`, `y_dir = +Y`, `z_dir = -X`).
    #[inline]
    pub const fn zy() -> Self {
        Self::from_raw_unchecked(
            vec3(0.0, 0.0, 0.0),
            vec3(0.0, 0.0, 1.0),
            vec3(0.0, 1.0, 0.0),
            vec3(-1.0, 0.0, 0.0),
        )
    }

    /// Return the front plane (`origin = (0, 0, 0)`, `x_dir = +X`, `y_dir = +Z`, `z_dir = -Y`).
    #[inline]
    pub const fn front() -> Self {
        Self::xz()
    }

    /// Return the back plane (`origin = (0, 0, 0)`, `x_dir = -X`, `y_dir = +Z`, `z_dir = +Y`).
    #[inline]
    pub const fn back() -> Self {
        Self::from_raw_unchecked(
            vec3(0.0, 0.0, 0.0),
            vec3(-1.0, 0.0, 0.0),
            vec3(0.0, 0.0, 1.0),
            vec3(0.0, 1.0, 0.0),
        )
    }

    /// Return the left plane (`origin = (0, 0, 0)`, `x_dir = -Y`, `y_dir = +Z`, `z_dir = -X`).
    #[inline]
    pub const fn left() -> Self {
        Self::from_raw_unchecked(
            vec3(0.0, 0.0, 0.0),
            vec3(0.0, -1.0, 0.0),
            vec3(0.0, 0.0, 1.0),
            vec3(-1.0, 0.0, 0.0),
        )
    }

    /// Return the right plane (`origin = (0, 0, 0)`, `x_dir = +Y`, `y_dir = +Z`, `z_dir = +X`).
    #[inline]
    pub const fn right() -> Self {
        Self::yz()
    }

    /// Return the top plane (`origin = (0, 0, 0)`, `x_dir = +X`, `y_dir = +Y`, `z_dir = +Z`).
    #[inline]
    pub const fn top() -> Self {
        Self::xy()
    }

    /// Return the bottom plane (`origin = (0, 0, 0)`, `x_dir = +X`, `y_dir = -Y`, `z_dir = -Z`).
    #[inline]
    pub const fn bottom() -> Self {
        Self::from_raw_unchecked(
            vec3(0.0, 0.0, 0.0),
            vec3(1.0, 0.0, 0.0),
            vec3(0.0, -1.0, 0.0),
            vec3(0.0, 0.0, -1.0),
        )
    }

    /// Return the standard isometric plane:
    /// - `origin = (0, 0, 0)`
    /// - `x_dir = (1/√2, 1/√2, 0)`
    /// - `y_dir = (-1/√6, 1/√6, 2/√6)`
    /// - `z_dir = (1/√3, -1/√3, 1/√3)`
    #[inline]
    pub fn isometric() -> Self {
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        let inv_sqrt3 = 1.0 / 3.0_f64.sqrt();
        let inv_sqrt6 = 1.0 / 6.0_f64.sqrt();
        Self::from_raw_unchecked(
            vec3(0.0, 0.0, 0.0),
            vec3(inv_sqrt2, inv_sqrt2, 0.0),
            vec3(-inv_sqrt6, inv_sqrt6, 2.0 * inv_sqrt6),
            vec3(inv_sqrt3, -inv_sqrt3, inv_sqrt3),
        )
    }

    /// Construct a right-handed [`Plane`] at `origin` with optional `x_dir` and
    /// normal `z_dir`, matching upstream `Plane(origin, x_dir=None, z_dir=...)`
    /// (`gp_Ax3(origin, z_dir, x_dir)`).
    ///
    /// When `x_dir` is `Some(vx)`, `vx` is projected onto the plane orthogonal
    /// to `z_dir` (`y_dir = normalize(z_dir × vx)`, `x_dir = normalize(y_dir × z_dir)`).
    /// When `x_dir` is `None`, OCCT's canonical perpendicular `x_dir` for
    /// `z_dir` is chosen.
    pub fn new(
        origin: impl VectorLike,
        x_dir: Option<impl VectorLike>,
        z_dir: impl VectorLike,
    ) -> Result<Self> {
        let origin_v = ensure_finite_vec(origin.to_vector(), "origin")?;
        let z = normalize_checked(z_dir.to_vector(), "z_dir must be non null")?;
        let x_seed = match x_dir {
            Some(vx) => normalize_checked(vx.to_vector(), "x_dir must be non null")?,
            None => default_x_dir_for_normal(z),
        };
        let y = normalize_checked(cross_raw(z, x_seed), "x_dir and z_dir must not be parallel")?;
        let x = normalize_checked(cross_raw(y, z), "x_dir must be non null")?;
        Ok(Self::from_raw_unchecked(origin_v, x, y, z))
    }

    /// Construct a right-handed [`Plane`] from `origin` and normal `z_dir`,
    /// automatically selecting OCCT's canonical `x_dir`.
    #[inline]
    pub fn from_normal(origin: impl VectorLike, z_dir: impl VectorLike) -> Result<Self> {
        Self::new(origin, None::<Vector>, z_dir)
    }

    /// Construct a right-handed [`Plane`] from `origin`, `x_dir`, and `y_dir`,
    /// matching upstream `Plane(origin, x_dir, y_dir=...)`.
    pub fn from_origin_x_y(
        origin: impl VectorLike,
        x_dir: impl VectorLike,
        y_dir: impl VectorLike,
    ) -> Result<Self> {
        let origin_v = ensure_finite_vec(origin.to_vector(), "origin")?;
        let x_in = normalize_checked(x_dir.to_vector(), "x_dir must be non null")?;
        let y_in = normalize_checked(y_dir.to_vector(), "y_dir must be non null")?;
        let z = normalize_checked(
            cross_raw(x_in, y_in),
            "x_dir and y_dir must not be parallel",
        )?;
        let y = normalize_checked(cross_raw(z, x_in), "x_dir and y_dir must not be parallel")?;
        let x = normalize_checked(cross_raw(y, z), "x_dir must be non null")?;
        Ok(Self::from_raw_unchecked(origin_v, x, y, z))
    }

    /// Construct a right-handed [`Plane`] passing through three non-collinear
    /// points `p1`, `p2`, `p3`, with `origin = p1`, `x_dir` along `p2 - p1`,
    /// and `z_dir` along `(p2 - p1) × (p3 - p1)`.
    pub fn from_three_points(
        p1: impl VectorLike,
        p2: impl VectorLike,
        p3: impl VectorLike,
    ) -> Result<Self> {
        let pt1 = ensure_finite_vec(p1.to_vector(), "p1")?;
        let pt2 = ensure_finite_vec(p2.to_vector(), "p2")?;
        let pt3 = ensure_finite_vec(p3.to_vector(), "p3")?;
        let v12 = sub_vec(pt2, pt1);
        let v13 = sub_vec(pt3, pt1);
        let x_dir = normalize_checked(v12, "first two points of Plane must be distinct")?;
        let z_dir = normalize_checked(
            cross_raw(v12, v13),
            "three points defining Plane must not be collinear",
        )?;
        Self::new(pt1, Some(x_dir), z_dir)
    }

    /// Construct a [`Plane`] aligned with a rigid [`Location`] (or any
    /// [`LocationLike`]).
    #[inline]
    pub fn from_location(location: impl LocationLike) -> Self {
        let p = location.to_location().to_plane_raw();
        Self::from_raw_unchecked(
            clean_vec_zeros(p.origin),
            clean_vec_zeros(p.x_dir),
            clean_vec_zeros(p.y_dir),
            clean_vec_zeros(p.z_dir),
        )
    }

    /// Construct a [`Plane`] whose `origin` and `z_dir` match `axis`, with an
    /// optional `x_dir` projected onto the plane.
    #[inline]
    pub fn from_axis(axis: impl AxisLike, x_dir: Option<impl VectorLike>) -> Result<Self> {
        let ax = axis.to_axis()?;
        Self::new(ax.position, x_dir, ax.direction)
    }

    /// Construct a right-handed [`Plane`] from FFI [`Ax3Data`]
    /// (`origin`, `z_dir`, `x_dir`), enforcing right-handedness (`gp_Ax3::Ax2`).
    #[inline]
    pub fn from_ax3_data(ax3: Ax3Data) -> Result<Self> {
        Self::new(ax3.origin, Some(ax3.x_dir), ax3.z_dir)
    }

    /// Update `self.origin` while keeping `x_dir`, `y_dir`, and `z_dir` unchanged.
    #[inline]
    pub fn set_origin(&mut self, origin: impl VectorLike) -> Result<()> {
        self.origin = ensure_finite_vec(origin.to_vector(), "origin")?;
        Ok(())
    }

    /// Update `self.x_dir` (projected orthogonal to `self.z_dir`) and recompute
    /// `self.y_dir` to preserve right-handedness, matching upstream `Plane.x_dir = ...`.
    pub fn set_x_dir(&mut self, direction: impl VectorLike) -> Result<()> {
        let vx = normalize_checked(direction.to_vector(), "x_dir must be non null")?;
        let y = normalize_checked(
            cross_raw(self.z_dir, vx),
            "x_dir and z_dir must not be parallel",
        )?;
        let x = normalize_checked(cross_raw(y, self.z_dir), "x_dir must be non null")?;
        self.x_dir = x;
        self.y_dir = y;
        Ok(())
    }

    /// Update `self.y_dir` (projected orthogonal to `self.z_dir`) and recompute
    /// `self.x_dir` to preserve right-handedness, matching upstream `Plane.y_dir = ...`
    /// (`gp_Ax2::SetYDirection`).
    pub fn set_y_dir(&mut self, direction: impl VectorLike) -> Result<()> {
        let vy = normalize_checked(direction.to_vector(), "y_dir must be non null")?;
        let x = normalize_checked(
            cross_raw(vy, self.z_dir),
            "y_dir and z_dir must not be parallel",
        )?;
        let y = normalize_checked(cross_raw(self.z_dir, x), "y_dir must be non null")?;
        self.x_dir = x;
        self.y_dir = y;
        Ok(())
    }

    /// Move a copy of this plane by `amount` along `self.z_dir`.
    #[inline]
    pub fn offset(&self, amount: f64) -> Self {
        Self::from_raw_unchecked(
            clean_vec_zeros(add_vec(self.origin, scale_vec(self.z_dir, amount))),
            self.x_dir,
            self.y_dir,
            self.z_dir,
        )
    }

    /// Return a copy of this plane with `z_dir` negated (preserving `origin`
    /// and `x_dir`, and flipping `y_dir` to maintain a right-handed frame).
    #[inline]
    pub fn reverse(&self) -> Self {
        Self::from_raw_unchecked(
            self.origin,
            self.x_dir,
            neg_vec(self.y_dir),
            neg_vec(self.z_dir),
        )
    }

    /// Create a new plane with the origin shifted within the plane to a 2D local
    /// coordinate pair, a 3D global point on the plane, or the unique intersection
    /// with an [`Axis`], leaving `x_dir`, `y_dir`, and `z_dir` unchanged.
    #[inline]
    pub fn shift_origin(&self, locator: impl PlaneOriginLocator) -> Result<Self> {
        let new_origin = locator.resolve_plane_origin(self)?;
        Ok(Self::from_raw_unchecked(
            clean_vec_zeros(new_origin),
            self.x_dir,
            self.y_dir,
            self.z_dir,
        ))
    }

    /// Return a copy of this plane rotated about its own local axes by Euler
    /// angles (in degrees) according to `ordering`.
    ///
    /// Mirrors upstream `Plane.rotated(rotation, ordering=Intrinsic.XYZ)`:
    /// the rotation acts in the plane's local frame around `self.origin`.
    pub fn rotated(&self, rotation: impl VectorLike, ordering: impl Into<RotationOrder>) -> Self {
        let angles = rotation.to_vector();
        let rot_q = quat_from_euler_order_deg(angles.x, angles.y, angles.z, ordering.into());
        let self_loc = Location::from_plane_raw(*self);
        let combined = Location::from_pos_quat(self.origin, self_loc.rotation * rot_q);
        Self::from_location(combined)
    }

    /// Return a copy of `self` repositioned by applying a relative
    /// [`LocationLike`] (`Location`, `Plane`, `Pos`, `Rotation`), matching
    /// upstream `Plane.moved(loc)` (`Plane(self.location * loc)`).
    #[inline]
    pub fn moved_plane(&self, loc: impl LocationLike) -> Self {
        let self_iso = Location::from_plane_raw(*self).to_isometry_raw();
        let rel_iso = loc.to_location().to_isometry_raw();
        Self::from_location(Location::from_isometry_raw(self_iso * rel_iso))
    }

    /// Reposition `self` in place by applying a relative [`LocationLike`],
    /// matching upstream `Plane.move(loc)`.
    #[inline]
    pub fn move_in_place_plane(&mut self, loc: impl LocationLike) {
        *self = self.moved_plane(loc);
    }

    /// Forward coordinate transformation [`Matrix`] mapping global 3D
    /// coordinates into this plane's local coordinates
    /// (`gp_Trsf::SetTransformation(global, local)`).
    #[inline]
    pub fn forward_transform(&self) -> Matrix {
        let tx = -dot_vec(self.x_dir, self.origin);
        let ty = -dot_vec(self.y_dir, self.origin);
        let tz = -dot_vec(self.z_dir, self.origin);
        Matrix::from_nalgebra_raw(Matrix4::new(
            self.x_dir.x,
            self.x_dir.y,
            self.x_dir.z,
            normalize_neg_zero(tx),
            self.y_dir.x,
            self.y_dir.y,
            self.y_dir.z,
            normalize_neg_zero(ty),
            self.z_dir.x,
            self.z_dir.y,
            self.z_dir.z,
            normalize_neg_zero(tz),
            0.0,
            0.0,
            0.0,
            1.0,
        ))
    }

    /// Reverse coordinate transformation [`Matrix`] mapping this plane's local
    /// coordinates back into global 3D coordinates
    /// (`gp_Trsf::SetTransformation(local, global)`).
    #[inline]
    pub fn reverse_transform(&self) -> Matrix {
        Matrix::from_nalgebra_raw(Matrix4::new(
            self.x_dir.x,
            self.y_dir.x,
            self.z_dir.x,
            self.origin.x,
            self.x_dir.y,
            self.y_dir.y,
            self.z_dir.y,
            self.origin.y,
            self.x_dir.z,
            self.y_dir.z,
            self.z_dir.z,
            self.origin.z,
            0.0,
            0.0,
            0.0,
            1.0,
        ))
    }

    /// Return the rigid [`Location`] corresponding to this plane's coordinate frame.
    #[inline]
    pub fn location(&self) -> Location {
        Location::from_plane_raw(*self)
    }

    /// Convert this plane to FFI [`Ax3Data`] (`gp_Ax3`).
    #[inline]
    pub const fn to_ax3_data(&self) -> Ax3Data {
        self.to_ax3_data_raw()
    }

    /// Transform a global 3D point into this plane's local coordinate system.
    #[inline]
    pub fn to_local_coords(&self, point: impl VectorLike) -> Vector {
        let d = sub_vec(point.to_vector(), self.origin);
        clean_vec_zeros(Vector {
            x: dot_vec(d, self.x_dir),
            y: dot_vec(d, self.y_dir),
            z: dot_vec(d, self.z_dir),
        })
    }

    /// Transform a local point on/relative to this plane into global 3D coordinates.
    #[inline]
    pub fn from_local_coords(&self, point: impl VectorLike) -> Vector {
        let p = point.to_vector();
        clean_vec_zeros(Vector {
            x: self.origin.x + p.x * self.x_dir.x + p.y * self.y_dir.x + p.z * self.z_dir.x,
            y: self.origin.y + p.x * self.x_dir.y + p.y * self.y_dir.y + p.z * self.z_dir.y,
            z: self.origin.z + p.x * self.x_dir.z + p.y * self.y_dir.z + p.z * self.z_dir.z,
        })
    }

    /// Transform a global [`BoundBox`] as a whole into this plane's local
    /// coordinate frame (`Bnd_Box::Transformed(forward_transform)`).
    #[inline]
    pub fn to_local_bbox(&self, bbox: impl Borrow<BoundBox>) -> BoundBox {
        transform_bbox_affine(bbox.borrow(), &self.forward_transform())
    }

    /// Transform a local [`BoundBox`] as a whole from this plane's local
    /// coordinate frame into global coordinates
    /// (`Bnd_Box::Transformed(reverse_transform)`).
    #[inline]
    pub fn from_local_bbox(&self, bbox: impl Borrow<BoundBox>) -> BoundBox {
        transform_bbox_affine(bbox.borrow(), &self.reverse_transform())
    }

    /// Return the [`Location`] transforming coordinates from `self` to `other`,
    /// matching upstream `Plane.location_between(other)`
    /// (`gp_Trsf::SetTransformation(self.Position(), other.Position())`).
    #[inline]
    pub fn location_between(&self, other: impl Borrow<Plane>) -> Location {
        let self_iso = Location::from_plane_raw(*self).to_isometry_raw();
        let other_iso = Location::from_plane_raw(*other.borrow()).to_isometry_raw();
        Location::from_isometry_raw(other_iso.inverse() * self_iso)
    }

    /// Return `true` if `point` lies on this plane within linear `tolerance`
    /// (`gp_Pln::Contains(point, tolerance)`).
    #[inline]
    pub fn contains_point(&self, point: impl VectorLike, tolerance: f64) -> bool {
        if tolerance < 0.0 || !tolerance.is_finite() {
            return false;
        }
        let pt = point.to_vector();
        if !is_finite_vec(pt) {
            return false;
        }
        let z_len = len_vec(self.z_dir);
        if z_len <= TOLERANCE {
            return false;
        }
        (dot_vec(sub_vec(pt, self.origin), self.z_dir).abs() / z_len) <= tolerance
    }

    /// Return `true` if `axis` is completely contained within this plane within
    /// `tolerance` (used for both linear distance and angular orthogonality in
    /// radians, matching upstream `Plane.contains(axis, tolerance)` /
    /// `gp_Pln::Contains(line, tolerance, tolerance)`).
    pub fn contains_axis(&self, axis: impl Borrow<Axis>, tolerance: f64) -> bool {
        if tolerance < 0.0 || !tolerance.is_finite() {
            return false;
        }
        let ax = axis.borrow();
        if !self.contains_point(ax.position, tolerance) {
            return false;
        }
        let cross_len = len_vec(cross_raw(self.z_dir, ax.direction));
        let dot = dot_vec(self.z_dir, ax.direction);
        let angle = cross_len.atan2(dot);
        (std::f64::consts::FRAC_PI_2 - angle).abs() <= tolerance
    }

    /// Intersect this plane with another [`Plane`].
    ///
    /// - Coplanar planes (within [`TOLERANCE`]) return
    ///   `Some(`[`GeomIntersection::Plane`]`(*self))`.
    /// - Distinct parallel planes return `None`.
    /// - Non-parallel planes return `Some(`[`GeomIntersection::Axis`]`)` with
    ///   direction `normalize(self.z_dir × other.z_dir)` and origin closest to
    ///   global `(0, 0, 0)` (matching OCCT `GeomAPI_IntSS` / `IntAna_QuadQuadGeo`).
    pub fn intersect_plane(&self, other: impl Borrow<Plane>) -> Option<GeomIntersection> {
        let other = other.borrow();
        let n1 = self.z_dir;
        let n2 = other.z_dir;
        let c = cross_raw(n1, n2);
        let c_norm_sq = dot_vec(c, c);

        if c_norm_sq.sqrt() <= TOLERANCE {
            if self.contains_point(other.origin, TOLERANCE) {
                return Some(GeomIntersection::Plane(*self));
            }
            return None;
        }

        let d1 = dot_vec(n1, self.origin);
        let d2 = dot_vec(n2, other.origin);
        let u = sub_vec(scale_vec(n2, d1), scale_vec(n1, d2));
        let pos = clean_vec_zeros(scale_vec(cross_raw(u, c), 1.0 / c_norm_sq));
        let dir = clean_vec_zeros(scale_vec(c, 1.0 / c_norm_sq.sqrt()));
        if !is_finite_vec(pos) || !is_finite_vec(dir) {
            return None;
        }
        Some(GeomIntersection::Axis(Axis::from_raw_unchecked(pos, dir)))
    }

    /// Intersect this plane with an [`Axis`].
    ///
    /// - If `axis` lies in the plane within [`TOLERANCE`], returns
    ///   `Some(`[`GeomIntersection::Axis`]`(*axis))`.
    /// - If `axis` is parallel to and offset from the plane, returns `None`.
    /// - Otherwise returns `Some(`[`GeomIntersection::Point`]`)`.
    pub fn intersect_axis(&self, axis: impl Borrow<Axis>) -> Option<GeomIntersection> {
        let ax = axis.borrow();
        if self.contains_axis(ax, TOLERANCE) {
            return Some(GeomIntersection::Axis(*ax));
        }
        let denom = dot_vec(ax.direction, self.z_dir);
        if denom.abs() <= TOLERANCE {
            return None;
        }
        let t = dot_vec(sub_vec(self.origin, ax.position), self.z_dir) / denom;
        let pt = clean_vec_zeros(add_vec(ax.position, scale_vec(ax.direction, t)));
        if !is_finite_vec(pt) {
            return None;
        }
        Some(GeomIntersection::Point(pt))
    }

    /// Intersect this plane with a 3D point (`Some(Point)` if contained within
    /// [`TOLERANCE`], else `None`).
    #[inline]
    pub fn intersect_point(&self, point: impl VectorLike) -> Option<GeomIntersection> {
        let pt = clean_vec_zeros(point.to_vector());
        self.contains_point(pt, TOLERANCE)
            .then_some(GeomIntersection::Point(pt))
    }

    /// Intersect this plane with a [`Location`] (`Some(Location)` if its origin
    /// lies on the plane and its Z direction matches `self.z_dir`, `Some(Point)`
    /// if only its origin lies on the plane, else `None`).
    pub fn intersect_location(&self, location: impl LocationLike) -> Option<GeomIntersection> {
        let loc = location.to_location();
        let loc_plane = loc.to_plane_raw();
        if !self.contains_point(loc_plane.origin, TOLERANCE) {
            return None;
        }
        if vec_key(self.z_dir) == vec_key(loc_plane.z_dir) {
            Some(GeomIntersection::Location(loc))
        } else {
            Some(GeomIntersection::Point(clean_vec_zeros(loc_plane.origin)))
        }
    }

    /// Componentwise approximate equality check across `origin`, `x_dir`,
    /// `y_dir`, and `z_dir` within `tolerance`.
    #[inline]
    pub fn approx_eq(&self, other: impl Borrow<Plane>, tolerance: f64) -> bool {
        let other = other.borrow();
        vec_approx_eq(self.origin, other.origin, tolerance)
            && vec_approx_eq(self.x_dir, other.x_dir, tolerance)
            && vec_approx_eq(self.y_dir, other.y_dir, tolerance)
            && vec_approx_eq(self.z_dir, other.z_dir, tolerance)
    }

    /// Canonical quantized key `(origin, x_dir, z_dir)` rounded to
    /// [`GEOM_KEY_DIGITS`] (`5`) decimal places, matching upstream `Plane._key()`
    /// for tolerant `Eq` / `Hash` sets and maps.
    #[inline]
    pub fn geom_key(&self) -> ([i64; 3], [i64; 3], [i64; 3]) {
        (
            vec_key(self.origin),
            vec_key(self.x_dir),
            vec_key(self.z_dir),
        )
    }
}

// ---------------------------------------------------------------------------
// Operator & Display trait implementations owned by `plane.rs`
// ---------------------------------------------------------------------------

impl Neg for Plane {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        self.reverse()
    }
}

impl Neg for &Plane {
    type Output = Plane;

    #[inline]
    fn neg(self) -> Self::Output {
        self.reverse()
    }
}

impl Mul<Location> for Plane {
    type Output = Location;

    #[inline]
    fn mul(self, rhs: Location) -> Self::Output {
        let lhs_iso = Location::from_plane_raw(self).to_isometry_raw();
        Location::from_isometry_raw(lhs_iso * rhs.to_isometry_raw())
    }
}

impl Mul<&Location> for Plane {
    type Output = Location;

    #[inline]
    fn mul(self, rhs: &Location) -> Self::Output {
        self * (*rhs)
    }
}

impl Mul<Location> for &Plane {
    type Output = Location;

    #[inline]
    fn mul(self, rhs: Location) -> Self::Output {
        (*self) * rhs
    }
}

impl Mul<&Location> for &Plane {
    type Output = Location;

    #[inline]
    fn mul(self, rhs: &Location) -> Self::Output {
        (*self) * (*rhs)
    }
}

impl Mul<Plane> for Plane {
    type Output = Location;

    #[inline]
    fn mul(self, rhs: Plane) -> Self::Output {
        self * Location::from_plane_raw(rhs)
    }
}

impl Mul<&Plane> for Plane {
    type Output = Location;

    #[inline]
    fn mul(self, rhs: &Plane) -> Self::Output {
        self * (*rhs)
    }
}

impl Mul<Plane> for &Plane {
    type Output = Location;

    #[inline]
    fn mul(self, rhs: Plane) -> Self::Output {
        (*self) * rhs
    }
}

impl Mul<&Plane> for &Plane {
    type Output = Location;

    #[inline]
    fn mul(self, rhs: &Plane) -> Self::Output {
        (*self) * (*rhs)
    }
}

impl fmt::Display for Plane {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Plane: (origin={}, x_dir={}, z_dir={})",
            fmt_vec_tuple_g(self.origin),
            fmt_vec_tuple_g(self.x_dir),
            fmt_vec_tuple_g(self.z_dir),
        )
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::geometry::types::{quat_from_intrinsic_xyz_deg, Pos};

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

    fn assert_right_handed_orthonormal(p: &Plane) {
        assert!((len_vec(p.x_dir) - 1.0).abs() < 1e-12);
        assert!((len_vec(p.y_dir) - 1.0).abs() < 1e-12);
        assert!((len_vec(p.z_dir) - 1.0).abs() < 1e-12);
        assert!(dot_vec(p.x_dir, p.y_dir).abs() < 1e-12);
        assert!(dot_vec(p.y_dir, p.z_dir).abs() < 1e-12);
        assert!(dot_vec(p.z_dir, p.x_dir).abs() < 1e-12);
        let x_cross_y = cross_raw(p.x_dir, p.y_dir);
        assert_vec_close(x_cross_y, (p.z_dir.x, p.z_dir.y, p.z_dir.z), 1e-12);
    }

    #[test]
    fn named_standard_planes_match_upstream() {
        let s2 = 1.0 / 2.0_f64.sqrt();
        let s3 = 1.0 / 3.0_f64.sqrt();
        let cases = [
            (Plane::xy(), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            (Plane::yz(), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
            (Plane::zx(), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
            (Plane::xz(), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
            (Plane::yx(), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
            (Plane::zy(), (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0)),
            (Plane::front(), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
            (Plane::back(), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            (Plane::left(), (0.0, -1.0, 0.0), (-1.0, 0.0, 0.0)),
            (Plane::right(), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
            (Plane::top(), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            (Plane::bottom(), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
            (Plane::isometric(), (s2, s2, 0.0), (s3, -s3, s3)),
        ];

        for (plane, expected_x, expected_z) in cases {
            assert_vec_close(plane.origin, (0.0, 0.0, 0.0), 1e-12);
            assert_vec_close(plane.x_dir, expected_x, 1e-12);
            assert_vec_close(plane.z_dir, expected_z, 1e-12);
            assert_right_handed_orthonormal(&plane);
        }

        assert_eq!(Plane::XY, Plane::default());
        assert_eq!(Plane::FRONT, Plane::XZ);
        assert_eq!(Plane::RIGHT, Plane::YZ);
        assert_eq!(Plane::TOP, Plane::XY);
    }

    #[test]
    fn constructors_and_validation() {
        let p = Plane::new((1.0, 2.0, 3.0), Some((4.0, 5.0, 6.0)), (7.0, 8.0, 9.0)).unwrap();
        assert_right_handed_orthonormal(&p);
        assert_vec_close(p.origin, (1.0, 2.0, 3.0), 1e-12);
        // Matches upstream `test_repr` golden values.
        assert_vec_close(p.x_dir, (-0.762073, -0.058621, 0.644831), 1e-5);
        assert_vec_close(p.z_dir, (0.502571, 0.574367, 0.646162), 1e-5);

        let p_auto = Plane::from_normal((1.0, 2.0, 3.0), (0.0, 0.0, 5.0)).unwrap();
        assert_vec_close(p_auto.x_dir, (1.0, 0.0, 0.0), 1e-12);
        assert_vec_close(p_auto.y_dir, (0.0, 1.0, 0.0), 1e-12);
        assert_vec_close(p_auto.z_dir, (0.0, 0.0, 1.0), 1e-12);

        // `from_origin_x_y` with non-unit directions
        let p_xy =
            Plane::from_origin_x_y((1.0, 2.0, 3.0), (2.0, 0.0, 0.0), (0.0, 3.0, 0.0)).unwrap();
        assert_vec_close(p_xy.origin, (1.0, 2.0, 3.0), 1e-12);
        assert_vec_close(p_xy.x_dir, (1.0, 0.0, 0.0), 1e-12);
        assert_vec_close(p_xy.y_dir, (0.0, 1.0, 0.0), 1e-12);
        assert_vec_close(p_xy.z_dir, (0.0, 0.0, 1.0), 1e-12);

        // `from_three_points` matching upstream `test_plane_init`
        let p3 =
            Plane::from_three_points((0.0, 1.0, 2.0), (-3.0, 4.0, 5.0), (6.0, 7.0, -8.0)).unwrap();
        assert_right_handed_orthonormal(&p3);
        assert_vec_close(p3.origin, (0.0, 1.0, 2.0), 1e-12);
        let exp_x = normalize_checked(vec3(-3.0, 3.0, 3.0), "").unwrap();
        let exp_z =
            normalize_checked(cross_raw(vec3(-3.0, 3.0, 3.0), vec3(6.0, 6.0, -10.0)), "").unwrap();
        assert_vec_close(p3.x_dir, (exp_x.x, exp_x.y, exp_x.z), 1e-12);
        assert_vec_close(p3.z_dir, (exp_z.x, exp_z.y, exp_z.z), 1e-12);

        // Error cases
        assert!(Plane::new((0.0, 0.0, 0.0), Some((0.0, 0.0, 0.0)), (0.0, 0.0, 1.0)).is_err());
        assert!(Plane::new((0.0, 0.0, 0.0), Some((1.0, 0.0, 0.0)), (0.0, 0.0, 0.0)).is_err());
        assert!(Plane::new((0.0, 0.0, 0.0), Some((0.0, 0.0, 2.0)), (0.0, 0.0, -1.0)).is_err());
        assert!(Plane::from_origin_x_y((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)).is_err());
        assert!(Plane::from_origin_x_y((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0)).is_err());
        assert!(Plane::from_origin_x_y((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)).is_err());
        assert!(
            Plane::from_three_points((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2.0, 2.0, 2.0)).is_err()
        );
    }

    #[test]
    fn from_location_axis_and_ax3_roundtrips() {
        let s2 = std::f64::consts::FRAC_1_SQRT_2;
        let loc_z = Location::from_pos_quat(
            vec3(0.0, 0.0, 0.0),
            quat_from_intrinsic_xyz_deg(0.0, 0.0, 45.0),
        );
        let pz = Plane::from_location(loc_z);
        assert_vec_close(pz.x_dir, (s2, s2, 0.0), 1e-12);
        assert_vec_close(pz.y_dir, (-s2, s2, 0.0), 1e-12);
        assert_vec_close(pz.z_dir, (0.0, 0.0, 1.0), 1e-12);
        assert!(pz.location().rotation.angle_to(&loc_z.rotation) < 1e-12);

        let loc_x = Location::from_pos_quat(
            vec3(0.0, 2.0, -1.0),
            quat_from_intrinsic_xyz_deg(45.0, 0.0, 0.0),
        );
        let px = Plane::from_location(loc_x);
        assert_vec_close(px.origin, (0.0, 2.0, -1.0), 1e-12);
        assert_vec_close(px.x_dir, (1.0, 0.0, 0.0), 1e-12);
        assert_vec_close(px.y_dir, (0.0, s2, s2), 1e-12);
        assert_vec_close(px.z_dir, (0.0, -s2, s2), 1e-12);

        let ax = Axis::from_raw_unchecked(vec3(1.0, 2.0, 3.0), vec3(1.0, 0.0, 0.0));
        let p_ax = Plane::from_axis(ax, None::<Vector>).unwrap();
        assert_right_handed_orthonormal(&p_ax);
        assert_vec_close(p_ax.origin, (1.0, 2.0, 3.0), 1e-12);
        assert_vec_close(p_ax.z_dir, (1.0, 0.0, 0.0), 1e-12);

        let p_ax_x = Plane::from_axis(
            Axis::from_raw_unchecked(vec3(0.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0)),
            Some((1.0, 0.0, 0.0)),
        )
        .unwrap();
        assert_vec_close(p_ax_x.x_dir, (1.0, 0.0, 0.0), 1e-12);
        assert_vec_close(p_ax_x.z_dir, (0.0, 1.0, 0.0), 1e-12);
        assert!(Plane::from_axis(Axis::default(), Some((0.0, 0.0, 0.0))).is_err());

        let ax3 = px.to_ax3_data();
        let px_back = Plane::from_ax3_data(ax3).unwrap();
        assert!(px.approx_eq(px_back, 1e-12));
    }

    #[test]
    fn setters_offset_reverse_and_neg() {
        let mut p = Plane::xy().offset(-1.0);
        assert_vec_close(p.origin, (0.0, 0.0, -1.0), 1e-12);

        p.set_x_dir((1.0, 2.0, 0.0)).unwrap();
        let s5 = 5.0_f64.sqrt();
        assert_vec_close(p.x_dir, (1.0 / s5, 2.0 / s5, 0.0), 1e-12);
        assert_vec_close(p.z_dir, (0.0, 0.0, 1.0), 1e-12);

        p.set_y_dir((-2.0, 1.0, 0.0)).unwrap();
        assert_vec_close(p.y_dir, (-2.0 / s5, 1.0 / s5, 0.0), 1e-12);
        assert_right_handed_orthonormal(&p);

        p.set_origin((10.0, 11.0, 12.0)).unwrap();
        assert_vec_close(p.origin, (10.0, 11.0, 12.0), 1e-12);

        let p_arb = Plane::new((1.0, 2.0, 3.0), Some((1.0, 2.0, 3.0)), (4.0, 5.0, 6.0)).unwrap();
        let neg_p = -p_arb;
        let rev_p = p_arb.reverse();
        assert_eq!(neg_p, rev_p);
        assert_eq!(-(&p_arb), rev_p);
        assert_right_handed_orthonormal(&neg_p);
        assert_vec_close(neg_p.origin, (1.0, 2.0, 3.0), 1e-12);
        assert_vec_close(
            neg_p.x_dir,
            (p_arb.x_dir.x, p_arb.x_dir.y, p_arb.x_dir.z),
            1e-12,
        );
        assert_vec_close(
            neg_p.z_dir,
            (-p_arb.z_dir.x, -p_arb.z_dir.y, -p_arb.z_dir.z),
            1e-12,
        );
        assert_vec_close(
            neg_p.y_dir,
            (-p_arb.y_dir.x, -p_arb.y_dir.y, -p_arb.y_dir.z),
            1e-12,
        );
    }

    #[test]
    fn shift_origin_local_global_and_axis() {
        let plane = Plane::new((10.0, 20.0, 30.0), Some((0.0, 1.0, 0.0)), (1.0, 0.0, 0.0)).unwrap();
        for (local_pt, expected) in [
            ((0.0, 0.0), (10.0, 20.0, 30.0)),
            ((1.0, 2.0), (10.0, 21.0, 32.0)),
            ((-2.0, 3.0), (10.0, 18.0, 33.0)),
        ] {
            let shifted = plane.shift_origin(local_pt).unwrap();
            assert_vec_close(shifted.origin, expected, 1e-12);
            assert_eq!(shifted.x_dir, plane.x_dir);
            assert_eq!(shifted.z_dir, plane.z_dir);
        }

        let iso_plane = Plane::isometric().offset(10.0);
        let iso_shifted = iso_plane.shift_origin([1.0, 2.0]).unwrap();
        let expected_iso = add_vec(
            add_vec(iso_plane.origin, iso_plane.x_dir),
            scale_vec(iso_plane.y_dir, 2.0),
        );
        assert_vec_close(
            iso_shifted.origin,
            (expected_iso.x, expected_iso.y, expected_iso.z),
            1e-12,
        );

        // Global 3D points must lie on the plane `x = 10`.
        assert_vec_close(
            plane.shift_origin((10.0, 1.0, 2.0)).unwrap().origin,
            (10.0, 1.0, 2.0),
            1e-12,
        );
        assert_vec_close(
            plane.shift_origin(vec3(10.0, 1.0, 2.0)).unwrap().origin,
            (10.0, 1.0, 2.0),
            1e-12,
        );
        assert!(plane.shift_origin((1.0, 2.0, 0.0)).is_err());
        assert!(plane.shift_origin(vec3(1.0, 2.0, 0.0)).is_err());

        // Axis intersection
        let top = Plane::xy().offset(2.0);
        let shifted_ax = top
            .shift_origin(Axis::from_raw_unchecked(
                vec3(3.0, 4.0, 0.0),
                vec3(0.0, 0.0, 1.0),
            ))
            .unwrap();
        assert_vec_close(shifted_ax.origin, (3.0, 4.0, 2.0), 1e-12);

        // Parallel or in-plane axis must error
        assert!(Plane::xy()
            .shift_origin(Axis::from_raw_unchecked(
                vec3(0.0, 0.0, 1.0),
                vec3(0.0, 1.0, 0.0),
            ))
            .is_err());
        assert!(Plane::xy()
            .shift_origin(Axis::from_raw_unchecked(
                vec3(0.0, 0.0, 0.0),
                vec3(1.0, 0.0, 0.0),
            ))
            .is_err());
    }

    #[test]
    fn rotated_about_planes_own_axes_and_orderings() {
        let s2 = std::f64::consts::FRAC_1_SQRT_2;
        let rot_xy = Plane::xy()
            .offset(2.0)
            .rotated((45.0, 0.0, 0.0), Intrinsic::XYZ);
        assert_vec_close(rot_xy.origin, (0.0, 0.0, 2.0), 1e-12);
        assert_vec_close(rot_xy.x_dir, (1.0, 0.0, 0.0), 1e-12);
        assert_vec_close(rot_xy.z_dir, (0.0, -s2, s2), 1e-12);

        // Issue #1166 tests from upstream `test_rotated_about_the_planes_own_axes`
        let turned = Plane::xz().rotated((0.0, 0.0, 90.0), RotationOrder::default());
        assert_vec_close(turned.z_dir, (0.0, -1.0, 0.0), 1e-12);
        assert_vec_close(turned.x_dir, (0.0, 0.0, 1.0), 1e-12);
        assert_vec_close(turned.y_dir, (-1.0, 0.0, 0.0), 1e-12);

        let tipped = Plane::yz().rotated((90.0, 0.0, 0.0), Intrinsic::XYZ);
        assert_vec_close(tipped.x_dir, (0.0, 1.0, 0.0), 1e-12);
        assert_vec_close(tipped.z_dir, (0.0, 0.0, -1.0), 1e-12);

        let elsewhere = Plane::xz()
            .offset(5.0)
            .rotated((0.0, 0.0, 90.0), Intrinsic::XYZ);
        assert_vec_close(elsewhere.origin, (0.0, -5.0, 0.0), 1e-12);
        assert_vec_close(elsewhere.x_dir, (0.0, 0.0, 1.0), 1e-12);

        // `Intrinsic::ZYX` reads `(0, 0, 90)` as `(z=0, y=0, x=90)`
        let zyx = Plane::xz().rotated((0.0, 0.0, 90.0), Intrinsic::ZYX);
        let xyz = Plane::xz().rotated((90.0, 0.0, 0.0), Intrinsic::XYZ);
        assert!(zyx.approx_eq(xyz, 1e-12));

        // Extrinsic::ZYX `(30, 20, 10)` == Intrinsic::XYZ `(10, 20, 30)`
        let ext_zyx = Plane::yz().rotated((30.0, 20.0, 10.0), Extrinsic::ZYX);
        let int_xyz = Plane::yz().rotated((10.0, 20.0, 30.0), Intrinsic::XYZ);
        assert!(ext_zyx.approx_eq(int_xyz, 1e-12));
    }

    #[test]
    fn moved_plane_and_mul_operators() {
        let s2 = std::f64::consts::FRAC_1_SQRT_2;
        let p = Plane::new((1.0, 2.0, 3.0), Some((1.0, 0.0, 0.0)), (0.0, 0.0, 1.0)).unwrap();
        let rel = Location::from_pos_quat(
            vec3(1.0, 2.0, -1.0),
            quat_from_intrinsic_xyz_deg(0.0, 0.0, 45.0),
        );
        let p2 = p.moved_plane(rel);
        assert_vec_close(p2.origin, (2.0, 4.0, 2.0), 1e-12);
        assert_vec_close(p2.x_dir, (s2, s2, 0.0), 1e-12);
        assert_vec_close(p2.y_dir, (-s2, s2, 0.0), 1e-12);
        assert_vec_close(p2.z_dir, (0.0, 0.0, 1.0), 1e-12);

        let mut p_mut = Plane::xy();
        p_mut.move_in_place_plane(Plane::xz().offset(1.0));
        assert!(p_mut.approx_eq(Plane::xy().moved_plane(Plane::xz().offset(1.0)), 1e-12));

        // `Plane * Location -> Location` and `Plane * Plane -> Location`
        let pos = Pos::from_vector_raw(vec3(4.0, 5.0, 6.0)).to_location();
        let prod_loc = p * pos;
        assert_vec_close(prod_loc.position, (5.0, 7.0, 9.0), 1e-12);
        assert_eq!(p * pos, prod_loc);

        let other_p = Plane::xz().offset(1.0);
        let prod_plane = p * other_p;
        assert_eq!(prod_plane, p * other_p.location());
        assert_eq!(p * other_p, prod_plane);
    }

    #[test]
    fn local_coords_transforms_bboxes_and_location_between() {
        assert_vec_close(
            Plane::yz().to_local_coords((0.25, 0.5, 0.75)),
            (0.5, 0.75, 0.25),
            1e-12,
        );

        let plane = Plane::new((1.0, 2.0, 3.0), Some((1.0, 1.0, 0.0)), (1.0, -1.0, 1.0)).unwrap();
        let fwd = plane.forward_transform();
        let rev = plane.reverse_transform();
        let prod = fwd.data * rev.data;
        assert!((prod - Matrix4::identity()).norm() < 1e-12);

        let global_pt = vec3(7.5, -3.2, 4.1);
        let local_pt = plane.to_local_coords(global_pt);
        let back_pt = plane.from_local_coords(local_pt);
        assert_vec_close(back_pt, (global_pt.x, global_pt.y, global_pt.z), 1e-12);

        // Verify matrix multiplication matches `to_local_coords` / `from_local_coords`.
        let p4 = nalgebra::Vector4::new(global_pt.x, global_pt.y, global_pt.z, 1.0);
        let lp4 = fwd.data * p4;
        assert_vec_close(local_pt, (lp4.x, lp4.y, lp4.z), 1e-12);

        // BoundBox transformation as a whole across all 8 corners.
        let bbox = BoundBox {
            xmin: 0.0,
            ymin: 0.0,
            zmin: 0.0,
            xmax: 1.0,
            ymax: 2.0,
            zmax: 3.0,
            is_void: false,
        };
        let local_bb = plane.to_local_bbox(bbox);
        assert!(!local_bb.is_void);
        let mut cmin = [f64::INFINITY; 3];
        let mut cmax = [f64::NEG_INFINITY; 3];
        for &cx in &[0.0, 1.0] {
            for &cy in &[0.0, 2.0] {
                for &cz in &[0.0, 3.0] {
                    let lc = plane.to_local_coords((cx, cy, cz));
                    cmin[0] = cmin[0].min(lc.x);
                    cmin[1] = cmin[1].min(lc.y);
                    cmin[2] = cmin[2].min(lc.z);
                    cmax[0] = cmax[0].max(lc.x);
                    cmax[1] = cmax[1].max(lc.y);
                    cmax[2] = cmax[2].max(lc.z);
                }
            }
        }
        assert_vec_close(
            vec3(local_bb.xmin, local_bb.ymin, local_bb.zmin),
            (cmin[0], cmin[1], cmin[2]),
            1e-12,
        );
        assert_vec_close(
            vec3(local_bb.xmax, local_bb.ymax, local_bb.zmax),
            (cmax[0], cmax[1], cmax[2]),
            1e-12,
        );

        let void_bb = BoundBox::default();
        assert!(plane.to_local_bbox(void_bb).is_void);
        assert!(plane.from_local_bbox(void_bb).is_void);

        // `location_between(self, other)` transforms `self`-local coords into `other`-local coords.
        let p_other = Plane::xz().offset(4.0);
        let between = plane.location_between(p_other);
        let test_local_in_self = Point3::new(2.0, -1.5, 0.5);
        let mapped_in_other = between
            .to_isometry_raw()
            .transform_point(&test_local_in_self);
        let expected_in_other = p_other.to_local_coords(plane.from_local_coords((2.0, -1.5, 0.5)));
        assert_vec_close(
            vec3(mapped_in_other.x, mapped_in_other.y, mapped_in_other.z),
            (
                expected_in_other.x,
                expected_in_other.y,
                expected_in_other.z,
            ),
            1e-12,
        );
    }

    #[test]
    fn contains_and_intersections() {
        let xy = Plane::xy();
        assert!(xy.contains_point((1.0, 2.0, 0.0), TOLERANCE));
        assert!(!xy.contains_point((1.0, 2.0, 0.01), TOLERANCE));

        // Axis intersection at a point
        let hit = xy
            .intersect_axis(Axis::from_raw_unchecked(
                vec3(1.0, 2.0, 3.0),
                vec3(0.0, 0.0, -1.0),
            ))
            .unwrap();
        let GeomIntersection::Point(pt) = hit else {
            panic!("expected Point, got {hit:?}");
        };
        assert_vec_close(pt, (1.0, 2.0, 0.0), 1e-12);

        // Parallel offset axis -> None
        assert!(xy
            .intersect_axis(Axis::from_raw_unchecked(
                vec3(1.0, 2.0, 3.0),
                vec3(0.0, 1.0, 0.0),
            ))
            .is_none());

        // Contained axis -> Some(Axis)
        let diag = normalize_checked(vec3(1.0, 1.0, 0.0), "").unwrap();
        let in_plane_ax = Axis::from_raw_unchecked(vec3(0.0, 0.0, 0.0), diag);
        assert!(xy.contains_axis(in_plane_ax, TOLERANCE));
        assert_eq!(
            xy.intersect_axis(in_plane_ax),
            Some(GeomIntersection::Axis(in_plane_ax))
        );

        // Plane-plane intersection: `Plane.XY & Plane.XZ == Axis.X`
        let line = xy.intersect_plane(Plane::xz()).unwrap();
        let GeomIntersection::Axis(ax_x) = line else {
            panic!("expected Axis, got {line:?}");
        };
        assert_vec_close(ax_x.position, (0.0, 0.0, 0.0), 1e-12);
        assert_vec_close(ax_x.direction, (1.0, 0.0, 0.0), 1e-12);

        // Offset non-origin planes
        let p_z3 = Plane::xy().offset(3.0);
        let p_y2 = Plane::xz().offset(-2.0); // z_dir = -Y, offset -2 -> y = +2
        let GeomIntersection::Axis(offset_line) = p_z3.intersect_plane(p_y2).unwrap() else {
            panic!("expected Axis");
        };
        assert!(p_z3.contains_axis(offset_line, TOLERANCE));
        assert!(p_y2.contains_axis(offset_line, TOLERANCE));
        assert_vec_close(offset_line.position, (0.0, 2.0, 3.0), 1e-12);
        assert_vec_close(offset_line.direction, (1.0, 0.0, 0.0), 1e-12);

        // Parallel distinct vs coincident planes
        assert!(xy.intersect_plane(xy.offset(1.0)).is_none());
        assert_eq!(xy.intersect_plane(xy), Some(GeomIntersection::Plane(xy)));
    }

    #[test]
    fn approx_eq_geom_key_and_display() {
        let base = Plane::new((0.0, 1.0, 2.0), Some((1.0, 1.0, 0.0)), (0.0, 0.0, 1.0)).unwrap();
        let near = Plane::new(
            (base.origin.x + 1e-7, base.origin.y, base.origin.z),
            Some((base.x_dir.x + 1e-7, base.x_dir.y, base.x_dir.z)),
            (base.z_dir.x + 1e-7, base.z_dir.y, base.z_dir.z),
        )
        .unwrap();
        let far = Plane::new(
            (base.origin.x + 1e-4, base.origin.y, base.origin.z),
            Some((base.x_dir.x + 1e-4, base.x_dir.y, base.x_dir.z)),
            (base.z_dir.x + 1e-4, base.z_dir.y, base.z_dir.z),
        )
        .unwrap();

        assert!(base.approx_eq(near, TOLERANCE));
        assert!(!base.approx_eq(far, TOLERANCE));

        let mut keys = HashSet::new();
        keys.insert(base.geom_key());
        keys.insert(near.geom_key());
        assert_eq!(keys.len(), 1);
        keys.insert(far.geom_key());
        assert_eq!(keys.len(), 2);

        assert_eq!(
            Plane::xy().to_string(),
            "Plane: (origin=(0, 0, 0), x_dir=(1, 0, 0), z_dir=(0, 0, 1))"
        );

        let custom_disp = Plane::xy().offset(1.5).shift_origin((1e-9, -2.25)).unwrap();
        assert_eq!(
            custom_disp.to_string(),
            "Plane: (origin=(0, -2.25, 1.5), x_dir=(1, 0, 0), z_dir=(0, 0, 1))"
        );

        let huge_disp = Plane::xy().offset(1.25e7);
        assert_eq!(
            huge_disp.to_string(),
            "Plane: (origin=(0, 0, 1.25e+07), x_dir=(1, 0, 0), z_dir=(0, 0, 1))"
        );
    }

    #[test]
    fn all_24_euler_orderings_intrinsic_extrinsic_duality() {
        let base = Plane::isometric().offset(3.0);
        let pairs = [
            (Intrinsic::XYZ, Extrinsic::ZYX),
            (Intrinsic::XZY, Extrinsic::YZX),
            (Intrinsic::YZX, Extrinsic::XZY),
            (Intrinsic::YXZ, Extrinsic::ZXY),
            (Intrinsic::ZXY, Extrinsic::YXZ),
            (Intrinsic::ZYX, Extrinsic::XYZ),
            (Intrinsic::XYX, Extrinsic::XYX),
            (Intrinsic::XZX, Extrinsic::XZX),
            (Intrinsic::YZY, Extrinsic::YZY),
            (Intrinsic::YXY, Extrinsic::YXY),
            (Intrinsic::ZXZ, Extrinsic::ZXZ),
            (Intrinsic::ZYZ, Extrinsic::ZYZ),
        ];

        for (intr, extr) in pairs {
            let p_intr = base.rotated((15.0, -25.0, 40.0), intr);
            let p_extr = base.rotated((40.0, -25.0, 15.0), extr);
            assert_right_handed_orthonormal(&p_intr);
            assert!(
                p_intr.approx_eq(p_extr, 1e-12),
                "duality mismatch for {intr:?} vs {extr:?}: {p_intr:?} != {p_extr:?}"
            );
        }
    }

    #[test]
    fn intersect_point_location_and_opposite_coplanar() {
        let pln = Plane::xy().offset(5.0);
        assert_eq!(
            pln.intersect_point((2.0, -3.0, 5.0)),
            Some(GeomIntersection::Point(vec3(2.0, -3.0, 5.0)))
        );
        assert!(pln.intersect_point((2.0, -3.0, 5.1)).is_none());

        let aligned_loc = Location::from_pos_quat(
            vec3(1.0, 2.0, 5.0),
            quat_from_intrinsic_xyz_deg(0.0, 0.0, 30.0),
        );
        assert_eq!(
            pln.intersect_location(aligned_loc),
            Some(GeomIntersection::Location(aligned_loc))
        );

        let tilted_loc = Location::from_pos_quat(
            vec3(1.0, 2.0, 5.0),
            quat_from_intrinsic_xyz_deg(45.0, 0.0, 0.0),
        );
        assert_eq!(
            pln.intersect_location(tilted_loc),
            Some(GeomIntersection::Point(vec3(1.0, 2.0, 5.0)))
        );

        let off_loc = Location::from_pos_quat(
            vec3(1.0, 2.0, 6.0),
            quat_from_intrinsic_xyz_deg(0.0, 0.0, 0.0),
        );
        assert!(pln.intersect_location(off_loc).is_none());

        // Coplanar plane with opposite normal still intersects as the plane.
        assert_eq!(
            pln.intersect_plane(-pln),
            Some(GeomIntersection::Plane(pln))
        );

        // Additional PlaneOriginLocator impls (`Pnt3`, `Point3`, `Vector3`, `[f64; 3]`, `&Axis`)
        assert_vec_close(
            pln.shift_origin(Pnt3 {
                x: 4.0,
                y: 6.0,
                z: 5.0,
            })
            .unwrap()
            .origin,
            (4.0, 6.0, 5.0),
            1e-12,
        );
        assert_vec_close(
            pln.shift_origin(Point3::new(-1.0, 2.0, 5.0))
                .unwrap()
                .origin,
            (-1.0, 2.0, 5.0),
            1e-12,
        );
        assert_vec_close(
            pln.shift_origin(Vector3::new(3.0, -2.0, 5.0))
                .unwrap()
                .origin,
            (3.0, -2.0, 5.0),
            1e-12,
        );
        assert_vec_close(
            pln.shift_origin([7.0, 8.0, 5.0]).unwrap().origin,
            (7.0, 8.0, 5.0),
            1e-12,
        );
        let ax_ref = Axis::from_raw_unchecked(vec3(9.0, -4.0, 0.0), vec3(0.0, 0.0, 1.0));
        assert_vec_close(
            pln.shift_origin(ax_ref).unwrap().origin,
            (9.0, -4.0, 5.0),
            1e-12,
        );
    }

    #[test]
    fn occt_kernel_parity_for_transforms_and_distances() {
        use b123d_occt_sys::gp::{
            gp_pln_distance_to_point, gp_pln_signed_distance, gp_trsf_from_ax3_to_ax3,
            gp_trsf_transform_point,
        };

        let global_ax3 = Plane::xy().to_ax3_data();
        let plane = Plane::new((3.0, -2.0, 5.0), Some((2.0, 1.0, -1.0)), (1.0, -3.0, 2.0)).unwrap();
        let plane_ax3 = plane.to_ax3_data();

        // `SetDisplacement(global, plane)` maps local coords in `plane` to global coords,
        // which equals `plane.reverse_transform()`.
        let disp_to_global = gp_trsf_from_ax3_to_ax3(&global_ax3, &plane_ax3).unwrap();
        let rev_trsf = plane.reverse_transform().to_trsf4x4_raw();
        for (a, b) in disp_to_global.m.iter().zip(rev_trsf.m.iter()) {
            assert!(
                (a - b).abs() < 1e-12,
                "reverse_transform mismatch: {a} vs {b}"
            );
        }

        let local_sample = [1.25, -3.5, 2.75];
        let occt_global = gp_trsf_transform_point(&disp_to_global, local_sample).unwrap();
        let rust_global = plane.from_local_coords(local_sample);
        assert_vec_close(
            rust_global,
            (occt_global[0], occt_global[1], occt_global[2]),
            1e-12,
        );

        let dist = gp_pln_distance_to_point(&plane_ax3, occt_global).unwrap();
        let signed = gp_pln_signed_distance(&plane_ax3, occt_global).unwrap();
        assert!((dist - 2.75).abs() < 1e-12);
        assert!((signed - 2.75).abs() < 1e-12);

        let on_plane = plane.from_local_coords((4.0, -2.0, 0.0));
        let dist_zero = gp_pln_distance_to_point(&plane_ax3, on_plane.to_array_raw()).unwrap();
        assert!(dist_zero < 1e-12);
        assert!(plane.contains_point(on_plane, TOLERANCE));
    }
}
