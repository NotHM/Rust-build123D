//! Primitive factory methods on [`Edge`], backed by OCCT 8.0.2.
//!
//! Ports the `Edge.make_*` constructors from upstream
//! `build123d/topology/one_d.py`:
//!
//! - [`Edge::make_line`] and [`Edge::make_line_direction`]
//! - [`Edge::make_mid_way`]
//! - [`Edge::make_circle`] and [`Edge::make_ellipse`]
//! - [`Edge::make_three_point_arc`] and [`Edge::make_tangent_arc`]
//! - [`Edge::make_spline`] (via `geom_points_to_bspline`)
//! - [`Edge::make_bezier`] (single clamped rational/non-rational Bézier span
//!   via `make_bspline_curve`)
//! - [`Edge::make_helix`] (cylindrical and conical sampled B-spline helix)

use std::f64::consts::TAU;

use b123d_core::geometry::{Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::{brep_builder, geom, shape_clean_gordon};

use crate::one_d::mixin_1d::Mixin1D;
use crate::types::Edge;
use b123d_core::enums::PositionMode;

/// Minimum distance between distinct construction points.
const POINT_EPS: f64 = 1e-12;

/// Angular equality tolerance in degrees for detecting full circles/ellipses.
const ANGLE_DEG_EPS: f64 = 1e-9;

/// Maximum number of control points allowed by [`Edge::make_bezier`]
/// (matching upstream build123d / OCCT Bézier limit).
const MAX_BEZIER_POLES: usize = 25;

/// Default approximation tolerance used for [`Edge::make_helix`].
const HELIX_TOL: f64 = 1e-6;

/// Target number of helix samples per revolution.
const HELIX_SAMPLES_PER_TURN: f64 = 64.0;

/// Minimum total number of samples for [`Edge::make_helix`].
const HELIX_MIN_SAMPLES: usize = 32;

/// Maximum total number of samples for [`Edge::make_helix`].
const HELIX_MAX_SAMPLES: usize = 8192;

// ---------------------------------------------------------------------------
// Internal validation & geometry helpers
// ---------------------------------------------------------------------------

#[inline]
fn ensure_finite_scalar(val: f64, name: &str) -> Result<f64> {
    if !val.is_finite() {
        return Err(B123dError::invalid_argument(format!(
            "{name} must be finite, got {val}"
        )));
    }
    Ok(val)
}

#[inline]
fn ensure_positive_scalar(val: f64, name: &str) -> Result<f64> {
    if !val.is_finite() || val <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "{name} must be finite and positive, got {val}"
        )));
    }
    Ok(val)
}

#[inline]
fn ensure_finite_vec(v: Vector, name: &str) -> Result<Vector> {
    if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
        return Err(B123dError::invalid_argument(format!(
            "{name} must have finite coordinates"
        )));
    }
    Ok(v)
}

/// Normalize `angle` into `(0, TAU]` (strictly positive wrap modulo `TAU`).
#[inline]
fn wrap_positive_angle(mut angle: f64, base: f64) -> f64 {
    while angle <= base {
        angle += TAU;
    }
    while angle - base > TAU {
        angle -= TAU;
    }
    angle
}

/// Validate a plane's origin and orthonormal axes for OCCT `gp_Ax2`.
fn validate_plane(plane: &Plane, fn_name: &str) -> Result<(Vector, Vector, Vector, Vector)> {
    let origin = ensure_finite_vec(plane.origin, &format!("{fn_name}: plane.origin"))?;
    let x_dir = ensure_finite_vec(plane.x_dir, &format!("{fn_name}: plane.x_dir"))?
        .try_normalized()
        .map_err(|_| {
            B123dError::invalid_geometry(format!("{fn_name}: plane.x_dir must be non-zero"))
        })?;
    let z_dir = ensure_finite_vec(plane.z_dir, &format!("{fn_name}: plane.z_dir"))?
        .try_normalized()
        .map_err(|_| {
            B123dError::invalid_geometry(format!("{fn_name}: plane.z_dir must be non-zero"))
        })?;
    let y_dir = z_dir.cross(x_dir).try_normalized().map_err(|_| {
        B123dError::invalid_geometry(format!(
            "{fn_name}: plane.x_dir and plane.z_dir must not be parallel"
        ))
    })?;
    // Re-orthogonalize x_dir against z_dir and y_dir for exact gp_Ax2 frame.
    let x_ortho = y_dir.cross(z_dir).normalized();
    Ok((origin, z_dir, x_ortho, y_dir))
}

/// Returns `true` when `[start_deg, end_deg]` denotes a full 360° closed curve
/// (matching upstream `Edge.make_circle` / `Edge.make_ellipse` convention where
/// `start_angle == end_angle` produces the full closed curve).
#[inline]
fn is_full_turn(start_deg: f64, end_deg: f64) -> bool {
    let span = (end_deg - start_deg).abs();
    span <= ANGLE_DEG_EPS || span >= 360.0 - ANGLE_DEG_EPS
}

// ---------------------------------------------------------------------------
// Edge primitive factory methods
// ---------------------------------------------------------------------------

impl Edge {
    /// Create a straight line segment edge from `start` to `end`.
    ///
    /// Mirrors upstream `Edge.make_line`. Fails if either point is non-finite
    /// or the two points coincide.
    pub fn make_line(start: impl VectorLike, end: impl VectorLike) -> Result<Edge> {
        let p1 = ensure_finite_vec(start.to_vector(), "make_line: start")?;
        let p2 = ensure_finite_vec(end.to_vector(), "make_line: end")?;
        if (p2 - p1).length() <= POINT_EPS {
            return Err(B123dError::invalid_geometry(
                "a line requires two distinct points",
            ));
        }
        let raw = brep_builder::make_edge_two_pts(&p1.to_array(), &p2.to_array())
            .map_err(B123dError::occt)?;
        Edge::from_raw_checked(raw)
    }

    /// Create a straight line segment edge starting at `start` and running
    /// `length` units along direction `dir`.
    ///
    /// Negative `length` extends along `-dir`. Fails if `dir` is zero-length or
    /// `length` is zero or non-finite.
    pub fn make_line_direction(
        start: impl VectorLike,
        dir: impl VectorLike,
        length: f64,
    ) -> Result<Edge> {
        let p1 = ensure_finite_vec(start.to_vector(), "make_line_direction: start")?;
        let d_raw = ensure_finite_vec(dir.to_vector(), "make_line_direction: dir")?;
        ensure_finite_scalar(length, "make_line_direction: length")?;
        if length.abs() <= POINT_EPS {
            return Err(B123dError::invalid_geometry(
                "make_line_direction: length must be non-zero",
            ));
        }
        let unit_dir = d_raw.try_normalized().map_err(|_| {
            B123dError::invalid_geometry("make_line_direction: direction must be non-zero")
        })?;
        let p2 = p1 + unit_dir * length;
        Self::make_line(p1, p2)
    }

    /// Create a linear edge running midway between two reference edges `first`
    /// and `second` at fractional blend `middle` (`0.0` = `first`, `0.5` =
    /// halfway, `1.0` = `second`).
    ///
    /// Mirrors upstream `Edge.make_mid_way`: if the two edges run in opposite
    /// directions (`d1 · d2 < 0`), `second`'s endpoints are flipped so the
    /// resulting edge is not twisted/collapsed.
    pub fn make_mid_way(first: &Edge, second: &Edge, middle: f64) -> Result<Edge> {
        ensure_finite_scalar(middle, "make_mid_way: middle")?;
        let f0 = first.position_at(0.0, PositionMode::Parameter)?;
        let f1 = first.position_at(1.0, PositionMode::Parameter)?;
        let s0 = second.position_at(0.0, PositionMode::Parameter)?;
        let s1 = second.position_at(1.0, PositionMode::Parameter)?;

        let flip = (f1 - f0).dot(s1 - s0) < 0.0;
        let (b0, b1) = if flip { (s1, s0) } else { (s0, s1) };

        let m0 = f0 + (b0 - f0) * middle;
        let m1 = f1 + (b1 - f1) * middle;
        Self::make_line(m0, m1)
    }

    /// Create a full circle or counter-clockwise circular arc centered on
    /// `plane.origin` with the given `radius` and angular bounds in degrees.
    ///
    /// When `start_angle_deg == end_angle_deg` (or the angular span is a full
    /// 360°), a closed full circle edge is returned, matching upstream
    /// `Edge.make_circle`.
    pub fn make_circle(
        radius: f64,
        plane: Plane,
        start_angle_deg: f64,
        end_angle_deg: f64,
    ) -> Result<Edge> {
        ensure_positive_scalar(radius, "make_circle: radius")?;
        ensure_finite_scalar(start_angle_deg, "make_circle: start_angle_deg")?;
        ensure_finite_scalar(end_angle_deg, "make_circle: end_angle_deg")?;
        let (origin, z_dir, x_dir, _) = validate_plane(&plane, "make_circle")?;

        let (a1, a2) = if is_full_turn(start_angle_deg, end_angle_deg) {
            (0.0, TAU)
        } else {
            let start = start_angle_deg.to_radians();
            let end = wrap_positive_angle(end_angle_deg.to_radians(), start);
            (start, end)
        };

        let raw = brep_builder::make_edge_circle(
            &origin.to_array(),
            &z_dir.to_array(),
            &x_dir.to_array(),
            radius,
            a1,
            a2,
        )
        .map_err(B123dError::occt)?;
        Edge::from_raw_checked(raw)
    }

    /// Create a full ellipse or counter-clockwise elliptical arc centered on
    /// `plane.origin` with semi-axis `major_r` along `plane.x_dir` and
    /// `minor_r` along `plane.y_dir`, and angular bounds in degrees.
    ///
    /// If `minor_r > major_r`, the local axes are automatically rotated by +90°
    /// and the angular bounds shifted by −90° so OCCT's `major >= minor`
    /// invariant is satisfied while preserving the caller's X/Y radii (matching
    /// upstream `Edge.make_ellipse`).
    pub fn make_ellipse(
        major_r: f64,
        minor_r: f64,
        plane: Plane,
        start_angle_deg: f64,
        end_angle_deg: f64,
    ) -> Result<Edge> {
        ensure_positive_scalar(major_r, "make_ellipse: major_r")?;
        ensure_positive_scalar(minor_r, "make_ellipse: minor_r")?;
        ensure_finite_scalar(start_angle_deg, "make_ellipse: start_angle_deg")?;
        ensure_finite_scalar(end_angle_deg, "make_ellipse: end_angle_deg")?;
        let (origin, z_dir, x_dir, y_dir) = validate_plane(&plane, "make_ellipse")?;

        let (occt_major, occt_minor, eff_x_dir, correction_deg) = if minor_r > major_r {
            // Rotate local X axis onto plane.y_dir (+90° CCW around z_dir).
            (minor_r, major_r, y_dir, 90.0)
        } else {
            (major_r, minor_r, x_dir, 0.0)
        };

        let curve = geom::geom_make_ellipse(
            origin.to_array(),
            z_dir.to_array(),
            eff_x_dir.to_array(),
            occt_major,
            occt_minor,
        )
        .map_err(B123dError::occt)?;

        let (a1, a2) = if is_full_turn(start_angle_deg, end_angle_deg) {
            (0.0, TAU)
        } else {
            let start = (start_angle_deg - correction_deg).to_radians();
            let end = wrap_positive_angle((end_angle_deg - correction_deg).to_radians(), start);
            (start, end)
        };

        let raw = brep_builder::make_edge_from_curve(&curve, a1, a2).map_err(B123dError::occt)?;
        Edge::from_raw_checked(raw)
    }

    /// Create a circular arc passing sequentially through `p1` (start), `p2`
    /// (interior point), and `p3` (end).
    ///
    /// Mirrors upstream `Edge.make_three_point_arc`. Fails if any two points
    /// coincide or the three points are collinear.
    pub fn make_three_point_arc(
        p1: impl VectorLike,
        p2: impl VectorLike,
        p3: impl VectorLike,
    ) -> Result<Edge> {
        let a = ensure_finite_vec(p1.to_vector(), "make_three_point_arc: p1")?;
        let b = ensure_finite_vec(p2.to_vector(), "make_three_point_arc: p2")?;
        let c = ensure_finite_vec(p3.to_vector(), "make_three_point_arc: p3")?;

        let ab = b - a;
        let ac = c - a;
        let ab_len = ab.length();
        let ac_len = ac.length();
        if ab_len <= POINT_EPS || ac_len <= POINT_EPS || (c - b).length() <= POINT_EPS {
            return Err(B123dError::invalid_geometry(
                "make_three_point_arc: points must be pairwise distinct",
            ));
        }

        // n = (b - a) × (c - a) guarantees the arc a -> b -> c is CCW about +z_dir.
        let n_vec = ab.cross(ac);
        let n_len_sq = n_vec.length_squared();
        let n_len = n_len_sq.sqrt();
        if n_len <= POINT_EPS * ab_len * ac_len {
            return Err(B123dError::invalid_geometry(
                "make_three_point_arc: points are collinear",
            ));
        }

        // Exact 3D circumcenter offset from `a`.
        let offset = (ac.cross(n_vec) * ab.length_squared()
            + n_vec.cross(ab) * ac.length_squared())
            * (0.5 / n_len_sq);
        let radius = offset.length();
        if !radius.is_finite() || radius <= POINT_EPS {
            return Err(B123dError::invalid_geometry(
                "make_three_point_arc: degenerate circumcircle radius",
            ));
        }

        let center = a + offset;
        let z_dir = n_vec * (1.0 / n_len);
        let x_dir = (a - center).normalized();
        let y_dir = z_dir.cross(x_dir).normalized();

        let rel_c = c - center;
        let angle_c = wrap_positive_angle(rel_c.dot(y_dir).atan2(rel_c.dot(x_dir)), 0.0);

        let raw = brep_builder::make_edge_circle(
            &center.to_array(),
            &z_dir.to_array(),
            &x_dir.to_array(),
            radius,
            0.0,
            angle_c,
        )
        .map_err(B123dError::occt)?;
        Edge::from_raw_checked(raw)
    }

    /// Create a circular arc starting at `start` with initial tangent direction
    /// `tangent` and ending at `end`.
    ///
    /// Mirrors upstream `Edge.make_tangent_arc`. When `tangent` is parallel to
    /// `end - start` and points in the same direction, returns the exact linear
    /// zero-curvature limit edge from `start` to `end`. Fails if `tangent` is
    /// opposite to the chord or any input is degenerate.
    pub fn make_tangent_arc(
        start: impl VectorLike,
        tangent: impl VectorLike,
        end: impl VectorLike,
    ) -> Result<Edge> {
        let p1 = ensure_finite_vec(start.to_vector(), "make_tangent_arc: start")?;
        let t_raw = ensure_finite_vec(tangent.to_vector(), "make_tangent_arc: tangent")?;
        let p2 = ensure_finite_vec(end.to_vector(), "make_tangent_arc: end")?;

        let chord = p2 - p1;
        let chord_len = chord.length();
        if chord_len <= POINT_EPS {
            return Err(B123dError::invalid_geometry(
                "make_tangent_arc: start and end points must be distinct",
            ));
        }
        let t = t_raw.try_normalized().map_err(|_| {
            B123dError::invalid_geometry("make_tangent_arc: tangent vector must be non-zero")
        })?;

        let n_vec = t.cross(chord);
        let n_len = n_vec.length();
        if n_len <= POINT_EPS * chord_len {
            if t.dot(chord) > 0.0 {
                return Self::make_line(p1, p2);
            }
            return Err(B123dError::invalid_geometry(
                "make_tangent_arc: tangent is antiparallel to chord",
            ));
        }

        let z_dir = n_vec * (1.0 / n_len);
        // Radial vector pointing from p1 toward circle center (always chord·r_dir > 0).
        let r_dir = z_dir.cross(t).normalized();
        let denom = 2.0 * chord.dot(r_dir);
        let radius = chord.length_squared() / denom;
        if !radius.is_finite() || radius <= POINT_EPS {
            return Err(B123dError::invalid_geometry(
                "make_tangent_arc: degenerate arc radius",
            ));
        }

        let center = p1 + r_dir * radius;
        // Local frame: x_dir points from center to p1, so y_dir = z_dir × x_dir = +t.
        let x_dir = -r_dir;
        let y_dir = t;

        let rel_end = p2 - center;
        let angle_end = wrap_positive_angle(rel_end.dot(y_dir).atan2(rel_end.dot(x_dir)), 0.0);

        let raw = brep_builder::make_edge_circle(
            &center.to_array(),
            &z_dir.to_array(),
            &x_dir.to_array(),
            radius,
            0.0,
            angle_end,
        )
        .map_err(B123dError::occt)?;
        Edge::from_raw_checked(raw)
    }

    /// Create a C2 B-spline curve edge approximating the given `points` within
    /// `tol` using OCCT's `GeomAPI_PointsToBSpline` (`geom_points_to_bspline`).
    ///
    /// When `periodic` is `true`, the curve is closed by appending `points[0]`
    /// if the final point does not already lie within `tol` of the first.
    pub fn make_spline<P: VectorLike>(points: &[P], tol: f64, periodic: bool) -> Result<Edge> {
        ensure_positive_scalar(tol, "make_spline: tol")?;
        if points.len() < 2 {
            return Err(B123dError::invalid_argument(
                "make_spline: at least two points are required",
            ));
        }
        if periodic && points.len() < 3 {
            return Err(B123dError::invalid_argument(
                "make_spline: periodic spline requires at least three points",
            ));
        }

        let mut vecs: Vec<Vector> = Vec::with_capacity(points.len() + usize::from(periodic));
        for p in points {
            vecs.push(ensure_finite_vec(p.to_vector(), "make_spline: point")?);
        }

        if periodic {
            let first = vecs[0];
            let last = *vecs.last().expect("points.len() >= 3");
            if (last - first).length() > tol {
                vecs.push(first);
            }
        }

        let mut pts_xyz = Vec::with_capacity(vecs.len() * 3);
        for v in &vecs {
            pts_xyz.push(v.x);
            pts_xyz.push(v.y);
            pts_xyz.push(v.z);
        }

        let deg_max = ((vecs.len() - 1).clamp(1, 8)) as i32;
        let curve =
            geom::geom_points_to_bspline(&pts_xyz, 1, deg_max, tol).map_err(B123dError::occt)?;
        let u1 = geom::geom_curve_first_param(&curve).map_err(B123dError::occt)?;
        let u2 = geom::geom_curve_last_param(&curve).map_err(B123dError::occt)?;

        let raw = brep_builder::make_edge_from_curve(&curve, u1, u2).map_err(B123dError::occt)?;
        Edge::from_raw_checked(raw)
    }

    /// Create a rational (when `weights` is `Some`) or non-rational single-span
    /// Bézier curve edge represented as a clamped `Geom_BSplineCurve` on `[0, 1]`
    /// via `make_bspline_curve`.
    ///
    /// Mirrors upstream `Edge.make_bezier`: requires `2..=25` control points,
    /// and if `weights` is provided its length must match `control_points` with
    /// strictly positive finite entries.
    pub fn make_bezier<P: VectorLike>(
        control_points: &[P],
        weights: Option<&[f64]>,
    ) -> Result<Edge> {
        let n = control_points.len();
        if n < 2 {
            return Err(B123dError::invalid_argument(
                "make_bezier: at least two control points must be provided",
            ));
        }
        if n > MAX_BEZIER_POLES {
            return Err(B123dError::invalid_argument(format!(
                "make_bezier: maximum number of control points is {MAX_BEZIER_POLES}, got {n}"
            )));
        }

        let mut poles_xyz = Vec::with_capacity(n * 3);
        for p in control_points {
            let v = ensure_finite_vec(p.to_vector(), "make_bezier: control_point")?;
            poles_xyz.push(v.x);
            poles_xyz.push(v.y);
            poles_xyz.push(v.z);
        }

        let weights_slice: &[f64] = match weights {
            Some(w) => {
                if w.len() != n {
                    return Err(B123dError::invalid_argument(format!(
                        "make_bezier: expected {n} weights matching control points, got {}",
                        w.len()
                    )));
                }
                for (i, &val) in w.iter().enumerate() {
                    if !val.is_finite() || val <= 0.0 {
                        return Err(B123dError::invalid_argument(format!(
                            "make_bezier: weight[{i}] must be finite and positive, got {val}"
                        )));
                    }
                }
                w
            }
            None => &[],
        };

        // Single clamped Bézier span of degree d = n - 1 on [0.0, 1.0].
        let degree = (n - 1) as i32;
        let knots = [0.0, 1.0];
        let mults = [degree + 1, degree + 1];

        let curve = shape_clean_gordon::make_bspline_curve(
            degree,
            &poles_xyz,
            weights_slice,
            &knots,
            &mults,
            false,
        )
        .map_err(B123dError::occt)?;

        let raw = brep_builder::make_edge_from_curve(&curve, 0.0, 1.0).map_err(B123dError::occt)?;
        Edge::from_raw_checked(raw)
    }

    /// Create a cylindrical (when `angle_deg == 0.0`) or conical helix edge
    /// approximated as a smooth C2 B-spline curve.
    ///
    /// Mirrors upstream `Edge.make_helix`:
    /// - `pitch`: axial distance per full revolution along `dir` (`> 0`).
    /// - `height`: total axial height along `dir` (`> 0`).
    /// - `radius`: starting helix radius at `center` (`> 0`).
    /// - `center`: origin on the helix axis at height `0`.
    /// - `dir`: helix axis direction (non-zero).
    /// - `angle_deg`: conical half-angle in degrees (`(-90, 90)`); `0.0` yields
    ///   a cylindrical helix, positive values flare outward with height.
    /// - `lefthand`: `false` for right-handed (CCW about `+dir`), `true` for
    ///   left-handed (CW about `+dir`).
    pub fn make_helix(
        pitch: f64,
        height: f64,
        radius: f64,
        center: impl VectorLike,
        dir: impl VectorLike,
        angle_deg: f64,
        lefthand: bool,
    ) -> Result<Edge> {
        ensure_positive_scalar(pitch, "make_helix: pitch")?;
        ensure_positive_scalar(height, "make_helix: height")?;
        ensure_positive_scalar(radius, "make_helix: radius")?;
        ensure_finite_scalar(angle_deg, "make_helix: angle_deg")?;
        if angle_deg.abs() >= 90.0 {
            return Err(B123dError::invalid_argument(format!(
                "make_helix: conical angle_deg must be in (-90, 90), got {angle_deg}"
            )));
        }

        let origin = ensure_finite_vec(center.to_vector(), "make_helix: center")?;
        let axis_raw = ensure_finite_vec(dir.to_vector(), "make_helix: dir")?;
        let plane = Plane::from_normal(origin, axis_raw).map_err(|_| {
            B123dError::invalid_geometry("make_helix: axis direction must be non-zero")
        })?;

        let tan_angle = angle_deg.to_radians().tan();
        let end_radius = radius + height * tan_angle;
        if end_radius < 0.0 {
            return Err(B123dError::invalid_geometry(format!(
                "make_helix: conical taper produces negative end radius ({end_radius})"
            )));
        }

        let turns = height / pitch;
        let sign = if lefthand { -1.0 } else { 1.0 };
        let total_angle = sign * TAU * turns;

        let n_samples = ((turns * HELIX_SAMPLES_PER_TURN).ceil() as usize + 1)
            .clamp(HELIX_MIN_SAMPLES, HELIX_MAX_SAMPLES);

        let mut pts_xyz = Vec::with_capacity(n_samples * 3);
        let denom = (n_samples - 1) as f64;
        for i in 0..n_samples {
            let t = (i as f64) / denom;
            let z = t * height;
            let theta = t * total_angle;
            let r = radius + z * tan_angle;
            let p = plane.origin
                + plane.x_dir * (r * theta.cos())
                + plane.y_dir * (r * theta.sin())
                + plane.z_dir * z;
            pts_xyz.push(p.x);
            pts_xyz.push(p.y);
            pts_xyz.push(p.z);
        }

        let curve =
            geom::geom_points_to_bspline(&pts_xyz, 3, 8, HELIX_TOL).map_err(B123dError::occt)?;
        let u1 = geom::geom_curve_first_param(&curve).map_err(B123dError::occt)?;
        let u2 = geom::geom_curve_last_param(&curve).map_err(B123dError::occt)?;

        let raw = brep_builder::make_edge_from_curve(&curve, u1, u2).map_err(B123dError::occt)?;
        Edge::from_raw_checked(raw)
    }
}

// ---------------------------------------------------------------------------
// Unit tests (live OCCT 8.0.2 validation)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    fn assert_vec_close(actual: Vector, expected: Vector, tol: f64, label: &str) {
        let dist = (actual - expected).length();
        assert!(
            dist <= tol,
            "{label}: expected {expected:?}, got {actual:?} (dist = {dist:.3e} > tol = {tol:.3e})"
        );
    }

    fn assert_f64_close(actual: f64, expected: f64, tol: f64, label: &str) {
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "{label}: expected {expected}, got {actual} (diff = {diff:.3e} > tol = {tol:.3e})"
        );
    }

    #[test]
    fn line_and_line_direction_match_geometry() {
        let e = Edge::make_line((1.0, 2.0, 3.0), (4.0, 6.0, 3.0)).unwrap();
        assert_f64_close(e.length().unwrap(), 5.0, 1e-9, "line length");
        assert_vec_close(
            e.start_point().unwrap(),
            Vector::new(1.0, 2.0, 3.0),
            1e-9,
            "line start",
        );
        assert_vec_close(
            e.end_point().unwrap(),
            Vector::new(4.0, 6.0, 3.0),
            1e-9,
            "line end",
        );
        assert!(Edge::make_line((1.0, 1.0, 1.0), (1.0, 1.0, 1.0)).is_err());

        let d = Edge::make_line_direction((0.0, 0.0, 0.0), (0.0, 3.0, 4.0), 10.0).unwrap();
        assert_f64_close(d.length().unwrap(), 10.0, 1e-9, "line_dir length");
        assert_vec_close(
            d.end_point().unwrap(),
            Vector::new(0.0, 6.0, 8.0),
            1e-9,
            "line_dir end",
        );

        let rev = Edge::make_line_direction((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -5.0).unwrap();
        assert_f64_close(rev.length().unwrap(), 5.0, 1e-9, "line_dir negative length");
        assert_vec_close(
            rev.end_point().unwrap(),
            Vector::new(-5.0, 0.0, 0.0),
            1e-9,
            "line_dir negative end",
        );
        assert!(Edge::make_line_direction((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 5.0).is_err());
        assert!(Edge::make_line_direction((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.0).is_err());
    }

    #[test]
    fn mid_way_handles_parallel_and_antiparallel_edges() {
        let e1 = Edge::make_line((0.0, 0.0, 0.0), (10.0, 0.0, 0.0)).unwrap();
        let e2 = Edge::make_line((0.0, 4.0, 0.0), (10.0, 4.0, 0.0)).unwrap();
        let mid = Edge::make_mid_way(&e1, &e2, 0.5).unwrap();
        assert_f64_close(mid.length().unwrap(), 10.0, 1e-9, "mid_way parallel length");
        assert_vec_close(
            mid.start_point().unwrap(),
            Vector::new(0.0, 2.0, 0.0),
            1e-9,
            "mid start",
        );
        assert_vec_close(
            mid.end_point().unwrap(),
            Vector::new(10.0, 2.0, 0.0),
            1e-9,
            "mid end",
        );

        // Reversed second edge must still produce a full-length midline, not a degenerate dot.
        let e2_rev = Edge::make_line((10.0, 4.0, 0.0), (0.0, 4.0, 0.0)).unwrap();
        let mid_rev = Edge::make_mid_way(&e1, &e2_rev, 0.25).unwrap();
        assert_f64_close(
            mid_rev.length().unwrap(),
            10.0,
            1e-9,
            "mid_way reversed length",
        );
        assert_vec_close(
            mid_rev.start_point().unwrap(),
            Vector::new(0.0, 1.0, 0.0),
            1e-9,
            "mid_rev start",
        );
        assert_vec_close(
            mid_rev.end_point().unwrap(),
            Vector::new(10.0, 1.0, 0.0),
            1e-9,
            "mid_rev end",
        );
    }

    #[test]
    fn circle_full_and_partial_arcs() {
        let full = Edge::make_circle(5.0, Plane::XY, 360.0, 360.0).unwrap();
        assert!(full.is_closed().unwrap());
        assert_f64_close(
            full.length().unwrap(),
            2.0 * PI * 5.0,
            1e-7,
            "full circle length",
        );

        let quarter = Edge::make_circle(4.0, Plane::XY, 0.0, 90.0).unwrap();
        assert!(!quarter.is_closed().unwrap());
        assert_f64_close(
            quarter.length().unwrap(),
            2.0 * PI,
            1e-7,
            "quarter arc length",
        );
        assert_vec_close(
            quarter.start_point().unwrap(),
            Vector::new(4.0, 0.0, 0.0),
            1e-9,
            "quarter start",
        );
        assert_vec_close(
            quarter.end_point().unwrap(),
            Vector::new(0.0, 4.0, 0.0),
            1e-9,
            "quarter end",
        );

        let wrapped = Edge::make_circle(3.0, Plane::XZ, 270.0, 90.0).unwrap();
        assert_f64_close(
            wrapped.length().unwrap(),
            PI * 3.0,
            1e-7,
            "wrapped semicircle length",
        );
        assert!(Edge::make_circle(-1.0, Plane::XY, 0.0, 360.0).is_err());
    }

    #[test]
    fn ellipse_full_partial_and_swapped_axes() {
        let a = 10.0_f64;
        let b = 6.0_f64;
        // Ramanujan's approximation (accurate to < 1e-5 for b/a = 0.6).
        let h = ((a - b) * (a - b)) / ((a + b) * (a + b));
        let expected_circ = PI * (a + b) * (1.0 + 3.0 * h / (10.0 + (4.0 - 3.0 * h).sqrt()));

        let full = Edge::make_ellipse(a, b, Plane::XY, 360.0, 360.0).unwrap();
        assert!(full.is_closed().unwrap());
        assert_f64_close(
            full.length().unwrap(),
            expected_circ,
            5e-2,
            "full ellipse circumference",
        );

        let q1 = Edge::make_ellipse(a, b, Plane::XY, 0.0, 90.0).unwrap();
        assert_f64_close(
            q1.length().unwrap(),
            expected_circ * 0.25,
            1e-3,
            "quarter ellipse",
        );
        assert_vec_close(
            q1.start_point().unwrap(),
            Vector::new(a, 0.0, 0.0),
            1e-9,
            "q1 start",
        );
        assert_vec_close(
            q1.end_point().unwrap(),
            Vector::new(0.0, b, 0.0),
            1e-9,
            "q1 end",
        );

        // Swapped axes (x_radius < y_radius): must preserve X=b, Y=a.
        let swapped = Edge::make_ellipse(b, a, Plane::XY, 0.0, 90.0).unwrap();
        assert_f64_close(
            swapped.length().unwrap(),
            expected_circ * 0.25,
            1e-3,
            "swapped quarter ellipse",
        );
        assert_vec_close(
            swapped.start_point().unwrap(),
            Vector::new(b, 0.0, 0.0),
            1e-9,
            "swapped start",
        );
        assert_vec_close(
            swapped.end_point().unwrap(),
            Vector::new(0.0, a, 0.0),
            1e-9,
            "swapped end",
        );
    }

    #[test]
    fn three_point_arc_hits_all_three_points() {
        let p1 = Vector::new(5.0, 0.0, 0.0);
        let p2 = Vector::new(0.0, 5.0, 0.0);
        let p3 = Vector::new(-5.0, 0.0, 0.0);
        let arc = Edge::make_three_point_arc(p1, p2, p3).unwrap();
        assert_f64_close(arc.length().unwrap(), 5.0 * PI, 1e-7, "semicircle length");
        assert_vec_close(arc.start_point().unwrap(), p1, 1e-9, "arc start");
        assert_vec_close(
            arc.position_at(0.5, PositionMode::Parameter).unwrap(),
            p2,
            1e-5,
            "arc mid",
        );
        assert_vec_close(arc.end_point().unwrap(), p3, 1e-9, "arc end");

        // 3D clockwise-looking-from-+Z arc through -Y.
        let q_cw = Edge::make_three_point_arc((2.0, 0.0, 1.0), (0.0, -2.0, 1.0), (-2.0, 0.0, 1.0))
            .unwrap();
        assert_f64_close(
            q_cw.length().unwrap(),
            2.0 * PI,
            1e-7,
            "cw semicircle length",
        );
        assert_vec_close(
            q_cw.position_at(0.5, PositionMode::Parameter).unwrap(),
            Vector::new(0.0, -2.0, 1.0),
            1e-5,
            "cw arc mid",
        );

        assert!(
            Edge::make_three_point_arc((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)).is_err()
        );
    }

    #[test]
    fn tangent_arc_minor_major_and_collinear_limit() {
        let arc =
            Edge::make_tangent_arc((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (4.0, 4.0, 0.0)).unwrap();
        assert_f64_close(
            arc.length().unwrap(),
            2.0 * PI,
            1e-7,
            "quarter tangent arc length",
        );
        assert_vec_close(
            arc.start_point().unwrap(),
            Vector::new(0.0, 0.0, 0.0),
            1e-9,
            "tan start",
        );
        assert_vec_close(
            arc.end_point().unwrap(),
            Vector::new(4.0, 4.0, 0.0),
            1e-9,
            "tan end",
        );
        assert_vec_close(
            arc.tangent_at(0.0, PositionMode::Length).unwrap(),
            Vector::new(0.0, 1.0, 0.0),
            1e-7,
            "tan start tangent",
        );

        // Major arc (270°): start tangent points away from chord projection.
        let major =
            Edge::make_tangent_arc((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)).unwrap();
        assert_f64_close(
            major.length().unwrap(),
            1.5 * PI,
            1e-7,
            "major tangent arc length",
        );
        assert_vec_close(
            major.end_point().unwrap(),
            Vector::new(0.0, -1.0, 0.0),
            1e-9,
            "major end",
        );

        // Forward-collinear tangent reduces cleanly to a straight line.
        let straight =
            Edge::make_tangent_arc((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (7.0, 0.0, 0.0)).unwrap();
        assert_f64_close(
            straight.length().unwrap(),
            7.0,
            1e-9,
            "collinear tangent line",
        );

        // Opposite tangent is rejected.
        assert!(
            Edge::make_tangent_arc((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (5.0, 0.0, 0.0)).is_err()
        );
    }

    #[test]
    fn spline_open_and_periodic() {
        let pts = [
            (0.0, 0.0, 0.0),
            (2.0, 3.0, 0.0),
            (5.0, 1.0, 0.0),
            (8.0, 4.0, 0.0),
        ];
        let open = Edge::make_spline(&pts, 1e-4, false).unwrap();
        assert_vec_close(
            open.start_point().unwrap(),
            Vector::new(0.0, 0.0, 0.0),
            1e-3,
            "spline start",
        );
        assert_vec_close(
            open.end_point().unwrap(),
            Vector::new(8.0, 4.0, 0.0),
            1e-3,
            "spline end",
        );
        assert!(open.length().unwrap() > Vector::new(8.0, 4.0, 0.0).length());

        let loop_pts = [
            (5.0, 0.0, 0.0),
            (0.0, 5.0, 0.0),
            (-5.0, 0.0, 0.0),
            (0.0, -5.0, 0.0),
        ];
        let closed = Edge::make_spline(&loop_pts, 1e-4, true).unwrap();
        assert_vec_close(
            closed.start_point().unwrap(),
            closed.end_point().unwrap(),
            1e-3,
            "periodic spline closure",
        );

        let two = Edge::make_spline(&[(0.0, 0.0, 0.0), (3.0, 4.0, 0.0)], 1e-5, false).unwrap();
        assert_f64_close(two.length().unwrap(), 5.0, 1e-4, "2-point spline length");
        assert!(Edge::make_spline(&[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], 1e-4, true).is_err());
    }

    #[test]
    fn bezier_non_rational_and_rational_quarter_circle() {
        let poles = [
            (0.0, 0.0, 0.0),
            (1.0, 3.0, 0.0),
            (3.0, 3.0, 0.0),
            (4.0, 0.0, 0.0),
        ];
        let bez = Edge::make_bezier(&poles, None).unwrap();
        assert_vec_close(
            bez.start_point().unwrap(),
            Vector::new(0.0, 0.0, 0.0),
            1e-9,
            "bez start",
        );
        assert_vec_close(
            bez.end_point().unwrap(),
            Vector::new(4.0, 0.0, 0.0),
            1e-9,
            "bez end",
        );
        // Midpoint of symmetric cubic Bezier: (0 + 3*1 + 3*3 + 4)/8 = 2.0, (0 + 9 + 9 + 0)/8 = 2.25.
        assert_vec_close(
            bez.position_at(0.5, PositionMode::Parameter).unwrap(),
            Vector::new(2.0, 2.25, 0.0),
            1e-4,
            "cubic bezier midpoint",
        );

        // Exact rational quadratic Bezier quarter-circle of radius R = 5 with w = [1, sqrt(2)/2, 1].
        let r = 5.0_f64;
        let q_poles = [(r, 0.0, 0.0), (r, r, 0.0), (0.0, r, 0.0)];
        let q_weights = [1.0, std::f64::consts::FRAC_1_SQRT_2, 1.0];
        let q_circ = Edge::make_bezier(&q_poles, Some(&q_weights)).unwrap();
        assert_f64_close(
            q_circ.length().unwrap(),
            0.5 * PI * r,
            1e-5,
            "rational bezier quarter circle",
        );
        assert_vec_close(
            q_circ.position_at(0.5, PositionMode::Parameter).unwrap(),
            Vector::new(
                r * std::f64::consts::FRAC_1_SQRT_2,
                r * std::f64::consts::FRAC_1_SQRT_2,
                0.0,
            ),
            1e-4,
            "rational bezier midpoint on circle",
        );

        assert!(Edge::make_bezier(&poles, Some(&[1.0, 1.0])).is_err());
        assert!(Edge::make_bezier(&poles, Some(&[1.0, 0.0, 1.0, 1.0])).is_err());
    }

    #[test]
    fn helix_cylindrical_lefthand_and_conical() {
        let pitch = 4.0_f64;
        let height = 12.0_f64; // 3 full turns
        let radius = 5.0_f64;
        let turns = height / pitch;
        let expected_len = turns * ((TAU * radius).hypot(pitch));

        let rh = Edge::make_helix(
            pitch,
            height,
            radius,
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            0.0,
            false,
        )
        .unwrap();
        assert_f64_close(
            rh.length().unwrap(),
            expected_len,
            1e-3,
            "cylindrical helix length",
        );
        assert_vec_close(
            rh.start_point().unwrap(),
            Vector::new(radius, 0.0, 0.0),
            1e-4,
            "helix start",
        );
        assert_vec_close(
            rh.end_point().unwrap(),
            Vector::new(radius, 0.0, height),
            1e-4,
            "helix end",
        );
        // Right-handed starts moving toward +Y.
        let t0 = rh.tangent_at(0.0, PositionMode::Length).unwrap();
        assert!(
            t0.y > 0.0,
            "right-handed helix must have +Y initial tangent, got {t0:?}"
        );

        let lh = Edge::make_helix(
            pitch,
            height,
            radius,
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            0.0,
            true,
        )
        .unwrap();
        assert_f64_close(
            lh.length().unwrap(),
            expected_len,
            1e-3,
            "lefthand helix length",
        );
        let t0_lh = lh.tangent_at(0.0, PositionMode::Length).unwrap();
        assert!(
            t0_lh.y < 0.0,
            "left-handed helix must have -Y initial tangent, got {t0_lh:?}"
        );

        // Conical helix flaring outward by 15°.
        let angle = 15.0_f64;
        let conical = Edge::make_helix(
            pitch,
            height,
            radius,
            (1.0, 2.0, 3.0),
            (0.0, 0.0, 1.0),
            angle,
            false,
        )
        .unwrap();
        let expected_end_r = radius + height * angle.to_radians().tan();
        assert_vec_close(
            conical.start_point().unwrap(),
            Vector::new(1.0 + radius, 2.0, 3.0),
            1e-4,
            "conical start",
        );
        assert_vec_close(
            conical.end_point().unwrap(),
            Vector::new(1.0 + expected_end_r, 2.0, 3.0 + height),
            1e-4,
            "conical end",
        );
        assert!(conical.length().unwrap() > expected_len);

        // Negative taper that crosses zero radius must fail cleanly.
        assert!(Edge::make_helix(
            2.0,
            10.0,
            1.0,
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            -45.0,
            false
        )
        .is_err());
    }
}
