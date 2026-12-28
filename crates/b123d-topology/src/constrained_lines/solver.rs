//! Concrete 2D geometric constraint solver implementing [`ConstrainedSolver`]
//! over arbitrary working [`Plane`] frames.
//!
//! Covers all 2D tangent line and arc/circle constraint families from upstream
//! `build123d/topology/constrained_lines.py`:
//!
//! - **Lines**:
//!   - [`LineConstraint::TwoTangents`] (`Geom2dGcc_Lin2d2Tan`)
//!   - [`LineConstraint::TangentAngle`] (`Geom2dGcc_Lin2dTanObl` equivalent)
//!   - [`LineConstraint::TangentDirection`] (oriented tangent line to explicit direction)
//! - **Arcs & Circles**:
//!   - [`ArcConstraint::TwoTangentsRadius`] (`Geom2dGcc_Circ2d2TanRad`)
//!   - [`ArcConstraint::TwoTangentsCenterOn`] (`Geom2dGcc_Circ2d2TanOn` equivalent)
//!   - [`ArcConstraint::ThreeTangents`] (`Geom2dGcc_Circ2d3Tan`)
//!   - [`ArcConstraint::TangentCenter`] (`Geom2dGcc_Circ2dTanCen` equivalent)
//!   - [`ArcConstraint::TangentCenterOnRadius`] (`Geom2dGcc_Circ2dTanOnRad` equivalent)
//!
//! Delegates OCCT `Geom2dGcc` calls, plane projections, periodic parameter
//! normalization, tangency filtering, and proximity selection to the helpers in
//! [`super`]. Analytic closed-form solvers handle exact line/circle/point
//! configurations for the four constraint families not yet exposed in the C++
//! `cxx` bridge, paired with dense sampling + Brent root-finding for general
//! curves (ellipses, B-splines, and circular loci).

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use b123d_core::enums::GeomType;
use b123d_core::geometry::{Plane, Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::common::OcctGeomCurve;
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::geom;

use super::{
    axis_to_2d_curve_in_plane, circle_2d_sagitta_arcs_in_plane, circle_2d_to_edge_in_plane,
    edge_to_2d_curve_in_plane, forward_delta, gcc_circ2d_2tan_rad_curve_point,
    gcc_circ2d_2tan_rad_curves, gcc_circ2d_2tan_rad_points, gcc_circ2d_3tan_1curve_2points,
    gcc_circ2d_3tan_2curves_point, gcc_circ2d_3tan_3points, gcc_circ2d_3tan_curves,
    gcc_lin2d_2tan_curve_point, gcc_lin2d_2tan_curves, gcc_line_solution_to_constrained,
    gcc_position, norm_on_period, segment_2d_to_edge_in_plane, tangency_matches, ArcConstraint,
    ConstrainedCircleSolution, ConstrainedLineSolution, ConstrainedSolver, ConstraintTarget,
    GccCirc2dSolution, GccLine2dSolution, LineConstraint, PlanarFrame, ProjectedCurve2d,
    QualifiedTarget, Sagitta, SolverOptions, Tangency, TangencyContact,
};

/// Number of uniform samples used for bracketing roots on general curves.
const GENERAL_SAMPLES: usize = 512;

/// Maximum Brent root-finding iterations per bracket.
const BRENT_MAX_ITER: usize = 100;

/// Relative convergence tolerance for Brent root-finding.
const BRENT_TOL: f64 = 1e-12;

// ---------------------------------------------------------------------------
// Public Solver Type & Free Convenience Helpers
// ---------------------------------------------------------------------------

/// Concrete [`ConstrainedSolver`] covering all 2D tangent line and arc/circle
/// constraints on arbitrary right-handed [`Plane`]s.
#[derive(Clone, Copy, Debug, Default)]
pub struct DefaultConstrainedSolver;

impl DefaultConstrainedSolver {
    /// Construct a new [`DefaultConstrainedSolver`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl ConstrainedSolver for DefaultConstrainedSolver {
    fn solve_line(
        &self,
        constraint: &LineConstraint,
        options: SolverOptions,
    ) -> Result<Vec<ConstrainedLineSolution>> {
        options.validate()?;
        match constraint {
            LineConstraint::TwoTangents { first, second } => {
                solve_2tan_lines(first, second, options)
            }
            LineConstraint::TangentAngle {
                tangent,
                reference,
                angle_rad,
            } => {
                let frame = options.planar_frame()?;
                let (ref_origin, ref_dir) = frame.project_axis(*reference)?;
                let (sin_a, cos_a) = angle_rad.sin_cos();
                let target_dir = [
                    ref_dir[0] * cos_a - ref_dir[1] * sin_a,
                    ref_dir[0] * sin_a + ref_dir[1] * cos_a,
                ];
                solve_tan_oriented_lines(tangent, ref_origin, ref_dir, target_dir, options)
            }
            LineConstraint::TangentDirection {
                tangent,
                reference,
                direction,
            } => {
                let frame = options.planar_frame()?;
                let (ref_origin, ref_dir) = frame.project_axis(*reference)?;
                let target_dir = frame.project_direction(*direction)?;
                solve_tan_oriented_lines(tangent, ref_origin, ref_dir, target_dir, options)
            }
        }
    }

    fn solve_arc(
        &self,
        constraint: &ArcConstraint,
        options: SolverOptions,
    ) -> Result<Vec<ConstrainedCircleSolution>> {
        options.validate()?;
        match constraint {
            ArcConstraint::TwoTangentsRadius {
                first,
                second,
                radius,
                sagitta,
                arc_ends,
            } => solve_2tan_rad_arcs(first, second, *radius, *sagitta, *arc_ends, options),
            ArcConstraint::TwoTangentsCenterOn {
                first,
                second,
                center_on,
                sagitta,
                arc_ends,
            } => solve_2tan_center_on_arcs(first, second, center_on, *sagitta, *arc_ends, options),
            ArcConstraint::ThreeTangents {
                first,
                second,
                third,
                sagitta,
                arc_ends,
            } => solve_3tan_arcs(first, second, third, *sagitta, *arc_ends, options),
            ArcConstraint::TangentCenter { tangent, center } => {
                solve_tan_center_circles(tangent, *center, options)
            }
            ArcConstraint::TangentCenterOnRadius {
                tangent,
                center_on,
                radius,
            } => solve_tan_center_on_radius_circles(tangent, center_on, *radius, options),
        }
    }
}

/// Solve a 2D line constraint using [`DefaultConstrainedSolver`].
#[inline]
pub fn solve_line_constraint(
    constraint: &LineConstraint,
    options: SolverOptions,
) -> Result<Vec<ConstrainedLineSolution>> {
    DefaultConstrainedSolver.solve_line(constraint, options)
}

/// Solve a 2D arc or circle constraint using [`DefaultConstrainedSolver`].
#[inline]
pub fn solve_arc_constraint(
    constraint: &ArcConstraint,
    options: SolverOptions,
) -> Result<Vec<ConstrainedCircleSolution>> {
    DefaultConstrainedSolver.solve_arc(constraint, options)
}

/// Filter [`ConstrainedLineSolution`]s to those matching `expected` positional
/// [`Tangency`] qualifiers.
pub fn filter_line_solutions_by_tangency(
    solutions: &[ConstrainedLineSolution],
    expected: &[Tangency],
) -> Vec<ConstrainedLineSolution> {
    if expected.is_empty() {
        return solutions.to_vec();
    }
    solutions
        .iter()
        .filter(|sol| sol.matches_tangencies(expected))
        .cloned()
        .collect()
}

/// Filter [`ConstrainedCircleSolution`]s to those matching `expected`
/// positional [`Tangency`] qualifiers.
pub fn filter_arc_solutions_by_tangency(
    solutions: &[ConstrainedCircleSolution],
    expected: &[Tangency],
) -> Vec<ConstrainedCircleSolution> {
    if expected.is_empty() {
        return solutions.to_vec();
    }
    solutions
        .iter()
        .filter(|sol| sol.matches_tangencies(expected))
        .cloned()
        .collect()
}

/// Pick the [`ConstrainedLineSolution`] closest to `reference` in 3D.
pub fn pick_closest_line(
    solutions: &[ConstrainedLineSolution],
    reference: impl VectorLike,
) -> Option<&ConstrainedLineSolution> {
    let ref_pt = reference.to_vector();
    solutions
        .iter()
        .filter_map(|sol| {
            let d = sol.distance_to_point(ref_pt);
            d.is_finite().then_some((sol, d))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(sol, _)| sol)
}

/// Pick the [`ConstrainedCircleSolution`] closest to `reference` in 3D.
pub fn pick_closest_arc(
    solutions: &[ConstrainedCircleSolution],
    reference: impl VectorLike,
) -> Option<&ConstrainedCircleSolution> {
    let ref_pt = reference.to_vector();
    solutions
        .iter()
        .filter_map(|sol| {
            let d = sol.distance_to_point(ref_pt);
            d.is_finite().then_some((sol, d))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(sol, _)| sol)
}

/// Solve a line constraint and return the solution closest to `reference`.
pub fn solve_closest_line(
    constraint: &LineConstraint,
    options: SolverOptions,
    reference: impl VectorLike,
) -> Result<ConstrainedLineSolution> {
    let sols = solve_line_constraint(constraint, options)?;
    pick_closest_line(&sols, reference)
        .cloned()
        .ok_or_else(|| B123dError::invalid_geometry("no constrained line solution found"))
}

/// Solve an arc/circle constraint and return the solution closest to `reference`.
pub fn solve_closest_arc(
    constraint: &ArcConstraint,
    options: SolverOptions,
    reference: impl VectorLike,
) -> Result<ConstrainedCircleSolution> {
    let sols = solve_arc_constraint(constraint, options)?;
    pick_closest_arc(&sols, reference)
        .cloned()
        .ok_or_else(|| B123dError::invalid_geometry("no constrained arc solution found"))
}

// ---------------------------------------------------------------------------
// 2D Math Primitives & Brent Root Finder
// ---------------------------------------------------------------------------

#[inline]
fn dist2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

#[inline]
fn dot2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

#[inline]
fn cross2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

#[inline]
fn left_normal(d: [f64; 2]) -> [f64; 2] {
    [-d[1], d[0]]
}

#[inline]
fn norm2d(v: [f64; 2], tol: f64) -> Option<[f64; 2]> {
    let len = v[0].hypot(v[1]);
    if !len.is_finite() || len <= tol {
        None
    } else {
        Some([v[0] / len, v[1] / len])
    }
}

/// Intersect two infinite 2D lines `(o1, d1)` and `(o2, d2)`.
fn intersect_lines_2d(
    o1: [f64; 2],
    d1: [f64; 2],
    o2: [f64; 2],
    d2: [f64; 2],
    tol: f64,
) -> Option<[f64; 2]> {
    let denom = cross2d(d1, d2);
    if denom.abs() <= tol {
        return None;
    }
    let diff = [o2[0] - o1[0], o2[1] - o1[1]];
    let t = cross2d(diff, d2) / denom;
    let p = [o1[0] + t * d1[0], o1[1] + t * d1[1]];
    (p[0].is_finite() && p[1].is_finite()).then_some(p)
}

/// Intersect infinite 2D line `(o, unit_d)` with circle `(center, radius)`.
fn intersect_line_circle_2d(
    o: [f64; 2],
    d: [f64; 2],
    center: [f64; 2],
    radius: f64,
    tol: f64,
) -> Vec<[f64; 2]> {
    let oc = [o[0] - center[0], o[1] - center[1]];
    let b = dot2d(oc, d);
    let c = dot2d(oc, oc) - radius * radius;
    let disc = b * b - c;
    let eps = tol * radius.max(1.0) * 4.0;
    if disc < -eps {
        return Vec::new();
    }
    if disc <= eps {
        let t = -b;
        return vec![[o[0] + t * d[0], o[1] + t * d[1]]];
    }
    let root = disc.sqrt();
    vec![
        [o[0] + (-b - root) * d[0], o[1] + (-b - root) * d[1]],
        [o[0] + (-b + root) * d[0], o[1] + (-b + root) * d[1]],
    ]
}

/// Intersect two 2D circles `(c1, r1)` and `(c2, r2)`.
fn intersect_circles_2d(c1: [f64; 2], r1: f64, c2: [f64; 2], r2: f64, tol: f64) -> Vec<[f64; 2]> {
    let dx = c2[0] - c1[0];
    let dy = c2[1] - c1[1];
    let d = dx.hypot(dy);
    if d <= tol {
        return Vec::new();
    }
    let eps = tol * 4.0;
    if d > r1 + r2 + eps || d < (r1 - r2).abs() - eps {
        return Vec::new();
    }
    let a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d);
    let h_sq = r1 * r1 - a * a;
    let ux = dx / d;
    let uy = dy / d;
    let mid = [c1[0] + a * ux, c1[1] + a * uy];
    if h_sq <= eps * r1.max(1.0) {
        return vec![mid];
    }
    let h = h_sq.sqrt();
    vec![
        [mid[0] - h * uy, mid[1] + h * ux],
        [mid[0] + h * uy, mid[1] - h * ux],
    ]
}

/// Solve real roots of `a * x^2 + b * x + c = 0`.
fn solve_quadratic_real(a: f64, b: f64, c: f64, tol: f64) -> Vec<f64> {
    if a.abs() <= tol * 1e-3 {
        if b.abs() <= tol * 1e-3 {
            return Vec::new();
        }
        return vec![-c / b];
    }
    let disc = b * b - 4.0 * a * c;
    let scale = (b * b).max((4.0 * a * c).abs()).max(1.0);
    if disc < -tol * scale {
        return Vec::new();
    }
    if disc <= tol * scale {
        return vec![-b / (2.0 * a)];
    }
    let root = disc.sqrt();
    vec![(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)]
}

/// Brent's root-finding algorithm on a sign-changing bracket `[a, b]`.
fn brent_root<F: Fn(f64) -> Option<f64>>(mut a: f64, mut b: f64, f: &F, tol: f64) -> Option<f64> {
    let mut fa = f(a)?;
    let mut fb = f(b)?;
    if fa.abs() <= tol {
        return Some(a);
    }
    if fb.abs() <= tol {
        return Some(b);
    }
    if fa * fb > 0.0 {
        return None;
    }

    let mut c = a;
    let mut fc = fa;
    let mut d = b - a;
    let mut e = d;

    for _ in 0..BRENT_MAX_ITER {
        if fb * fc > 0.0 {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * tol;
        let xm = 0.5 * (c - b);
        if xm.abs() <= tol1 || fb.abs() <= tol * 1e-2 {
            return Some(b);
        }
        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (p, q) = if (a - c).abs() < f64::EPSILON {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q1 = fa / fc;
                let r = fb / fc;
                (
                    s * (2.0 * xm * q1 * (q1 - r) - (b - a) * (r - 1.0)),
                    (q1 - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };
            let (p, q) = if p > 0.0 { (p, -q) } else { (-p, q) };
            if 2.0 * p < (3.0 * xm * q - (tol1 * q).abs()).min((e * q).abs()) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a = b;
        fa = fb;
        if d.abs() > tol1 {
            b += d;
        } else {
            b += if xm >= 0.0 { tol1 } else { -tol1 };
        }
        fb = f(b)?;
    }
    Some(b)
}

/// Golden-section minimizer of `|f(x)|` over `[a, b]` to locate tangent double roots.
fn refine_abs_min<F: Fn(f64) -> Option<f64>>(mut a: f64, mut b: f64, f: &F) -> Option<(f64, f64)> {
    const PHI_INV: f64 = 0.618_033_988_749_895;
    let mut x1 = b - PHI_INV * (b - a);
    let mut x2 = a + PHI_INV * (b - a);
    let mut f1 = f(x1)?.abs();
    let mut f2 = f(x2)?.abs();

    for _ in 0..80 {
        if (b - a).abs() <= BRENT_TOL * (1.0 + a.abs().max(b.abs())) {
            break;
        }
        if f1 < f2 {
            b = x2;
            x2 = x1;
            f2 = f1;
            x1 = b - PHI_INV * (b - a);
            f1 = f(x1)?.abs();
        } else {
            a = x1;
            x1 = x2;
            f1 = f2;
            x2 = a + PHI_INV * (b - a);
            f2 = f(x2)?.abs();
        }
    }
    if f1 <= f2 {
        Some((x1, f1))
    } else {
        Some((x2, f2))
    }
}

/// Find all roots of a scalar residual `f` over `[s_min, s_max]` via uniform
/// sampling + Brent sign-change refinement + golden-section tangent-root check.
fn find_roots_1d<F: Fn(f64) -> Option<f64>>(
    s_min: f64,
    s_max: f64,
    samples: usize,
    f: &F,
    tol: f64,
) -> Vec<f64> {
    if !s_min.is_finite() || !s_max.is_finite() || s_max <= s_min {
        return Vec::new();
    }
    let n = samples.max(16);
    let ds = (s_max - s_min) / n as f64;
    let mut xs = Vec::with_capacity(n + 1);
    let mut ys = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let s = s_min + i as f64 * ds;
        xs.push(s);
        ys.push(f(s));
    }

    let mut roots = Vec::new();
    let root_tol = BRENT_TOL.min(tol * 1e-3).max(1e-13);

    for i in 0..n {
        let (Some(y0), Some(y1)) = (ys[i], ys[i + 1]) else {
            continue;
        };
        if y0.abs() <= root_tol {
            roots.push(xs[i]);
        } else if y0 * y1 < 0.0 {
            if let Some(r) = brent_root(xs[i], xs[i + 1], f, root_tol) {
                roots.push(r);
            }
        } else if i > 0 {
            if let Some(y_prev) = ys[i - 1] {
                // Local minimum of |f| might touch zero without changing sign.
                if y0.abs() <= y_prev.abs() && y0.abs() <= y1.abs() && y0.abs() < 0.25 {
                    if let Some((s_min_pt, f_abs)) = refine_abs_min(xs[i - 1], xs[i + 1], f) {
                        if f_abs <= tol * 10.0 {
                            roots.push(s_min_pt);
                        }
                    }
                }
            }
        }
    }
    if let Some(y_last) = ys[n] {
        if y_last.abs() <= root_tol {
            roots.push(xs[n]);
        }
    }

    roots.sort_by(f64::total_cmp);
    let dedup_eps = (s_max - s_min) * 1e-8;
    let mut unique: Vec<f64> = Vec::with_capacity(roots.len());
    for r in roots {
        if unique
            .last()
            .is_none_or(|&prev| (r - prev).abs() > dedup_eps)
        {
            unique.push(r);
        }
    }
    unique
}

// ---------------------------------------------------------------------------
// Projected 2D Target Representation
// ---------------------------------------------------------------------------

enum Target2d {
    Point([f64; 2]),
    Line {
        origin: [f64; 2],
        dir: [f64; 2],
        p_start: [f64; 2],
        p_end: [f64; 2],
        projected: ProjectedCurve2d,
        is_unbounded: bool,
    },
    Circle {
        center: [f64; 2],
        radius: f64,
        x_dir: [f64; 2],
        angle_start: f64,
        angle_span: f64, // positive signed CCW span when ccw=true; negative when ccw=false
        is_full: bool,
        projected: ProjectedCurve2d,
    },
    Curve {
        projected: ProjectedCurve2d,
        curve_3d: UniquePtr<OcctGeomCurve>,
        frame: PlanarFrame,
    },
}

impl Target2d {
    fn from_constraint(target: &ConstraintTarget, frame: &PlanarFrame) -> Result<Self> {
        match target {
            ConstraintTarget::Point(pt) => Ok(Self::Point(frame.project_point(*pt))),
            ConstraintTarget::Axis(ax) => {
                let (origin, dir) = frame.project_axis(*ax)?;
                let projected = axis_to_2d_curve_in_plane(ax, &frame.plane)?;
                Ok(Self::Line {
                    origin,
                    dir,
                    p_start: origin,
                    p_end: [origin[0] + dir[0], origin[1] + dir[1]],
                    projected,
                    is_unbounded: true,
                })
            }
            ConstraintTarget::Curve(edge) => {
                let occt_edge = edge.try_as_occt()?;
                let projected = edge_to_2d_curve_in_plane(edge, &frame.plane)?;
                let curve_3d = geom::edge_geom_curve(occt_edge).map_err(B123dError::occt)?;
                let [u0, u1] = geom::edge_curve_bounds(occt_edge).map_err(B123dError::occt)?;
                let (first, last) = if u0 <= u1 { (u0, u1) } else { (u1, u0) };

                match projected.curve_type {
                    GeomType::Line => {
                        let p0_3d =
                            geom::geom_curve_value(&curve_3d, first).map_err(B123dError::occt)?;
                        let p1_3d =
                            geom::geom_curve_value(&curve_3d, last).map_err(B123dError::occt)?;
                        let p_start = frame.project_point(p0_3d);
                        let p_end = frame.project_point(p1_3d);
                        let d_vec = [p_end[0] - p_start[0], p_end[1] - p_start[1]];
                        let dir = norm2d(d_vec, frame.tolerance).ok_or_else(|| {
                            B123dError::invalid_geometry(
                                "line Edge projects to a degenerate point in working plane",
                            )
                        })?;
                        Ok(Self::Line {
                            origin: p_start,
                            dir,
                            p_start,
                            p_end,
                            projected,
                            is_unbounded: false,
                        })
                    }
                    GeomType::Circle => {
                        // Recover exact 2D circle geometry from 3 orthogonal points on Geom_Circle.
                        let p0_3d =
                            geom::geom_curve_value(&curve_3d, 0.0).map_err(B123dError::occt)?;
                        let p90_3d = geom::geom_curve_value(&curve_3d, FRAC_PI_2)
                            .map_err(B123dError::occt)?;
                        let p180_3d =
                            geom::geom_curve_value(&curve_3d, PI).map_err(B123dError::occt)?;
                        let p0 = frame.project_point(p0_3d);
                        let p90 = frame.project_point(p90_3d);
                        let p180 = frame.project_point(p180_3d);

                        let center = [0.5 * (p0[0] + p180[0]), 0.5 * (p0[1] + p180[1])];
                        let v0 = [p0[0] - center[0], p0[1] - center[1]];
                        let v90 = [p90[0] - center[0], p90[1] - center[1]];
                        let radius = v0[0].hypot(v0[1]);
                        let r90 = v90[0].hypot(v90[1]);
                        let is_planar_circle = radius > frame.tolerance
                            && (r90 - radius).abs() <= 1e-5 * radius.max(1.0)
                            && dot2d(v0, v90).abs() <= 1e-5 * radius * radius.max(1.0);

                        if is_planar_circle {
                            let x_dir = [v0[0] / radius, v0[1] / radius];
                            let y_dir = left_normal(x_dir);
                            let angle_of = |pt: [f64; 2]| -> f64 {
                                let dv = [pt[0] - center[0], pt[1] - center[1]];
                                let cy = dot2d(dv, y_dir);
                                let cx = dot2d(dv, x_dir);
                                cy.atan2(cx)
                            };
                            let span_abs = (last - first).abs();
                            let is_full = span_abs >= TAU - 1e-9;
                            let (angle_start, angle_span) = if is_full {
                                (0.0, TAU)
                            } else {
                                let pf = frame.project_point(
                                    geom::geom_curve_value(&curve_3d, first)
                                        .map_err(B123dError::occt)?,
                                );
                                let pm = frame.project_point(
                                    geom::geom_curve_value(&curve_3d, 0.5 * (first + last))
                                        .map_err(B123dError::occt)?,
                                );
                                let pl = frame.project_point(
                                    geom::geom_curve_value(&curve_3d, last)
                                        .map_err(B123dError::occt)?,
                                );
                                let af = angle_of(pf);
                                let am = angle_of(pm);
                                let al = angle_of(pl);
                                let fwd_fl = forward_delta(af, al, 0.0, TAU, 1e-12);
                                let fwd_fm = forward_delta(af, am, 0.0, TAU, 1e-12);
                                if fwd_fm <= fwd_fl + 1e-9 {
                                    (af, fwd_fl)
                                } else {
                                    (af, -(TAU - fwd_fl))
                                }
                            };
                            Ok(Self::Circle {
                                center,
                                radius,
                                x_dir,
                                angle_start,
                                angle_span,
                                is_full,
                                projected,
                            })
                        } else {
                            Ok(Self::Curve {
                                projected,
                                curve_3d,
                                frame: *frame,
                            })
                        }
                    }
                    _ => Ok(Self::Curve {
                        projected,
                        curve_3d,
                        frame: *frame,
                    }),
                }
            }
        }
    }

    fn is_point(&self) -> bool {
        matches!(self, Self::Point(_))
    }

    fn as_point(&self) -> Option<[f64; 2]> {
        match self {
            Self::Point(p) => Some(*p),
            _ => None,
        }
    }

    fn projected(&self) -> Option<&ProjectedCurve2d> {
        match self {
            Self::Point(_) => None,
            Self::Line { projected, .. }
            | Self::Circle { projected, .. }
            | Self::Curve { projected, .. } => Some(projected),
        }
    }

    fn anchor_and_radius(&self) -> ([f64; 2], f64) {
        match self {
            Self::Point(p) => (*p, 1.0),
            Self::Line { p_start, p_end, .. } => (
                [0.5 * (p_start[0] + p_end[0]), 0.5 * (p_start[1] + p_end[1])],
                dist2d(*p_start, *p_end).max(1.0),
            ),
            Self::Circle { center, radius, .. } => (*center, *radius),
            Self::Curve {
                projected,
                curve_3d,
                frame,
            } => {
                let mid = projected.mid_param();
                let pt = geom::geom_curve_value(curve_3d, mid)
                    .map(|p| frame.project_point(p))
                    .unwrap_or([0.0, 0.0]);
                (pt, 10.0)
            }
        }
    }

    /// Test whether a 2D point lies on this target within its trimmed bounds.
    fn point_in_trim(&self, pt: [f64; 2], tol: f64) -> bool {
        match self {
            Self::Point(p) => dist2d(pt, *p) <= tol,
            Self::Line {
                origin,
                dir,
                p_start,
                p_end,
                is_unbounded,
                ..
            } => {
                let n = left_normal(*dir);
                let perp = dot2d([pt[0] - origin[0], pt[1] - origin[1]], n).abs();
                if perp > tol * 4.0 {
                    return false;
                }
                if *is_unbounded {
                    return true;
                }
                let seg = [p_end[0] - p_start[0], p_end[1] - p_start[1]];
                let seg_len = seg[0].hypot(seg[1]);
                if seg_len <= tol {
                    return dist2d(pt, *p_start) <= tol;
                }
                let proj = dot2d([pt[0] - p_start[0], pt[1] - p_start[1]], seg) / seg_len;
                proj >= -tol && proj <= seg_len + tol
            }
            Self::Circle {
                center,
                radius,
                x_dir,
                angle_start,
                angle_span,
                is_full,
                ..
            } => {
                let dv = [pt[0] - center[0], pt[1] - center[1]];
                let r = dv[0].hypot(dv[1]);
                if (r - radius).abs() > tol * 4.0 {
                    return false;
                }
                if *is_full {
                    return true;
                }
                let y_dir = left_normal(*x_dir);
                let theta = dot2d(dv, y_dir).atan2(dot2d(dv, *x_dir));
                let ang_tol = (tol / radius.max(1e-9)).max(tol);
                if *angle_span >= 0.0 {
                    let delta = forward_delta(*angle_start, theta, 0.0, TAU, 1e-12);
                    delta <= *angle_span + ang_tol || (TAU - delta) <= ang_tol
                } else {
                    let delta = forward_delta(theta, *angle_start, 0.0, TAU, 1e-12);
                    delta <= (-*angle_span) + ang_tol || (TAU - delta) <= ang_tol
                }
            }
            Self::Curve {
                projected,
                curve_3d,
                frame,
            } => {
                let p3 = frame.lift_point(pt);
                let Ok(res) = geom::geom_project_point_on_curve(curve_3d, p3.to_array()) else {
                    return false;
                };
                if !res.found || res.distance > tol * 4.0 {
                    return false;
                }
                projected.param_in_trim(res.param, tol)
            }
        }
    }

    /// Evaluate a 2D point on this target at parameter `s` (for center-locus usage).
    fn eval_locus(&self, s: f64) -> Option<[f64; 2]> {
        match self {
            Self::Point(p) => Some(*p),
            Self::Line { origin, dir, .. } => {
                Some([origin[0] + s * dir[0], origin[1] + s * dir[1]])
            }
            Self::Circle {
                center,
                radius,
                x_dir,
                ..
            } => {
                let y_dir = left_normal(*x_dir);
                let (sin_s, cos_s) = s.sin_cos();
                Some([
                    center[0] + radius * (cos_s * x_dir[0] + sin_s * y_dir[0]),
                    center[1] + radius * (cos_s * x_dir[1] + sin_s * y_dir[1]),
                ])
            }
            Self::Curve {
                curve_3d, frame, ..
            } => geom::geom_curve_value(curve_3d, s)
                .ok()
                .map(|p| frame.project_point(p)),
        }
    }

    /// Return the parameter range `[s_min, s_max]` over which to sample this
    /// target as a center locus.
    fn locus_bounds(&self, hint_points: &[([f64; 2], f64)]) -> (f64, f64) {
        match self {
            Self::Point(_) => (0.0, 0.0),
            Self::Line {
                origin,
                dir,
                p_start,
                p_end,
                is_unbounded,
                ..
            } => {
                if !*is_unbounded {
                    let s0 = dot2d([p_start[0] - origin[0], p_start[1] - origin[1]], *dir);
                    let s1 = dot2d([p_end[0] - origin[0], p_end[1] - origin[1]], *dir);
                    return if s0 <= s1 { (s0, s1) } else { (s1, s0) };
                }
                if hint_points.is_empty() {
                    return (-100.0, 100.0);
                }
                let mut s_lo = f64::INFINITY;
                let mut s_hi = f64::NEG_INFINITY;
                let mut max_r = 10.0_f64;
                for (pt, r) in hint_points {
                    let s = dot2d([pt[0] - origin[0], pt[1] - origin[1]], *dir);
                    s_lo = s_lo.min(s);
                    s_hi = s_hi.max(s);
                    max_r = max_r.max(*r);
                }
                let span = (s_hi - s_lo).max(max_r).max(10.0);
                (s_lo - 10.0 * span, s_hi + 10.0 * span)
            }
            Self::Circle {
                angle_start,
                angle_span,
                is_full,
                ..
            } => {
                if *is_full {
                    (0.0, TAU)
                } else if *angle_span >= 0.0 {
                    (*angle_start, *angle_start + *angle_span)
                } else {
                    (*angle_start + *angle_span, *angle_start)
                }
            }
            Self::Curve { projected, .. } => (projected.first, projected.last),
        }
    }
}

type BranchEvalFn = fn(&Target2d, [f64; 2], f64, i8) -> Option<(f64, [f64; 2], f64)>;

/// A smooth distance branch from a candidate center `c` to a [`Target2d`].
struct DistBranch {
    /// Returns `(signed_radius, contact_2d, param_on_target)` if valid at `c`.
    eval: BranchEvalFn,
    mode: i8,
    qualifier: u8,
}

fn eval_branch(
    target: &Target2d,
    center: [f64; 2],
    tol: f64,
    mode: i8,
) -> Option<(f64, [f64; 2], f64)> {
    match target {
        Target2d::Point(p) => Some((dist2d(center, *p), *p, 0.0)),
        Target2d::Line { origin, dir, .. } => {
            let n = left_normal(*dir);
            let rel = [center[0] - origin[0], center[1] - origin[1]];
            let signed = dot2d(rel, n);
            let r = if mode >= 0 { signed } else { -signed };
            let t = dot2d(rel, *dir);
            let contact = [origin[0] + t * dir[0], origin[1] + t * dir[1]];
            Some((r, contact, t))
        }
        Target2d::Circle {
            center: c0,
            radius: r0,
            x_dir,
            ..
        } => {
            let dv = [center[0] - c0[0], center[1] - c0[1]];
            let d = dv[0].hypot(dv[1]);
            if d <= tol {
                return None;
            }
            let u = [dv[0] / d, dv[1] / d];
            let (r, contact) = match mode {
                0 => (d - r0, [c0[0] + r0 * u[0], c0[1] + r0 * u[1]]), // Outside
                1 => (r0 - d, [c0[0] + r0 * u[0], c0[1] + r0 * u[1]]), // Enclosed
                _ => (d + r0, [c0[0] - r0 * u[0], c0[1] - r0 * u[1]]), // Enclosing
            };
            let cv = [contact[0] - c0[0], contact[1] - c0[1]];
            let y_dir = left_normal(*x_dir);
            let param = norm_on_period(dot2d(cv, y_dir).atan2(dot2d(cv, *x_dir)), 0.0, TAU, 1e-12);
            Some((r, contact, param))
        }
        Target2d::Curve {
            curve_3d, frame, ..
        } => {
            let c3 = frame.lift_point(center);
            let res = geom::geom_project_point_on_curve(curve_3d, c3.to_array()).ok()?;
            if !res.found {
                return None;
            }
            let contact = frame.project_point(res.point);
            Some((res.distance, contact, res.param))
        }
    }
}

fn distance_branches(target: &Target2d, required_tangency: Tangency) -> Vec<DistBranch> {
    let raw = match target {
        Target2d::Point(_) => vec![DistBranch {
            eval: eval_branch,
            mode: 0,
            qualifier: gcc_position::NO_QUALIFIER,
        }],
        Target2d::Line { .. } => vec![
            DistBranch {
                eval: eval_branch,
                mode: 1,
                qualifier: gcc_position::ENCLOSING,
            },
            DistBranch {
                eval: eval_branch,
                mode: -1,
                qualifier: gcc_position::OUTSIDE,
            },
        ],
        Target2d::Circle { .. } => vec![
            DistBranch {
                eval: eval_branch,
                mode: 0,
                qualifier: gcc_position::OUTSIDE,
            },
            DistBranch {
                eval: eval_branch,
                mode: 1,
                qualifier: gcc_position::ENCLOSED,
            },
            DistBranch {
                eval: eval_branch,
                mode: 2,
                qualifier: gcc_position::ENCLOSING,
            },
        ],
        Target2d::Curve { .. } => vec![DistBranch {
            eval: eval_branch,
            mode: 0,
            qualifier: gcc_position::UNQUALIFIED,
        }],
    };
    raw.into_iter()
        .filter(|b| {
            // For lines, allow any qualifier when unqualified; match specific qualifiers
            // only for circles where Enclosing/Enclosed/Outside are geometrically distinct.
            match target {
                Target2d::Circle { .. } => tangency_matches(required_tangency, b.qualifier),
                _ => true,
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 1. Line Solver: Two Tangents (`Geom2dGcc_Lin2d2Tan`)
// ---------------------------------------------------------------------------

fn solve_2tan_lines(
    first: &QualifiedTarget,
    second: &QualifiedTarget,
    options: SolverOptions,
) -> Result<Vec<ConstrainedLineSolution>> {
    let frame = options.planar_frame()?;
    let plane = frame.plane;
    let tol = options.tolerance;
    let tol_ang = options.angular_tolerance;

    let t1 = Target2d::from_constraint(&first.target, &frame)?;
    let t2 = Target2d::from_constraint(&second.target, &frame)?;

    let (raw_solutions, swap_contacts): (Vec<GccLine2dSolution>, bool) = match (&t1, &t2) {
        (Target2d::Point(p1), Target2d::Point(p2)) => {
            if dist2d(*p1, *p2) <= tol {
                return Err(B123dError::invalid_geometry(
                    "cannot construct tangent line from coincident points",
                ));
            }
            let dir = norm2d([p2[0] - p1[0], p2[1] - p1[1]], tol).ok_or_else(|| {
                B123dError::invalid_geometry("coincident points in 2-tangent line solver")
            })?;
            let edge = segment_2d_to_edge_in_plane(*p1, *p2, &plane)?;
            let c1 = TangencyContact::from_2d(&plane, *p1, 0.0, 0.0, gcc_position::NO_QUALIFIER);
            let c2 = TangencyContact::from_2d(
                &plane,
                *p2,
                dist2d(*p1, *p2),
                0.0,
                gcc_position::NO_QUALIFIER,
            );
            return Ok(vec![ConstrainedLineSolution {
                edge,
                plane,
                origin_2d: *p1,
                dir_2d: dir,
                contact1: c1,
                contact2: c2,
            }]);
        }
        (_, Target2d::Point(p2)) => {
            let c1 = t1.projected().expect("non-point has projected curve");
            (
                gcc_lin2d_2tan_curve_point(c1, first.tangency, *p2, tol_ang)?,
                false,
            )
        }
        (Target2d::Point(p1), _) => {
            let c2 = t2.projected().expect("non-point has projected curve");
            (
                gcc_lin2d_2tan_curve_point(c2, second.tangency, *p1, tol_ang)?,
                true,
            )
        }
        _ => {
            let c1 = t1.projected().expect("non-point has projected curve");
            let c2 = t2.projected().expect("non-point has projected curve");
            (
                gcc_lin2d_2tan_curves(c1, first.tangency, c2, second.tangency, tol_ang)?,
                false,
            )
        }
    };

    let mut results = Vec::with_capacity(raw_solutions.len());
    for raw in &raw_solutions {
        let sep = dist2d(raw.tan1_point, raw.tan2_point);
        if !sep.is_finite() || sep <= tol {
            continue;
        }
        let Ok(mut sol) = gcc_line_solution_to_constrained(raw, &plane) else {
            continue;
        };
        if swap_contacts {
            std::mem::swap(&mut sol.contact1, &mut sol.contact2);
            let edge =
                segment_2d_to_edge_in_plane(sol.contact1.point_2d, sol.contact2.point_2d, &plane)?;
            sol.edge = edge;
        }
        if sol.matches_tangencies(&[first.tangency, second.tangency]) {
            results.push(sol);
        }
    }
    Ok(results)
}

// ---------------------------------------------------------------------------
// 2. Line Solver: Tangent + Angle / Direction (`Geom2dGcc_Lin2dTanObl`)
// ---------------------------------------------------------------------------

fn solve_tan_oriented_lines(
    tangent: &QualifiedTarget,
    ref_origin: [f64; 2],
    ref_dir: [f64; 2],
    raw_target_dir: [f64; 2],
    options: SolverOptions,
) -> Result<Vec<ConstrainedLineSolution>> {
    let frame = options.planar_frame()?;
    let plane = frame.plane;
    let tol = options.tolerance;
    let tol_ang = options.angular_tolerance;
    let target_dir = norm2d(raw_target_dir, tol)
        .ok_or_else(|| B123dError::invalid_geometry("target tangent direction is degenerate"))?;

    // If tangent line is parallel to reference axis, there is no finite intersection.
    if cross2d(target_dir, ref_dir).abs() <= tol_ang {
        return Ok(Vec::new());
    }

    let t = Target2d::from_constraint(&tangent.target, &frame)?;
    let n = left_normal(target_dir);

    // Collect candidate `(tan_point, par_arg, qualifier)` tuples.
    let mut candidates: Vec<([f64; 2], f64, u8)> = Vec::new();
    match &t {
        Target2d::Point(p) => {
            candidates.push((*p, 0.0, gcc_position::NO_QUALIFIER));
        }
        Target2d::Line { .. } => {
            // An infinite line is never uniquely tangent to an oblique line.
            return Ok(Vec::new());
        }
        Target2d::Circle {
            center,
            radius,
            x_dir,
            ..
        } => {
            let y_dir = left_normal(*x_dir);
            for (sign, qual) in [
                (1.0_f64, gcc_position::ENCLOSING),
                (-1.0_f64, gcc_position::OUTSIDE),
            ] {
                let pt = [
                    center[0] + sign * radius * n[0],
                    center[1] + sign * radius * n[1],
                ];
                if !t.point_in_trim(pt, tol) {
                    continue;
                }
                let dv = [pt[0] - center[0], pt[1] - center[1]];
                let param =
                    norm_on_period(dot2d(dv, y_dir).atan2(dot2d(dv, *x_dir)), 0.0, TAU, 1e-12);
                candidates.push((pt, param, qual));
            }
        }
        Target2d::Curve {
            projected,
            curve_3d,
            frame: f,
        } => {
            let residual = |u: f64| -> Option<f64> {
                let d1 = geom::geom_curve_d1(curve_3d, u).ok()?;
                let du = dot2d(
                    [
                        d1.d1[0] * f.plane.x_dir.x
                            + d1.d1[1] * f.plane.x_dir.y
                            + d1.d1[2] * f.plane.x_dir.z,
                        d1.d1[0] * f.plane.y_dir.x
                            + d1.d1[1] * f.plane.y_dir.y
                            + d1.d1[2] * f.plane.y_dir.z,
                    ],
                    n,
                );
                Some(du)
            };
            let roots = find_roots_1d(
                projected.first,
                projected.last,
                GENERAL_SAMPLES,
                &residual,
                tol,
            );
            for u in roots {
                let Ok(d2) = geom::geom_curve_d2(curve_3d, u) else {
                    continue;
                };
                let pt = f.project_point(d2.point);
                let acc_2d = [
                    d2.d2[0] * f.plane.x_dir.x
                        + d2.d2[1] * f.plane.x_dir.y
                        + d2.d2[2] * f.plane.x_dir.z,
                    d2.d2[0] * f.plane.y_dir.x
                        + d2.d2[1] * f.plane.y_dir.y
                        + d2.d2[2] * f.plane.y_dir.z,
                ];
                // Classify qualifier by which side of the tangent line the curve bends toward.
                let qual = if dot2d(acc_2d, n) <= 0.0 {
                    gcc_position::ENCLOSING
                } else {
                    gcc_position::OUTSIDE
                };
                candidates.push((pt, u, qual));
            }
        }
    }

    let mut out = Vec::new();
    for (p_tan, par_arg, qual) in candidates {
        if !tangency_matches(tangent.tangency, qual) {
            continue;
        }
        let Some(p_isect) = intersect_lines_2d(p_tan, target_dir, ref_origin, ref_dir, tol_ang)
        else {
            continue;
        };
        let sep = dist2d(p_tan, p_isect);
        if !sep.is_finite() || sep <= tol {
            continue;
        }
        let Ok(edge) = segment_2d_to_edge_in_plane(p_tan, p_isect, &plane) else {
            continue;
        };
        let par_sol = dot2d([p_isect[0] - p_tan[0], p_isect[1] - p_tan[1]], target_dir);
        let contact1 = TangencyContact::from_2d(&plane, p_tan, 0.0, par_arg, qual);
        let contact2 = TangencyContact::from_2d(
            &plane,
            p_isect,
            par_sol,
            dot2d(
                [p_isect[0] - ref_origin[0], p_isect[1] - ref_origin[1]],
                ref_dir,
            ),
            gcc_position::NO_QUALIFIER,
        );
        out.push(ConstrainedLineSolution {
            edge,
            plane,
            origin_2d: p_tan,
            dir_2d: target_dir,
            contact1,
            contact2,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Shared Circle Solution Verification & Arc Construction
// ---------------------------------------------------------------------------

struct CircleCandidate {
    center: [f64; 2],
    x_dir: [f64; 2],
    radius: f64,
    contacts: Vec<([f64; 2], f64, u8)>, // (point_2d, param_on_target, raw_qualifier)
}

fn push_unique_circle(list: &mut Vec<CircleCandidate>, cand: CircleCandidate, tol: f64) {
    let dup = list.iter().any(|existing| {
        dist2d(existing.center, cand.center) <= tol * 4.0
            && (existing.radius - cand.radius).abs() <= tol * 4.0
    });
    if !dup {
        list.push(cand);
    }
}

fn angle_on_circle(center: [f64; 2], x_dir: [f64; 2], pt: [f64; 2]) -> f64 {
    let dv = [pt[0] - center[0], pt[1] - center[1]];
    let y_dir = left_normal(x_dir);
    dot2d(dv, y_dir).atan2(dot2d(dv, x_dir))
}

fn build_arc_solutions_from_candidate(
    cand: &CircleCandidate,
    plane: &Plane,
    sagitta: Sagitta,
    arc_ends: (usize, usize),
) -> Result<Vec<ConstrainedCircleSolution>> {
    let (i0, i1) = arc_ends;
    if i0 >= cand.contacts.len() || i1 >= cand.contacts.len() {
        return Err(B123dError::invalid_argument(format!(
            "arc_ends ({i0}, {i1}) out of range for {} contacts",
            cand.contacts.len()
        )));
    }
    let u1 = angle_on_circle(cand.center, cand.x_dir, cand.contacts[i0].0);
    let u2 = angle_on_circle(cand.center, cand.x_dir, cand.contacts[i1].0);
    let arcs = circle_2d_sagitta_arcs_in_plane(
        cand.center,
        cand.x_dir,
        cand.radius,
        u1,
        u2,
        sagitta,
        plane,
    )?;

    let center_3d = plane.from_local_coords((cand.center[0], cand.center[1], 0.0));
    let mut out = Vec::with_capacity(arcs.len());
    for (edge, arc_start, arc_end) in arcs {
        let make_contact = |idx: usize| -> TangencyContact {
            let (pt, par_arg, qual) = cand.contacts[idx];
            let par_sol = angle_on_circle(cand.center, cand.x_dir, pt);
            TangencyContact::from_2d(plane, pt, par_sol, par_arg, qual)
        };
        let contact1 = make_contact(0);
        let contact2 = (cand.contacts.len() >= 2).then(|| make_contact(1));
        let contact3 = (cand.contacts.len() >= 3).then(|| make_contact(2));
        out.push(ConstrainedCircleSolution {
            edge,
            plane: *plane,
            center_2d: cand.center,
            center_3d,
            x_dir_2d: cand.x_dir,
            radius: cand.radius,
            arc_params: (arc_start, arc_end),
            is_full_circle: false,
            contact1,
            contact2,
            contact3,
        });
    }
    Ok(out)
}

fn build_full_circle_solution(
    cand: &CircleCandidate,
    plane: &Plane,
) -> Result<ConstrainedCircleSolution> {
    let edge = circle_2d_to_edge_in_plane(cand.center, cand.x_dir, cand.radius, None, plane)?;
    let center_3d = plane.from_local_coords((cand.center[0], cand.center[1], 0.0));
    let make_contact = |idx: usize| -> TangencyContact {
        let (pt, par_arg, qual) = cand.contacts[idx];
        let par_sol = angle_on_circle(cand.center, cand.x_dir, pt);
        TangencyContact::from_2d(plane, pt, par_sol, par_arg, qual)
    };
    let contact1 = make_contact(0);
    let contact2 = (cand.contacts.len() >= 2).then(|| make_contact(1));
    let contact3 = (cand.contacts.len() >= 3).then(|| make_contact(2));
    Ok(ConstrainedCircleSolution {
        edge,
        plane: *plane,
        center_2d: cand.center,
        center_3d,
        x_dir_2d: cand.x_dir,
        radius: cand.radius,
        arc_params: (0.0, TAU),
        is_full_circle: true,
        contact1,
        contact2,
        contact3,
    })
}

/// Verify and correct a single tangency contact reported by `Geom2dGcc` against
/// the corresponding [`Target2d`]'s trimmed geometry (mirroring upstream's
/// "Verify then Correct" logic in `constrained_lines.py`).
fn verify_gcc_contact(
    target: &Target2d,
    center: [f64; 2],
    sol_radius: f64,
    reported_pt: [f64; 2],
    reported_param: f64,
    reported_qual: u8,
    tol: f64,
) -> Option<([f64; 2], f64, u8)> {
    let check_tol = tol * 4.0;
    if let Target2d::Point(p) = target {
        return ((dist2d(center, *p) - sol_radius).abs() <= check_tol).then_some((
            *p,
            0.0,
            gcc_position::NO_QUALIFIER,
        ));
    }

    if (dist2d(center, reported_pt) - sol_radius).abs() <= check_tol
        && target.point_in_trim(reported_pt, tol)
    {
        return Some((reported_pt, reported_param, reported_qual));
    }

    // Fallback: project solution center onto target curve to recover exact contact.
    for branch in distance_branches(target, Tangency::Unqualified) {
        if let Some((r, pt, param)) = (branch.eval)(target, center, tol, branch.mode) {
            if (r.abs() - sol_radius).abs() <= check_tol && target.point_in_trim(pt, tol) {
                return Some((pt, param, reported_qual));
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 3. Arc Solver: Two Tangents + Radius (`Geom2dGcc_Circ2d2TanRad`)
// ---------------------------------------------------------------------------

fn solve_2tan_rad_arcs(
    first: &QualifiedTarget,
    second: &QualifiedTarget,
    radius: f64,
    sagitta: Sagitta,
    arc_ends: (usize, usize),
    options: SolverOptions,
) -> Result<Vec<ConstrainedCircleSolution>> {
    if !radius.is_finite() || radius <= options.tolerance {
        return Err(B123dError::invalid_argument(format!(
            "arc radius must be finite and > TOLERANCE (got {radius})"
        )));
    }
    if arc_ends.0 >= 2 || arc_ends.1 >= 2 {
        return Err(B123dError::invalid_argument(format!(
            "arc_ends {arc_ends:?} must be in 0..2 for TwoTangentsRadius"
        )));
    }

    let frame = options.planar_frame()?;
    let tol = options.tolerance;
    let t1 = Target2d::from_constraint(&first.target, &frame)?;
    let t2 = Target2d::from_constraint(&second.target, &frame)?;

    let (raw_sols, swap): (Vec<GccCirc2dSolution>, bool) = match (&t1, &t2) {
        (Target2d::Point(p1), Target2d::Point(p2)) => {
            (gcc_circ2d_2tan_rad_points(*p1, *p2, radius, tol)?, false)
        }
        (_, Target2d::Point(p2)) => {
            let c1 = t1.projected().expect("non-point");
            (
                gcc_circ2d_2tan_rad_curve_point(c1, first.tangency, *p2, radius, tol)?,
                false,
            )
        }
        (Target2d::Point(p1), _) => {
            let c2 = t2.projected().expect("non-point");
            (
                gcc_circ2d_2tan_rad_curve_point(c2, second.tangency, *p1, radius, tol)?,
                true,
            )
        }
        _ => {
            let c1 = t1.projected().expect("non-point");
            let c2 = t2.projected().expect("non-point");
            (
                gcc_circ2d_2tan_rad_curves(c1, first.tangency, c2, second.tangency, radius, tol)?,
                false,
            )
        }
    };

    let mut cands = Vec::new();
    for raw in &raw_sols {
        let (pt1, pa1, q1, pt2, pa2, q2) = if swap {
            (
                raw.tan2_point,
                raw.tan2_par_arg,
                raw.qual2,
                raw.tan1_point,
                raw.tan1_par_arg,
                raw.qual1,
            )
        } else {
            (
                raw.tan1_point,
                raw.tan1_par_arg,
                raw.qual1,
                raw.tan2_point,
                raw.tan2_par_arg,
                raw.qual2,
            )
        };
        if !tangency_matches(first.tangency, q1) || !tangency_matches(second.tangency, q2) {
            continue;
        }
        let Some(c1) = verify_gcc_contact(&t1, raw.center, raw.radius, pt1, pa1, q1, tol) else {
            continue;
        };
        let Some(c2) = verify_gcc_contact(&t2, raw.center, raw.radius, pt2, pa2, q2, tol) else {
            continue;
        };
        let x_dir = norm2d(raw.x_dir, tol).unwrap_or([1.0, 0.0]);
        push_unique_circle(
            &mut cands,
            CircleCandidate {
                center: raw.center,
                x_dir,
                radius: raw.radius,
                contacts: vec![c1, c2],
            },
            tol,
        );
    }

    let mut out = Vec::new();
    for cand in &cands {
        out.extend(build_arc_solutions_from_candidate(
            cand,
            &frame.plane,
            sagitta,
            arc_ends,
        )?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 4. Arc Solver: Three Tangents (`Geom2dGcc_Circ2d3Tan`)
// ---------------------------------------------------------------------------

fn solve_3tan_arcs(
    first: &QualifiedTarget,
    second: &QualifiedTarget,
    third: &QualifiedTarget,
    sagitta: Sagitta,
    arc_ends: (usize, usize),
    options: SolverOptions,
) -> Result<Vec<ConstrainedCircleSolution>> {
    if arc_ends.0 >= 3 || arc_ends.1 >= 3 {
        return Err(B123dError::invalid_argument(format!(
            "arc_ends {arc_ends:?} must be in 0..3 for ThreeTangents"
        )));
    }

    let frame = options.planar_frame()?;
    let tol = options.tolerance;
    let qt = [first, second, third];
    let targets = [
        Target2d::from_constraint(&first.target, &frame)?,
        Target2d::from_constraint(&second.target, &frame)?,
        Target2d::from_constraint(&third.target, &frame)?,
    ];

    // Partition into curve indices first, point indices last (OCCT API requirement).
    let mut curve_idx = Vec::with_capacity(3);
    let mut point_idx = Vec::with_capacity(3);
    for (i, t) in targets.iter().enumerate() {
        if t.is_point() {
            point_idx.push(i);
        } else {
            curve_idx.push(i);
        }
    }

    let mut perm = [0usize; 3];
    for (k, &idx) in curve_idx.iter().chain(point_idx.iter()).enumerate() {
        perm[k] = idx;
    }

    let raw_sols = match curve_idx.len() {
        3 => gcc_circ2d_3tan_curves(
            targets[perm[0]].projected().expect("curve"),
            qt[perm[0]].tangency,
            targets[perm[1]].projected().expect("curve"),
            qt[perm[1]].tangency,
            targets[perm[2]].projected().expect("curve"),
            qt[perm[2]].tangency,
            tol,
            None,
            None,
            None,
        )?,
        2 => gcc_circ2d_3tan_2curves_point(
            targets[perm[0]].projected().expect("curve"),
            qt[perm[0]].tangency,
            targets[perm[1]].projected().expect("curve"),
            qt[perm[1]].tangency,
            targets[perm[2]].as_point().expect("point"),
            tol,
            None,
            None,
        )?,
        1 => gcc_circ2d_3tan_1curve_2points(
            targets[perm[0]].projected().expect("curve"),
            qt[perm[0]].tangency,
            targets[perm[1]].as_point().expect("point"),
            targets[perm[2]].as_point().expect("point"),
            tol,
            None,
        )?,
        _ => gcc_circ2d_3tan_3points(
            targets[perm[0]].as_point().expect("point"),
            targets[perm[1]].as_point().expect("point"),
            targets[perm[2]].as_point().expect("point"),
            tol,
        )?,
    };

    let mut cands = Vec::new();
    for raw in &raw_sols {
        let reported = [
            (raw.tan1_point, raw.tan1_par_arg, raw.qual1),
            (raw.tan2_point, raw.tan2_par_arg, raw.qual2),
            (raw.tan3_point, raw.tan3_par_arg, raw.qual3),
        ];

        // Map reported contacts back into caller's original (0, 1, 2) order.
        let mut orig_contacts = [([0.0, 0.0], 0.0, 0u8); 3];
        let mut valid = true;
        for (gcc_slot, &orig_idx) in perm.iter().enumerate() {
            let (pt, pa, q) = reported[gcc_slot];
            if !tangency_matches(qt[orig_idx].tangency, q) {
                valid = false;
                break;
            }
            let Some(verified) =
                verify_gcc_contact(&targets[orig_idx], raw.center, raw.radius, pt, pa, q, tol)
            else {
                valid = false;
                break;
            };
            orig_contacts[orig_idx] = verified;
        }
        if !valid {
            continue;
        }
        let x_dir = norm2d(raw.x_dir, tol).unwrap_or([1.0, 0.0]);
        push_unique_circle(
            &mut cands,
            CircleCandidate {
                center: raw.center,
                x_dir,
                radius: raw.radius,
                contacts: orig_contacts.to_vec(),
            },
            tol,
        );
    }

    let mut out = Vec::new();
    for cand in &cands {
        out.extend(build_arc_solutions_from_candidate(
            cand,
            &frame.plane,
            sagitta,
            arc_ends,
        )?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 5. Circle Solver: Tangent + Fixed Center (`Geom2dGcc_Circ2dTanCen`)
// ---------------------------------------------------------------------------

fn solve_tan_center_circles(
    tangent: &QualifiedTarget,
    center_3d: Vector,
    options: SolverOptions,
) -> Result<Vec<ConstrainedCircleSolution>> {
    let frame = options.planar_frame()?;
    let tol = options.tolerance;
    let center = frame.project_point(center_3d);
    let t = Target2d::from_constraint(&tangent.target, &frame)?;

    let mut cands = Vec::new();
    match &t {
        Target2d::Point(p) => {
            let r = dist2d(center, *p);
            if r > tol {
                cands.push(CircleCandidate {
                    center,
                    x_dir: [1.0, 0.0],
                    radius: r,
                    contacts: vec![(*p, 0.0, gcc_position::NO_QUALIFIER)],
                });
            }
        }
        Target2d::Line { origin, dir, .. } => {
            let proj_t = dot2d([center[0] - origin[0], center[1] - origin[1]], *dir);
            let p = [origin[0] + proj_t * dir[0], origin[1] + proj_t * dir[1]];
            let r = dist2d(center, p);
            if r > tol && t.point_in_trim(p, tol) {
                let n = left_normal(*dir);
                let qual = if dot2d([center[0] - origin[0], center[1] - origin[1]], n) >= 0.0 {
                    gcc_position::ENCLOSING
                } else {
                    gcc_position::OUTSIDE
                };
                if tangency_matches(tangent.tangency, qual) {
                    cands.push(CircleCandidate {
                        center,
                        x_dir: [1.0, 0.0],
                        radius: r,
                        contacts: vec![(p, proj_t, qual)],
                    });
                }
            }
        }
        Target2d::Circle {
            center: c0,
            radius: r0,
            x_dir,
            ..
        } => {
            let dv = [center[0] - c0[0], center[1] - c0[1]];
            let d = dv[0].hypot(dv[1]);
            if d > tol {
                let u = [dv[0] / d, dv[1] / d];
                let y_dir = left_normal(*x_dir);
                let entries = [
                    (
                        [c0[0] + r0 * u[0], c0[1] + r0 * u[1]],
                        (d - r0).abs(),
                        if d > *r0 {
                            gcc_position::OUTSIDE
                        } else {
                            gcc_position::ENCLOSED
                        },
                    ),
                    (
                        [c0[0] - r0 * u[0], c0[1] - r0 * u[1]],
                        d + r0,
                        gcc_position::ENCLOSING,
                    ),
                ];
                for (pt, r, qual) in entries {
                    if r > tol
                        && t.point_in_trim(pt, tol)
                        && tangency_matches(tangent.tangency, qual)
                    {
                        let cv = [pt[0] - c0[0], pt[1] - c0[1]];
                        let param = norm_on_period(
                            dot2d(cv, y_dir).atan2(dot2d(cv, *x_dir)),
                            0.0,
                            TAU,
                            1e-12,
                        );
                        push_unique_circle(
                            &mut cands,
                            CircleCandidate {
                                center,
                                x_dir: [1.0, 0.0],
                                radius: r,
                                contacts: vec![(pt, param, qual)],
                            },
                            tol,
                        );
                    }
                }
            }
        }
        Target2d::Curve {
            projected,
            curve_3d,
            frame: f,
        } => {
            let residual = |u: f64| -> Option<f64> {
                let d1 = geom::geom_curve_d1(curve_3d, u).ok()?;
                let p = f.project_point(d1.point);
                let dp = [
                    d1.d1[0] * f.plane.x_dir.x
                        + d1.d1[1] * f.plane.x_dir.y
                        + d1.d1[2] * f.plane.x_dir.z,
                    d1.d1[0] * f.plane.y_dir.x
                        + d1.d1[1] * f.plane.y_dir.y
                        + d1.d1[2] * f.plane.y_dir.z,
                ];
                Some(dot2d([p[0] - center[0], p[1] - center[1]], dp))
            };
            for u in find_roots_1d(
                projected.first,
                projected.last,
                GENERAL_SAMPLES,
                &residual,
                tol,
            ) {
                let Ok(pt3) = geom::geom_curve_value(curve_3d, u) else {
                    continue;
                };
                let pt = f.project_point(pt3);
                let r = dist2d(center, pt);
                if r > tol {
                    push_unique_circle(
                        &mut cands,
                        CircleCandidate {
                            center,
                            x_dir: [1.0, 0.0],
                            radius: r,
                            contacts: vec![(pt, u, gcc_position::UNQUALIFIED)],
                        },
                        tol,
                    );
                }
            }
        }
    }

    let mut out = Vec::with_capacity(cands.len());
    for cand in &cands {
        out.push(build_full_circle_solution(cand, &frame.plane)?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 6. Circle Solver: Tangent + CenterOn + Radius (`Geom2dGcc_Circ2dTanOnRad`)
// ---------------------------------------------------------------------------

enum OffsetPrim {
    Line {
        origin: [f64; 2],
        dir: [f64; 2],
        qual: u8,
    },
    Circle {
        center: [f64; 2],
        radius: f64,
        qual: u8,
    },
}

fn solve_tan_center_on_radius_circles(
    tangent: &QualifiedTarget,
    center_on: &ConstraintTarget,
    radius: f64,
    options: SolverOptions,
) -> Result<Vec<ConstrainedCircleSolution>> {
    if !radius.is_finite() || radius <= options.tolerance {
        return Err(B123dError::invalid_argument(format!(
            "circle radius must be finite and > TOLERANCE (got {radius})"
        )));
    }
    if matches!(center_on, ConstraintTarget::Point(_)) {
        return Err(B123dError::invalid_argument(
            "center_on must be a curve Edge or Axis for TangentCenterOnRadius",
        ));
    }

    let frame = options.planar_frame()?;
    let tol = options.tolerance;
    let t = Target2d::from_constraint(&tangent.target, &frame)?;
    let locus = Target2d::from_constraint(center_on, &frame)?;

    let mut center_candidates: Vec<([f64; 2], u8)> = Vec::new();

    // Analytic offset intersection for Point/Line/Circle x Line/Circle.
    let analytic_offsets: Option<Vec<OffsetPrim>> = match &t {
        Target2d::Point(p) => Some(vec![OffsetPrim::Circle {
            center: *p,
            radius,
            qual: gcc_position::NO_QUALIFIER,
        }]),
        Target2d::Line { origin, dir, .. } => {
            let n = left_normal(*dir);
            Some(vec![
                OffsetPrim::Line {
                    origin: [origin[0] + radius * n[0], origin[1] + radius * n[1]],
                    dir: *dir,
                    qual: gcc_position::ENCLOSING,
                },
                OffsetPrim::Line {
                    origin: [origin[0] - radius * n[0], origin[1] - radius * n[1]],
                    dir: *dir,
                    qual: gcc_position::OUTSIDE,
                },
            ])
        }
        Target2d::Circle {
            center: c0,
            radius: r0,
            ..
        } => {
            let mut offsets = vec![OffsetPrim::Circle {
                center: *c0,
                radius: r0 + radius,
                qual: gcc_position::OUTSIDE,
            }];
            if (r0 - radius).abs() > tol {
                offsets.push(OffsetPrim::Circle {
                    center: *c0,
                    radius: (r0 - radius).abs(),
                    qual: if radius < *r0 {
                        gcc_position::ENCLOSED
                    } else {
                        gcc_position::ENCLOSING
                    },
                });
            }
            Some(offsets)
        }
        Target2d::Curve { .. } => None,
    };

    let used_analytic = if let Some(offsets) = analytic_offsets {
        match &locus {
            Target2d::Line {
                origin: lo,
                dir: ld,
                ..
            } => {
                for off in offsets {
                    match off {
                        OffsetPrim::Line { origin, dir, qual } => {
                            if let Some(pt) =
                                intersect_lines_2d(origin, dir, *lo, *ld, options.angular_tolerance)
                            {
                                center_candidates.push((pt, qual));
                            }
                        }
                        OffsetPrim::Circle {
                            center,
                            radius: r,
                            qual,
                        } => {
                            for pt in intersect_line_circle_2d(*lo, *ld, center, r, tol) {
                                center_candidates.push((pt, qual));
                            }
                        }
                    }
                }
                true
            }
            Target2d::Circle {
                center: lc,
                radius: lr,
                ..
            } => {
                for off in offsets {
                    match off {
                        OffsetPrim::Line { origin, dir, qual } => {
                            for pt in intersect_line_circle_2d(origin, dir, *lc, *lr, tol) {
                                center_candidates.push((pt, qual));
                            }
                        }
                        OffsetPrim::Circle {
                            center,
                            radius: r,
                            qual,
                        } => {
                            for pt in intersect_circles_2d(center, r, *lc, *lr, tol) {
                                center_candidates.push((pt, qual));
                            }
                        }
                    }
                }
                true
            }
            _ => false,
        }
    } else {
        false
    };

    // General curve fallback using sampling + Brent root-finding.
    if !used_analytic {
        let hint = [t.anchor_and_radius()];
        let (s_min, s_max) = locus.locus_bounds(&hint);
        for branch in distance_branches(&t, tangent.tangency) {
            let residual = |s: f64| -> Option<f64> {
                let c = locus.eval_locus(s)?;
                let (r, _, _) = (branch.eval)(&t, c, tol, branch.mode)?;
                Some(r - radius)
            };
            for s in find_roots_1d(s_min, s_max, GENERAL_SAMPLES, &residual, tol) {
                if let Some(c) = locus.eval_locus(s) {
                    center_candidates.push((c, branch.qualifier));
                }
            }
        }
    }

    let mut cands = Vec::new();
    for (center, qual) in center_candidates {
        if !locus.point_in_trim(center, tol) {
            continue;
        }
        // Filter specific circle qualifiers; allow lines with Unqualified.
        if matches!(t, Target2d::Circle { .. }) && !tangency_matches(tangent.tangency, qual) {
            continue;
        }
        let mut matched_contact = None;
        for branch in distance_branches(&t, tangent.tangency) {
            if let Some((r, pt, param)) = (branch.eval)(&t, center, tol, branch.mode) {
                if (r.abs() - radius).abs() <= tol * 4.0 && t.point_in_trim(pt, tol) {
                    matched_contact = Some((pt, param, qual));
                    break;
                }
            }
        }
        let Some(contact) = matched_contact else {
            continue;
        };
        push_unique_circle(
            &mut cands,
            CircleCandidate {
                center,
                x_dir: [1.0, 0.0],
                radius,
                contacts: vec![contact],
            },
            tol,
        );
    }

    let mut out = Vec::with_capacity(cands.len());
    for cand in &cands {
        out.push(build_full_circle_solution(cand, &frame.plane)?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 7. Arc Solver: Two Tangents + CenterOn (`Geom2dGcc_Circ2d2TanOn`)
// ---------------------------------------------------------------------------

/// Analytic center roots along a 2D line `c(s) = o + s * d` for simple pairs
/// (`Point/Line × Point/Line`).
fn analytic_2tan_on_line_roots(
    t1: &Target2d,
    t2: &Target2d,
    lo: [f64; 2],
    ld: [f64; 2],
    tol: f64,
) -> Option<Vec<[f64; 2]>> {
    match (t1, t2) {
        (Target2d::Point(p1), Target2d::Point(p2)) => {
            // |o + s*d - p1|^2 = |o + s*d - p2|^2  =>  2 * d·(p2 - p1) * s = |p2-o|^2 - |p1-o|^2
            let d1 = [p1[0] - lo[0], p1[1] - lo[1]];
            let d2 = [p2[0] - lo[0], p2[1] - lo[1]];
            let a = 2.0 * dot2d(ld, [p2[0] - p1[0], p2[1] - p1[1]]);
            let b = dot2d(d2, d2) - dot2d(d1, d1);
            if a.abs() <= tol * 1e-3 {
                return Some(Vec::new());
            }
            let s = b / a;
            Some(vec![[lo[0] + s * ld[0], lo[1] + s * ld[1]]])
        }
        (
            Target2d::Line {
                origin: o1,
                dir: u1,
                ..
            },
            Target2d::Line {
                origin: o2,
                dir: u2,
                ..
            },
        ) => {
            let n1 = left_normal(*u1);
            let n2 = left_normal(*u2);
            let a1 = dot2d(ld, n1);
            let b1 = dot2d([lo[0] - o1[0], lo[1] - o1[1]], n1);
            let a2 = dot2d(ld, n2);
            let b2 = dot2d([lo[0] - o2[0], lo[1] - o2[1]], n2);
            let mut centers = Vec::new();
            for sign in [1.0_f64, -1.0_f64] {
                let a = a1 - sign * a2;
                let b = b1 - sign * b2;
                if a.abs() > tol * 1e-3 {
                    let s = -b / a;
                    centers.push([lo[0] + s * ld[0], lo[1] + s * ld[1]]);
                }
            }
            Some(centers)
        }
        (
            Target2d::Point(p),
            Target2d::Line {
                origin: o, dir: u, ..
            },
        )
        | (
            Target2d::Line {
                origin: o, dir: u, ..
            },
            Target2d::Point(p),
        ) => {
            // |o_l + s*d_l - p|^2 = ((o_l + s*d_l - o)·n)^2
            let w = [lo[0] - p[0], lo[1] - p[1]];
            let n = left_normal(*u);
            let al = dot2d(ld, n);
            let bl = dot2d([lo[0] - o[0], lo[1] - o[1]], n);
            let qa = dot2d(ld, ld) - al * al;
            let qb = 2.0 * (dot2d(w, ld) - al * bl);
            let qc = dot2d(w, w) - bl * bl;
            let centers = solve_quadratic_real(qa, qb, qc, tol)
                .into_iter()
                .map(|s| [lo[0] + s * ld[0], lo[1] + s * ld[1]])
                .collect();
            Some(centers)
        }
        _ => None,
    }
}

fn solve_2tan_center_on_arcs(
    first: &QualifiedTarget,
    second: &QualifiedTarget,
    center_on: &ConstraintTarget,
    sagitta: Sagitta,
    arc_ends: (usize, usize),
    options: SolverOptions,
) -> Result<Vec<ConstrainedCircleSolution>> {
    if arc_ends.0 >= 2 || arc_ends.1 >= 2 {
        return Err(B123dError::invalid_argument(format!(
            "arc_ends {arc_ends:?} must be in 0..2 for TwoTangentsCenterOn"
        )));
    }
    if matches!(center_on, ConstraintTarget::Point(_)) {
        return Err(B123dError::invalid_argument(
            "center_on must be a curve Edge or Axis for TwoTangentsCenterOn",
        ));
    }

    let frame = options.planar_frame()?;
    let tol = options.tolerance;
    let t1 = Target2d::from_constraint(&first.target, &frame)?;
    let t2 = Target2d::from_constraint(&second.target, &frame)?;
    let locus = Target2d::from_constraint(center_on, &frame)?;

    let branches1 = distance_branches(&t1, first.tangency);
    let branches2 = distance_branches(&t2, second.tangency);

    let mut raw_centers = match &locus {
        Target2d::Line { origin, dir, .. } => {
            analytic_2tan_on_line_roots(&t1, &t2, *origin, *dir, tol).unwrap_or_default()
        }
        _ => Vec::new(),
    };

    // If not handled by exact closed form, run multi-branch sampling + Brent solver.
    if raw_centers.is_empty() {
        let hints = [t1.anchor_and_radius(), t2.anchor_and_radius()];
        let (s_min, s_max) = locus.locus_bounds(&hints);
        for b1 in &branches1 {
            for b2 in &branches2 {
                let residual = |s: f64| -> Option<f64> {
                    let c = locus.eval_locus(s)?;
                    let (r1, _, _) = (b1.eval)(&t1, c, tol, b1.mode)?;
                    let (r2, _, _) = (b2.eval)(&t2, c, tol, b2.mode)?;
                    Some(r1 - r2)
                };
                for s in find_roots_1d(s_min, s_max, GENERAL_SAMPLES, &residual, tol) {
                    if let Some(c) = locus.eval_locus(s) {
                        raw_centers.push(c);
                    }
                }
            }
        }
    }

    let mut cands = Vec::new();
    for center in raw_centers {
        if !locus.point_in_trim(center, tol) {
            continue;
        }
        for b1 in &branches1 {
            let Some((r1, p1, par1)) = (b1.eval)(&t1, center, tol, b1.mode) else {
                continue;
            };
            if r1 <= tol {
                continue;
            }
            for b2 in &branches2 {
                let Some((r2, p2, par2)) = (b2.eval)(&t2, center, tol, b2.mode) else {
                    continue;
                };
                if r2 <= tol || (r1 - r2).abs() > tol * 8.0 {
                    continue;
                }
                if !t1.point_in_trim(p1, tol) || !t2.point_in_trim(p2, tol) {
                    continue;
                }
                // Guard against circular center_on returning centers that miss a point target.
                if let Some(pt1) = t1.as_point() {
                    if (dist2d(center, pt1) - r1).abs() > tol * 4.0 {
                        continue;
                    }
                }
                if let Some(pt2) = t2.as_point() {
                    if (dist2d(center, pt2) - r1).abs() > tol * 4.0 {
                        continue;
                    }
                }
                let radius = 0.5 * (r1 + r2);
                push_unique_circle(
                    &mut cands,
                    CircleCandidate {
                        center,
                        x_dir: [1.0, 0.0],
                        radius,
                        contacts: vec![(p1, par1, b1.qualifier), (p2, par2, b2.qualifier)],
                    },
                    tol,
                );
            }
        }
    }

    let mut out = Vec::new();
    for cand in &cands {
        out.extend(build_arc_solutions_from_candidate(
            cand,
            &frame.plane,
            sagitta,
            arc_ends,
        )?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    use b123d_core::constants::TOLERANCE;
    use b123d_core::geometry::Axis;
    use b123d_occt_sys::brep_builder;

    use crate::types::Edge;

    const EPS: f64 = 1e-4;

    fn make_line(p1: [f64; 3], p2: [f64; 3]) -> Edge {
        Edge::from_raw_checked(brep_builder::make_edge_two_pts(&p1, &p2).expect("line"))
            .expect("Edge")
    }

    fn make_circle(center: [f64; 3], radius: f64) -> Edge {
        make_arc(center, radius, 0.0, TAU)
    }

    fn make_arc(center: [f64; 3], radius: f64, a1: f64, a2: f64) -> Edge {
        Edge::from_raw_checked(
            brep_builder::make_edge_circle(
                &center,
                &[0.0, 0.0, 1.0],
                &[1.0, 0.0, 0.0],
                radius,
                a1,
                a2,
            )
            .expect("circle"),
        )
        .expect("Edge")
    }

    #[test]
    fn solve_2tan_lines_circles_and_point() {
        let c1 = make_circle([0.0, 0.0, 0.0], 1.0);
        let c2 = make_circle([3.0, 0.0, 0.0], 1.0);
        let opts = SolverOptions::default();

        // 4 common tangents between two separated circles.
        let all = solve_line_constraint(
            &LineConstraint::TwoTangents {
                first: QualifiedTarget::from(c1.clone()),
                second: QualifiedTarget::from(c2.clone()),
            },
            opts,
        )
        .expect("2tan circles");
        assert_eq!(all.len(), 4);

        // Closest to (1.5, 5, 0) is the top external tangent y = 1.
        let top = pick_closest_line(&all, Vector::new(1.5, 5.0, 0.0)).expect("top");
        assert!((top.midpoint_3d().y - 1.0).abs() < EPS);

        // Filter by Tangency qualifier.
        let req_q =
            crate::constrained_lines::tangency_from_gcc_position(all[0].contact1.raw_qualifier)
                .expect("qual");
        let filtered = filter_line_solutions_by_tangency(&all, &[req_q]);
        assert!(!filtered.is_empty());
        assert!(filtered
            .iter()
            .all(|s| tangency_matches(req_q, s.contact1.raw_qualifier)));

        // Curve + Point (both orderings preserve contact1/contact2 order).
        let pt = Vector::new(2.0, 0.0, 0.0);
        let curve_pt = solve_line_constraint(
            &LineConstraint::TwoTangents {
                first: QualifiedTarget::from(c1.clone()),
                second: QualifiedTarget::from(pt),
            },
            opts,
        )
        .expect("curve + point");
        assert_eq!(curve_pt.len(), 2);
        for s in &curve_pt {
            assert!((s.contact2.point_3d - pt).length() < EPS);
            assert!((s.contact1.point_3d.length() - 1.0).abs() < EPS);
        }

        let pt_curve = solve_line_constraint(
            &LineConstraint::TwoTangents {
                first: QualifiedTarget::from(pt),
                second: QualifiedTarget::from(c1),
            },
            opts,
        )
        .expect("point + curve");
        assert_eq!(pt_curve.len(), 2);
        for s in &pt_curve {
            assert!((s.contact1.point_3d - pt).length() < EPS);
            assert!((s.contact2.point_3d.length() - 1.0).abs() < EPS);
        }
    }

    #[test]
    fn solve_tan_angle_and_direction_lines() {
        let c = make_circle([0.0, 0.0, 0.0], 1.0);
        let opts = SolverOptions::default();

        // Tangent to unit circle at 30 deg from X axis -> 2 solutions meeting X axis.
        let angle_sols = solve_line_constraint(
            &LineConstraint::TangentAngle {
                tangent: QualifiedTarget::from(c.clone()),
                reference: Axis::X,
                angle_rad: 30.0_f64.to_radians(),
            },
            opts,
        )
        .expect("tan angle");
        assert_eq!(angle_sols.len(), 2);
        for s in &angle_sols {
            assert!(s.contact2.point_3d.y.abs() < EPS);
            assert!((s.contact1.point_3d.length() - 1.0).abs() < EPS);
        }

        // Qualified ENCLOSING tangent at 30 deg from Y axis -> 1 solution.
        let enc_sols = solve_line_constraint(
            &LineConstraint::TangentAngle {
                tangent: QualifiedTarget::curve(c.clone(), Tangency::Enclosing),
                reference: Axis::Y,
                angle_rad: 30.0_f64.to_radians(),
            },
            opts,
        )
        .expect("tan angle enclosing");
        assert_eq!(enc_sols.len(), 1);

        // Parallel angle (0 deg to Axis::X) -> 0 finite intersections.
        let par_sols = solve_line_constraint(
            &LineConstraint::TangentAngle {
                tangent: QualifiedTarget::from(c.clone()),
                reference: Axis::X,
                angle_rad: 0.0,
            },
            opts,
        )
        .expect("parallel");
        assert!(par_sols.is_empty());

        // Direction (1, 1, 0) against Axis::Y -> 2 solutions (1 when ENCLOSING).
        let dir_sols = solve_line_constraint(
            &LineConstraint::TangentDirection {
                tangent: QualifiedTarget::from(c.clone()),
                reference: Axis::Y,
                direction: Vector::new(1.0, 1.0, 0.0),
            },
            opts,
        )
        .expect("tan dir");
        assert_eq!(dir_sols.len(), 2);

        // Axis perpendicular to working plane fails.
        assert!(solve_line_constraint(
            &LineConstraint::TangentAngle {
                tangent: QualifiedTarget::from(c),
                reference: Axis::Z,
                angle_rad: 0.5,
            },
            opts,
        )
        .is_err());
    }

    #[test]
    fn solve_2tan_rad_arcs_on_lines_points_and_offset_plane() {
        let opts = SolverOptions::on_plane(Plane::XY.offset(4.0));
        let l1 = make_line([-2.0, 0.0, 4.0], [2.0, 0.0, 4.0]);
        let l2 = make_line([0.0, -2.0, 4.0], [0.0, 2.0, 4.0]);

        let short = solve_arc_constraint(
            &ArcConstraint::TwoTangentsRadius {
                first: QualifiedTarget::from(l1.clone()),
                second: QualifiedTarget::from(l2.clone()),
                radius: 0.5,
                sagitta: Sagitta::Short,
                arc_ends: (0, 1),
            },
            opts,
        )
        .expect("short");
        assert_eq!(short.len(), 4);
        for s in &short {
            assert!((s.radius - 0.5).abs() < EPS);
            assert!((s.center_3d.z - 4.0).abs() < EPS);
        }

        let both = solve_arc_constraint(
            &ArcConstraint::TwoTangentsRadius {
                first: QualifiedTarget::from(l1),
                second: QualifiedTarget::from(l2),
                radius: 0.5,
                sagitta: Sagitta::Both,
                arc_ends: (0, 1),
            },
            opts,
        )
        .expect("both");
        assert_eq!(both.len(), 8);

        // Two points + radius on XY.
        let p_sols = solve_arc_constraint(
            &ArcConstraint::TwoTangentsRadius {
                first: QualifiedTarget::point((0.0, 0.0, 0.0)),
                second: QualifiedTarget::point((0.0, 0.5, 0.0)),
                radius: 0.5,
                sagitta: Sagitta::Short,
                arc_ends: (0, 1),
            },
            SolverOptions::default(),
        )
        .expect("2pts rad");
        assert_eq!(p_sols.len(), 2);
    }

    #[test]
    fn solve_2tan_center_on_arcs_lines_points_and_circles() {
        let opts = SolverOptions::default();

        // Two intersecting axes + vertical locus x = 3 -> 2 solutions (centers (3, ±3)).
        let l1 = make_line([-10.0, 0.0, 0.0], [10.0, 0.0, 0.0]);
        let l2 = make_line([0.0, -10.0, 0.0], [0.0, 10.0, 0.0]);
        let locus = make_line([3.0, -10.0, 0.0], [3.0, 10.0, 0.0]);
        let short = solve_arc_constraint(
            &ArcConstraint::TwoTangentsCenterOn {
                first: QualifiedTarget::from(l1.clone()),
                second: QualifiedTarget::from(l2.clone()),
                center_on: ConstraintTarget::from(locus.clone()),
                sagitta: Sagitta::Short,
                arc_ends: (0, 1),
            },
            opts,
        )
        .expect("2tan center_on short");
        let long = solve_arc_constraint(
            &ArcConstraint::TwoTangentsCenterOn {
                first: QualifiedTarget::from(l1),
                second: QualifiedTarget::from(l2),
                center_on: ConstraintTarget::from(locus),
                sagitta: Sagitta::Long,
                arc_ends: (0, 1),
            },
            opts,
        )
        .expect("2tan center_on long");
        assert_eq!(short.len(), 2);
        assert_eq!(long.len(), 2);
        assert!(long[0].arc_length() > short[0].arc_length());

        // Circle + point with circular center_on (from test_constrained_arcs.py).
        let circ = make_circle([0.0, 0.0, 0.0], 5.0);
        let pt = Vector::new(8.0, 1.0, 0.0);
        let circ_locus = make_circle([0.0, 0.0, 0.0], 2.0);
        let circ_on = solve_arc_constraint(
            &ArcConstraint::TwoTangentsCenterOn {
                first: QualifiedTarget::from(circ),
                second: QualifiedTarget::from(pt),
                center_on: ConstraintTarget::from(circ_locus),
                sagitta: Sagitta::Both,
                arc_ends: (0, 1),
            },
            opts,
        )
        .expect("circ + pt + circ locus");
        assert_eq!(circ_on.len(), 4);
        for s in &circ_on {
            assert!(((s.center_3d - pt).length() - s.radius).abs() < EPS);
            assert!((s.center_3d.length() - 2.0).abs() < EPS);
        }
    }

    #[test]
    fn solve_3tan_arcs_circumcircle_and_mixed() {
        let opts = SolverOptions::default();

        // 3 points circumcircle -> 2 arcs (Short + Long) with Both.
        let circ_arcs = solve_arc_constraint(
            &ArcConstraint::ThreeTangents {
                first: QualifiedTarget::point((1.0, 0.0, 0.0)),
                second: QualifiedTarget::point((0.0, 1.0, 0.0)),
                third: QualifiedTarget::point((-1.0, 0.0, 0.0)),
                sagitta: Sagitta::Both,
                arc_ends: (0, 1),
            },
            opts,
        )
        .expect("3 points");
        assert_eq!(circ_arcs.len(), 2);
        for s in &circ_arcs {
            assert!((s.radius - 1.0).abs() < EPS);
            assert!(s.center_3d.length() < EPS);
        }

        // Line + Line + Point -> 2 arcs (1 circle, Short + Long).
        let lx = make_line([0.0, 0.0, 0.0], [10.0, 0.0, 0.0]);
        let ly = make_line([0.0, 0.0, 0.0], [0.0, 10.0, 0.0]);
        let mixed = solve_arc_constraint(
            &ArcConstraint::ThreeTangents {
                first: QualifiedTarget::from(lx),
                second: QualifiedTarget::from(ly),
                third: QualifiedTarget::point((3.0, 3.0, 0.0)),
                sagitta: Sagitta::Both,
                arc_ends: (0, 1),
            },
            opts,
        )
        .expect("2 lines + point");
        assert!(!mixed.is_empty());
        for s in &mixed {
            assert!((s.contact1.point_3d.y).abs() < EPS);
            assert!((s.contact2.expect("contact2").point_3d.x).abs() < EPS);
        }
    }

    #[test]
    fn solve_tan_center_and_tan_center_on_radius() {
        let opts = SolverOptions::default();

        // Point + center -> full circle of radius 5.
        let pc = solve_arc_constraint(
            &ArcConstraint::TangentCenter {
                tangent: QualifiedTarget::point((3.0, 4.0, 0.0)),
                center: Vector::ZERO,
            },
            opts,
        )
        .expect("point center");
        assert_eq!(pc.len(), 1);
        assert!(pc[0].is_full_circle);
        assert!((pc[0].radius - 5.0).abs() < TOLERANCE);

        // Coincident point & center -> empty.
        let empty = solve_arc_constraint(
            &ArcConstraint::TangentCenter {
                tangent: QualifiedTarget::point((1.0, 1.0, 0.0)),
                center: Vector::new(1.0, 1.0, 0.0),
            },
            opts,
        )
        .expect("coincident");
        assert!(empty.is_empty());

        // Short arc at 180..185 deg + center at (2, 0) -> only far tangent (r = 3).
        let arc = make_arc([0.0, 0.0, 0.0], 1.0, PI, PI + 5.0_f64.to_radians());
        let ac = solve_arc_constraint(
            &ArcConstraint::TangentCenter {
                tangent: QualifiedTarget::from(arc),
                center: Vector::new(2.0, 0.0, 0.0),
            },
            opts,
        )
        .expect("arc center");
        assert_eq!(ac.len(), 1);
        assert!((ac[0].radius - 3.0).abs() < EPS);

        // Tangent + center_on Axis::Y + radius = 1 -> 2 full circles at (0, ±1).
        let tor = solve_arc_constraint(
            &ArcConstraint::TangentCenterOnRadius {
                tangent: QualifiedTarget::from(make_line([-5.0, 0.0, 0.0], [5.0, 0.0, 0.0])),
                center_on: ConstraintTarget::Axis(Axis::Y),
                radius: 1.0,
            },
            opts,
        )
        .expect("tan on rad");
        assert_eq!(tor.len(), 2);
        for s in &tor {
            assert!(s.is_full_circle);
            assert!((s.radius - 1.0).abs() < EPS);
            assert!(s.center_3d.x.abs() < EPS);
            assert!((s.center_3d.y.abs() - 1.0).abs() < EPS);
        }
        let upper = solve_closest_arc(
            &ArcConstraint::TangentCenterOnRadius {
                tangent: QualifiedTarget::from(make_line([-5.0, 0.0, 0.0], [5.0, 0.0, 0.0])),
                center_on: ConstraintTarget::Axis(Axis::Y),
                radius: 1.0,
            },
            opts,
            Vector::new(0.0, 5.0, 0.0),
        )
        .expect("closest upper");
        assert!((upper.center_3d.y - 1.0).abs() < EPS);
    }
}
