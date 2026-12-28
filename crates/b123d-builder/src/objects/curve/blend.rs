//! Smooth Bézier blend curve between two existing edges, matching upstream
//! `build123d.BlendCurve` and adding pure-Rust tangent-scale optimization via
//! Nelder-Mead and [`brent_min`] (replacing `scipy.optimize.minimize`).
//!
//! Supports:
//! - [`ContinuityLevel::C0`]: straight line between endpoints.
//! - [`ContinuityLevel::C1`]: cubic Hermite/Bézier curve (4 control points).
//! - [`ContinuityLevel::C2`]: quintic Hermite/Bézier curve (6 control points),
//!   in either parametric (`C2`: unscaled second derivatives) or curvature-
//!   preserving geometric (`G2`: `s^2`-scaled second derivatives) mode.
//!
//! Implements [`BuilderObject`] for [`crate::BuildLine`] (via the generic
//! `B: Builder` impl gated by [`LINE_APPLIES_TO`]).

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{ContinuityLevel, Mode, PositionMode};
use b123d_core::geometry::{Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_topology::one_d::curve_math::brent_min;
use b123d_topology::one_d::Mixin1D;
use b123d_topology::Edge;

use crate::common::builder::{Builder, BuilderObject};
use crate::common::types::{BuilderTag, LINE_APPLIES_TO};

/// 5-point Gauss–Legendre nodes mapped to `[0, 1]`.
const GL5_T: [f64; 5] = [
    0.046_910_077_030_668,
    0.230_765_344_947_158_5,
    0.5,
    0.769_234_655_052_841_5,
    0.953_089_922_969_332,
];

/// 5-point Gauss–Legendre weights summing to `1.0` on `[0, 1]`.
const GL5_W: [f64; 5] = [
    0.118_463_442_528_094_5,
    0.239_314_335_249_683_2,
    0.284_444_444_444_444_4,
    0.239_314_335_249_683_2,
    0.118_463_442_528_094_5,
];

/// Parameters controlling pure-Rust Nelder-Mead tangent-scale optimization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendOptimizeOptions {
    /// Minimum allowed positive tangent scale multiplier.
    pub min_scale: f64,
    /// Maximum allowed positive tangent scale multiplier.
    pub max_scale: f64,
    /// Maximum number of Nelder-Mead iterations.
    pub max_iter: usize,
    /// Convergence tolerance on simplex diameter and objective spread.
    pub tol: f64,
    /// Gentle regularization weight anchoring straight/collinear blends near
    /// their natural chord-proportional tangent speed.
    pub regularization: f64,
}

impl Default for BlendOptimizeOptions {
    fn default() -> Self {
        Self {
            min_scale: 0.05,
            max_scale: 10.0,
            max_iter: 200,
            tol: 1e-6,
            regularization: 1e-4,
        }
    }
}

/// Smooth Bézier transition curve between two existing [`Edge`]s.
///
/// Mirrors upstream `build123d.objects_curve.BlendCurve`.
#[derive(Clone, Debug)]
pub struct BlendCurve {
    curve0: Edge,
    curve1: Edge,
    continuity: ContinuityLevel,
    end_points: Option<(Vector, Vector)>,
    tangent_scalars: (f64, f64),
    geometric_continuity: bool,
    optimize_tangents: bool,
    optimize_options: BlendOptimizeOptions,
    mode: Mode,
}

impl BlendCurve {
    /// Create a new [`BlendCurve`] between `curve0` and `curve1`.
    ///
    /// Defaults match upstream: `continuity = ContinuityLevel::C2`, automatic
    /// closest-endpoint pairing, `tangent_scalars = (1.0, 1.0)`, parametric
    /// `C2` derivatives, no tangent optimization, and `mode = Mode::Add`.
    pub fn new(curve0: Edge, curve1: Edge) -> Self {
        Self {
            curve0,
            curve1,
            continuity: ContinuityLevel::C2,
            end_points: None,
            tangent_scalars: (1.0, 1.0),
            geometric_continuity: false,
            optimize_tangents: false,
            optimize_options: BlendOptimizeOptions::default(),
            mode: Mode::Add,
        }
    }

    /// Set the desired continuity level (`C0`, `C1`, or `C2`).
    #[inline]
    pub fn with_continuity(mut self, continuity: ContinuityLevel) -> Self {
        self.continuity = continuity;
        self
    }

    /// Explicitly specify the connection points on `curve0` and `curve1`.
    ///
    /// Each point must lie within [`TOLERANCE`] of the start (`t=0`) or end
    /// (`t=1`) of its respective curve.
    #[inline]
    pub fn with_end_points(mut self, start: impl VectorLike, end: impl VectorLike) -> Self {
        self.end_points = Some((start.to_vector(), end.to_vector()));
        self
    }

    /// Set tangent scale multipliers `(s0, s1)` applied to the first
    /// derivatives at the chosen endpoints.
    #[inline]
    pub fn with_tangent_scalars(mut self, s0: f64, s1: f64) -> Result<Self> {
        if !s0.is_finite() || !s1.is_finite() {
            return Err(B123dError::invalid_argument(
                "BlendCurve tangent_scalars must be finite",
            ));
        }
        self.tangent_scalars = (s0, s1);
        self.optimize_tangents = false;
        Ok(self)
    }

    /// Checked slice variant of [`Self::with_tangent_scalars`], rejecting
    /// slices whose length is not 2 (matching upstream `ValueError`).
    pub fn with_tangent_scalars_slice(self, scalars: &[f64]) -> Result<Self> {
        if scalars.len() != 2 {
            return Err(B123dError::invalid_argument(
                "tangent_scalars must be a (start, end) pair",
            ));
        }
        self.with_tangent_scalars(scalars[0], scalars[1])
    }

    /// Switch between parametric (`C1`/`C2`, default) and curvature-preserving
    /// geometric (`G1`/`G2`, scaling second derivatives by `s^2`) continuity.
    #[inline]
    pub fn with_geometric_continuity(mut self, geometric: bool) -> Self {
        self.geometric_continuity = geometric;
        self
    }

    /// Optimize tangent scales `(s0, s1)` using pure-Rust Nelder-Mead
    /// minimization of scale-invariant bending energy while enabling
    /// geometric (`G1`/`G2`) curvature-preserving scaling.
    #[inline]
    pub fn with_optimized_tangents(mut self) -> Self {
        self.optimize_tangents = true;
        self.geometric_continuity = true;
        self
    }

    /// Optimize tangent scales `(s0, s1)` with custom [`BlendOptimizeOptions`].
    #[inline]
    pub fn with_optimized_tangents_opts(mut self, options: BlendOptimizeOptions) -> Self {
        self.optimize_tangents = true;
        self.geometric_continuity = true;
        self.optimize_options = options;
        self
    }

    /// Set the combination [`Mode`] when inserted into a [`crate::BuildLine`].
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Resolve endpoint parameters `(u0, u1) ∈ {0.0, 1.0}²` on `(curve0, curve1)`.
    fn resolve_end_params(&self) -> Result<(f64, f64)> {
        let c0_start = self.curve0.position_at(0.0, PositionMode::Parameter)?;
        let c0_end = self.curve0.position_at(1.0, PositionMode::Parameter)?;
        let c1_start = self.curve1.position_at(0.0, PositionMode::Parameter)?;
        let c1_end = self.curve1.position_at(1.0, PositionMode::Parameter)?;

        match self.end_points {
            None => {
                let candidates = [
                    (0.0, 0.0, (c0_start - c1_start).length()),
                    (0.0, 1.0, (c0_start - c1_end).length()),
                    (1.0, 0.0, (c0_end - c1_start).length()),
                    (1.0, 1.0, (c0_end - c1_end).length()),
                ];
                let best = candidates
                    .into_iter()
                    .min_by(|a, b| a.2.total_cmp(&b.2))
                    .expect("non-empty candidate list");
                Ok((best.0, best.1))
            }
            Some((given0, given1)) => {
                let u0 = match_endpoint_param(given0, c0_start, c0_end)?;
                let u1 = match_endpoint_param(given1, c1_start, c1_end)?;
                Ok((u0, u1))
            }
        }
    }

    /// Resolve the effective tangent scales `(s0, s1)`, running Nelder-Mead
    /// optimization when enabled.
    pub fn resolve_tangent_scalars(&self) -> Result<(f64, f64)> {
        if !self.optimize_tangents || self.continuity == ContinuityLevel::C0 {
            return Ok(self.tangent_scalars);
        }
        let (u0, u1) = self.resolve_end_params()?;
        let p0 = self.curve0.position_at(u0, PositionMode::Parameter)?;
        let p1 = self.curve1.position_at(u1, PositionMode::Parameter)?;
        let d0 = self.curve0.derivative_at(u0, 1, PositionMode::Parameter)?;
        let d1 = self.curve1.derivative_at(u1, 1, PositionMode::Parameter)?;
        let (k0, k1) = if self.continuity == ContinuityLevel::C2 {
            (
                self.curve0.derivative_at(u0, 2, PositionMode::Parameter)?,
                self.curve1.derivative_at(u1, 2, PositionMode::Parameter)?,
            )
        } else {
            (Vector::ZERO, Vector::ZERO)
        };
        Ok(optimize_blend_scales_nelder_mead(
            p0,
            d0,
            k0,
            p1,
            d1,
            k1,
            self.continuity,
            self.optimize_options,
        ))
    }

    /// Compute the exact Bézier control points for this blend curve (`2` for
    /// `C0`, `4` for `C1`/`G1`, `6` for `C2`/`G2`).
    pub fn solve_control_points(&self) -> Result<Vec<Vector>> {
        let (u0, u1) = self.resolve_end_params()?;
        let p0 = self.curve0.position_at(u0, PositionMode::Parameter)?;
        let p_end = self.curve1.position_at(u1, PositionMode::Parameter)?;

        if self.continuity == ContinuityLevel::C0 {
            return Ok(vec![p0, p_end]);
        }

        let d0_raw = self.curve0.derivative_at(u0, 1, PositionMode::Parameter)?;
        let d1_raw = self.curve1.derivative_at(u1, 1, PositionMode::Parameter)?;

        let (s0, s1) = if self.optimize_tangents {
            let (k0_raw, k1_raw) = if self.continuity == ContinuityLevel::C2 {
                (
                    self.curve0.derivative_at(u0, 2, PositionMode::Parameter)?,
                    self.curve1.derivative_at(u1, 2, PositionMode::Parameter)?,
                )
            } else {
                (Vector::ZERO, Vector::ZERO)
            };
            optimize_blend_scales_nelder_mead(
                p0,
                d0_raw,
                k0_raw,
                p_end,
                d1_raw,
                k1_raw,
                self.continuity,
                self.optimize_options,
            )
        } else {
            self.tangent_scalars
        };

        let d0 = d0_raw * s0;
        let d1 = d1_raw * s1;

        if self.continuity == ContinuityLevel::C1 {
            let p1 = p0 + d0 * (1.0 / 3.0);
            let p2 = p_end - d1 * (1.0 / 3.0);
            Ok(vec![p0, p1, p2, p_end])
        } else {
            let k0_raw = self.curve0.derivative_at(u0, 2, PositionMode::Parameter)?;
            let k1_raw = self.curve1.derivative_at(u1, 2, PositionMode::Parameter)?;
            let (k0, k1) = if self.geometric_continuity {
                (k0_raw * (s0 * s0), k1_raw * (s1 * s1))
            } else {
                (k0_raw, k1_raw)
            };
            let p1 = p0 + d0 * (1.0 / 5.0);
            let p2 = p0 + d0 * (2.0 / 5.0) + k0 * (1.0 / 20.0);
            let p4 = p_end - d1 * (1.0 / 5.0);
            let p3 = p_end - d1 * (2.0 / 5.0) + k1 * (1.0 / 20.0);
            Ok(vec![p0, p1, p2, p3, p4, p_end])
        }
    }
}

impl<B: Builder> BuilderObject<B> for BlendCurve {
    type Built = Edge;

    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "BlendCurve"
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }

    fn build_local(&self) -> Result<Edge> {
        let poles = self.solve_control_points()?;
        if self.continuity == ContinuityLevel::C0 {
            Edge::make_line(poles[0], poles[1])
        } else {
            Edge::make_bezier(&poles, None)
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust Bézier Fairness Objective & Nelder-Mead Optimizer
// ---------------------------------------------------------------------------

fn match_endpoint_param(given: Vector, start: Vector, end: Vector) -> Result<f64> {
    if (given - start).length() < TOLERANCE {
        Ok(0.0)
    } else if (given - end).length() < TOLERANCE {
        Ok(1.0)
    } else {
        Err(B123dError::invalid_argument(
            "end_points must be at either the start or end of a curve",
        ))
    }
}

/// Evaluate exact scale-invariant bending energy `L * ∫ κ(t)² ||B'(t)|| dt`
/// (plus tiny regularization toward `s_ref`) for a cubic (`C1`/`G1`) or
/// quintic (`C2`/`G2`) Hermite Bézier curve.
#[allow(clippy::too_many_arguments)]
fn blend_energy(
    p0: Vector,
    d0: Vector,
    k0: Vector,
    p_end: Vector,
    d1: Vector,
    k1: Vector,
    continuity: ContinuityLevel,
    s0: f64,
    s1: f64,
    s_ref: f64,
    opts: BlendOptimizeOptions,
) -> f64 {
    if !s0.is_finite()
        || !s1.is_finite()
        || s0 < opts.min_scale
        || s1 < opts.min_scale
        || s0 > opts.max_scale
        || s1 > opts.max_scale
    {
        return 1e30;
    }

    let sd0 = d0 * s0;
    let sd1 = d1 * s1;
    let mut arc_len = 0.0_f64;
    let mut bend_int = 0.0_f64;

    if continuity == ContinuityLevel::C1 {
        let p1 = p0 + sd0 * (1.0 / 3.0);
        let p2 = p_end - sd1 * (1.0 / 3.0);
        // First-difference poles for B'(t) (degree 2) and second-difference for B''(t) (degree 1).
        let q0 = p1 - p0;
        let q1 = p2 - p1;
        let q2 = p_end - p2;
        let r0 = q1 - q0;
        let r1 = q2 - q1;

        for i in 0..5 {
            let t = GL5_T[i];
            let mt = 1.0 - t;
            let b1 = (q0 * (mt * mt) + q1 * (2.0 * mt * t) + q2 * (t * t)) * 3.0;
            let b2 = (r0 * mt + r1 * t) * 6.0;
            let speed = b1.length();
            if speed <= 1e-12 {
                return 1e30;
            }
            let cross_mag = b1.cross(b2).length();
            // κ² * speed = (|b1 × b2| / speed^3)^2 * speed = |b1 × b2|^2 / speed^5
            let w = GL5_W[i];
            arc_len += w * speed;
            bend_int += w * (cross_mag * cross_mag) / speed.powi(5);
        }
    } else {
        // Curvature-preserving G2 scaling: B''(0) = s0^2 * k0, B''(1) = s1^2 * k1.
        let sk0 = k0 * (s0 * s0);
        let sk1 = k1 * (s1 * s1);
        let p1 = p0 + sd0 * (1.0 / 5.0);
        let p2 = p0 + sd0 * (2.0 / 5.0) + sk0 * (1.0 / 20.0);
        let p4 = p_end - sd1 * (1.0 / 5.0);
        let p3 = p_end - sd1 * (2.0 / 5.0) + sk1 * (1.0 / 20.0);

        let q = [p1 - p0, p2 - p1, p3 - p2, p4 - p3, p_end - p4];
        let r = [q[1] - q[0], q[2] - q[1], q[3] - q[2], q[4] - q[3]];

        for i in 0..5 {
            let t = GL5_T[i];
            let mt = 1.0 - t;
            let mt2 = mt * mt;
            let mt3 = mt2 * mt;
            let mt4 = mt3 * mt;
            let t2 = t * t;
            let t3 = t2 * t;
            let t4 = t3 * t;

            let b1 = (q[0] * mt4
                + q[1] * (4.0 * mt3 * t)
                + q[2] * (6.0 * mt2 * t2)
                + q[3] * (4.0 * mt * t3)
                + q[4] * t4)
                * 5.0;
            let b2 =
                (r[0] * mt3 + r[1] * (3.0 * mt2 * t) + r[2] * (3.0 * mt * t2) + r[3] * t3) * 20.0;
            let speed = b1.length();
            if speed <= 1e-12 {
                return 1e30;
            }
            let cross_mag = b1.cross(b2).length();
            let w = GL5_W[i];
            arc_len += w * speed;
            bend_int += w * (cross_mag * cross_mag) / speed.powi(5);
        }
    }

    let reg = opts.regularization * ((s0 - s_ref).powi(2) + (s1 - s_ref).powi(2));
    arc_len * bend_int + reg
}

/// Optimize blend tangent scales `(s0, s1)` by minimizing scale-invariant
/// bending energy via 1D [`brent_min`] initialization followed by pure-Rust
/// 2D Nelder-Mead simplex search.
#[allow(clippy::too_many_arguments)]
pub fn optimize_blend_scales_nelder_mead(
    p0: Vector,
    d0: Vector,
    k0: Vector,
    p_end: Vector,
    d1: Vector,
    k1: Vector,
    continuity: ContinuityLevel,
    opts: BlendOptimizeOptions,
) -> (f64, f64) {
    let chord = (p_end - p0).length();
    let d0_len = d0.length();
    let d1_len = d1.length();
    let avg_d = 0.5 * (d0_len + d1_len);
    if chord <= 1e-12 || d0_len <= 1e-12 || d1_len <= 1e-12 || avg_d <= 1e-12 {
        return (1.0, 1.0);
    }

    let s_ref = (chord / avg_d).clamp(opts.min_scale, opts.max_scale);
    let eval =
        |s0: f64, s1: f64| blend_energy(p0, d0, k0, p_end, d1, k1, continuity, s0, s1, s_ref, opts);

    // Seed the simplex using bounded 1D Brent minimization along the symmetric
    // diagonal s0 = s1 = s.
    let s_diag = brent_min(|s| eval(s, s), opts.min_scale, opts.max_scale, 1e-4, 60)
        .map(|res| res.x)
        .unwrap_or(s_ref);

    let step = (0.25 * s_diag).max(0.1);
    let clamp = |s: f64| s.clamp(opts.min_scale, opts.max_scale);

    let mut simplex = [
        [s_diag, s_diag],
        [clamp(s_diag + step), s_diag],
        [s_diag, clamp(s_diag + step)],
    ];
    let mut vals = [
        eval(simplex[0][0], simplex[0][1]),
        eval(simplex[1][0], simplex[1][1]),
        eval(simplex[2][0], simplex[2][1]),
    ];

    const ALPHA: f64 = 1.0; // reflection
    const GAMMA: f64 = 2.0; // expansion
    const RHO: f64 = 0.5; // contraction
    const SIGMA: f64 = 0.5; // shrink

    for _ in 0..opts.max_iter {
        // Sort vertices so vals[0] <= vals[1] <= vals[2].
        let mut order = [0usize, 1, 2];
        order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
        let s_best = simplex[order[0]];
        let s_mid = simplex[order[1]];
        let s_worst = simplex[order[2]];
        let f_best = vals[order[0]];
        let f_mid = vals[order[1]];
        let f_worst = vals[order[2]];
        simplex = [s_best, s_mid, s_worst];
        vals = [f_best, f_mid, f_worst];

        let diam = ((simplex[1][0] - simplex[0][0]).hypot(simplex[1][1] - simplex[0][1]))
            .max((simplex[2][0] - simplex[0][0]).hypot(simplex[2][1] - simplex[0][1]));
        let f_spread = (vals[2] - vals[0]).abs();
        if diam <= opts.tol && f_spread <= opts.tol * (1.0 + vals[0].abs()) {
            break;
        }

        let centroid = [
            0.5 * (simplex[0][0] + simplex[1][0]),
            0.5 * (simplex[0][1] + simplex[1][1]),
        ];

        // Reflection
        let xr = [
            centroid[0] + ALPHA * (centroid[0] - simplex[2][0]),
            centroid[1] + ALPHA * (centroid[1] - simplex[2][1]),
        ];
        let fr = eval(xr[0], xr[1]);

        if fr >= vals[0] && fr < vals[1] {
            simplex[2] = xr;
            vals[2] = fr;
        } else if fr < vals[0] {
            // Expansion
            let xe = [
                centroid[0] + GAMMA * (xr[0] - centroid[0]),
                centroid[1] + GAMMA * (xr[1] - centroid[1]),
            ];
            let fe = eval(xe[0], xe[1]);
            if fe < fr {
                simplex[2] = xe;
                vals[2] = fe;
            } else {
                simplex[2] = xr;
                vals[2] = fr;
            }
        } else {
            // Contraction (outside if fr < f_worst, else inside)
            let xc = if fr < vals[2] {
                [
                    centroid[0] + RHO * (xr[0] - centroid[0]),
                    centroid[1] + RHO * (xr[1] - centroid[1]),
                ]
            } else {
                [
                    centroid[0] + RHO * (simplex[2][0] - centroid[0]),
                    centroid[1] + RHO * (simplex[2][1] - centroid[1]),
                ]
            };
            let fc = eval(xc[0], xc[1]);
            if fc < fr.min(vals[2]) {
                simplex[2] = xc;
                vals[2] = fc;
            } else {
                // Shrink toward best vertex.
                for i in 1..3 {
                    simplex[i] = [
                        simplex[0][0] + SIGMA * (simplex[i][0] - simplex[0][0]),
                        simplex[0][1] + SIGMA * (simplex[i][1] - simplex[0][1]),
                    ];
                    vals[i] = eval(simplex[i][0], simplex[i][1]);
                }
            }
        }
    }

    let best_idx = (0..3)
        .min_by(|&a, &b| vals[a].total_cmp(&vals[b]))
        .unwrap_or(0);
    (simplex[best_idx][0], simplex[best_idx][1])
}

// ---------------------------------------------------------------------------
// Unit tests (mirrors upstream `tests/test_blendcurve.py`)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::types::BuildLine;
    use b123d_core::enums::{GeomType, Select};
    use b123d_core::geometry::Plane;
    use b123d_topology::Shape;

    fn assert_vec_close(actual: Vector, expected: Vector, tol: f64, label: &str) {
        let dist = (actual - expected).length();
        assert!(
            dist <= tol,
            "{label}: expected {expected:?}, got {actual:?} (dist = {dist:.3e})"
        );
    }

    fn make_test_edges() -> (Edge, Edge) {
        // Arc + spline pair matching upstream `test_blendcurve.py`.
        let arc = Edge::make_circle(
            5.0,
            Plane::xy().shift_origin((-10.0, 3.0, 0.0)).unwrap(),
            -10.0,
            200.0,
        )
        .unwrap()
        .reversed()
        .unwrap();
        let spline_pts = vec![(2.0, -4.0, 0.0), (5.0, -13.0, 0.0), (8.0, -4.0, 0.0)];
        let spline = Edge::make_spline(&spline_pts, TOLERANCE, false).unwrap();
        (arc, spline)
    }

    #[test]
    fn c0_positions_match_closest_endpoints() {
        let a = Edge::make_line((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)).unwrap();
        let b = Edge::make_line((2.0, 0.0, 0.0), (2.0, 1.0, 0.0)).unwrap();
        let bc_spec = BlendCurve::new(a.clone(), b.clone()).with_continuity(ContinuityLevel::C0);
        let bc = <BlendCurve as BuilderObject<BuildLine>>::build_local(&bc_spec).unwrap();

        assert_vec_close(
            bc.position_at(0.0, PositionMode::Parameter).unwrap(),
            a.position_at(1.0, PositionMode::Parameter).unwrap(),
            TOLERANCE,
            "c0 start",
        );
        assert_vec_close(
            bc.position_at(1.0, PositionMode::Parameter).unwrap(),
            b.position_at(0.0, PositionMode::Parameter).unwrap(),
            TOLERANCE,
            "c0 end",
        );
        assert_eq!(bc.geom_type().unwrap(), GeomType::Line);
    }

    #[test]
    fn c1_and_c2_derivatives_match_with_scalars() {
        let (m1, m2) = make_test_edges();
        let start_pt = m1.position_at(1.0, PositionMode::Parameter).unwrap();
        let end_pt = m2.position_at(0.0, PositionMode::Parameter).unwrap();
        let (s0, s1) = (1.7, 0.8);

        for continuity in [ContinuityLevel::C1, ContinuityLevel::C2] {
            let bc_spec = BlendCurve::new(m1.clone(), m2.clone())
                .with_continuity(continuity)
                .with_end_points(start_pt, end_pt)
                .with_tangent_scalars(s0, s1)
                .unwrap();
            let bc = <BlendCurve as BuilderObject<BuildLine>>::build_local(&bc_spec).unwrap();

            assert_vec_close(
                bc.position_at(0.0, PositionMode::Parameter).unwrap(),
                start_pt,
                TOLERANCE,
                "pos start",
            );
            assert_vec_close(
                bc.position_at(1.0, PositionMode::Parameter).unwrap(),
                end_pt,
                TOLERANCE,
                "pos end",
            );

            let exp_d1_0 = m1.derivative_at(1.0, 1, PositionMode::Parameter).unwrap() * s0;
            let exp_d1_1 = m2.derivative_at(0.0, 1, PositionMode::Parameter).unwrap() * s1;
            let got_d1_0 = bc.derivative_at(0.0, 1, PositionMode::Parameter).unwrap();
            let got_d1_1 = bc.derivative_at(1.0, 1, PositionMode::Parameter).unwrap();

            assert_vec_close(got_d1_0, exp_d1_0, 1e-4, "d1 start");
            assert_vec_close(got_d1_1, exp_d1_1, 1e-4, "d1 end");

            // Single-span Bézier is represented as a clamped BSplineCurve in OCCT.
            assert!(matches!(
                bc.geom_type().unwrap(),
                GeomType::Bezier | GeomType::BSpline
            ));

            if continuity == ContinuityLevel::C2 {
                let exp_d2_0 = m1.derivative_at(1.0, 2, PositionMode::Parameter).unwrap();
                let exp_d2_1 = m2.derivative_at(0.0, 2, PositionMode::Parameter).unwrap();
                let got_d2_0 = bc.derivative_at(0.0, 2, PositionMode::Parameter).unwrap();
                let got_d2_1 = bc.derivative_at(1.0, 2, PositionMode::Parameter).unwrap();
                assert_vec_close(got_d2_0, exp_d2_0, 1e-3, "d2 start");
                assert_vec_close(got_d2_1, exp_d2_1, 1e-3, "d2 end");
            }
        }
    }

    #[test]
    fn optimized_g1_and_g2_blends_preserve_tangency_and_curvature() {
        // Semicircular U-turn test: optimal cubic blend approaches semicircle curvature.
        let l1 = Edge::make_line((-1.0, -2.0, 0.0), (-1.0, 0.0, 0.0)).unwrap();
        let l2 = Edge::make_line((1.0, 0.0, 0.0), (1.0, -2.0, 0.0)).unwrap();
        let g1_builder = BlendCurve::new(l1.clone(), l2.clone())
            .with_continuity(ContinuityLevel::C1)
            .with_end_points((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
            .with_optimized_tangents();
        let (s0, s1) = g1_builder.resolve_tangent_scalars().unwrap();
        assert!(s0 > 0.5 && s1 > 0.5);
        assert!(
            (s0 - s1).abs() < 0.05,
            "symmetric U-turn scales should match: ({s0}, {s1})"
        );
        let g1_edge = <BlendCurve as BuilderObject<BuildLine>>::build_local(&g1_builder).unwrap();
        assert_vec_close(
            g1_edge.tangent_at(0.0, PositionMode::Parameter).unwrap(),
            Vector::new(0.0, 1.0, 0.0),
            1e-4,
            "g1 start tangent",
        );
        assert_vec_close(
            g1_edge.tangent_at(1.0, PositionMode::Parameter).unwrap(),
            Vector::new(0.0, -1.0, 0.0),
            1e-4,
            "g1 end tangent",
        );

        // Curvature-preserving G2 blend between arc and spline.
        let (m1, m2) = make_test_edges();
        let start_pt = m1.position_at(1.0, PositionMode::Parameter).unwrap();
        let end_pt = m2.position_at(0.0, PositionMode::Parameter).unwrap();
        let g2_spec = BlendCurve::new(m1.clone(), m2.clone())
            .with_continuity(ContinuityLevel::C2)
            .with_end_points(start_pt, end_pt)
            .with_optimized_tangents();
        let g2_edge = <BlendCurve as BuilderObject<BuildLine>>::build_local(&g2_spec).unwrap();
        let k0_exp = m1.curvature_at(1.0, PositionMode::Parameter).unwrap();
        let k0_got = g2_edge.curvature_at(0.0, PositionMode::Parameter).unwrap();
        assert!(
            (k0_got - k0_exp).abs() < 1e-3,
            "G2 curvature mismatch at start: expected {k0_exp}, got {k0_got}"
        );
    }

    #[test]
    fn invalid_inputs_and_build_line_integration() {
        let (m1, m2) = make_test_edges();
        assert!(BlendCurve::new(m1.clone(), m2.clone())
            .with_tangent_scalars_slice(&[1.0])
            .is_err());

        let bad_pt = m1.position_at(0.5, PositionMode::Parameter).unwrap();
        let end_pt = m2.position_at(0.0, PositionMode::Parameter).unwrap();
        let bad_spec = BlendCurve::new(m1.clone(), m2.clone()).with_end_points(bad_pt, end_pt);
        assert!(<BlendCurve as BuilderObject<BuildLine>>::build_local(&bad_spec).is_err());

        let mut line = BuildLine::new();
        let edge = line
            .add_object(&BlendCurve::new(m1, m2).with_continuity(ContinuityLevel::C1))
            .unwrap();
        assert!(edge.length().unwrap() > 0.0);
        assert_eq!(line.edges(Select::All).unwrap().len(), 1);
        let _s: Shape = edge.into();
    }
}
