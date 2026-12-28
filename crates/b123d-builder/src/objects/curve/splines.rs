//! Freeform and helical curve objects for [`BuildLine`]:
//! - [`Bezier`]
//! - [`BSpline`]
//! - [`Spline`]
//! - [`Helix`]

use b123d_core::enums::Mode;
use b123d_core::geometry::{Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_topology::Edge;

use crate::common::{BuildLine, BuilderObject, BuilderTag, LINE_APPLIES_TO};

/// Default approximation tolerance used when fitting sampled B-splines or
/// Hermite tangents to an OCCT `Geom_BSplineCurve`.
const SPLINE_FIT_TOL: f64 = 1e-6;

/// Samples per knot span when evaluating general multi-span B-splines.
const BSPLINE_SAMPLES_PER_SPAN: usize = 24;

/// Samples per Hermite segment when fitting a [`Spline`] with tangents.
const HERMITE_SAMPLES_PER_SEG: usize = 24;

// ---------------------------------------------------------------------------
// Bezier
// ---------------------------------------------------------------------------

/// Line object: rational or non-rational single-span Bézier curve defined by
/// control points and optional positive weights.
///
/// Mirrors upstream `build123d.objects_curve.Bezier`.
#[derive(Clone, Debug, PartialEq)]
pub struct Bezier {
    /// Control points (poles) defining the Bézier curve (`2..=25`).
    pub control_points: Vec<Vector>,
    /// Optional per-control-point positive weights for a rational Bézier curve.
    pub weights: Option<Vec<f64>>,
    /// Combination mode when added to [`BuildLine`].
    pub mode: Mode,
}

impl Bezier {
    /// Create a non-rational [`Bezier`] curve from control points.
    pub fn new<I, P>(control_points: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: VectorLike,
    {
        Self {
            control_points: control_points.into_iter().map(|p| p.to_vector()).collect(),
            weights: None,
            mode: Mode::Add,
        }
    }

    /// Supply positive per-control-point weights to create a rational Bézier.
    #[inline]
    pub fn with_weights(mut self, weights: impl Into<Vec<f64>>) -> Self {
        self.weights = Some(weights.into());
        self
    }

    /// Override the combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the Bézier curve as an [`Edge`].
    pub fn build(&self) -> Result<Edge> {
        Edge::make_bezier(&self.control_points, self.weights.as_deref())
    }
}

impl BuilderObject<BuildLine> for Bezier {
    type Built = Edge;
    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Bezier"
    }

    fn build_local(&self) -> Result<Edge> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// BSpline
// ---------------------------------------------------------------------------

/// Line object: B-spline curve defined by control points, a knot vector,
/// polynomial degree, optional rational weights, and a periodic flag.
///
/// Mirrors upstream `build123d.objects_curve.BSpline`.
///
/// Single clamped Bézier spans delegate directly to [`Edge::make_bezier`] for
/// an exact representation; general multi-span or periodic NURBS curves are
/// evaluated with exact rational De Boor's algorithm and fitted via
/// [`Edge::make_spline`].
#[derive(Clone, Debug, PartialEq)]
pub struct BSpline {
    /// Control points (poles).
    pub control_points: Vec<Vector>,
    /// Non-decreasing knot sequence (with repeated values for multiplicities).
    pub knots: Vec<f64>,
    /// Polynomial degree `p >= 1`.
    pub degree: usize,
    /// Optional positive per-control-point weights.
    pub weights: Option<Vec<f64>>,
    /// Whether the spline wraps periodically.
    pub periodic: bool,
    /// Combination mode when added to [`BuildLine`].
    pub mode: Mode,
}

impl BSpline {
    /// Create a non-rational, open [`BSpline`].
    pub fn new<I, P>(control_points: I, knots: Vec<f64>, degree: usize) -> Self
    where
        I: IntoIterator<Item = P>,
        P: VectorLike,
    {
        Self {
            control_points: control_points.into_iter().map(|p| p.to_vector()).collect(),
            knots,
            degree,
            weights: None,
            periodic: false,
            mode: Mode::Add,
        }
    }

    /// Supply positive per-control-point weights for a rational B-spline.
    #[inline]
    pub fn with_weights(mut self, weights: impl Into<Vec<f64>>) -> Self {
        self.weights = Some(weights.into());
        self
    }

    /// Set whether the B-spline is periodic.
    #[inline]
    pub fn with_periodic(mut self, periodic: bool) -> Self {
        self.periodic = periodic;
        self
    }

    /// Override the combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the B-spline curve as an [`Edge`].
    pub fn build(&self) -> Result<Edge> {
        let n = self.control_points.len();
        let p = self.degree;
        if p == 0 {
            return Err(B123dError::invalid_argument("BSpline degree must be >= 1"));
        }
        if n <= p {
            return Err(B123dError::invalid_argument(format!(
                "BSpline requires at least degree + 1 ({}) control points, got {n}",
                p + 1
            )));
        }
        for &k in &self.knots {
            if !k.is_finite() {
                return Err(B123dError::invalid_argument("BSpline knots must be finite"));
            }
        }
        for w in self.knots.windows(2) {
            if w[1] < w[0] {
                return Err(B123dError::invalid_argument(
                    "BSpline knots must be non-decreasing",
                ));
            }
        }
        if let Some(ref w) = self.weights {
            if w.len() != n {
                return Err(B123dError::invalid_argument(format!(
                    "BSpline expected {n} weights matching control points, got {}",
                    w.len()
                )));
            }
            for &val in w {
                if !val.is_finite() || val <= 0.0 {
                    return Err(B123dError::invalid_argument(format!(
                        "BSpline weights must be finite and positive, got {val}"
                    )));
                }
            }
        }

        // Expand control points and knots for periodic B-splines using the
        // standard wrap-around convention.
        let (eff_poles, eff_weights, eff_knots): (Vec<Vector>, Vec<f64>, Vec<f64>) = if self
            .periodic
        {
            let mut poles = self.control_points.clone();
            let mut weights = self
                .weights
                .clone()
                .unwrap_or_else(|| vec![1.0; self.control_points.len()]);
            let mut knots = self.knots.clone();
            if knots.len() < p + 2 {
                return Err(B123dError::invalid_argument(
                    "BSpline periodic knot vector is too short for degree",
                ));
            }
            if poles.len() + p + 1 != knots.len() {
                let expected = n + p + 1;
                if knots.len() == n + 1 {
                    let period = knots[knots.len() - 1] - knots[0];
                    let mut ext_knots = Vec::with_capacity(n + 2 * p + 1);
                    for &k in &knots[(n - p)..n] {
                        ext_knots.push(k - period);
                    }
                    ext_knots.extend_from_slice(&knots);
                    for &k in &knots[1..=p] {
                        ext_knots.push(k + period);
                    }
                    knots = ext_knots;
                } else if knots.len() != expected {
                    return Err(B123dError::invalid_argument(format!(
                        "BSpline periodic knots length ({}) must equal n + p + 1 ({expected})",
                        knots.len()
                    )));
                }
                poles.extend_from_slice(&self.control_points[..p]);
                let first_w: Vec<f64> = weights[..p].to_vec();
                weights.extend(first_w);
            }
            (poles, weights, knots)
        } else {
            let expected_knots = n + p + 1;
            if self.knots.len() != expected_knots {
                return Err(B123dError::invalid_argument(format!(
                        "BSpline knots length ({}) must equal control_points.len() + degree + 1 ({expected_knots})",
                        self.knots.len()
                    )));
            }
            let weights = self.weights.clone().unwrap_or_else(|| vec![1.0; n]);
            (self.control_points.clone(), weights, self.knots.clone())
        };

        // Fast exact path for a single clamped Bézier span.
        if !self.periodic && n == p + 1 {
            let k_start = eff_knots[0];
            let k_end = eff_knots[eff_knots.len() - 1];
            let is_clamped_bezier = eff_knots[..=p]
                .iter()
                .all(|&k| (k - k_start).abs() <= 1e-12)
                && eff_knots[n..].iter().all(|&k| (k - k_end).abs() <= 1e-12);
            if is_clamped_bezier {
                return Edge::make_bezier(&self.control_points, self.weights.as_deref());
            }
        }

        // General rational De Boor evaluation across each non-empty knot span.
        let m = eff_knots.len() - 1;
        let u_min = eff_knots[p];
        let u_max = eff_knots[m - p];
        if u_max <= u_min {
            return Err(B123dError::invalid_geometry(
                "BSpline parameter domain [u_min, u_max] is empty",
            ));
        }

        let mut spans: Vec<(f64, f64)> = Vec::new();
        for i in p..(m - p) {
            let a = eff_knots[i];
            let b = eff_knots[i + 1];
            if b - a > 1e-12 {
                spans.push((a, b));
            }
        }
        if spans.is_empty() {
            return Err(B123dError::invalid_geometry(
                "BSpline contains no non-degenerate knot spans",
            ));
        }

        let mut samples = Vec::with_capacity(spans.len() * BSPLINE_SAMPLES_PER_SPAN + 1);
        for (si, &(a, b)) in spans.iter().enumerate() {
            let start_j = if si == 0 { 0 } else { 1 };
            for j in start_j..=BSPLINE_SAMPLES_PER_SPAN {
                let t = (j as f64) / (BSPLINE_SAMPLES_PER_SPAN as f64);
                let u = if si + 1 == spans.len() && j == BSPLINE_SAMPLES_PER_SPAN {
                    u_max
                } else {
                    a + t * (b - a)
                };
                samples.push(eval_rational_de_boor(
                    &eff_poles,
                    &eff_weights,
                    &eff_knots,
                    p,
                    u,
                ));
            }
        }

        Edge::make_spline(&samples, SPLINE_FIT_TOL, self.periodic)
    }
}

/// Evaluate a rational B-spline at parameter `u` via De Boor's algorithm in
/// homogeneous coordinates `(w * x, w * y, w * z, w)`.
fn eval_rational_de_boor(
    poles: &[Vector],
    weights: &[f64],
    knots: &[f64],
    degree: usize,
    u: f64,
) -> Vector {
    let n_minus_1 = poles.len() - 1;
    let mut k = degree;
    if u >= knots[n_minus_1 + 1] {
        k = n_minus_1;
    } else {
        for i in degree..=n_minus_1 {
            if u >= knots[i] && u < knots[i + 1] {
                k = i;
                break;
            }
        }
    }

    let mut d: Vec<[f64; 4]> = Vec::with_capacity(degree + 1);
    for j in 0..=degree {
        let idx = k - degree + j;
        let w = weights[idx];
        let pt = poles[idx];
        d.push([pt.x * w, pt.y * w, pt.z * w, w]);
    }

    for r in 1..=degree {
        for j in (r..=degree).rev() {
            let i = k - degree + j;
            let denom = knots[i + degree + 1 - r] - knots[i];
            let alpha = if denom.abs() <= 1e-15 {
                0.0
            } else {
                (u - knots[i]) / denom
            };
            let inv = 1.0 - alpha;
            for c in 0..4 {
                d[j][c] = inv * d[j - 1][c] + alpha * d[j][c];
            }
        }
    }

    let w = d[degree][3];
    if w.abs() <= 1e-15 {
        Vector::new(d[degree][0], d[degree][1], d[degree][2])
    } else {
        Vector::new(d[degree][0] / w, d[degree][1] / w, d[degree][2] / w)
    }
}

impl BuilderObject<BuildLine> for BSpline {
    type Built = Edge;
    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "BSpline"
    }

    fn build_local(&self) -> Result<Edge> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// Spline
// ---------------------------------------------------------------------------

/// Line object: smooth interpolated spline passing through `points`, with
/// optional endpoint or per-point tangent constraints and periodic closure.
///
/// Mirrors upstream `build123d.objects_curve.Spline`.
#[derive(Clone, Debug, PartialEq)]
pub struct Spline {
    /// Points the spline passes through.
    pub points: Vec<Vector>,
    /// Optional tangents (either length `2` for endpoints or length `points.len()`).
    pub tangents: Option<Vec<Vector>>,
    /// Optional tangent scale factors matching `tangents`.
    pub tangent_scalars: Option<Vec<f64>>,
    /// Whether the spline is closed/periodic.
    pub periodic: bool,
    /// Combination mode when added to [`BuildLine`].
    pub mode: Mode,
}

impl Spline {
    /// Create an open [`Spline`] through `points`.
    pub fn new<I, P>(points: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: VectorLike,
    {
        Self {
            points: points.into_iter().map(|p| p.to_vector()).collect(),
            tangents: None,
            tangent_scalars: None,
            periodic: false,
            mode: Mode::Add,
        }
    }

    /// Constrain endpoint (length `2`) or per-point (length `points.len()`)
    /// tangent directions.
    pub fn with_tangents<I, P>(mut self, tangents: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: VectorLike,
    {
        self.tangents = Some(tangents.into_iter().map(|p| p.to_vector()).collect());
        self
    }

    /// Scale the provided tangent vectors.
    #[inline]
    pub fn with_tangent_scalars(mut self, scalars: impl Into<Vec<f64>>) -> Self {
        self.tangent_scalars = Some(scalars.into());
        self
    }

    /// Set whether the spline is closed and periodic.
    #[inline]
    pub fn with_periodic(mut self, periodic: bool) -> Self {
        self.periodic = periodic;
        self
    }

    /// Override the combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the spline as an [`Edge`].
    pub fn build(&self) -> Result<Edge> {
        let n = self.points.len();
        if n < 2 {
            return Err(B123dError::invalid_argument(
                "Spline requires at least two points",
            ));
        }

        let Some(ref raw_tangents) = self.tangents else {
            return Edge::make_spline(&self.points, SPLINE_FIT_TOL, self.periodic);
        };

        if raw_tangents.len() != 2 && raw_tangents.len() != n {
            return Err(B123dError::invalid_argument(format!(
                "Spline tangents length ({}) must be 2 or match points length ({n})",
                raw_tangents.len()
            )));
        }

        let unit_tangents: Vec<Vector> = raw_tangents
            .iter()
            .map(|t| {
                t.try_normalized().map_err(|_| {
                    B123dError::invalid_argument("Spline tangent vectors must be non-zero")
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let scalars: Vec<f64> = match &self.tangent_scalars {
            Some(s) => {
                if s.len() != unit_tangents.len() {
                    return Err(B123dError::invalid_argument(format!(
                        "Spline tangent_scalars length ({}) must match tangents length ({})",
                        s.len(),
                        unit_tangents.len()
                    )));
                }
                s.clone()
            }
            None => vec![1.0; unit_tangents.len()],
        };

        let scaled_tangents: Vec<Vector> = unit_tangents
            .into_iter()
            .zip(scalars.iter())
            .map(|(t, &s)| t * s)
            .collect();

        // Determine per-point tangent vectors (Catmull-Rom chords for unconstrained
        // interior points when only endpoint tangents were supplied).
        let use_auto_scale = self.tangent_scalars.is_none();
        let mut pt_tangents: Vec<Vector> = Vec::with_capacity(n);
        if scaled_tangents.len() == n {
            for (i, &st) in scaled_tangents.iter().enumerate().take(n) {
                let scale = if use_auto_scale {
                    local_chord_length(&self.points, i)
                } else {
                    1.0
                };
                pt_tangents.push(st * scale);
            }
        } else {
            // Length == 2: endpoint tangents only.
            let s0 = if use_auto_scale {
                (self.points[1] - self.points[0]).length()
            } else {
                1.0
            };
            pt_tangents.push(scaled_tangents[0] * s0);
            for i in 1..(n - 1) {
                let chord = self.points[i + 1] - self.points[i - 1];
                let d0 = (self.points[i] - self.points[i - 1]).length();
                let d1 = (self.points[i + 1] - self.points[i]).length();
                let dir = chord.try_normalized().unwrap_or(Vector::X);
                pt_tangents.push(dir * (0.5 * (d0 + d1)));
            }
            let s1 = if use_auto_scale {
                (self.points[n - 1] - self.points[n - 2]).length()
            } else {
                1.0
            };
            pt_tangents.push(scaled_tangents[1] * s1);
        }

        // Exact single cubic Bézier when there are only two points.
        if n == 2 && !self.periodic {
            let p0 = self.points[0];
            let p3 = self.points[1];
            let p1 = p0 + pt_tangents[0] * (1.0 / 3.0);
            let p2 = p3 - pt_tangents[1] * (1.0 / 3.0);
            return Edge::make_bezier(&[p0, p1, p2, p3], None);
        }

        // Sample piecewise cubic Hermite curve passing through all points with
        // exact tangent vectors, then fit a smooth C2 B-spline.
        let seg_count = if self.periodic { n } else { n - 1 };
        let mut samples = Vec::with_capacity(seg_count * HERMITE_SAMPLES_PER_SEG + 1);
        for seg in 0..seg_count {
            let i0 = seg;
            let i1 = (seg + 1) % n;
            let p0 = self.points[i0];
            let p1 = self.points[i1];
            let m0 = pt_tangents[i0];
            let m1 = pt_tangents[i1];
            let start_j = if seg == 0 { 0 } else { 1 };
            for j in start_j..=HERMITE_SAMPLES_PER_SEG {
                let t = (j as f64) / (HERMITE_SAMPLES_PER_SEG as f64);
                let t2 = t * t;
                let t3 = t2 * t;
                let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
                let h10 = t3 - 2.0 * t2 + t;
                let h01 = -2.0 * t3 + 3.0 * t2;
                let h11 = t3 - t2;
                samples.push(p0 * h00 + m0 * h10 + p1 * h01 + m1 * h11);
            }
        }

        Edge::make_spline(&samples, SPLINE_FIT_TOL, self.periodic)
    }
}

fn local_chord_length(points: &[Vector], idx: usize) -> f64 {
    let n = points.len();
    if idx == 0 {
        (points[1] - points[0]).length()
    } else if idx + 1 == n {
        (points[n - 1] - points[n - 2]).length()
    } else {
        0.5 * ((points[idx] - points[idx - 1]).length() + (points[idx + 1] - points[idx]).length())
    }
}

impl BuilderObject<BuildLine> for Spline {
    type Built = Edge;
    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Spline"
    }

    fn build_local(&self) -> Result<Edge> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// Helix
// ---------------------------------------------------------------------------

/// Line object: cylindrical or conical helix defined by pitch, height, and
/// starting radius.
///
/// Mirrors upstream `build123d.objects_curve.Helix`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Helix {
    /// Axial distance per full revolution (`> 0`).
    pub pitch: f64,
    /// Total axial height (`> 0`).
    pub height: f64,
    /// Starting helix radius at `center` (`> 0`).
    pub radius: f64,
    /// Origin on the helix axis at height `0`.
    pub center: Vector,
    /// Direction of the central axis.
    pub direction: Vector,
    /// Conical taper half-angle in degrees (`0.0` = cylindrical).
    pub cone_angle: f64,
    /// `true` for a left-handed helix, `false` for right-handed.
    pub lefthand: bool,
    /// Combination mode when added to [`BuildLine`].
    pub mode: Mode,
}

impl Helix {
    /// Create a right-handed cylindrical [`Helix`] centered at the origin along `+Z`.
    pub fn new(pitch: f64, height: f64, radius: f64) -> Self {
        Self {
            pitch,
            height,
            radius,
            center: Vector::ZERO,
            direction: Vector::Z,
            cone_angle: 0.0,
            lefthand: false,
            mode: Mode::Add,
        }
    }

    /// Set the helix base center.
    #[inline]
    pub fn with_center(mut self, center: impl VectorLike) -> Self {
        self.center = center.to_vector();
        self
    }

    /// Set the helix axis direction.
    #[inline]
    pub fn with_direction(mut self, direction: impl VectorLike) -> Self {
        self.direction = direction.to_vector();
        self
    }

    /// Set the conical taper half-angle in degrees.
    #[inline]
    pub fn with_cone_angle(mut self, cone_angle: f64) -> Self {
        self.cone_angle = cone_angle;
        self
    }

    /// Set whether the helix is left-handed.
    #[inline]
    pub fn with_lefthand(mut self, lefthand: bool) -> Self {
        self.lefthand = lefthand;
        self
    }

    /// Override the combination mode.
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct the helix as an [`Edge`].
    pub fn build(&self) -> Result<Edge> {
        Edge::make_helix(
            self.pitch,
            self.height,
            self.radius,
            self.center,
            self.direction,
            self.cone_angle,
            self.lefthand,
        )
    }
}

impl BuilderObject<BuildLine> for Helix {
    type Built = Edge;
    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Helix"
    }

    fn build_local(&self) -> Result<Edge> {
        self.build()
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_1_SQRT_2, PI, TAU};

    use b123d_core::enums::{PositionMode, Select};
    use b123d_topology::one_d::Mixin1D;

    use super::*;
    use crate::common::Builder;

    fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "{label}: expected {expected}, got {actual} (diff = {diff:.3e} > tol = {tol:.3e})"
        );
    }

    fn assert_vec_close(actual: Vector, expected: Vector, tol: f64, label: &str) {
        let dist = (actual - expected).length();
        assert!(
            dist <= tol,
            "{label}: expected {expected:?}, got {actual:?} (dist = {dist:.3e} > tol = {tol:.3e})"
        );
    }

    #[test]
    fn bezier_rational_and_non_rational() {
        let r = 5.0;
        let q = Bezier::new([(r, 0.0), (r, r), (0.0, r)])
            .with_weights([1.0, FRAC_1_SQRT_2, 1.0])
            .build()
            .unwrap();
        assert_close(
            q.length().unwrap(),
            0.5 * PI * r,
            1e-4,
            "rational bezier len",
        );
        assert_vec_close(
            q.position_at(0.5, PositionMode::Parameter).unwrap(),
            Vector::new(r * FRAC_1_SQRT_2, r * FRAC_1_SQRT_2, 0.0),
            1e-4,
            "rational bezier mid",
        );
    }

    #[test]
    fn bspline_clamped_and_multi_span() {
        // Clamped cubic Bézier span takes exact fast path.
        let clamped = BSpline::new(
            [(0.0, 0.0), (1.0, 3.0), (3.0, 3.0), (4.0, 0.0)],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            3,
        )
        .build()
        .unwrap();
        assert_vec_close(
            clamped.start_point().unwrap(),
            Vector::ZERO,
            1e-8,
            "bspline start",
        );
        assert_vec_close(
            clamped.end_point().unwrap(),
            Vector::new(4.0, 0.0, 0.0),
            1e-8,
            "bspline end",
        );
        assert_vec_close(
            clamped.position_at(0.5, PositionMode::Parameter).unwrap(),
            Vector::new(2.0, 2.25, 0.0),
            1e-4,
            "bspline mid",
        );

        // Two-span clamped quadratic B-spline.
        let two_span = BSpline::new(
            [(0.0, 0.0), (1.0, 2.0), (3.0, 2.0), (4.0, 0.0)],
            vec![0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0],
            2,
        )
        .build()
        .unwrap();
        assert_vec_close(
            two_span.start_point().unwrap(),
            Vector::ZERO,
            1e-4,
            "2-span start",
        );
        assert_vec_close(
            two_span.end_point().unwrap(),
            Vector::new(4.0, 0.0, 0.0),
            1e-4,
            "2-span end",
        );
        assert!(two_span.length().unwrap() > 4.0);
    }

    #[test]
    fn spline_and_helix_in_builder() {
        let s = Spline::new([(0.0, 0.0), (5.0, 5.0)])
            .with_tangents([(1.0, 0.0), (0.0, 1.0)])
            .build()
            .unwrap();
        assert_vec_close(
            s.tangent_at(0.0, PositionMode::Parameter).unwrap(),
            Vector::X,
            1e-5,
            "spline start tangent",
        );
        assert_vec_close(
            s.tangent_at(1.0, PositionMode::Parameter).unwrap(),
            Vector::Y,
            1e-5,
            "spline end tangent",
        );

        let pitch = 4.0;
        let height = 8.0;
        let radius = 5.0;
        let h = Helix::new(pitch, height, radius).build().unwrap();
        let expected_len = (height / pitch) * (TAU * radius).hypot(pitch);
        assert_close(h.length().unwrap(), expected_len, 1e-2, "helix len");
        assert_vec_close(
            h.end_point().unwrap(),
            Vector::new(radius, 0.0, height),
            1e-3,
            "helix end",
        );

        let mut bl = BuildLine::new();
        bl.add_object(&Spline::new([(0.0, 0.0), (2.0, 2.0), (4.0, 0.0)]))
            .unwrap();
        bl.add_object(&Helix::new(2.0, 6.0, 3.0)).unwrap();
        assert_eq!(bl.edges(Select::All).unwrap().len(), 2);
    }
}
