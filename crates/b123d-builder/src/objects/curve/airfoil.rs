//! Parametric airfoil wire generator matching upstream `build123d.Airfoil`.
//!
//! Supports:
//! - Standard and fractional NACA 4-digit sections (e.g. `"2412"`, `"0012"`,
//!   `"2213.323"`, `"NACA2412"`).
//! - Standard (non-reflex) and reflex NACA 5-digit sections (e.g. `"23012"`,
//!   `"23112"`, `"NACA23015"`).
//! - Custom point-list profiles (Selig ordering or separate upper/lower
//!   surfaces).
//!
//! Implements [`BuilderObject`] for [`crate::BuildLine`] (via the generic
//! `B: Builder` impl gated by [`LINE_APPLIES_TO`]).

use std::f64::consts::PI;

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::Mode;
use b123d_core::geometry::{Vector, VectorLike};
use b123d_core::{B123dError, Result};
use b123d_topology::{Edge, Wire};

use crate::common::builder::{Builder, BuilderObject};
use crate::common::types::{BuilderTag, LINE_APPLIES_TO};

/// Minimum distance used to collapse duplicate consecutive airfoil sample points.
const DEDUP_EPS: f64 = 1e-12;

/// Parsed parameters for a NACA 5-digit airfoil section (`LPQXX`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Naca5Params {
    /// Design lift coefficient `C_li = 0.15 * L`.
    pub design_cl: f64,
    /// Target chordwise position of maximum camber `x_f = 0.05 * P`.
    pub max_camber_pos: f64,
    /// `true` for reflex camber (`Q = 1`), `false` for standard camber (`Q = 0`).
    pub reflex: bool,
    /// Camber transition parameter `m` from Abbott & von Doenhoff tables.
    pub m: f64,
    /// Scaled camber coefficient `k1`.
    pub k1: f64,
    /// Reflex coefficient ratio `k2 / k1` (`0.0` for standard sections).
    pub k2_over_k1: f64,
    /// Maximum thickness as a fraction of the chord.
    pub thickness: f64,
}

/// Source definition for an [`Airfoil`].
#[derive(Clone, Debug)]
enum AirfoilSpec {
    Naca4 {
        code: String,
        m: f64,
        p: f64,
        t: f64,
    },
    Naca5 {
        code: String,
        params: Naca5Params,
    },
    Points {
        label: String,
        ordered_points: Vec<Vector>,
        upper: Vec<Vector>,
        lower: Vec<Vector>,
        camber: Vec<Vector>,
    },
}

/// Parametric airfoil profile producing a closed [`Wire`].
///
/// Mirrors upstream `build123d.objects_curve.Airfoil` while extending support
/// to NACA 5-digit camber lines and explicit point lists.
#[derive(Clone, Debug)]
pub struct Airfoil {
    spec: AirfoilSpec,
    n_points: usize,
    finite_te: bool,
    chord: f64,
    mode: Mode,
    camber_points: Vec<Vector>,
    upper_points: Vec<Vector>,
    lower_points: Vec<Vector>,
}

impl Airfoil {
    /// Parse a NACA 4-digit (or fractional thickness) code into `(m, p, t)`.
    ///
    /// Matches upstream `Airfoil.parse_naca4`:
    /// - `"2412"` -> `(0.02, 0.4, 0.12)`
    /// - `"0012"` -> `(0.0, 0.0, 0.12)`
    /// - `"2213.323"` -> `(0.02, 0.2, 0.13323)`
    /// - `"NACA2412"` -> `(0.02, 0.4, 0.12)`
    pub fn parse_naca4(value: &str) -> Result<(f64, f64, f64)> {
        let s = strip_naca_prefix(value);
        let (int_part, frac_part) = match s.split_once('.') {
            Some((i, f)) => (i, Some(f)),
            None => (s, None),
        };
        if int_part.len() != 4 || !int_part.bytes().all(|b| b.is_ascii_digit()) {
            return Err(B123dError::invalid_argument(format!(
                "invalid NACA 4-digit airfoil code: '{value}'"
            )));
        }
        if let Some(f) = frac_part {
            if f.is_empty() || !f.bytes().all(|b| b.is_ascii_digit()) {
                return Err(B123dError::invalid_argument(format!(
                    "invalid fractional thickness in NACA 4-digit code: '{value}'"
                )));
            }
        }

        let m = f64::from(int_part.as_bytes()[0] - b'0') / 100.0;
        let p = f64::from(int_part.as_bytes()[1] - b'0') / 10.0;
        let t_str = match frac_part {
            Some(f) => format!("{}.{f}", &int_part[2..]),
            None => int_part[2..].to_string(),
        };
        let t: f64 = t_str.parse::<f64>().map_err(|_| {
            B123dError::invalid_argument(format!(
                "invalid thickness in NACA 4-digit code: '{value}'"
            ))
        })? / 100.0;

        if !t.is_finite() || t <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "NACA 4-digit thickness must be positive, got {t}"
            )));
        }
        Ok((m, p, t))
    }

    /// Parse a NACA 5-digit (or fractional thickness) code (`LPQXX`) using the
    /// standard Abbott & von Doenhoff mean-line constants.
    ///
    /// Supported standard lines (`Q = 0`): `P ∈ {1, 2, 3, 4, 5}`.
    /// Supported reflex lines (`Q = 1`): `P ∈ {2, 3, 4, 5}`.
    #[allow(clippy::approx_constant)]
    pub fn parse_naca5(value: &str) -> Result<Naca5Params> {
        let s = strip_naca_prefix(value);
        let (int_part, frac_part) = match s.split_once('.') {
            Some((i, f)) => (i, Some(f)),
            None => (s, None),
        };
        if int_part.len() != 5 || !int_part.bytes().all(|b| b.is_ascii_digit()) {
            return Err(B123dError::invalid_argument(format!(
                "invalid NACA 5-digit airfoil code: '{value}'"
            )));
        }
        if let Some(f) = frac_part {
            if f.is_empty() || !f.bytes().all(|b| b.is_ascii_digit()) {
                return Err(B123dError::invalid_argument(format!(
                    "invalid fractional thickness in NACA 5-digit code: '{value}'"
                )));
            }
        }

        let l = int_part.as_bytes()[0] - b'0';
        let p = int_part.as_bytes()[1] - b'0';
        let q = int_part.as_bytes()[2] - b'0';
        if l == 0 {
            return Err(B123dError::invalid_argument(format!(
                "NACA 5-digit first digit L must be 1..=9, got 0 in '{value}'"
            )));
        }

        let t_str = match frac_part {
            Some(f) => format!("{}.{f}", &int_part[3..]),
            None => int_part[3..].to_string(),
        };
        let thickness = t_str.parse::<f64>().map_err(|_| {
            B123dError::invalid_argument(format!(
                "invalid thickness in NACA 5-digit code: '{value}'"
            ))
        })? / 100.0;
        if !thickness.is_finite() || thickness <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "NACA 5-digit thickness must be positive, got {thickness}"
            )));
        }

        let (m, base_k1, k2_over_k1) = match (p, q) {
            // Standard (non-reflex) mean lines for C_li = 0.30 (L = 2).
            (1, 0) => (0.0580, 361.400, 0.0),
            (2, 0) => (0.1260, 51.640, 0.0),
            (3, 0) => (0.2025, 15.957, 0.0),
            (4, 0) => (0.2900, 6.643, 0.0),
            (5, 0) => (0.3910, 3.230, 0.0),
            // Reflex mean lines for C_li = 0.30 (L = 2).
            (2, 1) => (0.1300, 51.990, 0.000_764),
            (3, 1) => (0.2170, 15.793, 0.006_77),
            (4, 1) => (0.3180, 6.520, 0.030_3),
            (5, 1) => (0.4410, 3.191, 0.135_5),
            _ => {
                return Err(B123dError::invalid_argument(format!(
                    "unsupported NACA 5-digit camber family (P={p}, Q={q}) in '{value}'"
                )));
            }
        };

        let design_cl = 0.15 * f64::from(l);
        let k1 = base_k1 * (design_cl / 0.30);

        Ok(Naca5Params {
            design_cl,
            max_camber_pos: 0.05 * f64::from(p),
            reflex: q == 1,
            m,
            k1,
            k2_over_k1,
            thickness,
        })
    }

    /// Construct an airfoil from a NACA 4-digit or 5-digit designation string.
    ///
    /// Defaults match upstream: `n_points = 50`, `finite_te = false`,
    /// `chord = 1.0`, `mode = Mode::Add`.
    pub fn new(airfoil_code: impl Into<String>) -> Result<Self> {
        let code = airfoil_code.into();
        let cleaned = strip_naca_prefix(&code);
        let int_len = cleaned.split('.').next().unwrap_or(cleaned).len();

        let spec = match int_len {
            4 => {
                let (m, p, t) = Self::parse_naca4(&code)?;
                AirfoilSpec::Naca4 { code, m, p, t }
            }
            5 => {
                let params = Self::parse_naca5(&code)?;
                AirfoilSpec::Naca5 { code, params }
            }
            _ => {
                return Err(B123dError::invalid_argument(format!(
                    "airfoil code '{code}' must be a 4-digit or 5-digit NACA designation"
                )));
            }
        };

        let mut airfoil = Self {
            spec,
            n_points: 50,
            finite_te: false,
            chord: 1.0,
            mode: Mode::Add,
            camber_points: Vec::new(),
            upper_points: Vec::new(),
            lower_points: Vec::new(),
        };
        airfoil.recompute_points()?;
        Ok(airfoil)
    }

    /// Construct an airfoil directly from a Selig-ordered point list
    /// (trailing edge -> upper surface -> leading edge -> lower surface -> trailing edge).
    pub fn from_points<P: VectorLike>(points: &[P], finite_te: bool) -> Result<Self> {
        if points.len() < 3 {
            return Err(B123dError::invalid_argument(
                "Airfoil::from_points requires at least 3 points",
            ));
        }
        let mut raw = Vec::with_capacity(points.len());
        for p in points {
            let v = p.to_vector();
            if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
                return Err(B123dError::invalid_argument(
                    "Airfoil::from_points coordinates must be finite",
                ));
            }
            raw.push(v);
        }
        let ordered = dedup_consecutive(&raw, DEDUP_EPS);
        if ordered.len() < 3 {
            return Err(B123dError::invalid_geometry(
                "Airfoil::from_points must contain at least 3 distinct points",
            ));
        }

        // Split around the minimum-X leading-edge point to populate upper/lower/camber.
        let le_idx = ordered
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.x.total_cmp(&b.1.x))
            .map(|(idx, _)| idx)
            .unwrap_or(0);
        let upper: Vec<Vector> = ordered[..=le_idx].iter().rev().copied().collect();
        let lower: Vec<Vector> = ordered[le_idx..].to_vec();
        let camber = approximate_camber_from_surfaces(&upper, &lower);
        let n_points = ordered.len();

        let mut af = Self {
            spec: AirfoilSpec::Points {
                label: "custom".to_string(),
                ordered_points: ordered,
                upper,
                lower,
                camber,
            },
            n_points,
            finite_te,
            chord: 1.0,
            mode: Mode::Add,
            camber_points: Vec::new(),
            upper_points: Vec::new(),
            lower_points: Vec::new(),
        };
        af.recompute_points()?;
        Ok(af)
    }

    /// Construct an airfoil from separate leading-edge-to-trailing-edge upper
    /// and lower surface point lists.
    pub fn from_upper_lower<P: VectorLike>(
        upper: &[P],
        lower: &[P],
        finite_te: bool,
    ) -> Result<Self> {
        if upper.len() < 2 || lower.len() < 2 {
            return Err(B123dError::invalid_argument(
                "Airfoil::from_upper_lower requires at least 2 points on each surface",
            ));
        }
        let u_vecs: Vec<Vector> = upper.iter().map(|p| p.to_vector()).collect();
        let l_vecs: Vec<Vector> = lower.iter().map(|p| p.to_vector()).collect();
        for v in u_vecs.iter().chain(l_vecs.iter()) {
            if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
                return Err(B123dError::invalid_argument(
                    "Airfoil::from_upper_lower coordinates must be finite",
                ));
            }
        }
        let mut combined = Vec::with_capacity(u_vecs.len() + l_vecs.len());
        combined.extend(u_vecs.iter().rev().copied());
        combined.extend(l_vecs.iter().copied());
        let ordered = dedup_consecutive(&combined, DEDUP_EPS);
        if ordered.len() < 3 {
            return Err(B123dError::invalid_geometry(
                "Airfoil::from_upper_lower must contain at least 3 distinct points",
            ));
        }
        let camber = approximate_camber_from_surfaces(&u_vecs, &l_vecs);

        let mut af = Self {
            spec: AirfoilSpec::Points {
                label: "custom".to_string(),
                ordered_points: ordered,
                upper: u_vecs,
                lower: l_vecs,
                camber,
            },
            n_points: upper.len().max(lower.len()),
            finite_te,
            chord: 1.0,
            mode: Mode::Add,
            camber_points: Vec::new(),
            upper_points: Vec::new(),
            lower_points: Vec::new(),
        };
        af.recompute_points()?;
        Ok(af)
    }

    /// Set the number of cosine-spaced sample points per upper/lower surface.
    pub fn with_n_points(mut self, n_points: usize) -> Result<Self> {
        if n_points < 2 {
            return Err(B123dError::invalid_argument(
                "Airfoil n_points must be at least 2",
            ));
        }
        self.n_points = n_points;
        self.recompute_points()?;
        Ok(self)
    }

    /// Enable or disable a finite trailing edge closed by a line segment.
    pub fn with_finite_te(mut self, finite_te: bool) -> Result<Self> {
        self.finite_te = finite_te;
        self.recompute_points()?;
        Ok(self)
    }

    /// Scale the airfoil chord length (defaults to `1.0`).
    pub fn with_chord(mut self, chord: f64) -> Result<Self> {
        if !chord.is_finite() || chord <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "Airfoil chord must be finite and positive, got {chord}"
            )));
        }
        self.chord = chord;
        self.recompute_points()?;
        Ok(self)
    }

    /// Set the combination [`Mode`] when inserted into a [`crate::BuildLine`].
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// NACA code string (or `"custom"` for point-list airfoils).
    pub fn code(&self) -> &str {
        match &self.spec {
            AirfoilSpec::Naca4 { code, .. } | AirfoilSpec::Naca5 { code, .. } => code.as_str(),
            AirfoilSpec::Points { label, .. } => label.as_str(),
        }
    }

    /// Maximum camber as a fraction of the chord (for NACA 4-digit; for
    /// 5-digit and custom sections, the max `|y_c| / chord`).
    pub fn max_camber(&self) -> f64 {
        match &self.spec {
            AirfoilSpec::Naca4 { m, .. } => *m,
            _ => self
                .camber_points
                .iter()
                .map(|p| p.y.abs() / self.chord)
                .fold(0.0_f64, f64::max),
        }
    }

    /// Chordwise position of maximum camber as a fraction of the chord (`0..=1`).
    pub fn camber_pos(&self) -> f64 {
        match &self.spec {
            AirfoilSpec::Naca4 { p, .. } => *p,
            AirfoilSpec::Naca5 { params, .. } => params.max_camber_pos,
            AirfoilSpec::Points { .. } => self
                .camber_points
                .iter()
                .max_by(|a, b| a.y.abs().total_cmp(&b.y.abs()))
                .map(|p| p.x / self.chord)
                .unwrap_or(0.0),
        }
    }

    /// Maximum thickness as a fraction of the chord.
    pub fn thickness(&self) -> f64 {
        match &self.spec {
            AirfoilSpec::Naca4 { t, .. } => *t,
            AirfoilSpec::Naca5 { params, .. } => params.thickness,
            AirfoilSpec::Points { .. } => {
                let n = self.upper_points.len().min(self.lower_points.len());
                (0..n)
                    .map(|i| (self.upper_points[i] - self.lower_points[i]).length() / self.chord)
                    .fold(0.0_f64, f64::max)
            }
        }
    }

    /// Whether the trailing edge is finite (closed with a line segment).
    #[inline]
    pub const fn finite_te(&self) -> bool {
        self.finite_te
    }

    /// Number of sample points per surface.
    #[inline]
    pub const fn n_points(&self) -> usize {
        self.n_points
    }

    /// Chord length scale factor.
    #[inline]
    pub const fn chord(&self) -> f64 {
        self.chord
    }

    /// Mean camber-line sample points along the chord.
    #[inline]
    pub fn camber_points(&self) -> &[Vector] {
        &self.camber_points
    }

    /// Upper surface sample points (leading edge to trailing edge).
    #[inline]
    pub fn upper_points(&self) -> &[Vector] {
        &self.upper_points
    }

    /// Lower surface sample points (leading edge to trailing edge).
    #[inline]
    pub fn lower_points(&self) -> &[Vector] {
        &self.lower_points
    }

    /// Build the mean camber line as a smooth spline [`Edge`].
    pub fn camber_line(&self) -> Result<Edge> {
        let pts = dedup_consecutive(&self.camber_points, DEDUP_EPS);
        Edge::make_spline(&pts, TOLERANCE, false)
    }

    fn recompute_points(&mut self) -> Result<()> {
        match &self.spec {
            AirfoilSpec::Naca4 { m, p, t, .. } => {
                let (camber, upper, lower) =
                    generate_naca4_points(*m, *p, *t, self.n_points, self.finite_te, self.chord);
                self.camber_points = camber;
                self.upper_points = upper;
                self.lower_points = lower;
            }
            AirfoilSpec::Naca5 { params, .. } => {
                let (camber, upper, lower) =
                    generate_naca5_points(*params, self.n_points, self.finite_te, self.chord);
                self.camber_points = camber;
                self.upper_points = upper;
                self.lower_points = lower;
            }
            AirfoilSpec::Points {
                upper,
                lower,
                camber,
                ..
            } => {
                self.upper_points = upper.iter().map(|&v| v * self.chord).collect();
                self.lower_points = lower.iter().map(|&v| v * self.chord).collect();
                self.camber_points = camber.iter().map(|&v| v * self.chord).collect();
            }
        }
        Ok(())
    }

    fn profile_points(&self) -> Vec<Vector> {
        match &self.spec {
            AirfoilSpec::Points { ordered_points, .. } => {
                ordered_points.iter().map(|&v| v * self.chord).collect()
            }
            AirfoilSpec::Naca4 { .. } | AirfoilSpec::Naca5 { .. } => {
                let mut combined =
                    Vec::with_capacity(self.upper_points.len() + self.lower_points.len());
                combined.extend(self.upper_points.iter().rev().copied());
                combined.extend(self.lower_points.iter().copied());
                dedup_consecutive(&combined, DEDUP_EPS)
            }
        }
    }
}

impl<B: Builder> BuilderObject<B> for Airfoil {
    type Built = Wire;

    const APPLIES_TO: &'static [BuilderTag] = LINE_APPLIES_TO;

    fn object_name(&self) -> &'static str {
        "Airfoil"
    }

    fn default_mode(&self) -> Mode {
        self.mode
    }

    fn build_local(&self) -> Result<Wire> {
        let mut pts = self.profile_points();
        if !self.finite_te {
            // Avoid a near-zero trailing-edge span when upper/lower TE meet.
            if pts.len() >= 4 && (*pts.last().unwrap() - pts[0]).length() <= DEDUP_EPS {
                pts.pop();
            }
            let surface = Edge::make_spline(&pts, TOLERANCE, true)?;
            Wire::make_wire(&[surface])
        } else {
            let surface = Edge::make_spline(&pts, TOLERANCE, false)?;
            let start = surface.start_point()?;
            let end = surface.end_point()?;
            if (end - start).length() > DEDUP_EPS {
                let trailing_edge = Edge::make_line(start, end)?;
                Wire::make_wire(&[surface, trailing_edge])
            } else {
                Wire::make_wire(&[surface])
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Internal airfoil generation helpers
// ---------------------------------------------------------------------------

#[inline]
fn strip_naca_prefix(raw: &str) -> &str {
    let trimmed = raw.trim();
    if trimmed.len() >= 4 && trimmed[..4].eq_ignore_ascii_case("NACA") {
        trimmed[4..].trim()
    } else {
        trimmed
    }
}

fn cosine_spacing(n_points: usize) -> Vec<f64> {
    let denom = (n_points - 1) as f64;
    (0..n_points)
        .map(|i| {
            let beta = (i as f64) * PI / denom;
            0.5 * (1.0 - beta.cos())
        })
        .collect()
}

#[inline]
fn naca_thickness(x: f64, t: f64, finite_te: bool) -> f64 {
    let a0 = 0.2969;
    let a1 = -0.1260;
    let a2 = -0.3516;
    let a3 = 0.2843;
    let a4 = if finite_te { -0.1015 } else { -0.1036 };
    5.0 * t * (a0 * x.sqrt() + a1 * x + a2 * x * x + a3 * x.powi(3) + a4 * x.powi(4))
}

fn generate_naca4_points(
    m: f64,
    p: f64,
    t: f64,
    n_points: usize,
    finite_te: bool,
    chord: f64,
) -> (Vec<Vector>, Vec<Vector>, Vec<Vector>) {
    let xs = cosine_spacing(n_points);
    let mut camber = Vec::with_capacity(n_points);
    let mut upper = Vec::with_capacity(n_points);
    let mut lower = Vec::with_capacity(n_points);

    for x in xs {
        let yt = naca_thickness(x, t, finite_te);
        let (yc, dyc_dx) = if m == 0.0 || p == 0.0 || p == 1.0 {
            (0.0, 0.0)
        } else if x < p {
            let inv_p2 = 1.0 / (p * p);
            (
                m * inv_p2 * (2.0 * p * x - x * x),
                2.0 * m * inv_p2 * (p - x),
            )
        } else {
            let inv_q2 = 1.0 / ((1.0 - p) * (1.0 - p));
            (
                m * inv_q2 * ((1.0 - 2.0 * p) + 2.0 * p * x - x * x),
                2.0 * m * inv_q2 * (p - x),
            )
        };
        let theta = dyc_dx.atan();
        let (sin_t, cos_t) = theta.sin_cos();

        camber.push(Vector::new(x * chord, yc * chord, 0.0));
        upper.push(Vector::new(
            (x - yt * sin_t) * chord,
            (yc + yt * cos_t) * chord,
            0.0,
        ));
        lower.push(Vector::new(
            (x + yt * sin_t) * chord,
            (yc - yt * cos_t) * chord,
            0.0,
        ));
    }

    (camber, upper, lower)
}

fn generate_naca5_points(
    params: Naca5Params,
    n_points: usize,
    finite_te: bool,
    chord: f64,
) -> (Vec<Vector>, Vec<Vector>, Vec<Vector>) {
    let xs = cosine_spacing(n_points);
    let mut camber = Vec::with_capacity(n_points);
    let mut upper = Vec::with_capacity(n_points);
    let mut lower = Vec::with_capacity(n_points);

    let m = params.m;
    let k1 = params.k1;
    let r = params.k2_over_k1;
    let m3 = m * m * m;
    let om3 = (1.0 - m).powi(3);

    for x in xs {
        let yt = naca_thickness(x, params.thickness, finite_te);
        let (yc, dyc_dx) = if params.reflex {
            if x < m {
                let d = x - m;
                let yc = (k1 / 6.0) * (d * d * d - r * om3 * x - m3 * x + m3);
                let dyc = (k1 / 6.0) * (3.0 * d * d - r * om3 - m3);
                (yc, dyc)
            } else {
                let d = x - m;
                let yc = (k1 / 6.0) * (r * d * d * d - r * om3 * x - m3 * x + m3);
                let dyc = (k1 / 6.0) * (3.0 * r * d * d - r * om3 - m3);
                (yc, dyc)
            }
        } else if x < m {
            let c = m * m * (3.0 - m);
            let yc = (k1 / 6.0) * (x * x * x - 3.0 * m * x * x + c * x);
            let dyc = (k1 / 6.0) * (3.0 * x * x - 6.0 * m * x + c);
            (yc, dyc)
        } else {
            let yc = (k1 * m3 / 6.0) * (1.0 - x);
            let dyc = -(k1 * m3 / 6.0);
            (yc, dyc)
        };
        let theta = dyc_dx.atan();
        let (sin_t, cos_t) = theta.sin_cos();

        camber.push(Vector::new(x * chord, yc * chord, 0.0));
        upper.push(Vector::new(
            (x - yt * sin_t) * chord,
            (yc + yt * cos_t) * chord,
            0.0,
        ));
        lower.push(Vector::new(
            (x + yt * sin_t) * chord,
            (yc - yt * cos_t) * chord,
            0.0,
        ));
    }

    (camber, upper, lower)
}

fn dedup_consecutive(points: &[Vector], eps: f64) -> Vec<Vector> {
    let mut out = Vec::with_capacity(points.len());
    for &p in points {
        if out
            .last()
            .is_none_or(|prev: &Vector| (p - *prev).length() > eps)
        {
            out.push(p);
        }
    }
    out
}

fn approximate_camber_from_surfaces(upper: &[Vector], lower: &[Vector]) -> Vec<Vector> {
    let n = upper.len().min(lower.len());
    (0..n).map(|i| (upper[i] + lower[i]) * 0.5).collect()
}

// ---------------------------------------------------------------------------
// Unit tests (mirrors upstream `tests/test_airfoil.py`)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::types::BuildLine;
    use b123d_core::enums::{PositionMode, Select};
    use b123d_topology::one_d::Mixin1D;

    fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
        assert!(
            (actual - expected).abs() <= tol,
            "{label}: expected {expected}, got {actual} (diff = {:.3e})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn parse_naca4_variants() {
        let cases = [
            ("2412", (0.02, 0.4, 0.12)),
            ("0012", (0.0, 0.0, 0.12)),
            ("2213.323", (0.02, 0.2, 0.13323)),
            ("NACA2412", (0.02, 0.4, 0.12)),
            ("naca 0015", (0.0, 0.0, 0.15)),
        ];
        for (code, (em, ep, et)) in cases {
            let (m, p, t) = Airfoil::parse_naca4(code).unwrap();
            assert_close(m, em, 1e-6, &format!("{code} m"));
            assert_close(p, ep, 1e-6, &format!("{code} p"));
            assert_close(t, et, 1e-6, &format!("{code} t"));
        }
        assert!(Airfoil::parse_naca4("241").is_err());
        assert!(Airfoil::parse_naca4("2400").is_err());
        assert!(Airfoil::parse_naca4("ABCD").is_err());
    }

    #[test]
    fn parse_naca5_standard_and_reflex() {
        let std5 = Airfoil::parse_naca5("23012").unwrap();
        assert!(!std5.reflex);
        assert_close(std5.design_cl, 0.30, 1e-9, "23012 C_li");
        assert_close(std5.max_camber_pos, 0.15, 1e-9, "23012 x_f");
        assert_close(std5.m, 0.2025, 1e-9, "23012 m");
        assert_close(std5.k1, 15.957, 1e-9, "23012 k1");
        assert_close(std5.thickness, 0.12, 1e-9, "23012 t");

        let reflex5 = Airfoil::parse_naca5("NACA23115").unwrap();
        assert!(reflex5.reflex);
        assert_close(reflex5.m, 0.2170, 1e-9, "23115 m");
        assert_close(reflex5.k2_over_k1, 0.00677, 1e-9, "23115 k2/k1");
        assert_close(reflex5.thickness, 0.15, 1e-9, "23115 t");

        assert!(Airfoil::parse_naca5("03012").is_err());
        assert!(Airfoil::parse_naca5("21112").is_err());
    }

    #[test]
    fn airfoil_basic_metadata_and_camber_line() {
        let af = Airfoil::new("2412").unwrap().with_n_points(40).unwrap();
        assert_eq!(af.code(), "2412");
        assert_close(af.max_camber(), 0.02, 1e-6, "max_camber");
        assert_close(af.camber_pos(), 0.4, 1e-6, "camber_pos");
        assert_close(af.thickness(), 0.12, 1e-6, "thickness");
        assert!(!af.finite_te());

        let camber_edge = af.camber_line().unwrap();
        assert!(camber_edge.length().unwrap() > 1.0);

        // Camber x coordinates must be monotonically increasing in [0, 1].
        for w in af.camber_points().windows(2) {
            assert!(w[1].x >= w[0].x);
        }
        assert!(af.camber_points().first().unwrap().x >= -1e-9);
        assert!(af.camber_points().last().unwrap().x <= 1.0 + 1e-9);

        let mid = af.camber_points()[af.camber_points().len() / 2];
        assert!(mid.y.abs() < 0.05);
    }

    #[test]
    fn airfoil_finite_and_infinite_trailing_edge() {
        let sharp = Airfoil::new("2412")
            .unwrap()
            .with_n_points(40)
            .unwrap()
            .with_finite_te(false)
            .unwrap();
        let w_sharp = <Airfoil as BuilderObject<BuildLine>>::build_local(&sharp).unwrap();
        let e_sharp = w_sharp.edges().unwrap();
        assert_eq!(e_sharp.len(), 1);
        assert!(e_sharp[0].is_closed().unwrap());

        let blunt = Airfoil::new("2412")
            .unwrap()
            .with_n_points(40)
            .unwrap()
            .with_finite_te(true)
            .unwrap();
        let w_blunt = <Airfoil as BuilderObject<BuildLine>>::build_local(&blunt).unwrap();
        assert_eq!(w_blunt.edges().unwrap().len(), 2);
    }

    #[test]
    fn airfoil_thickness_scales_linearly() {
        let af1 = Airfoil::new("0010").unwrap().with_n_points(80).unwrap();
        let af2 = Airfoil::new("0020").unwrap().with_n_points(80).unwrap();
        let e1 = <Airfoil as BuilderObject<BuildLine>>::build_local(&af1)
            .unwrap()
            .edges()
            .unwrap()[0]
            .clone();
        let e2 = <Airfoil as BuilderObject<BuildLine>>::build_local(&af2)
            .unwrap()
            .edges()
            .unwrap()[0]
            .clone();

        let height = |edge: &Edge| -> f64 {
            let mut min_y = f64::INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            let n = 200;
            for i in 0..=n {
                let u = i as f64 / n as f64;
                let y = edge.position_at(u, PositionMode::Parameter).unwrap().y;
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
            max_y - min_y
        };
        let ratio = height(&e1) / height(&e2);
        assert_close(ratio, 0.5, 0.03, "thickness scaling ratio");
    }

    #[test]
    fn airfoil_naca5_and_build_line_integration() {
        let af5 = Airfoil::new("23012")
            .unwrap()
            .with_n_points(40)
            .unwrap()
            .with_chord(10.0)
            .unwrap();
        let mut line = BuildLine::new();
        let built = line.add_object(&af5).unwrap();
        assert_eq!(built.edges().unwrap().len(), 1);
        assert_eq!(line.edges(Select::All).unwrap().len(), 1);
        let max_x = af5
            .camber_points()
            .iter()
            .map(|p| p.x)
            .fold(0.0_f64, f64::max);
        assert_close(max_x, 10.0, 1e-9, "scaled chord");
    }

    #[test]
    fn airfoil_from_points_and_upper_lower() {
        let upper = vec![
            (0.0, 0.0),
            (0.25, 0.06),
            (0.5, 0.05),
            (0.75, 0.03),
            (1.0, 0.0),
        ];
        let lower = vec![
            (0.0, 0.0),
            (0.25, -0.04),
            (0.5, -0.03),
            (0.75, -0.015),
            (1.0, 0.0),
        ];
        let af = Airfoil::from_upper_lower(&upper, &lower, false).unwrap();
        let w = <Airfoil as BuilderObject<BuildLine>>::build_local(&af).unwrap();
        let w_edges = w.edges().unwrap();
        assert_eq!(w_edges.len(), 1);
        assert!(w_edges[0].is_closed().unwrap());
        assert_close(af.thickness(), 0.10, 1e-9, "custom thickness");

        let mut selig: Vec<(f64, f64)> = upper.iter().rev().copied().collect();
        selig.extend_from_slice(&lower[1..]);
        let af_selig = Airfoil::from_points(&selig, false).unwrap();
        assert_eq!(
            <Airfoil as BuilderObject<BuildLine>>::build_local(&af_selig)
                .unwrap()
                .edges()
                .unwrap()
                .len(),
            1
        );
    }
}
