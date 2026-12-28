//! Adaptive boundary curve sampling, Dormand-Prince geodesic ODE integration,
//! corner-disc synthesis, flat-wire mending, seam stitching, and full trimmed
//! non-planar face UV offset recovery.
//!
//! Completes the Wave 2B handoff contract documented in [`super`]
//! (`uv_offset/mod.rs`), porting upstream `build123d/topology/uv_offset.py`
//! (`_Chart`, `_offset_geodesic`, `_margin`, `_beside_edge`, `_disc`, `_mended`,
//! `_closed_up`, `_reshaped`, `_one_period`, `_within_the_surface`, and `_prove`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::TAU;

use b123d_core::constants::TOLERANCE;
use b123d_core::enums::{GeomType, Kind, ShapeOrientation, ShapeType};
use b123d_core::geometry::Vector;
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_algo::{self, ffi::BoolOpOptions, AlgoResult};
use b123d_occt_sys::brep_builder;
use b123d_occt_sys::common::OcctShape;
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::fillet_offset;
use b123d_occt_sys::geom;
use b123d_occt_sys::topo_ds;
use ode_solvers::dop_shared::OutputType;
use ode_solvers::{Dopri5, System, Vector4};

use crate::types::{Face, ShapeList};

use super::{
    align_face_normal, apply_face_orientation, classify_sample_runs, extract_face_uv_bounds,
    face_reference_normal, offset_planar_fast_path, segments_cross_2d,
    try_offset_cylinder_iso_fast_path, try_offset_full_turn_v_band_fast_path,
    validate_offset_distance, Chart, ChartKind, OcctSurfaceEvaluator, PeriodAxis, PeriodSpec,
    Sample, SurfaceEvaluator, UvBounds, UvOffsetError, UvOffsetOptions, AT_START,
    DEFAULT_TOLERANCE, FAN_ANGLE, MEETING_TOL, MOST_SAMPLES, NO_AREA, SINGULAR_METRIC_EPS,
    SMOOTH_ANGLE, TOO_SHORT,
};

/// Relative error tolerance for Dormand-Prince RK45 geodesic integration
/// (matches upstream `solve_ivp(..., rtol=1e-9)`).
const GEODESIC_RTOL: f64 = 1e-9;

/// Maximum parameter magnitude considered finite for OCCT surface bounds.
const FINITE_BOUND_LIMIT: f64 = 1e90;

/// Smallest chord tolerance factor used when building planar offset BSplines.
const MIN_BSPLINE_TOL: f64 = 1e-9;

// ---------------------------------------------------------------------------
// `GeodesicChart` — metric-stretched work plane + Dopri5 geodesic marching
// ---------------------------------------------------------------------------

/// A metric-stretched flat work plane paired with a [`SurfaceEvaluator`] and
/// optional domain/periodicity metadata.
///
/// Mirrors upstream `uv_offset._Chart`. Work-plane coordinates are
/// `(u * stretch.0, v * stretch.1, 0.0)`, so distances on the work plane
/// approximate true arc lengths on the surface near the face midpoint.
pub struct GeodesicChart<'a> {
    /// Underlying differential-geometry surface evaluator.
    pub evaluator: &'a dyn SurfaceEvaluator,
    /// Work-plane coordinate scale `(‖S_u‖, ‖S_v‖)` evaluated at the midpoint.
    pub stretch: (f64, f64),
    /// Optional parametric domain bounds `[u_min, u_max] × [v_min, v_max]`.
    pub bounds: Option<UvBounds>,
    /// Periodic parameter directions (0, 1, or 2 entries).
    pub periods: Vec<PeriodSpec>,
}

impl<'a> GeodesicChart<'a> {
    /// Construct a [`GeodesicChart`] by measuring `(‖S_u‖, ‖S_v‖)` at `mid_uv`.
    pub fn from_midpoint(
        evaluator: &'a dyn SurfaceEvaluator,
        mid_uv: (f64, f64),
        bounds: Option<UvBounds>,
        periods: Vec<PeriodSpec>,
    ) -> std::result::Result<Self, UvOffsetError> {
        let jet = evaluator.evaluate_jet(mid_uv.0, mid_uv.1)?;
        let (su, sv) = jet.metric().stretch();
        Ok(Self {
            evaluator,
            stretch: (su.max(TOLERANCE), sv.max(TOLERANCE)),
            bounds,
            periods,
        })
    }

    /// Construct a [`GeodesicChart`] with explicit work-plane stretch factors.
    #[inline]
    pub fn new(
        evaluator: &'a dyn SurfaceEvaluator,
        stretch: (f64, f64),
        bounds: Option<UvBounds>,
        periods: Vec<PeriodSpec>,
    ) -> Self {
        Self {
            evaluator,
            stretch: (stretch.0.max(TOLERANCE), stretch.1.max(TOLERANCE)),
            bounds,
            periods,
        }
    }

    /// Map surface parameters `(u, v)` onto the flat work plane.
    #[inline]
    pub fn work_point(&self, u: f64, v: f64) -> Vector {
        Vector::new(u * self.stretch.0, v * self.stretch.1, 0.0)
    }

    /// Map flat work-plane `(x, y)` back to surface parameters `(u, v)`.
    #[inline]
    pub fn uv_from_work(&self, x: f64, y: f64) -> (f64, f64) {
        (x / self.stretch.0, y / self.stretch.1)
    }

    /// Work-plane periods converted from parameter-space [`PeriodSpec`]s.
    pub fn work_periods(&self) -> Vec<WorkPeriod> {
        self.periods
            .iter()
            .map(|p| {
                let scale = match p.axis {
                    PeriodAxis::U => self.stretch.0,
                    PeriodAxis::V => self.stretch.1,
                };
                WorkPeriod {
                    axis: p.axis_vector(),
                    start: p.start * scale,
                    length: p.period * scale,
                }
            })
            .collect()
    }

    /// Integrate the surface geodesic leaving `(u, v)` along 3D unit tangent
    /// `heading` for physical arc length `distance` using Dormand-Prince RK45.
    ///
    /// Returns the endpoint `(u_end, v_end)` in surface parameter space.
    /// Mirrors upstream `_geodesic_end` / `_Chart.walk`.
    pub fn walk_geodesic(
        &self,
        u: f64,
        v: f64,
        heading: Vector,
        distance: f64,
        tolerance: f64,
    ) -> std::result::Result<(f64, f64), UvOffsetError> {
        if !u.is_finite() || !v.is_finite() || !distance.is_finite() || distance < 0.0 {
            return Err(UvOffsetError::InvalidOffset {
                offset: distance,
                reason: "geodesic start parameters and distance must be finite and non-negative"
                    .into(),
            });
        }
        if distance <= 1e-15 {
            return Ok((u, v));
        }

        let jet0 = self.evaluator.evaluate_jet(u, v)?;
        let metric0 = jet0.metric();
        if metric0.is_degenerate() {
            return Err(UvOffsetError::ReachesPole {
                u,
                v,
                metric_det: metric0.determinant(),
            });
        }

        let (raw_du, raw_dv) = metric0.tangent_components(jet0.s_u, jet0.s_v, heading)?;
        let speed0 = metric0.norm(raw_du, raw_dv);
        if !speed0.is_finite() || speed0 <= 1e-15 {
            return Err(UvOffsetError::DegenerateMetric {
                e: metric0.e,
                f: metric0.f,
                g: metric0.g,
            });
        }
        let (du0, dv0) = (raw_du / speed0, raw_dv / speed0);

        let max_stretch = self.stretch.0.max(self.stretch.1).max(1e-12);
        let atol = (tolerance / 10.0 / max_stretch).clamp(1e-12, 1e-9);
        let h_max = (distance / 8.0).max(1e-12);

        let err_slot: RefCell<Option<UvOffsetError>> = RefCell::new(None);
        let system = SamplingGeodesicOde {
            evaluator: self.evaluator,
            error: &err_slot,
        };
        let y0 = Vector4::new(u, v, du0, dv0);

        let mut stepper = Dopri5::from_param(
            system,
            0.0,
            distance,
            distance,
            y0,
            GEODESIC_RTOL,
            atol,
            0.9,
            0.04,
            0.2,
            10.0,
            h_max,
            0.0,
            100_000,
            1_000,
            OutputType::Sparse,
        );

        let result = stepper.integrate();
        if let Some(err) = err_slot.borrow_mut().take() {
            return Err(err);
        }
        result.map_err(|_e| UvOffsetError::ReachesPole {
            u,
            v,
            metric_det: 0.0,
        })?;

        let last = stepper
            .y_out()
            .last()
            .ok_or_else(|| UvOffsetError::OffsetNotBuilt("geodesic produced no samples".into()))?;
        if !last[0].is_finite() || !last[1].is_finite() {
            return Err(UvOffsetError::ReachesPole {
                u: last[0],
                v: last[1],
                metric_det: 0.0,
            });
        }
        Ok((last[0], last[1]))
    }

    /// Walk along the geodesic leaving `(u, v)` in 3D tangent direction
    /// `heading` for `distance`, returning the endpoint on the flat work plane.
    #[inline]
    pub fn walk_to_work(
        &self,
        u: f64,
        v: f64,
        heading: Vector,
        distance: f64,
        tolerance: f64,
    ) -> std::result::Result<Vector, UvOffsetError> {
        let (eu, ev) = self.walk_geodesic(u, v, heading, distance, tolerance)?;
        Ok(self.work_point(eu, ev))
    }
}

struct SamplingGeodesicOde<'a> {
    evaluator: &'a dyn SurfaceEvaluator,
    error: &'a RefCell<Option<UvOffsetError>>,
}

impl System<f64, Vector4<f64>> for SamplingGeodesicOde<'_> {
    fn system(&self, _s: f64, y: &Vector4<f64>, dy: &mut Vector4<f64>) {
        if self.error.borrow().is_some() {
            *dy = Vector4::zeros();
            return;
        }
        let (u, v, du, dv) = (y[0], y[1], y[2], y[3]);
        if !u.is_finite() || !v.is_finite() || !du.is_finite() || !dv.is_finite() {
            *self.error.borrow_mut() = Some(UvOffsetError::ReachesPole {
                u,
                v,
                metric_det: 0.0,
            });
            *dy = Vector4::zeros();
            return;
        }
        let jet = match self.evaluator.evaluate_jet(u, v) {
            Ok(j) => j,
            Err(e) => {
                *self.error.borrow_mut() = Some(e);
                *dy = Vector4::zeros();
                return;
            }
        };
        let metric = jet.metric();
        if metric.is_degenerate() {
            *self.error.borrow_mut() = Some(UvOffsetError::ReachesPole {
                u,
                v,
                metric_det: metric.determinant(),
            });
            *dy = Vector4::zeros();
            return;
        }
        match jet.geodesic_acceleration(du, dv) {
            Ok((ddu, ddv)) if ddu.is_finite() && ddv.is_finite() => {
                dy[0] = du;
                dy[1] = dv;
                dy[2] = ddu;
                dy[3] = ddv;
            }
            _ => {
                *self.error.borrow_mut() = Some(UvOffsetError::ReachesPole {
                    u,
                    v,
                    metric_det: metric.determinant(),
                });
                *dy = Vector4::zeros();
            }
        }
    }

    fn solout(&mut self, _s: f64, _y: &Vector4<f64>, _dy: &Vector4<f64>) -> bool {
        self.error.borrow().is_some()
    }
}

/// A periodic direction expressed in work-plane coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorkPeriod {
    /// Unit vector on the XY work plane (`Vector::X` or `Vector::Y`).
    pub axis: Vector,
    /// Start of the canonical period in work-plane units.
    pub start: f64,
    /// Period length in work-plane units.
    pub length: f64,
}

impl WorkPeriod {
    /// Complementary unit axis (`Vector::Y` for X, `Vector::X` for Y).
    #[inline]
    pub fn across(self) -> Vector {
        Vector::new(self.axis.y, self.axis.x, 0.0)
    }

    /// Number of neighbouring periodic copies needed on each side of the seam
    /// to cover an offset of magnitude `|amount|`.
    #[inline]
    pub fn reach(self, amount: f64) -> i32 {
        if !self.length.is_finite() || self.length <= TOLERANCE {
            return 1;
        }
        1 + (amount.abs() / self.length).ceil() as i32
    }
}

// ---------------------------------------------------------------------------
// Adaptive boundary sampling & corner discs
// ---------------------------------------------------------------------------

/// Return `true` when two boundary edge unit tangents leaving a shared vertex
/// meet sharply enough to require a corner geodesic disc.
///
/// Mirrors upstream `_margin`'s corner check: a disc is omitted only when
/// exactly two edges meet at the vertex with `along_a.dot(along_b) <= -cos(SMOOTH_ANGLE)`.
#[inline]
pub fn corner_needs_disc(leaving_tangents: &[Vector]) -> bool {
    if leaving_tangents.len() != 2 {
        return true;
    }
    leaving_tangents[0].dot(leaving_tangents[1]) > -SMOOTH_ANGLE.cos()
}

/// Check whether a finer sampling (2× resolution) has settled relative to a
/// coarser sampling within `tolerance` (and angular turning `<= FAN_ANGLE`
/// inside crossing/singular runs).
///
/// Mirrors upstream `uv_offset._settled`.
pub fn samples_settled(
    coarse: &[Sample],
    fine: &[Sample],
    stretch: (f64, f64),
    tolerance: f64,
) -> bool {
    if coarse.len() < 2 || fine.len() != 2 * coarse.len() - 1 {
        return false;
    }
    let runs = classify_sample_runs(coarse, stretch);
    let cos_fan = FAN_ANGLE.cos();

    for run in runs {
        if run.regular {
            // Check each inserted midpoint against linear/quadratic chord error
            // in the offset work-plane curve.
            for i in run.start..run.end {
                let (Some(a), Some(b), Some(mid)) = (
                    coarse[i].offset_work,
                    coarse[i + 1].offset_work,
                    fine[2 * i + 1].offset_work,
                ) else {
                    return false;
                };
                if point_to_segment_dist_2d(mid, a, b) > tolerance {
                    return false;
                }
            }
        } else {
            for i in run.start..run.end {
                let (Some(ta), Some(tb)) = (coarse[i].edge_tangent, coarse[i + 1].edge_tangent)
                else {
                    return false;
                };
                if ta.dot(tb) < cos_fan {
                    return false;
                }
            }
        }
    }
    true
}

/// Adaptively sample a parametric boundary curve `uv_and_deriv(t)` for `t ∈ [t0, t1]`
/// and march perpendicular geodesics by `distance` to side `side ∈ {-1.0, +1.0}`.
///
/// Mirrors upstream `uv_offset._beside_edge`'s adaptive refinement loop.
pub fn adaptive_sample_boundary<F>(
    chart: &GeodesicChart<'_>,
    t0: f64,
    t1: f64,
    side: f64,
    distance: f64,
    tolerance: f64,
    uv_and_deriv: F,
) -> std::result::Result<Vec<Sample>, UvOffsetError>
where
    F: Fn(f64) -> std::result::Result<((f64, f64), (f64, f64)), UvOffsetError>,
{
    if !t0.is_finite() || !t1.is_finite() || (t1 - t0).abs() <= 1e-15 {
        return Err(UvOffsetError::OffsetNotBuilt(
            "degenerate boundary curve parameter span".into(),
        ));
    }
    let mut cache: HashMap<u64, Sample> = HashMap::new();
    let sample_at = |t: f64,
                     cache: &mut HashMap<u64, Sample>|
     -> std::result::Result<Sample, UvOffsetError> {
        let key = t.to_bits();
        if let Some(existing) = cache.get(&key) {
            return Ok(*existing);
        }
        let ((u, v), (du_dt, dv_dt)) = uv_and_deriv(t)?;
        let jet = chart.evaluator.evaluate_jet(u, v)?;
        let frame = jet.tangent_frame()?;
        let along_3d = (jet.s_u * du_dt + jet.s_v * dv_dt)
            .try_normalized()
            .map_err(|_| UvOffsetError::DegenerateMetric {
                e: jet.metric().e,
                f: jet.metric().f,
                g: jet.metric().g,
            })?;
        let heading = along_3d.cross(frame.normal) * side;
        let offset_work = chart.walk_to_work(u, v, heading, distance, tolerance)?;
        let work_tan = Vector::new(du_dt * chart.stretch.0, dv_dt * chart.stretch.1, 0.0)
            .try_normalized()
            .map_err(|_| UvOffsetError::OffsetNotBuilt("zero work-plane edge tangent".into()))?;
        let sample = Sample::from_jet((u, v), &jet)?.with_boundary_info(t, work_tan, offset_work);
        cache.insert(key, sample);
        Ok(sample)
    };

    let sample_grid = |count: usize,
                       cache: &mut HashMap<u64, Sample>|
     -> std::result::Result<Vec<Sample>, UvOffsetError> {
        let mut out = Vec::with_capacity(count + 1);
        for i in 0..=count {
            let t = t0 + (t1 - t0) * (i as f64 / count as f64);
            out.push(sample_at(t, cache)?);
        }
        Ok(out)
    };

    let mut count = 8usize;
    let mut coarse = sample_grid(count, &mut cache)?;
    loop {
        let fine = sample_grid(2 * count, &mut cache)?;
        if samples_settled(&coarse, &fine, chart.stretch, tolerance) {
            return Ok(fine);
        }
        count *= 2;
        if count >= MOST_SAMPLES {
            return Err(UvOffsetError::SamplingNotConverged {
                achieved_error: max_midpoint_error(&coarse, &fine, chart.stretch),
                tolerance,
                samples: count,
            });
        }
        coarse = fine;
    }
}

/// Adaptively sample the rim of a geodesic disc of radius `distance` centered
/// at `(u, v)` on `chart`, returning closed-loop rim points on the work plane.
///
/// Mirrors upstream `uv_offset._disc`.
pub fn sample_geodesic_disc(
    chart: &GeodesicChart<'_>,
    uv: (f64, f64),
    distance: f64,
    tolerance: f64,
) -> std::result::Result<Vec<Vector>, UvOffsetError> {
    let jet = chart.evaluator.evaluate_jet(uv.0, uv.1)?;
    let frame = jet.tangent_frame()?;
    let mut cache: HashMap<u64, Vector> = HashMap::new();

    let rim = |count: usize,
               cache: &mut HashMap<u64, Vector>|
     -> std::result::Result<Vec<Vector>, UvOffsetError> {
        let mut pts = Vec::with_capacity(count);
        for i in 0..count {
            let frac = i as f64 / count as f64;
            let key = frac.to_bits();
            if let Some(&p) = cache.get(&key) {
                pts.push(p);
                continue;
            }
            let heading = frame.heading(TAU * frac);
            let wp = chart.walk_to_work(uv.0, uv.1, heading, distance, tolerance)?;
            cache.insert(key, wp);
            pts.push(wp);
        }
        Ok(pts)
    };

    let mut count = 16usize;
    let mut coarse = rim(count, &mut cache)?;
    loop {
        let fine = rim(2 * count, &mut cache)?;
        let mut max_err = 0.0_f64;
        for i in 0..count {
            let a = coarse[i];
            let b = coarse[(i + 1) % count];
            let mid = fine[2 * i + 1];
            max_err = max_err.max(point_to_segment_dist_2d(mid, a, b));
        }
        if max_err <= tolerance {
            return Ok(fine);
        }
        count *= 2;
        if count >= MOST_SAMPLES {
            return Err(UvOffsetError::SamplingNotConverged {
                achieved_error: max_err,
                tolerance,
                samples: count,
            });
        }
        coarse = fine;
    }
}

/// Build an upward-oriented flat work-plane disc [`Face`] from geodesic rim points.
pub fn build_disc_face(
    chart: &GeodesicChart<'_>,
    uv: (f64, f64),
    distance: f64,
    tolerance: f64,
) -> std::result::Result<Face, UvOffsetError> {
    let pts = sample_geodesic_disc(chart, uv, distance, tolerance)?;
    build_polygon_face_xy(&pts).map_err(|e| UvOffsetError::OffsetNotBuilt(e.to_string()))
}

/// Build flat work-plane band and fan [`Face`]s from adaptively sampled boundary
/// points.
///
/// Mirrors upstream `uv_offset._beside_edge`.
pub fn build_edge_band_faces(
    samples: &[Sample],
    stretch: (f64, f64),
    distance: f64,
) -> std::result::Result<Vec<Face>, UvOffsetError> {
    if samples.len() < 2 {
        return Ok(Vec::new());
    }

    // Choose a back-offset fraction short enough that back segments never cross.
    let mut fraction = 0.25_f64;
    while fraction > 1e-3 {
        let any_cross = samples.windows(2).any(|pair| {
            let (Some(off_a), Some(off_b)) = (pair[0].offset_work, pair[1].offset_work) else {
                return false;
            };
            let on_a = pair[0].work_point(stretch);
            let on_b = pair[1].work_point(stretch);
            let back_a = on_a - (off_a - on_a) * fraction;
            let back_b = on_b - (off_b - on_b) * fraction;
            segments_cross_2d(on_a, back_a, on_b, back_b)
        });
        if !any_cross {
            break;
        }
        fraction *= 0.5;
    }

    let behind: Vec<Vector> = samples
        .iter()
        .map(|s| {
            let on = s.work_point(stretch);
            let off = s.offset_work.unwrap_or(on);
            on - (off - on) * fraction
        })
        .collect();

    let first_on = samples[0].work_point(stretch);
    let last_on = samples[samples.len() - 1].work_point(stretch);
    let closed = (first_on - last_on).length() <= AT_START;
    let runs = classify_sample_runs(samples, stretch);

    if closed && runs.len() == 1 && runs[0].regular {
        let outer_pts: Vec<Vector> = samples[..samples.len() - 1]
            .iter()
            .filter_map(|s| s.offset_work)
            .collect();
        let inner_pts = &behind[..behind.len() - 1];
        if outer_pts.len() >= 3 && inner_pts.len() >= 3 {
            let outer_face = build_polygon_face_xy(&outer_pts)
                .map_err(|e| UvOffsetError::OffsetNotBuilt(e.to_string()))?;
            let inner_face = build_polygon_face_xy(inner_pts)
                .map_err(|e| UvOffsetError::OffsetNotBuilt(e.to_string()))?;
            let (big, small) = if face_area(&outer_face) >= face_area(&inner_face) {
                (outer_face, inner_face)
            } else {
                (inner_face, outer_face)
            };
            return cut_planar_faces(&big, std::slice::from_ref(&small))
                .map_err(|e| UvOffsetError::OffsetNotBuilt(e.to_string()));
        }
    }

    let last = samples.len() - 1;
    let tip_start = if !closed {
        samples[0]
            .edge_tangent
            .map(|t| first_on - t * (0.5 * distance))
    } else {
        None
    };
    let tip_end = if !closed {
        samples[last]
            .edge_tangent
            .map(|t| last_on + t * (0.5 * distance))
    } else {
        None
    };

    let cos_fan = FAN_ANGLE.cos();
    let mut faces: Vec<Face> = Vec::new();
    for run in runs {
        if run.regular {
            let mut poly = Vec::with_capacity((run.end - run.start + 1) * 2 + 2);
            for s in &samples[run.start..=run.end] {
                if let Some(off) = s.offset_work {
                    poly.push(off);
                }
            }
            if run.end == last {
                if let Some(t) = tip_end {
                    poly.push(t);
                }
            }
            for &b in behind[run.start..=run.end].iter().rev() {
                poly.push(b);
            }
            if run.start == 0 {
                if let Some(t) = tip_start {
                    poly.push(t);
                }
            }
            if let Some(face) = build_nonzero_polygon_face_xy(&poly)
                .map_err(|e| UvOffsetError::OffsetNotBuilt(e.to_string()))?
            {
                faces.push(face);
            }
        } else {
            let mut here = run.start;
            while here < run.end {
                let mut there = here + 1;
                while there < run.end {
                    let ok = match (samples[here].edge_tangent, samples[there + 1].edge_tangent) {
                        (Some(ta), Some(tb)) => ta.dot(tb) >= cos_fan,
                        _ => false,
                    };
                    if !ok {
                        break;
                    }
                    there += 1;
                }
                let far_side = &behind[here..=there];
                if let Some(off_h) = samples[here].offset_work {
                    let mut p = Vec::with_capacity(far_side.len() + 2);
                    p.push(off_h);
                    if here == 0 {
                        if let Some(t) = tip_start {
                            p.push(t);
                        }
                    }
                    p.extend_from_slice(far_side);
                    if let Some(f) = build_nonzero_polygon_face_xy(&p)
                        .map_err(|e| UvOffsetError::OffsetNotBuilt(e.to_string()))?
                    {
                        faces.push(f);
                    }
                }
                if let Some(off_t) = samples[there].offset_work {
                    let mut p = Vec::with_capacity(far_side.len() + 2);
                    p.push(off_t);
                    p.extend_from_slice(far_side);
                    if there == last {
                        if let Some(t) = tip_end {
                            p.push(t);
                        }
                    }
                    if let Some(f) = build_nonzero_polygon_face_xy(&p)
                        .map_err(|e| UvOffsetError::OffsetNotBuilt(e.to_string()))?
                    {
                        faces.push(f);
                    }
                }
                here = there;
            }
        }
    }
    Ok(faces)
}

// ---------------------------------------------------------------------------
// Flat-wire mending (`_mended` / `_closed_up`)
// ---------------------------------------------------------------------------

/// A single planar edge record used when mending flat outlines before writing
/// back to surface `(u, v)`.
#[derive(Clone, Debug)]
pub struct FlatOutlineSegment {
    /// Original curve kind (`GeomType::Line`, `GeomType::Circle`, etc.).
    pub geom_type: GeomType,
    /// Ordered 2D polyline points along the segment (start..=end).
    pub points: Vec<Vector>,
}

/// Remove micro-edges shorter than `max(TOO_SHORT, 1e-6 * diag)`, re-chain
/// consecutive segments end-to-start, and snap neighbour joints (preserving
/// straight line endpoints exactly so periodic seam lines never drift).
///
/// Mirrors upstream `uv_offset._closed_up`.
pub fn mend_flat_wire_segments(segments: &[FlatOutlineSegment]) -> Vec<FlatOutlineSegment> {
    if segments.len() < 2 {
        return segments.to_vec();
    }

    // Compute outline bounding diagonal for relative micro-edge threshold.
    let (mut xmin, mut ymin) = (f64::INFINITY, f64::INFINITY);
    let (mut xmax, mut ymax) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for seg in segments {
        for p in &seg.points {
            xmin = xmin.min(p.x);
            ymin = ymin.min(p.y);
            xmax = xmax.max(p.x);
            ymax = ymax.max(p.y);
        }
    }
    let diag = (xmax - xmin).hypot(ymax - ymin).max(0.0);
    let too_short = TOO_SHORT.max(1e-6 * diag);

    let mut remaining: Vec<FlatOutlineSegment> = segments
        .iter()
        .filter(|s| polyline_length(&s.points) > too_short && s.points.len() >= 2)
        .cloned()
        .collect();
    if remaining.len() < 2 {
        return segments.to_vec();
    }

    // Chain end-to-start by nearest endpoint.
    let mut chain = vec![remaining.remove(0)];
    while !remaining.is_empty() {
        let here = *chain.last().unwrap().points.last().unwrap();
        let (best_idx, rev) = remaining
            .iter()
            .enumerate()
            .map(|(idx, s)| {
                let d_start = (*s.points.first().unwrap() - here).length();
                let d_end = (*s.points.last().unwrap() - here).length();
                if d_end < d_start {
                    (idx, true, d_end)
                } else {
                    (idx, false, d_start)
                }
            })
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .map(|(idx, rev, _)| (idx, rev))
            .unwrap();
        let mut next = remaining.remove(best_idx);
        if rev {
            next.points.reverse();
        }
        chain.push(next);
    }

    let n = chain.len();
    let already_closed = chain.len() == segments.len()
        && (0..n).all(|i| {
            let end = *chain[i].points.last().unwrap();
            let start = *chain[(i + 1) % n].points.first().unwrap();
            (end - start).length() <= MEETING_TOL
        });
    if already_closed {
        return chain;
    }

    // Snap joints: preserve line endpoints exactly; otherwise take midpoint.
    let mut joints = Vec::with_capacity(n);
    for i in 0..n {
        let next_i = (i + 1) % n;
        let end = *chain[i].points.last().unwrap();
        let start = *chain[next_i].points.first().unwrap();
        let joint = if chain[i].geom_type == GeomType::Line {
            end
        } else if chain[next_i].geom_type == GeomType::Line {
            start
        } else {
            (end + start) * 0.5
        };
        joints.push(joint);
    }

    for (i, seg) in chain.iter_mut().enumerate() {
        let start_joint = joints[(i + n - 1) % n];
        let end_joint = joints[i];
        seg.points[0] = start_joint;
        let last = seg.points.len() - 1;
        seg.points[last] = end_joint;
    }
    chain
}

/// Mend a planar [`Face`] by dropping micro-edges, snapping neighbour endpoints,
/// and rebuilding its outer wire facing `+Z` (mirrors upstream `uv_offset._mended`).
pub fn mend_flat_face(face: &Face) -> Result<Face> {
    let raw = face.try_as_occt()?;
    let wires_comp = topo_ds::shape_explore(
        raw,
        ShapeType::Wire.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;
    let nb_wires = topo_ds::compound_nb_children(&wires_comp);
    if nb_wires == 0 {
        return Ok(face.clone());
    }

    let mut rebuilt_wires = Vec::with_capacity(nb_wires);
    let mut any_changed = false;

    for w_idx in 0..nb_wires {
        let wire_shape =
            topo_ds::compound_get_child(&wires_comp, w_idx).map_err(B123dError::occt)?;
        let (segments, changed) = extract_and_check_wire_segments(&wire_shape)?;
        if !changed {
            rebuilt_wires.push(wire_shape);
            continue;
        }
        any_changed = true;
        let mended = mend_flat_wire_segments(&segments);
        let wire_raw = rebuild_wire_from_segments(&mended)?;
        rebuilt_wires.push(wire_raw);
    }

    if !any_changed {
        return ensure_upward_face(face.clone());
    }

    let outer = &rebuilt_wires[0];
    let face_raw = if rebuilt_wires.len() == 1 {
        brep_builder::make_face_from_wire(outer, true).map_err(B123dError::occt)?
    } else {
        let mut holes = topo_ds::shape_make_compound();
        for hole in &rebuilt_wires[1..] {
            topo_ds::compound_add(holes.as_mut().unwrap(), hole).map_err(B123dError::occt)?;
        }
        brep_builder::make_face_with_holes(outer, &holes).map_err(B123dError::occt)?
    };
    ensure_upward_face(Face::from_raw_checked(face_raw)?)
}

// ---------------------------------------------------------------------------
// Seam stitching, period windowing & surface-bound clipping
// ---------------------------------------------------------------------------

/// Keep one period's worth of work-plane regions repeating along `turn`.
///
/// Mirrors upstream `uv_offset._one_period`.
pub fn keep_one_period(regions: &[Face], turn: WorkPeriod) -> Result<Vec<Face>> {
    if regions.is_empty() {
        return Ok(Vec::new());
    }
    let window = make_period_window(regions, turn)?;
    let bool_opts = BoolOpOptions::default();
    let mut out = Vec::new();

    for region in regions {
        let bb = topo_ds::shape_bounding_box(region.try_as_occt()?, true, 0.0)
            .map_err(B123dError::occt)?;
        if bb.is_void {
            continue;
        }
        let bmin = Vector::new(bb.xmin, bb.ymin, 0.0);
        let bmax = Vector::new(bb.xmax, bb.ymax, 0.0);
        let span = (bmax - bmin).dot(turn.axis);
        let low = bmin.dot(turn.axis);

        let is_strip = if span >= turn.length - AT_START {
            let shifted = shift_face_xy(region, turn.axis * turn.length)?;
            let common = AlgoResult::from_raw(
                brep_algo::ffi::brep_common(region.as_occt(), shifted.as_occt(), &bool_opts)
                    .map_err(B123dError::occt)?,
            );
            !extract_faces_from_shape(&common.shape)?.is_empty()
        } else {
            false
        };

        if is_strip {
            let common = AlgoResult::from_raw(
                brep_algo::ffi::brep_common(region.as_occt(), window.as_occt(), &bool_opts)
                    .map_err(B123dError::occt)?,
            );
            out.extend(extract_faces_from_shape(&common.shape)?);
        } else if low >= turn.start - AT_START && low < turn.start + turn.length - AT_START {
            out.push(region.clone());
        }
    }
    Ok(out)
}

/// Construct a flat rectangle covering one period along `turn.axis` from
/// `turn.start` and spanning all `regions` across `turn.across()`.
///
/// Mirrors upstream `uv_offset._window`.
pub fn make_period_window(regions: &[Face], turn: WorkPeriod) -> Result<Face> {
    let across = turn.across();
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for r in regions {
        let bb =
            topo_ds::shape_bounding_box(r.try_as_occt()?, true, 0.0).map_err(B123dError::occt)?;
        if bb.is_void {
            continue;
        }
        let bmin = Vector::new(bb.xmin, bb.ymin, 0.0);
        let bmax = Vector::new(bb.xmax, bb.ymax, 0.0);
        lo = lo.min(bmin.dot(across)).min(bmax.dot(across));
        hi = hi.max(bmin.dot(across)).max(bmax.dot(across));
    }
    if !lo.is_finite() || !hi.is_finite() {
        lo = -1.0;
        hi = 1.0;
    } else {
        lo -= 1.0;
        hi += 1.0;
    }
    let corners = [
        turn.axis * turn.start + across * lo,
        turn.axis * (turn.start + turn.length) + across * lo,
        turn.axis * (turn.start + turn.length) + across * hi,
        turn.axis * turn.start + across * hi,
    ];
    build_polygon_face_xy(&corners)
}

/// Repeat `tools` along periodic directions where the face wraps a full turn,
/// fuse/cut into `flat`, stitch copies across seams, and keep one period per
/// periodic direction (and cut along the second seam on doubly-periodic tori).
///
/// Mirrors upstream `uv_offset._reshaped` + `_cut_at_the_other_seam`.
pub fn stitch_periodic_regions(
    flat: &Face,
    tools: &[Face],
    amount: f64,
    turns: &[WorkPeriod],
    round_it: &[bool],
) -> Result<Vec<Face>> {
    let mut expanded_tools = tools.to_vec();
    for (turn, &whole) in turns.iter().zip(round_it.iter()) {
        if whole {
            let reach = turn.reach(amount);
            let mut next = Vec::with_capacity(expanded_tools.len() * (2 * reach as usize + 1));
            for tool in &expanded_tools {
                for k in -reach..=reach {
                    if k == 0 {
                        next.push(tool.clone());
                    } else {
                        next.push(shift_face_xy(
                            tool,
                            turn.axis * (f64::from(k) * turn.length),
                        )?);
                    }
                }
            }
            expanded_tools = next;
        }
    }

    let margin = fuse_planar_faces(&expanded_tools)?;
    let mut regions = if amount > 0.0 {
        let mut all = Vec::with_capacity(1 + margin.len());
        all.push(flat.clone());
        all.extend(margin);
        fuse_planar_faces(&all)?
    } else {
        cut_planar_faces(flat, &margin)?
    };

    for (turn, &whole) in turns.iter().zip(round_it.iter()) {
        if !whole {
            let reach = turn.reach(amount);
            let mut copies = Vec::with_capacity(regions.len() * (2 * reach as usize + 1));
            for region in &regions {
                for k in -reach..=reach {
                    if k == 0 {
                        copies.push(region.clone());
                    } else {
                        copies.push(shift_face_xy(
                            region,
                            turn.axis * (f64::from(k) * turn.length),
                        )?);
                    }
                }
            }
            regions = fuse_planar_faces(&copies)?;
        }
        regions = keep_one_period(&regions, *turn)?;
    }

    if turns.len() == 2 {
        regions = cut_at_other_seam(&regions, [turns[0], turns[1]])?;
    }
    Ok(regions)
}

/// On doubly-periodic surfaces (e.g. torus), cut any region that spans a full
/// turn along one axis where it crosses the seam of the other axis.
fn cut_at_other_seam(regions: &[Face], turns: [WorkPeriod; 2]) -> Result<Vec<Face>> {
    let bool_opts = BoolOpOptions::default();
    let mut pieces = Vec::new();
    for region in regions {
        let bb = topo_ds::shape_bounding_box(region.try_as_occt()?, true, 0.0)
            .map_err(B123dError::occt)?;
        if bb.is_void {
            continue;
        }
        let bmin = Vector::new(bb.xmin, bb.ymin, 0.0);
        let bmax = Vector::new(bb.xmax, bb.ymax, 0.0);
        let mut split = false;

        for (turn, other) in [(turns[0], turns[1]), (turns[1], turns[0])] {
            if (bmax - bmin).dot(turn.axis) < turn.length - AT_START {
                continue;
            }
            let low = bmin.dot(other.axis);
            let high = bmax.dot(other.axis);
            let k_lo = ((low - other.start) / other.length).ceil() as i64;
            let k_hi = ((high - other.start) / other.length).ceil() as i64;
            let crossed: Vec<i64> = (k_lo..=k_hi)
                .filter(|&k| {
                    let s = other.start + (k as f64) * other.length;
                    low + AT_START < s && s < high - AT_START
                })
                .collect();
            if !crossed.is_empty() {
                split = true;
                let mut ks = Vec::with_capacity(crossed.len() + 1);
                ks.push(crossed[0] - 1);
                ks.extend_from_slice(&crossed);
                for k in ks {
                    let win = make_period_window(
                        std::slice::from_ref(region),
                        WorkPeriod {
                            axis: other.axis,
                            start: other.start + (k as f64) * other.length,
                            length: other.length,
                        },
                    )?;
                    let common = AlgoResult::from_raw(
                        brep_algo::ffi::brep_common(region.as_occt(), win.as_occt(), &bool_opts)
                            .map_err(B123dError::occt)?,
                    );
                    pieces.extend(extract_faces_from_shape(&common.shape)?);
                }
                break;
            }
        }

        if !split {
            pieces.push(region.clone());
        }
    }
    Ok(pieces)
}

/// Clip work-plane regions to the finite non-periodic domain bounds of `chart`,
/// rejecting any region that reaches a degenerate surface pole.
///
/// Mirrors upstream `uv_offset._within_the_surface`.
pub fn clip_to_surface_bounds(
    regions: &[Face],
    chart: &GeodesicChart<'_>,
    mid_uv: (f64, f64),
) -> Result<Vec<Face>> {
    let Some(bounds) = chart.bounds else {
        return Ok(regions.to_vec());
    };
    let u_periodic = chart.periods.iter().any(|p| p.axis == PeriodAxis::U);
    let v_periodic = chart.periods.iter().any(|p| p.axis == PeriodAxis::V);
    let bool_opts = BoolOpOptions::default();

    let mut current = regions.to_vec();
    let specs = [
        (
            0usize,
            Vector::X,
            Vector::Y,
            chart.stretch.0,
            chart.stretch.1,
            bounds.u_min,
            bounds.u_max,
            u_periodic,
        ),
        (
            1usize,
            Vector::Y,
            Vector::X,
            chart.stretch.1,
            chart.stretch.0,
            bounds.v_min,
            bounds.v_max,
            v_periodic,
        ),
    ];

    for (idx, axis, across, scale, across_scale, lo_lim, hi_lim, is_periodic) in specs {
        if is_periodic || current.is_empty() {
            continue;
        }
        for (limit, inwards) in [(lo_lim, 1.0_f64), (hi_lim, -1.0_f64)] {
            if !limit.is_finite() || limit.abs() >= FINITE_BOUND_LIMIT {
                continue;
            }
            let mut boxes = Vec::with_capacity(current.len());
            let mut reached = false;
            for r in &current {
                let bb = topo_ds::shape_bounding_box(r.try_as_occt()?, true, 0.0)
                    .map_err(B123dError::occt)?;
                if bb.is_void {
                    continue;
                }
                let bmin = Vector::new(bb.xmin, bb.ymin, 0.0);
                let bmax = Vector::new(bb.xmax, bb.ymax, 0.0);
                if (bmin.dot(axis) - limit * scale) * inwards <= AT_START
                    || (bmax.dot(axis) - limit * scale) * inwards <= AT_START
                {
                    reached = true;
                }
                boxes.push((bmin, bmax));
            }
            if !reached || boxes.is_empty() {
                continue;
            }

            // Check for a surface pole at the reached boundary.
            let (pu, pv) = if idx == 0 {
                (limit, mid_uv.1)
            } else {
                (mid_uv.0, limit)
            };
            if let Ok(jet) = chart.evaluator.evaluate_jet(pu, pv) {
                let cross_len = if idx == 0 {
                    jet.s_v.length()
                } else {
                    jet.s_u.length()
                };
                if cross_len <= 1e-9 * across_scale {
                    return Err(UvOffsetError::ReachesPole {
                        u: pu,
                        v: pv,
                        metric_det: jet.metric().determinant(),
                    }
                    .into());
                }
            }

            let a_lo = boxes
                .iter()
                .map(|(mn, mx)| mn.dot(across).min(mx.dot(across)))
                .fold(f64::INFINITY, f64::min)
                - 1.0;
            let a_hi = boxes
                .iter()
                .map(|(mn, mx)| mn.dot(across).max(mx.dot(across)))
                .fold(f64::NEG_INFINITY, f64::max)
                + 1.0;
            let far = boxes
                .iter()
                .map(|(mn, mx)| (mx.dot(axis) - mn.dot(axis)).abs())
                .fold(0.0_f64, f64::max)
                + 1.0;
            let near = axis * (limit * scale);
            let corners = [
                near + across * a_lo,
                near + across * a_hi,
                near + axis * (inwards * 3.0 * far) + across * a_hi,
                near + axis * (inwards * 3.0 * far) + across * a_lo,
            ];
            let covered = build_polygon_face_xy(&corners)?;
            let mut clipped = Vec::new();
            for r in &current {
                let common = AlgoResult::from_raw(
                    brep_algo::ffi::brep_common(r.as_occt(), covered.as_occt(), &bool_opts)
                        .map_err(B123dError::occt)?,
                );
                clipped.extend(extract_faces_from_shape(&common.shape)?);
            }
            current = clipped;
        }
    }
    Ok(current)
}

// ---------------------------------------------------------------------------
// Complete trimmed non-planar face offset recovery
// ---------------------------------------------------------------------------

/// Offset a trimmed non-planar (or general) [`Face`] on its carrier surface
/// by marching normal geodesics along every boundary edge, building corner
/// geodesic discs, combining them via planar booleans on the metric-stretched
/// work plane, stitching periodic copies, and reconstructing 3D result wires.
///
/// Mirrors upstream `uv_offset._offset_geodesic`.
pub fn offset_face_geodesic(
    face: &Face,
    amount: f64,
    options: UvOffsetOptions,
) -> Result<ShapeList<Face>> {
    if options.kind != Kind::Arc {
        let chart_info = Chart::from_face(face)?;
        return Err(UvOffsetError::UnsupportedCornerKind {
            surface: chart_info.geom_type(),
            kind: options.kind,
        }
        .into());
    }
    if !options.tolerance.is_finite() || options.tolerance <= 0.0 {
        return Err(UvOffsetError::InvalidTolerance(options.tolerance).into());
    }
    if !amount.is_finite() {
        return Err(UvOffsetError::InvalidOffset {
            offset: amount,
            reason: "offset distance must be finite".into(),
        }
        .into());
    }
    if amount.abs() <= TOLERANCE * 1e-3 {
        return Ok(ShapeList::from(vec![Face::try_from(face.deep_copy()?)?]));
    }

    let raw_face = face.try_as_occt()?;
    let (boundary_edges, at_pole) = collect_boundary_edges(raw_face)?;
    if boundary_edges.is_empty() {
        // Closed sphere or torus has no boundary to move.
        return Ok(ShapeList::from(vec![Face::try_from(face.deep_copy()?)?]));
    }
    if at_pole {
        let chart_info = Chart::from_face(face)?;
        return Err(UvOffsetError::ReachesPole {
            u: chart_info.reference_uv.0,
            v: chart_info.reference_uv.1,
            metric_det: 0.0,
        }
        .into());
    }

    let chart_meta = Chart::from_face(face)?;
    let surface = geom::face_geom_surface(raw_face).map_err(B123dError::occt)?;
    let surf_bounds_arr = geom::geom_surface_bounds(&surface).map_err(B123dError::occt)?;
    let face_bounds = extract_face_uv_bounds(raw_face, surf_bounds_arr)?;
    let surf_bounds = UvBounds::new(
        surf_bounds_arr[0],
        surf_bounds_arr[1],
        surf_bounds_arr[2],
        surf_bounds_arr[3],
    );
    let mid_uv = face_bounds.center();

    let evaluator = OcctSurfaceEvaluator::new(&surface, Some(surf_bounds));
    let chart =
        GeodesicChart::from_midpoint(&evaluator, mid_uv, Some(surf_bounds), chart_meta.periods())?;

    // Build flat work-plane approximation of the face's UV boundary.
    let flat_face = build_work_plane_face_from_edges(&boundary_edges, raw_face, &chart)?;
    let distance = amount.abs();
    let sign = if amount > 0.0 { 1.0 } else { -1.0 };

    // Build edge bands and corner geodesic discs.
    let mut tools: Vec<Face> = Vec::new();
    let mut corner_ends: Vec<(Vector, Vector, (f64, f64))> = Vec::new();

    for edge in &boundary_edges {
        let curve = geom::edge_geom_curve(edge).map_err(B123dError::occt)?;
        let [t0, t1] = geom::edge_curve_bounds(edge).map_err(B123dError::occt)?;
        let t_mid = 0.5 * (t0 + t1);
        let uv_ref = project_curve_param_to_uv(&surface, &curve, t_mid, None, &chart.periods)?;
        let (uv_mid, deriv_mid) =
            sample_edge_uv_and_deriv(&surface, &curve, t_mid, t0, t1, uv_ref, &chart.periods)?;
        let outward = determine_outward_side(&chart, &flat_face, uv_mid, deriv_mid, distance)?;
        let side = outward * sign;

        let samples =
            adaptive_sample_boundary(&chart, t0, t1, side, distance, options.tolerance, |t| {
                sample_edge_uv_and_deriv(&surface, &curve, t, t0, t1, uv_ref, &chart.periods)
            })?;
        tools.extend(build_edge_band_faces(&samples, chart.stretch, distance)?);

        for (param, leaving) in [(t0, 1.0_f64), (t1, -1.0_f64)] {
            let (uv_p, deriv_p) =
                sample_edge_uv_and_deriv(&surface, &curve, param, t0, t1, uv_ref, &chart.periods)?;
            let jet = chart.evaluator.evaluate_jet(uv_p.0, uv_p.1)?;
            let along = (jet.s_u * deriv_p.0 + jet.s_v * deriv_p.1)
                .try_normalized()
                .map_err(|_| UvOffsetError::DegenerateMetric {
                    e: jet.metric().e,
                    f: jet.metric().f,
                    g: jet.metric().g,
                })?
                * leaving;
            corner_ends.push((jet.point, along, uv_p));
        }
    }

    // Group coincident corner endpoints and add geodesic discs at non-smooth corners.
    while let Some((place, along, uv_p)) = corner_ends.pop() {
        let mut leaving = vec![along];
        let mut rest = Vec::with_capacity(corner_ends.len());
        for item in corner_ends {
            if (item.0 - place).length() <= AT_START {
                leaving.push(item.1);
            } else {
                rest.push(item);
            }
        }
        corner_ends = rest;
        if corner_needs_disc(&leaving) {
            tools.push(build_disc_face(&chart, uv_p, distance, options.tolerance)?);
        }
    }

    let turns = chart.work_periods();
    let flat_bb = topo_ds::shape_bounding_box(flat_face.try_as_occt()?, true, 0.0)
        .map_err(B123dError::occt)?;
    let flat_min = Vector::new(flat_bb.xmin, flat_bb.ymin, 0.0);
    let flat_max = Vector::new(flat_bb.xmax, flat_bb.ymax, 0.0);
    let round_it: Vec<bool> = turns
        .iter()
        .map(|t| (flat_max - flat_min).dot(t.axis) >= t.length - AT_START)
        .collect();

    let mut regions = stitch_periodic_regions(&flat_face, &tools, amount, &turns, &round_it)?;
    if regions.is_empty() {
        return Err(UvOffsetError::EmptyResult { offset: amount }.into());
    }

    let mut ended = false;
    if amount > 0.0 {
        let area_before: f64 = regions.iter().map(face_area).sum();
        let covered = clip_to_surface_bounds(&regions, &chart, mid_uv)?;
        let area_after: f64 = covered.iter().map(face_area).sum();
        ended = (area_before - area_after).abs() > NO_AREA;
        regions = covered;
    }

    // Mend flat outlines and map each result region back onto the 3D surface.
    let mut result_faces = Vec::new();
    for region in &regions {
        let mended = mend_flat_face(region).unwrap_or_else(|_| region.clone());
        let lifted = lift_work_face_to_surface(&mended, &surface, &chart, options.tolerance)?;
        let oriented = apply_face_orientation(lifted.into_shape().inner, chart_meta.orientation);
        let mut out_face = Face::from_raw_checked(oriented)?;
        out_face.with_meta_from(face);
        result_faces.push(out_face);
    }

    if result_faces.is_empty() {
        return Err(UvOffsetError::EmptyResult { offset: amount }.into());
    }
    verify_geodesic_offset(&boundary_edges, &result_faces, amount, ended)?;
    Ok(ShapeList::from(result_faces))
}

/// Complete surface-intrinsic face offset dispatcher covering zero offsets,
/// planes, cylinders, cones, spheres, tori, and freeform B-spline faces.
///
/// Falls back to [`offset_face_geodesic`] when analytic fast paths do not apply
/// and [`Kind::Arc`] corners are requested (mirroring upstream `_by_surface`).
pub fn offset_face_2d_complete(
    face: &Face,
    offset: f64,
    options: UvOffsetOptions,
) -> Result<ShapeList<Face>> {
    let _raw = face.try_as_occt()?;
    if !options.tolerance.is_finite() || options.tolerance <= 0.0 {
        return Err(UvOffsetError::InvalidTolerance(options.tolerance).into());
    }
    if !offset.is_finite() {
        return Err(UvOffsetError::InvalidOffset {
            offset,
            reason: "offset distance must be finite".into(),
        }
        .into());
    }
    if offset.abs() <= TOLERANCE * 1e-3 {
        return Ok(ShapeList::from(vec![Face::try_from(face.deep_copy()?)?]));
    }

    let chart = Chart::from_face(face)?;
    if !chart.is_developable() && options.kind != Kind::Arc {
        return Err(UvOffsetError::UnsupportedCornerKind {
            surface: chart.geom_type(),
            kind: options.kind,
        }
        .into());
    }

    if let Err(err) = validate_offset_distance(&chart, offset, options.tolerance) {
        if !err.allows_geodesic_fallback(options.kind) {
            return Err(err.into());
        }
    }

    match &chart.kind {
        ChartKind::Plane { .. } => offset_planar_fast_path(face, offset, options),
        ChartKind::Cylinder { radius, .. } => {
            if let Some(res) =
                try_offset_cylinder_iso_fast_path(face, &chart, *radius, offset, options)?
            {
                return Ok(ShapeList::from(vec![res]));
            }
            if options.kind == Kind::Arc {
                offset_face_geodesic(face, offset, options)
            } else {
                Err(UvOffsetError::OffsetNotBuilt(
                    "trimmed cylinder offset with non-arc corners requires flat offset".into(),
                )
                .into())
            }
        }
        ChartKind::Cone { .. } => {
            if let Some(res) =
                try_offset_full_turn_v_band_fast_path(face, &chart, offset, 1.0, options.tolerance)?
            {
                return Ok(ShapeList::from(vec![res]));
            }
            offset_face_geodesic(face, offset, options)
        }
        ChartKind::Sphere { radius, .. } => {
            if let Some(res) = try_offset_full_turn_v_band_fast_path(
                face,
                &chart,
                offset,
                *radius,
                options.tolerance,
            )? {
                return Ok(ShapeList::from(vec![res]));
            }
            offset_face_geodesic(face, offset, options)
        }
        ChartKind::Torus { minor_radius, .. } => {
            if let Some(res) = try_offset_full_turn_v_band_fast_path(
                face,
                &chart,
                offset,
                *minor_radius,
                options.tolerance,
            )? {
                return Ok(ShapeList::from(vec![res]));
            }
            offset_face_geodesic(face, offset, options)
        }
        ChartKind::FreeformBSpline { .. } => offset_face_geodesic(face, offset, options),
    }
}

/// Verify that produced offset faces are valid and that sampled outer boundary
/// points lie within the expected chord-distance envelope from `boundary`.
///
/// Mirrors upstream `uv_offset._prove`.
pub fn verify_geodesic_offset(
    boundary: &[UniquePtr<OcctShape>],
    faces: &[Face],
    amount: f64,
    ended: bool,
) -> Result<()> {
    for face in faces {
        if !brep_builder::shape_is_valid(face.try_as_occt()?) {
            return Err(UvOffsetError::OffsetNotBuilt(
                "geodesic offset produced an invalid face".into(),
            )
            .into());
        }
    }

    let mut sample_pts = Vec::new();
    for face in faces {
        let (edges, _) = collect_boundary_edges(face.try_as_occt()?)?;
        for edge in &edges {
            if let (Ok(curve), Ok([t0, t1])) =
                (geom::edge_geom_curve(edge), geom::edge_curve_bounds(edge))
            {
                let t_mid = 0.5 * (t0 + t1);
                if let Ok(p) = geom::geom_curve_value(&curve, t_mid) {
                    sample_pts.push(Vector::new(p[0], p[1], p[2]));
                }
            }
        }
    }

    if sample_pts.is_empty() || boundary.is_empty() {
        return Ok(());
    }

    let curves: Vec<_> = boundary
        .iter()
        .filter_map(|e| {
            let c = geom::edge_geom_curve(e).ok()?;
            let [t0, t1] = geom::edge_curve_bounds(e).ok()?;
            Some((c, t0, t1))
        })
        .collect();

    let dist_target = amount.abs();
    let stride = (sample_pts.len() / 48).max(1);
    for pt in sample_pts.iter().step_by(stride) {
        let mut min_dist = f64::INFINITY;
        for (curve, t0, t1) in &curves {
            let d = point_to_curve_distance(curve, *t0, *t1, *pt);
            min_dist = min_dist.min(d);
        }
        if min_dist > 1.25 * dist_target + TOLERANCE
            || (!ended && min_dist < 0.45 * dist_target - TOLERANCE)
        {
            return Err(UvOffsetError::OffsetNotBuilt(format!(
                "offset boundary point deviates from target distance {dist_target:.4} \
                 (measured {min_dist:.4})"
            ))
            .into());
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Internal geometry & OCCT helpers
// ---------------------------------------------------------------------------

fn collect_boundary_edges(raw_face: &OcctShape) -> Result<(Vec<UniquePtr<OcctShape>>, bool)> {
    let edges_comp = topo_ds::shape_explore(
        raw_face,
        ShapeType::Edge.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;
    let nb = topo_ds::compound_nb_children(&edges_comp);
    let mut found = Vec::with_capacity(nb);
    let mut at_pole = false;
    for i in 0..nb {
        let edge = topo_ds::compound_get_child(&edges_comp, i).map_err(B123dError::occt)?;
        let len = geom::edge_length(&edge).unwrap_or(0.0);
        if len <= SINGULAR_METRIC_EPS {
            at_pole = true;
            continue;
        }
        if fillet_offset::ffi::shape_analysis_edge_is_seam(&edge, raw_face) {
            continue;
        }
        found.push(edge);
    }
    Ok((found, at_pole))
}

fn project_curve_param_to_uv(
    surface: &b123d_occt_sys::common::OcctGeomSurface,
    curve: &b123d_occt_sys::common::OcctGeomCurve,
    t: f64,
    ref_uv: Option<(f64, f64)>,
    periods: &[PeriodSpec],
) -> std::result::Result<(f64, f64), UvOffsetError> {
    let p3 = geom::geom_curve_value(curve, t)
        .map_err(|e| UvOffsetError::OffsetNotBuilt(format!("curve eval failed: {e}")))?;
    let proj = geom::geom_project_point_on_surface(surface, p3)
        .map_err(|e| UvOffsetError::OffsetNotBuilt(format!("surface projection failed: {e}")))?;
    if !proj.found {
        return Err(UvOffsetError::OffsetNotBuilt(
            "failed to project boundary curve point onto carrier surface".into(),
        ));
    }
    let (mut u, mut v) = (proj.u, proj.v);
    if let Some((ru, rv)) = ref_uv {
        for p in periods {
            match p.axis {
                PeriodAxis::U => u += p.period * ((ru - u) / p.period).round(),
                PeriodAxis::V => v += p.period * ((rv - v) / p.period).round(),
            }
        }
    }
    Ok((u, v))
}

type UvAndDeriv = ((f64, f64), (f64, f64));

fn sample_edge_uv_and_deriv(
    surface: &b123d_occt_sys::common::OcctGeomSurface,
    curve: &b123d_occt_sys::common::OcctGeomCurve,
    t: f64,
    t0: f64,
    t1: f64,
    ref_uv: (f64, f64),
    periods: &[PeriodSpec],
) -> std::result::Result<UvAndDeriv, UvOffsetError> {
    let uv = project_curve_param_to_uv(surface, curve, t, Some(ref_uv), periods)?;
    let span = (t1 - t0).abs().max(1e-12);
    let h = (span * 1e-4).clamp(1e-9, 1e-5);
    let (ta, tb) = if t - h >= t0 && t + h <= t1 {
        (t - h, t + h)
    } else if t + h <= t1 {
        (t, t + h)
    } else {
        (t - h, t)
    };
    let dt = tb - ta;
    if dt.abs() <= 1e-15 {
        return Err(UvOffsetError::OffsetNotBuilt(
            "degenerate parameter step during boundary sampling".into(),
        ));
    }
    let uva = project_curve_param_to_uv(surface, curve, ta, Some(uv), periods)?;
    let uvb = project_curve_param_to_uv(surface, curve, tb, Some(uv), periods)?;
    Ok((uv, ((uvb.0 - uva.0) / dt, (uvb.1 - uva.1) / dt)))
}

fn determine_outward_side(
    chart: &GeodesicChart<'_>,
    flat_face: &Face,
    uv_mid: (f64, f64),
    deriv_mid: (f64, f64),
    distance: f64,
) -> std::result::Result<f64, UvOffsetError> {
    let jet = chart.evaluator.evaluate_jet(uv_mid.0, uv_mid.1)?;
    let frame = jet.tangent_frame()?;
    let along = (jet.s_u * deriv_mid.0 + jet.s_v * deriv_mid.1)
        .try_normalized()
        .map_err(|_| UvOffsetError::DegenerateMetric {
            e: jet.metric().e,
            f: jet.metric().f,
            g: jet.metric().g,
        })?;
    let across = along.cross(frame.normal);
    let step = jet.metric().tangent_components(jet.s_u, jet.s_v, across)?;
    let way = Vector::new(step.0 * chart.stretch.0, step.1 * chart.stretch.1, 0.0)
        .try_normalized()
        .map_err(|_| UvOffsetError::OffsetNotBuilt("zero outward work-plane direction".into()))?;
    let on_edge = chart.work_point(uv_mid.0, uv_mid.1);

    let ring = extract_face_outer_polyline(flat_face).unwrap_or_default();
    let mut reach = distance / 10.0;
    for _ in 0..8 {
        let beyond = point_in_polygon_2d(on_edge + way * reach, &ring);
        let behind = point_in_polygon_2d(on_edge - way * reach, &ring);
        if beyond != behind {
            return Ok(if beyond { -1.0 } else { 1.0 });
        }
        reach *= 0.25;
    }
    Err(UvOffsetError::OffsetNotBuilt(
        "could not determine outward side of boundary edge".into(),
    ))
}

fn build_work_plane_face_from_edges(
    boundary_edges: &[UniquePtr<OcctShape>],
    raw_face: &OcctShape,
    chart: &GeodesicChart<'_>,
) -> Result<Face> {
    let surface = geom::face_geom_surface(raw_face).map_err(B123dError::occt)?;
    let mut segments = Vec::with_capacity(boundary_edges.len());

    for edge in boundary_edges {
        let curve = geom::edge_geom_curve(edge).map_err(B123dError::occt)?;
        let [t0, t1] = geom::edge_curve_bounds(edge).map_err(B123dError::occt)?;
        let steps = 16usize;
        let mut pts = Vec::with_capacity(steps + 1);
        let mut prev_uv: Option<(f64, f64)> = None;
        for i in 0..=steps {
            let t = t0 + (t1 - t0) * (i as f64 / steps as f64);
            let p3 = geom::geom_curve_value(&curve, t).map_err(B123dError::occt)?;
            let proj =
                geom::geom_project_point_on_surface(&surface, p3).map_err(B123dError::occt)?;
            if !proj.found {
                continue;
            }
            let (mut u, mut v) = (proj.u, proj.v);
            if let Some((pu, pv)) = prev_uv {
                for p in &chart.periods {
                    match p.axis {
                        PeriodAxis::U => u += p.period * ((pu - u) / p.period).round(),
                        PeriodAxis::V => v += p.period * ((pv - v) / p.period).round(),
                    }
                }
            }
            prev_uv = Some((u, v));
            pts.push(chart.work_point(u, v));
        }
        if pts.len() >= 2 {
            let ctype = GeomType::from_occt_curve_int(geom::edge_curve_type(edge).unwrap_or(0))
                .unwrap_or(GeomType::Other);
            segments.push(FlatOutlineSegment {
                geom_type: ctype,
                points: pts,
            });
        }
    }

    let mended = mend_flat_wire_segments(&segments);
    let wire_raw = rebuild_wire_from_segments(&mended)?;
    let face_raw = brep_builder::make_face_from_wire(&wire_raw, true).map_err(B123dError::occt)?;
    ensure_upward_face(Face::from_raw_checked(face_raw)?)
}

fn lift_work_face_to_surface(
    work_face: &Face,
    surface: &b123d_occt_sys::common::OcctGeomSurface,
    chart: &GeodesicChart<'_>,
    tolerance: f64,
) -> Result<Face> {
    let raw = work_face.try_as_occt()?;
    let bb_work = topo_ds::shape_bounding_box(raw, true, 0.0).map_err(B123dError::occt)?;
    if bb_work.is_void {
        return Err(UvOffsetError::OffsetNotBuilt("empty work-plane face".into()).into());
    }
    let (u_min, v_min) = chart.uv_from_work(bb_work.xmin, bb_work.ymin);
    let (u_max, v_max) = chart.uv_from_work(bb_work.xmax, bb_work.ymax);
    let built = brep_builder::make_face_from_surface(
        surface,
        u_min,
        u_max,
        v_min,
        v_max,
        tolerance.min(TOLERANCE),
    )
    .map_err(|e| UvOffsetError::OffsetNotBuilt(e.to_string()))?;
    Face::from_raw_checked(built)
}

fn build_polygon_face_xy(points: &[Vector]) -> Result<Face> {
    if points.len() < 3 {
        return Err(B123dError::invalid_geometry(
            "polygon face requires at least 3 vertices",
        ));
    }
    let mut flat = Vec::with_capacity(points.len() * 3);
    for p in points {
        flat.push(p.x);
        flat.push(p.y);
        flat.push(0.0);
    }
    let wire = brep_builder::make_polygon(&flat, true).map_err(B123dError::occt)?;
    let face_raw = brep_builder::make_face_from_wire(&wire, true).map_err(B123dError::occt)?;
    ensure_upward_face(Face::from_raw_checked(face_raw)?)
}

fn build_nonzero_polygon_face_xy(points: &[Vector]) -> Result<Option<Face>> {
    if points.len() < 3 {
        return Ok(None);
    }
    let twice_area: f64 = points
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let b = points[(i + 1) % points.len()];
            a.x * b.y - b.x * a.y
        })
        .sum();
    if twice_area.abs() <= 2.0 * NO_AREA {
        return Ok(None);
    }
    let mut deduped = Vec::with_capacity(points.len());
    for &p in points {
        if deduped
            .last()
            .is_none_or(|prev: &Vector| (p - *prev).length() > MEETING_TOL)
        {
            deduped.push(p);
        }
    }
    if deduped.len() >= 2 && (*deduped.last().unwrap() - deduped[0]).length() <= MEETING_TOL {
        deduped.pop();
    }
    if deduped.len() < 3 {
        return Ok(None);
    }
    Ok(Some(build_polygon_face_xy(&deduped)?))
}

fn ensure_upward_face(face: Face) -> Result<Face> {
    let normal = face_reference_normal(face.try_as_occt()?)?;
    if normal.z < 0.0 {
        Face::from_raw_checked(topo_ds::shape_reversed(face.as_occt()))
    } else {
        Ok(face)
    }
}

fn shift_face_xy(face: &Face, delta: Vector) -> Result<Face> {
    let mat = [
        1.0, 0.0, 0.0, delta.x, //
        0.0, 1.0, 0.0, delta.y, //
        0.0, 0.0, 1.0, delta.z, //
        0.0, 0.0, 0.0, 1.0,
    ];
    let moved =
        brep_builder::transform_shape(face.try_as_occt()?, &mat, true).map_err(B123dError::occt)?;
    Face::from_raw_checked(moved)
}

fn fuse_planar_faces(faces: &[Face]) -> Result<Vec<Face>> {
    if faces.len() <= 1 {
        return Ok(faces.to_vec());
    }
    let opts = BoolOpOptions::default();
    let mut acc = faces[0].clone();
    for tool in &faces[1..] {
        let res = AlgoResult::from_raw(
            brep_algo::ffi::brep_fuse(acc.as_occt(), tool.as_occt(), &opts)
                .map_err(B123dError::occt)?,
        );
        let fused = extract_faces_from_shape(&res.shape)?;
        if fused.is_empty() {
            return Err(
                UvOffsetError::OffsetNotBuilt("planar fuse returned empty result".into()).into(),
            );
        }
        if fused.len() == 1 {
            acc = fused.into_iter().next().unwrap();
        } else {
            // Multiple disconnected components: pack and continue fusing against compound.
            let mut comp = topo_ds::shape_make_compound();
            for f in &fused {
                topo_ds::compound_add(comp.as_mut().unwrap(), f.as_occt())
                    .map_err(B123dError::occt)?;
            }
            acc = Face::from_raw(comp);
        }
    }
    let mut out = extract_faces_from_shape(acc.as_occt())?;
    for f in &mut out {
        *f = align_face_normal(f.clone().into_shape().inner, Vector::Z)
            .and_then(Face::from_raw_checked)?;
    }
    Ok(out)
}

fn cut_planar_faces(target: &Face, tools: &[Face]) -> Result<Vec<Face>> {
    if tools.is_empty() {
        return Ok(vec![target.clone()]);
    }
    let opts = BoolOpOptions::default();
    let mut current = vec![target.clone()];
    for tool in tools {
        let mut next = Vec::new();
        for piece in &current {
            let res = AlgoResult::from_raw(
                brep_algo::ffi::brep_cut(piece.as_occt(), tool.as_occt(), &opts)
                    .map_err(B123dError::occt)?,
            );
            next.extend(extract_faces_from_shape(&res.shape)?);
        }
        current = next;
        if current.is_empty() {
            break;
        }
    }
    Ok(current)
}

fn extract_faces_from_shape(shape: &OcctShape) -> Result<Vec<Face>> {
    if b123d_occt_sys::common::shape_is_null(shape) {
        return Ok(Vec::new());
    }
    let comp = topo_ds::shape_explore(
        shape,
        ShapeType::Face.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;
    let nb = topo_ds::compound_nb_children(&comp);
    let mut out = Vec::with_capacity(nb);
    for i in 0..nb {
        let raw = topo_ds::compound_get_child(&comp, i).map_err(B123dError::occt)?;
        out.push(Face::from_raw_checked(raw)?);
    }
    Ok(out)
}

fn extract_and_check_wire_segments(wire: &OcctShape) -> Result<(Vec<FlatOutlineSegment>, bool)> {
    let edges_comp = topo_ds::shape_explore(
        wire,
        ShapeType::Edge.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;
    let nb = topo_ds::compound_nb_children(&edges_comp);
    let mut segs = Vec::with_capacity(nb);
    let mut changed = false;

    for i in 0..nb {
        let edge = topo_ds::compound_get_child(&edges_comp, i).map_err(B123dError::occt)?;
        let len = geom::edge_length(&edge).unwrap_or(0.0);
        if len <= TOO_SHORT {
            changed = true;
        }
        let curve = geom::edge_geom_curve(&edge).map_err(B123dError::occt)?;
        let [t0, t1] = geom::edge_curve_bounds(&edge).map_err(B123dError::occt)?;
        let ctype = GeomType::from_occt_curve_int(geom::edge_curve_type(&edge).unwrap_or(0))
            .unwrap_or(GeomType::Other);
        let steps = if ctype == GeomType::Line { 1 } else { 8 };
        let mut pts = Vec::with_capacity(steps + 1);
        for k in 0..=steps {
            let t = t0 + (t1 - t0) * (k as f64 / steps as f64);
            let p = geom::geom_curve_value(&curve, t).map_err(B123dError::occt)?;
            pts.push(Vector::new(p[0], p[1], 0.0));
        }
        if topo_ds::shape_orientation(&edge) == ShapeOrientation::Reversed.to_occt_int() {
            pts.reverse();
        }
        segs.push(FlatOutlineSegment {
            geom_type: ctype,
            points: pts,
        });
    }

    if !changed && segs.len() >= 2 {
        for i in 0..segs.len() {
            let end = *segs[i].points.last().unwrap();
            let start = *segs[(i + 1) % segs.len()].points.first().unwrap();
            if (end - start).length() > MEETING_TOL {
                changed = true;
                break;
            }
        }
    }
    Ok((segs, changed))
}

fn rebuild_wire_from_segments(segments: &[FlatOutlineSegment]) -> Result<UniquePtr<OcctShape>> {
    let mut comp = topo_ds::shape_make_compound();
    for seg in segments {
        if seg.points.len() < 2 {
            continue;
        }
        let edge_raw = if seg.geom_type == GeomType::Line || seg.points.len() == 2 {
            let a = seg.points[0];
            let b = *seg.points.last().unwrap();
            if (b - a).length() <= MEETING_TOL {
                continue;
            }
            brep_builder::make_edge_two_pts(&[a.x, a.y, 0.0], &[b.x, b.y, 0.0])
                .map_err(B123dError::occt)?
        } else {
            let mut flat = Vec::with_capacity(seg.points.len() * 3);
            for p in &seg.points {
                flat.push(p.x);
                flat.push(p.y);
                flat.push(0.0);
            }
            let curve = geom::geom_points_to_bspline(
                &flat,
                1,
                3,
                MIN_BSPLINE_TOL.max(DEFAULT_TOLERANCE * 0.1),
            )
            .map_err(B123dError::occt)?;
            let u0 = geom::geom_curve_first_param(&curve).map_err(B123dError::occt)?;
            let u1 = geom::geom_curve_last_param(&curve).map_err(B123dError::occt)?;
            brep_builder::make_edge_from_curve(&curve, u0, u1).map_err(B123dError::occt)?
        };
        topo_ds::compound_add(comp.as_mut().unwrap(), &edge_raw).map_err(B123dError::occt)?;
    }
    brep_builder::make_wire_from_edges(&comp).map_err(B123dError::occt)
}

fn extract_face_outer_polyline(face: &Face) -> Result<Vec<Vector>> {
    let comp = topo_ds::shape_explore(
        face.try_as_occt()?,
        ShapeType::Edge.to_occt_int(),
        ShapeType::Shape.to_occt_int(),
    )
    .map_err(B123dError::occt)?;
    let nb = topo_ds::compound_nb_children(&comp);
    let mut pts = Vec::new();
    for i in 0..nb {
        let edge = topo_ds::compound_get_child(&comp, i).map_err(B123dError::occt)?;
        let curve = geom::edge_geom_curve(&edge).map_err(B123dError::occt)?;
        let [t0, t1] = geom::edge_curve_bounds(&edge).map_err(B123dError::occt)?;
        for k in 0..8 {
            let t = t0 + (t1 - t0) * (k as f64 / 8.0);
            let p = geom::geom_curve_value(&curve, t).map_err(B123dError::occt)?;
            pts.push(Vector::new(p[0], p[1], 0.0));
        }
    }
    Ok(pts)
}

fn point_in_polygon_2d(pt: Vector, poly: &[Vector]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let pi = poly[i];
        let pj = poly[j];
        if ((pi.y > pt.y) != (pj.y > pt.y))
            && (pt.x < (pj.x - pi.x) * (pt.y - pi.y) / (pj.y - pi.y) + pi.x)
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn face_area(face: &Face) -> f64 {
    face.try_as_occt()
        .ok()
        .and_then(|raw| topo_ds::shape_surface_props(raw).ok())
        .map_or(0.0, |p| p.mass.abs())
}

fn polyline_length(pts: &[Vector]) -> f64 {
    pts.windows(2).map(|w| (w[1] - w[0]).length()).sum()
}

fn point_to_segment_dist_2d(p: Vector, a: Vector, b: Vector) -> f64 {
    let ab = Vector::new(b.x - a.x, b.y - a.y, 0.0);
    let len_sq = ab.length_squared();
    if len_sq <= 1e-30 {
        return (p.x - a.x).hypot(p.y - a.y);
    }
    let t = (((p.x - a.x) * ab.x + (p.y - a.y) * ab.y) / len_sq).clamp(0.0, 1.0);
    let proj_x = a.x + t * ab.x;
    let proj_y = a.y + t * ab.y;
    (p.x - proj_x).hypot(p.y - proj_y)
}

fn max_midpoint_error(coarse: &[Sample], fine: &[Sample], stretch: (f64, f64)) -> f64 {
    let mut max_err = 0.0_f64;
    for run in classify_sample_runs(coarse, stretch) {
        if !run.regular {
            continue;
        }
        for i in run.start..run.end {
            if let (Some(a), Some(b), Some(mid)) = (
                coarse[i].offset_work,
                coarse[i + 1].offset_work,
                fine[2 * i + 1].offset_work,
            ) {
                max_err = max_err.max(point_to_segment_dist_2d(mid, a, b));
            }
        }
    }
    max_err
}

fn point_to_curve_distance(
    curve: &b123d_occt_sys::common::OcctGeomCurve,
    t0: f64,
    t1: f64,
    pt: Vector,
) -> f64 {
    if let Ok(proj) = geom::geom_project_point_on_curve(curve, [pt.x, pt.y, pt.z]) {
        if proj.found && proj.param >= t0 - 1e-6 && proj.param <= t1 + 1e-6 {
            return proj.distance;
        }
    }
    let mut best = f64::INFINITY;
    for k in 0..=16 {
        let t = t0 + (t1 - t0) * (k as f64 / 16.0);
        if let Ok(p) = geom::geom_curve_value(curve, t) {
            let d = (Vector::new(p[0], p[1], p[2]) - pt).length();
            best = best.min(d);
        }
    }
    best
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::geometry::Plane;
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

    fn assert_close(a: f64, b: f64, tol: f64, label: &str) {
        assert!(
            (a - b).abs() <= tol,
            "{label}: expected {b:.9}, got {a:.9} (diff = {:.3e})",
            (a - b).abs()
        );
    }

    #[test]
    fn geodesic_walk_on_analytic_sphere_and_cylinder() {
        // Unit sphere: walk from equator (0, 0) at 45° azimuth for distance 1.0 rad.
        let sphere = Chart::sphere(Plane::XY, 1.0, UvBounds::new(0.0, TAU, -1.2, 1.2)).unwrap();
        let chart = GeodesicChart::from_midpoint(
            &sphere,
            (0.0, 0.0),
            Some(sphere.bounds),
            sphere.periods(),
        )
        .unwrap();
        let alpha = FRAC_PI_4;
        let d = 1.0_f64;
        let heading = Vector::new(0.0, alpha.cos(), alpha.sin());
        let (u_end, v_end) = chart.walk_geodesic(0.0, 0.0, heading, d, 1e-6).unwrap();
        let p_end = sphere.evaluate_analytic(u_end, v_end).unwrap().point;
        let p_exact = Vector::new(d.cos(), d.sin() * alpha.cos(), d.sin() * alpha.sin());
        assert!(
            (p_end - p_exact).length() < 1e-7,
            "sphere geodesic error: {}",
            (p_end - p_exact).length()
        );

        // Cylinder R = 3: helix at 30° pitch over arc length 6.0.
        let cyl = Chart::cylinder(Plane::XY, 3.0, UvBounds::new(0.0, TAU, 0.0, 10.0)).unwrap();
        let cyl_chart =
            GeodesicChart::from_midpoint(&cyl, (0.0, 2.0), Some(cyl.bounds), cyl.periods())
                .unwrap();
        let beta = 30.0_f64.to_radians();
        let dist = 6.0_f64;
        let (cu, cv) = cyl_chart
            .walk_geodesic(
                0.0,
                2.0,
                Vector::new(0.0, beta.cos(), beta.sin()),
                dist,
                1e-6,
            )
            .unwrap();
        assert_close(cu, (beta.cos() / 3.0) * dist, 1e-7, "cylinder helix u");
        assert_close(cv, 2.0 + beta.sin() * dist, 1e-7, "cylinder helix v");
    }

    #[test]
    fn adaptive_sampling_and_corner_disc_on_sphere() {
        let sphere = Chart::sphere(Plane::XY, 5.0, UvBounds::new(0.0, TAU, -1.2, 1.2)).unwrap();
        let chart = GeodesicChart::from_midpoint(
            &sphere,
            (0.0, 0.0),
            Some(sphere.bounds),
            sphere.periods(),
        )
        .unwrap();

        // Sample an equatorial boundary arc u in [0, 0.5], v = 0 offset northward (+v) by 1.0.
        let samples = adaptive_sample_boundary(&chart, 0.0, 0.5, -1.0, 1.0, 1e-3, |t| {
            Ok(((t, 0.0), (1.0, 0.0)))
        })
        .unwrap();
        assert!(samples.len() >= 9);
        let runs = classify_sample_runs(&samples, chart.stretch);
        assert_eq!(runs.len(), 1);
        assert!(runs[0].regular);

        // Every offset endpoint should lie at geodesic distance 1.0 (latitude ±0.2 rad on R=5).
        for s in &samples {
            let off_w = s.offset_work.unwrap();
            let (_u, v) = chart.uv_from_work(off_w.x, off_w.y);
            assert_close(v.abs(), 1.0 / 5.0, 1e-5, "equator offset latitude");
        }

        // Geodesic disc rim of radius 1.0 around (0, 0) on R = 5 sphere.
        let rim = sample_geodesic_disc(&chart, (0.0, 0.0), 1.0, 1e-3).unwrap();
        assert!(rim.len() >= 16);
        let center_3d = sphere.evaluate_analytic(0.0, 0.0).unwrap().point;
        for wp in &rim {
            let (ru, rv) = chart.uv_from_work(wp.x, wp.y);
            let p3 = sphere.evaluate_analytic(ru, rv).unwrap().point;
            let central = (center_3d.dot(p3) / 25.0).clamp(-1.0, 1.0).acos();
            assert_close(5.0 * central, 1.0, 1e-4, "disc geodesic radius");
        }

        // Smooth vs sharp corner classification.
        assert!(!corner_needs_disc(&[Vector::X, -Vector::X]));
        assert!(corner_needs_disc(&[Vector::X, Vector::Y]));
        assert!(corner_needs_disc(&[Vector::X]));
    }

    #[test]
    fn mend_flat_wire_drops_micro_edge_and_preserves_line_joints() {
        let segs = vec![
            FlatOutlineSegment {
                geom_type: GeomType::Line,
                points: vec![Vector::new(0.0, 0.0, 0.0), Vector::new(10.0, 0.0, 0.0)],
            },
            // Micro-edge shorter than TOO_SHORT (1e-5)
            FlatOutlineSegment {
                geom_type: GeomType::Other,
                points: vec![
                    Vector::new(10.0, 0.0, 0.0),
                    Vector::new(10.0 + 1e-7, 1e-7, 0.0),
                ],
            },
            FlatOutlineSegment {
                geom_type: GeomType::Other,
                points: vec![
                    Vector::new(10.0 + 1e-7, 1e-7, 0.0),
                    Vector::new(10.0, 5.0, 0.0),
                    Vector::new(10.0, 10.0, 0.0),
                ],
            },
            FlatOutlineSegment {
                geom_type: GeomType::Line,
                points: vec![Vector::new(10.0, 10.0, 0.0), Vector::new(0.0, 10.0, 0.0)],
            },
            FlatOutlineSegment {
                geom_type: GeomType::Line,
                points: vec![Vector::new(0.0, 10.0, 0.0), Vector::new(0.0, 0.0, 0.0)],
            },
        ];

        let mended = mend_flat_wire_segments(&segs);
        assert_eq!(mended.len(), 4, "micro-edge should be dropped");
        // Line endpoint (10.0, 0.0, 0.0) must be preserved exactly.
        assert_close(mended[0].points[1].x, 10.0, 1e-12, "line x preserved");
        assert_close(mended[0].points[1].y, 0.0, 1e-12, "line y preserved");
        // Next segment start snaps to the line endpoint.
        assert_close(mended[1].points[0].x, 10.0, 1e-12, "snapped x");
        assert_close(mended[1].points[0].y, 0.0, 1e-12, "snapped y");
    }

    #[test]
    fn seam_window_and_pole_clipping_and_occt_evaluator() {
        let sphere_solid = brep_builder::make_sphere(10.0, TAU).unwrap();
        let faces = extract_faces_from_shape(&sphere_solid).unwrap();
        let sphere_face = faces[0].clone();
        let surf = geom::face_geom_surface(sphere_face.as_occt()).unwrap();
        let b = geom::geom_surface_bounds(&surf).unwrap();
        let bounds = UvBounds::new(b[0], b[1], b[2], b[3]);
        let eval = OcctSurfaceEvaluator::new(&surf, Some(bounds));
        let chart = GeodesicChart::from_midpoint(
            &eval,
            (0.5, 0.0),
            Some(bounds),
            vec![PeriodSpec::new(PeriodAxis::U, b[0], TAU)],
        )
        .unwrap();

        // A flat rectangle reaching the north pole (v = π/2) must trigger ReachesPole.
        let near_pole = build_polygon_face_xy(&[
            chart.work_point(0.0, 0.5),
            chart.work_point(1.0, 0.5),
            chart.work_point(1.0, FRAC_PI_2),
            chart.work_point(0.0, FRAC_PI_2),
        ])
        .unwrap();
        let err = clip_to_surface_bounds(&[near_pole], &chart, (0.5, 0.0)).unwrap_err();
        assert!(
            err.to_string().contains("pole"),
            "expected pole error, got: {err}"
        );

        // One-period keeping on a single interior face returns it unchanged.
        let inner = build_polygon_face_xy(&[
            chart.work_point(1.0, -0.3),
            chart.work_point(2.0, -0.3),
            chart.work_point(2.0, 0.3),
            chart.work_point(1.0, 0.3),
        ])
        .unwrap();
        let kept = keep_one_period(std::slice::from_ref(&inner), chart.work_periods()[0]).unwrap();
        assert_eq!(kept.len(), 1);
        assert_close(face_area(&kept[0]), face_area(&inner), 1e-6, "kept area");
    }

    #[test]
    fn offset_face_2d_complete_handles_plane_and_full_turn_band() {
        // Planar rectangle offset outward by 2.0: 10×20 -> 14×24 (minus rounded corners:
        // 14*24 - 4*r^2 + pi*r^2).
        let rect = build_polygon_face_xy(&[
            Vector::new(0.0, 0.0, 0.0),
            Vector::new(10.0, 0.0, 0.0),
            Vector::new(10.0, 20.0, 0.0),
            Vector::new(0.0, 20.0, 0.0),
        ])
        .unwrap();
        let out = offset_face_2d_complete(&rect, 2.0, UvOffsetOptions::default()).unwrap();
        assert_eq!(out.len(), 1);
        let expected_area = 200.0 + 2.0 * (2.0 * 30.0) + std::f64::consts::PI * 4.0;
        assert_close(
            face_area(&out[0]),
            expected_area,
            1e-2,
            "planar arc offset area",
        );

        // Full-turn cylindrical band offset outward by 1.5 increases height from 10 to 13.
        let cyl_solid = brep_builder::make_cylinder(5.0, 10.0, TAU).unwrap();
        let cyl_faces = extract_faces_from_shape(&cyl_solid).unwrap();
        let cyl_face = cyl_faces
            .into_iter()
            .find(|f| {
                GeomType::from_occt_surface_int(geom::face_surface_type(f.as_occt()).unwrap())
                    == Some(GeomType::Cylinder)
            })
            .unwrap();
        let grown = offset_face_2d_complete(&cyl_face, 1.5, UvOffsetOptions::default()).unwrap();
        assert_eq!(grown.len(), 1);
        let expected_cyl_area = TAU * 5.0 * 13.0;
        assert_close(
            face_area(&grown[0]),
            expected_cyl_area,
            1e-2,
            "cylinder band offset area",
        );

        // Non-arc corner on sphere is rejected.
        let sphere_solid = brep_builder::make_sphere(5.0, TAU).unwrap();
        let sphere_face = extract_faces_from_shape(&sphere_solid).unwrap()[0].clone();
        let err = offset_face_2d_complete(
            &sphere_face,
            1.0,
            UvOffsetOptions::default().with_kind(Kind::Intersection),
        )
        .unwrap_err();
        assert!(matches!(err, B123dError::OffsetFailure(_)));
    }
}
