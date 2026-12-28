//! Gordon transfinite surface interpolation over intersecting B-spline curve networks.
//!
//! Replaces upstream Python's `ocp_gordon` / `Face.make_gordon_surface` with a pure-Rust +
//! OpenCASCADE (`b123d_occt_sys::shape_clean_gordon`) implementation of the classical
//! Gordon surface construction (Gordon 1969; Piegl & Tiller, *The NURBS Book*, Ch. 9–10):
//!
//! $$S_{\text{gordon}}(u, v) = S_u(u, v) + S_v(u, v) - T(u, v)$$
//!
//! where:
//! - $S_u(u, v)$ is the B-spline loft interpolating all U-curves (profiles) $C_k(u)$ at
//!   common V-parameters $\bar{v}_k$,
//! - $S_v(u, v)$ is the B-spline loft interpolating all V-curves (guides) $D_l(v)$ at
//!   common U-parameters $\bar{u}_l$, and
//! - $T(u, v)$ is the tensor-product B-spline surface interpolating the intersection grid
//!   $P_{l, k} = C_k(\bar{u}_l) = D_l(\bar{v}_k)$ in the same interpolation bases.
//!
//! All three surfaces are elevated to a common `(u_deg, v_deg)` and refined to a common
//! `(U, V)` knot vector using OCCT's `bspline_curve_increase_degree` and
//! `bspline_curve_insert_knot`, after which the Gordon surface poles are formed by exact
//! linear combination `P_gordon = P_Su + P_Sv - P_T` and wrapped into an OCCT
//! `Geom_BSplineSurface` / `TopoDS_Face`.

use b123d_core::enums::{GeomType, ShapeOrientation};
use b123d_core::{B123dError, Result};
use b123d_occt_sys::brep_builder;
use b123d_occt_sys::common::OcctGeomCurve;
use b123d_occt_sys::cxx::UniquePtr;
use b123d_occt_sys::geom;
use b123d_occt_sys::shape_clean_gordon::{self, BSplineCurveData};
use nalgebra::{DMatrix, DVector};

use crate::types::{Edge, Face};

/// Default geometric tolerance used by upstream `Face.make_gordon_surface`.
pub const DEFAULT_GORDON_TOLERANCE: f64 = 3e-4;

/// OCCT `Precision::Confusion()` used when wrapping a `Geom_BSplineSurface` into a `TopoDS_Face`.
const FACE_CONFUSION_TOL: f64 = 1e-7;

/// Parametric tolerance for detecting identical endpoints / exact parameter matches on `[0, 1]`.
const PARAM_MATCH_TOL: f64 = 1e-9;

/// Maximum polynomial degree used for cross-curve interpolation bases (`S_u`, `S_v`, `T`).
const MAX_INTERP_DEGREE: usize = 3;

/// Interpolate a Gordon transfinite B-spline surface through an intersecting network of
/// U-direction profile edges (`u_curves`) and V-direction guide edges (`v_curves`).
///
/// Each edge in `u_curves` must intersect every edge in `v_curves` within `tolerance`.
/// Input curves may be supplied in arbitrary order and with arbitrary orientations; they
/// are sorted and consistently oriented before lofting.
///
/// # Errors
///
/// Returns [`B123dError::InvalidArgument`] if fewer than 2 U-curves or 2 V-curves are
/// provided or if `tolerance` is not finite and positive.
/// Returns [`B123dError::NullShape`] if any input edge is null.
/// Returns [`B123dError::InvalidGeometry`] if curves fail to intersect within `tolerance`,
/// form a tangled/non-monotone grid, or produce a singular interpolation system.
pub fn interpolate_curve_network(
    u_curves: &[Edge],
    v_curves: &[Edge],
    tolerance: f64,
) -> Result<Face> {
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(B123dError::invalid_argument(format!(
            "Gordon surface tolerance must be finite and positive, got {tolerance}"
        )));
    }
    if u_curves.len() < 2 {
        return Err(B123dError::invalid_argument(format!(
            "Gordon surface requires at least 2 U-curves (profiles), got {}",
            u_curves.len()
        )));
    }
    if v_curves.len() < 2 {
        return Err(B123dError::invalid_argument(format!(
            "Gordon surface requires at least 2 V-curves (guides), got {}",
            v_curves.len()
        )));
    }

    let approx_tol = (tolerance * 0.01).clamp(1e-9, 1e-6);

    // 1. Convert input Edges into clamped non-rational Geom_BSplineCurves.
    let mut u_bsplines = Vec::with_capacity(u_curves.len());
    for (idx, edge) in u_curves.iter().enumerate() {
        let curve = edge_to_non_rational_bspline(edge, approx_tol).map_err(|err| {
            B123dError::invalid_geometry(format!("failed converting U-curve {idx}: {err}"))
        })?;
        u_bsplines.push(curve);
    }

    let mut v_bsplines = Vec::with_capacity(v_curves.len());
    for (idx, edge) in v_curves.iter().enumerate() {
        let curve = edge_to_non_rational_bspline(edge, approx_tol).map_err(|err| {
            B123dError::invalid_geometry(format!("failed converting V-curve {idx}: {err}"))
        })?;
        v_bsplines.push(curve);
    }

    // 2. Find curve-network intersections, sort curves consistently, and orient them.
    let mut network = order_and_orient_network(u_bsplines, v_bsplines, tolerance)?;

    // 3. Linearly reparametrize curves to [0, 1] and apply smooth monotone
    //    reparametrization whenever interior intersection parameters differ across curves.
    let (u_common_params, v_common_params) =
        reparametrize_network_to_common_grid(&mut network, approx_tol)?;

    // 4. Make U-curves and V-curves internally compatible (common degree & knot vector).
    let (u_compat, u_deg, u_knots, u_mults) = make_curves_compatible(network.u_curves)?;
    let (v_compat, v_deg, v_knots, v_mults) = make_curves_compatible(network.v_curves)?;

    // Recompute exact intersection grid points from the compatible reparametrized curves
    // so S_u, S_v, and T agree identically at every (u_bar[l], v_bar[k]).
    let m = u_compat.len();
    let n = v_compat.len();
    let mut grid_points = vec![vec![[0.0; 3]; m]; n];
    for (l, &u_val) in u_common_params.iter().enumerate() {
        for (k, &v_val) in v_common_params.iter().enumerate() {
            let pu = eval_bspline_curve_data(&u_compat[k], u_val);
            let pv = eval_bspline_curve_data(&v_compat[l], v_val);
            let gap = dist3(pu, pv);
            if gap > tolerance * 2.0 + 1e-6 {
                return Err(B123dError::invalid_geometry(format!(
                    "reparametrized curves diverged at grid ({l}, {k}): gap {gap:.3e} > tol {tolerance:.3e}"
                )));
            }
            grid_points[l][k] = midpoint3(pu, pv);
        }
    }

    // 5. Build interpolation bases in U (for S_v and T) and V (for S_u and T).
    let u_interp_deg = MAX_INTERP_DEGREE.min(n - 1);
    let v_interp_deg = MAX_INTERP_DEGREE.min(m - 1);

    let (u_interp_knots, u_interp_mults) = averaging_knot_vector(&u_common_params, u_interp_deg)?;
    let (v_interp_knots, v_interp_mults) = averaging_knot_vector(&v_common_params, v_interp_deg)?;

    let a_u = collocation_matrix(
        &u_common_params,
        u_interp_deg,
        &u_interp_knots,
        &u_interp_mults,
    );
    let a_v = collocation_matrix(
        &v_common_params,
        v_interp_deg,
        &v_interp_knots,
        &v_interp_mults,
    );

    let lu_u = a_u.lu();
    let lu_v = a_v.lu();

    // 5a. S_u: loft across U-profiles (u_compat) along V using basis (v_interp_deg, V_interp).
    let n_u_poles = u_compat[0].poles.len() / 3;
    let mut su_poles = vec![0.0; 3 * n_u_poles * m];
    for a in 0..n_u_poles {
        for coord in 0..3 {
            let rhs = DVector::from_fn(m, |k, _| u_compat[k].poles[a * 3 + coord]);
            let sol = lu_v.solve(&rhs).ok_or_else(|| {
                B123dError::invalid_geometry("singular V-collocation matrix while building S_u")
            })?;
            for b in 0..m {
                su_poles[(a * m + b) * 3 + coord] = sol[b];
            }
        }
    }
    let s_u = TensorSurface {
        u_deg,
        v_deg: v_interp_deg as i32,
        nb_u: n_u_poles,
        nb_v: m,
        poles: su_poles,
        u_knots,
        u_mults,
        v_knots: v_interp_knots.clone(),
        v_mults: v_interp_mults.clone(),
    };

    // 5b. S_v: loft across V-guides (v_compat) along U using basis (u_interp_deg, U_interp).
    let n_v_poles = v_compat[0].poles.len() / 3;
    let mut sv_poles = vec![0.0; 3 * n * n_v_poles];
    for b in 0..n_v_poles {
        for coord in 0..3 {
            let rhs = DVector::from_fn(n, |l, _| v_compat[l].poles[b * 3 + coord]);
            let sol = lu_u.solve(&rhs).ok_or_else(|| {
                B123dError::invalid_geometry("singular U-collocation matrix while building S_v")
            })?;
            for a in 0..n {
                sv_poles[(a * n_v_poles + b) * 3 + coord] = sol[a];
            }
        }
    }
    let s_v = TensorSurface {
        u_deg: u_interp_deg as i32,
        v_deg,
        nb_u: n,
        nb_v: n_v_poles,
        poles: sv_poles,
        u_knots: u_interp_knots.clone(),
        u_mults: u_interp_mults.clone(),
        v_knots,
        v_mults,
    };

    // 5c. T: tensor-product surface interpolating grid_points[l][k] in (U_interp, V_interp).
    let mut t_poles = vec![0.0; 3 * n * m];
    for coord in 0..3 {
        let mut temp = vec![vec![0.0; m]; n];
        for l in 0..n {
            let rhs = DVector::from_fn(m, |k, _| grid_points[l][k][coord]);
            let sol = lu_v.solve(&rhs).ok_or_else(|| {
                B123dError::invalid_geometry("singular V-collocation matrix while building T")
            })?;
            for b in 0..m {
                temp[l][b] = sol[b];
            }
        }
        for b in 0..m {
            let rhs = DVector::from_fn(n, |l, _| temp[l][b]);
            let sol = lu_u.solve(&rhs).ok_or_else(|| {
                B123dError::invalid_geometry("singular U-collocation matrix while building T")
            })?;
            for a in 0..n {
                t_poles[(a * m + b) * 3 + coord] = sol[a];
            }
        }
    }
    let s_t = TensorSurface {
        u_deg: u_interp_deg as i32,
        v_deg: v_interp_deg as i32,
        nb_u: n,
        nb_v: m,
        poles: t_poles,
        u_knots: u_interp_knots,
        u_mults: u_interp_mults,
        v_knots: v_interp_knots,
        v_mults: v_interp_mults,
    };

    // 6. Unify S_u, S_v, and T into a single compatible (U, V) B-spline space.
    let [su_uni, sv_uni, st_uni] = unify_surfaces([s_u, s_v, s_t])?;

    // 7. Compute S_gordon = S_u + S_v - T by exact pole arithmetic.
    debug_assert_eq!(su_uni.poles.len(), sv_uni.poles.len());
    debug_assert_eq!(su_uni.poles.len(), st_uni.poles.len());
    let gordon_poles: Vec<f64> = su_uni
        .poles
        .iter()
        .zip(sv_uni.poles.iter())
        .zip(st_uni.poles.iter())
        .map(|((&pu, &pv), &pt)| pu + pv - pt)
        .collect();

    let occt_surface = shape_clean_gordon::make_bspline_surface(
        su_uni.u_deg,
        su_uni.v_deg,
        &gordon_poles,
        &[],
        &su_uni.u_knots,
        &su_uni.v_knots,
        &su_uni.u_mults,
        &su_uni.v_mults,
        false,
        false,
    )
    .map_err(B123dError::occt)?;

    let u_min = *su_uni
        .u_knots
        .first()
        .ok_or_else(|| B123dError::invalid_geometry("Gordon surface has empty U knot vector"))?;
    let u_max = *su_uni
        .u_knots
        .last()
        .ok_or_else(|| B123dError::invalid_geometry("Gordon surface has empty U knot vector"))?;
    let v_min = *su_uni
        .v_knots
        .first()
        .ok_or_else(|| B123dError::invalid_geometry("Gordon surface has empty V knot vector"))?;
    let v_max = *su_uni
        .v_knots
        .last()
        .ok_or_else(|| B123dError::invalid_geometry("Gordon surface has empty V knot vector"))?;

    let raw_face = brep_builder::make_face_from_surface(
        &occt_surface,
        u_min,
        u_max,
        v_min,
        v_max,
        FACE_CONFUSION_TOL,
    )
    .map_err(B123dError::occt)?;

    Face::from_raw_checked(raw_face)
}

// ---------------------------------------------------------------------------
// Internal data structures
// ---------------------------------------------------------------------------

/// Non-rational tensor-product B-spline surface in row-major `(u, v)` pole order.
#[derive(Clone, Debug)]
struct TensorSurface {
    u_deg: i32,
    v_deg: i32,
    nb_u: usize,
    nb_v: usize,
    poles: Vec<f64>,
    u_knots: Vec<f64>,
    u_mults: Vec<i32>,
    v_knots: Vec<f64>,
    v_mults: Vec<i32>,
}

/// Ordered and consistently oriented curve network with pairwise intersection parameters.
struct OrderedNetwork {
    u_curves: Vec<UniquePtr<OcctGeomCurve>>,
    v_curves: Vec<UniquePtr<OcctGeomCurve>>,
    /// `u_params[k][l]` = parameter on `u_curves[k]` where it intersects `v_curves[l]`.
    u_params: Vec<Vec<f64>>,
    /// `v_params[k][l]` = parameter on `v_curves[l]` where it intersects `u_curves[k]`.
    v_params: Vec<Vec<f64>>,
}

// ---------------------------------------------------------------------------
// Stage 1: Edge -> clamped non-rational Geom_BSplineCurve
// ---------------------------------------------------------------------------

fn edge_to_non_rational_bspline(edge: &Edge, approx_tol: f64) -> Result<UniquePtr<OcctGeomCurve>> {
    let raw_edge = edge.try_as_occt()?;
    let geom_curve = geom::edge_geom_curve(raw_edge).map_err(B123dError::occt)?;
    let [u_first, u_last] = geom::edge_curve_bounds(raw_edge).map_err(B123dError::occt)?;
    if !u_first.is_finite() || !u_last.is_finite() || u_last <= u_first {
        return Err(B123dError::invalid_geometry(format!(
            "edge has invalid parameter bounds [{u_first}, {u_last}]"
        )));
    }

    let curve_type = geom::edge_curve_type(raw_edge)
        .ok()
        .and_then(GeomType::from_occt_curve_int)
        .unwrap_or(GeomType::Other);

    let mut bspl = match curve_type {
        GeomType::Line => {
            let p0 = geom::geom_curve_value(&geom_curve, u_first).map_err(B123dError::occt)?;
            let p1 = geom::geom_curve_value(&geom_curve, u_last).map_err(B123dError::occt)?;
            let poles = [p0[0], p0[1], p0[2], p1[0], p1[1], p1[2]];
            shape_clean_gordon::make_bspline_curve(
                1,
                &poles,
                &[],
                &[u_first, u_last],
                &[2, 2],
                false,
            )
            .map_err(B123dError::occt)?
        }
        GeomType::BSpline | GeomType::Bezier => {
            let converted =
                shape_clean_gordon::curve_to_bspline(&geom_curve).map_err(B123dError::occt)?;
            let info =
                shape_clean_gordon::bspline_curve_info(&converted).map_err(B123dError::occt)?;
            let k0 = *info.knots.first().unwrap_or(&u_first);
            let k1 = *info.knots.last().unwrap_or(&u_last);
            let span = (k1 - k0).abs().max(1.0);
            if info.periodic {
                approximate_geom_curve_on_interval(&geom_curve, u_first, u_last, approx_tol)?
            } else if (u_first - k0).abs() <= 1e-11 * span && (u_last - k1).abs() <= 1e-11 * span {
                converted
            } else {
                trim_bspline_curve(converted, u_first, u_last)?
            }
        }
        _ => {
            let c_first = geom::geom_curve_first_param(&geom_curve).unwrap_or(f64::NEG_INFINITY);
            let c_last = geom::geom_curve_last_param(&geom_curve).unwrap_or(f64::INFINITY);
            let is_periodic = geom::geom_curve_is_periodic(&geom_curve).unwrap_or(false);
            let span = (u_last - u_first).abs().max(1.0);
            if !is_periodic
                && c_first.is_finite()
                && c_last.is_finite()
                && (u_first - c_first).abs() <= 1e-11 * span
                && (u_last - c_last).abs() <= 1e-11 * span
            {
                match shape_clean_gordon::curve_to_bspline(&geom_curve) {
                    Ok(c) => c,
                    Err(_) => approximate_geom_curve_on_interval(
                        &geom_curve,
                        u_first,
                        u_last,
                        approx_tol,
                    )?,
                }
            } else {
                approximate_geom_curve_on_interval(&geom_curve, u_first, u_last, approx_tol)?
            }
        }
    };

    if edge.shape_orientation() == ShapeOrientation::Reversed {
        bspl = shape_clean_gordon::bspline_curve_reverse(&bspl).map_err(B123dError::occt)?;
    }

    // Ensure non-rational polynomial B-spline so Gordon surface pole addition/subtraction is exact.
    let info = shape_clean_gordon::bspline_curve_info(&bspl).map_err(B123dError::occt)?;
    if info.rational || info.periodic {
        let k0 = *info
            .knots
            .first()
            .ok_or_else(|| B123dError::invalid_geometry("B-spline curve has empty knot vector"))?;
        let k1 = *info
            .knots
            .last()
            .ok_or_else(|| B123dError::invalid_geometry("B-spline curve has empty knot vector"))?;
        bspl = approximate_geom_curve_on_interval(&bspl, k0, k1, approx_tol)?;
    }

    Ok(bspl)
}

/// Exactly trims a clamped non-periodic `Geom_BSplineCurve` onto `[u_start, u_end]`
/// by inserting knots of multiplicity `degree` at the cut parameters and slicing poles.
fn trim_bspline_curve(
    mut curve: UniquePtr<OcctGeomCurve>,
    u_start: f64,
    u_end: f64,
) -> Result<UniquePtr<OcctGeomCurve>> {
    let info0 = shape_clean_gordon::bspline_curve_info(&curve).map_err(B123dError::occt)?;
    let deg = info0.degree;
    let k0 = *info0
        .knots
        .first()
        .ok_or_else(|| B123dError::invalid_geometry("cannot trim B-spline with empty knots"))?;
    let k1 = *info0
        .knots
        .last()
        .ok_or_else(|| B123dError::invalid_geometry("cannot trim B-spline with empty knots"))?;
    let tol = ((k1 - k0).abs().max(1.0)) * 1e-9;

    if u_start < k0 - tol || u_end > k1 + tol || u_end <= u_start + tol {
        return Err(B123dError::invalid_geometry(format!(
            "trim interval [{u_start}, {u_end}] outside curve domain [{k0}, {k1}]"
        )));
    }

    let u_a = u_start.clamp(k0, k1);
    let u_b = u_end.clamp(k0, k1);

    if (u_a - k0).abs() > tol {
        let cur_mult = knot_multiplicity(&info0.knots, &info0.mults, u_a, tol);
        if cur_mult < deg {
            curve = shape_clean_gordon::bspline_curve_insert_knot(&curve, u_a, deg - cur_mult, tol)
                .map_err(B123dError::occt)?;
        }
    }

    let info1 = shape_clean_gordon::bspline_curve_info(&curve).map_err(B123dError::occt)?;
    if (k1 - u_b).abs() > tol {
        let cur_mult = knot_multiplicity(&info1.knots, &info1.mults, u_b, tol);
        if cur_mult < deg {
            curve = shape_clean_gordon::bspline_curve_insert_knot(&curve, u_b, deg - cur_mult, tol)
                .map_err(B123dError::occt)?;
        }
    }

    let info = shape_clean_gordon::bspline_curve_info(&curve).map_err(B123dError::occt)?;
    let idx_a = find_knot_index(&info.knots, u_a, tol).ok_or_else(|| {
        B123dError::invalid_geometry("failed to locate start knot after knot insertion")
    })?;
    let idx_b = find_knot_index(&info.knots, u_b, tol).ok_or_else(|| {
        B123dError::invalid_geometry("failed to locate end knot after knot insertion")
    })?;
    if idx_b <= idx_a {
        return Err(B123dError::invalid_geometry(
            "degenerate trim interval after knot insertion",
        ));
    }

    let mult_prefix: i32 = info.mults[..=idx_a].iter().sum();
    let pole_start = usize::try_from(mult_prefix - (deg + 1))
        .map_err(|_| B123dError::invalid_geometry("trimmed B-spline start pole index underflow"))?;

    let new_knots: Vec<f64> = info.knots[idx_a..=idx_b].to_vec();
    let mut new_mults: Vec<i32> = info.mults[idx_a..=idx_b].to_vec();
    new_mults[0] = deg + 1;
    if let Some(last) = new_mults.last_mut() {
        *last = deg + 1;
    }

    let mult_sum: i32 = new_mults.iter().sum();
    let sub_nb_poles = (mult_sum - deg - 1) as usize;
    let total_poles = info.poles.len() / 3;
    if pole_start + sub_nb_poles > total_poles {
        return Err(B123dError::invalid_geometry(
            "trimmed B-spline pole slice out of bounds",
        ));
    }

    let sub_poles = &info.poles[pole_start * 3..(pole_start + sub_nb_poles) * 3];
    let sub_weights: &[f64] = if info.rational {
        &info.weights[pole_start..pole_start + sub_nb_poles]
    } else {
        &[]
    };

    shape_clean_gordon::make_bspline_curve(
        deg,
        sub_poles,
        sub_weights,
        &new_knots,
        &new_mults,
        false,
    )
    .map_err(B123dError::occt)
}

/// Approximates any `OcctGeomCurve` on `[u_first, u_last]` as a clamped non-rational cubic
/// B-spline curve that interpolates endpoints exactly and stays within `tol` everywhere.
fn approximate_geom_curve_on_interval(
    curve: &OcctGeomCurve,
    u_first: f64,
    u_last: f64,
    tol: f64,
) -> Result<UniquePtr<OcctGeomCurve>> {
    let mut n_samples = 17usize;
    let max_samples = 257usize;

    loop {
        let mut params = Vec::with_capacity(n_samples);
        let mut pts = Vec::with_capacity(n_samples);
        for i in 0..n_samples {
            let t = u_first + (u_last - u_first) * (i as f64 / (n_samples - 1) as f64);
            params.push(t);
            pts.push(geom::geom_curve_value(curve, t).map_err(B123dError::occt)?);
        }

        let candidate = interpolate_points_to_bspline(&params, &pts)?;
        let info = shape_clean_gordon::bspline_curve_info(&candidate).map_err(B123dError::occt)?;

        // Check midpoint errors across every sample interval.
        let mut max_err = 0.0_f64;
        for i in 0..n_samples - 1 {
            let tm = 0.5 * (params[i] + params[i + 1]);
            let p_exact = geom::geom_curve_value(curve, tm).map_err(B123dError::occt)?;
            let p_approx = eval_bspline_curve_data(&info, tm);
            max_err = max_err.max(dist3(p_exact, p_approx));
        }

        if max_err <= tol || n_samples >= max_samples {
            return Ok(candidate);
        }
        n_samples = (n_samples * 2 - 1).min(max_samples);
    }
}

/// Global cubic (or lower when `params.len() < 4`) B-spline interpolation through `(params[i], pts[i])`.
fn interpolate_points_to_bspline(
    params: &[f64],
    pts: &[[f64; 3]],
) -> Result<UniquePtr<OcctGeomCurve>> {
    let n = params.len();
    if n < 2 || n != pts.len() {
        return Err(B123dError::invalid_geometry(
            "B-spline interpolation requires at least 2 matching parameters and points",
        ));
    }

    let deg = MAX_INTERP_DEGREE.min(n - 1);
    let (knots, mults) = averaging_knot_vector(params, deg)?;
    let mat = collocation_matrix(params, deg, &knots, &mults);
    let lu = mat.lu();

    let mut poles = vec![0.0; 3 * n];
    for coord in 0..3 {
        let rhs = DVector::from_fn(n, |i, _| pts[i][coord]);
        let sol = lu.solve(&rhs).ok_or_else(|| {
            B123dError::invalid_geometry("singular collocation matrix in curve interpolation")
        })?;
        for i in 0..n {
            poles[i * 3 + coord] = sol[i];
        }
    }

    shape_clean_gordon::make_bspline_curve(deg as i32, &poles, &[], &knots, &mults, false)
        .map_err(B123dError::occt)
}

// ---------------------------------------------------------------------------
// Stage 2: Curve-curve intersection finding, sorting, and consistent orientation
// ---------------------------------------------------------------------------

fn order_and_orient_network(
    mut u_curves: Vec<UniquePtr<OcctGeomCurve>>,
    mut v_curves: Vec<UniquePtr<OcctGeomCurve>>,
    tolerance: f64,
) -> Result<OrderedNetwork> {
    let m = u_curves.len();
    let n = v_curves.len();

    let u_infos: Vec<BSplineCurveData> = u_curves
        .iter()
        .map(|c| shape_clean_gordon::bspline_curve_info(c).map_err(B123dError::occt))
        .collect::<Result<_>>()?;
    let v_infos: Vec<BSplineCurveData> = v_curves
        .iter()
        .map(|c| shape_clean_gordon::bspline_curve_info(c).map_err(B123dError::occt))
        .collect::<Result<_>>()?;

    let mut raw_u = vec![vec![0.0; n]; m];
    let mut raw_v = vec![vec![0.0; n]; m];

    for k in 0..m {
        for l in 0..n {
            let (u_star, v_star, dist) = find_curve_intersection(&u_infos[k], &v_infos[l])?;
            if dist > tolerance {
                return Err(B123dError::invalid_geometry(format!(
                    "U-curve {k} and V-curve {l} do not intersect within tolerance \
                     (min distance = {dist:.6e}, tolerance = {tolerance:.6e})"
                )));
            }
            raw_u[k][l] = u_star;
            raw_v[k][l] = v_star;
        }
    }

    // Step 2a: Sort V-curves by ascending intersection parameter along u_curves[0].
    let mut v_order: Vec<usize> = (0..n).collect();
    v_order.sort_by(|&a, &b| raw_u[0][a].total_cmp(&raw_u[0][b]));
    validate_strictly_increasing(
        &v_order.iter().map(|&l| raw_u[0][l]).collect::<Vec<_>>(),
        "V-curve intersections along U-curve 0",
    )?;

    // Step 2b: Check orientation of each U-curve against ordered V-curves; reverse if decreasing.
    let mut u_reversed = vec![false; m];
    for k in 1..m {
        let seq: Vec<f64> = v_order.iter().map(|&l| raw_u[k][l]).collect();
        match monotonicity_direction(&seq) {
            Some(true) => {}
            Some(false) => {
                u_reversed[k] = true;
            }
            None => {
                return Err(B123dError::invalid_geometry(format!(
                    "U-curve {k} intersects V-curves in a non-monotone order (tangled network)"
                )));
            }
        }
    }

    // Step 2c: Sort U-curves by ascending intersection parameter along the first ordered V-curve.
    let v_ref = v_order[0];
    let mut u_order: Vec<usize> = (0..m).collect();
    u_order.sort_by(|&a, &b| raw_v[a][v_ref].total_cmp(&raw_v[b][v_ref]));
    validate_strictly_increasing(
        &u_order.iter().map(|&k| raw_v[k][v_ref]).collect::<Vec<_>>(),
        "U-curve intersections along reference V-curve",
    )?;

    // Step 2d: Check orientation of each V-curve against ordered U-curves; reverse if decreasing.
    let mut v_reversed = vec![false; n];
    for &l in &v_order[1..] {
        let seq: Vec<f64> = u_order.iter().map(|&k| raw_v[k][l]).collect();
        match monotonicity_direction(&seq) {
            Some(true) => {}
            Some(false) => {
                v_reversed[l] = true;
            }
            None => {
                return Err(B123dError::invalid_geometry(format!(
                    "V-curve {l} intersects U-curves in a non-monotone order (tangled network)"
                )));
            }
        }
    }

    // Apply reversals in place and map parameters via OCCT's reversal rule u -> u_first + u_last - u.
    for k in 0..m {
        if u_reversed[k] {
            let k0 = *u_infos[k].knots.first().unwrap();
            let k1 = *u_infos[k].knots.last().unwrap();
            u_curves[k] = shape_clean_gordon::bspline_curve_reverse(&u_curves[k])
                .map_err(B123dError::occt)?;
            for l in 0..n {
                raw_u[k][l] = k0 + k1 - raw_u[k][l];
            }
        }
    }
    for l in 0..n {
        if v_reversed[l] {
            let k0 = *v_infos[l].knots.first().unwrap();
            let k1 = *v_infos[l].knots.last().unwrap();
            v_curves[l] = shape_clean_gordon::bspline_curve_reverse(&v_curves[l])
                .map_err(B123dError::occt)?;
            for k in 0..m {
                raw_v[k][l] = k0 + k1 - raw_v[k][l];
            }
        }
    }

    // Reorder curves and parameter matrices into final (k, l) grid indexing.
    let mut u_slots: Vec<Option<UniquePtr<OcctGeomCurve>>> =
        u_curves.into_iter().map(Some).collect();
    let mut v_slots: Vec<Option<UniquePtr<OcctGeomCurve>>> =
        v_curves.into_iter().map(Some).collect();

    let ordered_u: Vec<UniquePtr<OcctGeomCurve>> = u_order
        .iter()
        .map(|&orig_k| u_slots[orig_k].take().expect("unique permutation index"))
        .collect();
    let ordered_v: Vec<UniquePtr<OcctGeomCurve>> = v_order
        .iter()
        .map(|&orig_l| v_slots[orig_l].take().expect("unique permutation index"))
        .collect();

    let mut u_params = vec![vec![0.0; n]; m];
    let mut v_params = vec![vec![0.0; n]; m];
    for (k, &orig_k) in u_order.iter().enumerate() {
        for (l, &orig_l) in v_order.iter().enumerate() {
            u_params[k][l] = raw_u[orig_k][orig_l];
            v_params[k][l] = raw_v[orig_k][orig_l];
        }
    }

    // Verify that both ends of every U-curve lie on the outer V-curves, and vice versa.
    for (k, curve) in ordered_u.iter().enumerate() {
        let info = shape_clean_gordon::bspline_curve_info(curve).map_err(B123dError::occt)?;
        let u0 = *info.knots.first().unwrap();
        let u1 = *info.knots.last().unwrap();
        let p_start =
            shape_clean_gordon::bspline_curve_eval(curve, u0).map_err(B123dError::occt)?;
        let p_int_start = shape_clean_gordon::bspline_curve_eval(curve, u_params[k][0])
            .map_err(B123dError::occt)?;
        if dist3(p_start, p_int_start) > tolerance {
            return Err(B123dError::invalid_geometry(format!(
                "start of U-curve {k} does not lie on boundary V-curve (gap = {:.3e})",
                dist3(p_start, p_int_start)
            )));
        }
        let p_end = shape_clean_gordon::bspline_curve_eval(curve, u1).map_err(B123dError::occt)?;
        let p_int_end = shape_clean_gordon::bspline_curve_eval(curve, u_params[k][n - 1])
            .map_err(B123dError::occt)?;
        if dist3(p_end, p_int_end) > tolerance {
            return Err(B123dError::invalid_geometry(format!(
                "end of U-curve {k} does not lie on boundary V-curve (gap = {:.3e})",
                dist3(p_end, p_int_end)
            )));
        }
    }

    for (l, curve) in ordered_v.iter().enumerate() {
        let info = shape_clean_gordon::bspline_curve_info(curve).map_err(B123dError::occt)?;
        let v0 = *info.knots.first().unwrap();
        let v1 = *info.knots.last().unwrap();
        let p_start =
            shape_clean_gordon::bspline_curve_eval(curve, v0).map_err(B123dError::occt)?;
        let p_int_start = shape_clean_gordon::bspline_curve_eval(curve, v_params[0][l])
            .map_err(B123dError::occt)?;
        if dist3(p_start, p_int_start) > tolerance {
            return Err(B123dError::invalid_geometry(format!(
                "start of V-curve {l} does not lie on boundary U-curve (gap = {:.3e})",
                dist3(p_start, p_int_start)
            )));
        }
        let p_end = shape_clean_gordon::bspline_curve_eval(curve, v1).map_err(B123dError::occt)?;
        let p_int_end = shape_clean_gordon::bspline_curve_eval(curve, v_params[m - 1][l])
            .map_err(B123dError::occt)?;
        if dist3(p_end, p_int_end) > tolerance {
            return Err(B123dError::invalid_geometry(format!(
                "end of V-curve {l} does not lie on boundary U-curve (gap = {:.3e})",
                dist3(p_end, p_int_end)
            )));
        }
    }

    Ok(OrderedNetwork {
        u_curves: ordered_u,
        v_curves: ordered_v,
        u_params,
        v_params,
    })
}

/// Finds the closest point pair `(u_star, v_star, distance)` between two 3D B-spline curves
/// using multi-start coarse grid sampling followed by bounded Levenberg-Marquardt refinement.
fn find_curve_intersection(
    c1: &BSplineCurveData,
    c2: &BSplineCurveData,
) -> Result<(f64, f64, f64)> {
    let u0 = *c1
        .knots
        .first()
        .ok_or_else(|| B123dError::invalid_geometry("curve 1 has empty knot vector"))?;
    let u1 = *c1
        .knots
        .last()
        .ok_or_else(|| B123dError::invalid_geometry("curve 1 has empty knot vector"))?;
    let v0 = *c2
        .knots
        .first()
        .ok_or_else(|| B123dError::invalid_geometry("curve 2 has empty knot vector"))?;
    let v1 = *c2
        .knots
        .last()
        .ok_or_else(|| B123dError::invalid_geometry("curve 2 has empty knot vector"))?;

    let nu = (c1.knots.len().saturating_sub(1) * 8 + 1).clamp(33, 129);
    let nv = (c2.knots.len().saturating_sub(1) * 8 + 1).clamp(33, 129);

    let us: Vec<f64> = (0..nu)
        .map(|i| u0 + (u1 - u0) * (i as f64 / (nu - 1) as f64))
        .collect();
    let vs: Vec<f64> = (0..nv)
        .map(|j| v0 + (v1 - v0) * (j as f64 / (nv - 1) as f64))
        .collect();

    let pts1: Vec<[f64; 3]> = us.iter().map(|&u| eval_bspline_curve_data(c1, u)).collect();
    let pts2: Vec<[f64; 3]> = vs.iter().map(|&v| eval_bspline_curve_data(c2, v)).collect();

    // Collect top coarse seeds + the 4 endpoint pairs.
    let mut seeds: Vec<(f64, f64, f64)> = Vec::with_capacity(12);
    for (i, &p1) in pts1.iter().enumerate() {
        for (j, &p2) in pts2.iter().enumerate() {
            let d2 = dist_sq3(p1, p2);
            if seeds.len() < 6 || d2 < seeds.last().unwrap().2 {
                seeds.push((us[i], vs[j], d2));
                seeds.sort_by(|a, b| a.2.total_cmp(&b.2));
                if seeds.len() > 6 {
                    seeds.pop();
                }
            }
        }
    }
    for &u in &[u0, u1] {
        for &v in &[v0, v1] {
            let d2 = dist_sq3(
                eval_bspline_curve_data(c1, u),
                eval_bspline_curve_data(c2, v),
            );
            seeds.push((u, v, d2));
        }
    }

    let mut best_u = seeds[0].0;
    let mut best_v = seeds[0].1;
    let mut best_d2 = f64::INFINITY;

    for (su, sv, _) in seeds {
        let (ru, rv, rd2) = refine_intersection_lm(c1, c2, su, sv, u0, u1, v0, v1);
        if rd2 < best_d2 {
            best_d2 = rd2;
            best_u = ru;
            best_v = rv;
        }
        if best_d2 <= 1e-26 {
            break;
        }
    }

    Ok((best_u, best_v, best_d2.sqrt()))
}

/// Bounded Levenberg-Marquardt minimization of `||C1(u) - C2(v)||^2`.
#[allow(clippy::too_many_arguments)]
fn refine_intersection_lm(
    c1: &BSplineCurveData,
    c2: &BSplineCurveData,
    mut u: f64,
    mut v: f64,
    u0: f64,
    u1: f64,
    v0: f64,
    v1: f64,
) -> (f64, f64, f64) {
    let mut lambda = 1e-8_f64;
    let mut d2 = dist_sq3(
        eval_bspline_curve_data(c1, u),
        eval_bspline_curve_data(c2, v),
    );

    for _ in 0..40 {
        if d2 <= 1e-28 {
            break;
        }
        let (p1, t1) = eval_bspline_curve_d1(c1, u);
        let (p2, t2) = eval_bspline_curve_d1(c2, v);
        let r = [p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2]];

        // Gauss-Newton normal equations: (J^T J + lambda I) [du, dv]^T = -J^T r
        // where J = [t1, -t2].
        let a11 = dot3(t1, t1);
        let a12 = -dot3(t1, t2);
        let a22 = dot3(t2, t2);
        let g1 = dot3(r, t1);
        let g2 = -dot3(r, t2);

        let scale = (a11 + a22).max(1e-12);
        let mut accepted = false;
        for _ in 0..10 {
            let m11 = a11 + lambda * scale;
            let m22 = a22 + lambda * scale;
            let det = m11 * m22 - a12 * a12;
            if det.abs() <= 1e-30 {
                lambda *= 10.0;
                continue;
            }
            let du = (-g1 * m22 + g2 * a12) / det;
            let dv = (-m11 * g2 + a12 * g1) / det;

            let cand_u = (u + du).clamp(u0, u1);
            let cand_v = (v + dv).clamp(v0, v1);
            let cand_d2 = dist_sq3(
                eval_bspline_curve_data(c1, cand_u),
                eval_bspline_curve_data(c2, cand_v),
            );

            if cand_d2 < d2 {
                let step = (cand_u - u).hypot(cand_v - v);
                u = cand_u;
                v = cand_v;
                d2 = cand_d2;
                lambda = (lambda * 0.25).max(1e-14);
                accepted = true;
                if step < 1e-14 * ((u1 - u0) + (v1 - v0)) {
                    return (u, v, d2);
                }
                break;
            }
            lambda *= 10.0;
        }
        if !accepted {
            break;
        }
    }

    (u, v, d2)
}

fn validate_strictly_increasing(values: &[f64], label: &str) -> Result<()> {
    for w in values.windows(2) {
        if w[1] <= w[0] + 1e-12 {
            return Err(B123dError::invalid_geometry(format!(
                "{label} are not strictly separated ({:.6e} >= {:.6e})",
                w[0], w[1]
            )));
        }
    }
    Ok(())
}

/// Returns `Some(true)` if strictly increasing, `Some(false)` if strictly decreasing,
/// or `None` if non-monotone or containing duplicate values.
fn monotonicity_direction(values: &[f64]) -> Option<bool> {
    if values.len() < 2 {
        return Some(true);
    }
    let inc = values.windows(2).all(|w| w[1] > w[0] + 1e-12);
    if inc {
        return Some(true);
    }
    let dec = values.windows(2).all(|w| w[1] < w[0] - 1e-12);
    if dec {
        return Some(false);
    }
    None
}

// ---------------------------------------------------------------------------
// Stage 3: Linear + smooth monotone PCHIP reparametrization to common grid
// ---------------------------------------------------------------------------

fn reparametrize_network_to_common_grid(
    network: &mut OrderedNetwork,
    approx_tol: f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let m = network.u_curves.len();
    let n = network.v_curves.len();

    // Linearly reparametrize all U-curves to [0, 1] via OCCT's BSplCLib::Reparametrize.
    for k in 0..m {
        let mut info = shape_clean_gordon::bspline_curve_info(&network.u_curves[k])
            .map_err(B123dError::occt)?;
        let a = *info.knots.first().unwrap();
        let b = *info.knots.last().unwrap();
        let span = b - a;
        if span <= 0.0 {
            return Err(B123dError::invalid_geometry(format!(
                "U-curve {k} has degenerate parameter domain"
            )));
        }
        shape_clean_gordon::bspline_curve_reparametrize(&mut info.knots, 0.0, 1.0);
        network.u_curves[k] = shape_clean_gordon::make_bspline_curve(
            info.degree,
            &info.poles,
            &[],
            &info.knots,
            &info.mults,
            false,
        )
        .map_err(B123dError::occt)?;

        for l in 0..n {
            network.u_params[k][l] = ((network.u_params[k][l] - a) / span).clamp(0.0, 1.0);
        }
        network.u_params[k][0] = 0.0;
        network.u_params[k][n - 1] = 1.0;
    }

    // Linearly reparametrize all V-curves to [0, 1].
    for l in 0..n {
        let mut info = shape_clean_gordon::bspline_curve_info(&network.v_curves[l])
            .map_err(B123dError::occt)?;
        let a = *info.knots.first().unwrap();
        let b = *info.knots.last().unwrap();
        let span = b - a;
        if span <= 0.0 {
            return Err(B123dError::invalid_geometry(format!(
                "V-curve {l} has degenerate parameter domain"
            )));
        }
        shape_clean_gordon::bspline_curve_reparametrize(&mut info.knots, 0.0, 1.0);
        network.v_curves[l] = shape_clean_gordon::make_bspline_curve(
            info.degree,
            &info.poles,
            &[],
            &info.knots,
            &info.mults,
            false,
        )
        .map_err(B123dError::occt)?;

        for k in 0..m {
            network.v_params[k][l] = ((network.v_params[k][l] - a) / span).clamp(0.0, 1.0);
        }
        network.v_params[0][l] = 0.0;
        network.v_params[m - 1][l] = 1.0;
    }

    // Compute averaged common intersection parameters u_bar[l] and v_bar[k].
    let mut u_bar = vec![0.0; n];
    for l in 0..n {
        u_bar[l] = (0..m).map(|k| network.u_params[k][l]).sum::<f64>() / (m as f64);
    }
    u_bar[0] = 0.0;
    u_bar[n - 1] = 1.0;
    validate_strictly_increasing(&u_bar, "averaged U grid parameters")?;

    let mut v_bar = vec![0.0; m];
    for k in 0..m {
        v_bar[k] = (0..n).map(|l| network.v_params[k][l]).sum::<f64>() / (n as f64);
    }
    v_bar[0] = 0.0;
    v_bar[m - 1] = 1.0;
    validate_strictly_increasing(&v_bar, "averaged V grid parameters")?;

    // Apply monotone PCHIP reparametrization only to curves whose interior intersection
    // parameters deviate from the common grid.
    for k in 0..m {
        let max_dev = (0..n)
            .map(|l| (network.u_params[k][l] - u_bar[l]).abs())
            .fold(0.0_f64, f64::max);
        if max_dev > PARAM_MATCH_TOL {
            let info = shape_clean_gordon::bspline_curve_info(&network.u_curves[k])
                .map_err(B123dError::occt)?;
            network.u_curves[k] =
                reparametrize_curve_pchip(&info, &u_bar, &network.u_params[k], approx_tol)?;
        }
    }

    for l in 0..n {
        let cur_v: Vec<f64> = (0..m).map(|k| network.v_params[k][l]).collect();
        let max_dev = (0..m)
            .map(|k| (cur_v[k] - v_bar[k]).abs())
            .fold(0.0_f64, f64::max);
        if max_dev > PARAM_MATCH_TOL {
            let info = shape_clean_gordon::bspline_curve_info(&network.v_curves[l])
                .map_err(B123dError::occt)?;
            network.v_curves[l] = reparametrize_curve_pchip(&info, &v_bar, &cur_v, approx_tol)?;
        }
    }

    Ok((u_bar, v_bar))
}

/// Composes `C(phi(t))` where `phi` is a strictly increasing $C^1$ Fritsch-Carlson PCHIP
/// map satisfying `phi(target_params[i]) = source_params[i]`, interpolating `C(phi(t))` as
/// a non-rational cubic B-spline exact at every `target_params[i]` and within `tol` everywhere.
fn reparametrize_curve_pchip(
    curve: &BSplineCurveData,
    target_params: &[f64],
    source_params: &[f64],
    tol: f64,
) -> Result<UniquePtr<OcctGeomCurve>> {
    let pchip = MonotonePchip::new(target_params, source_params)?;
    let n_spans = target_params.len() - 1;
    let mut sub_per_span = 12usize;
    let max_sub = 64usize;

    loop {
        let mut ts = Vec::with_capacity(n_spans * sub_per_span + 1);
        for span in 0..n_spans {
            let t0 = target_params[span];
            let t1 = target_params[span + 1];
            for s in 0..sub_per_span {
                ts.push(t0 + (t1 - t0) * (s as f64 / sub_per_span as f64));
            }
        }
        ts.push(*target_params.last().unwrap());

        let pts: Vec<[f64; 3]> = ts
            .iter()
            .map(|&t| eval_bspline_curve_data(curve, pchip.eval(t)))
            .collect();

        let candidate = interpolate_points_to_bspline(&ts, &pts)?;
        let cand_info =
            shape_clean_gordon::bspline_curve_info(&candidate).map_err(B123dError::occt)?;

        let mut max_err = 0.0_f64;
        for w in ts.windows(2) {
            let tm = 0.5 * (w[0] + w[1]);
            let p_exact = eval_bspline_curve_data(curve, pchip.eval(tm));
            let p_approx = eval_bspline_curve_data(&cand_info, tm);
            max_err = max_err.max(dist3(p_exact, p_approx));
        }

        if max_err <= tol || sub_per_span >= max_sub {
            return Ok(candidate);
        }
        sub_per_span = (sub_per_span * 2).min(max_sub);
    }
}

/// Strictly monotone $C^1$ piecewise cubic Hermite interpolant (Fritsch & Carlson 1980).
struct MonotonePchip {
    xs: Vec<f64>,
    ys: Vec<f64>,
    slopes: Vec<f64>,
}

impl MonotonePchip {
    fn new(xs: &[f64], ys: &[f64]) -> Result<Self> {
        let n = xs.len();
        if n < 2 || n != ys.len() {
            return Err(B123dError::invalid_geometry(
                "PCHIP requires at least 2 matching knot pairs",
            ));
        }
        let mut h = Vec::with_capacity(n - 1);
        let mut delta = Vec::with_capacity(n - 1);
        for i in 0..n - 1 {
            let hi = xs[i + 1] - xs[i];
            let dy = ys[i + 1] - ys[i];
            if hi <= 0.0 || dy <= 0.0 {
                return Err(B123dError::invalid_geometry(
                    "PCHIP requires strictly increasing parameter sequences",
                ));
            }
            h.push(hi);
            delta.push(dy / hi);
        }

        let mut slopes = vec![0.0; n];
        if n == 2 {
            slopes[0] = delta[0];
            slopes[1] = delta[0];
        } else {
            for i in 1..n - 1 {
                let w1 = 2.0 * h[i] + h[i - 1];
                let w2 = h[i] + 2.0 * h[i - 1];
                slopes[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i]);
            }

            let d0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1]);
            slopes[0] = d0.clamp(0.1 * delta[0], 3.0 * delta[0]);

            let k = n - 2;
            let dn = ((2.0 * h[k] + h[k - 1]) * delta[k] - h[k] * delta[k - 1]) / (h[k] + h[k - 1]);
            slopes[n - 1] = dn.clamp(0.1 * delta[k], 3.0 * delta[k]);
        }

        Ok(Self {
            xs: xs.to_vec(),
            ys: ys.to_vec(),
            slopes,
        })
    }

    fn eval(&self, x: f64) -> f64 {
        let n = self.xs.len();
        if x <= self.xs[0] {
            return self.ys[0];
        }
        if x >= self.xs[n - 1] {
            return self.ys[n - 1];
        }
        let mut idx = self.xs.partition_point(|&xi| xi <= x).saturating_sub(1);
        if idx >= n - 1 {
            idx = n - 2;
        }
        let hi = self.xs[idx + 1] - self.xs[idx];
        let s = (x - self.xs[idx]) / hi;
        let s2 = s * s;
        let s3 = s2 * s;
        let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
        let h10 = s3 - 2.0 * s2 + s;
        let h01 = -2.0 * s3 + 3.0 * s2;
        let h11 = s3 - s2;
        h00 * self.ys[idx]
            + h10 * hi * self.slopes[idx]
            + h01 * self.ys[idx + 1]
            + h11 * hi * self.slopes[idx + 1]
    }
}

// ---------------------------------------------------------------------------
// Stage 4: Make a family of B-spline curves compatible
// ---------------------------------------------------------------------------

fn make_curves_compatible(
    mut curves: Vec<UniquePtr<OcctGeomCurve>>,
) -> Result<(Vec<BSplineCurveData>, i32, Vec<f64>, Vec<i32>)> {
    let mut infos: Vec<BSplineCurveData> = curves
        .iter()
        .map(|c| shape_clean_gordon::bspline_curve_info(c).map_err(B123dError::occt))
        .collect::<Result<_>>()?;

    let max_deg = infos.iter().map(|i| i.degree).max().unwrap_or(1);

    // Elevate all curves to common max_deg before taking knot union (degree elevation
    // increases existing interior knot multiplicities to preserve continuity).
    for (curve, info) in curves.iter_mut().zip(infos.iter_mut()) {
        if info.degree < max_deg {
            *curve = shape_clean_gordon::bspline_curve_increase_degree(curve, max_deg)
                .map_err(B123dError::occt)?;
            *info = shape_clean_gordon::bspline_curve_info(curve).map_err(B123dError::occt)?;
        }
    }

    let knot_vecs: Vec<(&[f64], &[i32])> = infos
        .iter()
        .map(|i| (i.knots.as_slice(), i.mults.as_slice()))
        .collect();
    let (common_knots, common_mults, merge_tol) = merge_knot_vectors(&knot_vecs, max_deg)?;

    let expected_poles = nb_poles_from_mults(&common_mults, max_deg)?;
    let mut result = Vec::with_capacity(curves.len());

    for curve in curves {
        let refined =
            refine_curve_to_knot_vector(curve, max_deg, &common_knots, &common_mults, merge_tol)?;
        let info = shape_clean_gordon::bspline_curve_info(&refined).map_err(B123dError::occt)?;
        if info.poles.len() != expected_poles * 3 {
            return Err(B123dError::invalid_geometry(format!(
                "compatible curve pole mismatch: expected {expected_poles}, got {}",
                info.poles.len() / 3
            )));
        }
        result.push(info);
    }

    Ok((result, max_deg, common_knots, common_mults))
}

/// Computes the union of multiple clamped knot vectors sharing the same polynomial `degree`
/// and domain `[0, 1]`, returning `(common_knots, common_mults, merge_tol)`.
fn merge_knot_vectors(
    vectors: &[(&[f64], &[i32])],
    degree: i32,
) -> Result<(Vec<f64>, Vec<i32>, f64)> {
    let mut min_span = f64::INFINITY;
    for &(knots, _) in vectors {
        for w in knots.windows(2) {
            let d = w[1] - w[0];
            if d > 0.0 && d < min_span {
                min_span = d;
            }
        }
    }
    if !min_span.is_finite() || min_span <= 0.0 {
        return Err(B123dError::invalid_geometry(
            "cannot merge degenerate knot vectors",
        ));
    }
    let merge_tol = (min_span * 0.25).clamp(1e-12, 1e-7);

    let mut pairs: Vec<(f64, i32)> = Vec::new();
    for &(knots, mults) in vectors {
        for (&k, &m) in knots.iter().zip(mults.iter()) {
            let snapped = if k <= merge_tol {
                0.0
            } else if k >= 1.0 - merge_tol {
                1.0
            } else {
                k
            };
            pairs.push((snapped, m));
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut common_knots: Vec<f64> = Vec::new();
    let mut common_mults: Vec<i32> = Vec::new();
    for (u, m) in pairs {
        if let Some((&last_u, last_m)) = common_knots.last().zip(common_mults.last_mut()) {
            if (u - last_u).abs() <= merge_tol {
                *last_m = (*last_m).max(m);
                continue;
            }
        }
        common_knots.push(u);
        common_mults.push(m);
    }

    let len = common_knots.len();
    if len < 2 {
        return Err(B123dError::invalid_geometry(
            "merged knot vector has fewer than 2 distinct knots",
        ));
    }
    common_knots[0] = 0.0;
    common_knots[len - 1] = 1.0;
    common_mults[0] = degree + 1;
    common_mults[len - 1] = degree + 1;
    for m in &mut common_mults[1..len - 1] {
        *m = (*m).clamp(1, degree);
    }

    Ok((common_knots, common_mults, merge_tol))
}

/// Elevates `curve` (if needed), snaps near-duplicate knots to `common_knots`, and inserts
/// all missing knots via OCCT's `bspline_curve_insert_knot` (`Add = true`).
fn refine_curve_to_knot_vector(
    mut curve: UniquePtr<OcctGeomCurve>,
    target_deg: i32,
    common_knots: &[f64],
    common_mults: &[i32],
    merge_tol: f64,
) -> Result<UniquePtr<OcctGeomCurve>> {
    let mut info = shape_clean_gordon::bspline_curve_info(&curve).map_err(B123dError::occt)?;
    if info.degree < target_deg {
        curve = shape_clean_gordon::bspline_curve_increase_degree(&curve, target_deg)
            .map_err(B123dError::occt)?;
        info = shape_clean_gordon::bspline_curve_info(&curve).map_err(B123dError::occt)?;
    }

    // Snap any slightly-shifted knot values to the exact canonical knot values so OCCT
    // never creates microscopic knot spans during subsequent insertion.
    let mut snapped = false;
    for k in &mut info.knots {
        if let Some(idx) = find_knot_index(common_knots, *k, merge_tol) {
            if (*k - common_knots[idx]).abs() > 0.0 {
                *k = common_knots[idx];
                snapped = true;
            }
        }
    }
    if snapped {
        curve = shape_clean_gordon::make_bspline_curve(
            info.degree,
            &info.poles,
            &[],
            &info.knots,
            &info.mults,
            false,
        )
        .map_err(B123dError::occt)?;
        info = shape_clean_gordon::bspline_curve_info(&curve).map_err(B123dError::occt)?;
    }

    let insert_tol = (merge_tol * 0.25).max(1e-12);
    for (&u_target, &target_mult) in common_knots.iter().zip(common_mults.iter()) {
        let cur_mult = knot_multiplicity(&info.knots, &info.mults, u_target, merge_tol * 0.5);
        let to_add = target_mult - cur_mult;
        if to_add > 0 {
            curve =
                shape_clean_gordon::bspline_curve_insert_knot(&curve, u_target, to_add, insert_tol)
                    .map_err(B123dError::occt)?;
            info = shape_clean_gordon::bspline_curve_info(&curve).map_err(B123dError::occt)?;
        }
    }

    Ok(curve)
}

// ---------------------------------------------------------------------------
// Stage 6: Unifying S_u, S_v, and T into a common (U, V) knot space
// ---------------------------------------------------------------------------

fn unify_surfaces(mut surfaces: [TensorSurface; 3]) -> Result<[TensorSurface; 3]> {
    // 6a. Elevate U-degrees to common max U-degree.
    let max_u_deg = surfaces.iter().map(|s| s.u_deg).max().unwrap_or(1);
    for s in &mut surfaces {
        if s.u_deg < max_u_deg {
            *s = elevate_surface_u(s, max_u_deg)?;
        }
    }

    // 6b. Merge U-knot vectors across all three surfaces and refine along U.
    let (u_common, u_mults, u_tol) = {
        let refs: Vec<(&[f64], &[i32])> = surfaces
            .iter()
            .map(|s| (s.u_knots.as_slice(), s.u_mults.as_slice()))
            .collect();
        merge_knot_vectors(&refs, max_u_deg)?
    };
    for s in &mut surfaces {
        *s = refine_surface_u(s, max_u_deg, &u_common, &u_mults, u_tol)?;
    }

    // 6c. Elevate V-degrees to common max V-degree.
    let max_v_deg = surfaces.iter().map(|s| s.v_deg).max().unwrap_or(1);
    for s in &mut surfaces {
        if s.v_deg < max_v_deg {
            *s = elevate_surface_v(s, max_v_deg)?;
        }
    }

    // 6d. Merge V-knot vectors across all three surfaces and refine along V.
    let (v_common, v_mults, v_tol) = {
        let refs: Vec<(&[f64], &[i32])> = surfaces
            .iter()
            .map(|s| (s.v_knots.as_slice(), s.v_mults.as_slice()))
            .collect();
        merge_knot_vectors(&refs, max_v_deg)?
    };
    for s in &mut surfaces {
        *s = refine_surface_v(s, max_v_deg, &v_common, &v_mults, v_tol)?;
    }

    Ok(surfaces)
}

fn elevate_surface_u(surf: &TensorSurface, new_u_deg: i32) -> Result<TensorSurface> {
    let mut new_u_knots = Vec::new();
    let mut new_u_mults = Vec::new();
    let mut new_nb_u = 0usize;
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(surf.nb_v);

    for b in 0..surf.nb_v {
        let mut col_poles = Vec::with_capacity(surf.nb_u * 3);
        for a in 0..surf.nb_u {
            let base = (a * surf.nb_v + b) * 3;
            col_poles.extend_from_slice(&surf.poles[base..base + 3]);
        }
        let c = shape_clean_gordon::make_bspline_curve(
            surf.u_deg,
            &col_poles,
            &[],
            &surf.u_knots,
            &surf.u_mults,
            false,
        )
        .map_err(B123dError::occt)?;
        let elevated = shape_clean_gordon::bspline_curve_increase_degree(&c, new_u_deg)
            .map_err(B123dError::occt)?;
        let info = shape_clean_gordon::bspline_curve_info(&elevated).map_err(B123dError::occt)?;
        if b == 0 {
            new_nb_u = info.poles.len() / 3;
            new_u_knots = info.knots;
            new_u_mults = info.mults;
        }
        cols.push(info.poles);
    }

    let mut poles = vec![0.0; 3 * new_nb_u * surf.nb_v];
    for b in 0..surf.nb_v {
        for a in 0..new_nb_u {
            let dst = (a * surf.nb_v + b) * 3;
            let src = a * 3;
            poles[dst..dst + 3].copy_from_slice(&cols[b][src..src + 3]);
        }
    }

    Ok(TensorSurface {
        u_deg: new_u_deg,
        v_deg: surf.v_deg,
        nb_u: new_nb_u,
        nb_v: surf.nb_v,
        poles,
        u_knots: new_u_knots,
        u_mults: new_u_mults,
        v_knots: surf.v_knots.clone(),
        v_mults: surf.v_mults.clone(),
    })
}

fn refine_surface_u(
    surf: &TensorSurface,
    u_deg: i32,
    u_common: &[f64],
    u_mults: &[i32],
    merge_tol: f64,
) -> Result<TensorSurface> {
    let new_nb_u = nb_poles_from_mults(u_mults, u_deg)?;
    let mut poles = vec![0.0; 3 * new_nb_u * surf.nb_v];

    for b in 0..surf.nb_v {
        let mut col_poles = Vec::with_capacity(surf.nb_u * 3);
        for a in 0..surf.nb_u {
            let base = (a * surf.nb_v + b) * 3;
            col_poles.extend_from_slice(&surf.poles[base..base + 3]);
        }
        let c = shape_clean_gordon::make_bspline_curve(
            surf.u_deg,
            &col_poles,
            &[],
            &surf.u_knots,
            &surf.u_mults,
            false,
        )
        .map_err(B123dError::occt)?;
        let refined = refine_curve_to_knot_vector(c, u_deg, u_common, u_mults, merge_tol)?;
        let info = shape_clean_gordon::bspline_curve_info(&refined).map_err(B123dError::occt)?;
        if info.poles.len() != new_nb_u * 3 {
            return Err(B123dError::invalid_geometry(format!(
                "surface U-refinement pole count mismatch: expected {new_nb_u}, got {}",
                info.poles.len() / 3
            )));
        }
        for a in 0..new_nb_u {
            let dst = (a * surf.nb_v + b) * 3;
            let src = a * 3;
            poles[dst..dst + 3].copy_from_slice(&info.poles[src..src + 3]);
        }
    }

    Ok(TensorSurface {
        u_deg,
        v_deg: surf.v_deg,
        nb_u: new_nb_u,
        nb_v: surf.nb_v,
        poles,
        u_knots: u_common.to_vec(),
        u_mults: u_mults.to_vec(),
        v_knots: surf.v_knots.clone(),
        v_mults: surf.v_mults.clone(),
    })
}

fn elevate_surface_v(surf: &TensorSurface, new_v_deg: i32) -> Result<TensorSurface> {
    let mut new_v_knots = Vec::new();
    let mut new_v_mults = Vec::new();
    let mut new_nb_v = 0usize;
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(surf.nb_u);

    for a in 0..surf.nb_u {
        let row_start = a * surf.nb_v * 3;
        let row_poles = &surf.poles[row_start..row_start + surf.nb_v * 3];
        let c = shape_clean_gordon::make_bspline_curve(
            surf.v_deg,
            row_poles,
            &[],
            &surf.v_knots,
            &surf.v_mults,
            false,
        )
        .map_err(B123dError::occt)?;
        let elevated = shape_clean_gordon::bspline_curve_increase_degree(&c, new_v_deg)
            .map_err(B123dError::occt)?;
        let info = shape_clean_gordon::bspline_curve_info(&elevated).map_err(B123dError::occt)?;
        if a == 0 {
            new_nb_v = info.poles.len() / 3;
            new_v_knots = info.knots;
            new_v_mults = info.mults;
        }
        rows.push(info.poles);
    }

    let mut poles = Vec::with_capacity(3 * surf.nb_u * new_nb_v);
    for row in rows {
        poles.extend_from_slice(&row);
    }

    Ok(TensorSurface {
        u_deg: surf.u_deg,
        v_deg: new_v_deg,
        nb_u: surf.nb_u,
        nb_v: new_nb_v,
        poles,
        u_knots: surf.u_knots.clone(),
        u_mults: surf.u_mults.clone(),
        v_knots: new_v_knots,
        v_mults: new_v_mults,
    })
}

fn refine_surface_v(
    surf: &TensorSurface,
    v_deg: i32,
    v_common: &[f64],
    v_mults: &[i32],
    merge_tol: f64,
) -> Result<TensorSurface> {
    let new_nb_v = nb_poles_from_mults(v_mults, v_deg)?;
    let mut poles = Vec::with_capacity(3 * surf.nb_u * new_nb_v);

    for a in 0..surf.nb_u {
        let row_start = a * surf.nb_v * 3;
        let row_poles = &surf.poles[row_start..row_start + surf.nb_v * 3];
        let c = shape_clean_gordon::make_bspline_curve(
            surf.v_deg,
            row_poles,
            &[],
            &surf.v_knots,
            &surf.v_mults,
            false,
        )
        .map_err(B123dError::occt)?;
        let refined = refine_curve_to_knot_vector(c, v_deg, v_common, v_mults, merge_tol)?;
        let info = shape_clean_gordon::bspline_curve_info(&refined).map_err(B123dError::occt)?;
        if info.poles.len() != new_nb_v * 3 {
            return Err(B123dError::invalid_geometry(format!(
                "surface V-refinement pole count mismatch: expected {new_nb_v}, got {}",
                info.poles.len() / 3
            )));
        }
        poles.extend_from_slice(&info.poles);
    }

    Ok(TensorSurface {
        u_deg: surf.u_deg,
        v_deg,
        nb_u: surf.nb_u,
        nb_v: new_nb_v,
        poles,
        u_knots: surf.u_knots.clone(),
        u_mults: surf.u_mults.clone(),
        v_knots: v_common.to_vec(),
        v_mults: v_mults.to_vec(),
    })
}

// ---------------------------------------------------------------------------
// Pure-Rust B-spline basis & curve evaluation helpers (Piegl & Tiller Ch. 2, 9)
// ---------------------------------------------------------------------------

/// Piegl & Tiller Eq. 9.8 averaging knot vector for global B-spline interpolation.
fn averaging_knot_vector(params: &[f64], deg: usize) -> Result<(Vec<f64>, Vec<i32>)> {
    let n = params.len();
    if n <= deg {
        return Err(B123dError::invalid_geometry(format!(
            "cannot build degree-{deg} averaging knot vector for {n} parameters"
        )));
    }
    let mut knots = Vec::with_capacity(n - deg + 1);
    let mut mults = Vec::with_capacity(n - deg + 1);

    knots.push(params[0]);
    mults.push((deg + 1) as i32);

    for j in 1..(n - deg) {
        let sum: f64 = params[j..j + deg].iter().sum();
        knots.push(sum / (deg as f64));
        mults.push(1);
    }

    knots.push(params[n - 1]);
    mults.push((deg + 1) as i32);

    Ok((knots, mults))
}

/// Expands `(distinct_knots, mults)` into the flat knot vector `U`.
fn expand_flat_knots(knots: &[f64], mults: &[i32]) -> Vec<f64> {
    let total: usize = mults.iter().map(|&m| m.max(0) as usize).sum();
    let mut flat = Vec::with_capacity(total);
    for (&k, &m) in knots.iter().zip(mults.iter()) {
        for _ in 0..m {
            flat.push(k);
        }
    }
    flat
}

/// Builds the `n × n` B-spline collocation matrix `A[i, j] = N_{j, deg}(params[i])`.
fn collocation_matrix(params: &[f64], deg: usize, knots: &[f64], mults: &[i32]) -> DMatrix<f64> {
    let n = params.len();
    let flat = expand_flat_knots(knots, mults);
    let mut mat = DMatrix::zeros(n, n);
    for (row, &u) in params.iter().enumerate() {
        let span = find_span(n, deg, u, &flat);
        let basis = basis_funs(span, u, deg, &flat);
        for (j, &val) in basis.iter().enumerate() {
            mat[(row, span - deg + j)] = val;
        }
    }
    mat
}

/// Piegl & Tiller Algorithm A2.1: finds knot span index `span` for parameter `u`.
fn find_span(nb_poles: usize, deg: usize, u: f64, flat_knots: &[f64]) -> usize {
    if u >= flat_knots[nb_poles] {
        return nb_poles - 1;
    }
    if u <= flat_knots[deg] {
        return deg;
    }
    let mut low = deg;
    let mut high = nb_poles;
    let mut mid = (low + high) / 2;
    while u < flat_knots[mid] || u >= flat_knots[mid + 1] {
        if u < flat_knots[mid] {
            high = mid;
        } else {
            low = mid;
        }
        mid = (low + high) / 2;
    }
    mid
}

/// Piegl & Tiller Algorithm A2.2: computes all non-vanishing basis functions `N_{span-deg..=span, deg}(u)`.
fn basis_funs(span: usize, u: f64, deg: usize, flat_knots: &[f64]) -> Vec<f64> {
    let mut n = vec![0.0; deg + 1];
    let mut left = vec![0.0; deg + 1];
    let mut right = vec![0.0; deg + 1];
    n[0] = 1.0;

    for j in 1..=deg {
        left[j] = u - flat_knots[span + 1 - j];
        right[j] = flat_knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            let temp = if denom.abs() > 0.0 { n[r] / denom } else { 0.0 };
            n[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        n[j] = saved;
    }
    n
}

/// Piegl & Tiller Algorithm A2.3 (order 1): returns `(N, dN/du)` for non-vanishing basis functions.
fn basis_funs_d1(span: usize, u: f64, deg: usize, flat_knots: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut ndu = vec![vec![0.0; deg + 1]; deg + 1];
    let mut left = vec![0.0; deg + 1];
    let mut right = vec![0.0; deg + 1];
    ndu[0][0] = 1.0;

    for j in 1..=deg {
        left[j] = u - flat_knots[span + 1 - j];
        right[j] = flat_knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            ndu[j][r] = right[r + 1] + left[j - r];
            let temp = if ndu[j][r].abs() > 0.0 {
                ndu[r][j - 1] / ndu[j][r]
            } else {
                0.0
            };
            ndu[r][j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        ndu[j][j] = saved;
    }

    let mut n = vec![0.0; deg + 1];
    let mut dn = vec![0.0; deg + 1];
    for j in 0..=deg {
        n[j] = ndu[j][deg];
    }

    if deg == 0 {
        return (n, dn);
    }

    let deg_f = deg as f64;
    for r in 0..=deg {
        let mut d = 0.0;
        if r >= 1 {
            let denom = ndu[deg][r - 1];
            if denom.abs() > 0.0 {
                d += ndu[r - 1][deg - 1] / denom;
            }
        }
        if r < deg {
            let denom = ndu[deg][r];
            if denom.abs() > 0.0 {
                d -= ndu[r][deg - 1] / denom;
            }
        }
        dn[r] = deg_f * d;
    }

    (n, dn)
}

/// Evaluates a non-rational `BSplineCurveData` at parameter `u`.
fn eval_bspline_curve_data(curve: &BSplineCurveData, u: f64) -> [f64; 3] {
    let deg = curve.degree as usize;
    let nb_poles = curve.poles.len() / 3;
    let flat = expand_flat_knots(&curve.knots, &curve.mults);
    let u_clamped = u.clamp(flat[deg], flat[nb_poles]);
    let span = find_span(nb_poles, deg, u_clamped, &flat);
    let basis = basis_funs(span, u_clamped, deg, &flat);

    let mut p = [0.0; 3];
    for (j, &b) in basis.iter().enumerate() {
        let idx = (span - deg + j) * 3;
        p[0] += b * curve.poles[idx];
        p[1] += b * curve.poles[idx + 1];
        p[2] += b * curve.poles[idx + 2];
    }
    p
}

/// Evaluates position and first derivative `(C(u), C'(u))` of a non-rational `BSplineCurveData`.
fn eval_bspline_curve_d1(curve: &BSplineCurveData, u: f64) -> ([f64; 3], [f64; 3]) {
    let deg = curve.degree as usize;
    let nb_poles = curve.poles.len() / 3;
    let flat = expand_flat_knots(&curve.knots, &curve.mults);
    let u_clamped = u.clamp(flat[deg], flat[nb_poles]);
    let span = find_span(nb_poles, deg, u_clamped, &flat);
    let (basis, dbasis) = basis_funs_d1(span, u_clamped, deg, &flat);

    let mut p = [0.0; 3];
    let mut d = [0.0; 3];
    for j in 0..=deg {
        let idx = (span - deg + j) * 3;
        let b = basis[j];
        let db = dbasis[j];
        p[0] += b * curve.poles[idx];
        p[1] += b * curve.poles[idx + 1];
        p[2] += b * curve.poles[idx + 2];
        d[0] += db * curve.poles[idx];
        d[1] += db * curve.poles[idx + 1];
        d[2] += db * curve.poles[idx + 2];
    }
    (p, d)
}

// ---------------------------------------------------------------------------
// Small utility helpers
// ---------------------------------------------------------------------------

fn nb_poles_from_mults(mults: &[i32], degree: i32) -> Result<usize> {
    let sum: i64 = mults.iter().map(|&m| i64::from(m)).sum();
    let nb = sum - i64::from(degree) - 1;
    if nb < 2 {
        return Err(B123dError::invalid_geometry(format!(
            "invalid B-spline pole count {nb} for degree {degree}"
        )));
    }
    Ok(nb as usize)
}

fn find_knot_index(knots: &[f64], u: f64, tol: f64) -> Option<usize> {
    knots
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| ((*a) - u).abs().total_cmp(&((*b) - u).abs()))
        .and_then(|(idx, &val)| ((val - u).abs() <= tol).then_some(idx))
}

fn knot_multiplicity(knots: &[f64], mults: &[i32], u: f64, tol: f64) -> i32 {
    find_knot_index(knots, u, tol)
        .map(|idx| mults[idx])
        .unwrap_or(0)
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn dist_sq3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    dist_sq3(a, b).sqrt()
}

#[inline]
fn midpoint3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        0.5 * (a[0] + b[0]),
        0.5 * (a[1] + b[1]),
        0.5 * (a[2] + b[2]),
    ]
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_occt_sys::topo_ds;
    use std::f64::consts::FRAC_PI_2;

    /// Analytic doubly-curved non-planar height field used to generate exact intersecting networks.
    fn curved_patch_point(x: f64, y: f64) -> [f64; 3] {
        let u = x / 10.0;
        let v = y / 10.0;
        let z = 2.4 * (std::f64::consts::PI * u).sin() * (std::f64::consts::PI * v).sin()
            + 0.8 * (2.0 * u - 1.0).powi(2)
            - 0.6 * (2.0 * v - 1.0).powi(2)
            + 0.5 * u * v;
        [x, y, z]
    }

    fn make_bspline_edge_from_points(pts: &[[f64; 3]]) -> Edge {
        let n = pts.len();
        let params: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        let curve = interpolate_points_to_bspline(&params, pts).expect("bspline interpolation");
        let raw_edge =
            brep_builder::make_edge_from_curve(&curve, 0.0, 1.0).expect("edge from curve");
        Edge::from_raw_checked(raw_edge).expect("valid edge")
    }

    #[test]
    fn gordon_3x3_curved_nonplanar_patch() {
        let xs = [0.0, 5.0, 10.0];
        let ys = [0.0, 5.0, 10.0];

        // 3 curved U-profiles along x (at y = 0, 5, 10), sampled densely so every curve
        // passes exactly through its 3 grid intersection points.
        let u_edges: Vec<Edge> = ys
            .iter()
            .map(|&y| {
                let pts: Vec<[f64; 3]> = (0..=8)
                    .map(|i| curved_patch_point(10.0 * (i as f64) / 8.0, y))
                    .collect();
                make_bspline_edge_from_points(&pts)
            })
            .collect();

        // 3 curved V-guides along y (at x = 0, 5, 10).
        let v_edges: Vec<Edge> = xs
            .iter()
            .map(|&x| {
                let pts: Vec<[f64; 3]> = (0..=8)
                    .map(|j| curved_patch_point(x, 10.0 * (j as f64) / 8.0))
                    .collect();
                make_bspline_edge_from_points(&pts)
            })
            .collect();

        let face = interpolate_curve_network(&u_edges, &v_edges, DEFAULT_GORDON_TOLERANCE)
            .expect("gordon");
        assert!(
            brep_builder::shape_is_valid(face.as_occt()),
            "Gordon face must pass BRepCheck_Analyzer"
        );

        let surf = geom::face_geom_surface(face.as_occt()).expect("face surface");

        // Verify surface interpolation error at all 9 grid intersections is < 1e-4.
        for &x in &xs {
            for &y in &ys {
                let target = curved_patch_point(x, y);
                let proj = geom::geom_project_point_on_surface(&surf, target)
                    .expect("project point on surface");
                assert!(proj.found, "projection must succeed at ({x}, {y})");
                assert!(
                    proj.distance < 1e-4,
                    "grid interpolation error at ({x}, {y}) too large: {:.3e}",
                    proj.distance
                );
            }
        }

        // Also verify surface follows the curves between grid intersections.
        for &y in &ys {
            for &x in &[2.5, 7.5] {
                let target = curved_patch_point(x, y);
                let proj = geom::geom_project_point_on_surface(&surf, target)
                    .expect("project point on surface");
                assert!(
                    proj.distance < 1e-4,
                    "U-curve interior error at ({x}, {y}) too large: {:.3e}",
                    proj.distance
                );
            }
        }
        for &x in &xs {
            for &y in &[2.5, 7.5] {
                let target = curved_patch_point(x, y);
                let proj = geom::geom_project_point_on_surface(&surf, target)
                    .expect("project point on surface");
                assert!(
                    proj.distance < 1e-4,
                    "V-curve interior error at ({x}, {y}) too large: {:.3e}",
                    proj.distance
                );
            }
        }
    }

    #[test]
    fn gordon_3x3_shuffled_and_reversed_curves() {
        let xs = [0.0, 5.0, 10.0];
        let ys = [0.0, 5.0, 10.0];

        let mut u_edges: Vec<Edge> = ys
            .iter()
            .map(|&y| {
                let pts: Vec<[f64; 3]> = (0..=6)
                    .map(|i| curved_patch_point(10.0 * (i as f64) / 6.0, y))
                    .collect();
                make_bspline_edge_from_points(&pts)
            })
            .collect();

        let mut v_edges: Vec<Edge> = xs
            .iter()
            .map(|&x| {
                let pts: Vec<[f64; 3]> = (0..=6)
                    .map(|j| curved_patch_point(x, 10.0 * (j as f64) / 6.0))
                    .collect();
                make_bspline_edge_from_points(&pts)
            })
            .collect();

        // Reverse one U-curve and one V-curve, and shuffle input ordering.
        u_edges[1] = Edge::from_raw(topo_ds::shape_reversed(u_edges[1].as_occt()));
        v_edges[2] = Edge::from_raw(topo_ds::shape_reversed(v_edges[2].as_occt()));
        let shuffled_u = vec![u_edges[2].clone(), u_edges[0].clone(), u_edges[1].clone()];
        let shuffled_v = vec![v_edges[1].clone(), v_edges[2].clone(), v_edges[0].clone()];

        let face = interpolate_curve_network(&shuffled_u, &shuffled_v, DEFAULT_GORDON_TOLERANCE)
            .expect("gordon with shuffled/reversed curves");
        assert!(brep_builder::shape_is_valid(face.as_occt()));

        let surf = geom::face_geom_surface(face.as_occt()).expect("face surface");
        for &x in &xs {
            for &y in &ys {
                let target = curved_patch_point(x, y);
                let proj = geom::geom_project_point_on_surface(&surf, target)
                    .expect("project point on surface");
                assert!(
                    proj.found && proj.distance < 1e-4,
                    "shuffled grid error at ({x}, {y}): {:.3e}",
                    proj.distance
                );
            }
        }
    }

    #[test]
    fn gordon_2x2_coons_with_line_and_circular_arc() {
        // Quarter-cylinder / domed Coons patch mixing straight line edges and circular arcs.
        let r = 5.0;
        let arc_bottom = Edge::from_raw_checked(
            brep_builder::make_edge_circle(
                &[0.0, 0.0, 0.0],
                &[0.0, 0.0, 1.0],
                &[1.0, 0.0, 0.0],
                r,
                0.0,
                FRAC_PI_2,
            )
            .expect("bottom arc"),
        )
        .expect("bottom arc edge");

        let arc_top = Edge::from_raw_checked(
            brep_builder::make_edge_circle(
                &[0.0, 0.0, 4.0],
                &[0.0, 0.0, 1.0],
                &[1.0, 0.0, 0.0],
                r,
                0.0,
                FRAC_PI_2,
            )
            .expect("top arc"),
        )
        .expect("top arc edge");

        let line_start = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[r, 0.0, 0.0], &[r, 0.0, 4.0]).expect("line 0"),
        )
        .expect("line 0 edge");

        let line_end = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[0.0, r, 0.0], &[0.0, r, 4.0]).expect("line 1"),
        )
        .expect("line 1 edge");

        let face = interpolate_curve_network(
            &[arc_bottom, arc_top],
            &[line_start, line_end],
            DEFAULT_GORDON_TOLERANCE,
        )
        .expect("2x2 Coons patch with arcs and lines");
        assert!(brep_builder::shape_is_valid(face.as_occt()));

        let surf = geom::face_geom_surface(face.as_occt()).expect("face surface");
        let corners = [[r, 0.0, 0.0], [0.0, r, 0.0], [r, 0.0, 4.0], [0.0, r, 4.0]];
        for p in corners {
            let proj = geom::geom_project_point_on_surface(&surf, p).expect("project");
            assert!(
                proj.found && proj.distance < 1e-4,
                "Coons corner error at {p:?}: {:.3e}",
                proj.distance
            );
        }
        // Check mid-arc on the cylindrical surface: (r cos(pi/4), r sin(pi/4), 2.0)
        let mid = [
            r * std::f64::consts::FRAC_1_SQRT_2,
            r * std::f64::consts::FRAC_1_SQRT_2,
            2.0,
        ];
        let proj = geom::geom_project_point_on_surface(&surf, mid).expect("project mid");
        assert!(
            proj.found && proj.distance < 1e-4,
            "Coons mid-surface error: {:.3e}",
            proj.distance
        );
    }

    #[test]
    fn gordon_3x3_skewed_reparametrization() {
        // Middle V-curve sweeps diagonally in X from x=3 at y=0 to x=7 at y=10,
        // forcing non-uniform interior intersection parameters across the 3 U-curves.
        let ys = [0.0, 5.0, 10.0];
        let mid_xs = [3.0, 5.0, 7.0];

        let u_edges: Vec<Edge> = ys
            .iter()
            .zip(mid_xs.iter())
            .map(|(&y, &xm)| {
                let sample_xs = [0.0, 0.5 * xm, xm, xm + 0.5 * (10.0 - xm), 10.0];
                let pts: Vec<[f64; 3]> = sample_xs
                    .iter()
                    .map(|&x| curved_patch_point(x, y))
                    .collect();
                let params: Vec<f64> = sample_xs.iter().map(|&x| x / 10.0).collect();
                let curve = interpolate_points_to_bspline(&params, &pts).expect("u curve");
                Edge::from_raw_checked(
                    brep_builder::make_edge_from_curve(&curve, 0.0, 1.0).expect("edge"),
                )
                .expect("valid edge")
            })
            .collect();

        let v0 = make_bspline_edge_from_points(
            &(0..=4)
                .map(|j| curved_patch_point(0.0, 10.0 * (j as f64) / 4.0))
                .collect::<Vec<_>>(),
        );
        let v1 = make_bspline_edge_from_points(
            &(0..=4)
                .map(|j| {
                    let t = j as f64 / 4.0;
                    curved_patch_point(3.0 + 4.0 * t, 10.0 * t)
                })
                .collect::<Vec<_>>(),
        );
        let v2 = make_bspline_edge_from_points(
            &(0..=4)
                .map(|j| curved_patch_point(10.0, 10.0 * (j as f64) / 4.0))
                .collect::<Vec<_>>(),
        );

        let face = interpolate_curve_network(&u_edges, &[v0, v1, v2], DEFAULT_GORDON_TOLERANCE)
            .expect("skewed 3x3 Gordon patch");
        assert!(brep_builder::shape_is_valid(face.as_occt()));

        let surf = geom::face_geom_surface(face.as_occt()).expect("face surface");
        for (&y, &xm) in ys.iter().zip(mid_xs.iter()) {
            for &x in &[0.0, xm, 10.0] {
                let target = curved_patch_point(x, y);
                let proj = geom::geom_project_point_on_surface(&surf, target).expect("project");
                assert!(
                    proj.found && proj.distance < 1e-4,
                    "skewed grid error at ({x}, {y}): {:.3e}",
                    proj.distance
                );
            }
        }
    }

    #[test]
    fn gordon_rejects_invalid_inputs() {
        let e0 = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[0.0, 0.0, 0.0], &[10.0, 0.0, 0.0]).unwrap(),
        )
        .unwrap();
        let e1 = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[0.0, 10.0, 0.0], &[10.0, 10.0, 0.0]).unwrap(),
        )
        .unwrap();
        let v0 = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[0.0, 0.0, 0.0], &[0.0, 10.0, 0.0]).unwrap(),
        )
        .unwrap();
        // Disconnected V-curve lifted in Z by 2.0
        let v1_disjoint = Edge::from_raw_checked(
            brep_builder::make_edge_two_pts(&[10.0, 0.0, 2.0], &[10.0, 10.0, 2.0]).unwrap(),
        )
        .unwrap();

        assert!(matches!(
            interpolate_curve_network(&[e0.clone()], &[v0.clone(), v1_disjoint.clone()], 1e-3),
            Err(B123dError::InvalidArgument(_))
        ));
        assert!(matches!(
            interpolate_curve_network(&[e0.clone(), e1.clone()], &[v0.clone()], 1e-3),
            Err(B123dError::InvalidArgument(_))
        ));
        assert!(matches!(
            interpolate_curve_network(
                &[e0.clone(), e1.clone()],
                &[v0.clone(), v1_disjoint.clone()],
                0.0
            ),
            Err(B123dError::InvalidArgument(_))
        ));
        assert!(matches!(
            interpolate_curve_network(&[e0, e1], &[v0, v1_disjoint], 1e-3),
            Err(B123dError::InvalidGeometry(_))
        ));
    }

    #[test]
    fn gordon_5x4_bicubic_interior_knots_and_mixed_degrees() {
        // 4 U-curves (y = 0, 3, 7, 10) x 5 V-curves (x = 0, 2, 5, 8, 10)
        // exercises interior averaging knots (N=5 > deg+1=4) and mixed curve degrees.
        let xs = [0.0, 2.0, 5.0, 8.0, 10.0];
        let ys = [0.0, 3.0, 7.0, 10.0];

        let u_edges: Vec<Edge> = ys
            .iter()
            .enumerate()
            .map(|(k, &y)| {
                let exact_xs = [0.0, 1.0, 2.0, 3.5, 5.0, 6.5, 8.0, 9.0, 10.0];
                let exact_pts: Vec<[f64; 3]> =
                    exact_xs.iter().map(|&x| curved_patch_point(x, y)).collect();
                let params: Vec<f64> = exact_xs.iter().map(|&x| x / 10.0).collect();
                let mut curve =
                    interpolate_points_to_bspline(&params, &exact_pts).expect("u curve");
                if k == 1 {
                    // Elevate one profile to degree 4 to exercise mixed-degree unification.
                    curve = shape_clean_gordon::bspline_curve_increase_degree(&curve, 4)
                        .expect("degree elevation");
                }
                Edge::from_raw_checked(
                    brep_builder::make_edge_from_curve(&curve, 0.0, 1.0).expect("edge"),
                )
                .expect("valid edge")
            })
            .collect();

        let v_edges: Vec<Edge> = xs
            .iter()
            .map(|&x| {
                let exact_ys = [0.0, 1.5, 3.0, 5.0, 7.0, 8.5, 10.0];
                let pts: Vec<[f64; 3]> =
                    exact_ys.iter().map(|&y| curved_patch_point(x, y)).collect();
                let params: Vec<f64> = exact_ys.iter().map(|&y| y / 10.0).collect();
                let curve = interpolate_points_to_bspline(&params, &pts).expect("v curve");
                Edge::from_raw_checked(
                    brep_builder::make_edge_from_curve(&curve, 0.0, 1.0).expect("edge"),
                )
                .expect("valid edge")
            })
            .collect();

        let face =
            interpolate_curve_network(&u_edges, &v_edges, DEFAULT_GORDON_TOLERANCE).expect("5x4");
        assert!(brep_builder::shape_is_valid(face.as_occt()));

        let surf = geom::face_geom_surface(face.as_occt()).expect("face surface");
        for &x in &xs {
            for &y in &ys {
                let target = curved_patch_point(x, y);
                let proj = geom::geom_project_point_on_surface(&surf, target).expect("project");
                assert!(
                    proj.found && proj.distance < 1e-4,
                    "5x4 grid error at ({x}, {y}): {:.3e}",
                    proj.distance
                );
            }
        }
    }

    #[test]
    fn gordon_trimmed_bspline_and_backward_parameterized_curve() {
        // Test trimming a B-spline curve defined on [0, 10] to [2, 8] AND reversing a
        // forward-oriented curve whose parameterization runs backward on [2, 8].
        let ys = [2.0, 5.0, 8.0];
        let xs = [2.0, 5.0, 8.0];

        let mut u_edges: Vec<Edge> = Vec::new();
        for (idx, &y) in ys.iter().enumerate() {
            let full_xs = [0.0, 2.0, 3.5, 5.0, 6.5, 8.0, 10.0];
            let pts: Vec<[f64; 3]> = if idx == 1 {
                // Reverse geometric direction while keeping Forward edge orientation.
                full_xs
                    .iter()
                    .rev()
                    .map(|&x| curved_patch_point(x, y))
                    .collect()
            } else {
                full_xs.iter().map(|&x| curved_patch_point(x, y)).collect()
            };
            let curve = interpolate_points_to_bspline(&full_xs, &pts).expect("u full curve");
            // Trim edge to [2.0, 8.0] inside [0.0, 10.0].
            let edge = Edge::from_raw_checked(
                brep_builder::make_edge_from_curve(&curve, 2.0, 8.0).expect("trimmed edge"),
            )
            .expect("valid edge");
            u_edges.push(edge);
        }

        let v_edges: Vec<Edge> = xs
            .iter()
            .map(|&x| {
                let full_ys = [0.0, 2.0, 3.5, 5.0, 6.5, 8.0, 10.0];
                let pts: Vec<[f64; 3]> =
                    full_ys.iter().map(|&y| curved_patch_point(x, y)).collect();
                let curve = interpolate_points_to_bspline(&full_ys, &pts).expect("v full curve");
                Edge::from_raw_checked(
                    brep_builder::make_edge_from_curve(&curve, 2.0, 8.0).expect("trimmed edge"),
                )
                .expect("valid edge")
            })
            .collect();

        let face = interpolate_curve_network(&u_edges, &v_edges, DEFAULT_GORDON_TOLERANCE)
            .expect("trimmed + backward Gordon patch");
        assert!(brep_builder::shape_is_valid(face.as_occt()));

        let surf = geom::face_geom_surface(face.as_occt()).expect("face surface");
        for &x in &xs {
            for &y in &ys {
                let target = curved_patch_point(x, y);
                let proj = geom::geom_project_point_on_surface(&surf, target).expect("project");
                assert!(
                    proj.found && proj.distance < 1e-4,
                    "trimmed grid error at ({x}, {y}): {:.3e}",
                    proj.distance
                );
            }
        }
    }
}
