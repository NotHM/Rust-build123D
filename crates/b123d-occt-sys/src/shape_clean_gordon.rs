//! Shape cleaning (`ShapeUpgrade_UnifySameDomain`) and Gordon curve-network
//! B-spline FFI helpers backed by OpenCASCADE Technology (OCCT) 8.0.2.

#[cxx::bridge(namespace = "b123d::occt")]
pub mod ffi {
    /// Result of [`shape_unify_same_domain_with_history`], pairing the unified
    /// shape with its `BRepTools_History` modification record.
    pub struct UnifyResult {
        pub shape: UniquePtr<OcctShape>,
        pub history: UniquePtr<OcctBRepHistory>,
    }

    /// Plain-data representation of an OCCT `Geom_BSplineCurve`.
    #[derive(Debug, Clone, PartialEq)]
    pub struct BSplineCurveData {
        /// Polynomial degree of the B-spline curve.
        pub degree: i32,
        /// Whether the curve is periodic.
        pub periodic: bool,
        /// Whether the curve has non-uniform pole weights.
        pub rational: bool,
        /// Flat pole coordinates `[x0, y0, z0, x1, y1, z1, ...]` (`3 * nb_poles`).
        pub poles: Vec<f64>,
        /// Pole weights (`nb_poles`; all `1.0` when non-rational).
        pub weights: Vec<f64>,
        /// Distinct ascending knot values.
        pub knots: Vec<f64>,
        /// Knot multiplicities matching `knots`.
        pub mults: Vec<i32>,
    }

    /// Plain-data representation of an OCCT `Geom_BSplineSurface`.
    #[derive(Debug, Clone, PartialEq)]
    pub struct BSplineSurfaceData {
        /// Polynomial degree in the U direction.
        pub u_degree: i32,
        /// Polynomial degree in the V direction.
        pub v_degree: i32,
        /// Whether the surface is periodic in U.
        pub u_periodic: bool,
        /// Whether the surface is periodic in V.
        pub v_periodic: bool,
        /// Whether the surface is rational in U.
        pub u_rational: bool,
        /// Whether the surface is rational in V.
        pub v_rational: bool,
        /// Number of control points in U.
        pub nb_u_poles: i32,
        /// Number of control points in V.
        pub nb_v_poles: i32,
        /// Flat pole coordinates in row-major `(u, v)` order (`3 * nb_u_poles * nb_v_poles`).
        pub poles: Vec<f64>,
        /// Flat pole weights in row-major `(u, v)` order (`nb_u_poles * nb_v_poles`;
        /// all `1.0` when non-rational).
        pub weights: Vec<f64>,
        /// Distinct ascending U knot values.
        pub u_knots: Vec<f64>,
        /// Distinct ascending V knot values.
        pub v_knots: Vec<f64>,
        /// U knot multiplicities matching `u_knots`.
        pub u_mults: Vec<i32>,
        /// V knot multiplicities matching `v_knots`.
        pub v_mults: Vec<i32>,
    }

    unsafe extern "C++" {
        include!("b123d_occt/common.h");
        include!("b123d_occt/shape_clean_gordon.h");

        type OcctShape = crate::common::ffi::OcctShape;
        type OcctGeomCurve = crate::common::ffi::OcctGeomCurve;
        type OcctGeomSurface = crate::common::ffi::OcctGeomSurface;
        type OcctBRepHistory = crate::common::ffi::OcctBRepHistory;

        /// Unifies contiguous same-domain edges and/or faces via
        /// `ShapeUpgrade_UnifySameDomain` (safe input mode, internal edges disallowed).
        fn shape_unify_same_domain(
            s: &OcctShape,
            unify_edges: bool,
            unify_faces: bool,
            concat_bsplines: bool,
        ) -> Result<UniquePtr<OcctShape>>;

        /// Unifies contiguous same-domain edges and/or faces with optional linear
        /// and angular tolerances (pass `<= 0.0` to retain OCCT defaults), returning
        /// both the unified shape and its `BRepTools_History`.
        fn shape_unify_same_domain_with_history(
            s: &OcctShape,
            unify_edges: bool,
            unify_faces: bool,
            concat_bsplines: bool,
            linear_tol: f64,
            angular_tol: f64,
        ) -> Result<UnifyResult>;

        /// Converts any bounded `Geom_Curve` into a `Geom_BSplineCurve` via
        /// `GeomConvert::CurveToBSplineCurve`.
        fn curve_to_bspline(curve: &OcctGeomCurve) -> Result<UniquePtr<OcctGeomCurve>>;

        /// Extracts B-spline curve definition data from a `Geom_BSplineCurve`.
        fn bspline_curve_info(curve: &OcctGeomCurve) -> Result<BSplineCurveData>;

        /// Builds a `Geom_BSplineCurve` from flat `[x, y, z, ...]` poles, optional
        /// `weights` (empty slice builds a non-rational curve), distinct `knots`,
        /// and `mults`.
        fn make_bspline_curve(
            degree: i32,
            poles_xyz: &[f64],
            weights: &[f64],
            knots: &[f64],
            mults: &[i32],
            periodic: bool,
        ) -> Result<UniquePtr<OcctGeomCurve>>;

        /// Builds a `Geom_BSplineSurface` from row-major `(u, v)` flat `[x, y, z, ...]`
        /// poles, optional `weights` (empty slice builds a non-rational surface),
        /// distinct U/V knots, and U/V multiplicities.
        #[allow(clippy::too_many_arguments)]
        fn make_bspline_surface(
            u_deg: i32,
            v_deg: i32,
            poles_xyz: &[f64],
            weights: &[f64],
            u_knots: &[f64],
            v_knots: &[f64],
            u_mults: &[i32],
            v_mults: &[i32],
            u_periodic: bool,
            v_periodic: bool,
        ) -> Result<UniquePtr<OcctGeomSurface>>;

        /// Extracts B-spline surface definition data from a `Geom_BSplineSurface`.
        fn bspline_surface_info(surface: &OcctGeomSurface) -> Result<BSplineSurfaceData>;

        /// Returns a copy of `curve` with its polynomial degree elevated to `new_degree`.
        fn bspline_curve_increase_degree(
            curve: &OcctGeomCurve,
            new_degree: i32,
        ) -> Result<UniquePtr<OcctGeomCurve>>;

        /// Returns a copy of `curve` with knot `u` inserted with multiplicity `mult`
        /// within `parametric_tol` (`Add = true`).
        fn bspline_curve_insert_knot(
            curve: &OcctGeomCurve,
            u: f64,
            mult: i32,
            parametric_tol: f64,
        ) -> Result<UniquePtr<OcctGeomCurve>>;

        /// Evaluates `curve` at parameter `u` and returns `[x, y, z]`.
        fn bspline_curve_eval(curve: &OcctGeomCurve, u: f64) -> Result<[f64; 3]>;

        /// Returns a reversed copy of `curve`.
        fn bspline_curve_reverse(curve: &OcctGeomCurve) -> Result<UniquePtr<OcctGeomCurve>>;

        /// Linearly reparametrizes an ascending knot vector in-place onto
        /// `[u_start, u_end]` via OCCT's `BSplCLib::Reparametrize`.
        fn bspline_curve_reparametrize(knots: &mut Vec<f64>, u_start: f64, u_end: f64);
    }
}

pub use ffi::{
    bspline_curve_eval, bspline_curve_increase_degree, bspline_curve_info,
    bspline_curve_insert_knot, bspline_curve_reparametrize, bspline_curve_reverse,
    bspline_surface_info, curve_to_bspline, make_bspline_curve, make_bspline_surface,
    shape_unify_same_domain, shape_unify_same_domain_with_history, BSplineCurveData,
    BSplineSurfaceData, UnifyResult,
};
