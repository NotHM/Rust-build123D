//! Curve and surface extraction, evaluation, projection, construction, and
//! sampling helpers backed by OpenCASCADE Technology (OCCT) 8.0.2.

#[cxx::bridge(namespace = "b123d::occt")]
pub mod ffi {
    /// Result of first-order curve evaluation (`Geom_Curve::EvalD1`).
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct CurveD1 {
        pub point: [f64; 3],
        pub d1: [f64; 3],
    }

    /// Result of second-order curve evaluation (`Geom_Curve::EvalD2`).
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct CurveD2 {
        pub point: [f64; 3],
        pub d1: [f64; 3],
        pub d2: [f64; 3],
    }

    /// Result of projecting a 3D point onto a `Geom_Curve`
    /// (`GeomAPI_ProjectPointOnCurve`).
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct ProjectCurveResult {
        pub found: bool,
        pub point: [f64; 3],
        pub param: f64,
        pub distance: f64,
    }

    /// Result of projecting a 3D point onto a `Geom_Surface`
    /// (`GeomAPI_ProjectPointOnSurf`).
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct ProjectSurfaceResult {
        pub found: bool,
        pub point: [f64; 3],
        pub u: f64,
        pub v: f64,
        pub distance: f64,
    }

    unsafe extern "C++" {
        include!("b123d_occt/common.h");
        include!("b123d_occt/geom.h");

        type OcctShape = crate::common::ffi::OcctShape;
        type OcctGeomCurve = crate::common::ffi::OcctGeomCurve;
        type OcctGeomSurface = crate::common::ffi::OcctGeomSurface;
        type OcctGeom2dCurve = crate::common::ffi::OcctGeom2dCurve;

        /// Extracts the 3D `Geom_Curve` of an edge (transformed by its location).
        fn edge_geom_curve(edge: &OcctShape) -> Result<UniquePtr<OcctGeomCurve>>;

        /// Extracts the `Geom_Surface` of a face (transformed by its location).
        fn face_geom_surface(face: &OcctShape) -> Result<UniquePtr<OcctGeomSurface>>;

        /// Returns `[first_param, last_param]` for an edge.
        fn edge_curve_bounds(edge: &OcctShape) -> Result<[f64; 2]>;

        /// Returns the `GeomAbs_CurveType` discriminant of an edge.
        fn edge_curve_type(edge: &OcctShape) -> Result<i32>;

        /// Returns the `GeomAbs_SurfaceType` discriminant of a face.
        fn face_surface_type(face: &OcctShape) -> Result<i32>;

        /// Returns the arc length of an edge.
        fn edge_length(edge: &OcctShape) -> Result<f64>;

        /// Evaluates a `Geom_Curve` at parameter `u` via `EvalD0`.
        fn geom_curve_value(c: &OcctGeomCurve, u: f64) -> Result<[f64; 3]>;

        /// Evaluates a `Geom_Curve` position and first derivative at parameter `u`.
        fn geom_curve_d1(c: &OcctGeomCurve, u: f64) -> Result<CurveD1>;

        /// Evaluates a `Geom_Curve` position and first two derivatives at parameter `u`.
        fn geom_curve_d2(c: &OcctGeomCurve, u: f64) -> Result<CurveD2>;

        /// Returns the curvature of a `Geom_Curve` at parameter `u`.
        fn geom_curve_curvature(c: &OcctGeomCurve, u: f64) -> Result<f64>;

        /// Returns the first parameter of a `Geom_Curve`.
        fn geom_curve_first_param(c: &OcctGeomCurve) -> Result<f64>;

        /// Returns the last parameter of a `Geom_Curve`.
        fn geom_curve_last_param(c: &OcctGeomCurve) -> Result<f64>;

        /// Returns `true` if a `Geom_Curve` is closed.
        fn geom_curve_is_closed(c: &OcctGeomCurve) -> Result<bool>;

        /// Returns `true` if a `Geom_Curve` is periodic.
        fn geom_curve_is_periodic(c: &OcctGeomCurve) -> Result<bool>;

        /// Returns the total arc length of a bounded `Geom_Curve`.
        fn geom_curve_length(c: &OcctGeomCurve) -> Result<f64>;

        /// Returns the parameter at signed arc length `len` from `u0` on `c`.
        fn geom_curve_param_at_length(c: &OcctGeomCurve, len: f64, u0: f64) -> Result<f64>;

        /// Evaluates a `Geom_Surface` at `(u, v)` via `EvalD0`.
        fn geom_surface_value(s: &OcctGeomSurface, u: f64, v: f64) -> Result<[f64; 3]>;

        /// Returns the unit surface normal at `(u, v)`.
        fn geom_surface_normal(s: &OcctGeomSurface, u: f64, v: f64) -> Result<[f64; 3]>;

        /// Returns `[u1, u2, v1, v2]` bounds of a `Geom_Surface`.
        fn geom_surface_bounds(s: &OcctGeomSurface) -> Result<[f64; 4]>;

        /// Projects a 3D point onto a `Geom_Curve`.
        fn geom_project_point_on_curve(
            c: &OcctGeomCurve,
            p: [f64; 3],
        ) -> Result<ProjectCurveResult>;

        /// Projects a 3D point onto a `Geom_Surface`.
        fn geom_project_point_on_surface(
            s: &OcctGeomSurface,
            p: [f64; 3],
        ) -> Result<ProjectSurfaceResult>;

        /// Constructs an infinite `Geom_Line` from `origin` and direction `dir`.
        fn geom_make_line(origin: [f64; 3], dir: [f64; 3]) -> Result<UniquePtr<OcctGeomCurve>>;

        /// Constructs a `Geom_Circle` with local frame `(origin, normal, x_dir)` and `radius`.
        fn geom_make_circle(
            origin: [f64; 3],
            normal: [f64; 3],
            x_dir: [f64; 3],
            radius: f64,
        ) -> Result<UniquePtr<OcctGeomCurve>>;

        /// Constructs a `Geom_Ellipse` with local frame `(origin, normal, x_dir)` and radii.
        fn geom_make_ellipse(
            origin: [f64; 3],
            normal: [f64; 3],
            x_dir: [f64; 3],
            major_radius: f64,
            minor_radius: f64,
        ) -> Result<UniquePtr<OcctGeomCurve>>;

        /// Constructs an infinite `Geom_Plane` with local frame `(origin, normal, x_dir)`.
        fn geom_make_plane(
            origin: [f64; 3],
            normal: [f64; 3],
            x_dir: [f64; 3],
        ) -> Result<UniquePtr<OcctGeomSurface>>;

        /// Approximates a `Geom_BSplineCurve` from flat `[x, y, z, ...]` points.
        fn geom_points_to_bspline(
            pts_xyz: &[f64],
            deg_min: i32,
            deg_max: i32,
            tol: f64,
        ) -> Result<UniquePtr<OcctGeomCurve>>;

        /// Samples `n_pts` parameters uniformly by arc length along a `Geom_Curve`.
        fn geom_uniform_abscissa(c: &OcctGeomCurve, n_pts: i32) -> Result<Vec<f64>>;
    }
}

pub use ffi::{
    edge_curve_bounds, edge_curve_type, edge_geom_curve, edge_length, face_geom_surface,
    face_surface_type, geom_curve_curvature, geom_curve_d1, geom_curve_d2, geom_curve_first_param,
    geom_curve_is_closed, geom_curve_is_periodic, geom_curve_last_param, geom_curve_length,
    geom_curve_param_at_length, geom_curve_value, geom_make_circle, geom_make_ellipse,
    geom_make_line, geom_make_plane, geom_points_to_bspline, geom_project_point_on_curve,
    geom_project_point_on_surface, geom_surface_bounds, geom_surface_normal, geom_surface_value,
    geom_uniform_abscissa, CurveD1, CurveD2, ProjectCurveResult, ProjectSurfaceResult,
};
