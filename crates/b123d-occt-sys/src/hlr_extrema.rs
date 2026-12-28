//! `cxx` FFI bridge for OCCT 8.0.2 Hidden Line Removal (`HLRBRep_Algo`),
//! shape-to-shape extrema (`BRepExtrema_DistShapeShape`), 2D geometric constraints
//! (`Geom2dGcc_*`), incremental meshing & triangulation extraction
//! (`BRepMesh_IncrementalMesh` / `Poly_Triangulation`), and BRep font rendering
//! (`Font_BRepFont` / `StdPrs_BRepFont`).

#[allow(clippy::too_many_arguments)]
#[cxx::bridge(namespace = "b123d::occt")]
pub mod ffi {
    /// Camera & extraction parameters for `HLRBRep_Algo` + `HLRBRep_HLRToShape`.
    #[derive(Debug, Clone, Copy)]
    pub struct HlrCamera {
        /// Projection plane origin (`gp_Ax2` location).
        pub origin: [f64; 3],
        /// View / projection Z-direction (`gp_Ax2` main direction).
        pub dir: [f64; 3],
        /// Projection plane X-direction (`gp_Ax2` X direction).
        pub x_dir: [f64; 3],
        /// Perspective focal length (`<= 0.0` selects orthographic projection).
        pub focus: f64,
        /// Number of isoparametric curves to extract (`nbIso` in `HLRBRep_Algo::Add`).
        pub nb_iso: i32,
        /// Call `BRepLib::BuildCurves3d` on extracted 2D edges.
        pub build_3d_curves: bool,
        /// Tolerance for `BRepLib::BuildCurves3d` (`<= 0.0` uses `1e-6`).
        pub curve_3d_tol: f64,
    }

    /// A single closest-point pair returned by `BRepExtrema_DistShapeShape`.
    #[derive(Debug, Clone, Copy)]
    pub struct ExtremaSolution {
        pub point1: [f64; 3],
        pub point2: [f64; 3],
        /// `BRepExtrema_SupportType`: `0 = IsVertex`, `1 = IsOnEdge`, `2 = IsInFace`.
        pub support_type1: u8,
        pub support_type2: u8,
        pub has_edge_param1: bool,
        pub edge_param1: f64,
        pub has_edge_param2: bool,
        pub edge_param2: f64,
        pub has_face_uv1: bool,
        pub face_u1: f64,
        pub face_v1: f64,
        pub has_face_uv2: bool,
        pub face_u2: f64,
        pub face_v2: f64,
    }

    /// Aggregate minimum-distance result from `BRepExtrema_DistShapeShape`.
    #[derive(Debug, Clone)]
    pub struct ExtremaResult {
        pub distance: f64,
        pub inner_solution: bool,
        pub solutions: Vec<ExtremaSolution>,
    }

    /// A 2D line solution from `Geom2dGcc_Lin2d2Tan`.
    #[derive(Debug, Clone, Copy)]
    pub struct GccLine2dSolution {
        pub origin: [f64; 2],
        pub dir: [f64; 2],
        pub tan1_point: [f64; 2],
        pub tan1_par_sol: f64,
        pub tan1_par_arg: f64,
        pub tan2_point: [f64; 2],
        pub tan2_par_sol: f64,
        pub tan2_par_arg: f64,
        /// `GccEnt_Position`: `0=unqualified, 1=enclosing, 2=enclosed, 3=outside, 4=noqualifier`.
        pub qual1: u8,
        pub qual2: u8,
    }

    /// A 2D circle solution from `Geom2dGcc_Circ2d2TanRad` or `Geom2dGcc_Circ2d3Tan`.
    #[derive(Debug, Clone, Copy)]
    pub struct GccCirc2dSolution {
        pub center: [f64; 2],
        pub x_dir: [f64; 2],
        pub radius: f64,
        pub tan1_point: [f64; 2],
        pub tan1_par_sol: f64,
        pub tan1_par_arg: f64,
        pub tan2_point: [f64; 2],
        pub tan2_par_sol: f64,
        pub tan2_par_arg: f64,
        pub has_tan3: bool,
        pub tan3_point: [f64; 2],
        pub tan3_par_sol: f64,
        pub tan3_par_arg: f64,
        /// `GccEnt_Position` qualifiers.
        pub qual1: u8,
        pub qual2: u8,
        pub qual3: u8,
    }

    /// Extracted mesh buffers from `Poly_Triangulation` (0-based triangle indices).
    #[derive(Debug, Clone)]
    pub struct TriangulationData {
        /// Flat `[x0, y0, z0, x1, y1, z1, ...]` (`3 * nb_nodes`).
        pub nodes: Vec<f64>,
        /// Flat `[nx0, ny0, nz0, ...]` (`3 * nb_nodes` if `has_normals`, else empty).
        pub normals: Vec<f32>,
        /// Flat `[u0, v0, ...]` (`2 * nb_nodes` if `has_uvs`, else empty).
        pub uvs: Vec<f64>,
        /// Flat 0-based triangle indices `[i0, i1, i2, ...]` (`3 * nb_triangles`).
        pub triangles: Vec<u32>,
        pub deflection: f64,
        pub has_normals: bool,
        pub has_uvs: bool,
    }

    /// Typographic metrics reported by `Font_BRepFont` / `StdPrs_BRepFont`.
    #[derive(Debug, Clone, Copy)]
    pub struct FontMetrics {
        pub ascender: f64,
        pub descender: f64,
        pub line_spacing: f64,
        pub point_size: f64,
    }

    unsafe extern "C++" {
        include!("b123d_occt/common.h");
        include!("b123d_occt/hlr_extrema.h");

        type OcctShape = crate::common::ffi::OcctShape;
        type OcctGeom2dCurve = crate::common::ffi::OcctGeom2dCurve;
        type OcctTriangulation = crate::common::ffi::OcctTriangulation;

        /// Opaque container for all 10 `HLRBRep_HLRToShape` edge compounds.
        type OcctHlrResult;

        fn hlr_result_take_visible_sharp(res: Pin<&mut OcctHlrResult>) -> UniquePtr<OcctShape>;
        fn hlr_result_take_visible_smooth(res: Pin<&mut OcctHlrResult>) -> UniquePtr<OcctShape>;
        fn hlr_result_take_visible_sewn(res: Pin<&mut OcctHlrResult>) -> UniquePtr<OcctShape>;
        fn hlr_result_take_visible_outline(res: Pin<&mut OcctHlrResult>) -> UniquePtr<OcctShape>;
        fn hlr_result_take_visible_iso(res: Pin<&mut OcctHlrResult>) -> UniquePtr<OcctShape>;

        fn hlr_result_take_hidden_sharp(res: Pin<&mut OcctHlrResult>) -> UniquePtr<OcctShape>;
        fn hlr_result_take_hidden_smooth(res: Pin<&mut OcctHlrResult>) -> UniquePtr<OcctShape>;
        fn hlr_result_take_hidden_sewn(res: Pin<&mut OcctHlrResult>) -> UniquePtr<OcctShape>;
        fn hlr_result_take_hidden_outline(res: Pin<&mut OcctHlrResult>) -> UniquePtr<OcctShape>;
        fn hlr_result_take_hidden_iso(res: Pin<&mut OcctHlrResult>) -> UniquePtr<OcctShape>;

        // Hidden Line Removal
        fn hlr_project(shape: &OcctShape, camera: &HlrCamera) -> Result<UniquePtr<OcctHlrResult>>;

        // Shape-to-Shape Extrema (BRepExtrema_DistShapeShape)
        fn extrema_dist_shape_shape(
            s1: &OcctShape,
            s2: &OcctShape,
            deflection: f64,
            parallel: bool,
        ) -> Result<ExtremaResult>;

        fn extrema_support_on_shape1(
            s1: &OcctShape,
            s2: &OcctShape,
            solution_index_1based: i32,
            deflection: f64,
        ) -> Result<UniquePtr<OcctShape>>;

        fn extrema_support_on_shape2(
            s1: &OcctShape,
            s2: &OcctShape,
            solution_index_1based: i32,
            deflection: f64,
        ) -> Result<UniquePtr<OcctShape>>;

        // 2D Geometric Constraint Solvers (Geom2dGcc_*)
        fn gcc_lin2d_2tan_curves(
            c1: &OcctGeom2dCurve,
            qual1: u8,
            c2: &OcctGeom2dCurve,
            qual2: u8,
            tol_ang: f64,
        ) -> Result<Vec<GccLine2dSolution>>;

        fn gcc_lin2d_2tan_curve_point(
            c1: &OcctGeom2dCurve,
            qual1: u8,
            pt: &[f64; 2],
            tol_ang: f64,
        ) -> Result<Vec<GccLine2dSolution>>;

        fn gcc_circ2d_2tan_rad_curves(
            c1: &OcctGeom2dCurve,
            qual1: u8,
            c2: &OcctGeom2dCurve,
            qual2: u8,
            radius: f64,
            tol: f64,
        ) -> Result<Vec<GccCirc2dSolution>>;

        fn gcc_circ2d_2tan_rad_curve_point(
            c1: &OcctGeom2dCurve,
            qual1: u8,
            pt: &[f64; 2],
            radius: f64,
            tol: f64,
        ) -> Result<Vec<GccCirc2dSolution>>;

        fn gcc_circ2d_2tan_rad_points(
            p1: &[f64; 2],
            p2: &[f64; 2],
            radius: f64,
            tol: f64,
        ) -> Result<Vec<GccCirc2dSolution>>;

        fn gcc_circ2d_3tan_curves(
            c1: &OcctGeom2dCurve,
            qual1: u8,
            c2: &OcctGeom2dCurve,
            qual2: u8,
            c3: &OcctGeom2dCurve,
            qual3: u8,
            tol: f64,
            param1: f64,
            param2: f64,
            param3: f64,
        ) -> Result<Vec<GccCirc2dSolution>>;

        fn gcc_circ2d_3tan_2curves_point(
            c1: &OcctGeom2dCurve,
            qual1: u8,
            c2: &OcctGeom2dCurve,
            qual2: u8,
            pt: &[f64; 2],
            tol: f64,
            param1: f64,
            param2: f64,
        ) -> Result<Vec<GccCirc2dSolution>>;

        fn gcc_circ2d_3tan_1curve_2points(
            c1: &OcctGeom2dCurve,
            qual1: u8,
            pt1: &[f64; 2],
            pt2: &[f64; 2],
            tol: f64,
            param1: f64,
        ) -> Result<Vec<GccCirc2dSolution>>;

        fn gcc_circ2d_3tan_3points(
            pt1: &[f64; 2],
            pt2: &[f64; 2],
            pt3: &[f64; 2],
            tol: f64,
        ) -> Result<Vec<GccCirc2dSolution>>;

        // Meshing & Triangulation Extraction
        fn mesh_incremental(
            shape: &OcctShape,
            lin_deflection: f64,
            is_relative: bool,
            ang_deflection: f64,
            parallel: bool,
        ) -> Result<()>;

        fn mesh_has_triangulation(
            shape: &OcctShape,
            lin_deflection: f64,
            check_free_edges: bool,
        ) -> bool;

        fn mesh_clean_triangulation(shape: &OcctShape, force: bool);

        fn face_get_triangulation(face: &OcctShape) -> Result<UniquePtr<OcctTriangulation>>;

        fn triangulation_extract(
            tri: &OcctTriangulation,
            compute_normals: bool,
        ) -> Result<TriangulationData>;

        fn face_extract_triangulation(
            face: &OcctShape,
            apply_location: bool,
            orient_triangles: bool,
            compute_normals: bool,
        ) -> Result<TriangulationData>;

        fn shape_extract_triangulation(
            shape: &OcctShape,
            lin_deflection: f64,
            is_relative: bool,
            ang_deflection: f64,
            parallel: bool,
            compute_normals: bool,
        ) -> Result<TriangulationData>;

        // BRep Font Helpers (Font_BRepFont / StdPrs_BRepFont)
        fn font_render_text_by_name(
            font_name: &str,
            font_aspect: u8,
            size: f64,
            text: &str,
            h_align: u8,
            v_align: u8,
            composite_curve_mode: bool,
        ) -> Result<UniquePtr<OcctShape>>;

        fn font_render_text_by_path(
            font_path: &str,
            face_id: i32,
            size: f64,
            text: &str,
            h_align: u8,
            v_align: u8,
            composite_curve_mode: bool,
        ) -> Result<UniquePtr<OcctShape>>;

        fn font_render_glyph_by_path(
            font_path: &str,
            face_id: i32,
            size: f64,
            codepoint: u32,
            composite_curve_mode: bool,
        ) -> Result<UniquePtr<OcctShape>>;

        fn font_metrics_by_path(font_path: &str, face_id: i32, size: f64) -> Result<FontMetrics>;

        fn font_metrics_by_name(font_name: &str, font_aspect: u8, size: f64)
            -> Result<FontMetrics>;
    }
}

/// `GccEnt_Position` constants for `Geom2dGcc_*` solvers.
pub mod gcc_position {
    pub const UNQUALIFIED: u8 = 0;
    pub const ENCLOSING: u8 = 1;
    pub const ENCLOSED: u8 = 2;
    pub const OUTSIDE: u8 = 3;
    pub const NO_QUALIFIER: u8 = 4;
}

/// `BRepExtrema_SupportType` constants.
pub mod extrema_support {
    pub const IS_VERTEX: u8 = 0;
    pub const IS_ON_EDGE: u8 = 1;
    pub const IS_IN_FACE: u8 = 2;
}

/// `Font_FontAspect` constants for BRep font rendering.
pub mod font_aspect {
    pub const REGULAR: u8 = 0;
    pub const BOLD: u8 = 1;
    pub const ITALIC: u8 = 2;
    pub const BOLD_ITALIC: u8 = 3;
}

/// Text alignment constants for `StdPrs_BRepTextBuilder`.
pub mod text_align {
    pub const H_LEFT: u8 = 0;
    pub const H_CENTER: u8 = 1;
    pub const H_RIGHT: u8 = 2;

    pub const V_BOTTOM: u8 = 0;
    pub const V_CENTER: u8 = 1;
    pub const V_TOP: u8 = 2;
    pub const V_TOP_FIRST_LINE: u8 = 3;
}

impl Default for ffi::HlrCamera {
    fn default() -> Self {
        Self {
            origin: [0.0, 0.0, 0.0],
            dir: [0.0, 0.0, 1.0],
            x_dir: [1.0, 0.0, 0.0],
            focus: 0.0,
            nb_iso: 0,
            build_3d_curves: true,
            curve_3d_tol: 1e-6,
        }
    }
}

/// Ergonomic Rust container unpacked from `OcctHlrResult`.
pub struct HlrResult {
    pub visible_sharp: cxx::UniquePtr<crate::common::ffi::OcctShape>,
    pub visible_smooth: cxx::UniquePtr<crate::common::ffi::OcctShape>,
    pub visible_sewn: cxx::UniquePtr<crate::common::ffi::OcctShape>,
    pub visible_outline: cxx::UniquePtr<crate::common::ffi::OcctShape>,
    pub visible_iso: cxx::UniquePtr<crate::common::ffi::OcctShape>,
    pub hidden_sharp: cxx::UniquePtr<crate::common::ffi::OcctShape>,
    pub hidden_smooth: cxx::UniquePtr<crate::common::ffi::OcctShape>,
    pub hidden_sewn: cxx::UniquePtr<crate::common::ffi::OcctShape>,
    pub hidden_outline: cxx::UniquePtr<crate::common::ffi::OcctShape>,
    pub hidden_iso: cxx::UniquePtr<crate::common::ffi::OcctShape>,
}

impl HlrResult {
    pub fn from_raw(mut raw: cxx::UniquePtr<ffi::OcctHlrResult>) -> Self {
        let Some(mut pinned) = raw.as_mut() else {
            return Self {
                visible_sharp: cxx::UniquePtr::null(),
                visible_smooth: cxx::UniquePtr::null(),
                visible_sewn: cxx::UniquePtr::null(),
                visible_outline: cxx::UniquePtr::null(),
                visible_iso: cxx::UniquePtr::null(),
                hidden_sharp: cxx::UniquePtr::null(),
                hidden_smooth: cxx::UniquePtr::null(),
                hidden_sewn: cxx::UniquePtr::null(),
                hidden_outline: cxx::UniquePtr::null(),
                hidden_iso: cxx::UniquePtr::null(),
            };
        };
        Self {
            visible_sharp: ffi::hlr_result_take_visible_sharp(pinned.as_mut()),
            visible_smooth: ffi::hlr_result_take_visible_smooth(pinned.as_mut()),
            visible_sewn: ffi::hlr_result_take_visible_sewn(pinned.as_mut()),
            visible_outline: ffi::hlr_result_take_visible_outline(pinned.as_mut()),
            visible_iso: ffi::hlr_result_take_visible_iso(pinned.as_mut()),
            hidden_sharp: ffi::hlr_result_take_hidden_sharp(pinned.as_mut()),
            hidden_smooth: ffi::hlr_result_take_hidden_smooth(pinned.as_mut()),
            hidden_sewn: ffi::hlr_result_take_hidden_sewn(pinned.as_mut()),
            hidden_outline: ffi::hlr_result_take_hidden_outline(pinned.as_mut()),
            hidden_iso: ffi::hlr_result_take_hidden_iso(pinned),
        }
    }
}
