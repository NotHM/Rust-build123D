//! `cxx` FFI bridge for OCCT 8.0.2 Boolean / BOP algorithms, solid point
//! classification, line/curve-surface intersections, and feature prisms.

#[allow(clippy::too_many_arguments)]
#[cxx::bridge(namespace = "b123d::occt")]
pub mod ffi {
    /// Options for Boolean / General Fuse / Splitter operations.
    #[derive(Debug, Clone, Copy)]
    pub struct BoolOpOptions {
        /// Fuzzy tolerance (`<= 0.0` uses OCCT default precision).
        pub fuzzy_value: f64,
        /// Enable OCCT parallel execution (`SetRunParallel`).
        pub parallel: bool,
        /// Non-destructive input mode (`SetNonDestructive`).
        pub non_destructive: bool,
        /// Gluing mode: `0 = Off`, `1 = Shift`, `2 = Full` (`BOPAlgo_GlueEnum`).
        pub glue_mode: u8,
        /// Call `SimplifyResult(true, true)` after `Build()`.
        pub simplify_result: bool,
        /// Collect `BRepTools_History` (`SetToFillHistory`).
        pub fill_history: bool,
        /// Check input solids for inverted orientation (`SetCheckInverted`).
        pub check_inverted: bool,
    }

    /// A single hit returned by `BRepIntCurveSurface_Inter`.
    #[derive(Debug, Clone, Copy)]
    pub struct CurveSurfaceHit {
        /// 3D intersection point coordinates `[x, y, z]`.
        pub point: [f64; 3],
        /// Surface `U` parameter on the intersected face.
        pub u: f64,
        /// Surface `V` parameter on the intersected face.
        pub v: f64,
        /// Curve `W` parameter on the intersecting line/curve.
        pub w: f64,
        /// `TopAbs_State`: `0 = IN`, `1 = OUT`, `2 = ON`, `3 = UNKNOWN`.
        pub state: u8,
        /// `IntCurveSurface_TransitionOnCurve`: `0 = Tangent`, `1 = In`, `2 = Out`.
        pub transition: u8,
        /// 0-based index of the intersected face in `TopExp::MapShapes(shape, TopAbs_FACE)` (or `-1`).
        pub face_index: i32,
    }

    unsafe extern "C++" {
        include!("b123d_occt/common.h");
        include!("b123d_occt/brep_algo.h");

        type OcctShape = crate::common::ffi::OcctShape;
        type OcctGeomCurve = crate::common::ffi::OcctGeomCurve;
        type OcctBRepHistory = crate::common::ffi::OcctBRepHistory;

        /// Opaque result holder pairing an output `OcctShape` with its optional `OcctBRepHistory`.
        type OcctAlgoResult;

        fn algo_result_take_shape(res: Pin<&mut OcctAlgoResult>) -> UniquePtr<OcctShape>;
        fn algo_result_take_history(res: Pin<&mut OcctAlgoResult>) -> UniquePtr<OcctBRepHistory>;
        fn algo_result_has_shape(res: &OcctAlgoResult) -> bool;
        fn algo_result_has_history(res: &OcctAlgoResult) -> bool;

        // Two-shape Boolean & Section operations
        fn brep_fuse(
            arg: &OcctShape,
            tool: &OcctShape,
            opts: &BoolOpOptions,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn brep_cut(
            arg: &OcctShape,
            tool: &OcctShape,
            opts: &BoolOpOptions,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn brep_common(
            arg: &OcctShape,
            tool: &OcctShape,
            opts: &BoolOpOptions,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn brep_section(
            arg: &OcctShape,
            tool: &OcctShape,
            approx: bool,
            compute_pcurve_on_1: bool,
            compute_pcurve_on_2: bool,
            opts: &BoolOpOptions,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn brep_section_plane(
            arg: &OcctShape,
            plane_origin: &[f64; 3],
            plane_normal: &[f64; 3],
            approx: bool,
            opts: &BoolOpOptions,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        // Multi-argument Boolean, Splitter & BOPAlgo_Builder operations
        fn brep_splitter(
            objects_compound: &OcctShape,
            tools_compound: &OcctShape,
            opts: &BoolOpOptions,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn brep_fuse_many(
            args_compound: &OcctShape,
            tools_compound: &OcctShape,
            opts: &BoolOpOptions,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn brep_cut_many(
            args_compound: &OcctShape,
            tools_compound: &OcctShape,
            opts: &BoolOpOptions,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn brep_common_many(
            args_compound: &OcctShape,
            tools_compound: &OcctShape,
            opts: &BoolOpOptions,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn bop_general_fuse(
            args_compound: &OcctShape,
            opts: &BoolOpOptions,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn bop_builder_op(
            objects_compound: &OcctShape,
            tools_compound: &OcctShape,
            op: u8,
            opts: &BoolOpOptions,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        // Solid point classification (BRepClass3d_SolidClassifier)
        fn brep_classify_point_in_solid(
            solid: &OcctShape,
            point: &[f64; 3],
            tol: f64,
        ) -> Result<u8>;

        fn brep_classify_infinite_point(solid: &OcctShape, tol: f64) -> Result<u8>;

        // Line / Curve - Shape surface intersection (BRepIntCurveSurface_Inter)
        fn brep_intersect_line_shape(
            shape: &OcctShape,
            line_origin: &[f64; 3],
            line_dir: &[f64; 3],
            tol: f64,
        ) -> Result<Vec<CurveSurfaceHit>>;

        fn brep_intersect_curve_shape(
            shape: &OcctShape,
            curve: &OcctGeomCurve,
            tol: f64,
        ) -> Result<Vec<CurveSurfaceHit>>;

        // Feature prisms (BRepFeat_MakePrism, BRepFeat_MakeDPrism)
        fn brep_feat_make_prism(
            sbase: &OcctShape,
            pbase: &OcctShape,
            skface: &OcctShape,
            direction: &[f64; 3],
            fuse_mode: i32,
            modify: bool,
            length: f64,
            thru_all: bool,
            until_shape: &OcctShape,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn brep_feat_make_dprism(
            sbase: &OcctShape,
            pbase_face: &OcctShape,
            skface: &OcctShape,
            angle_rad: f64,
            fuse_mode: i32,
            modify: bool,
            height: f64,
            thru_all: bool,
            until_shape: &OcctShape,
        ) -> Result<UniquePtr<OcctAlgoResult>>;
    }
}

/// `BOPAlgo_GlueEnum` constants for `BoolOpOptions::glue_mode`.
pub mod glue_mode {
    pub const OFF: u8 = 0;
    pub const SHIFT: u8 = 1;
    pub const FULL: u8 = 2;
}

/// `BOPAlgo_Operation` constants for `bop_builder_op`.
pub mod bop_op {
    pub const COMMON: u8 = 0;
    pub const FUSE: u8 = 1;
    pub const CUT: u8 = 2;
    pub const CUT21: u8 = 3;
    pub const SECTION: u8 = 4;
}

/// `TopAbs_State` constants returned by solid classification and intersections.
pub mod top_abs_state {
    pub const IN: u8 = 0;
    pub const OUT: u8 = 1;
    pub const ON: u8 = 2;
    pub const UNKNOWN: u8 = 3;
}

impl Default for ffi::BoolOpOptions {
    fn default() -> Self {
        Self {
            fuzzy_value: 0.0,
            parallel: true,
            non_destructive: true,
            glue_mode: glue_mode::OFF,
            simplify_result: false,
            fill_history: true,
            check_inverted: true,
        }
    }
}

/// Ergonomic Rust wrapper unpacking an opaque `OcctAlgoResult`.
pub struct AlgoResult {
    pub shape: cxx::UniquePtr<crate::common::ffi::OcctShape>,
    pub history: cxx::UniquePtr<crate::common::ffi::OcctBRepHistory>,
}

impl AlgoResult {
    pub fn from_raw(mut raw: cxx::UniquePtr<ffi::OcctAlgoResult>) -> Self {
        let Some(mut pinned) = raw.as_mut() else {
            return Self {
                shape: cxx::UniquePtr::null(),
                history: cxx::UniquePtr::null(),
            };
        };
        let shape = ffi::algo_result_take_shape(pinned.as_mut());
        let history = ffi::algo_result_take_history(pinned);
        Self { shape, history }
    }
}
