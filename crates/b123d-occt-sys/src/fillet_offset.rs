//! `cxx` FFI bridge for OCCT 8.0.2 fillets, chamfers, 2D fillets/chamfers,
//! hollowing (`MakeThickSolid`), 2D/3D offsets, pipe & pipe-shell sweeps,
//! lofting (`ThruSections`), draft angles, `ShapeFix`, and `ShapeAnalysis`.

#[allow(clippy::too_many_arguments)]
#[cxx::bridge(namespace = "b123d::occt")]
pub mod ffi {
    /// Configuration for `BRepOffsetAPI_MakePipeShell`.
    #[derive(Debug, Clone, Copy)]
    pub struct PipeShellOptions {
        /// Sweep trihedron mode:
        /// `0 = CorrectedFrenet`, `1 = Frenet`, `2 = Discrete`, `3 = FixedAx2`,
        /// `4 = BiNormal`, `5 = SpineSupport`, `6 = AuxSpine`.
        pub mode: u8,
        /// Direction for `BiNormal` (mode 4) or Z-axis for `FixedAx2` (mode 3).
        pub binormal_or_dir: [f64; 3],
        /// Origin for `FixedAx2` (mode 3).
        pub ax2_origin: [f64; 3],
        /// X-direction for `FixedAx2` (mode 3).
        pub ax2_xdir: [f64; 3],
        /// For `AuxSpine` (mode 6): curvilinear equivalence flag.
        pub curvilinear_equivalence: bool,
        /// For `AuxSpine` (mode 6): `BRepFill_TypeOfContact` (`0 = NoContact`, `1 = Contact`, `2 = ContactOnBorder`).
        pub keep_contact: u8,
        /// `BRepBuilderAPI_TransitionMode`: `0 = Transformed`, `1 = RightCorner`, `2 = RoundCorner`.
        pub transition_mode: u8,
        /// Translate section into contact with spine (`Add(..., WithContact, ...)`).
        pub with_contact: bool,
        /// Rotate section orthogonal to spine tangent (`Add(..., ..., WithCorrection)`).
        pub with_correction: bool,
        /// Call `MakeSolid()` after `Build()`.
        pub make_solid: bool,
        /// Attempt C1 approximation (`SetForceApproxC1`).
        pub force_approx_c1: bool,
        /// Maximum V degree (`<= 0` leaves OCCT default).
        pub max_degree: i32,
        /// Maximum V segments (`<= 0` leaves OCCT default).
        pub max_segments: i32,
        /// 3D tolerance (`<= 0.0` leaves OCCT default `1e-4`).
        pub tol_3d: f64,
        /// Boundary tolerance (`<= 0.0` leaves OCCT default `1e-4`).
        pub bound_tol: f64,
        /// Angular tolerance (`<= 0.0` leaves OCCT default `1e-2`).
        pub tol_angular: f64,
    }

    /// Configuration for `BRepOffsetAPI_ThruSections` (loft).
    #[derive(Debug, Clone, Copy)]
    pub struct ThruSectionsOptions {
        /// Build a solid (`true`) or shell (`false`).
        pub is_solid: bool,
        /// Ruled surfaces between consecutive sections (`true`) or smoothed (`false`).
        pub ruled: bool,
        /// 3D approximation precision (`<= 0.0` uses `1e-6`).
        pub pres3d: f64,
        /// Enable wire origin/orientation compatibility adjustment (`CheckCompatibility`).
        pub check_compatibility: bool,
        /// Enable smoothing approximation (`SetSmoothing`).
        pub use_smoothing: bool,
        /// `GeomAbs_Shape` continuity: `0=C0, 1=G1, 2=C1, 3=G2, 4=C2, 5=C3, 6=CN`.
        pub continuity: u8,
        /// `Approx_ParametrizationType`: `0=ChordLength, 1=Centripetal, 2=IsoParametric`.
        pub par_type: u8,
        /// Maximum U degree (`<= 0` leaves OCCT default).
        pub max_degree: i32,
        /// Allow mutating input profiles (`SetMutableInput`).
        pub mutable_input: bool,
    }

    /// Endpoint UV coordinates returned by `ShapeAnalysis_Edge::BoundUV`.
    #[derive(Debug, Clone, Copy)]
    pub struct EdgeBoundUV {
        pub valid: bool,
        pub first_u: f64,
        pub first_v: f64,
        pub last_u: f64,
        pub last_v: f64,
    }

    /// Parameter bounds returned by `ShapeAnalysis_Edge::Curve3d` / `PCurve`.
    #[derive(Debug, Clone, Copy)]
    pub struct EdgeCurveRange {
        pub valid: bool,
        pub first: f64,
        pub last: f64,
    }

    unsafe extern "C++" {
        include!("b123d_occt/common.h");
        include!("b123d_occt/brep_algo.h");
        include!("b123d_occt/fillet_offset.h");

        type OcctShape = crate::common::ffi::OcctShape;
        type OcctGeom2dCurve = crate::common::ffi::OcctGeom2dCurve;
        type OcctAlgoResult = crate::brep_algo::ffi::OcctAlgoResult;

        // 3D Fillets & Chamfers (BRepFilletAPI_MakeFillet, BRepFilletAPI_MakeChamfer)
        fn fillet_constant(
            shape: &OcctShape,
            edges_compound: &OcctShape,
            radius: f64,
            fillet_shape: u8,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn fillet_linear(
            shape: &OcctShape,
            edges_compound: &OcctShape,
            r1: &[f64],
            r2: &[f64],
            fillet_shape: u8,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn fillet_variable_points(
            shape: &OcctShape,
            edges_compound: &OcctShape,
            offsets: &[u32],
            u_params: &[f64],
            radii: &[f64],
            fillet_shape: u8,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn chamfer_symmetric(
            shape: &OcctShape,
            edges_compound: &OcctShape,
            distance: f64,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn chamfer_two_distances(
            shape: &OcctShape,
            edges_compound: &OcctShape,
            faces_compound: &OcctShape,
            d1: f64,
            d2: f64,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn chamfer_distance_angle(
            shape: &OcctShape,
            edges_compound: &OcctShape,
            faces_compound: &OcctShape,
            distance: f64,
            angle_rad: f64,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        // 2D Planar Fillets & Chamfers (BRepFilletAPI_MakeFillet2d)
        fn fillet_2d(
            face: &OcctShape,
            vertices_compound: &OcctShape,
            radius: f64,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn chamfer_2d_distances(
            face: &OcctShape,
            edges1_compound: &OcctShape,
            edges2_compound: &OcctShape,
            d1: f64,
            d2: f64,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn chamfer_2d_distance_angle(
            face: &OcctShape,
            edges_compound: &OcctShape,
            vertices_compound: &OcctShape,
            distance: f64,
            angle_rad: f64,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        // Hollowing / ThickSolid & 2D/3D Offsets (BRepOffsetAPI_*)
        fn make_thick_solid_by_simple(
            shape: &OcctShape,
            offset: f64,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn make_thick_solid_by_join(
            shape: &OcctShape,
            closing_faces_compound: &OcctShape,
            offset: f64,
            tol: f64,
            mode: u8,
            intersection: bool,
            self_inter: bool,
            join_type: u8,
            remove_int_edges: bool,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn make_offset_2d_wire(
            wire_or_wires: &OcctShape,
            offset: f64,
            alt: f64,
            join_type: u8,
            is_open_result: bool,
            to_approx: bool,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn make_offset_2d_face(
            spine_face: &OcctShape,
            extra_wires: &OcctShape,
            offset: f64,
            alt: f64,
            join_type: u8,
            is_open_result: bool,
            to_approx: bool,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn make_offset_shape_by_simple(
            shape: &OcctShape,
            offset: f64,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn make_offset_shape_by_join(
            shape: &OcctShape,
            offset: f64,
            tol: f64,
            mode: u8,
            intersection: bool,
            self_inter: bool,
            join_type: u8,
            remove_int_edges: bool,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        // Pipe, PipeShell, ThruSections, DraftAngle (BRepOffsetAPI_*)
        fn make_pipe(
            spine_wire: &OcctShape,
            profile: &OcctShape,
            trihedron_mode: u8,
            force_approx_c1: bool,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn make_pipe_shell(
            spine_wire: &OcctShape,
            sections_compound: &OcctShape,
            aux_or_support: &OcctShape,
            opts: &PipeShellOptions,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn make_pipe_shell_at_vertices(
            spine_wire: &OcctShape,
            sections_compound: &OcctShape,
            locations_compound: &OcctShape,
            aux_or_support: &OcctShape,
            opts: &PipeShellOptions,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn make_thru_sections(
            sections_compound: &OcctShape,
            opts: &ThruSectionsOptions,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn make_draft_angle(
            shape: &OcctShape,
            faces_compound: &OcctShape,
            dir: &[f64; 3],
            angle_rad: f64,
            neutral_origin: &[f64; 3],
            neutral_normal: &[f64; 3],
            flag: bool,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        fn make_draft_angle_per_face(
            shape: &OcctShape,
            faces_compound: &OcctShape,
            angles_rad: &[f64],
            dir: &[f64; 3],
            neutral_origin: &[f64; 3],
            neutral_normal: &[f64; 3],
            flag: bool,
        ) -> Result<UniquePtr<OcctAlgoResult>>;

        // ShapeFix & ShapeAnalysis
        fn shape_fix_shape(
            shape: &OcctShape,
            precision: f64,
            min_tol: f64,
            max_tol: f64,
        ) -> Result<UniquePtr<OcctShape>>;

        fn shape_fix_wire(
            wire: &OcctShape,
            face: &OcctShape,
            precision: f64,
            closed_wire_mode: bool,
        ) -> Result<UniquePtr<OcctShape>>;

        fn shape_fix_face(
            face: &OcctShape,
            precision: f64,
            fix_orientation: bool,
            fix_small_area_wire: bool,
        ) -> Result<UniquePtr<OcctShape>>;

        fn shape_analysis_tolerance(shape: &OcctShape, mode: i32, shape_type: i32) -> Result<f64>;

        fn shape_analysis_over_tolerance(
            shape: &OcctShape,
            value: f64,
            shape_type: i32,
        ) -> Result<UniquePtr<OcctShape>>;

        fn shape_analysis_edge_has_curve3d(edge: &OcctShape) -> bool;
        fn shape_analysis_edge_is_closed3d(edge: &OcctShape) -> bool;
        fn shape_analysis_edge_has_pcurve(edge: &OcctShape, face: &OcctShape) -> bool;
        fn shape_analysis_edge_is_seam(edge: &OcctShape, face: &OcctShape) -> bool;
        fn shape_analysis_edge_bound_uv(edge: &OcctShape, face: &OcctShape) -> EdgeBoundUV;
        fn shape_analysis_edge_curve3d_range(edge: &OcctShape, orient: bool) -> EdgeCurveRange;
        fn shape_analysis_edge_pcurve(
            edge: &OcctShape,
            face: &OcctShape,
            orient: bool,
        ) -> Result<UniquePtr<OcctGeom2dCurve>>;
        fn shape_analysis_edge_pcurve_range(
            edge: &OcctShape,
            face: &OcctShape,
            orient: bool,
        ) -> EdgeCurveRange;
    }
}

/// `ChFi3d_FilletShape` constants.
pub mod fillet_shape {
    pub const RATIONAL: u8 = 0;
    pub const QUASI_ANGULAR: u8 = 1;
    pub const POLYNOMIAL: u8 = 2;
}

/// `GeomAbs_JoinType` constants.
pub mod join_type {
    pub const ARC: u8 = 0;
    pub const TANGENT: u8 = 1;
    pub const INTERSECTION: u8 = 2;
}

/// `BRepOffset_Mode` constants.
pub mod offset_mode {
    pub const SKIN: u8 = 0;
    pub const PIPE: u8 = 1;
    pub const RECTO_VERSO: u8 = 2;
}

/// `PipeShellOptions::mode` constants.
pub mod pipe_shell_mode {
    pub const CORRECTED_FRENET: u8 = 0;
    pub const FRENET: u8 = 1;
    pub const DISCRETE: u8 = 2;
    pub const FIXED_AX2: u8 = 3;
    pub const BINORMAL: u8 = 4;
    pub const SPINE_SUPPORT: u8 = 5;
    pub const AUX_SPINE: u8 = 6;
}

/// `BRepBuilderAPI_TransitionMode` constants.
pub mod transition_mode {
    pub const TRANSFORMED: u8 = 0;
    pub const RIGHT_CORNER: u8 = 1;
    pub const ROUND_CORNER: u8 = 2;
}

/// `BRepFill_TypeOfContact` constants for auxiliary spine sweeps.
pub mod contact_type {
    pub const NO_CONTACT: u8 = 0;
    pub const CONTACT: u8 = 1;
    pub const CONTACT_ON_BORDER: u8 = 2;
}

impl Default for ffi::PipeShellOptions {
    fn default() -> Self {
        Self {
            mode: pipe_shell_mode::CORRECTED_FRENET,
            binormal_or_dir: [0.0, 0.0, 1.0],
            ax2_origin: [0.0, 0.0, 0.0],
            ax2_xdir: [1.0, 0.0, 0.0],
            curvilinear_equivalence: true,
            keep_contact: contact_type::NO_CONTACT,
            transition_mode: transition_mode::TRANSFORMED,
            with_contact: false,
            with_correction: false,
            make_solid: true,
            force_approx_c1: false,
            max_degree: 0,
            max_segments: 0,
            tol_3d: 0.0,
            bound_tol: 0.0,
            tol_angular: 0.0,
        }
    }
}

impl Default for ffi::ThruSectionsOptions {
    fn default() -> Self {
        Self {
            is_solid: true,
            ruled: false,
            pres3d: 1e-6,
            check_compatibility: true,
            use_smoothing: false,
            continuity: 2, // GeomAbs_C1
            par_type: 0,   // Approx_ChordLength
            max_degree: 0,
            mutable_input: false,
        }
    }
}
