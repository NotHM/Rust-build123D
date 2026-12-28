//! `cxx` FFI bridge for OCCT 8.0.2 XCAF/XDE document management and CAD I/O:
//! STEP (`STEPCAFControl_*`), IGES (`IGESControl_*`), STL (`StlAPI_*`),
//! ASCII BREP (`BRepTools`), Binary BREP (`BinTools`), and glTF/GLB
//! (`RWGltf_CafWriter`).

#[allow(clippy::too_many_arguments)]
#[cxx::bridge(namespace = "b123d::occt")]
pub mod ffi {
    /// Options for `STEPCAFControl_Writer`.
    #[derive(Debug, Clone)]
    pub struct StepWriteOptions {
        /// STEP application protocol schema (e.g. `"AP214CD"`, `"AP214IS"`, `"AP242DIS"`).
        pub schema: String,
        /// STEP length unit string (e.g. `"MM"`, `"M"`, `"IN"`, `"CM"`, `"FT"`, `"UM"`).
        pub unit: String,
        /// Write parametric surface curves (`write.surfacecurve.mode`).
        pub write_pcurves: bool,
        /// Precision mode (`-1 = Least`, `0 = Average`, `1 = Greatest`, `2 = Session`).
        pub precision_mode: i32,
        pub color_mode: bool,
        pub name_mode: bool,
        pub layer_mode: bool,
        pub props_mode: bool,
        /// Optional STEP header `FILE_NAME` name (empty skips setting).
        pub header_name: String,
        /// Optional ISO-8601 timestamp string (empty leaves default).
        pub header_timestamp: String,
        /// Originating system identifier (empty defaults to `"build123d"`).
        pub originating_system: String,
    }

    /// Options for `STEPCAFControl_Reader`.
    #[derive(Debug, Clone, Copy)]
    pub struct StepReadOptions {
        pub color_mode: bool,
        pub name_mode: bool,
        pub layer_mode: bool,
        pub props_mode: bool,
    }

    /// Metadata for a single node encountered during XCAF assembly traversal.
    #[derive(Debug, Clone)]
    pub struct XcafNodeInfo {
        /// Canonical `TDF_Tool::Entry` string for this label (e.g. `"0:1:1:1"`).
        pub entry: String,
        /// Parent label entry string (empty for top-level / free shapes).
        pub parent_entry: String,
        /// Prototype label entry string when `is_reference` is true, else same as `entry`.
        pub referred_entry: String,
        /// Name extracted from `TDataStd_Name`.
        pub name: String,
        pub is_assembly: bool,
        pub is_reference: bool,
        pub has_color: bool,
        /// Linear RGBA color `[r, g, b, a]` in `[0.0, 1.0]`.
        pub color_rgba: [f32; 4],
        /// First assigned layer name (empty if none).
        pub layer: String,
        /// Row-major 3x4 affine transformation from `TopLoc_Location`.
        pub location_3x4: [f64; 12],
    }

    /// Options for `RWGltf_CafWriter`.
    #[derive(Debug, Clone, Copy)]
    pub struct GltfWriteOptions {
        /// `true` for binary `.glb`, `false` for `.gltf` + `.bin`.
        pub binary: bool,
        /// Enable multithreaded export (`SetParallel`).
        pub parallel: bool,
        /// Export UV coordinates even without mapped textures (`SetForcedUVExport`).
        pub forced_uv_export: bool,
        /// Merge faces within each part (`SetMergeFaces`).
        pub merge_faces: bool,
        /// Embed textures inside `.glb` (`SetToEmbedTexturesInGlb`).
        pub embed_textures_in_glb: bool,
    }

    unsafe extern "C++" {
        include!("b123d_occt/common.h");
        include!("b123d_occt/xcaf_io.h");

        type OcctShape = crate::common::ffi::OcctShape;
        type OcctXcafDoc = crate::common::ffi::OcctXcafDoc;

        // XCAF / XDE Document Management
        fn xcaf_doc_create(
            unit_scale_meters: f64,
            auto_naming: bool,
        ) -> Result<UniquePtr<OcctXcafDoc>>;

        fn xcaf_doc_get_length_unit_meters(doc: &OcctXcafDoc) -> f64;

        fn xcaf_doc_add_shape(
            doc: Pin<&mut OcctXcafDoc>,
            shape: &OcctShape,
            make_assembly: bool,
        ) -> Result<String>;

        fn xcaf_doc_add_component(
            doc: Pin<&mut OcctXcafDoc>,
            parent_entry: &str,
            shape: &OcctShape,
            expand_compound: bool,
        ) -> Result<String>;

        fn xcaf_doc_add_component_ref(
            doc: Pin<&mut OcctXcafDoc>,
            parent_entry: &str,
            referred_entry: &str,
            location_3x4: &[f64; 12],
        ) -> Result<String>;

        fn xcaf_doc_add_sub_shape(
            doc: Pin<&mut OcctXcafDoc>,
            parent_entry: &str,
            sub_shape: &OcctShape,
        ) -> Result<String>;

        fn xcaf_doc_set_name(
            doc: Pin<&mut OcctXcafDoc>,
            label_entry: &str,
            name: &str,
        ) -> Result<()>;

        fn xcaf_doc_set_color_rgba(
            doc: Pin<&mut OcctXcafDoc>,
            label_entry: &str,
            rgba: &[f32; 4],
            color_type: u8,
        ) -> Result<()>;

        fn xcaf_doc_set_layer(
            doc: Pin<&mut OcctXcafDoc>,
            label_entry: &str,
            layer_name: &str,
        ) -> Result<()>;

        fn xcaf_doc_update_assemblies(doc: Pin<&mut OcctXcafDoc>) -> Result<()>;

        fn xcaf_doc_traverse(doc: &OcctXcafDoc) -> Result<Vec<XcafNodeInfo>>;

        fn xcaf_doc_get_shape(doc: &OcctXcafDoc, label_entry: &str)
            -> Result<UniquePtr<OcctShape>>;

        fn xcaf_doc_get_one_shape(doc: &OcctXcafDoc) -> Result<UniquePtr<OcctShape>>;

        // STEP (STEPCAFControl_Reader / STEPCAFControl_Writer)
        fn step_read_file(path: &str, opts: &StepReadOptions) -> Result<UniquePtr<OcctXcafDoc>>;

        fn step_read_bytes(
            data: &[u8],
            stream_name: &str,
            opts: &StepReadOptions,
        ) -> Result<UniquePtr<OcctXcafDoc>>;

        fn step_write_file(doc: &OcctXcafDoc, path: &str, opts: &StepWriteOptions) -> Result<()>;

        fn step_write_bytes(doc: &OcctXcafDoc, opts: &StepWriteOptions) -> Result<Vec<u8>>;

        // IGES (IGESControl_Reader / IGESControl_Writer)
        fn iges_read_file(path: &str, read_only_visible: bool) -> Result<UniquePtr<OcctShape>>;

        fn iges_write_file(
            shape: &OcctShape,
            path: &str,
            unit: &str,
            brep_mode: bool,
        ) -> Result<()>;

        fn iges_write_bytes(shape: &OcctShape, unit: &str, brep_mode: bool) -> Result<Vec<u8>>;

        // STL (StlAPI_Reader / StlAPI_Writer)
        fn stl_read_file(path: &str) -> Result<UniquePtr<OcctShape>>;

        fn stl_read_bytes(data: &[u8]) -> Result<UniquePtr<OcctShape>>;

        fn stl_write_file(shape: &OcctShape, path: &str, ascii_mode: bool) -> Result<()>;

        fn stl_write_bytes(shape: &OcctShape, ascii_mode: bool) -> Result<Vec<u8>>;

        // ASCII BREP (BRepTools::Read / Write)
        fn brep_read_file(path: &str) -> Result<UniquePtr<OcctShape>>;

        fn brep_read_bytes(data: &[u8]) -> Result<UniquePtr<OcctShape>>;

        fn brep_write_file(
            shape: &OcctShape,
            path: &str,
            with_triangles: bool,
            with_normals: bool,
            version: i32,
        ) -> Result<()>;

        fn brep_write_bytes(
            shape: &OcctShape,
            with_triangles: bool,
            with_normals: bool,
            version: i32,
        ) -> Result<Vec<u8>>;

        // Binary BREP (BinTools::Read / Write)
        fn bin_read_file(path: &str) -> Result<UniquePtr<OcctShape>>;

        fn bin_read_bytes(data: &[u8]) -> Result<UniquePtr<OcctShape>>;

        fn bin_write_file(
            shape: &OcctShape,
            path: &str,
            with_triangles: bool,
            with_normals: bool,
            version: i32,
        ) -> Result<()>;

        fn bin_write_bytes(
            shape: &OcctShape,
            with_triangles: bool,
            with_normals: bool,
            version: i32,
        ) -> Result<Vec<u8>>;

        // glTF / GLB (RWGltf_CafWriter)
        fn gltf_write_file(doc: &OcctXcafDoc, path: &str, opts: &GltfWriteOptions) -> Result<()>;
    }
}

/// `XCAFDoc_ColorType` constants for `xcaf_doc_set_color_rgba`.
pub mod xcaf_color_type {
    pub const GEN: u8 = 0;
    pub const SURF: u8 = 1;
    pub const CURV: u8 = 2;
}

impl Default for ffi::StepWriteOptions {
    fn default() -> Self {
        Self {
            schema: "AP214IS".to_string(),
            unit: "MM".to_string(),
            write_pcurves: true,
            precision_mode: 0,
            color_mode: true,
            name_mode: true,
            layer_mode: true,
            props_mode: true,
            header_name: String::new(),
            header_timestamp: String::new(),
            originating_system: "build123d".to_string(),
        }
    }
}

impl Default for ffi::StepReadOptions {
    fn default() -> Self {
        Self {
            color_mode: true,
            name_mode: true,
            layer_mode: true,
            props_mode: true,
        }
    }
}

impl Default for ffi::GltfWriteOptions {
    fn default() -> Self {
        Self {
            binary: false,
            parallel: true,
            forced_uv_export: true,
            merge_faces: false,
            embed_textures_in_glb: true,
        }
    }
}
