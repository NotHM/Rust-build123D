//! CAD interchange I/O, persistence, and mesh-to-B-Rep conversion for `build123d-rs`.
//!
//! Covers STEP, IGES, BREP, STL, OBJ, glTF/GLB, 3MF, DXF, SVG import/export,
//! shape persistence, and `brep_from_stl`.
//!
//! # Acyclic Crate Role
//!
//! `b123d-io` sits above `b123d-builder`:
//!
//! - Depends on `b123d-occt-sys`, `b123d-core`, `b123d-topology`, and
//!   `b123d-builder`.
//! - Consumed by `b123d-viz` and the top-level `build123d` facade.
//! - Must not depend on `b123d-viz` or `build123d`.

pub mod brep_from_stl;
pub mod exporters_2d;
pub mod exporters_3d;
pub mod import_dxf;
pub mod importers;
pub mod mesher;
pub mod options;
pub mod persistence;

pub use brep_from_stl::{
    detect_primitives, detect_primitives_from_stl_bytes, detect_primitives_from_stl_file,
    detect_primitives_with_config, detect_primitives_with_index, solid_from_stl_bytes,
    solid_from_stl_file, BasicMeshIndex, CylinderPatch, DetectPrimitivesConfig,
    DetectPrimitivesResult, DetectedPatch, FaceSample, MeshData, MeshIndex, MeshIndexApi,
    PlanePatch, SpherePatch, Triangle,
};
pub use exporters_2d::{Drawing, DrawingOptions, ExportDXF, ExportSVG};
pub use exporters_3d::{
    create_xde, create_xde_from_nodes, export_brep, export_brep_bytes, export_brep_to_writer,
    export_gltf, export_gltf_nodes, export_iges, export_iges_bytes, export_obj, export_obj_bytes,
    export_obj_to_writer, export_step, export_step_bytes, export_step_nodes,
    export_step_nodes_bytes, export_step_to_writer, export_stl, export_stl_bytes,
    inject_gltf_materials, inject_gltf_materials_json,
};
pub use import_dxf::{
    import_dxf, import_dxf_bytes, import_dxf_reader, import_dxf_str, DxfImporter,
};
pub use importers::{
    import_brep, import_brep_bytes, import_iges, import_iges_with_visibility, import_step,
    import_step_bytes, import_step_bytes_with_options, import_step_document,
    import_step_document_bytes, import_step_with_options, import_stl, import_stl_bytes, import_svg,
    import_svg_str, import_svg_str_with_options, import_svg_with_options,
};
pub use mesher::{
    merge_coincident_vertices, mesh_to_shape, read_stl_bytes, write_stl_ascii, write_stl_binary,
    MeshObject, MeshProperties, Mesher,
};
pub use options::{
    BrepFormatOptions, ColorIndex, DotLength, DxfExportOptions, DxfVersion, ExportNode,
    GltfExportOptions, IgesExportOptions, ImportedDocument, ImportedNode, LineType,
    ObjExportOptions, ShapeExporter, ShapeImporter, StepExportOptions, StepImportOptions,
    StepSchema, StlExportOptions, StlFormat, SvgColorPolicy, SvgImportOptions, SvgOptions,
    ThreeMfMetadata, ThreeMfOptions,
};
pub use persistence::{
    apply_metadata, deserialize_location, deserialize_shape, extract_metadata, from_bytes,
    load_brep_binary, load_with_metadata, save_brep_binary, save_brep_binary_with_options,
    save_with_metadata, serialize_location, serialize_shape, serialize_shape_with_options,
    to_bytes, to_bytes_with_options, PersistedJoint, PersistedJointKind, ShapeMetadata,
    ShapeMetadataEnvelope,
};
