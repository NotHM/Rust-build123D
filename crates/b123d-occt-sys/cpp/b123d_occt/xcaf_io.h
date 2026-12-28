#pragma once

// OCCT 8.0.2 bridge header: XCAF/XDE document management, STEP (AP214/AP242),
// IGES, STL, ASCII BREP (BRepTools), Binary BREP (BinTools), and glTF/GLB
// (RWGltf_CafWriter) import & export.
//
// Wave 0B implementation note (xcaf_io.cc):
//   - Include "b123d_occt/xcaf_io.h" AND "b123d-occt-sys/src/xcaf_io.rs.h"
//     for full definitions of StepWriteOptions, StepReadOptions, XcafNodeInfo,
//     and GltfWriteOptions.
//   - OCCT 8.0.2 API notes:
//     * Create XCAF docs via `new TDocStd_Document("XmlOcaf")` +
//       `XCAFApp_Application::GetApplication()->InitDocument(doc)` (do NOT call
//       NewDocument, which leaks open documents in the global application).
//     * Use `TDF_Tool::Entry(label, ascii_str)` / `TDF_Tool::Label(doc->Main().Data(), entry, label)`
//       for portable string-keyed label handles across FFI.
//     * RWGltf_CafWriter::Perform(doc, fileInfoMap, Message_ProgressRange()) has NO
//       default for theProgress — pass Message_ProgressRange() explicitly!
//       Also use NCollection_IndexedDataMap<TCollection_AsciiString, TCollection_AsciiString>.
//     * StlAPI_Writer uses `writer.ASCIIMode() = ascii_mode;` (reference getter,
//       NOT SetASCIIMode in C++).
//     * STEPCAFControl_Writer supports Write(const char*) and WriteStream(std::ostream&).
//     * STEPCAFControl_Reader supports ReadFile(const char*) and ReadStream(name, std::istream&).
//     * BRepTools::Write / BinTools::Write support both file path and std::ostream with
//       (withTriangles, withNormals, FormatVersion, Message_ProgressRange()).

#include "b123d_occt/common.h"
#include "rust/cxx.h"

#include <array>
#include <cstdint>
#include <memory>

namespace b123d::occt {

// Forward declarations of cxx-generated POD shared structs (defined in xcaf_io.rs.h).
struct StepWriteOptions;
struct StepReadOptions;
struct XcafNodeInfo;
struct GltfWriteOptions;

// -----------------------------------------------------------------------------
// XCAF / XDE Document Management (TDocStd_Document + XCAFDoc_DocumentTool)
// Labels are identified across FFI by OCCT's canonical TDF_Tool entry strings
// (e.g. "0:1:1:1").
// -----------------------------------------------------------------------------

// unit_scale_meters: document length unit in meters (e.g. 0.001 for MM, 1.0 for M, 0.0254 for IN).
std::unique_ptr<OcctXcafDoc> xcaf_doc_create(
    double unit_scale_meters,
    bool auto_naming);

double xcaf_doc_get_length_unit_meters(const OcctXcafDoc& doc);

// Adds a free/top-level shape to the XCAF document; returns its TDF_Label entry string.
rust::String xcaf_doc_add_shape(
    OcctXcafDoc& doc,
    const OcctShape& shape,
    bool make_assembly);

// Adds a child component under parent_entry; resolves reference labels automatically.
rust::String xcaf_doc_add_component(
    OcctXcafDoc& doc,
    rust::Str parent_entry,
    const OcctShape& shape,
    bool expand_compound);

// Adds a located reference to an existing prototype label under parent_entry.
// location_3x4 is row-major [r00,r01,r02,tx, r10,r11,r12,ty, r20,r21,r22,tz].
rust::String xcaf_doc_add_component_ref(
    OcctXcafDoc& doc,
    rust::Str parent_entry,
    rust::Str referred_entry,
    const std::array<double, 12>& location_3x4);

// Registers a sub-shape (e.g. solid/face/edge) under parent_entry for per-subshape color/name.
rust::String xcaf_doc_add_sub_shape(
    OcctXcafDoc& doc,
    rust::Str parent_entry,
    const OcctShape& sub_shape);

// Sets TDataStd_Name on label_entry (and on its referred prototype label if it is a reference).
void xcaf_doc_set_name(
    OcctXcafDoc& doc,
    rust::Str label_entry,
    rust::Str name);

// Sets RGBA color (components in [0.0, 1.0]) on label_entry.
// color_type: 0 = XCAFDoc_ColorGen, 1 = XCAFDoc_ColorSurf, 2 = XCAFDoc_ColorCurv.
void xcaf_doc_set_color_rgba(
    OcctXcafDoc& doc,
    rust::Str label_entry,
    const std::array<float, 4>& rgba,
    std::uint8_t color_type);

// Assigns label_entry to the named layer via XCAFDoc_LayerTool.
void xcaf_doc_set_layer(
    OcctXcafDoc& doc,
    rust::Str label_entry,
    rust::Str layer_name);

// Calls XCAFDoc_ShapeTool::UpdateAssemblies().
void xcaf_doc_update_assemblies(OcctXcafDoc& doc);

// Traverses the assembly hierarchy in preorder, returning metadata for every node.
rust::Vec<XcafNodeInfo> xcaf_doc_traverse(const OcctXcafDoc& doc);

// Retrieves the TopoDS_Shape stored at label_entry (following references if applicable).
std::unique_ptr<OcctShape> xcaf_doc_get_shape(
    const OcctXcafDoc& doc,
    rust::Str label_entry);

// Retrieves all free shapes in the document combined into a single TopoDS_Shape/Compound.
std::unique_ptr<OcctShape> xcaf_doc_get_one_shape(const OcctXcafDoc& doc);

// -----------------------------------------------------------------------------
// STEP Import / Export (STEPCAFControl_Reader / STEPCAFControl_Writer)
// -----------------------------------------------------------------------------

std::unique_ptr<OcctXcafDoc> step_read_file(
    rust::Str path,
    const StepReadOptions& opts);

std::unique_ptr<OcctXcafDoc> step_read_bytes(
    rust::Slice<const std::uint8_t> data,
    rust::Str stream_name,
    const StepReadOptions& opts);

void step_write_file(
    const OcctXcafDoc& doc,
    rust::Str path,
    const StepWriteOptions& opts);

rust::Vec<std::uint8_t> step_write_bytes(
    const OcctXcafDoc& doc,
    const StepWriteOptions& opts);

// -----------------------------------------------------------------------------
// IGES Import / Export (IGESControl_Reader / IGESControl_Writer)
// -----------------------------------------------------------------------------

std::unique_ptr<OcctShape> iges_read_file(
    rust::Str path,
    bool read_only_visible);

// unit: e.g. "MM", "M", "IN". brep_mode: false = Faces (0), true = BRep (1).
void iges_write_file(
    const OcctShape& shape,
    rust::Str path,
    rust::Str unit,
    bool brep_mode);

rust::Vec<std::uint8_t> iges_write_bytes(
    const OcctShape& shape,
    rust::Str unit,
    bool brep_mode);

// -----------------------------------------------------------------------------
// STL Import / Export (StlAPI_Reader / StlAPI_Writer)
// -----------------------------------------------------------------------------

std::unique_ptr<OcctShape> stl_read_file(rust::Str path);

std::unique_ptr<OcctShape> stl_read_bytes(rust::Slice<const std::uint8_t> data);

void stl_write_file(
    const OcctShape& shape,
    rust::Str path,
    bool ascii_mode);

rust::Vec<std::uint8_t> stl_write_bytes(
    const OcctShape& shape,
    bool ascii_mode);

// -----------------------------------------------------------------------------
// ASCII BREP Import / Export (BRepTools::Read / BRepTools::Write)
// version: 0 = TopTools_FormatVersion_CURRENT, 1..=3 = VERSION_1..VERSION_3.
// -----------------------------------------------------------------------------

std::unique_ptr<OcctShape> brep_read_file(rust::Str path);

std::unique_ptr<OcctShape> brep_read_bytes(rust::Slice<const std::uint8_t> data);

void brep_write_file(
    const OcctShape& shape,
    rust::Str path,
    bool with_triangles,
    bool with_normals,
    std::int32_t version);

rust::Vec<std::uint8_t> brep_write_bytes(
    const OcctShape& shape,
    bool with_triangles,
    bool with_normals,
    std::int32_t version);

// -----------------------------------------------------------------------------
// Binary BREP Import / Export (BinTools::Read / BinTools::Write, persistence.py)
// version: 0 = BinTools_FormatVersion_CURRENT, 1..=4 = VERSION_1..VERSION_4.
// -----------------------------------------------------------------------------

std::unique_ptr<OcctShape> bin_read_file(rust::Str path);

std::unique_ptr<OcctShape> bin_read_bytes(rust::Slice<const std::uint8_t> data);

void bin_write_file(
    const OcctShape& shape,
    rust::Str path,
    bool with_triangles,
    bool with_normals,
    std::int32_t version);

rust::Vec<std::uint8_t> bin_write_bytes(
    const OcctShape& shape,
    bool with_triangles,
    bool with_normals,
    std::int32_t version);

// -----------------------------------------------------------------------------
// glTF / GLB Export (RWGltf_CafWriter)
// Note: Shapes in `doc` must be pre-tessellated (via mesh_incremental) before export.
// -----------------------------------------------------------------------------

void gltf_write_file(
    const OcctXcafDoc& doc,
    rust::Str path,
    const GltfWriteOptions& opts);

}  // namespace b123d::occt
