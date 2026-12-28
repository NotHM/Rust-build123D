#include "b123d_occt/xcaf_io.h"

#include "b123d-occt-sys/src/xcaf_io.rs.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ios>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

#include <APIHeaderSection_MakeHeader.hxx>
#include <BRepBndLib.hxx>
#include <BRepTools.hxx>
#include <BRep_Builder.hxx>
#include <BinTools.hxx>
#include <BinTools_FormatVersion.hxx>
#include <Bnd_Box.hxx>
#include <DESTEP_Parameters.hxx>
#include <IFSelect_ReturnStatus.hxx>
#include <IGESControl_Controller.hxx>
#include <IGESControl_Reader.hxx>
#include <IGESControl_Writer.hxx>
#include <Interface_Static.hxx>
#include <Message.hxx>
#include <Message_Gravity.hxx>
#include <Message_Messenger.hxx>
#include <Message_Printer.hxx>
#include <Message_ProgressRange.hxx>
#include <NCollection_HSequence.hxx>
#include <NCollection_IndexedDataMap.hxx>
#include <NCollection_Sequence.hxx>
#include <Quantity_Color.hxx>
#include <Quantity_ColorRGBA.hxx>
#include <RWGltf_CafWriter.hxx>
#include <STEPCAFControl_Controller.hxx>
#include <STEPCAFControl_Reader.hxx>
#include <STEPCAFControl_Writer.hxx>
#include <STEPControl_Controller.hxx>
#include <STEPControl_StepModelType.hxx>
#include <STEPControl_Writer.hxx>
#include <StepData_StepModel.hxx>
#include <StlAPI_Reader.hxx>
#include <StlAPI_Writer.hxx>
#include <TCollection_AsciiString.hxx>
#include <TCollection_ExtendedString.hxx>
#include <TCollection_HAsciiString.hxx>
#include <TDF_Data.hxx>
#include <TDF_Label.hxx>
#include <TDF_Tool.hxx>
#include <TDataStd_Name.hxx>
#include <TDocStd_Document.hxx>
#include <TopAbs_ShapeEnum.hxx>
#include <TopExp_Explorer.hxx>
#include <TopLoc_Location.hxx>
#include <TopTools_FormatVersion.hxx>
#include <TopoDS_Shape.hxx>
#include <UnitsMethods.hxx>
#include <UnitsMethods_LengthUnit.hxx>
#include <XCAFApp_Application.hxx>
#include <XCAFDoc_ColorTool.hxx>
#include <XCAFDoc_ColorType.hxx>
#include <XCAFDoc_DocumentTool.hxx>
#include <XCAFDoc_LayerTool.hxx>
#include <XCAFDoc_ShapeTool.hxx>
#include <gp_Trsf.hxx>

namespace b123d::occt {

namespace {

// Global mutex protecting OCCT global state (Interface_Static parameters,
// controller initialization, and XCAFDoc_ShapeTool::SetAutoNaming).
std::mutex& occt_io_mutex() {
  static std::mutex mtx;
  return mtx;
}

void init_data_exchange_once() {
  static std::once_flag flag;
  std::call_once(flag, []() {
    std::lock_guard<std::mutex> lock(occt_io_mutex());
    STEPCAFControl_Controller::Init();
    STEPControl_Controller::Init();
    IGESControl_Controller::Init();

    const occ::handle<Message_Messenger>& messenger =
        Message::DefaultMessenger();
    if (!messenger.IsNull()) {
      const NCollection_Sequence<occ::handle<Message_Printer>>& printers =
          messenger->Printers();
      for (int i = printers.Lower(); i <= printers.Upper(); ++i) {
        const occ::handle<Message_Printer>& printer = printers.Value(i);
        if (!printer.IsNull()) {
          printer->SetTraceLevel(Message_Fail);
        }
      }
    }
  });
}

std::string to_std_string(rust::Str s) {
  return std::string(s.data(), s.size());
}

std::string to_std_string(const rust::String& s) {
  return std::string(s.data(), s.size());
}

std::string to_upper_ascii(std::string s) {
  for (char& ch : s) {
    ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  }
  return s;
}

TCollection_AsciiString to_ascii_string(rust::Str s) {
  if (s.empty()) {
    return TCollection_AsciiString();
  }
  return TCollection_AsciiString(s.data(), static_cast<int>(s.size()));
}

TCollection_ExtendedString to_ext_string(rust::Str s) {
  if (s.empty()) {
    return TCollection_ExtendedString();
  }
  return TCollection_ExtendedString(to_ascii_string(s), /*theIsMultiByte=*/true);
}

rust::String ascii_to_rust_string(const TCollection_AsciiString& s) {
  if (s.IsEmpty()) {
    return rust::String();
  }
  return rust::String(s.ToCString(), static_cast<std::size_t>(s.Length()));
}

rust::String ext_to_rust_string(const TCollection_ExtendedString& ext) {
  if (ext.IsEmpty()) {
    return rust::String();
  }
  // theReplaceNonAscii = 0 produces UTF-8 in OCCT 8.0.2.
  const TCollection_AsciiString utf8(ext, /*theReplaceNonAscii=*/'\0');
  return ascii_to_rust_string(utf8);
}

rust::Vec<std::uint8_t> string_to_rust_bytes(const std::string& bytes) {
  rust::Vec<std::uint8_t> out;
  out.reserve(bytes.size());
  const auto* ptr = reinterpret_cast<const std::uint8_t*>(bytes.data());
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    out.push_back(ptr[i]);
  }
  return out;
}

const occ::handle<TDocStd_Document>& require_doc(
    const OcctXcafDoc& doc,
    const char* fn_name) {
  if (doc.doc.IsNull()) {
    throw std::runtime_error(std::string(fn_name) + ": null XCAF document");
  }
  return doc.doc;
}

const TopoDS_Shape& require_non_null_shape(
    const OcctShape& shape,
    const char* fn_name) {
  if (shape.shape.IsNull()) {
    throw std::runtime_error(std::string(fn_name) + ": null TopoDS_Shape");
  }
  return shape.shape;
}

occ::handle<TDocStd_Document> make_initialized_xcaf_document() {
  // Construct directly and call InitDocument without NewDocument so we never
  // leak open documents inside the global XCAFApp_Application singleton.
  occ::handle<TDocStd_Document> doc = new TDocStd_Document("XmlOcaf");
  XCAFApp_Application::GetApplication()->InitDocument(doc);
  XCAFDoc_DocumentTool::ShapeTool(doc->Main());
  XCAFDoc_DocumentTool::ColorTool(doc->Main());
  XCAFDoc_DocumentTool::LayerTool(doc->Main());
  return doc;
}

rust::String label_to_entry(const TDF_Label& label) {
  if (label.IsNull()) {
    return rust::String();
  }
  TCollection_AsciiString entry;
  TDF_Tool::Entry(label, entry);
  return ascii_to_rust_string(entry);
}

TDF_Label entry_to_label(
    const occ::handle<TDocStd_Document>& doc,
    rust::Str entry_str,
    const char* fn_name) {
  if (entry_str.empty()) {
    throw std::runtime_error(std::string(fn_name) + ": empty label entry");
  }
  const TCollection_AsciiString entry = to_ascii_string(entry_str);
  TDF_Label label;
  TDF_Tool::Label(doc->Main().Data(), entry, label, /*create=*/false);
  if (label.IsNull()) {
    throw std::runtime_error(std::string(fn_name) +
                             ": label not found for entry '" +
                             to_std_string(entry_str) + "'");
  }
  return label;
}

TDF_Label resolve_referred_label(const TDF_Label& label) {
  if (label.IsNull()) {
    return label;
  }
  if (XCAFDoc_ShapeTool::IsReference(label)) {
    TDF_Label referred;
    if (XCAFDoc_ShapeTool::GetReferredShape(label, referred) &&
        !referred.IsNull()) {
      return referred;
    }
  }
  return label;
}

XCAFDoc_ColorType to_xcaf_color_type(
    std::uint8_t color_type,
    const char* fn_name) {
  switch (color_type) {
    case 0:
      return XCAFDoc_ColorGen;
    case 1:
      return XCAFDoc_ColorSurf;
    case 2:
      return XCAFDoc_ColorCurv;
    default:
      throw std::runtime_error(
          std::string(fn_name) +
          ": invalid color_type (expected 0=Gen, 1=Surf, 2=Curv)");
  }
}

bool label_has_any_color(const TDF_Label& label, Quantity_ColorRGBA& out_col) {
  if (label.IsNull()) {
    return false;
  }
  // Surface/curve colors override generic color per XCAFDoc_ColorType semantics.
  return XCAFDoc_ColorTool::GetColor(label, XCAFDoc_ColorSurf, out_col) ||
         XCAFDoc_ColorTool::GetColor(label, XCAFDoc_ColorCurv, out_col) ||
         XCAFDoc_ColorTool::GetColor(label, XCAFDoc_ColorGen, out_col);
}

bool shape_has_any_color(
    XCAFDoc_ColorTool& color_tool,
    const TopoDS_Shape& shape,
    Quantity_ColorRGBA& out_col) {
  if (shape.IsNull()) {
    return false;
  }
  return color_tool.GetColor(shape, XCAFDoc_ColorSurf, out_col) ||
         color_tool.GetColor(shape, XCAFDoc_ColorCurv, out_col) ||
         color_tool.GetColor(shape, XCAFDoc_ColorGen, out_col);
}

bool resolve_shape_fallback_color(
    XCAFDoc_ColorTool& color_tool,
    const TopoDS_Shape& shape,
    Quantity_ColorRGBA& out_col) {
  if (shape.IsNull()) {
    return false;
  }
  if (shape_has_any_color(color_tool, shape, out_col)) {
    return true;
  }

  // Fallback matching upstream build123d importers.py: choose color of the
  // face with the largest bounding-box square extent.
  double max_extent = -1.0;
  bool found_face_color = false;
  Quantity_ColorRGBA best_col;
  for (TopExp_Explorer exp(shape, TopAbs_FACE); exp.More(); exp.Next()) {
    const TopoDS_Shape& face = exp.Current();
    Quantity_ColorRGBA col;
    if (shape_has_any_color(color_tool, face, col)) {
      Bnd_Box box;
      BRepBndLib::Add(face, box);
      const double extent = box.IsVoid() ? 0.0 : box.SquareExtent();
      if (extent > max_extent) {
        max_extent = extent;
        best_col = col;
        found_face_color = true;
      }
    }
  }
  if (found_face_color) {
    out_col = best_col;
    return true;
  }

  for (TopExp_Explorer exp(shape, TopAbs_SOLID); exp.More(); exp.Next()) {
    if (shape_has_any_color(color_tool, exp.Current(), out_col)) {
      return true;
    }
  }
  for (TopExp_Explorer exp(shape, TopAbs_EDGE); exp.More(); exp.Next()) {
    if (shape_has_any_color(color_tool, exp.Current(), out_col)) {
      return true;
    }
  }
  return false;
}

rust::String get_label_name(const TDF_Label& label) {
  if (label.IsNull()) {
    return rust::String();
  }
  occ::handle<TDataStd_Name> name_attr;
  if (label.FindAttribute(TDataStd_Name::GetID(), name_attr) &&
      !name_attr.IsNull()) {
    return ext_to_rust_string(name_attr->Get());
  }
  return rust::String();
}

rust::String get_first_layer_name(
    XCAFDoc_LayerTool& layer_tool,
    const TDF_Label& label,
    const TDF_Label& ref_label,
    bool is_reference,
    bool is_assembly) {
  occ::handle<NCollection_HSequence<TCollection_ExtendedString>> layers =
      layer_tool.GetLayers(label);
  if ((layers.IsNull() || layers->IsEmpty()) && is_reference) {
    layers = layer_tool.GetLayers(ref_label);
  }
  if ((layers.IsNull() || layers->IsEmpty()) && !is_assembly) {
    const TopoDS_Shape sh = XCAFDoc_ShapeTool::GetShape(ref_label);
    if (!sh.IsNull()) {
      layers = layer_tool.GetLayers(sh);
    }
  }
  if (!layers.IsNull() && !layers->IsEmpty()) {
    return ext_to_rust_string(layers->Value(1));
  }
  return rust::String();
}

std::array<double, 12> location_to_array_3x4(const TopLoc_Location& loc) {
  if (loc.IsIdentity()) {
    return {
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
    };
  }
  const gp_Trsf& trsf = loc.Transformation();
  return {
      trsf.Value(1, 1), trsf.Value(1, 2), trsf.Value(1, 3), trsf.Value(1, 4),
      trsf.Value(2, 1), trsf.Value(2, 2), trsf.Value(2, 3), trsf.Value(2, 4),
      trsf.Value(3, 1), trsf.Value(3, 2), trsf.Value(3, 3), trsf.Value(3, 4),
  };
}

TopLoc_Location array_3x4_to_location(const std::array<double, 12>& m) {
  for (double v : m) {
    if (!std::isfinite(v)) {
      throw std::runtime_error(
          "xcaf_doc_add_component_ref: non-finite value in location_3x4");
    }
  }
  gp_Trsf trsf;
  trsf.SetValues(
      m[0], m[1], m[2], m[3],
      m[4], m[5], m[6], m[7],
      m[8], m[9], m[10], m[11]);
  if (trsf.Form() == gp_Identity) {
    return TopLoc_Location();
  }
  return TopLoc_Location(trsf);
}

void traverse_label_preorder(
    const TDF_Label& label,
    const rust::String& parent_entry_str,
    XCAFDoc_ColorTool& color_tool,
    XCAFDoc_LayerTool& layer_tool,
    std::unordered_set<std::string>& active_ancestors,
    rust::Vec<XcafNodeInfo>& out_nodes) {
  if (label.IsNull()) {
    return;
  }

  const bool is_ref = XCAFDoc_ShapeTool::IsReference(label);
  TDF_Label ref_label = label;
  if (is_ref) {
    TDF_Label resolved;
    if (XCAFDoc_ShapeTool::GetReferredShape(label, resolved) &&
        !resolved.IsNull()) {
      ref_label = resolved;
    }
  }

  const rust::String entry = label_to_entry(label);
  const rust::String referred_entry =
      is_ref ? label_to_entry(ref_label) : rust::String(entry);
  const bool is_asm = XCAFDoc_ShapeTool::IsAssembly(ref_label);

  rust::String name = get_label_name(ref_label);
  if (name.empty() && is_ref) {
    name = get_label_name(label);
  }

  Quantity_ColorRGBA col;
  bool has_color = label_has_any_color(label, col);
  if (!has_color && is_ref) {
    has_color = label_has_any_color(ref_label, col);
  }
  if (!has_color && !is_asm) {
    const TopoDS_Shape proto_shape = XCAFDoc_ShapeTool::GetShape(ref_label);
    has_color = resolve_shape_fallback_color(color_tool, proto_shape, col);
  }

  std::array<float, 4> rgba = {0.0f, 0.0f, 0.0f, 0.0f};
  if (has_color) {
    const Quantity_Color& rgb = col.GetRGB();
    rgba = {
        static_cast<float>(rgb.Red()),
        static_cast<float>(rgb.Green()),
        static_cast<float>(rgb.Blue()),
        col.Alpha(),
    };
  }

  XcafNodeInfo info;
  info.entry = rust::String(entry);
  info.parent_entry = rust::String(parent_entry_str);
  info.referred_entry = rust::String(referred_entry);
  info.name = std::move(name);
  info.is_assembly = is_asm;
  info.is_reference = is_ref;
  info.has_color = has_color;
  info.color_rgba = rgba;
  info.layer =
      get_first_layer_name(layer_tool, label, ref_label, is_ref, is_asm);
  info.location_3x4 =
      location_to_array_3x4(XCAFDoc_ShapeTool::GetLocation(label));

  out_nodes.push_back(std::move(info));

  if (is_asm) {
    const std::string proto_key = to_std_string(referred_entry);
    if (active_ancestors.find(proto_key) != active_ancestors.end()) {
      // Guard against cyclic references in malformed STEP files.
      return;
    }
    active_ancestors.insert(proto_key);
    NCollection_Sequence<TDF_Label> children;
    if (XCAFDoc_ShapeTool::GetComponents(
            ref_label, children, /*getsubchilds=*/false)) {
      for (int i = children.Lower(); i <= children.Upper(); ++i) {
        traverse_label_preorder(
            children.Value(i),
            entry,
            color_tool,
            layer_tool,
            active_ancestors,
            out_nodes);
      }
    }
    active_ancestors.erase(proto_key);
  }
}

UnitsMethods_LengthUnit parse_length_unit(
    const std::string& raw_unit,
    const char* fn_name) {
  const std::string u = to_upper_ascii(raw_unit);
  if (u.empty() || u == "MM" || u == "MILLIMETER" || u == "MILLIMETRE") {
    return UnitsMethods_LengthUnit_Millimeter;
  }
  if (u == "M" || u == "METER" || u == "METRE") {
    return UnitsMethods_LengthUnit_Meter;
  }
  if (u == "IN" || u == "INCH") {
    return UnitsMethods_LengthUnit_Inch;
  }
  if (u == "CM" || u == "CENTIMETER" || u == "CENTIMETRE") {
    return UnitsMethods_LengthUnit_Centimeter;
  }
  if (u == "FT" || u == "FOOT" || u == "FEET") {
    return UnitsMethods_LengthUnit_Foot;
  }
  if (u == "UM" || u == "MC" || u == "MICRON" || u == "MICROMETER") {
    return UnitsMethods_LengthUnit_Micron;
  }
  if (u == "KM" || u == "KILOMETER" || u == "KILOMETRE") {
    return UnitsMethods_LengthUnit_Kilometer;
  }
  if (u == "MI" || u == "MILE") {
    return UnitsMethods_LengthUnit_Mile;
  }
  if (u == "MIL") {
    return UnitsMethods_LengthUnit_Mil;
  }
  if (u == "UIN" || u == "MICROINCH") {
    return UnitsMethods_LengthUnit_Microinch;
  }
  const UnitsMethods_LengthUnit parsed =
      UnitsMethods::LengthUnitFromString(u.c_str(), /*theCaseSensitive=*/false);
  if (parsed != UnitsMethods_LengthUnit_Undefined) {
    return parsed;
  }
  throw std::runtime_error(std::string(fn_name) + ": unsupported length unit '" +
                           raw_unit + "'");
}

std::pair<DESTEP_Parameters::WriteMode_StepSchema, const char*>
parse_step_schema(const std::string& raw_schema, const char* fn_name) {
  const std::string s = to_upper_ascii(raw_schema);
  if (s.empty() || s == "AP214IS" || s == "AP214" || s == "4") {
    return {DESTEP_Parameters::WriteMode_StepSchema_AP214IS, "AP214IS"};
  }
  if (s == "AP214CD" || s == "1") {
    return {DESTEP_Parameters::WriteMode_StepSchema_AP214CD, "AP214CD"};
  }
  if (s == "AP214DIS" || s == "2") {
    return {DESTEP_Parameters::WriteMode_StepSchema_AP214DIS, "AP214DIS"};
  }
  if (s == "AP203" || s == "3") {
    return {DESTEP_Parameters::WriteMode_StepSchema_AP203, "AP203"};
  }
  if (s == "AP242DIS" || s == "AP242" || s == "5") {
    return {DESTEP_Parameters::WriteMode_StepSchema_AP242DIS, "AP242DIS"};
  }
  throw std::runtime_error(std::string(fn_name) +
                           ": unsupported STEP schema '" + raw_schema + "'");
}

DESTEP_Parameters::WriteMode_PrecisionMode parse_step_precision_mode(
    std::int32_t mode,
    const char* fn_name) {
  switch (mode) {
    case -1:
      return DESTEP_Parameters::WriteMode_PrecisionMode_Least;
    case 0:
      return DESTEP_Parameters::WriteMode_PrecisionMode_Average;
    case 1:
      return DESTEP_Parameters::WriteMode_PrecisionMode_Greatest;
    case 2:
      return DESTEP_Parameters::WriteMode_PrecisionMode_Session;
    default:
      throw std::runtime_error(
          std::string(fn_name) +
          ": invalid STEP precision_mode (expected -1, 0, 1, or 2)");
  }
}

void apply_step_header(
    const occ::handle<StepData_StepModel>& model,
    const StepWriteOptions& opts) {
  if (model.IsNull()) {
    return;
  }
  APIHeaderSection_MakeHeader header(model);
  if (!header.IsDone()) {
    header = APIHeaderSection_MakeHeader(0);
    header.Apply(model);
  }
  if (!opts.header_name.empty()) {
    const std::string hname = to_std_string(opts.header_name);
    header.SetName(new TCollection_HAsciiString(hname.c_str()));
  }
  if (!opts.header_timestamp.empty()) {
    const std::string hts = to_std_string(opts.header_timestamp);
    header.SetTimeStamp(new TCollection_HAsciiString(hts.c_str()));
  }
  const std::string orig = opts.originating_system.empty()
                               ? std::string("build123d")
                               : to_std_string(opts.originating_system);
  header.SetOriginatingSystem(new TCollection_HAsciiString(orig.c_str()));
}

void prepare_and_transfer_step_writer(
    STEPCAFControl_Writer& writer,
    const occ::handle<TDocStd_Document>& doc,
    const StepWriteOptions& opts,
    const char* fn_name) {
  const auto [schema_enum, schema_cstr] =
      parse_step_schema(to_std_string(opts.schema), fn_name);
  (void)schema_cstr;
  const UnitsMethods_LengthUnit unit_enum =
      parse_length_unit(to_std_string(opts.unit), fn_name);
  const DESTEP_Parameters::WriteMode_PrecisionMode prec_enum =
      parse_step_precision_mode(opts.precision_mode, fn_name);

  writer.SetColorMode(opts.color_mode);
  writer.SetNameMode(opts.name_mode);
  writer.SetLayerMode(opts.layer_mode);
  writer.SetPropsMode(opts.props_mode);

  DESTEP_Parameters params;
  params.InitFromStatic();
  params.WriteSchema = schema_enum;
  params.WriteUnit = unit_enum;
  params.WriteSurfaceCurMode = opts.write_pcurves;
  params.WritePrecisionMode = prec_enum;
  params.WriteColor = opts.color_mode;
  params.WriteName = opts.name_mode;
  params.WriteLayer = opts.layer_mode;
  params.WriteProps = opts.props_mode;

  if (!writer.Transfer(
          doc,
          params,
          STEPControl_AsIs,
          /*theIsMulti=*/nullptr,
          Message_ProgressRange())) {
    throw std::runtime_error(
        std::string(fn_name) + ": STEPCAFControl_Writer::Transfer failed");
  }

  // Apply header customizations on the transferred model so FILE_SCHEMA from
  // WriteSchema is preserved while name, timestamp, and originating_system are set.
  apply_step_header(writer.ChangeWriter().Model(), opts);
}

TopTools_FormatVersion to_toptools_format_version(
    std::int32_t version,
    const char* fn_name) {
  switch (version) {
    case 0:
      return TopTools_FormatVersion_CURRENT;
    case 1:
      return TopTools_FormatVersion_VERSION_1;
    case 2:
      return TopTools_FormatVersion_VERSION_2;
    case 3:
      return TopTools_FormatVersion_VERSION_3;
    default:
      throw std::runtime_error(
          std::string(fn_name) + ": unsupported ASCII BREP format version " +
          std::to_string(version) + " (expected 0..=3)");
  }
}

BinTools_FormatVersion to_bintools_format_version(
    std::int32_t version,
    const char* fn_name) {
  switch (version) {
    case 0:
      return BinTools_FormatVersion_CURRENT;
    case 1:
      return BinTools_FormatVersion_VERSION_1;
    case 2:
      return BinTools_FormatVersion_VERSION_2;
    case 3:
      return BinTools_FormatVersion_VERSION_3;
    case 4:
      return BinTools_FormatVersion_VERSION_4;
    default:
      throw std::runtime_error(
          std::string(fn_name) + ": unsupported binary BREP format version " +
          std::to_string(version) + " (expected 0..=4)");
  }
}

}  // namespace

// -----------------------------------------------------------------------------
// XCAF / XDE Document Management
// -----------------------------------------------------------------------------

std::unique_ptr<OcctXcafDoc> xcaf_doc_create(
    double unit_scale_meters,
    bool auto_naming) {
  B123D_OCCT_TRY_BEGIN
  if (!std::isfinite(unit_scale_meters) || unit_scale_meters <= 0.0) {
    throw std::runtime_error(
        "xcaf_doc_create: unit_scale_meters must be finite and > 0");
  }
  occ::handle<TDocStd_Document> doc = make_initialized_xcaf_document();
  XCAFDoc_DocumentTool::SetLengthUnit(doc, unit_scale_meters);
  {
    std::lock_guard<std::mutex> lock(occt_io_mutex());
    XCAFDoc_ShapeTool::SetAutoNaming(auto_naming);
  }
  return make_xcaf_doc(std::move(doc));
  B123D_OCCT_TRY_END
}

double xcaf_doc_get_length_unit_meters(const OcctXcafDoc& doc) {
  // Non-Result FFI entry point (cxx wrapper is noexcept): never throw across
  // the FFI boundary; default to 0.001 m (1 mm) if unset or null.
  try {
    if (doc.doc.IsNull()) {
      return 0.001;
    }
    double unit_meters = 0.001;
    if (XCAFDoc_DocumentTool::GetLengthUnit(doc.doc, unit_meters) &&
        std::isfinite(unit_meters) && unit_meters > 0.0) {
      return unit_meters;
    }
  } catch (...) {
    return 0.001;
  }
  return 0.001;
}

rust::String xcaf_doc_add_shape(
    OcctXcafDoc& doc,
    const OcctShape& shape,
    bool make_assembly) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<TDocStd_Document>& d =
      require_doc(doc, "xcaf_doc_add_shape");
  const TopoDS_Shape& s = require_non_null_shape(shape, "xcaf_doc_add_shape");
  occ::handle<XCAFDoc_ShapeTool> shape_tool =
      XCAFDoc_DocumentTool::ShapeTool(d->Main());
  const TDF_Label label = shape_tool->AddShape(s, make_assembly);
  if (label.IsNull()) {
    throw std::runtime_error(
        "xcaf_doc_add_shape: XCAFDoc_ShapeTool::AddShape returned null label");
  }
  return label_to_entry(label);
  B123D_OCCT_TRY_END
}

rust::String xcaf_doc_add_component(
    OcctXcafDoc& doc,
    rust::Str parent_entry,
    const OcctShape& shape,
    bool expand_compound) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<TDocStd_Document>& d =
      require_doc(doc, "xcaf_doc_add_component");
  const TopoDS_Shape& s =
      require_non_null_shape(shape, "xcaf_doc_add_component");
  const TDF_Label parent = resolve_referred_label(
      entry_to_label(d, parent_entry, "xcaf_doc_add_component"));
  occ::handle<XCAFDoc_ShapeTool> shape_tool =
      XCAFDoc_DocumentTool::ShapeTool(d->Main());
  const TDF_Label comp_label =
      shape_tool->AddComponent(parent, s, expand_compound);
  if (comp_label.IsNull()) {
    throw std::runtime_error(
        "xcaf_doc_add_component: XCAFDoc_ShapeTool::AddComponent returned null label");
  }
  return label_to_entry(comp_label);
  B123D_OCCT_TRY_END
}

rust::String xcaf_doc_add_component_ref(
    OcctXcafDoc& doc,
    rust::Str parent_entry,
    rust::Str referred_entry,
    const std::array<double, 12>& location_3x4) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<TDocStd_Document>& d =
      require_doc(doc, "xcaf_doc_add_component_ref");
  const TDF_Label parent = resolve_referred_label(
      entry_to_label(d, parent_entry, "xcaf_doc_add_component_ref"));
  const TDF_Label referred = resolve_referred_label(
      entry_to_label(d, referred_entry, "xcaf_doc_add_component_ref"));
  const TopLoc_Location loc = array_3x4_to_location(location_3x4);
  occ::handle<XCAFDoc_ShapeTool> shape_tool =
      XCAFDoc_DocumentTool::ShapeTool(d->Main());
  const TDF_Label comp_label = shape_tool->AddComponent(parent, referred, loc);
  if (comp_label.IsNull()) {
    throw std::runtime_error(
        "xcaf_doc_add_component_ref: XCAFDoc_ShapeTool::AddComponent returned null label");
  }
  return label_to_entry(comp_label);
  B123D_OCCT_TRY_END
}

rust::String xcaf_doc_add_sub_shape(
    OcctXcafDoc& doc,
    rust::Str parent_entry,
    const OcctShape& sub_shape) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<TDocStd_Document>& d =
      require_doc(doc, "xcaf_doc_add_sub_shape");
  const TopoDS_Shape& sub =
      require_non_null_shape(sub_shape, "xcaf_doc_add_sub_shape");
  const TDF_Label raw_parent =
      entry_to_label(d, parent_entry, "xcaf_doc_add_sub_shape");
  const TDF_Label parent_proto = resolve_referred_label(raw_parent);
  occ::handle<XCAFDoc_ShapeTool> shape_tool =
      XCAFDoc_DocumentTool::ShapeTool(d->Main());

  TDF_Label sub_label;
  shape_tool->AddSubShape(parent_proto, sub, sub_label);
  if (sub_label.IsNull() && XCAFDoc_ShapeTool::IsReference(raw_parent)) {
    // If parent_entry is a located reference and sub_shape was explored from
    // the located instance, strip the instance location so it matches the
    // prototype stored on parent_proto.
    const TopLoc_Location inst_loc = XCAFDoc_ShapeTool::GetLocation(raw_parent);
    if (!inst_loc.IsIdentity()) {
      const TopoDS_Shape unlocated_sub = sub.Moved(inst_loc.Inverted());
      shape_tool->AddSubShape(parent_proto, unlocated_sub, sub_label);
    }
  }
  if (sub_label.IsNull()) {
    const TopoDS_Shape proto_shape = XCAFDoc_ShapeTool::GetShape(parent_proto);
    if (!proto_shape.IsNull() && proto_shape.IsSame(sub)) {
      return label_to_entry(parent_proto);
    }
    throw std::runtime_error(
        "xcaf_doc_add_sub_shape: sub_shape is not a sub-shape of parent_entry");
  }
  return label_to_entry(sub_label);
  B123D_OCCT_TRY_END
}

void xcaf_doc_set_name(
    OcctXcafDoc& doc,
    rust::Str label_entry,
    rust::Str name) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<TDocStd_Document>& d =
      require_doc(doc, "xcaf_doc_set_name");
  const TDF_Label label = entry_to_label(d, label_entry, "xcaf_doc_set_name");
  const TCollection_ExtendedString ext_name = to_ext_string(name);
  TDataStd_Name::Set(label, ext_name);
  if (XCAFDoc_ShapeTool::IsReference(label)) {
    TDF_Label referred;
    if (XCAFDoc_ShapeTool::GetReferredShape(label, referred) &&
        !referred.IsNull()) {
      TDataStd_Name::Set(referred, ext_name);
    }
  }
  B123D_OCCT_TRY_END
}

void xcaf_doc_set_color_rgba(
    OcctXcafDoc& doc,
    rust::Str label_entry,
    const std::array<float, 4>& rgba,
    std::uint8_t color_type) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<TDocStd_Document>& d =
      require_doc(doc, "xcaf_doc_set_color_rgba");
  const TDF_Label label =
      entry_to_label(d, label_entry, "xcaf_doc_set_color_rgba");
  const XCAFDoc_ColorType ctype =
      to_xcaf_color_type(color_type, "xcaf_doc_set_color_rgba");

  for (float v : rgba) {
    if (!std::isfinite(v)) {
      throw std::runtime_error(
          "xcaf_doc_set_color_rgba: non-finite RGBA component");
    }
  }
  const Quantity_ColorRGBA col(
      std::clamp(rgba[0], 0.0f, 1.0f),
      std::clamp(rgba[1], 0.0f, 1.0f),
      std::clamp(rgba[2], 0.0f, 1.0f),
      std::clamp(rgba[3], 0.0f, 1.0f));

  occ::handle<XCAFDoc_ColorTool> color_tool =
      XCAFDoc_DocumentTool::ColorTool(d->Main());
  color_tool->SetColor(label, col, ctype);

  // Also propagate to the referred prototype label if it does not already have
  // a color assigned for this channel, ensuring STEP PRODUCT STYLED_ITEM export
  // preserves colors on located shapes without clobbering an explicit prototype
  // color shared by multiple differently-colored instances.
  if (XCAFDoc_ShapeTool::IsReference(label)) {
    TDF_Label referred;
    if (XCAFDoc_ShapeTool::GetReferredShape(label, referred) &&
        !referred.IsNull() && !color_tool->IsSet(referred, ctype)) {
      color_tool->SetColor(referred, col, ctype);
    }
  }
  B123D_OCCT_TRY_END
}

void xcaf_doc_set_layer(
    OcctXcafDoc& doc,
    rust::Str label_entry,
    rust::Str layer_name) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<TDocStd_Document>& d =
      require_doc(doc, "xcaf_doc_set_layer");
  const TDF_Label label = entry_to_label(d, label_entry, "xcaf_doc_set_layer");
  const TCollection_ExtendedString ext_layer = to_ext_string(layer_name);
  occ::handle<XCAFDoc_LayerTool> layer_tool =
      XCAFDoc_DocumentTool::LayerTool(d->Main());
  layer_tool->SetLayer(label, ext_layer);

  if (XCAFDoc_ShapeTool::IsReference(label)) {
    TDF_Label referred;
    if (XCAFDoc_ShapeTool::GetReferredShape(label, referred) &&
        !referred.IsNull()) {
      const auto existing = layer_tool->GetLayers(referred);
      if (existing.IsNull() || existing->IsEmpty()) {
        layer_tool->SetLayer(referred, ext_layer);
      }
    }
  }
  B123D_OCCT_TRY_END
}

void xcaf_doc_update_assemblies(OcctXcafDoc& doc) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<TDocStd_Document>& d =
      require_doc(doc, "xcaf_doc_update_assemblies");
  occ::handle<XCAFDoc_ShapeTool> shape_tool =
      XCAFDoc_DocumentTool::ShapeTool(d->Main());
  shape_tool->UpdateAssemblies();
  B123D_OCCT_TRY_END
}

rust::Vec<XcafNodeInfo> xcaf_doc_traverse(const OcctXcafDoc& doc) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<TDocStd_Document>& d =
      require_doc(doc, "xcaf_doc_traverse");
  occ::handle<XCAFDoc_ShapeTool> shape_tool =
      XCAFDoc_DocumentTool::ShapeTool(d->Main());
  occ::handle<XCAFDoc_ColorTool> color_tool =
      XCAFDoc_DocumentTool::ColorTool(d->Main());
  occ::handle<XCAFDoc_LayerTool> layer_tool =
      XCAFDoc_DocumentTool::LayerTool(d->Main());

  NCollection_Sequence<TDF_Label> free_labels;
  shape_tool->GetFreeShapes(free_labels);

  rust::Vec<XcafNodeInfo> nodes;
  const rust::String empty_parent;
  std::unordered_set<std::string> active_ancestors;
  for (int i = free_labels.Lower(); i <= free_labels.Upper(); ++i) {
    traverse_label_preorder(
        free_labels.Value(i),
        empty_parent,
        *color_tool,
        *layer_tool,
        active_ancestors,
        nodes);
  }
  return nodes;
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> xcaf_doc_get_shape(
    const OcctXcafDoc& doc,
    rust::Str label_entry) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<TDocStd_Document>& d =
      require_doc(doc, "xcaf_doc_get_shape");
  const TDF_Label label = entry_to_label(d, label_entry, "xcaf_doc_get_shape");
  TopoDS_Shape s = XCAFDoc_ShapeTool::GetShape(label);
  return make_shape(std::move(s));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> xcaf_doc_get_one_shape(const OcctXcafDoc& doc) {
  B123D_OCCT_TRY_BEGIN
  const occ::handle<TDocStd_Document>& d =
      require_doc(doc, "xcaf_doc_get_one_shape");
  occ::handle<XCAFDoc_ShapeTool> shape_tool =
      XCAFDoc_DocumentTool::ShapeTool(d->Main());
  return make_shape(shape_tool->GetOneShape());
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// STEP Import / Export (STEPCAFControl_Reader / STEPCAFControl_Writer)
// -----------------------------------------------------------------------------

std::unique_ptr<OcctXcafDoc> step_read_file(
    rust::Str path,
    const StepReadOptions& opts) {
  B123D_OCCT_TRY_BEGIN
  init_data_exchange_once();
  if (path.empty()) {
    throw std::runtime_error("step_read_file: empty file path");
  }
  const std::string path_str = to_std_string(path);

  occ::handle<TDocStd_Document> doc = make_initialized_xcaf_document();
  STEPCAFControl_Reader reader;
  reader.SetColorMode(opts.color_mode);
  reader.SetNameMode(opts.name_mode);
  reader.SetLayerMode(opts.layer_mode);
  reader.SetPropsMode(opts.props_mode);

  const IFSelect_ReturnStatus status = reader.ReadFile(path_str.c_str());
  if (status != IFSelect_RetDone) {
    throw std::runtime_error(
        "step_read_file: failed to read STEP file '" + path_str + "'");
  }
  if (!reader.Transfer(doc, Message_ProgressRange())) {
    throw std::runtime_error(
        "step_read_file: STEPCAFControl_Reader::Transfer failed for '" +
        path_str + "'");
  }
  return make_xcaf_doc(std::move(doc));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctXcafDoc> step_read_bytes(
    rust::Slice<const std::uint8_t> data,
    rust::Str stream_name,
    const StepReadOptions& opts) {
  B123D_OCCT_TRY_BEGIN
  init_data_exchange_once();
  if (data.empty()) {
    throw std::runtime_error("step_read_bytes: empty STEP byte buffer");
  }
  const std::string name_str = stream_name.empty()
                                   ? std::string("memory.step")
                                   : to_std_string(stream_name);
  const std::string raw(
      reinterpret_cast<const char*>(data.data()), data.size());
  std::istringstream iss(raw, std::ios::in | std::ios::binary);

  occ::handle<TDocStd_Document> doc = make_initialized_xcaf_document();
  STEPCAFControl_Reader reader;
  reader.SetColorMode(opts.color_mode);
  reader.SetNameMode(opts.name_mode);
  reader.SetLayerMode(opts.layer_mode);
  reader.SetPropsMode(opts.props_mode);

  const IFSelect_ReturnStatus status =
      reader.ReadStream(name_str.c_str(), iss);
  if (status != IFSelect_RetDone) {
    throw std::runtime_error(
        "step_read_bytes: failed to parse STEP data from stream '" + name_str +
        "'");
  }
  if (!reader.Transfer(doc, Message_ProgressRange())) {
    throw std::runtime_error(
        "step_read_bytes: STEPCAFControl_Reader::Transfer failed");
  }
  return make_xcaf_doc(std::move(doc));
  B123D_OCCT_TRY_END
}

void step_write_file(
    const OcctXcafDoc& doc,
    rust::Str path,
    const StepWriteOptions& opts) {
  B123D_OCCT_TRY_BEGIN
  init_data_exchange_once();
  const occ::handle<TDocStd_Document>& d = require_doc(doc, "step_write_file");
  if (path.empty()) {
    throw std::runtime_error("step_write_file: empty file path");
  }
  const std::string path_str = to_std_string(path);

  std::lock_guard<std::mutex> lock(occt_io_mutex());
  const auto [schema_enum, schema_cstr] =
      parse_step_schema(to_std_string(opts.schema), "step_write_file");
  (void)schema_enum;
  const UnitsMethods_LengthUnit unit_enum =
      parse_length_unit(to_std_string(opts.unit), "step_write_file");
  const char* unit_cstr = UnitsMethods::DumpLengthUnit(unit_enum);
  Interface_Static::SetCVal("write.step.schema", schema_cstr);
  if (unit_cstr != nullptr && unit_cstr[0] != '\0') {
    Interface_Static::SetCVal("write.step.unit", unit_cstr);
  }
  Interface_Static::SetIVal(
      "write.surfacecurve.mode", opts.write_pcurves ? 1 : 0);
  Interface_Static::SetIVal(
      "write.precision.mode", static_cast<int>(opts.precision_mode));

  STEPCAFControl_Writer writer;
  prepare_and_transfer_step_writer(writer, d, opts, "step_write_file");

  const IFSelect_ReturnStatus status = writer.Write(path_str.c_str());
  if (status != IFSelect_RetDone) {
    throw std::runtime_error(
        "step_write_file: STEPCAFControl_Writer::Write failed for '" +
        path_str + "'");
  }
  B123D_OCCT_TRY_END
}

rust::Vec<std::uint8_t> step_write_bytes(
    const OcctXcafDoc& doc,
    const StepWriteOptions& opts) {
  B123D_OCCT_TRY_BEGIN
  init_data_exchange_once();
  const occ::handle<TDocStd_Document>& d = require_doc(doc, "step_write_bytes");

  std::lock_guard<std::mutex> lock(occt_io_mutex());
  const auto [schema_enum, schema_cstr] =
      parse_step_schema(to_std_string(opts.schema), "step_write_bytes");
  (void)schema_enum;
  const UnitsMethods_LengthUnit unit_enum =
      parse_length_unit(to_std_string(opts.unit), "step_write_bytes");
  const char* unit_cstr = UnitsMethods::DumpLengthUnit(unit_enum);
  Interface_Static::SetCVal("write.step.schema", schema_cstr);
  if (unit_cstr != nullptr && unit_cstr[0] != '\0') {
    Interface_Static::SetCVal("write.step.unit", unit_cstr);
  }
  Interface_Static::SetIVal(
      "write.surfacecurve.mode", opts.write_pcurves ? 1 : 0);
  Interface_Static::SetIVal(
      "write.precision.mode", static_cast<int>(opts.precision_mode));

  STEPCAFControl_Writer writer;
  prepare_and_transfer_step_writer(writer, d, opts, "step_write_bytes");

  std::ostringstream oss(std::ios::out | std::ios::binary);
  const IFSelect_ReturnStatus status = writer.WriteStream(oss);
  if (status != IFSelect_RetDone) {
    throw std::runtime_error(
        "step_write_bytes: STEPCAFControl_Writer::WriteStream failed");
  }
  return string_to_rust_bytes(oss.str());
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// IGES Import / Export (IGESControl_Reader / IGESControl_Writer)
// -----------------------------------------------------------------------------

std::unique_ptr<OcctShape> iges_read_file(
    rust::Str path,
    bool read_only_visible) {
  B123D_OCCT_TRY_BEGIN
  init_data_exchange_once();
  if (path.empty()) {
    throw std::runtime_error("iges_read_file: empty file path");
  }
  const std::string path_str = to_std_string(path);

  IGESControl_Reader reader;
  reader.SetReadVisible(read_only_visible);
  const IFSelect_ReturnStatus status = reader.ReadFile(path_str.c_str());
  if (status != IFSelect_RetDone) {
    throw std::runtime_error(
        "iges_read_file: failed to read IGES file '" + path_str + "'");
  }
  reader.TransferRoots(Message_ProgressRange());
  TopoDS_Shape result = reader.OneShape();
  if (result.IsNull()) {
    throw std::runtime_error(
        "iges_read_file: IGES file produced no shapes ('" + path_str + "')");
  }
  return make_shape(std::move(result));
  B123D_OCCT_TRY_END
}

void iges_write_file(
    const OcctShape& shape,
    rust::Str path,
    rust::Str unit,
    bool brep_mode) {
  B123D_OCCT_TRY_BEGIN
  init_data_exchange_once();
  const TopoDS_Shape& s = require_non_null_shape(shape, "iges_write_file");
  if (path.empty()) {
    throw std::runtime_error("iges_write_file: empty file path");
  }
  const UnitsMethods_LengthUnit unit_enum =
      parse_length_unit(to_std_string(unit), "iges_write_file");
  const char* unit_cstr = UnitsMethods::DumpLengthUnit(unit_enum);
  const std::string path_str = to_std_string(path);

  IGESControl_Writer writer(
      (unit_cstr != nullptr && unit_cstr[0] != '\0') ? unit_cstr : "MM",
      brep_mode ? 1 : 0);
  if (!writer.AddShape(s, Message_ProgressRange())) {
    throw std::runtime_error(
        "iges_write_file: IGESControl_Writer::AddShape failed");
  }
  writer.ComputeModel();
  if (!writer.Write(path_str.c_str())) {
    throw std::runtime_error(
        "iges_write_file: IGESControl_Writer::Write failed for '" + path_str +
        "'");
  }
  B123D_OCCT_TRY_END
}

rust::Vec<std::uint8_t> iges_write_bytes(
    const OcctShape& shape,
    rust::Str unit,
    bool brep_mode) {
  B123D_OCCT_TRY_BEGIN
  init_data_exchange_once();
  const TopoDS_Shape& s = require_non_null_shape(shape, "iges_write_bytes");
  const UnitsMethods_LengthUnit unit_enum =
      parse_length_unit(to_std_string(unit), "iges_write_bytes");
  const char* unit_cstr = UnitsMethods::DumpLengthUnit(unit_enum);

  IGESControl_Writer writer(
      (unit_cstr != nullptr && unit_cstr[0] != '\0') ? unit_cstr : "MM",
      brep_mode ? 1 : 0);
  if (!writer.AddShape(s, Message_ProgressRange())) {
    throw std::runtime_error(
        "iges_write_bytes: IGESControl_Writer::AddShape failed");
  }
  writer.ComputeModel();
  std::ostringstream oss(std::ios::out | std::ios::binary);
  if (!writer.Write(oss)) {
    throw std::runtime_error(
        "iges_write_bytes: IGESControl_Writer::Write(stream) failed");
  }
  return string_to_rust_bytes(oss.str());
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// STL Import / Export (StlAPI_Reader / StlAPI_Writer)
// -----------------------------------------------------------------------------

std::unique_ptr<OcctShape> stl_read_file(rust::Str path) {
  B123D_OCCT_TRY_BEGIN
  if (path.empty()) {
    throw std::runtime_error("stl_read_file: empty file path");
  }
  const std::string path_str = to_std_string(path);
  StlAPI_Reader reader;
  TopoDS_Shape shape;
  if (!reader.Read(shape, path_str.c_str()) || shape.IsNull()) {
    throw std::runtime_error(
        "stl_read_file: failed to read STL file '" + path_str + "'");
  }
  return make_shape(std::move(shape));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> stl_read_bytes(
    rust::Slice<const std::uint8_t> data) {
  B123D_OCCT_TRY_BEGIN
  if (data.empty()) {
    throw std::runtime_error("stl_read_bytes: empty STL byte buffer");
  }
  const std::string raw(
      reinterpret_cast<const char*>(data.data()), data.size());
  std::istringstream iss(raw, std::ios::in | std::ios::binary);
  StlAPI_Reader reader;
  TopoDS_Shape shape;
  if (!reader.Read(shape, iss) || shape.IsNull()) {
    throw std::runtime_error(
        "stl_read_bytes: failed to read STL data from byte buffer");
  }
  return make_shape(std::move(shape));
  B123D_OCCT_TRY_END
}

void stl_write_file(
    const OcctShape& shape,
    rust::Str path,
    bool ascii_mode) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& s = require_non_null_shape(shape, "stl_write_file");
  if (path.empty()) {
    throw std::runtime_error("stl_write_file: empty file path");
  }
  const std::string path_str = to_std_string(path);
  StlAPI_Writer writer;
  writer.ASCIIMode() = ascii_mode;
  if (!writer.Write(s, path_str.c_str(), Message_ProgressRange())) {
    throw std::runtime_error(
        "stl_write_file: StlAPI_Writer::Write failed for '" + path_str + "'");
  }
  B123D_OCCT_TRY_END
}

rust::Vec<std::uint8_t> stl_write_bytes(
    const OcctShape& shape,
    bool ascii_mode) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& s = require_non_null_shape(shape, "stl_write_bytes");
  StlAPI_Writer writer;
  writer.ASCIIMode() = ascii_mode;
  std::ostringstream oss(std::ios::out | std::ios::binary);
  if (!writer.Write(s, oss, Message_ProgressRange())) {
    throw std::runtime_error(
        "stl_write_bytes: StlAPI_Writer::Write(stream) failed");
  }
  return string_to_rust_bytes(oss.str());
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// ASCII BREP Import / Export (BRepTools::Read / BRepTools::Write)
// -----------------------------------------------------------------------------

std::unique_ptr<OcctShape> brep_read_file(rust::Str path) {
  B123D_OCCT_TRY_BEGIN
  if (path.empty()) {
    throw std::runtime_error("brep_read_file: empty file path");
  }
  const std::string path_str = to_std_string(path);
  TopoDS_Shape shape;
  BRep_Builder builder;
  if (!BRepTools::Read(
          shape, path_str.c_str(), builder, Message_ProgressRange()) ||
      shape.IsNull()) {
    throw std::runtime_error(
        "brep_read_file: failed to read ASCII BREP file '" + path_str + "'");
  }
  return make_shape(std::move(shape));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> brep_read_bytes(
    rust::Slice<const std::uint8_t> data) {
  B123D_OCCT_TRY_BEGIN
  if (data.empty()) {
    throw std::runtime_error("brep_read_bytes: empty BREP byte buffer");
  }
  const std::string raw(
      reinterpret_cast<const char*>(data.data()), data.size());
  std::istringstream iss(raw, std::ios::in | std::ios::binary);
  TopoDS_Shape shape;
  BRep_Builder builder;
  BRepTools::Read(shape, iss, builder, Message_ProgressRange());
  if (shape.IsNull()) {
    throw std::runtime_error(
        "brep_read_bytes: failed to parse ASCII BREP data from byte buffer");
  }
  return make_shape(std::move(shape));
  B123D_OCCT_TRY_END
}

void brep_write_file(
    const OcctShape& shape,
    rust::Str path,
    bool with_triangles,
    bool with_normals,
    std::int32_t version) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& s = require_non_null_shape(shape, "brep_write_file");
  if (path.empty()) {
    throw std::runtime_error("brep_write_file: empty file path");
  }
  const TopTools_FormatVersion fmt_ver =
      to_toptools_format_version(version, "brep_write_file");
  const std::string path_str = to_std_string(path);
  if (!BRepTools::Write(
          s,
          path_str.c_str(),
          with_triangles,
          with_normals,
          fmt_ver,
          Message_ProgressRange())) {
    throw std::runtime_error(
        "brep_write_file: BRepTools::Write failed for '" + path_str + "'");
  }
  B123D_OCCT_TRY_END
}

rust::Vec<std::uint8_t> brep_write_bytes(
    const OcctShape& shape,
    bool with_triangles,
    bool with_normals,
    std::int32_t version) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& s = require_non_null_shape(shape, "brep_write_bytes");
  const TopTools_FormatVersion fmt_ver =
      to_toptools_format_version(version, "brep_write_bytes");
  std::ostringstream oss(std::ios::out | std::ios::binary);
  BRepTools::Write(
      s, oss, with_triangles, with_normals, fmt_ver, Message_ProgressRange());
  if (!oss.good()) {
    throw std::runtime_error(
        "brep_write_bytes: BRepTools::Write stream failure");
  }
  const std::string out = oss.str();
  if (out.empty()) {
    throw std::runtime_error(
        "brep_write_bytes: BRepTools::Write produced empty output");
  }
  return string_to_rust_bytes(out);
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// Binary BREP Import / Export (BinTools::Read / BinTools::Write)
// -----------------------------------------------------------------------------

std::unique_ptr<OcctShape> bin_read_file(rust::Str path) {
  B123D_OCCT_TRY_BEGIN
  if (path.empty()) {
    throw std::runtime_error("bin_read_file: empty file path");
  }
  const std::string path_str = to_std_string(path);
  TopoDS_Shape shape;
  if (!BinTools::Read(shape, path_str.c_str(), Message_ProgressRange()) ||
      shape.IsNull()) {
    throw std::runtime_error(
        "bin_read_file: failed to read binary BREP file '" + path_str + "'");
  }
  return make_shape(std::move(shape));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctShape> bin_read_bytes(
    rust::Slice<const std::uint8_t> data) {
  B123D_OCCT_TRY_BEGIN
  if (data.empty()) {
    throw std::runtime_error("bin_read_bytes: empty binary BREP byte buffer");
  }
  const std::string raw(
      reinterpret_cast<const char*>(data.data()), data.size());
  std::istringstream iss(raw, std::ios::in | std::ios::binary);
  TopoDS_Shape shape;
  BinTools::Read(shape, iss, Message_ProgressRange());
  if (shape.IsNull()) {
    throw std::runtime_error(
        "bin_read_bytes: failed to parse binary BREP data from byte buffer");
  }
  return make_shape(std::move(shape));
  B123D_OCCT_TRY_END
}

void bin_write_file(
    const OcctShape& shape,
    rust::Str path,
    bool with_triangles,
    bool with_normals,
    std::int32_t version) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& s = require_non_null_shape(shape, "bin_write_file");
  if (path.empty()) {
    throw std::runtime_error("bin_write_file: empty file path");
  }
  const BinTools_FormatVersion fmt_ver =
      to_bintools_format_version(version, "bin_write_file");
  const std::string path_str = to_std_string(path);
  if (!BinTools::Write(
          s,
          path_str.c_str(),
          with_triangles,
          with_normals,
          fmt_ver,
          Message_ProgressRange())) {
    throw std::runtime_error(
        "bin_write_file: BinTools::Write failed for '" + path_str + "'");
  }
  B123D_OCCT_TRY_END
}

rust::Vec<std::uint8_t> bin_write_bytes(
    const OcctShape& shape,
    bool with_triangles,
    bool with_normals,
    std::int32_t version) {
  B123D_OCCT_TRY_BEGIN
  const TopoDS_Shape& s = require_non_null_shape(shape, "bin_write_bytes");
  const BinTools_FormatVersion fmt_ver =
      to_bintools_format_version(version, "bin_write_bytes");
  std::ostringstream oss(std::ios::out | std::ios::binary);
  BinTools::Write(
      s, oss, with_triangles, with_normals, fmt_ver, Message_ProgressRange());
  if (!oss.good()) {
    throw std::runtime_error("bin_write_bytes: BinTools::Write stream failure");
  }
  const std::string out = oss.str();
  if (out.empty()) {
    throw std::runtime_error(
        "bin_write_bytes: BinTools::Write produced empty output");
  }
  return string_to_rust_bytes(out);
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// glTF / GLB Export (RWGltf_CafWriter)
// -----------------------------------------------------------------------------

void gltf_write_file(
    const OcctXcafDoc& doc,
    rust::Str path,
    const GltfWriteOptions& opts) {
  B123D_OCCT_TRY_BEGIN
  init_data_exchange_once();
  const occ::handle<TDocStd_Document>& d = require_doc(doc, "gltf_write_file");
  if (path.empty()) {
    throw std::runtime_error("gltf_write_file: empty file path");
  }
  const TCollection_AsciiString file_path = to_ascii_string(path);

  occ::handle<RWGltf_CafWriter> writer =
      new RWGltf_CafWriter(file_path, opts.binary);
  writer->SetParallel(opts.parallel);
  writer->SetForcedUVExport(opts.forced_uv_export);
  writer->SetMergeFaces(opts.merge_faces);
  writer->SetToEmbedTexturesInGlb(opts.embed_textures_in_glb);

  NCollection_IndexedDataMap<TCollection_AsciiString, TCollection_AsciiString>
      file_info;
  if (!writer->Perform(d, file_info, Message_ProgressRange())) {
    throw std::runtime_error(
        "gltf_write_file: RWGltf_CafWriter::Perform failed for '" +
        to_std_string(path) + "'");
  }
  B123D_OCCT_TRY_END
}

}  // namespace b123d::occt
