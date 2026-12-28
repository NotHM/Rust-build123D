#include "b123d_occt/brep_algo.h"

#include "b123d-occt-sys/src/brep_algo.rs.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <BOPAlgo_BOP.hxx>
#include <BOPAlgo_Builder.hxx>
#include <BOPAlgo_GlueEnum.hxx>
#include <BOPAlgo_Operation.hxx>
#include <BRepAlgoAPI_BooleanOperation.hxx>
#include <BRepAlgoAPI_BuilderAlgo.hxx>
#include <BRepAlgoAPI_Common.hxx>
#include <BRepAlgoAPI_Cut.hxx>
#include <BRepAlgoAPI_Fuse.hxx>
#include <BRepAlgoAPI_Section.hxx>
#include <BRepAlgoAPI_Splitter.hxx>
#include <BRepBuilderAPI_MakeFace.hxx>
#include <BRepCheck_Analyzer.hxx>
#include <BRepClass3d_SolidClassifier.hxx>
#include <BRepFeat_MakeDPrism.hxx>
#include <BRepFeat_MakePrism.hxx>
#include <BRepFeat_StatusError.hxx>
#include <BRepGProp.hxx>
#include <BRepIntCurveSurface_Inter.hxx>
#include <BRepTools_History.hxx>
#include <GProp_GProps.hxx>
#include <GeomAdaptor_Curve.hxx>
#include <IntCurveSurface_TransitionOnCurve.hxx>
#include <Message_ProgressRange.hxx>
#include <NCollection_IndexedMap.hxx>
#include <NCollection_List.hxx>
#include <Precision.hxx>
#include <ShapeUpgrade_UnifySameDomain.hxx>
#include <TopAbs_ShapeEnum.hxx>
#include <TopAbs_State.hxx>
#include <TopExp.hxx>
#include <TopTools_ShapeMapHasher.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Iterator.hxx>
#include <TopoDS_Shape.hxx>
#include <gp.hxx>
#include <gp_Dir.hxx>
#include <gp_Lin.hxx>
#include <gp_Pln.hxx>
#include <gp_Pnt.hxx>
#include <gp_Vec.hxx>

namespace b123d::occt {

namespace {

BOPAlgo_GlueEnum to_glue_enum(std::uint8_t glue_mode) {
  switch (glue_mode) {
    case 0:
      return BOPAlgo_GlueOff;
    case 1:
      return BOPAlgo_GlueShift;
    case 2:
      return BOPAlgo_GlueFull;
    default:
      throw std::runtime_error("Invalid BOPAlgo_GlueEnum mode: " +
                               std::to_string(glue_mode));
  }
}

BOPAlgo_Operation to_bop_operation(std::uint8_t op) {
  switch (op) {
    case 0:
      return BOPAlgo_COMMON;
    case 1:
      return BOPAlgo_FUSE;
    case 2:
      return BOPAlgo_CUT;
    case 3:
      return BOPAlgo_CUT21;
    case 4:
      return BOPAlgo_SECTION;
    default:
      throw std::runtime_error("Invalid BOPAlgo_Operation code: " +
                               std::to_string(op));
  }
}

std::uint8_t encode_top_abs_state(TopAbs_State st) {
  switch (st) {
    case TopAbs_IN:
      return 0;
    case TopAbs_OUT:
      return 1;
    case TopAbs_ON:
      return 2;
    case TopAbs_UNKNOWN:
    default:
      return 3;
  }
}

std::uint8_t encode_curve_surface_transition(
    IntCurveSurface_TransitionOnCurve tr) {
  switch (tr) {
    case IntCurveSurface_Tangent:
      return 0;
    case IntCurveSurface_In:
      return 1;
    case IntCurveSurface_Out:
    default:
      return 2;
  }
}

const char* feat_status_error_str(BRepFeat_StatusError err) {
  switch (err) {
    case BRepFeat_OK:
      return "BRepFeat_OK";
    case BRepFeat_BadDirect:
      return "BRepFeat_BadDirect";
    case BRepFeat_BadIntersect:
      return "BRepFeat_BadIntersect";
    case BRepFeat_EmptyBaryCurve:
      return "BRepFeat_EmptyBaryCurve";
    case BRepFeat_EmptyCutResult:
      return "BRepFeat_EmptyCutResult";
    case BRepFeat_FalseSide:
      return "BRepFeat_FalseSide";
    case BRepFeat_IncDirection:
      return "BRepFeat_IncDirection";
    case BRepFeat_IncSlidFace:
      return "BRepFeat_IncSlidFace";
    case BRepFeat_IncParameter:
      return "BRepFeat_IncParameter";
    case BRepFeat_IncTypes:
      return "BRepFeat_IncTypes";
    case BRepFeat_IntervalOverlap:
      return "BRepFeat_IntervalOverlap";
    case BRepFeat_InvFirstShape:
      return "BRepFeat_InvFirstShape";
    case BRepFeat_InvOption:
      return "BRepFeat_InvOption";
    case BRepFeat_InvShape:
      return "BRepFeat_InvShape";
    case BRepFeat_LocOpeNotDone:
      return "BRepFeat_LocOpeNotDone";
    case BRepFeat_LocOpeInvNotDone:
      return "BRepFeat_LocOpeInvNotDone";
    case BRepFeat_NoExtFace:
      return "BRepFeat_NoExtFace";
    case BRepFeat_NoFaceProf:
      return "BRepFeat_NoFaceProf";
    case BRepFeat_NoGluer:
      return "BRepFeat_NoGluer";
    case BRepFeat_NoIntersectF:
      return "BRepFeat_NoIntersectF";
    case BRepFeat_NoIntersectU:
      return "BRepFeat_NoIntersectU";
    case BRepFeat_NoParts:
      return "BRepFeat_NoParts";
    case BRepFeat_NoProjPt:
      return "BRepFeat_NoProjPt";
    case BRepFeat_NotInitialized:
      return "BRepFeat_NotInitialized";
    case BRepFeat_NotYetImplemented:
      return "BRepFeat_NotYetImplemented";
    case BRepFeat_NullRealTool:
      return "BRepFeat_NullRealTool";
    case BRepFeat_NullToolF:
      return "BRepFeat_NullToolF";
    case BRepFeat_NullToolU:
      return "BRepFeat_NullToolU";
    default:
      return "BRepFeat_UnknownError";
  }
}

template <typename AlgoT>
std::string format_algo_errors(const char* op_name, const AlgoT& algo) {
  std::ostringstream err_stream;
  algo.DumpErrors(err_stream);
  std::string details = err_stream.str();
  while (!details.empty() &&
         (details.back() == '\n' || details.back() == '\r' ||
          details.back() == ' ')) {
    details.pop_back();
  }
  std::string msg(op_name);
  msg += " failed";
  if (!details.empty()) {
    msg += ": ";
    msg += details;
  }
  return msg;
}

void require_non_null_shape(
    const OcctShape& s,
    const char* op_name,
    const char* arg_name) {
  if (s.shape.IsNull()) {
    throw std::runtime_error(std::string(op_name) + ": " + arg_name +
                             " shape is null");
  }
}

gp_Dir make_valid_dir(
    const std::array<double, 3>& v,
    const char* op_name,
    const char* arg_name) {
  const gp_Vec vec(v[0], v[1], v[2]);
  if (vec.Magnitude() <= gp::Resolution()) {
    throw std::runtime_error(std::string(op_name) + ": " + arg_name +
                             " vector has zero length");
  }
  return gp_Dir(vec);
}

NCollection_List<TopoDS_Shape> single_shape_list(const TopoDS_Shape& s) {
  NCollection_List<TopoDS_Shape> list;
  list.Append(s);
  return list;
}

// Unpacks direct children in insertion order if `src` is a TopoDS_Compound,
// otherwise wraps `src.shape` as a 1-element list (or empty list if null).
NCollection_List<TopoDS_Shape> unpack_shape_list(const OcctShape& src) {
  NCollection_List<TopoDS_Shape> list;
  if (src.shape.IsNull()) {
    return list;
  }
  if (src.shape.ShapeType() == TopAbs_COMPOUND) {
    for (TopoDS_Iterator it(src.shape); it.More(); it.Next()) {
      const TopoDS_Shape& child = it.Value();
      if (!child.IsNull()) {
        list.Append(child);
      }
    }
  } else {
    list.Append(src.shape);
  }
  return list;
}

template <typename AlgoT>
void apply_common_bop_options(AlgoT& algo, const BoolOpOptions& opts) {
  if (opts.fuzzy_value > 0.0) {
    algo.SetFuzzyValue(opts.fuzzy_value);
  }
  algo.SetRunParallel(opts.parallel);
  algo.SetNonDestructive(opts.non_destructive);
  algo.SetGlue(to_glue_enum(opts.glue_mode));
  algo.SetToFillHistory(opts.fill_history);
  algo.SetCheckInverted(opts.check_inverted);
}

std::unique_ptr<OcctAlgoResult> make_algo_result(
    TopoDS_Shape shape,
    occ::handle<BRepTools_History> history) {
  auto out = std::make_unique<OcctAlgoResult>();
  out->shape = make_shape(std::move(shape));
  if (!history.IsNull()) {
    out->history = make_history(std::move(history));
  }
  return out;
}

int count_solids(const TopoDS_Shape& s) {
  if (s.IsNull()) {
    return 0;
  }
  NCollection_IndexedMap<TopoDS_Shape, TopTools_ShapeMapHasher> map;
  TopExp::MapShapes(s, TopAbs_SOLID, map);
  return map.Extent();
}

double shape_volume(const TopoDS_Shape& s) {
  GProp_GProps props;
  BRepGProp::VolumeProperties(s, props);
  return props.Mass();
}

bool simplify_preserved_geometry(
    const TopoDS_Shape& raw_shape,
    const TopoDS_Shape& simplified) {
  if (simplified.IsNull()) {
    return false;
  }
  if (!BRepCheck_Analyzer(raw_shape).IsValid()) {
    return true;
  }
  if (!BRepCheck_Analyzer(simplified).IsValid()) {
    return false;
  }
  const int n_before = count_solids(raw_shape);
  if (n_before > 0) {
    if (count_solids(simplified) != n_before) {
      return false;
    }
    const double v_before = shape_volume(raw_shape);
    const double v_after = shape_volume(simplified);
    const double tol = std::max(std::abs(v_before) * 1e-4, 1e-4);
    if (std::abs(v_before - v_after) > tol) {
      return false;
    }
  }
  return true;
}

std::unique_ptr<OcctAlgoResult> finish_builder_algo(
    BRepAlgoAPI_BuilderAlgo& algo,
    const BoolOpOptions& opts,
    const char* op_name) {
  algo.Build(Message_ProgressRange());
  if (!algo.IsDone() || algo.HasErrors()) {
    throw std::runtime_error(format_algo_errors(op_name, algo));
  }
  const TopoDS_Shape raw_shape = algo.Shape();
  occ::handle<BRepTools_History> raw_hist =
      opts.fill_history ? algo.History() : occ::handle<BRepTools_History>();
  if (opts.simplify_result) {
    algo.SimplifyResult(/*theUnifyEdges=*/true, /*theUnifyFaces=*/true);
    const TopoDS_Shape simplified = algo.Shape();
    if (simplify_preserved_geometry(raw_shape, simplified)) {
      occ::handle<BRepTools_History> hist =
          opts.fill_history ? algo.History() : occ::handle<BRepTools_History>();
      return make_algo_result(simplified, std::move(hist));
    }
    // OCCT #1541 guard: UnifySameDomain corrupted seam-split periodic faces;
    // return the valid unsimplified boolean result instead.
    return make_algo_result(raw_shape, std::move(raw_hist));
  }
  return make_algo_result(raw_shape, std::move(raw_hist));
}

template <typename BoolApiT>
std::unique_ptr<OcctAlgoResult> run_two_shape_bop(
    const OcctShape& arg,
    const OcctShape& tool,
    const BoolOpOptions& opts,
    const char* op_name) {
  require_non_null_shape(arg, op_name, "arg");
  require_non_null_shape(tool, op_name, "tool");

  BoolApiT op;
  op.SetArguments(single_shape_list(arg.shape));
  op.SetTools(single_shape_list(tool.shape));
  apply_common_bop_options(op, opts);
  return finish_builder_algo(op, opts, op_name);
}

template <typename BoolApiT>
std::unique_ptr<OcctAlgoResult> run_many_bop(
    const OcctShape& args_compound,
    const OcctShape& tools_compound,
    const BoolOpOptions& opts,
    const char* op_name) {
  NCollection_List<TopoDS_Shape> args = unpack_shape_list(args_compound);
  NCollection_List<TopoDS_Shape> tools = unpack_shape_list(tools_compound);
  if (args.IsEmpty()) {
    throw std::runtime_error(std::string(op_name) +
                             ": arguments list is empty");
  }
  if (tools.IsEmpty()) {
    throw std::runtime_error(std::string(op_name) + ": tools list is empty");
  }

  BoolApiT op;
  op.SetArguments(args);
  op.SetTools(tools);
  apply_common_bop_options(op, opts);
  return finish_builder_algo(op, opts, op_name);
}

std::unique_ptr<OcctAlgoResult> finalize_bop_builder_result(
    TopoDS_Shape result_shape,
    occ::handle<BRepTools_History> hist,
    const BoolOpOptions& opts) {
  if (opts.simplify_result && !result_shape.IsNull()) {
    ShapeUpgrade_UnifySameDomain unifier(result_shape,
                                         /*UnifyEdges=*/true,
                                         /*UnifyFaces=*/true,
                                         /*ConcatBSplines=*/false);
    unifier.AllowInternalEdges(false);
    unifier.SetSafeInputMode(opts.non_destructive);
    if (opts.fuzzy_value > 0.0) {
      unifier.SetLinearTolerance(opts.fuzzy_value);
    }
    unifier.Build();
    result_shape = unifier.Shape();
    if (opts.fill_history && !hist.IsNull() && !unifier.History().IsNull()) {
      hist->Merge(unifier.History());
    }
  }
  if (!opts.fill_history) {
    hist.Nullify();
  }
  return make_algo_result(std::move(result_shape), std::move(hist));
}

rust::Vec<CurveSurfaceHit> collect_curve_surface_hits(
    const TopoDS_Shape& target_shape,
    BRepIntCurveSurface_Inter& inter) {
  NCollection_IndexedMap<TopoDS_Shape, TopTools_ShapeMapHasher> face_map;
  TopExp::MapShapes(target_shape, TopAbs_FACE, face_map);

  std::vector<CurveSurfaceHit> hits;
  for (; inter.More(); inter.Next()) {
    const gp_Pnt& p = inter.Pnt();
    const int idx1 = face_map.FindIndex(inter.Face());
    CurveSurfaceHit hit{};
    hit.point = {p.X(), p.Y(), p.Z()};
    hit.u = inter.U();
    hit.v = inter.V();
    hit.w = inter.W();
    hit.state = encode_top_abs_state(inter.State());
    hit.transition = encode_curve_surface_transition(inter.Transition());
    hit.face_index = (idx1 > 0) ? static_cast<std::int32_t>(idx1 - 1) : -1;
    hits.push_back(hit);
  }

  std::stable_sort(hits.begin(),
                   hits.end(),
                   [](const CurveSurfaceHit& a, const CurveSurfaceHit& b) {
                     return a.w < b.w;
                   });

  rust::Vec<CurveSurfaceHit> out;
  out.reserve(hits.size());
  for (const CurveSurfaceHit& h : hits) {
    out.push_back(h);
  }
  return out;
}

}  // namespace

// -----------------------------------------------------------------------------
// OcctAlgoResult lifecycle & accessors
// -----------------------------------------------------------------------------

OcctAlgoResult::OcctAlgoResult() = default;
OcctAlgoResult::~OcctAlgoResult() = default;
OcctAlgoResult::OcctAlgoResult(OcctAlgoResult&&) noexcept = default;
OcctAlgoResult& OcctAlgoResult::operator=(OcctAlgoResult&&) noexcept = default;

std::unique_ptr<OcctShape> algo_result_take_shape(OcctAlgoResult& res) {
  B123D_OCCT_TRY_BEGIN
  return std::move(res.shape);
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctBRepHistory> algo_result_take_history(OcctAlgoResult& res) {
  B123D_OCCT_TRY_BEGIN
  return std::move(res.history);
  B123D_OCCT_TRY_END
}

bool algo_result_has_shape(const OcctAlgoResult& res) {
  B123D_OCCT_TRY_BEGIN
  return res.shape != nullptr && !res.shape->shape.IsNull();
  B123D_OCCT_TRY_END
}

bool algo_result_has_history(const OcctAlgoResult& res) {
  B123D_OCCT_TRY_BEGIN
  return res.history != nullptr && !res.history->history.IsNull();
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// Two-shape Boolean & Section operations (BRepAlgoAPI_*)
// -----------------------------------------------------------------------------

std::unique_ptr<OcctAlgoResult> brep_fuse(
    const OcctShape& arg,
    const OcctShape& tool,
    const BoolOpOptions& opts) {
  B123D_OCCT_TRY_BEGIN
  return run_two_shape_bop<BRepAlgoAPI_Fuse>(arg, tool, opts, "brep_fuse");
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> brep_cut(
    const OcctShape& arg,
    const OcctShape& tool,
    const BoolOpOptions& opts) {
  B123D_OCCT_TRY_BEGIN
  return run_two_shape_bop<BRepAlgoAPI_Cut>(arg, tool, opts, "brep_cut");
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> brep_common(
    const OcctShape& arg,
    const OcctShape& tool,
    const BoolOpOptions& opts) {
  B123D_OCCT_TRY_BEGIN
  return run_two_shape_bop<BRepAlgoAPI_Common>(arg, tool, opts, "brep_common");
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> brep_section(
    const OcctShape& arg,
    const OcctShape& tool,
    bool approx,
    bool compute_pcurve_on_1,
    bool compute_pcurve_on_2,
    const BoolOpOptions& opts) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(arg, "brep_section", "arg");
  require_non_null_shape(tool, "brep_section", "tool");

  BRepAlgoAPI_Section sec;
  sec.SetArguments(single_shape_list(arg.shape));
  sec.SetTools(single_shape_list(tool.shape));
  sec.Approximation(approx);
  sec.ComputePCurveOn1(compute_pcurve_on_1);
  sec.ComputePCurveOn2(compute_pcurve_on_2);
  apply_common_bop_options(sec, opts);
  return finish_builder_algo(sec, opts, "brep_section");
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> brep_section_plane(
    const OcctShape& arg,
    const std::array<double, 3>& plane_origin,
    const std::array<double, 3>& plane_normal,
    bool approx,
    const BoolOpOptions& opts) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(arg, "brep_section_plane", "arg");

  const gp_Pnt origin(plane_origin[0], plane_origin[1], plane_origin[2]);
  const gp_Dir normal =
      make_valid_dir(plane_normal, "brep_section_plane", "plane_normal");
  const gp_Pln plane(origin, normal);

  BRepBuilderAPI_MakeFace make_plane_face(plane);
  if (!make_plane_face.IsDone()) {
    throw std::runtime_error(
        "brep_section_plane: BRepBuilderAPI_MakeFace failed for plane");
  }

  BRepAlgoAPI_Section sec;
  sec.SetArguments(single_shape_list(arg.shape));
  sec.SetTools(single_shape_list(make_plane_face.Face()));
  sec.Approximation(approx);
  apply_common_bop_options(sec, opts);
  return finish_builder_algo(sec, opts, "brep_section_plane");
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// Multi-argument Boolean, Splitter & BOPAlgo_Builder operations
// -----------------------------------------------------------------------------

std::unique_ptr<OcctAlgoResult> brep_splitter(
    const OcctShape& objects_compound,
    const OcctShape& tools_compound,
    const BoolOpOptions& opts) {
  B123D_OCCT_TRY_BEGIN
  NCollection_List<TopoDS_Shape> objects = unpack_shape_list(objects_compound);
  NCollection_List<TopoDS_Shape> tools = unpack_shape_list(tools_compound);
  if (objects.IsEmpty()) {
    throw std::runtime_error("brep_splitter: objects list is empty");
  }

  BRepAlgoAPI_Splitter splitter;
  splitter.SetArguments(objects);
  if (!tools.IsEmpty()) {
    splitter.SetTools(tools);
  }
  apply_common_bop_options(splitter, opts);
  return finish_builder_algo(splitter, opts, "brep_splitter");
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> brep_fuse_many(
    const OcctShape& args_compound,
    const OcctShape& tools_compound,
    const BoolOpOptions& opts) {
  B123D_OCCT_TRY_BEGIN
  return run_many_bop<BRepAlgoAPI_Fuse>(
      args_compound, tools_compound, opts, "brep_fuse_many");
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> brep_cut_many(
    const OcctShape& args_compound,
    const OcctShape& tools_compound,
    const BoolOpOptions& opts) {
  B123D_OCCT_TRY_BEGIN
  return run_many_bop<BRepAlgoAPI_Cut>(
      args_compound, tools_compound, opts, "brep_cut_many");
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> brep_common_many(
    const OcctShape& args_compound,
    const OcctShape& tools_compound,
    const BoolOpOptions& opts) {
  B123D_OCCT_TRY_BEGIN
  return run_many_bop<BRepAlgoAPI_Common>(
      args_compound, tools_compound, opts, "brep_common_many");
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> bop_general_fuse(
    const OcctShape& args_compound,
    const BoolOpOptions& opts) {
  B123D_OCCT_TRY_BEGIN
  NCollection_List<TopoDS_Shape> args = unpack_shape_list(args_compound);
  if (args.IsEmpty()) {
    throw std::runtime_error("bop_general_fuse: arguments list is empty");
  }

  BOPAlgo_Builder builder;
  builder.SetArguments(args);
  apply_common_bop_options(builder, opts);
  builder.Perform(Message_ProgressRange());
  if (builder.HasErrors()) {
    throw std::runtime_error(format_algo_errors("bop_general_fuse", builder));
  }

  occ::handle<BRepTools_History> hist =
      opts.fill_history ? builder.History() : occ::handle<BRepTools_History>();
  return finalize_bop_builder_result(builder.Shape(), std::move(hist), opts);
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> bop_builder_op(
    const OcctShape& objects_compound,
    const OcctShape& tools_compound,
    std::uint8_t op,
    const BoolOpOptions& opts) {
  B123D_OCCT_TRY_BEGIN
  const BOPAlgo_Operation bop_op = to_bop_operation(op);
  NCollection_List<TopoDS_Shape> objects = unpack_shape_list(objects_compound);
  NCollection_List<TopoDS_Shape> tools = unpack_shape_list(tools_compound);
  if (objects.IsEmpty()) {
    throw std::runtime_error("bop_builder_op: objects list is empty");
  }
  if (tools.IsEmpty()) {
    throw std::runtime_error("bop_builder_op: tools list is empty");
  }

  // In OCCT 8.0.2, BOPAlgo_Builder::BuildBOP only handles COMMON/FUSE/CUT/CUT21
  // on 3D solids (rejecting BOPAlgo_SECTION with BOPAlgo_AlertBOPNotSet and
  // non-solid dimensions with BOPAlgo_AlertUnsupportedType, while omitting
  // solid history). Route SECTION through BRepAlgoAPI_Section and general
  // COMMON/FUSE/CUT/CUT21 through BOPAlgo_BOP (which handles 0D..3D plus open
  // solids and populates full History), falling back to BOPAlgo_Builder +
  // BuildBOP if BOPAlgo_BOP reports an error on open-solid classification.
  if (bop_op == BOPAlgo_SECTION) {
    BRepAlgoAPI_Section sec;
    sec.SetArguments(objects);
    sec.SetTools(tools);
    apply_common_bop_options(sec, opts);
    return finish_builder_algo(sec, opts, "bop_builder_op(SECTION)");
  }

  BOPAlgo_BOP bop;
  bop.SetArguments(objects);
  bop.SetTools(tools);
  bop.SetOperation(bop_op);
  apply_common_bop_options(bop, opts);
  bop.Perform(Message_ProgressRange());
  if (!bop.HasErrors()) {
    occ::handle<BRepTools_History> hist =
        opts.fill_history ? bop.History() : occ::handle<BRepTools_History>();
    return finalize_bop_builder_result(bop.Shape(), std::move(hist), opts);
  }

  BOPAlgo_Builder builder;
  for (NCollection_List<TopoDS_Shape>::Iterator it(objects); it.More();
       it.Next()) {
    builder.AddArgument(it.Value());
  }
  for (NCollection_List<TopoDS_Shape>::Iterator it(tools); it.More();
       it.Next()) {
    builder.AddArgument(it.Value());
  }
  apply_common_bop_options(builder, opts);
  builder.Perform(Message_ProgressRange());
  if (builder.HasErrors()) {
    throw std::runtime_error(format_algo_errors("bop_builder_op", builder));
  }
  builder.BuildBOP(objects, tools, bop_op, Message_ProgressRange());
  if (builder.HasErrors()) {
    throw std::runtime_error(format_algo_errors("bop_builder_op", builder));
  }

  occ::handle<BRepTools_History> hist =
      opts.fill_history ? builder.History() : occ::handle<BRepTools_History>();
  return finalize_bop_builder_result(builder.Shape(), std::move(hist), opts);
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// Solid point classification (BRepClass3d_SolidClassifier)
// -----------------------------------------------------------------------------

std::uint8_t brep_classify_point_in_solid(
    const OcctShape& solid,
    const std::array<double, 3>& point,
    double tol) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(solid, "brep_classify_point_in_solid", "solid");
  const double eff_tol = (tol > 0.0) ? tol : Precision::Confusion();
  BRepClass3d_SolidClassifier classifier(
      solid.shape, gp_Pnt(point[0], point[1], point[2]), eff_tol);
  return encode_top_abs_state(classifier.State());
  B123D_OCCT_TRY_END
}

std::uint8_t brep_classify_infinite_point(const OcctShape& solid, double tol) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(solid, "brep_classify_infinite_point", "solid");
  const double eff_tol = (tol > 0.0) ? tol : Precision::Confusion();
  BRepClass3d_SolidClassifier classifier(solid.shape);
  classifier.PerformInfinitePoint(eff_tol);
  return encode_top_abs_state(classifier.State());
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// Line / Curve - Shape surface intersection (BRepIntCurveSurface_Inter)
// -----------------------------------------------------------------------------

rust::Vec<CurveSurfaceHit> brep_intersect_line_shape(
    const OcctShape& shape,
    const std::array<double, 3>& line_origin,
    const std::array<double, 3>& line_dir,
    double tol) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(shape, "brep_intersect_line_shape", "shape");
  const gp_Pnt origin(line_origin[0], line_origin[1], line_origin[2]);
  const gp_Dir dir =
      make_valid_dir(line_dir, "brep_intersect_line_shape", "line_dir");
  const gp_Lin line(origin, dir);
  const double eff_tol = (tol > 0.0) ? tol : Precision::Confusion();

  BRepIntCurveSurface_Inter inter;
  inter.Init(shape.shape, line, eff_tol);
  return collect_curve_surface_hits(shape.shape, inter);
  B123D_OCCT_TRY_END
}

rust::Vec<CurveSurfaceHit> brep_intersect_curve_shape(
    const OcctShape& shape,
    const OcctGeomCurve& curve,
    double tol) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(shape, "brep_intersect_curve_shape", "shape");
  if (curve.curve.IsNull()) {
    throw std::runtime_error("brep_intersect_curve_shape: Geom_Curve is null");
  }
  const double eff_tol = (tol > 0.0) ? tol : Precision::Confusion();

  GeomAdaptor_Curve adaptor(curve.curve);
  BRepIntCurveSurface_Inter inter;
  inter.Init(shape.shape, adaptor, eff_tol);
  return collect_curve_surface_hits(shape.shape, inter);
  B123D_OCCT_TRY_END
}

// -----------------------------------------------------------------------------
// Local feature prisms (BRepFeat_MakePrism, BRepFeat_MakeDPrism)
// -----------------------------------------------------------------------------

std::unique_ptr<OcctAlgoResult> brep_feat_make_prism(
    const OcctShape& sbase,
    const OcctShape& pbase,
    const OcctShape& skface,
    const std::array<double, 3>& direction,
    std::int32_t fuse_mode,
    bool modify,
    double length,
    bool thru_all,
    const OcctShape& until_shape) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(sbase, "brep_feat_make_prism", "sbase");
  require_non_null_shape(pbase, "brep_feat_make_prism", "pbase");
  if (fuse_mode != 0 && fuse_mode != 1) {
    throw std::runtime_error(
        "brep_feat_make_prism: fuse_mode must be 0 (cut) or 1 (fuse)");
  }

  TopoDS_Face sk_face;
  if (!skface.shape.IsNull()) {
    if (skface.shape.ShapeType() != TopAbs_FACE) {
      throw std::runtime_error(
          "brep_feat_make_prism: skface must be null or a TopoDS_Face");
    }
    sk_face = TopoDS::Face(skface.shape);
  }

  const gp_Dir dir =
      make_valid_dir(direction, "brep_feat_make_prism", "direction");

  BRepFeat_MakePrism feat;
  feat.Init(
      sbase.shape, pbase.shape, sk_face, dir, static_cast<int>(fuse_mode), modify);

  if (!until_shape.shape.IsNull()) {
    feat.Perform(until_shape.shape);
  } else if (thru_all) {
    feat.PerformThruAll();
  } else {
    feat.Perform(length);
  }

  if (!feat.IsDone()) {
    throw std::runtime_error(std::string("brep_feat_make_prism failed (") +
                             feat_status_error_str(feat.CurrentStatusError()) +
                             ")");
  }

  NCollection_List<TopoDS_Shape> hist_args;
  hist_args.Append(sbase.shape);
  hist_args.Append(pbase.shape);
  if (!sk_face.IsNull()) {
    hist_args.Append(sk_face);
  }
  if (!until_shape.shape.IsNull()) {
    hist_args.Append(until_shape.shape);
  }
  occ::handle<BRepTools_History> hist = new BRepTools_History(hist_args, feat);
  return make_algo_result(feat.Shape(), std::move(hist));
  B123D_OCCT_TRY_END
}

std::unique_ptr<OcctAlgoResult> brep_feat_make_dprism(
    const OcctShape& sbase,
    const OcctShape& pbase_face,
    const OcctShape& skface,
    double angle_rad,
    std::int32_t fuse_mode,
    bool modify,
    double height,
    bool thru_all,
    const OcctShape& until_shape) {
  B123D_OCCT_TRY_BEGIN
  require_non_null_shape(sbase, "brep_feat_make_dprism", "sbase");
  require_non_null_shape(pbase_face, "brep_feat_make_dprism", "pbase_face");
  if (pbase_face.shape.ShapeType() != TopAbs_FACE) {
    throw std::runtime_error(
        "brep_feat_make_dprism: pbase_face must be a TopoDS_Face");
  }
  if (fuse_mode != 0 && fuse_mode != 1) {
    throw std::runtime_error(
        "brep_feat_make_dprism: fuse_mode must be 0 (cut) or 1 (fuse)");
  }

  const TopoDS_Face& pb_face = TopoDS::Face(pbase_face.shape);
  TopoDS_Face sk_face;
  if (!skface.shape.IsNull()) {
    if (skface.shape.ShapeType() != TopAbs_FACE) {
      throw std::runtime_error(
          "brep_feat_make_dprism: skface must be null or a TopoDS_Face");
    }
    sk_face = TopoDS::Face(skface.shape);
  }

  BRepFeat_MakeDPrism feat;
  feat.Init(sbase.shape,
            pb_face,
            sk_face,
            angle_rad,
            static_cast<int>(fuse_mode),
            modify);

  if (!until_shape.shape.IsNull()) {
    feat.Perform(until_shape.shape);
  } else if (thru_all) {
    feat.PerformThruAll();
  } else {
    feat.Perform(height);
  }

  if (!feat.IsDone()) {
    throw std::runtime_error(std::string("brep_feat_make_dprism failed (") +
                             feat_status_error_str(feat.CurrentStatusError()) +
                             ")");
  }

  NCollection_List<TopoDS_Shape> hist_args;
  hist_args.Append(sbase.shape);
  hist_args.Append(pb_face);
  if (!sk_face.IsNull()) {
    hist_args.Append(sk_face);
  }
  if (!until_shape.shape.IsNull()) {
    hist_args.Append(until_shape.shape);
  }
  occ::handle<BRepTools_History> hist = new BRepTools_History(hist_args, feat);
  return make_algo_result(feat.Shape(), std::move(hist));
  B123D_OCCT_TRY_END
}

}  // namespace b123d::occt
